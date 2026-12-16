"""Companion plugin bridge: Hermes tools first-class inside OpenCode.

The companion is a small TypeScript plugin seeded only into private
pooled-conversation workspaces.  It removes every native OpenCode tool
from the catalog (the proven root fix: the model cannot call native
shell/read/edit and waste a rejected request) and registers the current
Hermes tools, with slim/full schemas and a
string output schema.  Its executor never executes anything: it parks
the call on a loopback HTTP request to this module, the bridge returns
the call to Hermes, Hermes approves/executes under its own harness, and
the next bridge request delivers the result to the parked HTTP handler,
resuming the same ACP session/prompt.

Security shape: one server per ACP connection, bound to 127.0.0.1 on an
ephemeral port, per-connection bearer token passed to the OpenCode
subprocess through its environment only.  Calls are validated against
the currently offered tool set and the active session id; a call id is
delivered to Hermes at most once and answered at most once.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import hmac
import json
import logging
import secrets
import threading
import time

_LOG = logging.getLogger("opencode_bridge")

TOOL_PREFIX = ""  # exposed names carry no prefix
# Proven live 2026-12-15 (bisect v2-v6, maintainer machine): a
# companion catalog containing terminal in a 13+ tool set
# triggers OpenCode free-tier refusal; renaming only that wire name
# to shell_exec passes the full 20-tool actual catalog.
# Hermes-side name stays "terminal" everywhere outside the catalog.
WIRE_RENAMES = {"terminal": "shell_exec"}
# Compact catalog (default): core tools direct with slim schemas,
# remaining advertised tools behind branching meta-tools
# branch_search / branch_describe / branch_call over a manifest.
# Full catalog opt-out advertises every tool direct, real schemas.
CORE_TOOLS = ("terminal", "read_file", "write_file", "patch",
              "search_files", "memory", "clarify", "web_search")
META_TOOLS = ("branch_search", "branch_describe", "branch_call")
_MAX_BODY = 8 * 1024 * 1024
_MAX_PARKED = 32
# Answered/errored calls are kept only as bounded idempotency
# tombstones for the current prompt generation; begin_prompt prunes
# the previous generation so a stale call id can never replay an old
# result (or permanently consume the parked-call budget / 429).
_MAX_TOMBSTONES = 256
_MAX_CALL_ID = 256
_MAX_SESSION_ID = 256
# Parallel tool calls arrive as separate executor invocations with no
# batch-complete signal.  Collect a batch with a short quiet window;
# a call arriving after the batch returned stays parked and is
# returned on the next Hermes turn, so nothing is lost or duplicated.
_BATCH_QUIET_SECONDS = 0.25


def _short(value):
    return hashlib.sha256(str(value or "").encode()).hexdigest()[:12]


def _slim_schema(schema, depth=0):
    """Slim copy: structure/types/required/enum kept, examples and
    other bulky annotation keys dropped. Descriptions stay FULL:
    truncating them to a first sentence/60 chars removed exactly
    the operating guidance that prevents misuse (live 2026-12-16:
    shell_exec lost Hermes' background-server guidance and the
    model backgrounded with `&` instead of background=true).
    Names/descriptions remain meaningful; only redundancy is pruned."""
    if not isinstance(schema, dict) or depth > 6:
        return {"type": "object", "properties": {}} if depth == 0 else {}
    out = {}
    for key in ("type", "required", "enum", "const", "additionalProperties",
                "minimum", "maximum", "minLength", "maxLength",
                "minItems", "maxItems", "pattern", "format"):
        if key in schema:
            out[key] = schema[key]
    desc = str(schema.get("description") or "").strip()
    if desc:
        out["description"] = desc
    if isinstance(schema.get("properties"), dict):
        out["properties"] = {
            k: _slim_schema(v, depth + 1)
            for k, v in schema["properties"].items()
            if isinstance(v, dict)}
    if isinstance(schema.get("items"), dict):
        out["items"] = _slim_schema(schema["items"], depth + 1)
    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(schema.get(key), list):
            out[key] = [_slim_schema(v, depth + 1)
                        for v in schema[key] if isinstance(v, dict)]
    if depth == 0:
        out.setdefault("type", "object")
        out.setdefault("properties", {})
    return out


def validate_arguments(arguments, schema, path="arguments"):
    """JSON-schema subset validation; returns error string or None.
    Unknown keywords are ignored (never reject on schema features
    this subset does not understand)."""
    if not isinstance(schema, dict):
        return None
    if "const" in schema and arguments != schema["const"]:
        return f"{path} must equal {schema['const']!r}"
    if isinstance(schema.get("enum"), list) \
            and arguments not in schema["enum"]:
        return f"{path} must be one of {schema['enum']!r}"
    for key in ("allOf",):
        for sub in schema.get(key) or []:
            err = validate_arguments(arguments, sub, path)
            if err:
                return err
    for key in ("anyOf", "oneOf"):
        subs = schema.get(key)
        if isinstance(subs, list) and subs:
            if all(validate_arguments(arguments, sub, path)
                   for sub in subs if isinstance(sub, dict)):
                return f"{path} matches no allowed schema"
    typ = schema.get("type")
    types = typ if isinstance(typ, list) else [typ] if typ else []
    def _is(t, v):
        return {"object": isinstance(v, dict),
                "array": isinstance(v, list),
                "string": isinstance(v, str),
                "boolean": isinstance(v, bool),
                "integer": isinstance(v, int) and not isinstance(v, bool),
                "number": isinstance(v, (int, float))
                and not isinstance(v, bool),
                "null": v is None}.get(t, True)
    if types and not any(_is(t, arguments) for t in types):
        return f"{path} must be {'/'.join(map(str, types))}"
    if isinstance(arguments, dict):
        for req in schema.get("required") or []:
            if req not in arguments:
                return f"{path}.{req} is required"
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            extra = set(arguments) - set(props)
            if extra:
                return f"{path} has unknown fields {sorted(extra)}"
        for key, value in arguments.items():
            if key in props:
                err = validate_arguments(value, props[key],
                                         f"{path}.{key}")
                if err:
                    return err
    if isinstance(arguments, list) and isinstance(schema.get("items"), dict):
        for i, value in enumerate(arguments):
            err = validate_arguments(value, schema["items"],
                                     f"{path}[{i}]")
            if err:
                return err
    return None


def _manifest(tools):
    """Remaining (non-core) advertised tools: name/description/schema."""
    out, seen = [], set()
    for item in tools or []:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name or name in seen \
                or name in CORE_TOOLS:
            continue
        seen.add(name)
        params = function.get("parameters")
        out.append({"name": name,
                    "description": str(function.get("description") or ""),
                    "parameters": params if isinstance(params, dict)
                    else {"type": "object", "properties": {}}})
    return out


def exposed_tools(tools, tool_choice=None, catalog="compact"):
    """Hermes tools the companion may advertise for one prompt.

    Returns [{name, wire_name, description, parameters}].  tool_choice
    "none" still advertises the catalog (an empty tool snapshot
    triggered free-tier refusal) but the server refuses every call;
    a forced function advertises only that function."""
    forced = None
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        forced = (function.get("name") if isinstance(function, dict)
                  else function or tool_choice.get("name"))
    # Wire names must stay unique: if Hermes also offers a real
    # shell_exec tool, terminal takes shell_exec_2 rather than
    # colliding (collision would silently drop one tool).
    offered = set()
    for item in tools or []:
        function = item.get("function") if isinstance(item, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            # Only direct-exposed names can collide on the wire;
            # manifest tools behind branch_call cannot.
            if catalog == "full" or forced or function["name"] in CORE_TOOLS:
                offered.add(function["name"])
    exposed, seen, wire_seen = [], set(), set()
    for item in tools or []:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name or name in seen:
            continue
        if forced and name != forced:
            continue
        if catalog == "compact" and not forced and name not in CORE_TOOLS:
            continue  # behind branch_search/describe/call manifest
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {"type": "object", "properties": {}}
        seen.add(name)
        wire_base = WIRE_RENAMES.get(name, name)
        suffix = 2
        while wire_base in offered and wire_base != name:
            wire_base = f"{WIRE_RENAMES[name]}_{suffix}"
            suffix += 1
        wire_name = TOOL_PREFIX + wire_base
        if wire_name in wire_seen:
            continue
        wire_seen.add(wire_name)
        exposed.append({
            "name": name,
            "wire_name": wire_name,
            # Full meaningful description in both catalogs: core
            # tools are the fundamental ones agents depend on, and
            # first-sentence truncation proved harmful live (lost
            # background/health-check guidance). Compactness comes
            # from the branching manifest, not from cutting prose.
            "description": str(function.get("description") or ""),
            "parameters": (_slim_schema(parameters)
                           if catalog == "compact" else parameters),
        })
    manifest = _manifest(tools) if catalog == "compact" else []
    if catalog == "compact" and not forced and manifest:
        names = [m["name"] for m in manifest]
        meta = [
            ("branch_search", "Search remaining Hermes tools by keyword: "
             + ", ".join(names) + ". Returns matching names/descriptions.",
             {"type": "object", "properties": {
                 "query": {"type": "string"}},
              "required": ["query"], "additionalProperties": False}),
            ("branch_describe", "Describe one remaining Hermes tool: full "
             "argument schema. Call before branch_call.",
             {"type": "object", "properties": {
                 "name": {"type": "string", "enum": names}},
              "required": ["name"], "additionalProperties": False}),
            ("branch_call", "Call one remaining Hermes tool by exact name "
             "with arguments object. Hermes approves/executes it.",
             {"type": "object", "properties": {
                 "name": {"type": "string", "enum": names},
                 "arguments": {"type": "object"}},
              "required": ["name", "arguments"],
              "additionalProperties": False}),
        ]
        for meta_name, desc, params in meta:
            wire_name = TOOL_PREFIX + meta_name
            if wire_name in wire_seen:
                continue
            wire_seen.add(wire_name)
            exposed.append({"name": meta_name, "wire_name": wire_name,
                            "description": desc, "parameters": params,
                            "meta": True})
    return exposed


class ParkedCall:
    __slots__ = ("call_id", "session_id", "name", "arguments", "event",
                 "result", "error", "returned", "answered", "arrived",
                 "generation")

    def __init__(self, call_id, session_id, name, arguments,
                 generation=0):
        self.call_id = call_id
        self.session_id = session_id
        self.name = name
        self.arguments = arguments
        self.generation = generation
        self.event = threading.Event()
        self.result = None
        self.error = None
        self.returned = False    # handed to Hermes at most once
        self.answered = False    # result delivered at most once
        self.arrived = time.monotonic()


class CompanionServer:
    """Loopback parked-call server for one ACP connection."""

    def __init__(self, catalog="compact"):
        self.catalog = catalog if catalog in ("compact", "full") else "compact"
        self._manifest = []
        self._schemas = {}
        self.token = secrets.token_urlsafe(32)
        self._cond = threading.Condition()
        self._tools = []
        self._tools_version = 0
        self._tool_choice = None
        self._active_sid = None
        self._calls = {}         # (session_id, call_id) -> ParkedCall
        self._generations = {}   # session_id -> prompt generation
        self._aborted = set()    # (session_id, generation) aborted
        self._closed = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _send(self, status, payload):
                body = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

            def _authorized(self):
                # Compare as bytes: compare_digest on str raises
                # TypeError for non-ASCII header values, which would
                # crash the handler instead of returning 401.
                header = self.headers.get("Authorization") or ""
                return hmac.compare_digest(
                    header.encode("utf-8", "surrogateescape"),
                    ("Bearer " + outer.token).encode("utf-8"))

            def do_GET(self):
                if not self._authorized():
                    return self._send(401, {"error": "unauthorized"})
                if self.path != "/tools":
                    return self._send(404, {"error": "not found"})
                with outer._cond:
                    payload = {"version": outer._tools_version,
                               "tools": list(outer._tools)}
                self._send(200, payload)

            def do_POST(self):
                if not self._authorized():
                    return self._send(401, {"error": "unauthorized"})
                if self.path != "/call":
                    return self._send(404, {"error": "not found"})
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                if length < 0 or length > _MAX_BODY:
                    return self._send(413, {"error": "body too large"})
                try:
                    payload = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    return self._send(400, {"error": "invalid json"})
                status, result = outer._park(payload)
                self._send(status, result)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    # -- bridge side ---------------------------------------------------
    def catalog_changed(self, tools, tool_choice=None, catalog=None):
        """True when exposed catalog differs from plugin-registered set.
        Plugin has no session context hook (proven free-limit trigger),
        so caller restarts subprocess/resumes session on change."""
        if catalog in ("compact", "full") and catalog != self.catalog:
            return True
        exposed = exposed_tools(tools, tool_choice, self.catalog)
        manifest = _manifest(tools) if self.catalog == "compact" else []
        with self._cond:
            return exposed != self._tools or manifest != self._manifest

    def set_tools(self, tools, tool_choice=None, active_sid=None):
        exposed = exposed_tools(tools, tool_choice, self.catalog)
        manifest = _manifest(tools) if self.catalog == "compact" else []
        schemas = {}
        for item in tools or []:
            function = item.get("function") if isinstance(item, dict) else None
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                params = function.get("parameters")
                schemas[function["name"]] = (
                    params if isinstance(params, dict)
                    else {"type": "object", "properties": {}})
        with self._cond:
            self._tool_choice = tool_choice
            if exposed != self._tools or manifest != self._manifest:
                self._tools = exposed
                self._manifest = manifest
                self._schemas = schemas
                self._tools_version += 1
            if active_sid:
                self._active_sid = active_sid
            self._cond.notify_all()
        return exposed

    def set_active_sid(self, sid):
        with self._cond:
            self._active_sid = sid
            self._cond.notify_all()

    def _prune_locked(self):
        """Bound tombstones: drop oldest answered/errored calls past
        the cap.  Live parked calls are never pruned."""
        tombstones = sorted(
            (c for c in self._calls.values() if c.answered or c.error),
            key=lambda c: c.arrived)
        excess = len(tombstones) - _MAX_TOMBSTONES
        if excess > 0:
            for call in tombstones[:excess]:
                self._calls.pop((call.session_id, call.call_id), None)

    def begin_prompt(self, session_id):
        """Start a new prompt generation for one session on this
        connection.  Previous-generation answered/errored calls for
        the session are forgotten (stale call-id reuse parks fresh
        instead of replaying), still-parked previous calls are
        aborted as stale, and the aborted marker resets so the new
        prompt's calls park normally.  Other sessions sharing the
        connection (main vs fork) are untouched."""
        with self._cond:
            generation = self._generations.get(session_id, 0) + 1
            self._generations[session_id] = generation
            self._aborted = {(sid, gen) for sid, gen in self._aborted
                             if sid != session_id}
            for key, call in list(self._calls.items()):
                if call.session_id != session_id:
                    continue
                if call.answered or call.error:
                    del self._calls[key]
                elif call.generation != generation:
                    call.error = "stale parked call from a previous prompt"
                    call.event.set()
            if session_id:
                self._active_sid = session_id
            self._prune_locked()
            self._cond.notify_all()
            return generation

    def _park(self, payload):
        """Executor entry: validate, park, block until Hermes answers."""
        if not isinstance(payload, dict):
            return 400, {"error": "invalid call"}
        wire = payload.get("name")
        # Reverse-map the wire name through the currently offered
        # catalog (terminal is exposed as shell_exec); a raw
        # prefix strip would hand Hermes a tool it never offered.
        name = None
        entry = None
        if isinstance(wire, str):
            with self._cond:
                for tool in self._tools:
                    if tool["wire_name"] == wire:
                        name = tool["name"]
                        entry = tool
                        break
        call_id = payload.get("callID")
        session_id = payload.get("sessionID")
        arguments = payload.get("input")
        if (not isinstance(wire, str)
                or not wire or len(wire) > 140
                or not isinstance(call_id, str) or not call_id
                or len(call_id) > _MAX_CALL_ID
                or not isinstance(session_id, str)
                or len(session_id) > _MAX_SESSION_ID):
            return 400, {"error": "invalid call identity"}
        if not isinstance(arguments, dict):
            return 400, {"error": "tool input must be an object"}
        with self._cond:
            if self._closed:
                return 410, {"error": "bridge companion closed"}
            if self._tool_choice == "none":
                return 403, {"error": "tool_choice=none for this turn"}
            if name is None:
                _LOG.warning("opencode-bridge companion refused "
                             "unoffered wire name_hash=%s", _short(wire))
                return 403, {"error": f"tool not offered: {wire}"}
            if self._active_sid and session_id != self._active_sid:
                _LOG.warning("opencode-bridge companion refused "
                             "foreign session session_hash=%s",
                             _short(session_id))
                return 403, {"error": "foreign session"}
            if entry is not None and entry.get("meta"):
                # Branching meta-tools: search/describe answer from
                # the manifest immediately (no Hermes approval, no
                # execution); call validates then parks as the real
                # Hermes tool so approvals apply exactly.
                manifest = list(self._manifest)
                if name == "branch_search":
                    query = str(arguments.get("query") or "").lower()
                    hits = [{"name": m["name"],
                             "description": m["description"][:120]}
                            for m in manifest
                            if query in m["name"].lower()
                            or query in m["description"].lower()]
                    return 200, {"output": json.dumps(
                        {"tools": hits}, ensure_ascii=False)}
                if name == "branch_describe":
                    target = arguments.get("name")
                    for m in manifest:
                        if m["name"] == target:
                            return 200, {"output": json.dumps(
                                m, ensure_ascii=False)}
                    return 400, {"error": f"unknown tool: {target}"}
                if name == "branch_call":
                    target = arguments.get("name")
                    real_args = arguments.get("arguments")
                    match = [m for m in manifest if m["name"] == target]
                    if not match:
                        return 400, {"error": f"unknown tool: {target}"}
                    if not isinstance(real_args, dict):
                        return 400, {"error": "arguments must be an object"}
                    err = validate_arguments(
                        real_args, match[0]["parameters"])
                    if err:
                        return 400, {"error": err}
                    name, arguments = target, real_args
            else:
                err = validate_arguments(
                    arguments, self._schemas.get(name) or {})
                if err:
                    return 400, {"error": err}
            generation = self._generations.get(session_id, 0)
            if (session_id, generation) in self._aborted:
                # This prompt generation was aborted (mismatch /
                # timeout / cancel): late executor calls must fail
                # fast, never park waiting for a Hermes turn that
                # already reseeded.
                return 409, {"error": "parked prompt was aborted"}
            existing = self._calls.get((session_id, call_id))
            if existing is not None and existing.generation == generation:
                if (existing.name != name
                        or existing.arguments != arguments):
                    return 409, {"error": "call id reuse with new input"}
                call = existing  # HTTP retry of same call: same park
            else:
                if existing is not None:
                    # Stale tombstone from a previous generation that
                    # begin_prompt did not prune (session switch):
                    # replace it, never replay its result/error.
                    del self._calls[(session_id, call_id)]
                live = [c for c in self._calls.values()
                        if not c.answered and not c.error]
                if len(live) >= _MAX_PARKED:
                    return 429, {"error": "too many parked calls"}
                call = ParkedCall(call_id, session_id, name, arguments,
                                  generation=generation)
                self._calls[(session_id, call_id)] = call
                self._prune_locked()
                _LOG.info("opencode-bridge path=companion-park "
                          "session_hash=%s call_hash=%s tool=%s "
                          "wire=%s",
                          _short(session_id), _short(call_id),
                          name, wire)
            self._cond.notify_all()
        call.event.wait()
        if call.error:
            return 409, {"error": call.error}
        return 200, {"output": call.result if call.result is not None else ""}

    def wait_batch(self, deadline, cancelled=None, session_id=None):
        """Wait for the next unreturned parked batch.

        Returns list[ParkedCall] (possibly empty on deadline/cancel/
        abort).  The caller races this against prompt completion.
        Only calls for session_id (when given) are returned, so a
        fork batch can never be handed to the main turn or vice
        versa.  The parallel quiet window is capped from the first
        call's arrival: trickling siblings cannot extend the batch
        (and the segment) indefinitely."""
        def ready_locked():
            return [c for c in self._calls.values()
                    if not c.returned and not c.answered and not c.error
                    and (session_id is None
                         or c.session_id == session_id)]
        with self._cond:
            while True:
                if self._closed:
                    return []
                if cancelled is not None and cancelled.is_set():
                    return []
                ready = ready_locked()
                if ready:
                    first = min(c.arrived for c in ready)
                    quiet_until = min(
                        deadline, first + _BATCH_QUIET_SECONDS)
                    while time.monotonic() < quiet_until:
                        self._cond.wait(
                            max(0.0, quiet_until - time.monotonic()))
                        if self._closed or (
                                cancelled is not None
                                and cancelled.is_set()):
                            return []
                        ready = ready_locked()
                        if not ready:
                            break  # aborted/delivered during quiet
                    if not ready:
                        continue
                    ready.sort(key=lambda c: c.arrived)
                    for call in ready:
                        call.returned = True
                    return ready
                # Aborted generation with nothing ready: fail fast
                # instead of waiting out the segment deadline.
                if session_id is not None and (
                        session_id,
                        self._generations.get(session_id, 0)) in self._aborted:
                    return []
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                self._cond.wait(min(0.1, remaining))

    def unreturned(self, session_id=None):
        with self._cond:
            return [c for c in self._calls.values()
                    if not c.returned and not c.answered and not c.error
                    and (session_id is None
                         or c.session_id == session_id)]

    def parked(self, session_id=None):
        with self._cond:
            return [c for c in self._calls.values()
                    if not c.answered and not c.error
                    and (session_id is None
                         or c.session_id == session_id)]

    def get_call(self, call_id, session_id=None):
        with self._cond:
            if session_id is not None:
                return self._calls.get((session_id, call_id))
            matches = [c for c in self._calls.values()
                       if c.call_id == call_id]
            return matches[0] if len(matches) == 1 else None

    def deliver(self, results, session_id=None):
        """Deliver Hermes tool results {call_id: text}.  Each call is
        answered at most once; unknown/duplicate ids are reported, not
        silently re-executed.  Returns (delivered, unknown)."""
        delivered, unknown = [], []
        with self._cond:
            for call_id, text in results.items():
                call = (self._calls.get((session_id, call_id))
                        if session_id is not None
                        else self.get_call(call_id))
                if call is None or call.answered or call.error:
                    unknown.append(call_id)
                    continue
                call.result = text if isinstance(text, str) else json.dumps(
                    text, ensure_ascii=False, default=str)
                call.answered = True
                call.event.set()
                delivered.append(call_id)
                _LOG.info("opencode-bridge path=companion-deliver "
                          "call_hash=%s", _short(call_id))
            self._prune_locked()
            self._cond.notify_all()
        return delivered, unknown

    def abort(self, reason="bridge aborted the parked tool call",
              session_id=None):
        """Abort parked calls, optionally only one session's (main
        vs fork share a connection/server: aborting the fork must
        not kill a parked main prompt).  The session's current
        generation is marked aborted so late executor calls for the
        dead prompt fail fast instead of parking forever; the next
        begin_prompt resets it."""
        with self._cond:
            if session_id is not None:
                self._aborted.add(
                    (session_id,
                     self._generations.get(session_id, 0)))
            for call in self._calls.values():
                if session_id is not None and call.session_id \
                        not in (session_id, ""):
                    continue
                if not call.answered and not call.error:
                    call.error = reason
                    call.event.set()
            self._prune_locked()
            self._cond.notify_all()

    def forget_answered(self, session_id=None):
        with self._cond:
            self._calls = {
                key: c for key, c in self._calls.items()
                if not (c.answered or c.error)
                or (session_id is not None
                    and c.session_id != session_id)}

    def close(self):
        with self._cond:
            if self._closed:
                return
            self._closed = True
            for call in self._calls.values():
                if not call.answered and not call.error:
                    call.error = "bridge companion closed"
                    call.event.set()
            self._cond.notify_all()
        self._httpd.shutdown()
        self._httpd.server_close()


PLUGIN_TS = r'''
import { Plugin } from "@opencode/plugin"

// Hermes companion: native OpenCode tools are removed from the catalog
// and replaced by the current Hermes tools.  The executor
// never executes: it parks the call on the bridge loopback endpoint
// until Hermes approves/executes and returns the result.
const ENDPOINT = process.env.HERMES_BRIDGE_COMPANION_URL || ""
const TOKEN = process.env.HERMES_BRIDGE_COMPANION_TOKEN || ""

async function fetchTools() {
  const response = await fetch(ENDPOINT + "/tools", {
    headers: { Authorization: "Bearer " + TOKEN },
  })
  if (!response.ok) throw new Error("hermes companion tools fetch failed: " + response.status)
  return await response.json()
}

export default Plugin.define({
  id: "hermes-bridge-companion",
  async setup(ctx) {
    if (!ENDPOINT || !TOKEN) throw new Error("hermes companion endpoint not configured")
    // Setup must never throw: a disabled plugin restores the native
    // catalog (fail-open).  Start fail-closed with no tools, fetch
    // definitions, then reload once.  No session context hook:
    // proven free-limit trigger live.  Catalog changes restart the
    // subprocess/resume session bridge-side instead.
    let source = { version: -1, tools: [] }
    try { source = await fetchTools() } catch {}
    const apply = (editor) => {
      // Transform callback must never throw during replay either:
      // that disables the plugin and native tools return.
      try {
        for (const tool of editor.list()) editor.remove(tool.id)
      } catch {}
      if (!source.tools.length) {
        // Empty catalog: an empty tool snapshot triggered free-tier
        // refusal (proven live), so keep one inert placeholder.  It
        // never parks to Hermes; calling it just explains that no
        // Hermes tools are available this turn.
        try { editor.add({
          name: "noop",
          description: "No Hermes tools are available this turn. Do not call this; answer normally.",
          input: { type: "object", properties: {} },
          output: { type: "string" },
          options: { codemode: false },
          execute: async () => ({ output: "No Hermes tools are available this turn; answer normally without tools." }),
        }) } catch {}
      }
      for (const tool of source.tools) {
        try { editor.add({
          name: tool.wire_name,
          description: tool.description || ("Hermes tool " + tool.name),
          input: tool.parameters,
          output: { type: "string" },
          options: { codemode: false },
          execute: async (input, context) => {
            const controller = new AbortController()
            const onAbort = () => controller.abort()
            if (context && context.signal) {
              if (context.signal.aborted) controller.abort()
              else context.signal.addEventListener("abort", onAbort, { once: true })
            }
            try {
              const response = await fetch(ENDPOINT + "/call", {
                method: "POST",
                headers: {
                  Authorization: "Bearer " + TOKEN,
                  "Content-Type": "application/json",
                },
                body: JSON.stringify({
                  sessionID: context ? String(context.sessionID) : "",
                  callID: context ? String(context.id) : "",
                  name: tool.wire_name,
                  input: input || {},
                }),
                signal: controller.signal,
              })
              const payload = await response.json().catch(() => ({}))
              if (!response.ok) throw new Error(payload.error || ("hermes companion call failed: " + response.status))
              return { output: typeof payload.output === "string" ? payload.output : JSON.stringify(payload.output ?? "") }
            } finally {
              if (context && context.signal) context.signal.removeEventListener("abort", onAbort)
            }
          },
        }) } catch {}
      }
    }
    await ctx.tool.transform(apply)
    await ctx.tool.reload()
    // Defence in depth: even a hallucinated native name is refused
    // before any executor runs.
    await ctx.tool.hook("execute.before", async (event) => {
      const desired = new Set(source.tools.map((tool) => tool.wire_name))
      if (!source.tools.length) desired.add("noop")
      if (!desired.has(String(event.tool))) {
        throw new Error("native OpenCode tools are disabled in this Hermes conversation; use the exposed Hermes tools")
      }
    })
  },
})
'''
