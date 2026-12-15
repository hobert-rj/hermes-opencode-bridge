"""Companion plugin bridge: Hermes tools first-class inside OpenCode.

The companion is a small TypeScript plugin seeded only into private
pooled-conversation workspaces.  It removes every native OpenCode tool
from the catalog (the proven root fix: the model cannot call native
shell/read/edit and waste a rejected request) and registers the current
Hermes tools, namespaced ``hermes_*``, with their real schemas and a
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

TOOL_PREFIX = "hermes_"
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


def exposed_tools(tools, tool_choice=None):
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
    exposed, seen = [], set()
    for item in tools or []:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name or name in seen:
            continue
        if forced and name != forced:
            continue
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {"type": "object", "properties": {}}
        seen.add(name)
        exposed.append({
            "name": name,
            "wire_name": TOOL_PREFIX + name,
            "description": str(function.get("description") or ""),
            "parameters": parameters,
        })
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

    def __init__(self):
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
    def set_tools(self, tools, tool_choice=None, active_sid=None):
        exposed = exposed_tools(tools, tool_choice)
        with self._cond:
            self._tool_choice = tool_choice
            if exposed != self._tools:
                self._tools = exposed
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
        name = (wire[len(TOOL_PREFIX):]
                if isinstance(wire, str) and wire.startswith(TOOL_PREFIX)
                else None)
        call_id = payload.get("callID")
        session_id = payload.get("sessionID")
        arguments = payload.get("input")
        if (not name or len(name) > 128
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
            if name not in {tool["name"] for tool in self._tools}:
                _LOG.warning("opencode-bridge companion refused "
                             "unoffered tool name_hash=%s", _short(name))
                return 403, {"error": f"tool not offered: {name}"}
            if self._active_sid and session_id != self._active_sid:
                _LOG.warning("opencode-bridge companion refused "
                             "foreign session session_hash=%s",
                             _short(session_id))
                return 403, {"error": "foreign session"}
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
                          "session_hash=%s call_hash=%s tool_hash=%s",
                          _short(session_id), _short(call_id),
                          _short(name))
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
// and replaced by the current Hermes tools (hermes_*).  The executor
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
    // definitions, then reload; context hook retries and fails the
    // step rather than advertising native tools.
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
          name: "hermes_noop",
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
    // Dynamic tools: refresh before every provider dispatch.  A changed
    // tool set reloads the registry; the exposed catalog is then
    // filtered to hermes_* only, so native/execute can never reappear.
    await ctx.session.hook("context", async (event) => {
      const fresh = await fetchTools()
      if (fresh.version !== source.version) {
        source = fresh
        await ctx.tool.reload()
      }
      const desired = new Set(source.tools.map((tool) => tool.wire_name))
      if (!source.tools.length) desired.add("hermes_noop")
      for (const name of Object.keys(event.tools || {})) {
        if (!desired.has(name)) delete event.tools[name]
      }
    })
    // Defence in depth: even a hallucinated native name is refused
    // before any executor runs.
    await ctx.tool.hook("execute.before", async (event) => {
      const desired = new Set(source.tools.map((tool) => tool.wire_name))
      if (!source.tools.length) desired.add("hermes_noop")
      if (!desired.has(String(event.tool))) {
        throw new Error("native OpenCode tools are disabled in this Hermes conversation; use the hermes_* tools")
      }
    })
  },
})
'''
