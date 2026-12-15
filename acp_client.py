"""Small ACP v1 stdio client, independent of Hermes's private implementation.

The operator selects the OpenCode CLI (or its Windows batch launcher). All host
work is returned as remote tool calls; this module never executes model tools.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import ntpath
import os
import posixpath
import re
import queue
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid

from .constants import BASE_URL, DEFAULT_MODEL, EFFORT_PROBE_BUDGET_SECONDS, FALLBACK_MODELS, MAX_EFFORT_PROBES, REASONING_EFFORTS, VERSION, WORKSPACE, decode_model_id, encode_model_id, opencode_command
from .launcher import ProcessTree

BRIDGE_MODE = "build"
MAX_FRAME = 4 * 1024 * 1024
OPEN_TAG, CLOSE_TAG = "<hermes_tool_call>", "</hermes_tool_call>"
CONTRACT = (
    "REMOTE TOOL PROTOCOL: This conversation belongs to Hermes, not OpenCode. "
    "All tools described below are REMOTE Hermes tools. To request one, emit ONLY "
    '<hermes_tool_call>{"id":"unique_call_id","type":"function","function":'
    '{"name":"tool_name","arguments":"{...}"}}</hermes_tool_call> as your final TEXT response. '
    "arguments must be a JSON object encoded as a JSON string. The envelope must be your ENTIRE "
    "response: no reasoning, planning, or narration text before or after it. Stop after requesting the tool; "
    "Hermes executes it AFTER your response and supplies the result in the next transcript. "
    "Do NOT use native OpenCode tools, shell, files, skills, or subagents: those are blocked. "
    "A blocked native tool does not mean the corresponding remote Hermes tool is unavailable. "
    "Do not claim an action happened before a real tool result exists. If the transcript "
    "already contains the needed tool result, answer from it. If no tool is needed, answer normally."
)
# Only infrastructure/non-secret behavior values are forwarded. In particular,
# no HERMES_*, vendor API keys, tokens, inline OpenCode configuration or YOLO
# settings from the parent are inherited. The CLI owns its normal login in HOME.
CHILD_ENV_NAMES = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
    "SYSTEMROOT", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "HOMEDRIVE", "HOMEPATH",
    "TMPDIR", "TEMP", "TMP",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR",
    "LANG", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "TZ", "TERM",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
})


def _sanitize_vendor_error(error):
    """Short, secret-free vendor error text for user-facing failures."""
    parts = []
    def collect(value, depth=0):
        if depth > 3 or len(parts) >= 4:
            return
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
        elif isinstance(value, dict):
            for key in ("message", "code", "type", "name", "status", "detail"):
                if key in value:
                    collect(value[key], depth + 1)
            if "data" in value:
                collect(value["data"], depth + 1)
    collect(error if isinstance(error, dict) else {})
    text = " | ".join(dict.fromkeys(parts))
    text = re.sub(r"https?://\S+", "[url]", text)
    text = re.sub(r"(?i)\b(bearer|api[_-]?key|token|secret|password)\b\s*[:=]?\s*\S+", r"\1 [redacted]", text)
    text = re.sub(r"\b(?:github_pat_|ghp_|sk-|xox[baprs]-)[A-Za-z0-9_\-]{8,}", "[redacted]", text)
    text = re.sub(r"\b[A-Za-z0-9_\-]{40,}\b", "[redacted]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:300]


class Record(SimpleNamespace):
    """Structural OpenAI-compatible result with no SDK dependency."""
    def model_dump(self, *, exclude_none=False, **kwargs):
        def dump(value):
            if isinstance(value, SimpleNamespace):
                return {key: dump(item) for key, item in vars(value).items()
                        if not (exclude_none and item is None)}
            if isinstance(value, list):
                return [dump(item) for item in value]
            if isinstance(value, dict):
                return {key: dump(item) for key, item in value.items()}
            return value
        return dump(self)


def child_environment():
    return {key: value for key, value in os.environ.items() if key in CHILD_ENV_NAMES}


def _bridge_data_home(env=None, platform=None):
    """Durable per-user data dir for bridge workspaces.

    OpenCode derives project identity from the session cwd, so the
    workspace must be a stable home-tree path per conversation, not a
    shared plugin directory (one project bucket for every chat) and not
    /tmp (swept/archived, first-seen state hard to reason about).
    """
    env = os.environ if env is None else env
    platform = sys.platform if platform is None else platform
    # Path semantics must follow the target platform, not the host
    # running this code: host os.path is ntpath on Windows, where
    # (Python >= 3.13) isabs("/xdg") is False, which would wrongly
    # reject an absolute POSIX XDG_DATA_HOME for a linux/darwin target.
    path = ntpath if platform.startswith("win") else posixpath
    xdg = env.get("XDG_DATA_HOME", "")
    if xdg and path.isabs(xdg):
        return path.join(xdg, "opencode-bridge")
    home = env.get("HOME") or env.get("USERPROFILE") or os.path.expanduser("~")
    if platform.startswith("win"):
        base = env.get("LOCALAPPDATA") or env.get("APPDATA") or path.join(home, "AppData", "Local")
        return path.join(base, "opencode-bridge")
    if platform == "darwin":
        return path.join(home, "Library", "Application Support", "opencode-bridge")
    return path.join(home, ".local", "share", "opencode-bridge")


def effective_timeout(value):
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        values = [getattr(value, key, None) for key in ("read", "write", "connect", "pool")]
        seconds = max((float(item) for item in values if isinstance(item, (int, float))), default=900.0)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("ACP timeout must be a finite positive number of seconds")
    return seconds


def options(option):
    """ACP select options can be flat or grouped. Never normalize model IDs."""
    result = []
    for item in option.get("options") or []:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("value"), str):
            result.append(item["value"])
        elif isinstance(item.get("options"), list):
            result.extend(child["value"] for child in item["options"]
                          if isinstance(child, dict) and isinstance(child.get("value"), str))
    return result


def config_option(session, category, required=None):
    candidates = [item for item in session.get("configOptions") or []
                  if isinstance(item, dict) and isinstance(item.get("id"), str)
                  and (item.get("id") == category or item.get("category") == category)]
    for item in candidates:
        if required is None or required in options(item):
            return item
    offered = sorted({value for item in candidates for value in options(item)})
    raise RuntimeError(f"OpenCode ACP required {category} {required!r} was not advertised; offered={offered!r}. No prompt was sent.")


def selected_value(result, config_id):
    return next((item.get("currentValue") for item in (result or {}).get("configOptions", [])
                 if isinstance(item, dict) and item.get("id") == config_id), None)


# Low-to-high ladder used to clamp a Hermes effort onto the variants a model
# advertises over ACP. `default` is OpenCode's own level, not a Hermes level.
_EFFORT_LADDER = (*REASONING_EFFORTS, "ultra")


def effort_option(session):
    """The session's thought_level select, or None when the model in force
    has no variants (OpenCode only advertises `effort` for those)."""
    for item in (session or {}).get("configOptions") or []:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and (
                item.get("id") == "effort" or item.get("category") == "thought_level"):
            return item
    return None


def clamp_effort(requested, offered):
    """Map a Hermes reasoning effort onto advertised ACP variant values.

    Returns the variant to send, or None to leave OpenCode's default alone
    (nothing requested, or the model advertises no usable variant).
    Exact match wins; otherwise the nearest weaker advertised level, else
    the weakest advertised one — so `xhigh`/`ultra` land on `max` for a
    low/high/max model and `medium` lands on `low`, never escalating.
    `none` (thinking off) uses a literal `none` variant when offered,
    else the weakest variant.
    """
    if not isinstance(requested, str):
        return None
    requested = requested.strip().lower()
    if not requested or requested == "default":
        return None
    variants = [value for value in offered if value != "default"]
    if not variants:
        return None
    if requested in variants:
        return requested
    if requested not in _EFFORT_LADDER:
        return None
    ranked = [value for value in variants if value in _EFFORT_LADDER]
    if not ranked:
        return None
    # Hermes' top two levels both mean "as much as this model has" when the
    # model's own top variant is `max` (e.g. low/high/max free models).
    if requested in ("xhigh", "ultra") and "max" in ranked:
        return "max"
    weaker = [value for value in ranked
              if _EFFORT_LADDER.index(value) < _EFFORT_LADDER.index(requested)]
    if weaker:
        return max(weaker, key=_EFFORT_LADDER.index)
    return min(ranked, key=_EFFORT_LADDER.index)


def requested_effort(kwargs):
    """Hermes effort from a chat-completions call, in any shape core sends:
    top-level `reasoning_effort` (profile extras), or the nested
    `extra_body.reasoning` dict auxiliary calls use. None = unset."""
    effort = kwargs.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip():
        return effort.strip().lower()
    extra = kwargs.get("extra_body")
    reasoning = extra.get("reasoning") if isinstance(extra, dict) else None
    if isinstance(reasoning, dict):
        if reasoning.get("enabled") is False:
            return "none"
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort.strip():
            return effort.strip().lower()
    return None


def render_content(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if any(isinstance(item, dict) and item.get("type") not in (None, "text", "input_text", "output_text") for item in content):
            raise ValueError("OpenCode Bridge is text-only; image/audio attachments are not forwarded")
        return "\n".join(item if isinstance(item, str) else str(item.get("text", ""))
                         for item in content if isinstance(item, (str, dict)))
    return json.dumps(content, ensure_ascii=False)


def render_prompt(messages, tools=None, tool_choice=None):
    parts = [CONTRACT]
    if tools:
        parts.append("Remote Hermes tools (OpenAI function schemas):\n" + json.dumps(tools, ensure_ascii=False))
    if tool_choice is not None:
        parts.append("Remote tool choice: " + json.dumps(tool_choice, ensure_ascii=False))
    parts.append("Conversation transcript:")
    for message in messages or []:
        role = str(message.get("role", "context"))
        label = role.capitalize()
        if role == "tool":
            label += " result for " + str(message.get("tool_call_id", "unknown"))
        content = render_content(message.get("content"))
        if content:
            parts.append(label + ":\n" + content)
        if message.get("tool_calls"):
            parts.append("Assistant's prior remote tool requests:\n" + json.dumps(message["tool_calls"], ensure_ascii=False))
    parts.extend(["Continue from the latest user request, using actual tool results already in the transcript.", CONTRACT])
    return "\n\n".join(parts)


def _canonical_messages(messages):
    return [json.dumps({k: m.get(k) for k in ("role", "content", "tool_calls", "tool_call_id")},
                        sort_keys=True, ensure_ascii=False, default=str)
            for m in messages or []]


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def render_delta(messages, tools=None, tool_choice=None):
    """Delta prompt for a reused ACP session: contract/transcript already
    live in the session; only new messages travel. Updated tool schemas
    travel only when they changed; tool_choice is per-call."""
    parts = ["Continue the same Hermes conversation. Remote tool protocol unchanged: "
             "emit <hermes_tool_call> envelope as your ENTIRE final TEXT to request a Hermes tool, "
             "with no reasoning/planning/narration text around it; native OpenCode tools stay blocked."]
    if tools is not None:
        parts.append("Updated remote Hermes tools (OpenAI function schemas):\n" + json.dumps(tools, ensure_ascii=False))
    if tool_choice is not None:
        parts.append("Remote tool choice: " + json.dumps(tool_choice, ensure_ascii=False))
    for message in messages or []:
        role = str(message.get("role", "context"))
        label = role.capitalize()
        if role == "tool":
            label += " result for " + str(message.get("tool_call_id", "unknown"))
        content = render_content(message.get("content"))
        if content:
            parts.append(label + ":\n" + content)
        if message.get("tool_calls"):
            parts.append("Assistant's prior remote tool requests:\n" + json.dumps(message["tool_calls"], ensure_ascii=False))
    return "\n\n".join(parts)


# Some models emit DSML-style wrappers (e.g. <｜DSML｜invoke ...> JSON
# </｜DSML｜parameter>) instead of the Hermes envelope, or mangle the
# closing tag. Repair only when a wrapper marker is present and the JSON
# body validates against advertised tools; bare JSON in prose never runs.
_DSML_MARKER = re.compile(r"<[^>\n]{0,80}DSML[^>\n]{0,80}>", re.IGNORECASE)
_CLOSING_JUNK = re.compile(
    r"(?:\s*</?[^>\n]{0,80}(?:DSML|parameter|invoke|function_calls|tool_call)[^>\n]{0,80}>)+",
    re.IGNORECASE)


def _decode_arguments(arguments):
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        text = arguments.strip()
        try:
            return json.loads(text)
        except ValueError:
            decoded, _ = json.JSONDecoder().raw_decode(text)
            return decoded
    return arguments


def _repair_unescaped_arguments(text, body_start):
    """Repair a wrapper body whose arguments string contains unescaped
    inner JSON quotes, e.g. "arguments": "{"command":"ls"}" — invalid
    outer JSON, but the inner object itself is well-formed. Extract
    id/type/name from before the arguments key, raw-decode only the
    inner object, and require a clean wrapper tail after it. Returns
    (body, end) or None; caller still validates tool/advertising."""
    segment = text[body_start:]
    key = re.search(r'"arguments"\s*:\s*"?\s*\{', segment)
    if not key:
        return None
    head = segment[:key.start()]
    name = re.search(r'"name"\s*:\s*"([^"]+)"', head)
    if not name:
        return None
    type_match = re.search(r'"type"\s*:\s*"([^"]+)"', head)
    if type_match and type_match.group(1) != "function":
        return None
    id_match = re.search(r'"id"\s*:\s*"([^"]*)"', head)
    inner_start = body_start + key.end() - 1
    try:
        arguments, consumed = json.JSONDecoder().raw_decode(text[inner_start:])
    except ValueError:
        return None
    if not isinstance(arguments, dict):
        return None
    end = inner_start + consumed
    tail = re.match(r'\s*"?\s*(?:\}\s*){0,2}', text[end:])
    end += tail.end()
    body = {"type": "function",
            "function": {"name": name.group(1), "arguments": arguments}}
    if id_match:
        body["id"] = id_match.group(1)
    return body, end


def parse_tool_calls(text, tools=None, tool_choice=None):
    allowed = {item["function"]["name"] for item in tools or []
               if isinstance(item, dict) and isinstance(item.get("function"), dict)
               and isinstance(item["function"].get("name"), str)}
    calls, prose, cursor, seen = [], [], 0, set()
    while True:
        open_at = text.find(OPEN_TAG, cursor)
        dsml = _DSML_MARKER.search(text, cursor)
        dsml_at = dsml.start() if dsml else -1
        # Closing-only DSML junk after a bare body (no opening marker)
        # is still a wrapper signal: body starts at the last call-shaped
        # object before the junk. Bare JSON without junk never reaches
        # here, so prose JSON still cannot dispatch.
        if dsml and text[dsml_at:dsml_at + 2] == "</":
            bodies = list(re.finditer(r'\{\s*"(?:id|type|name|function)"\s*:',
                                      text[cursor:dsml_at]))
            for match in bodies:
                candidate = cursor + match.start()
                try:
                    json.JSONDecoder().raw_decode(text[candidate:])
                    dsml_at = candidate
                    break
                except ValueError:
                    if _repair_unescaped_arguments(text, candidate) is not None:
                        dsml_at = candidate
                        break
            else:
                if bodies:
                    dsml_at = cursor + bodies[-1].start()
        candidates = [(pos, kind) for pos, kind in
                      ((open_at, "envelope"), (dsml_at, "dsml")) if pos >= 0]
        if not candidates:
            prose.append(text[cursor:])
            break
        start, kind = min(candidates)
        prose.append(text[cursor:start])
        if kind == "envelope":
            body_start = start + len(OPEN_TAG)
        elif text[start:start + 1] == "{":
            body_start = start
        else:
            brace = text.find("{", start)
            if brace < 0:
                raise ValueError("Incomplete remote tool-call envelope; no tool was dispatched")
            body_start = brace
        body_start += len(text[body_start:]) - len(text[body_start:].lstrip())
        try:
            body, consumed = json.JSONDecoder().raw_decode(text[body_start:])
            end = body_start + consumed
        except ValueError:
            repaired = _repair_unescaped_arguments(text, body_start)
            if repaired is None:
                raise ValueError("Incomplete remote tool-call envelope; no tool was dispatched") from None
            body, end = repaired
        rest = text[end:]
        stripped = rest.lstrip()
        end += len(rest) - len(stripped)
        if text.startswith(CLOSE_TAG, end):
            end += len(CLOSE_TAG)
        else:
            junk = _CLOSING_JUNK.match(text, end)
            if junk:
                end = junk.end()
            elif kind == "envelope" and stripped:
                # Complete JSON but unrecognised trailing content where the
                # closing tag belongs: refuse rather than guess.
                raise ValueError("Incomplete remote tool-call envelope; no tool was dispatched")
            # EOF right after complete JSON (truncated close) or DSML
            # wrapper: body validation below decides.
        function = body.get("function") if isinstance(body, dict) else None
        if not isinstance(function, dict) and isinstance(body, dict) and isinstance(body.get("name"), str):
            function = {"name": body["name"], "arguments": body.get("arguments", "{}")}
        if (not isinstance(body, dict) or body.get("type") not in (None, "function")
                or not isinstance(function, dict) or function.get("name") not in allowed):
            raise ValueError("Unadvertised or invalid remote tool call; no tool was dispatched")
        if tool_choice == "none":
            raise ValueError("Remote tool call violates tool_choice=none")
        if isinstance(tool_choice, dict) and function["name"] != (tool_choice.get("function") or {}).get("name"):
            raise ValueError("Remote tool call violates the selected function")
        try:
            decoded = _decode_arguments(function.get("arguments", "{}"))
        except ValueError:
            raise ValueError("Remote tool arguments must be a JSON object") from None
        if not isinstance(decoded, dict):
            raise ValueError("Remote tool arguments must be a JSON object")
        call_id = body.get("id", "acp_" + uuid.uuid4().hex)
        if not isinstance(call_id, str) or not call_id.strip() or call_id in seen:
            raise ValueError("Remote tool IDs must be nonempty and unique")
        seen.add(call_id)
        calls.append(Record(id=call_id, type="function", call_id=call_id, response_item_id=None,
                            function=Record(name=function["name"], arguments=json.dumps(decoded, ensure_ascii=False))))
        cursor = end
    return calls, "\n".join(part.strip() for part in prose if part.strip())


class _Connection:
    """One opencode acp subprocess + one ACP session. Reusable across
    prompts (pool) or one-shot (discovery/aux)."""
    def __init__(self, client, timeout_seconds, workspace=None, owned_workspace=False):
        if client._cancelled.is_set():
            raise RuntimeError("OpenCode ACP request was cancelled")
        self.client = client
        # Unique cwd per conversation: OpenCode derives project identity
        # (and free-limit bucketing) from the directory, so one shared
        # plugin workspace makes every Hermes chat collide in a single
        # project. The template workspace only supplies opencode.json.
        self.workspace = workspace or client.workspace
        self.owned_workspace = owned_workspace
        self.sid = None
        self.dead = False
        self._closed = False
        try:
            self.owner = ProcessTree(client.command, client.args, cwd=self.workspace, env=child_environment())
        except OSError as exc:
            self._cleanup_workspace()
            raise RuntimeError(f"Could not launch/contain OpenCode ACP executable {client.command!r}; "
                               "check its installation or set HERMES_OPENCODE_ACP_COMMAND to its absolute path") from exc
        self.proc = self.owner.proc
        with client._lock:
            client._processes.add(self.owner)
            client.is_closed = False
        self.inbox = queue.Queue()
        self.sequence = 0
        self.dead = False
        def pump():
            try:
                while True:
                    line = self.proc.stdout.readline(MAX_FRAME + 1)
                    if not line:
                        self.inbox.put(RuntimeError("OpenCode ACP exited before replying"))
                        return
                    if len(line) > MAX_FRAME:
                        raise ValueError("OpenCode ACP response exceeded the frame limit")
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        raise ValueError("OpenCode ACP emitted a non-object frame")
                    self.inbox.put(message)
            except Exception as exc:
                self.inbox.put(exc)
        def discard_stderr():
            while self.proc.stderr.read(4096):
                pass
        self.readers = [threading.Thread(target=pump, daemon=True),
                        threading.Thread(target=discard_stderr, daemon=True)]
        for reader in self.readers:
            reader.start()
        try:
            self.request("initialize", {"protocolVersion": 1,
                    "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
                    "clientInfo": {"name": "hermes-opencode-bridge", "version": VERSION}}, timeout_seconds)
            self.session = self.request("session/new", {"cwd": self.workspace, "mcpServers": []}, timeout_seconds)
            if not isinstance(self.session.get("sessionId"), str) or not self.session["sessionId"]:
                raise RuntimeError("OpenCode ACP did not return a session ID")
            self.sid = self.session["sessionId"]
        except BaseException:
            self.close()
            raise

    def send(self, message):
        if self.client._cancelled.is_set():
            raise RuntimeError("OpenCode ACP request was cancelled")
        wire = json.dumps(message, ensure_ascii=False)
        if len(wire.encode("utf-8")) > MAX_FRAME:
            raise ValueError("OpenCode ACP request exceeded the frame limit")
        self.proc.stdin.write(wire + "\n")
        self.proc.stdin.flush()

    def request(self, method, params, timeout_seconds, *, text_parts=None, reasoning_parts=None):
        if self.dead or self.proc.poll() is not None:
            self.dead = True
            raise RuntimeError("OpenCode ACP exited before replying")
        deadline = time.monotonic() + effective_timeout(timeout_seconds)
        self.sequence += 1
        rid = self.sequence
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        while time.monotonic() < deadline:
            if self.client._cancelled.is_set():
                raise RuntimeError("OpenCode ACP request was cancelled")
            try:
                message = self.inbox.get(timeout=min(0.1, max(0.001, deadline - time.monotonic())))
            except queue.Empty:
                continue
            if isinstance(message, BaseException):
                self.dead = True
                raise RuntimeError(str(message)) from message
            if isinstance(message.get("method"), str):
                OpenCodeBridgeClient._server_message(message, self.send, text_parts, reasoning_parts)
                continue
            if message.get("id") != rid:
                continue
            if "error" in message:
                error = message.get("error") or {}
                code = error.get("code", "unknown")
                detail = _sanitize_vendor_error(error)
                raise RuntimeError(f"OpenCode ACP {method} failed (code {code})" + (f": {detail}" if detail else ""))
            return message.get("result") or {}
        raise TimeoutError(f"OpenCode ACP timed out during {method}")

    def _cleanup_workspace(self):
        if getattr(self, "owned_workspace", False):
            shutil.rmtree(self.workspace, ignore_errors=True)
            # Prune now-empty <profile-hash>/ and data-home parents;
            # rmdir fails harmlessly while siblings are still active.
            parent = os.path.dirname(self.workspace)
            for _ in range(2):
                try:
                    os.rmdir(parent)
                except OSError:
                    break
                parent = os.path.dirname(parent)
            self.owned_workspace = False

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        # Delete the ACP session so bridge chats do not accumulate in
        # OpenCode's GUI/database. Best-effort: a dead/cancelled process
        # cannot answer, and cleanup must never mask the real result.
        if getattr(self, "sid", None) and not self.dead and self.proc.poll() is None:
            for method in ("session/close", "session/delete"):
                try:
                    self.request(method, {"sessionId": self.sid}, 3)
                except Exception:
                    pass
        self.dead = True
        try:
            self.owner.stop()
            self.owner.close()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.owner.stop(force=True)
                self.proc.wait(timeout=2)
            for reader in self.readers:
                reader.join(timeout=1)
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                stream.close()
        except Exception:
            pass
        self._cleanup_workspace()
        with self.client._lock:
            self.client._processes.discard(self.owner)
            if not self.client._processes:
                self.client.is_closed = True


_FORK_SIGNATURES = (
    "Review the conversation above and consider saving to memory",
    "Review the conversation above and update the skill library",
    "Review the conversation above and update two things",
    "Answer ONLY the side question, using the conversation above as context",
)

def _is_fork_request(messages):
    """Hermes cache-parity fork (bg-review/btw/refine): same scope/tools,
    snapshot + signature prompt. Must fork, never pollute main session."""
    for message in messages:
        if message.get("role") == "user":
            text = render_content(message.get("content"))
            if any(sig in text for sig in _FORK_SIGNATURES):
                return True
    return False


class _Pooled:
    def __init__(self, conn, model, effort, tools_hash=""):
        self.conn, self.model, self.effort = conn, model, effort
        self.tools_hash = tools_hash
        self.busy = False
        self.lock = threading.Lock()
        self.sent = []          # canonical messages already in session
        self.last_answer = ""
        self.last_used = time.monotonic()


# Module-global: Hermes creates a fresh client per request (shared=False),
# so the pool must outlive client instances. Bridge sees only ids +
# transcript (never Hermes commands): /new changes scope -> new pooled
# session naturally; undo/retry/compress diverge -> prefix rule resyncs.
# Background review / /btw / refine share scope+tools byte-identically
# (Hermes cache-parity fork), so they are detected by prompt signature
# and run on an ACP session/fork, never delta-appended to main.
_POOL = {}
_POOL_LOCK = threading.Lock()
_POOL_MAX = 8
_POOL_IDLE_SECONDS = 1800.0


def _pool_reap_locked(now=None):
    # Never close a session mid-prompt/fork: busy entries are skipped
    # even when idle-expired or over capacity (last_used is set at
    # prompt start, so a long prompt must not look idle).
    now = now or time.monotonic()
    for key in [k for k, v in _POOL.items()
                if not v.busy and now - v.last_used > _POOL_IDLE_SECONDS]:
        _POOL.pop(key).conn.close()
    while len(_POOL) > _POOL_MAX:
        idle = [k for k, v in _POOL.items() if not v.busy]
        if not idle:
            break
        oldest = min(idle, key=lambda k: _POOL[k].last_used)
        _POOL.pop(oldest).conn.close()


# Per-key creation locks: concurrent first calls for one conversation
# must not both spawn sessions/workspaces (sibling suffix dirs).
_CREATE_LOCKS = {}


def _create_lock(key):
    with _POOL_LOCK:
        return _CREATE_LOCKS.setdefault(key, threading.Lock())


class OpenCodeBridgeClient:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, *, command=None, args=None, acp_command=None, acp_args=None, **kwargs):
        self.command = acp_command or command or opencode_command()
        self.args = list(acp_args or args or ["acp"])
        self.workspace = str(WORKSPACE)
        self.base_url = BASE_URL
        self.chat = Record(completions=Record(create=self._create_chat_completion))
        self.is_closed = False
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._processes = set()

    def cancel(self):
        self._cancelled.set()
        self.is_closed = True
        with self._lock:
            processes = tuple(self._processes)
        for owner in processes:
            owner.stop()  # no waiting or closing another thread's descriptors

    def close(self):
        self.cancel()

    def _make_workspace(self, identity):
        """Durable workspace for one conversation/call, seeded with the
        bridge opencode.json (native-tool deny, no OpenCode compaction).

        Path: <data-home>/opencode-bridge/<profile-hash>/<scope-hash>/
        (identity is "<HERMES_HOME>|<scope...>"; stateless/discovery
        identities carry a uuid, so they are unique per call). One
        conversation = one OpenCode project, like a normal folder per
        task; the shared plugin workspace collided every chat into a
        single project whose free-limit bucket exhausted. Removed when
        the connection closes (session close/delete happens first)."""
        profile, _, scope = identity.partition("|")
        profile_hash = hashlib.sha256((profile or "default").encode()).hexdigest()[:12]
        scope_hash = hashlib.sha256((scope or identity).encode()).hexdigest()[:16]
        parent = os.path.join(_bridge_data_home(), profile_hash)
        os.makedirs(parent, exist_ok=True)
        path = os.path.join(parent, scope_hash)
        # Deterministic path, reused if a crash left it behind: sibling
        # suffix dirs accumulated as visible duplicate projects. Same-
        # scope concurrency is serialized by the pool/creation locks,
        # and stateless identities carry a uuid, so reuse is safe.
        os.makedirs(path, mode=0o700, exist_ok=True)
        template = os.path.join(self.workspace, "opencode.json")
        if os.path.isfile(template):
            shutil.copyfile(template, os.path.join(path, "opencode.json"))
        return path

    def _connect(self, timeout_seconds, identity):
        workspace = self._make_workspace(identity)
        try:
            return _Connection(self, timeout_seconds, workspace=workspace, owned_workspace=True)
        except BaseException:
            shutil.rmtree(workspace, ignore_errors=True)
            raise

    @contextmanager
    def _session(self, timeout_seconds, identity="discovery"):
        if self._cancelled.is_set():
            raise RuntimeError("OpenCode ACP request was cancelled")
        conn = self._connect(timeout_seconds,
                             os.environ.get("HERMES_HOME", "") + "|" + identity + "|" + uuid.uuid4().hex)
        try:
            yield conn.session, lambda m, p, **kw: conn.request(m, p, timeout_seconds, **kw)
        finally:
            conn.close()
            with self._lock:
                if not self._processes:
                    self.is_closed = True

    @staticmethod
    def _server_message(message, send, text_parts, reasoning_parts):
        method = message["method"]
        if method == "session/update":
            update = (message.get("params") or {}).get("update") or {}
            kind = update.get("sessionUpdate")
            if kind in ("tool_call", "tool_call_update"):
                # Notification only: native execution stays blocked by the
                # workspace deny policy, cancelled permission requests, and
                # refused file/terminal operations below. Aborting here
                # kills the whole request when the model merely tries a
                # native tool before falling back to text/envelope.
                return
            sink = {"agent_message_chunk": text_parts, "agent_thought_chunk": reasoning_parts}.get(kind)
            content = update.get("content") or {}
            if sink is not None and isinstance(content, dict) and isinstance(content.get("text"), str):
                sink.append(content["text"])
            return
        if "id" not in message:
            return
        response = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "session/request_permission":
            response["result"] = {"outcome": {"outcome": "cancelled"}}
        else:
            response["error"] = {"code": -32601, "message": "Native file, terminal and other ACP client operations are unavailable"}
        send(response)

    def list_models(self, *, timeout_seconds=15.0):
        """Every model in the live OpenCode CLI catalog (free and paid),
        Hermes-encoded, fallback snapshot order first."""
        with self._session(timeout_seconds) as (session, _):
            offered = [encode_model_id(m) for m in options(config_option(session, "model"))]
            return ([m for m in FALLBACK_MODELS if m in offered]
                    + [m for m in offered if m not in FALLBACK_MODELS])

    def list_models_with_efforts(self, *, timeout_seconds=30.0):
        """Live (models, {model: effort variants}, {model: label}) from OpenCode.

        Every catalog model is listed. Effort variants belong to the model
        in force, so models are selected in turn (no prompt is ever sent)
        and their advertised `effort` option is read back — but probing is
        capped (MAX_EFFORT_PROBES) and time-boxed, opencode/* first,
        because an authenticated account can list hundreds of models.
        Unprobed models map to no entry: still listed and usable, just no
        thinking picker until a later refresh probes them. This is the
        runtime source for the Desktop thinking picker; the constants
        snapshot is only an offline fallback.
        """
        with self._session(timeout_seconds) as (session, request):
            sid = session["sessionId"]
            model_option = config_option(session, "model")
            labels = {encode_model_id(item.get("value")): item.get("name")
                      for item in model_option.get("options") or []
                      if isinstance(item, dict) and item.get("name")}
            offered = [encode_model_id(m) for m in options(model_option)]
            models = ([m for m in FALLBACK_MODELS if m in offered]
                      + [m for m in offered if m not in FALLBACK_MODELS])
            probe_order = ([m for m in models if m.startswith("opencode__")]
                           + [m for m in models if not m.startswith("opencode__")])
            efforts = {}
            deadline = time.monotonic() + EFFORT_PROBE_BUDGET_SECONDS
            for model in probe_order[:MAX_EFFORT_PROBES]:
                if time.monotonic() > deadline:
                    break
                canonical = decode_model_id(model)
                try:
                    result = request("session/set_config_option",
                                     {"sessionId": sid, "configId": "model",
                                      "value": canonical})
                except RuntimeError:
                    continue  # catalog churn: listed but not selectable
                if selected_value(result, "model") != canonical:
                    continue
                option = effort_option(result)
                variants = tuple(v for v in options(option) if v != "default") if option else ()
                # Exact advertised variants only; no synthetic "none"
                # (thinking-off is Hermes' own toggle, clamped at prompt).
                efforts[model] = variants
            return models, efforts, labels

    def _configure(self, conn, model, effort, timeout_seconds, sid=None):
        """Confirm mode+exact model+effort on a session before any prompt.
        Works on the pooled session itself (model/effort switch in place
        via set_config_option) or on a fork sid."""
        session, sid = conn.session, sid or conn.sid
        mode = config_option(session, "mode", BRIDGE_MODE)
        chosen = config_option(session, "model", model)
        confirmed = session
        for option, value in ((mode, BRIDGE_MODE), (chosen, model)):
            result = conn.request("session/set_config_option",
                                  {"sessionId": sid, "configId": option["id"], "value": value}, timeout_seconds)
            if selected_value(result, option["id"]) != value:
                raise RuntimeError(f"OpenCode did not confirm requested {option['id']}={value!r}; no prompt was sent")
            confirmed = result
        option = effort_option(confirmed)
        if option is None and not confirmed.get("configOptions"):
            option = effort_option(session)
        variant = clamp_effort(effort, options(option)) if option else None
        if variant is not None and selected_value(confirmed, option["id"]) != variant:
            result = conn.request("session/set_config_option",
                                  {"sessionId": sid, "configId": option["id"], "value": variant}, timeout_seconds)
            if selected_value(result, option["id"]) != variant:
                raise RuntimeError(f"OpenCode did not confirm requested {option['id']}={variant!r} "
                                   f"(Hermes reasoning effort {effort!r}); no prompt was sent")
        return variant

    @staticmethod
    def _prompt_on(conn, prompt, timeout_seconds, sid=None):
        text, reasoning = [], []
        conn.request("session/prompt", {"sessionId": sid or conn.sid, "prompt": [{"type": "text", "text": prompt}]},
                     timeout_seconds, text_parts=text, reasoning_parts=reasoning)
        answer = "".join(text)
        if not answer.strip():
            raise RuntimeError("OpenCode returned no assistant text; not treating this as success")
        return answer, "".join(reasoning)

    def _run_prompt(self, prompt, *, model, timeout_seconds, effort=None):
        canonical = decode_model_id(model)
        if not canonical:
            raise ValueError(f"OpenCode Bridge cannot parse model id: {model!r}")
        conn = self._connect(timeout_seconds,
                             os.environ.get("HERMES_HOME", "") + "|stateless|" + uuid.uuid4().hex)
        try:
            self._configure(conn, canonical, effort, timeout_seconds)
            return self._prompt_on(conn, prompt, timeout_seconds)
        finally:
            conn.close()

    def _run_forked(self, pooled, delta, timeout_seconds, model=None, effort=None):
        """ACP session/fork from main: warm prefix/affinity, main intact."""
        conn = pooled.conn
        forked = conn.request("session/fork", {"sessionId": conn.sid, "cwd": conn.workspace, "mcpServers": []}, timeout_seconds)
        fork_sid = forked.get("sessionId")
        if not fork_sid:
            raise RuntimeError("OpenCode ACP fork returned no session ID")
        try:
            if model and (decode_model_id(model) != pooled.model or effort != pooled.effort):
                self._configure(conn, decode_model_id(model), effort, timeout_seconds, sid=fork_sid)
            return self._prompt_on(conn, render_delta(delta), timeout_seconds, sid=fork_sid)
        finally:
            for method in ("session/close", "session/delete"):
                try:
                    conn.request(method, {"sessionId": fork_sid}, min(timeout_seconds, 10))
                except Exception:
                    pass

    def _run_pooled_locked(self, pooled, key, *, model, canonical_model,
                           messages, incoming, tools, tool_choice,
                           timeout_seconds, effort):
        """Pooled session body; caller holds pooled.lock, busy=True."""
        delta = None
        if (not pooled.conn.dead and len(incoming) > len(pooled.sent)
                and incoming[:len(pooled.sent)] == pooled.sent):
            rest = list(messages[len(pooled.sent):])
            if rest and rest[0].get("role") == "assistant":
                said = render_content(rest[0].get("content")).strip()
                if said and pooled.last_answer.strip() and said not in pooled.last_answer and pooled.last_answer.strip() not in said:
                    rest = None  # divergent fork
                else:
                    rest = rest[1:]
            delta = rest
        if delta and _is_fork_request(delta):
            try:
                return self._run_forked(pooled, delta, timeout_seconds, model=model, effort=effort)
            except RuntimeError:
                if pooled.conn.dead:
                    raise
                # Fork unavailable: stateless full resend, never main.
                return self._run_prompt(render_prompt(messages, tools, tool_choice),
                                        model=model, timeout_seconds=timeout_seconds, effort=effort)
        if delta:
            tools_hash = _hash_json(tools)
            try:
                if canonical_model != pooled.model or effort != pooled.effort:
                    self._configure(pooled.conn, canonical_model, effort, timeout_seconds)
                    pooled.model, pooled.effort = canonical_model, effort
                answer, reasoning = self._prompt_on(
                    pooled.conn,
                    render_delta(delta,
                                 tools=tools if tools_hash != pooled.tools_hash else None,
                                 tool_choice=tool_choice),
                    timeout_seconds)
            except RuntimeError:
                if not pooled.conn.dead:
                    raise
                with _POOL_LOCK:
                    _POOL.pop(key, None)
                pooled.conn.close()
                # Dead process: full resend on a fresh session.
                return self._run_prompt(render_prompt(messages, tools, tool_choice),
                                        model=model, timeout_seconds=timeout_seconds, effort=effort)
            pooled.sent = incoming
            pooled.last_answer = answer
            pooled.tools_hash = tools_hash
            return answer, reasoning
        # Divergence / nothing new: stateless full resend, main intact.
        return self._run_prompt(render_prompt(messages, tools, tool_choice),
                                model=model, timeout_seconds=timeout_seconds, effort=effort)

    def _run_pooled(self, *, model, messages, tools, tool_choice, timeout_seconds, effort, scope):
        """Persistent session per conversation; delta prompts after first.

        Reuse only when incoming transcript extends exactly what the
        session already saw. Divergence (edit, compaction, undo) falls
        back to a stateless full resend and never pollutes main.
        Model/effort/tools/tool_choice are NOT in the pool key:
        switching reconfigures/updates the same ACP session in place,
        like OpenCode GUI, instead of spawning a new visible session
        (and sibling workspace) per change.
        """
        canonical_model = decode_model_id(model)
        if not canonical_model:
            raise ValueError(f"OpenCode Bridge cannot parse model id: {model!r}")
        key = (self.command, tuple(self.args), self.workspace,
               os.environ.get("HERMES_HOME", ""), scope)
        incoming = _canonical_messages(messages)
        with _POOL_LOCK:
            _pool_reap_locked()
            pooled = _POOL.get(key)
        if pooled is None:
            # Serialize first-call creation per conversation.
            with _create_lock(key):
                with _POOL_LOCK:
                    pooled = _POOL.get(key)
                if pooled is None:
                    conn = self._connect(timeout_seconds,
                                         os.environ.get("HERMES_HOME", "") + "|" + scope)
                    try:
                        self._configure(conn, canonical_model, effort, timeout_seconds)
                        answer, reasoning = self._prompt_on(
                            conn, render_prompt(messages, tools, tool_choice), timeout_seconds)
                    except BaseException:
                        conn.close()
                        raise
                    pooled = _Pooled(conn, canonical_model, effort, _hash_json(tools))
                    pooled.sent, pooled.last_answer = incoming, answer
                    with _POOL_LOCK:
                        _POOL[key] = pooled
                        _pool_reap_locked()
                    return answer, reasoning
        with pooled.lock:
            pooled.busy = True
            pooled.last_used = time.monotonic()
            try:
                return self._run_pooled_locked(
                    pooled, key, model=model, canonical_model=canonical_model,
                    messages=messages, incoming=incoming, tools=tools,
                    tool_choice=tool_choice, timeout_seconds=timeout_seconds,
                    effort=effort)
            finally:
                pooled.busy = False
                pooled.last_used = time.monotonic()

    def _create_chat_completion(self, *, model=None, messages=None, tools=None, tool_choice=None,
                                timeout=None, stream=False, **kwargs):
        model = model or DEFAULT_MODEL
        scope = kwargs.get("hermes_cache_scope_id") or kwargs.get("hermes_session_id")
        if scope:
            text, reasoning = self._run_pooled(
                model=model, messages=messages, tools=tools, tool_choice=tool_choice,
                timeout_seconds=effective_timeout(timeout),
                effort=requested_effort(kwargs), scope=str(scope))
        else:
            # Aux/stateless: no session identity from Hermes, never pooled.
            prompt = render_prompt(messages, tools, tool_choice)
            text, reasoning = self._run_prompt(prompt, model=model, timeout_seconds=effective_timeout(timeout),
                                               effort=requested_effort(kwargs))
        calls, content = parse_tool_calls(text, tools, tool_choice)
        if calls and content:
            # Contract says envelope-only; prose around it is planning/
            # narration the model leaked as message text. Keep it out of
            # assistant content (shown + replayed in history); preserve
            # it as reasoning instead of dropping it.
            reasoning = (reasoning + "\n" + content).strip() if reasoning else content
            content = ""
        message = Record(role="assistant", content=content, tool_calls=calls,
                         reasoning=reasoning or None, reasoning_content=reasoning or None, reasoning_details=None)
        result = Record(id="acp_" + uuid.uuid4().hex, object="chat.completion", created=int(time.time()), model=model,
                        choices=[Record(index=0, message=message, finish_reason="tool_calls" if calls else "stop")], usage=None)
        if not stream:
            return result
        deltas = [Record(index=index, id=call.id, type="function", function=call.function) for index, call in enumerate(calls)]
        delta = Record(role="assistant", content=content or None, tool_calls=deltas or None,
                       reasoning_content=reasoning or None, reasoning=reasoning or None)
        return [Record(id=result.id, model=model, created=result.created, choices=[Record(index=0, delta=delta,
                       finish_reason=result.choices[0].finish_reason)], usage=None)]


# Back-compat alias (pre-rename name).
OpenCodeFreeClient = OpenCodeBridgeClient
