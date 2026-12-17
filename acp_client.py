"""Small ACP v1 stdio client, independent of Hermes's private implementation.

The operator selects the OpenCode CLI (or its Windows batch launcher). All host
work is returned as remote tool calls; this module never executes model tools.
"""
from collections import deque
import contextvars
from contextlib import contextmanager
import hashlib
import logging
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

from .constants import BASE_URL, resolve_catalog, resolve_mode, DEFAULT_MODEL, FALLBACK_MODELS, REASONING_EFFORTS, VERSION, WORKSPACE, decode_model_id, encode_model_id, opencode_command
from .catalog_cache import cache_catalog, model_modalities, modality_supported
from .companion import PLUGIN_TS, CompanionServer, exposed_tools
from .launcher import ProcessTree

BRIDGE_MODE = "build"
_LOG = logging.getLogger("opencode_bridge")
# Seeded companion plugin carries a version stamp header, and each
# workspace a .hermes-bridge-version stamp file, so a stale seeded
# file (e.g. the pre-0.4.2 context-hook plugin left in a durable
# per-conversation workspace after a plugin update) is identifiable
# on disk and always overwritten when its content differs.
_PLUGIN_STAMP = (
    f"// hermes-opencode-bridge companion plugin v{VERSION}"
    " - seeded file, overwritten when content differs\n")
_VERSION_STAMP_FILE = ".hermes-bridge-version"


def _plugin_source():
    return _PLUGIN_STAMP + PLUGIN_TS.lstrip("\n")


def _write_if_differs(path, content):
    """Atomically write content only when the file differs.
    Returns True when written.  Identical content keeps the old
    mtime, so re-seeding a current workspace never churns files a
    live OpenCode subprocess may be watching."""
    data = content.encode("utf-8")
    try:
        with open(path, "rb") as fh:
            if fh.read() == data:
                return False
    except OSError:
        pass
    tmp = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return True
# No bridge-invented media/frame budget: Hermes prepares/shrinks
# attachments (vision data URLs capped there) and OpenCode owns
# request media budgeting (image/audio/video trigger-target windows
# plus learned provider limits in session/model-request.ts and
# media-limit.ts). The bridge forwards every attachment in the
# segment; OpenCode decides what the model request keeps.
# Bounded transport queues: a pooled connection sits idle between
# Hermes turns while its subprocess may keep emitting notifications.
# Idle notifications are dropped (never queued stale into the next
# prompt); during a request the pump applies pipe backpressure once
# the queued byte/item budget is full instead of growing without
# bound. Sends go through a writer thread so a full stdin pipe can
# never block a Hermes thread past its deadline/cancellation.
_INBOX_MAX_ITEMS = 1024
_INBOX_MAX_BYTES = 128 * 1024 * 1024
_SEND_QUEUE_MAX = 8
# Pending-delete flush budget per call: confirmed deletes clear,
# everything else stays pending (rotated) for a later flush.
_FLUSH_MAX_PER_CALL = 8
_FLUSH_BUDGET_SECONDS = 5.0
# Aux/stateless warm pool: bounded subprocess reuse + concurrency.
_AUX_POOL_LOCK = threading.Lock()
_AUX_POOL = []
_AUX_SEMAPHORE = threading.BoundedSemaphore(2)
_AUX_POOL_MAX = 2


def drain_aux_pool():
    """Stop warm aux subprocesses (atexit + tests): a warm conn
    left running keeps its workspace cwd busy, which Windows
    cannot delete, and leaks past gateway shutdown."""
    with _AUX_POOL_LOCK:
        conns, _AUX_POOL[:] = list(_AUX_POOL), []
    for conn in conns:
        try:
            conn.close()
        except Exception:
            pass


import atexit as _atexit
_atexit.register(drain_aux_pool)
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
            for key in ("message", "code", "type", "name", "errorName",
                        "status", "detail", "service"):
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


class _AcpRpcError(RuntimeError):
    """ACP JSON-RPC error preserving OpenCode structured data.

    Hermes classification reads status_code/body; errorName and
    retryAfterMs distinguish free-limit/rate-limit/quota/auth/
    context errors without guessing from message text.
    """
    def __init__(self, method, code, detail, data=None):
        self.method, self.code, self.detail = method, code, detail
        self.data = data if isinstance(data, dict) else {}
        status = self.data.get("status")
        self.status_code = (status if isinstance(status, int)
                            and not isinstance(status, bool) else None)
        self.error_name = self.data.get("errorName")
        # ACP authRequired (-32000, OpenCode error.ts
        # RequestError.authRequired) carries no structured data:
        # map it to the auth verdict Hermes classification expects
        # instead of an unclassified internal error.
        if code == -32000:
            if self.status_code is None:
                self.status_code = 401
            if not self.error_name:
                self.error_name = "provider.auth"
        retry = self.data.get("retryAfterMs")
        self.retry_after_ms = (
            retry if isinstance(retry, (int, float))
            and not isinstance(retry, bool)
            and math.isfinite(retry) and retry >= 0 else None)
        # Hermes retry_utils.provider_retry_after_seconds reads only
        # body.error.retry_after (seconds); retryAfterMs alone was
        # invisible to its cooldown logic. Keep both spellings.
        self.body = {"error": {"code": self.error_name or code,
                               "message": detail,
                               "status": self.status_code,
                               "retryAfterMs": self.retry_after_ms,
                               **({"retry_after": self.retry_after_ms / 1000.0}
                                  if self.retry_after_ms is not None
                                  else {})}}
        super().__init__(f"OpenCode ACP {method} failed (code {code})"
                         + (f": {detail}" if detail else ""))


class _ResumeTransient(RuntimeError):
    """session/resume failed for a reason that does not prove the
    session is gone. The persisted binding must be preserved and the
    turn failed for retry, never reseeded over an intact session."""


class _ForkPromptFailed(RuntimeError):
    """Fork prompt was dispatched and failed: a stateless retry would
    prompt a second time for one Hermes turn, so propagate instead."""


_GONE_RE = re.compile(
    r"not found|no such|does not exist|unknown session|"
    r"session[^.]{0,40}\b(deleted|gone|missing|expired)\b|"
    r"does not belong to cwd", re.IGNORECASE)  # no "invalid session": OpenCode error.ts never emits it


def _session_gone(exc, sid=None):
    """True only for OpenCode's session-not-found / cwd-mismatch
    error (cli/src/acp/error.ts: invalidParams with
    data={sessionId} and detail "session not found: <sid>", or
    "session <sid> does not belong to cwd: ...").  Configure also
    raises "model/effort/mode not found" with data={modelId} etc:
    those must never read as a stale session, or a model switch
    to a vanished model would reseed and mask the real error.
    A pooled session can go stale under a live subprocess (deleted
    in the GUI, pruned, pending-delete flushed by a sibling): ACP
    require() checks the subprocess's attached map, so configure/
    prompt/fork then fail exactly like resume does."""
    if not isinstance(exc, _AcpRpcError):
        return False
    data_sid = exc.data.get("sessionId")
    if sid is not None and data_sid not in (None, sid):
        return False
    detail = exc.detail or ""
    if data_sid and (sid is None or data_sid == sid):
        return bool(re.search(
            r"session not found|does not belong to cwd",
            detail, re.IGNORECASE))
    if sid:
        return bool(re.search(
            r"session not found: " + re.escape(sid) + r"\b|"
            r"session " + re.escape(sid) + r" does not belong to cwd",
            detail, re.IGNORECASE))
    return bool(re.search(
        r"session not found|does not belong to cwd",
        detail, re.IGNORECASE))


def _definitively_gone(exc, unsupported_ok=False):
    """True only when an ACP error proves the session does not exist.
    For resume, method-unsupported (-32601) also counts: the session
    is unreachable on this CLI either way. For delete it must not:
    unsupported delete means the session still exists. Timeouts,
    process exit, cancellation and other RPC errors are transient:
    the session record in OpenCode may be perfectly intact."""
    if not isinstance(exc, _AcpRpcError):
        return False
    if unsupported_ok and exc.code == -32601:
        return True
    detail = exc.detail or ""
    if "method" in detail.lower():
        return False  # "method not found" is not "session not found"
    return bool(_GONE_RE.search(detail))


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


class _Outcome(tuple):
    """(text, reasoning) plus native companion tool calls.

    Tuple shape keeps every existing caller/test unpacking intact;
    calls is empty for envelope/stateless turns and non-empty only
    when the companion parked native Hermes tool calls.  parked is
    the live _ParkedPrompt handle when the ACP prompt is still
    blocked in the companion executor awaiting Hermes results."""
    def __new__(cls, text, reasoning, calls=(), parked=None,
                usage=None, stop_reason=None):
        self = super().__new__(cls, (text, reasoning))
        self.text, self.reasoning = text, reasoning
        self.calls = list(calls)
        self.parked = parked
        self.usage = usage
        self.stop_reason = stop_reason
        return self


def _usage_record(raw):
    """OpenCode ACP usage -> Hermes Chat Completions usage.

    OpenCode input excludes cache buckets; Hermes prompt_tokens
    includes them. OpenCode output is VISIBLE output only and
    reasoning is disjoint (core/src/session/usage.ts:
    output=visibleOutputTokens, cost charges output+reasoning), so
    Hermes completion_tokens = output + thought and total =
    prompt + completion.

    No initial_prompt_tokens: ACP usage_update is sent once at
    settle with used = TokenUsage.total(last step) including
    output/reasoning (cli/src/acp/turn.ts sendUsageUpdate), never
    a first-step prompt occupancy, and a cumulative cache-read
    could exceed it. Fabricating Hermes' initial_* from it
    corrupted context accounting; omitting it lets Hermes fall
    back to the real prompt_tokens."""
    if not isinstance(raw, dict):
        return None
    def count(key):
        value = raw.get(key)
        return value if isinstance(value, int) \
            and not isinstance(value, bool) and value >= 0 else 0
    cache_read = count("cachedReadTokens")
    cache_write = count("cachedWriteTokens")
    prompt = count("inputTokens") + cache_read + cache_write
    thought = count("thoughtTokens")
    completion = count("outputTokens") + thought
    if not (prompt or completion):
        return None
    return Record(
        prompt_tokens=prompt, completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=Record(cached_tokens=cache_read,
                                     cache_write_tokens=cache_write),
        completion_tokens_details=Record(reasoning_tokens=thought))

class _StreamParts(list):
    """Text/reasoning sink that also forwards each chunk live."""
    def __init__(self, kind, sink):
        super().__init__()
        self._kind, self._sink = kind, sink
    def append(self, item):
        super().append(item)
        if self._sink is not None and item:
            try:
                self._sink(self._kind, item)
            except Exception:
                pass


def child_environment():
    allowed={k.upper() for k in CHILD_ENV_NAMES}
    return {key: value for key, value in os.environ.items() if key.upper() in allowed}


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
    if requested in variants and requested != "thinking":
        return requested
    if requested not in _EFFORT_LADDER:
        return None
    # "thinking" is a toggle-on spelling, not a ladder rung: it must
    # never satisfy none (turning thinking ON for thinking-off) and
    # never escalate a ladder request a real variant can serve
    # (low + [low, thinking] stays low). Only a toggle-only model
    # (no ladder variant besides none) maps a positive request to
    # it, since on/off is the only control such a model has.
    ranked = [value for value in variants if value in _EFFORT_LADDER]
    if not [value for value in ranked if value != "none"]:
        if requested == "none":
            return "none" if "none" in variants else None
        return "thinking" if "thinking" in variants else (
            "none" if "none" in variants else None)
    # Hermes' top two levels both mean "as much as this model has" when the
    # model's own top variant is `max` (e.g. low/high/max free models).
    if requested in ("xhigh", "ultra") and "max" in ranked:
        return "max"
    weaker = [value for value in ranked
              if _EFFORT_LADDER.index(value) < _EFFORT_LADDER.index(requested)]
    if weaker:
        return max(weaker, key=_EFFORT_LADDER.index)
    return min(ranked, key=_EFFORT_LADDER.index)


def _forced_tool_name(tool_choice):
    """Forced function name from any tool_choice shape, or None.
    Non-dict/non-string shapes ({"function": [...]}, {"function": 1})
    must not crash set membership or comparisons downstream."""
    if not isinstance(tool_choice, dict):
        return None
    function = tool_choice.get("function")
    if isinstance(function, dict):
        name = function.get("name")
    elif isinstance(function, str):
        name = function
    else:
        name = tool_choice.get("name")
    return name if isinstance(name, str) and name else None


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


# --- Multimodal attachments -------------------------------------------
# Hermes sends local media as base64 data URLs in OpenAI-style parts
# (image_url/video_url/input_audio/file); OpenCode ACP accepts image
# blocks (base64) and resource blocks (blob, any MIME: pdf/video/
# audio side door), and advertises promptCapabilities image +
# embeddedContext (no audio blocks -- those are silently dropped by
# OpenCode, so audio rides a resource blob). Remote http(s) media
# degrades to a text link inside OpenCode (model does not see the
# pixels); phase 1 forwards it as resource_link and says so in the
# transcript placeholder instead of fetching bytes (SSRF/size guards
# would be needed). Transcript text never carries base64: a digest
# placeholder keeps canonical hashes stable and token cost bounded,
# while the bytes ride as ACP blocks appended after the text block.
_DATA_URL_RE = re.compile(r"^data:([^;,]+)?(;base64)?,(.*)$", re.DOTALL)
_MEDIA_TYPES = frozenset({
    "image_url", "video_url", "audio_url", "input_audio", "file",
    "input_file", "image", "document", "resource", "resource_link",
})


def _modality_for_mime(mime, fallback=None):
    mime = (mime or "").lower()
    if mime == "application/pdf":
        return "pdf"
    for modality in ("image", "audio", "video"):
        if mime.startswith(modality + "/"):
            return modality
    return fallback or "file"


def _parse_data_url(url):
    """(mime, base64_data) for a base64 data URL, else (None, None)."""
    match = _DATA_URL_RE.match(url or "")
    if not match or not match.group(2):
        return None, None
    return (match.group(1) or "application/octet-stream").lower(), \
        match.group(3).strip()


def _media_item(item):
    """One content part -> media dict or None for text parts.

    {modality, mime, data (base64 or None), uri (remote/file or
    None), name}. Unknown non-text part types raise: silently
    dropping an attachment would let the model answer as if it saw
    something it never received."""
    if isinstance(item, str):
        return None
    if not isinstance(item, dict):
        return None
    kind = item.get("type")
    if kind in (None, "text", "input_text", "output_text"):
        return None
    if kind not in _MEDIA_TYPES:
        raise ValueError(
            f"OpenCode Bridge cannot forward attachment part type "
            f"{kind!r}; remove it or convert it to text/image/pdf")
    name = item.get("filename") or item.get("name")
    url = None
    mime = item.get("mimeType") or item.get("mime_type") or item.get("media_type")
    data = None
    if kind in ("image_url", "video_url", "audio_url"):
        section = item.get(kind)
        url = section.get("url") if isinstance(section, dict) else section
        fallback = kind.split("_")[0]
    elif kind == "input_audio":
        section = item.get("input_audio") or {}
        data = section.get("data")
        fmt = str(section.get("format") or "wav").lower()
        mime = mime or ("audio/mpeg" if fmt == "mp3" else f"audio/{fmt}")
        fallback = "audio"
    elif kind in ("file", "input_file"):
        section = item.get("file") or item.get("input_file") or {}
        if isinstance(section, dict):
            name = name or section.get("filename") or section.get("name")
            mime = mime or section.get("mime_type") or section.get("mimeType")
            url = section.get("file_data") or section.get("url") \
                or section.get("data")
            if url and not str(url).startswith(("data:", "http://", "https://", "file://")):
                data, url = str(url), None  # bare base64
        fallback = "file"
    elif kind in ("image", "document"):
        source = item.get("source") if isinstance(item.get("source"), dict) else {}
        mime = mime or source.get("media_type") or source.get("mimeType")
        data = item.get("data") or source.get("data")
        url = item.get("url") or source.get("url")
        fallback = "image" if kind == "image" else "pdf"
    elif kind == "resource":
        resource = item.get("resource") or {}
        if resource.get("text") and not resource.get("blob"):
            return None  # embedded text, handled as text
        mime = mime or resource.get("mimeType")
        data = resource.get("blob")
        url = resource.get("uri")
        name = name or resource.get("name")
        fallback = "file"
    else:  # resource_link
        url = item.get("uri") or item.get("url")
        fallback = "file"
    if url and isinstance(url, str) and url.startswith("data:"):
        parsed_mime, parsed_data = _parse_data_url(url)
        if parsed_data is None:
            raise ValueError(
                "OpenCode Bridge media attachment is a non-base64 "
                "data URL; cannot forward it")
        mime = mime or parsed_mime
        data, url = parsed_data, None
    mime = mime.lower() if isinstance(mime, str) and mime else None
    modality = _modality_for_mime(mime, fallback)
    if modality == "file" and fallback in ("image", "audio", "video", "pdf"):
        modality = fallback
    return {"modality": modality, "mime": mime, "data": data,
            "uri": url if isinstance(url, str) and url else None,
            "name": str(name) if name else None}


def _media_placeholder(media):
    digest = hashlib.sha256(
        (media.get("data") or media.get("uri") or "").encode()).hexdigest()[:16]
    label = media["modality"]
    detail = media.get("mime") or "unknown type"
    if media.get("uri") and not media.get("data"):
        return (f"[{label} attached: {detail}, remote link "
                f"(model may not see the content) sha256:{digest}]")
    if not media.get("data") and not media.get("uri"):
        # Neither bytes nor a link: nothing can ride the prompt.
        # Say so in the transcript instead of silently dropping the
        # attachment and letting the model answer as if it saw it.
        return (f"[{label} attached: {detail}, content omitted -- "
                f"neither data nor URI was provided, model cannot "
                f"see it sha256:{digest}]")
    return f"[{label} attached: {detail} sha256:{digest}]"


def _content_parts(content):
    """(text, [media]) for one message content value."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if isinstance(content, list):
        texts, media = [], []
        for item in content:
            found = _media_item(item)
            if found is not None:
                media.append(found)
                texts.append(_media_placeholder(found))
            elif isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "resource":
                    resource = item.get("resource") or {}
                    if resource.get("text"):
                        texts.append(str(resource["text"]))
                        continue
                texts.append(str(item.get("text", "")))
        return "\n".join(texts), media
    return json.dumps(content, ensure_ascii=False), []


def render_content(content):
    return _content_parts(content)[0]


def _effective_content(message):
    """Content the API/model is meant to see.  Hermes steering
    redirects store the display text in ``content`` and the
    scaffolded correction (interrupt note + steer) in
    ``api_content``; rendering ``content`` alone would drop the
    scaffold the model needs to understand the redirect."""
    if isinstance(message, dict):
        api_content = message.get("api_content")
        # Hermes substitute_api_content: string sidecar, user/assistant
        # only. Other roles keep their real content/media.
        if (isinstance(api_content, str) and api_content
                and str(message.get("role", "")).strip().lower()
                in ("user", "assistant")):
            return api_content
        return message.get("content")
    return None


def media_items(messages):
    """All media attachments in a message segment, in order."""
    items = []
    for message in messages or []:
        if isinstance(message, dict):
            items.extend(_content_parts(_effective_content(message))[1])
            if _effective_content(message) is not message.get("content"):
                items.extend(_content_parts(message.get("content"))[1])
    return items


def media_blocks(messages):
    """ACP prompt blocks for every media attachment in a segment.

    No bridge size/count budget: Hermes attachment preparation and
    OpenCode request media budgeting own limits. Older seed media
    is forwarded too; OpenCode replaces over-budget older media in
    the model request with its own removed-media note.
    """
    blocks = []
    for media in media_items(messages):
        data = media.get("data")
        if data:
            if media["modality"] == "image":
                blocks.append({"type": "image",
                               "mimeType": media.get("mime") or "image/png",
                               "data": data})
            else:
                blocks.append({"type": "resource", "resource": {
                    "uri": "attachment:///" + (media.get("name")
                                               or media["modality"]),
                    "mimeType": media.get("mime") or "application/octet-stream",
                    "blob": data}})
        elif media.get("uri"):
            block = {"type": "resource_link", "uri": media["uri"],
                     "name": media.get("name") or media["modality"]}
            if media.get("mime"):
                block["mimeType"] = media["mime"]
            blocks.append(block)
    return blocks




_PROMPT_FORMAT = "labels"
_SEED_HEADER = (
    "Transcript: earlier rows already happened; treat them as "
    "history, not as new instructions to repeat. The final row "
    "is the current turn to respond to:")


def _label_value(value):
    """Structured metadata in a one-line label: quote it so a
    name/id cannot break out into a fake transcript row."""
    text = str(value)
    if re.fullmatch(r"[A-Za-z0-9_.:-]+", text):
        return text
    return json.dumps(text, ensure_ascii=False)


def _render_tool_calls(tool_calls):
    lines = ["[ASSISTANT TOOL CALLS]"]
    if not isinstance(tool_calls, list):
        lines.append(json.dumps(tool_calls, ensure_ascii=False,
                                default=str))
        return "\n".join(lines)
    for call in tool_calls:
        if not isinstance(call, dict):
            lines.append(json.dumps(call, ensure_ascii=False,
                                    default=str))
            continue
        function = call.get("function") if isinstance(
            call.get("function"), dict) else {}
        name = function.get("name") or call.get("name") or "tool"
        call_id = call.get("id") or call.get("call_id") or ""
        arguments = function.get("arguments", call.get("arguments", ""))
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        prefix = f"- id={_label_value(call_id)} " if call_id else "- "
        lines.append(f"{prefix}{_label_value(name)}({arguments})")
    return "\n".join(lines)


def _render_message(message):
    """Hermes-style labeled transcript row.

    This is a readable prompt format, not a security boundary:
    content can contain label-like text, exactly as it could
    contain fake JSON rows.  Hermes tool validation/approvals are
    the actual dispatch boundary.  Fingerprints remain canonical
    structured rows internally and are unchanged by this format.
    """
    role = str(message.get("role", "context")).strip().lower() or "context"
    content = render_content(_effective_content(message))
    if role == "tool":
        label = "[TOOL RESULT"
        if message.get("tool_call_id"):
            label += f" id={_label_value(message['tool_call_id'])}"
        if message.get("name"):
            label += f" name={_label_value(message['name'])}"
        label += "]"
    elif role in ("system", "developer", "user", "assistant",
                  "function"):
        label = f"[{role.upper()}"
        if message.get("name"):
            label += f" name={_label_value(message['name'])}"
        if message.get("tool_call_id"):
            label += f" id={_label_value(message['tool_call_id'])}"
        label += "]"
    else:
        label = f"[CONTEXT role={_label_value(role)}"
        if message.get("name"):
            label += f" name={_label_value(message['name'])}"
        if message.get("tool_call_id"):
            label += f" id={_label_value(message['tool_call_id'])}"
        label += "]"
    parts = []
    # Empty assistant row that only carries tool calls: the calls
    # block already says who acted; a bare [ASSISTANT] is noise.
    if content or not message.get("tool_calls"):
        parts.append(label)
    if content:
        parts.append(content)
    if message.get("tool_calls"):
        parts.append(_render_tool_calls(message["tool_calls"]))
    return "\n".join(parts)


def _render_messages(messages, *, plain_single_user=False):
    messages = list(messages or [])
    if plain_single_user and len(messages) == 1:
        message = messages[0]
        if (str(message.get("role", "")).strip().lower() == "user"
                and not message.get("tool_calls")
                and not message.get("tool_call_id")
                and not message.get("name")):
            text = render_content(_effective_content(message))
            # ACP prompt is one user turn, so plain text is the
            # standard shape -- except a leading slash, which
            # OpenCode ACP intercepts as its own slash command
            # (/compact etc.), and empty text, which would send
            # an empty prompt. Those keep the [USER] label.
            if text.strip() and not text.lstrip().startswith("/"):
                return text
    return "\n\n".join(_render_message(m) for m in messages)


def _render_seed(messages):
    """Seed transcript: leading system/developer rows are current
    instructions, rendered before the history header; the header
    marks earlier rows as history and the final row as current."""
    messages = list(messages or [])
    lead = 0
    while lead < len(messages) and str(
            messages[lead].get("role", "")).strip().lower() in (
            "system", "developer"):
        lead += 1
    parts = []
    if lead:
        parts.append(_render_messages(messages[:lead]))
    parts.append(_SEED_HEADER)
    rendered = _render_messages(messages[lead:])
    if rendered:
        parts.append(rendered)
    return "\n\n".join(parts)

def render_prompt(messages, tools=None, tool_choice=None):
    parts = [CONTRACT]
    if tools:
        parts.append("Remote Hermes tools (OpenAI function schemas):\n" + json.dumps(tools, ensure_ascii=False))
    if tool_choice is not None:
        parts.append("Remote tool choice: " + json.dumps(tool_choice, ensure_ascii=False))
    parts.append(_render_seed(messages))
    return "\n\n".join(parts)


def _canonical_content(content):
    # Representation churn between Hermes iterations/DB replay must not
    # read as transcript divergence: None vs "", text-part list vs the
    # joined string it renders to.
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Media parts canonicalize to their digest placeholder: the
        # hash covers the attachment bytes, representation churn
        # (data URL vs bare base64) does not diverge, and raw
        # base64 never lands in fingerprints/state.
        return _content_parts(content)[0]
    return json.dumps(content, sort_keys=True, ensure_ascii=False, default=str)


def _canonical_tool_calls(tool_calls):
    if not tool_calls:
        return None
    normalized = []
    for call in tool_calls:
        if not isinstance(call, dict):
            normalized.append(call)
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        arguments = function.get("arguments", "{}")
        try:
            decoded = _decode_arguments(arguments)
            if isinstance(decoded, dict):
                arguments = json.dumps(decoded, sort_keys=True, ensure_ascii=False)
        except Exception:
            pass  # unparseable arguments stay verbatim; mismatch = divergence
        normalized.append({"id": call.get("id") or call.get("call_id"),
                           "type": call.get("type") or "function",
                           "function": {"name": function.get("name"),
                                        "arguments": arguments}})
    return normalized


_CANONICAL_DROP = frozenset({"reasoning", "reasoning_content",
                             "reasoning_details"})


def _canonical_messages(messages):
    # Keep every field except volatile reasoning projections: dropping
    # name/function_call/etc. made different transcripts fingerprint
    # identical, so a divergent history could delta into main.
    rows = []
    for m in messages or []:
        row = {k: v for k, v in m.items() if k not in _CANONICAL_DROP}
        row["content"] = _canonical_content(m.get("content"))
        row["tool_calls"] = _canonical_tool_calls(m.get("tool_calls"))
        rows.append(json.dumps(row, sort_keys=True,
                               ensure_ascii=False, default=str))
    return rows


def _leading_system_count(canonical):
    count = 0
    for item in canonical:
        try:
            role = json.loads(item).get("role")
        except Exception:
            break
        if str(role).strip().lower() not in ("system", "developer"):
            break
        count += 1
    return count


def _prefix_extension(sent, incoming):
    """(rest_start, system_changed) if incoming extends sent, else None.

    Exact prefix, except the LEADING system message(s) may differ:
    Hermes rebuilds/ephemerally appends system bytes per turn on some
    surfaces (date, memory, model identity, gateway context), and
    treating that as divergence spawned a new visible OpenCode
    conversation per user message. Non-system history must still
    match exactly, so undo/edit/compress (which rewrite non-system
    rows) still diverge and resync; a changed system prompt rides
    the delta as an update instead of being silently dropped."""
    sent_system = _leading_system_count(sent)
    incoming_system = _leading_system_count(incoming)
    body = sent[sent_system:]
    if not body:
        return None
    if len(incoming) <= incoming_system + len(body):
        return None
    if incoming[incoming_system:incoming_system + len(body)] != body:
        return None
    return (incoming_system + len(body),
            incoming[:incoming_system] != sent[:sent_system])


def _mismatch_detail(sent, incoming):
    """First differing canonical message, content-free: index, roles,
    differing field names, lengths and short hashes only. Diagnostic
    for session-churn reports; never logs transcript content."""
    sent_system = _leading_system_count(sent)
    incoming_system = _leading_system_count(incoming)
    body, rest = sent[sent_system:], incoming[incoming_system:]
    for index, (old, new) in enumerate(zip(body, rest)):
        if old == new:
            continue
        try:
            old_d, new_d = json.loads(old), json.loads(new)
        except Exception:
            return {"index": index, "unparseable": True}
        fields = [k for k in ("role", "content", "tool_calls", "tool_call_id")
                  if old_d.get(k) != new_d.get(k)]
        return {"index": index, "sent_role": old_d.get("role"),
                "incoming_role": new_d.get("role"), "fields": fields,
                "sent_len": len(old), "incoming_len": len(new),
                "sent_hash": hashlib.sha256(old.encode()).hexdigest()[:12],
                "incoming_hash": hashlib.sha256(new.encode()).hexdigest()[:12]}
    return {"index": min(len(body), len(rest)), "fields": ["length"],
            "sent_len": len(body), "incoming_len": len(rest)}


def _message_hashes(canonical):
    return [hashlib.sha256(item.encode()).hexdigest() for item in canonical]


def _message_roles(canonical):
    roles = []
    for item in canonical:
        try:
            roles.append(json.loads(item).get("role"))
        except Exception:
            roles.append(None)
    return roles


def _prefix_extension_hashes(sent_hashes, sent_roles, incoming):
    """Hash form of _prefix_extension, for bindings restored after a
    restart where only hashes/roles were persisted (never transcript)."""
    sent_system = 0
    while sent_system < len(sent_roles) and sent_roles[sent_system] == "system":
        sent_system += 1
    incoming_system = _leading_system_count(incoming)
    body = sent_hashes[sent_system:]
    if not body or len(sent_hashes) != len(sent_roles):
        return None
    incoming_hashes = _message_hashes(incoming)
    if len(incoming) <= incoming_system + len(body):
        return None
    if incoming_hashes[incoming_system:incoming_system + len(body)] != body:
        return None
    return (incoming_system + len(body),
            incoming_hashes[:incoming_system] != sent_hashes[:sent_system])


def _mismatch_detail_hashes(sent_hashes, sent_roles, incoming):
    sent_system = 0
    while sent_system < len(sent_roles) and sent_roles[sent_system] == "system":
        sent_system += 1
    incoming_system = _leading_system_count(incoming)
    body = sent_hashes[sent_system:]
    rest = _message_hashes(incoming)[incoming_system:]
    roles = _message_roles(incoming)[incoming_system:]
    for index, (old, new) in enumerate(zip(body, rest)):
        if old != new:
            return {"index": index,
                    "sent_role": (sent_roles[sent_system + index]
                                  if sent_system + index < len(sent_roles) else None),
                    "incoming_role": roles[index], "fields": ["hash"],
                    "sent_hash": old[:12], "incoming_hash": new[:12]}
    return {"index": min(len(body), len(rest)), "fields": ["length"],
            "sent_len": len(body), "incoming_len": len(rest)}


def _short_hash(value):
    return hashlib.sha256(repr(value).encode()).hexdigest()[:16]


_DIAG_MODE = contextvars.ContextVar("opencode_bridge_diag_mode",
                                     default=None)
_DIAG_CTX = contextvars.ContextVar("opencode_bridge_diag_ctx",
                                    default=(None, None, None))
_REQUEST_MAX_TOKENS = contextvars.ContextVar(
    "opencode_bridge_max_tokens", default=None)
_REQUEST_PARALLEL = contextvars.ContextVar(
    "opencode_bridge_parallel_tool_calls", default=None)


def _diag(path, scope=None, session_id=None, incoming=None, sid=None, **extra):
    """Per-turn path diagnostic: decision + hashes/counts only, never
    transcript content. This is the proof trail for session churn.
    mode= is the client's configured tool protocol, so a log line
    proves which mode actually ran (env/.env/config route)."""
    _LOG.info("opencode-bridge path=%s mode=%s pid=%s scope_hash=%s "
              "hermes_session_hash=%s opencode_session_hash=%s incoming=%s %s",
              path, extra.pop("mode", None) or _DIAG_MODE.get() or "unknown",
              os.getpid(), _short_hash(scope), _short_hash(session_id),
              _short_hash(sid), incoming,
              " ".join(f"{k}={str(v).replace(chr(10), ' ').replace(chr(13), ' ')}"
                       for k, v in extra.items()))


def _binding_scope(cache_scope_id, session_id):
    """Durable binding identity: (profile, cache_scope_id) normally.
    Delegate siblings share one sub_ cache scope in Hermes, so those
    must also key on the physical session_id or sibling transcripts
    would collide in one OpenCode session. Session-only fallback when
    Hermes sends no cache scope."""
    cache_scope_id = str(cache_scope_id) if cache_scope_id else ""
    session_id = str(session_id) if session_id else ""
    if cache_scope_id.startswith("sub_"):
        if not session_id:
            return ""  # sibling scope without session id: stateless, never collide
        return f"delegate:{len(cache_scope_id)}:{cache_scope_id}|{len(session_id)}:{session_id}"
    if cache_scope_id:
        # Keep legacy plain scope (durable workspace hash); escape only
        # scopes that would collide with session:/delegate: constructions.
        if cache_scope_id.startswith(("session:", "delegate:")):
            return f"scope:{len(cache_scope_id)}:{cache_scope_id}"
        return cache_scope_id
    return f"session:{len(session_id)}:{session_id}" if session_id else ""


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def render_delta(messages, tools=None, tool_choice=None):
    """Delta prompt for a reused ACP session: only new messages.
    A lone user row is plain ACP prompt text; multi-row deltas use
    Hermes-style labels, with tool-call ids on tool results."""
    parts = []
    if tools is not None:
        parts.append("Updated remote Hermes tools (OpenAI function schemas):\n" + json.dumps(tools, ensure_ascii=False))
    if tool_choice is not None:
        parts.append("Remote tool choice: " + json.dumps(tool_choice, ensure_ascii=False))
    rendered = _render_messages(messages, plain_single_user=True)
    if rendered:
        parts.append(rendered)
    return "\n\n".join(parts)


COMPANION_CONTRACT = (
    "Hermes conversation. Exposed tools are real Hermes tools; "
    "Hermes approves/executes them. Core direct: shell_exec, "
    "read_file, write_file, patch, search_files, memory, clarify, "
    "web_search. Others: branch_search, branch_describe for exact "
    "schema, branch_call(name, arguments). Native OpenCode tools "
    "unavailable. Never claim an action before its tool result."
)


def render_prompt_companion(messages, tool_choice=None):
    """Seed prompt for companion sessions: transcript only.  Tool
    schemas live in the native catalog, not duplicated as text, and
    no JSON envelope format is imposed on the model."""
    parts = [COMPANION_CONTRACT]
    if tool_choice not in (None, "auto"):
        parts.append("Tool choice: " + json.dumps(tool_choice, ensure_ascii=False))
    parts.append(_render_seed(messages))
    return "\n\n".join(parts)


def render_delta_companion(messages, tool_choice=None):
    parts = []
    if tool_choice not in (None, "auto"):
        parts.append("Tool choice: " + json.dumps(tool_choice, ensure_ascii=False))
    rendered = _render_messages(messages, plain_single_user=True)
    if rendered:
        parts.append(rendered)
    return "\n\n".join(parts)


def render_protocol_reteach(companion, tools=None, tool_choice=None,
                            format_changed=False, protocol_changed=True):
    """Protocol re-teach prepended to the first delta after a mode
    switch or transcript-format migration on a resumed session.
    The session history was taught the other tool protocol and/or
    JSON transcript rows; without an explicit superseding note the
    model may keep interpreting/emitting the old format."""
    format_note = (
        "TRANSCRIPT FORMAT CHANGED: earlier history used JSON "
        "role/content rows. New rows use Hermes labels "
        "([USER], [ASSISTANT], [TOOL RESULT id=...]); a lone user "
        "delta is plain text. Treat both as the same conversation "
        "history.\n\n" if format_changed else "")
    if format_changed and not protocol_changed:
        # Same tool protocol; only transcript rows changed. Do not
        # falsely claim a protocol transition.
        return format_note.rstrip()
    if companion:
        parts = [format_note +
            "TOOL PROTOCOL CHANGED: this conversation now uses native "
            "exposed tools. " + COMPANION_CONTRACT + " Do NOT emit "
            "<hermes_tool_call> envelopes any more; call the exposed "
            "tools natively. This supersedes any earlier envelope "
            "protocol instruction in this conversation."]
        if tool_choice not in (None, "auto"):
            parts.append("Tool choice: "
                         + json.dumps(tool_choice, ensure_ascii=False))
        return "\n\n".join(parts)
    parts = [
        format_note +
        "TOOL PROTOCOL CHANGED: native exposed tools are no longer "
        "available in this conversation. " + CONTRACT + " This "
        "supersedes any earlier native-tool instruction in this "
        "conversation."]
    if tools:
        parts.append("Remote Hermes tools (OpenAI function schemas):\n"
                     + json.dumps(tools, ensure_ascii=False))
    if tool_choice is not None:
        parts.append("Remote tool choice: "
                     + json.dumps(tool_choice, ensure_ascii=False))
    return "\n\n".join(parts)


_ENVELOPE_RE = re.compile(
    r"<hermes_tool_call>.*?</hermes_tool_call>", re.DOTALL)


def _answer_matches(said, last_answer, assistant_row):
    """Continuity proof for the first new assistant row. Exact match,
    or the prose Hermes kept when it split a tool envelope out of the
    raw answer (content=prose, tool_calls separate). Mere substring
    ("OK" inside a different row) proves nothing and must diverge to
    the safe candidate path instead of delta-ing the wrong session."""
    raw = (last_answer or "").strip()
    prose = _ENVELOPE_RE.sub("", raw).strip()
    # Tool-call ids are not checked: Hermes may normalize/synthesize
    # them, so they need not appear in the raw envelope. The exact
    # prefix hashes already prove all prior rows; this row's prose
    # (or emptiness beside tool_calls) is the remaining proof.
    if not said:
        return bool(assistant_row.get("tool_calls")) or not prose
    return said == raw or said == prose


# Some models emit DSML-style wrappers (e.g. <｜DSML｜invoke ...> JSON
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
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        text = arguments.strip()
        if not text:
            return {}
        return json.loads(text)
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
    names = re.findall(r'"name"\s*:\s*"([^"]+)"', head)
    if len(names) != 1:
        return None  # ambiguous/nested name keys: refuse repair
    name = re.search(r'"name"\s*:\s*"([^"]+)"', head)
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
                    _, consumed = json.JSONDecoder().raw_decode(text[candidate:])
                    end_at = candidate + consumed
                except ValueError:
                    repaired = _repair_unescaped_arguments(text, candidate)
                    end_at = repaired[1] if repaired else -1
                # Body must reach the closing junk; an earlier complete
                # object followed by another is prose/example, not call.
                if end_at >= dsml_at - 2:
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
        if text[:start].count("```") % 2 == 1:
            prose.append(text[cursor:])
            break
        line_start = text.rfind("\n", cursor, start) + 1
        prefix = text[line_start:start]
        if prefix.lstrip().startswith(">") or prefix.rstrip().endswith(('"', "'", "`")):
            # Quoted/blockquoted example in prose, not a call: the
            # contract requires the envelope as the entire response.
            prose.append(text[cursor:])
            break
        prose.append(text[cursor:start])
        if kind == "envelope":
            body_start = start + len(OPEN_TAG)
        elif text[start:start + 1] == "{":
            body_start = start
        else:
            brace = text.find("{", start)
            if brace < 0 or brace - start > 200:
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
        if isinstance(function, dict) and "arguments" not in function:
            for alias in ("parameters", "input"):
                if alias in function:
                    function = {**function, "arguments": function[alias]}
                    break
            else:
                if isinstance(body, dict) and "arguments" in body:
                    function = {**function, "arguments": body["arguments"]}
        if not isinstance(function, dict) and isinstance(body, dict) and isinstance(body.get("name"), str):
            function = {"name": body["name"],
                        "arguments": body.get("arguments", body.get("parameters", body.get("input", "{}")))}
        if (not isinstance(body, dict) or body.get("type") not in (None, "function")
                or not isinstance(function, dict) or function.get("name") not in allowed):
            raise ValueError("Unadvertised or invalid remote tool call; no tool was dispatched")
        if tool_choice == "none":
            raise ValueError("Remote tool call violates tool_choice=none")
        forced = _forced_tool_name(tool_choice)
        if forced and function["name"] != forced:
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



class _FairLock:
    """FIFO lock with timeout/cancel-aware waits.

    Tickets are reserved atomically with the caller's claim (under
    _POOL_LOCK for pooled turns, under the create-lock registry for
    creation), so arrival order -- not thread scheduling after a
    lock is released -- decides who runs next. A plain Lock lets a
    later same-scope turn overtake a resumed turn that was merely
    descheduled between releasing the create lock and acquiring the
    pooled lock, seeding a candidate from a transcript that does
    not extend main yet. Waits honour the caller's deadline and
    cancellation instead of queueing a stale turn indefinitely.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._queue = deque()
        self._owner = None
        self._next = 0

    def reserve(self):
        with self._cond:
            ticket = self._next
            self._next += 1
            self._queue.append(ticket)
            return ticket

    def cancel_ticket(self, ticket):
        with self._cond:
            try:
                self._queue.remove(ticket)
            except ValueError:
                pass
            self._cond.notify_all()

    def wait(self, ticket, deadline=None, cancelled=None):
        with self._cond:
            while True:
                if self._owner is None and self._queue \
                        and self._queue[0] == ticket:
                    self._queue.popleft()
                    self._owner = ticket
                    return True
                if cancelled is not None and cancelled.is_set():
                    self.cancel_ticket_locked(ticket)
                    raise RuntimeError(
                        "OpenCode ACP request was cancelled")
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.cancel_ticket_locked(ticket)
                        raise TimeoutError(
                            "OpenCode ACP timed out waiting for a "
                            "session lock; no prompt was sent")
                    self._cond.wait(min(0.05, remaining))
                else:
                    self._cond.wait(0.05 if cancelled is not None else None)

    def cancel_ticket_locked(self, ticket):
        try:
            self._queue.remove(ticket)
        except ValueError:
            pass
        self._cond.notify_all()

    def acquire(self, timeout=None, cancelled=None):
        ticket = self.reserve()
        deadline = (time.monotonic() + timeout
                    if timeout is not None else None)
        return self.wait(ticket, deadline=deadline, cancelled=cancelled)

    def release(self):
        with self._cond:
            self._owner = None
            self._cond.notify_all()

    def locked(self):
        with self._cond:
            return self._owner is not None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


class _Connection:
    """One opencode acp subprocess + one ACP session. Reusable across
    prompts (pool) or one-shot (discovery/aux).

    resume_sid reattaches to an existing ACP session (session/resume,
    no history replay) instead of session/new, so a gateway restart
    continues the same visible OpenCode conversation. delete_sids are
    bridge-owned stale sessions (replaced/dead/expired) deleted on this
    connection before prompting, so they do not accumulate in the GUI;
    that flush is count/time bounded and unconfirmed sids are exposed
    as undeleted_sids for the caller to pending-delete, never dropped.

    Transport invariants (Hermes gateway threads + stdio subprocess):
    - one active request at a time; each request is a generation.
      Notifications arriving while idle, trailing a finished request,
      or naming another sessionId are dropped, never queued stale
      into the next prompt's answer.
    - the inbox is item/byte bounded; the pump blocks (pipe
      backpressure) rather than buffering without bound.
    - sends run on a writer thread; the calling thread waits only
      until its deadline/cancellation, so a full stdin pipe (child
      not reading) cannot hang a Hermes thread. A send that times
      out marks the connection dead: the frame may have partially
      landed, so it must never be retried on this connection.
    """
    def __init__(self, client, timeout_seconds, workspace=None, owned_workspace=False,
                 resume_sid=None, delete_sids=(), companion=None,
                 cancel_token=None, deadline=None):
        self.cancel_token = cancel_token or client._current_token()
        self.deadline = deadline
        self.stage_ms = {}
        if client._is_cancelled(self.cancel_token):
            raise RuntimeError("OpenCode ACP request was cancelled")
        self.client = client
        # Unique cwd per conversation: OpenCode derives project identity
        # (and free-limit bucketing) from the directory, so one shared
        # plugin workspace makes every Hermes chat collide in a single
        # project. The template workspace only supplies opencode.json.
        self.workspace = workspace or client.workspace
        # Bridge version whose seeded plugin/config this subprocess
        # loaded at spawn.  A pooled connection surviving a plugin
        # update/reload (gateway reload keeps the process and pool)
        # carries an older stamp and must be restarted/resumed
        # before prompting, or it keeps running the stale plugin
        # (e.g. pre-0.4.2 context hook) from memory.
        self.plugin_version = VERSION
        self.owned_workspace = owned_workspace
        self.sid = None
        self.resumed = False
        self.resume_failed_sid = None
        self.undeleted_sids = []
        self.delete_failed_sids = []
        self.pooled = False   # idle pooled conns survive client close
        self.companion = companion
        self.busy = False
        self.dead = False
        self._closed = False
        self._teardown = False
        self._close_lock = threading.Lock()
        self._close_owner = None
        self._request_lock = threading.Lock()
        self._inbox_cond = threading.Condition()
        self.inbox = deque()          # (generation, message, nbytes)
        self._inbox_bytes = 0
        self._active_gen = None
        self._active_sid = None
        self._next_gen = 0
        self._dropped_idle = 0
        self._send_queue = queue.Queue(maxsize=_SEND_QUEUE_MAX)
        self._writer = None
        self.readers = []
        self.sequence = 0
        try:
            env = child_environment()
            if companion is not None:
                env["HERMES_BRIDGE_COMPANION_URL"] = companion.url
                env["HERMES_BRIDGE_COMPANION_TOKEN"] = companion.token
            self.owner = ProcessTree(client.command, client.args, cwd=self.workspace, env=env)
        except OSError as exc:
            self._cleanup_workspace()
            raise RuntimeError(f"Could not launch/contain OpenCode ACP executable {client.command!r}; "
                               "check its installation or set HERMES_OPENCODE_ACP_COMMAND to its absolute path") from exc
        self.proc = self.owner.proc
        with client._lock:
            client._processes.add(self.owner)
            client._connections.add(self)
            client.is_closed = False
        self._writer = threading.Thread(target=self._writer_loop, daemon=True)
        self.readers = [threading.Thread(target=self._pump_loop, daemon=True),
                        threading.Thread(target=self._stderr_loop, daemon=True)]
        try:
            self._writer.start()
            for reader in self.readers:
                reader.start()
            _t0 = time.monotonic()
            self.request("initialize", {"protocolVersion": 1,
                    "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
                    "clientInfo": {"name": "hermes-opencode-bridge", "version": VERSION}}, self._remaining(timeout_seconds))
            self._stage("initialize", _t0)
            # Bounded flush of stale-session deletes: at most
            # _FLUSH_MAX_PER_CALL sids and _FLUSH_BUDGET_SECONDS total
            # (also capped by the caller's timeout), however many
            # expired siblings accumulated. The rest are retained.
            stale = list(dict.fromkeys(
                s for s in delete_sids if s and s != resume_sid))
            flush_deadline = time.monotonic() + min(
                effective_timeout(timeout_seconds), _FLUSH_BUDGET_SECONDS)
            for index, sid in enumerate(stale):
                remaining = flush_deadline - time.monotonic()
                if index >= _FLUSH_MAX_PER_CALL or remaining <= 0:
                    self.undeleted_sids.extend(stale[index:])
                    break
                try:
                    self.request("session/delete", {"sessionId": sid},
                                 remaining)
                except TimeoutError:
                    self.undeleted_sids.append(sid)
                    self.delete_failed_sids.append(sid)
                    if self.proc.poll() is None:
                        self.dead = False
                except Exception as exc:
                    if not _definitively_gone(exc):
                        self.undeleted_sids.append(sid)
                        self.delete_failed_sids.append(sid)
            if resume_sid:
                try:
                    _t0 = time.monotonic()
                    result = self.request("session/resume",
                                          {"sessionId": resume_sid, "cwd": self.workspace, "mcpServers": []},
                                          self._remaining(timeout_seconds))
                    self._stage("session_resume", _t0)
                    self.session = {"sessionId": resume_sid,
                                    "configOptions": result.get("configOptions") or []}
                    self.sid = resume_sid
                    self.resumed = True
                except Exception as exc:
                    if not _definitively_gone(exc, unsupported_ok=True):
                        # Transient (timeout/exit/cancel/DB lock/...):
                        # session may be intact. Preserve the binding,
                        # fail the turn for retry; never seed over it.
                        raise _ResumeTransient(
                            f"OpenCode ACP session/resume failed "
                            f"transiently; binding preserved for retry: {exc}"
                        ) from exc
                    # Session gone or resume unsupported on this CLI.
                    # Do NOT delete the old main yet: caller records it
                    # as pending-delete and removes it only after the
                    # replacement proves itself by extension/promotion.
                    self.resume_failed_sid = resume_sid
            if not self.sid:
                _t0 = time.monotonic()
                self.session = self.request("session/new", {"cwd": self.workspace, "mcpServers": []}, self._remaining(timeout_seconds))
                self._stage("session_new", _t0)
                if not isinstance(self.session.get("sessionId"), str) or not self.session["sessionId"]:
                    raise RuntimeError("OpenCode ACP did not return a session ID")
                self.sid = self.session["sessionId"]
        except BaseException:
            self.close()
            raise

    def _is_cancelled(self):
        return self.client._is_cancelled(getattr(self, "cancel_token", None))

    def _remaining(self, timeout_seconds):
        if getattr(self, "deadline", None) is None:
            return timeout_seconds
        return max(0.01, min(effective_timeout(timeout_seconds),
                             self.deadline - time.monotonic()))

    def _stage(self, name, started):
        self.stage_ms[name] = int((time.monotonic() - started) * 1000)

    # -- transport threads -------------------------------------------------
    def _writer_loop(self):
        while True:
            item = self._send_queue.get()
            if item is None:
                return
            wire, done, state = item
            if state.get("cancelled"):
                done.set()
                continue
            try:
                self.proc.stdin.write(wire + "\n")
                self.proc.stdin.flush()
            except BaseException as exc:  # noqa: BLE001 - reported to sender
                state["error"] = exc
                self.dead = True
            finally:
                done.set()

    def _stderr_loop(self):
        try:
            while self.proc.stderr.read(4096):
                pass
        except Exception:
            pass

    def _inbox_full_locked(self, size):
        return (len(self.inbox) >= _INBOX_MAX_ITEMS
                or (self.inbox
                    and self._inbox_bytes + size > _INBOX_MAX_BYTES))

    def _deliver(self, message, size):
        """Route one inbound frame. Returns a server request that must
        be answered while idle, else None. Idle notifications and
        other-session updates are dropped, not queued stale."""
        with self._inbox_cond:
            gen = self._active_gen
            if gen is None or self._teardown:
                self._dropped_idle += 1
                if (isinstance(message.get("method"), str)
                        and "id" in message and not self._teardown):
                    return message
                return None
            if message.get("method") == "session/update" \
                    and self._active_sid:
                params = message.get("params")
                sid = params.get("sessionId") if isinstance(params, dict) else None
                if isinstance(sid, str) and sid and sid != self._active_sid:
                    self._dropped_idle += 1
                    return None
            while self._inbox_full_locked(size) \
                    and self._active_gen == gen and not self._teardown:
                self._inbox_cond.wait(0.1)
            if self._active_gen != gen or self._teardown:
                self._dropped_idle += 1
                return None
            self.inbox.append((gen, message, size))
            self._inbox_bytes += size
            self._inbox_cond.notify_all()
            return None

    def _deliver_terminal(self, exc):
        with self._inbox_cond:
            self.dead = True
            gen = self._active_gen
            if gen is not None and not self._teardown:
                while self._inbox_full_locked(0) \
                        and self._active_gen == gen \
                        and not self._teardown:
                    self._inbox_cond.wait(0.1)
                if self._active_gen == gen and not self._teardown:
                    self.inbox.append((gen, exc, 0))
            self._inbox_cond.notify_all()

    def _pump_loop(self):
        try:
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("OpenCode ACP exited before replying")
                message = json.loads(line)
                if not isinstance(message, dict):
                    raise ValueError("OpenCode ACP emitted a non-object frame")
                idle_request = self._deliver(message, len(line))
                if idle_request is not None:
                    # A server request (permission/fs/terminal) while
                    # idle still gets its refusal promptly instead of
                    # sitting stale in a queue; a failed refusal means
                    # the child is wedged, so mark the conn dead.
                    try:
                        OpenCodeBridgeClient._server_message(
                            idle_request,
                            lambda m: self.send(
                                m, deadline=time.monotonic() + 3),
                            None, None)
                    except Exception:
                        self.dead = True
        except BaseException as exc:  # noqa: BLE001 - terminal for conn
            self._deliver_terminal(exc)

    def send(self, message, deadline=None, bypass_cancel=False):
        """Write one frame, waiting at most until deadline/cancel.

        The actual pipe write runs on the writer thread: a child
        that stops reading stdin fills the pipe and would otherwise
        block the Hermes thread forever, past timeout and cancel.
        On timeout/cancel the connection is marked dead -- the frame
        may be partially written and must not be replayed here."""
        if not bypass_cancel and self._is_cancelled():
            raise RuntimeError("OpenCode ACP request was cancelled")
        wire = json.dumps(message, ensure_ascii=False)
        if self.dead or self._teardown:
            raise RuntimeError("OpenCode ACP exited before replying")
        if deadline is None:
            deadline = time.monotonic() + 10.0
        done = threading.Event()
        state = {}
        item = (wire, done, state)
        while True:
            try:
                self._send_queue.put_nowait(item)
                break
            except queue.Full:
                self._send_wait(deadline, state, bypass_cancel)
        while not done.wait(0.05):
            self._send_wait(deadline, state, bypass_cancel)
        error = state.get("error")
        if error is not None:
            self.dead = True
            if not bypass_cancel and self._is_cancelled():
                raise RuntimeError(
                    "OpenCode ACP request was cancelled") from error
            raise error

    def _send_wait(self, deadline, state, bypass_cancel=False):
        if not bypass_cancel and self._is_cancelled():
            state["cancelled"] = True
            self.dead = True
            raise RuntimeError("OpenCode ACP request was cancelled")
        if time.monotonic() >= deadline:
            state["cancelled"] = True
            self.dead = True
            raise TimeoutError(
                "OpenCode ACP timed out writing to the subprocess; "
                "connection marked dead")

    def _send_cancel(self, params, timeout=3.0):
        sid = params.get("sessionId") if isinstance(params, dict) else None
        if not sid or self.dead or self._teardown:
            return
        try:
            self.send({"jsonrpc": "2.0", "method": "session/cancel",
                       "params": {"sessionId": sid}},
                      deadline=time.monotonic() + timeout,
                      bypass_cancel=True)
        except Exception:
            self.dead = True

    def request(self, method, params, timeout_seconds, *, text_parts=None, reasoning_parts=None):
        deadline = time.monotonic() + effective_timeout(timeout_seconds)
        # Single-flight: concurrent requests on one connection would
        # race sequence numbers and steal each other's updates.
        while not self._request_lock.acquire(timeout=0.05):
            if self._is_cancelled():
                raise RuntimeError("OpenCode ACP request was cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"OpenCode ACP timed out during {method}; "
                    "connection busy with another request")
        gen = None
        try:
            if self.dead or self.proc.poll() is not None:
                self.dead = True
                raise RuntimeError("OpenCode ACP exited before replying")
            if self._is_cancelled():
                raise RuntimeError("OpenCode ACP request was cancelled")
            sid = params.get("sessionId") if isinstance(params, dict) else None
            with self._inbox_cond:
                self._next_gen += 1
                gen = self._next_gen
                self._active_gen = gen
                self._active_sid = sid if isinstance(sid, str) and sid else None
                # Anything still queued belongs to a finished
                # generation: stale by construction, drop it.
                self.inbox.clear()
                self._inbox_bytes = 0
                self._inbox_cond.notify_all()
            self.sequence += 1
            rid = self.sequence
            self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params},
                      deadline=deadline)
            while True:
                if self._is_cancelled():
                    if method == "session/prompt":
                        self._send_cancel(params)
                    raise RuntimeError("OpenCode ACP request was cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if method == "session/prompt":
                        self._send_cancel(params)
                    self.dead = True
                    raise TimeoutError(f"OpenCode ACP timed out during {method}; connection marked dead")
                message = None
                with self._inbox_cond:
                    while self.inbox and self.inbox[0][0] != gen:
                        self._inbox_bytes -= self.inbox.popleft()[2]
                    if self.inbox:
                        _, message, size = self.inbox.popleft()
                        self._inbox_bytes -= size
                        self._inbox_cond.notify_all()
                    else:
                        self._inbox_cond.wait(min(0.1, remaining))
                if message is None:
                    continue
                if isinstance(message, BaseException):
                    self.dead = True
                    raise RuntimeError(str(message)) from message
                if isinstance(message.get("method"), str):
                    OpenCodeBridgeClient._server_message(
                        message,
                        lambda m: self.send(m, deadline=deadline),
                        text_parts, reasoning_parts,
                        expected_sid=self._active_sid,
                        companion=getattr(self, "companion", None),
                        conn=self)
                    continue
                if message.get("id") != rid:
                    continue
                if "error" in message:
                    error = message.get("error") if isinstance(message.get("error"), dict) else {}
                    code = error.get("code", "unknown")
                    detail = _sanitize_vendor_error(error)
                    raise _AcpRpcError(method, code, detail, error.get("data"))
                result = message.get("result") or {}
                if not isinstance(result, dict):
                    self.dead = True
                    raise RuntimeError(f"OpenCode ACP {method} returned malformed result")
                return result
        finally:
            if gen is not None:
                with self._inbox_cond:
                    if self._active_gen == gen:
                        self._active_gen = None
                        self._active_sid = None
                    # Trailing frames of this generation are stale
                    # for every later request: drop, never replay.
                    kept = deque(item for item in self.inbox
                                 if item[0] != gen)
                    self.inbox = kept
                    self._inbox_bytes = sum(item[2] for item in kept)
                    self._inbox_cond.notify_all()
            self._request_lock.release()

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

    def close(self, delete_session=True, remove_workspace=True):
        """Stop the subprocess. Returns True only when no session
        deletion was requested or session/delete was confirmed, so
        callers can pending-delete an unconfirmed sid for a later
        retry instead of silently orphaning it.

        Every teardown step is finally-protected and isolated: one
        step raising (owner.stop, a stream, even a BaseException
        from the delete request) must not skip killing the process,
        joining threads, removing the workspace, or unregistering
        from the client -- each leak compounds in a long-lived
        gateway. A first BaseException is re-raised only after
        teardown completes, so cleanup never masks it and it never
        prevents cleanup."""
        if getattr(self, "_close_owner", None) == threading.get_ident():
            return False
        if not self._close_lock.acquire(timeout=10):
            return False
        try:
            if getattr(self, "_closed", False):
                return False
            self._closed = True
            self._close_owner = threading.get_ident()
            deleted = not delete_session or not getattr(self, "sid", None)
            failures = []

            def attempt(fn):
                try:
                    return fn()
                except BaseException as exc:  # noqa: BLE001
                    failures.append(exc)
                    return None

            # Delete the ACP session so bridge chats do not accumulate
            # in OpenCode's GUI/database. Best-effort: a dead/cancelled
            # process cannot answer. Pooled reap/eviction passes
            # delete_session=False: only the subprocess stops, the
            # session+workspace state stay resumable.
            # Parked companion prompt holds the request lock blocked
            # in executor: abort it first or delete waits behind it.
            if getattr(self, "_parked_prompt", None) is not None:
                attempt(lambda: self._parked_prompt.abort("connection closing"))
            try:
                if delete_session and getattr(self, "sid", None) \
                        and not self.dead and self.proc.poll() is None:
                    for method in ("session/close", "session/delete"):
                        try:
                            self.request(method, {"sessionId": self.sid}, 3)
                            if method == "session/delete":
                                deleted = True
                        except Exception as exc:
                            if method == "session/delete" and _definitively_gone(exc):
                                deleted = True
            except BaseException as exc:  # noqa: BLE001
                failures.append(exc)
            finally:
                self.dead = True
                self._teardown = True
                with self._inbox_cond:
                    self._inbox_cond.notify_all()
                attempt(lambda: self.owner.stop())
                attempt(lambda: self.owner.close())
                def wait_proc():
                    try:
                        self.proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        attempt(lambda: self.owner.stop(force=True))
                        attempt(lambda: self.proc.kill())
                        self.proc.wait(timeout=2)
                attempt(wait_proc)
                # Wake the writer; a writer blocked on a full pipe
                # gets EPIPE once the process above is dead. Pending
                # frames are cancelled first so the sentinel is not
                # queued behind a full send queue.
                def wake_writer():
                    while True:
                        try:
                            item = self._send_queue.get_nowait()
                        except queue.Empty:
                            break
                        if item is not None:
                            item[2]["cancelled"] = True
                            item[1].set()
                    self._send_queue.put_nowait(None)
                if self._writer is not None and self._writer.is_alive():
                    attempt(wake_writer)
                threads = [t for t in [*self.readers, self._writer]
                           if t is not None
                           and t is not threading.current_thread()]
                for thread in threads:
                    attempt(lambda t=thread: t.join(timeout=1))
                # Closing a stream another thread is blocked reading/
                # writing can itself block; only close streams whose
                # thread finished (daemon threads + dead process
                # release the rest).
                pump, stderr = (self.readers + [None, None])[:2]
                streams = ((self.proc.stdin, self._writer),
                           (self.proc.stdout, pump),
                           (self.proc.stderr, stderr))
                for stream, thread in streams:
                    if thread is None or not thread.is_alive():
                        attempt(stream.close)
                if getattr(self, "companion", None) is not None:
                    attempt(self.companion.close)
                if remove_workspace:
                    attempt(self._cleanup_workspace)
                def unregister():
                    with self.client._lock:
                        self.client._processes.discard(self.owner)
                        self.client._connections.discard(self)
                        if not self.client._processes:
                            self.client.is_closed = True
                attempt(unregister)
            for exc in failures:
                if not isinstance(exc, Exception):
                    raise exc
            if delete_session and getattr(self, "sid", None) and not deleted:
                _LOG.warning("opencode-bridge session delete unconfirmed "
                             "session_hash=%s", _short_hash(self.sid))
            return deleted
        finally:
            self._close_owner = None
            self._close_lock.release()


class _StatelessFork(Exception):
    """Fork request with no resumed binding: unwind pooled creation
    (releasing the create lock) and run stateless instead of seeding
    or polluting a pooled main session."""


_FORK_SIGNATURES = (
    "Review the conversation above and consider saving to memory",
    "Review the conversation above and update the skill library",
    "Review the conversation above and update two things",
    "The user asked a quick SIDE question with /btw",
    "Answer ONLY the side question, using the conversation above as context",
)

def _is_fork_request(messages):
    """Hermes cache-parity fork (bg-review/btw/refine): same scope/tools,
    snapshot + signature prompt. Must fork, never pollute main session."""
    # Only the LAST user message can be the fork prompt, and Hermes
    # fork prompts START with the signature. A signature quoted,
    # pasted or asked about mid-message is a normal main turn:
    # substring matching forked it away and left main stale.
    for message in reversed(messages or []):
        if message.get("role") == "user":
            text = render_content(message.get("content")).lstrip()
            return any(text.startswith(sig) for sig in _FORK_SIGNATURES)
    return False


class _Pooled:
    def __init__(self, conn, model, effort, tools_hash=""):
        self.conn, self.model, self.effort = conn, model, effort
        self.tools_hash = tools_hash
        # Tool protocol last taught to the main / candidate session
        # ("companion" or "acp"), persisted in the binding so a mode
        # switch after restart re-teaches on the first delta instead
        # of delta-ing a session taught the other protocol.
        self.mode = None
        self.candidate_mode = None
        # Transcript prompt format last taught to main/candidate.
        # New sessions seed labels; restored pre-0.5.4 state has no
        # promptFormat and re-teaches once on its first delta.
        self.prompt_format = _PROMPT_FORMAT
        self.candidate_prompt_format = _PROMPT_FORMAT
        # Protocol the shared workspace files (plugin + policy) are
        # currently synced to; main/candidate subprocesses share one
        # workspace, so flipping it under a live opposite-protocol
        # connection must retire that connection first.
        self.workspace_mode = None
        self.busy = False
        # Claims are taken under _POOL_LOCK at retrieval/creation,
        # before pooled.lock is held: reap and dead-pool eviction must
        # skip an entry a caller has claimed or is queued on, not only
        # one already mid-prompt (busy).
        self.claims = 0
        # A resumed session's live mode/model/effort is unconfirmed
        # (state may be stale or model missing): force _configure on
        # the first prompt after resume instead of trusting state.
        self.needs_configure = False
        self.candidate_needs_configure = False
        self.lock = _FairLock()
        self.sent = []          # canonical messages already in session
        self.sent_hashes = []
        self.sent_roles = []
        self.last_answer = ""
        self.last_used = time.monotonic()
        self.hermes_session_id = ""
        self.scope = ""
        # Divergent transcript seen once (undo/compress/edit) lives in
        # a RETAINED candidate session seeded with that transcript:
        # if the next call extends it, candidate is promoted to main
        # and old main deleted once; if main extends instead,
        # candidate drops. Never a deleted stateless guess.
        self.candidate_conn = None
        self.candidate_sent = []
        self.candidate_hashes = []
        self.candidate_roles = []
        self.candidate_answer = ""
        self.candidate_model = None
        self.candidate_effort = None
        self.candidate_tools_hash = ""
        self.candidate_state = None  # persisted candidate, not yet resumed
        self.pending_delete_sids = []
        self.pending_system = []  # system update owed after resume
        # Prompt dispatched but failed: the session may already hold
        # that turn, so its fingerprint no longer proves what a delta
        # would duplicate. Uncertain sessions are never delta/fork
        # targets again; recovery is a full candidate seed.
        self.uncertain = False
        self.candidate_uncertain = False
        # Fingerprint of the transcript whose prompt was dispatched
        # but interrupted/failed (steering redirect, stop, timeout):
        # that turn is already recorded in the OpenCode session, so
        # the Hermes retry (partial assistant + correction/steer
        # appended) must delta only the new rows on the SAME session
        # instead of seeding a new candidate conversation and losing
        # the steering row from both chats.
        self.inflight_hashes = []
        self.inflight_roles = []
        self.candidate_inflight_hashes = []
        self.candidate_inflight_roles = []
        # Whether any output/tool/parked event was observed for the
        # in-flight prompt.  Admission/promotion in OpenCode is only
        # acked once output is seen: with no observed output the
        # prompt may never have landed (cancel raced dispatch), so
        # recovery must re-send the full transcript on the SAME
        # session (visible duplication) instead of delta-ing only
        # the correction and silently losing the original turn.
        self.inflight_observed = False
        self.candidate_inflight_observed = False
        # Live companion prompt blocked in executor awaiting Hermes
        # tool results (main / candidate / fork).  In-memory only:
        # a restart cannot resume a blocked fiber, so state marks
        # the binding uncertain while parked and recovery reseeds.
        self.parked = None
        self.candidate_parked = None
        self.fork_parked = None

    def set_sent(self, incoming, answer):
        self.sent = list(incoming)
        self.sent_hashes = _message_hashes(incoming)
        self.sent_roles = _message_roles(incoming)
        self.last_answer = answer
        # Every success path that records a new sent fingerprint
        # must clear the stale in-flight fingerprint: leaving it
        # would let a later uncertain turn "recover" against a
        # transcript the session has already moved past.
        # ``uncertain`` is NOT cleared here: a parked segment sets
        # it after set_sent, and restart recovery needs it.
        self.inflight_hashes = []
        self.inflight_roles = []
        self.inflight_observed = False

    def set_candidate(self, conn, incoming, answer, model, effort, tools_hash,
                      mode=None):
        self.candidate_conn = conn
        self.candidate_sent = list(incoming)
        self.candidate_hashes = _message_hashes(incoming)
        self.candidate_roles = _message_roles(incoming)
        self.candidate_answer = answer
        self.candidate_model, self.candidate_effort = model, effort
        self.candidate_tools_hash = tools_hash
        if mode is not None:
            self.candidate_mode = mode
        self.candidate_prompt_format = _PROMPT_FORMAT
        self.candidate_state = None
        self.candidate_needs_configure = False
        self.candidate_uncertain = False
        self.candidate_inflight_hashes = []
        self.candidate_inflight_roles = []
        self.candidate_inflight_observed = False

    def clear_candidate(self):
        self.candidate_conn = None
        self.candidate_sent, self.candidate_hashes = [], []
        self.candidate_roles, self.candidate_answer = [], ""
        self.candidate_model = self.candidate_effort = None
        self.candidate_tools_hash = ""
        self.candidate_mode = None
        self.candidate_prompt_format = _PROMPT_FORMAT
        self.candidate_state = None
        self.candidate_needs_configure = False
        self.candidate_uncertain = False
        self.candidate_inflight_hashes = []
        self.candidate_inflight_roles = []
        self.candidate_inflight_observed = False
        self.candidate_parked = None


_STATE_FILE = "bridge-session.json"
_STATE_TTL_SECONDS = 30 * 24 * 3600.0


_HASH_RE = re.compile(r"[0-9a-f]{64}")


def _valid_hashes_roles(hashes, roles):
    # Empty hashes are invalid, not "nothing sent": resuming with an
    # empty fingerprint would delta-prompt the whole transcript into
    # a session that may already contain it.
    return (isinstance(hashes, list) and bool(hashes)
            and all(isinstance(h, str) and _HASH_RE.fullmatch(h)
                    for h in hashes)
            and isinstance(roles, list) and len(roles) == len(hashes)
            and all(role is None or (isinstance(role, str) and role)
                    for role in roles))


def _valid_optional_str(value):
    return value is None or isinstance(value, str)


def _valid_candidate(candidate, main_sid):
    if candidate is None:
        return True
    if not isinstance(candidate, dict):
        return False
    sid = candidate.get("sessionId")
    if "uncertain" in candidate and not isinstance(candidate["uncertain"], bool):
        return False
    if "inflightHashes" in candidate and not _valid_hashes_roles(
            candidate.get("inflightHashes"), candidate.get("inflightRoles")):
        return False
    if ("inflightObserved" in candidate
            and not isinstance(candidate["inflightObserved"], bool)):
        return False
    return (isinstance(sid, str) and bool(sid) and sid != main_sid
            and _valid_hashes_roles(candidate.get("sentHashes"),
                                    candidate.get("sentRoles"))
            and isinstance(candidate.get("lastAnswer"), str)
            and _valid_optional_str(candidate.get("model"))
            and _valid_optional_str(candidate.get("effort"))
            and _valid_optional_str(candidate.get("toolsHash"))
            and candidate.get("mode") in (None, "companion", "acp"))


def _read_state(workspace):
    """Persisted binding, or None when absent/corrupt. Every field a
    later turn trusts is type-checked here: a malformed fingerprint,
    pending-delete list, answer, or candidate must fall back to a
    fresh seed, never crash mid-turn or delete the wrong sessions.
    model/effort may be missing (older state): that is valid, and the
    caller must not assume the requested model is already in force."""
    try:
        with open(os.path.join(workspace, _STATE_FILE), encoding="utf-8") as fh:
            state = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    sid = state.get("sessionId")
    if not isinstance(sid, str) or not sid:
        return None
    if not _valid_hashes_roles(state.get("sentHashes"),
                               state.get("sentRoles")):
        return None
    if not isinstance(state.get("lastAnswer"), str):
        return None
    for field in ("model", "effort", "toolsHash",
                  "hermesSessionId", "scopeHash"):
        if not _valid_optional_str(state.get(field)):
            return None
    if state.get("mode") not in (None, "companion", "acp"):
        return None
    # promptFormat is only a migration hint: unknown/future values
    # normalize to legacy (re-teach once), never discard the binding
    # and duplicate the transcript into a new session.
    if state.get("promptFormat") != _PROMPT_FORMAT:
        state["promptFormat"] = None
    if isinstance(state.get("candidate"), dict) and \
            state["candidate"].get("promptFormat") != _PROMPT_FORMAT:
        state["candidate"]["promptFormat"] = None
    if "v" in state and (not isinstance(state["v"], int)
                         or isinstance(state["v"], bool)):
        return None
    if "uncertain" in state and not isinstance(state["uncertain"], bool):
        return None
    if "inflightHashes" in state and not _valid_hashes_roles(
            state.get("inflightHashes"), state.get("inflightRoles")):
        return None
    if ("inflightObserved" in state
            and not isinstance(state["inflightObserved"], bool)):
        return None
    pending = state.get("pendingDeleteSids", [])
    if (not isinstance(pending, list)
            or not all(isinstance(item, str) and item for item in pending)):
        return None
    candidate = state.get("candidate")
    if not _valid_candidate(candidate, sid):
        return None
    # Pending deletes must never name the live main/candidate: a
    # flush would delete the session the binding still points at.
    live = {sid}
    if isinstance(candidate, dict):
        live.add(candidate["sessionId"])
    if live.intersection(pending):
        return None
    return state


def _write_state(pooled):
    """Persist durable binding (profile workspace + cache scope) so a
    gateway restart/reap/client-close resumes the same ACP session
    with a delta instead of session/new orphaning the old visible
    conversation. Hashes/roles/ids are stored, plus the last
    assistant answer in plaintext (main and candidate) for the
    answer-match proof — never the full transcript. The file is
    written 0600 for that reason. Candidate + pending-delete state
    persist too, so compression proof survives a restart between
    candidate and promotion."""
    state = {
        "v": 2,
        "sessionId": pooled.conn.sid,
        "sentHashes": pooled.sent_hashes or _message_hashes(pooled.sent),
        "sentRoles": pooled.sent_roles or _message_roles(pooled.sent),
        "lastAnswer": pooled.last_answer,
        "model": pooled.model,
        "effort": pooled.effort,
        "toolsHash": pooled.tools_hash,
        "mode": getattr(pooled, "mode", None),
        "promptFormat": getattr(pooled, "prompt_format", None),
        "hermesSessionId": pooled.hermes_session_id,
        "scopeHash": _short_hash(pooled.scope),
        "pendingDeleteSids": list(pooled.pending_delete_sids),
        "uncertain": bool(getattr(pooled, "uncertain", False)),
        "candidate": None,
    }
    if getattr(pooled, "inflight_hashes", None):
        state["inflightHashes"] = list(pooled.inflight_hashes)
        state["inflightRoles"] = list(pooled.inflight_roles)
        state["inflightObserved"] = bool(
            getattr(pooled, "inflight_observed", False))
    candidate_sid = (pooled.candidate_conn.sid if pooled.candidate_conn
                     else (pooled.candidate_state or {}).get("sessionId"))
    if candidate_sid:
        state["candidate"] = {
            "sessionId": candidate_sid,
            "sentHashes": pooled.candidate_hashes,
            "sentRoles": pooled.candidate_roles,
            "lastAnswer": pooled.candidate_answer,
            "model": pooled.candidate_model,
            "effort": pooled.candidate_effort,
            "toolsHash": pooled.candidate_tools_hash,
            "mode": getattr(pooled, "candidate_mode", None),
            "promptFormat": getattr(
                pooled, "candidate_prompt_format", None),
            "uncertain": bool(getattr(pooled, "candidate_uncertain", False)),
        }
        if getattr(pooled, "candidate_inflight_hashes", None):
            state["candidate"]["inflightHashes"] = list(
                pooled.candidate_inflight_hashes)
            state["candidate"]["inflightRoles"] = list(
                pooled.candidate_inflight_roles)
            state["candidate"]["inflightObserved"] = bool(
                getattr(pooled, "candidate_inflight_observed", False))
    path = os.path.join(pooled.conn.workspace, _STATE_FILE)
    # Unique tmp: a gateway and a CLI worker for the same scope must
    # not interleave writes into one shared tmp file.
    tmp = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        # 0600 from creation (lastAnswer is plaintext).
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
            fh.flush()
            os.fsync(fh.fileno())  # durable before replace, not just buffered
        os.replace(tmp, path)
        if os.name == "posix":
            # Fsync the directory so the rename itself survives a crash;
            # without it the old binding can reappear after promotion
            # already deleted the session it points at.
            dir_fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        return True
    except OSError as exc:
        # Visible, never silent: callers gate session deletion on this
        # result, and a stale binding must be diagnosable from logs.
        # Still not raised: failing a completed prompt would make
        # Hermes retry and duplicate the turn.
        _LOG.warning("opencode-bridge state write failed errno=%s "
                     "session_hash=%s", exc.errno,
                     _short_hash(pooled.conn.sid))
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return False


# Module-global: Hermes creates a fresh client per request (shared=False),
# so the pool must outlive client instances. Bridge sees only ids +
# transcript (never Hermes commands): /new changes scope -> new pooled
# session naturally; undo/retry/compress diverge -> prefix rule resyncs.
# Background review / /btw / refine share scope+tools byte-identically
# (Hermes cache-parity fork), so they are detected by prompt signature
# and run on an ACP session/fork, never delta-appended to main.
_POOL = {}
_POOL_LOCK = threading.Lock()
_POOL_COND = threading.Condition(_POOL_LOCK)
_POOL_MAX = 8
_POOL_IDLE_SECONDS = 1800.0
# Admission: keys with a creation in flight reserve a pool slot
# before spawning, so concurrent distinct conversations cannot
# overshoot _POOL_MAX subprocesses while the pool looks under-full.
_POOL_RESERVATIONS = set()
_POOL_ADMISSION = deque()   # FIFO tickets (lists) waiting for a slot
# Keys whose popped entry is still being torn down outside the pool
# lock: a same-key creator must wait for teardown, never resume a
# session whose old subprocess is still stopping.
_POOL_TEARDOWN = {}


def _parked_live(parked):
    # A parked prompt whose ACP prompt already finished (done) must
    # not pin the pool entry forever: reap/eviction/mode-switch may
    # retire it, and the next turn recovers via the binding.
    return parked is not None and not parked.done.is_set()


def _entry_busy(entry):
    return bool(getattr(entry, "busy", False)
                or getattr(entry, "claims", 0)
                or _parked_live(getattr(entry, "parked", None))
                or _parked_live(getattr(entry, "candidate_parked", None))
                or _parked_live(getattr(entry, "fork_parked", None)))


def _pop_entry_locked(key):
    """Pop a pool entry and register its teardown. Caller holds
    _POOL_LOCK; the actual close happens in _close_victims after
    the lock is released (close waits on process exit/thread joins
    and must never stall every gateway thread behind _POOL_LOCK)."""
    entry = _POOL.pop(key)
    _POOL_TEARDOWN[key] = threading.Event()
    _POOL_COND.notify_all()
    return (key, entry)


def _pool_reap_locked(now=None, exclude=None, make_room=False):
    """Collect reap/eviction victims; caller holds _POOL_LOCK and
    must _close_victims() them after releasing it.

    Never close a session mid-prompt/fork or claimed by a caller
    that retrieved/just created it but has not set busy yet: busy
    and claimed entries are skipped even when idle-expired or over
    capacity (last_used is set at prompt start, so a long prompt
    must not look idle). exclude protects a just-inserted entry
    from its own insertion reap. make_room also evicts the oldest
    idle entry when the pool is merely full, for admission."""
    now = now or time.monotonic()
    victims = []
    # Reap/evict stops only the subprocess: session + workspace state
    # stay on disk and the next call resumes the same conversation
    # (session/resume + delta) instead of deleting it and starting a
    # new visible chat. Expired state is pruned on pooled creation.
    for key in [k for k, v in _POOL.items()
                if v is not exclude and not _entry_busy(v)
                and now - v.last_used > _POOL_IDLE_SECONDS]:
        victims.append(_pop_entry_locked(key))
    limit = _POOL_MAX - 1 if make_room else _POOL_MAX
    while len(_POOL) + len(_POOL_RESERVATIONS) > limit:
        idle = [k for k, v in _POOL.items()
                if v is not exclude and not _entry_busy(v)]
        if not idle:
            break
        oldest = min(idle, key=lambda k: _POOL[k].last_used)
        victims.append(_pop_entry_locked(oldest))
    return victims


def _close_victims(victims):
    """Tear down popped entries outside _POOL_LOCK. Every victim is
    attempted and its teardown registration cleared even if a close
    raises, so same-key creators are never wedged waiting."""
    failures = []
    for key, entry in victims or []:
        try:
            for conn in (entry.conn, entry.candidate_conn):
                if conn is not None:
                    try:
                        conn.close(delete_session=False,
                                   remove_workspace=False)
                    except BaseException as exc:  # noqa: BLE001
                        failures.append(exc)
        finally:
            with _POOL_COND:
                event = _POOL_TEARDOWN.pop(key, None)
                if event is not None:
                    event.set()
                _POOL_COND.notify_all()
    for exc in failures:
        if not isinstance(exc, Exception):
            raise exc


def _pool_reap(now=None, exclude=None):
    with _POOL_LOCK:
        victims = _pool_reap_locked(now=now, exclude=exclude)
    _close_victims(victims)


def _wait_teardown(key, deadline, cancelled):
    """Wait until no popped entry for key is mid-teardown."""
    while True:
        with _POOL_LOCK:
            event = _POOL_TEARDOWN.get(key)
        if event is None:
            return
        if cancelled is not None and cancelled.is_set():
            raise RuntimeError("OpenCode ACP request was cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                "OpenCode ACP timed out waiting for the previous "
                "session subprocess to stop; no prompt was sent")
        event.wait(min(0.05, remaining))


def _pool_admit(key, deadline, cancelled):
    """Reserve a pool slot for a creation, FIFO, bounded by the
    caller's deadline/cancellation. Evicts oldest idle (resumable)
    entries to make room; waits while every entry is busy/claimed
    instead of spawning past _POOL_MAX. Returns with the slot in
    _POOL_RESERVATIONS; caller converts it on insertion or releases
    it on failure."""
    ticket = [key]
    with _POOL_LOCK:
        _POOL_ADMISSION.append(ticket)
    try:
        while True:
            victims = []
            with _POOL_COND:
                while True:
                    if cancelled is not None and cancelled.is_set():
                        raise RuntimeError(
                            "OpenCode ACP request was cancelled")
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "OpenCode ACP pool is full of active "
                            "conversations; timed out waiting for a "
                            "slot, no prompt was sent")
                    if _POOL_ADMISSION and _POOL_ADMISSION[0] is ticket:
                        victims = _pool_reap_locked(make_room=True)
                        if len(_POOL) + len(_POOL_RESERVATIONS) \
                                < _POOL_MAX:
                            _POOL_RESERVATIONS.add(key)
                            _POOL_ADMISSION.popleft()
                            _POOL_COND.notify_all()
                            break
                        if victims:
                            break
                    _POOL_COND.wait(0.05)
            _close_victims(victims)
            with _POOL_LOCK:
                if key in _POOL_RESERVATIONS:
                    return
    except BaseException:
        with _POOL_COND:
            try:
                _POOL_ADMISSION.remove(ticket)
            except ValueError:
                pass
            _POOL_COND.notify_all()
        raise


def _pool_release_reservation(key):
    with _POOL_COND:
        _POOL_RESERVATIONS.discard(key)
        _POOL_COND.notify_all()


# Per-key creation locks: concurrent first calls for one conversation
# must not both spawn sessions/workspaces (sibling suffix dirs).
# Refcounted FIFO locks: the registry entry is deleted when the
# last holder/waiter leaves, so distinct scopes over a long-lived
# gateway do not leak a lock (and the scope string) per conversation
# forever. Waiters hold a reference from reservation, so an entry
# can never be deleted under a queued waiter.
_CREATE_LOCKS = {}   # key -> [_FairLock, refcount]


def _create_lock_reserve(key):
    with _POOL_LOCK:
        entry = _CREATE_LOCKS.setdefault(key, [_FairLock(), 0])
        entry[1] += 1
        return entry[0], entry[0].reserve()


def _create_lock_unref(key, lock):
    with _POOL_LOCK:
        entry = _CREATE_LOCKS.get(key)
        if entry is not None and entry[0] is lock:
            entry[1] -= 1
            if entry[1] <= 0:
                del _CREATE_LOCKS[key]


def _create_lock_release(key, lock):
    lock.release()
    _create_lock_unref(key, lock)


def _create_lock_abandon(key, lock, ticket):
    lock.cancel_ticket(ticket)
    _create_lock_unref(key, lock)



class _ParkedPrompt:
    """One ACP session/prompt that may park in companion executors.

    The prompt runs on its own thread because returning tool calls to
    Hermes must not end the OpenCode prompt: the executor HTTP handler
    stays blocked until the next Hermes request delivers the result,
    then the same prompt continues to the next tool batch or final
    answer.  wait_segment() returns one segment at a time (parked
    batch or final), with only that segment's new text/reasoning."""

    def __init__(self, client, conn, prompt, sid, tools, tool_choice,
                 model=None, effort=None, media=None):
        self.client, self.conn, self.sid = client, conn, sid
        self.server = conn.companion
        self.tools, self.tool_choice = tools, tool_choice
        # Model/effort this prompt actually started on: a Hermes
        # model/effort switch arriving with the tool results cannot
        # reconfigure a blocked prompt, so state must keep claiming
        # these until the next delta configures the switch.
        self.model, self.effort = model, effort
        self.mode = "companion"
        self.cancel_token = getattr(conn, "cancel_token", None) or client._current_token()
        self.pending_system = []  # system update owed after continue
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.text_parts = _StreamParts(
            "content", getattr(client, "_stream_sink", None))
        self.reasoning_parts = _StreamParts(
            "reasoning", getattr(client, "_stream_sink", None))
        self._text_offset = 0
        self._reasoning_offset = 0
        self.returned_batches = []   # list[list[ParkedCall]]
        self.sent_hashes = []
        self.sent_roles = []
        self.aborted = False
        conn._parked_prompt = self
        self.thread = threading.Thread(
            target=self._run, args=(prompt, media or []), daemon=True)
        self.thread.start()

    def _run(self, prompt, media=()):
        try:
            # Approval parking can outlive one Hermes turn timeout;
            # segment waits govern active model work, this deadline
            # only bounds the whole blocked prompt (12h, matching
            # ACP-supplied tool execution limits).
            self.result = self.conn.request(
                "session/prompt",
                {"sessionId": self.sid,
                 "prompt": [{"type": "text", "text": prompt},
                            *media]},
                12 * 3600.0,
                text_parts=self.text_parts,
                reasoning_parts=self.reasoning_parts)
        except BaseException as exc:  # noqa: BLE001 - segment raises it
            self.error = exc
        finally:
            self.done.set()
            if getattr(self.conn, "_parked_prompt", None) is self:
                self.conn._parked_prompt = None

    def _segment_text(self):
        text = "".join(self.text_parts)
        reasoning = "".join(self.reasoning_parts)
        segment = (text[self._text_offset:],
                   reasoning[self._reasoning_offset:])
        self._text_offset = len(text)
        self._reasoning_offset = len(reasoning)
        return segment

    @staticmethod
    def _records(batch):
        for call in batch:
            if not getattr(call, "hermes_id", None):
                call.hermes_id = "call_" + uuid.uuid4().hex
        return [Record(
            id=call.hermes_id, type="function", call_id=call.hermes_id,
            response_item_id=None,
            function=Record(
                name=call.name,
                arguments=json.dumps(call.arguments,
                                     ensure_ascii=False)))
            for call in batch]

    def wait_segment(self, timeout_seconds):
        deadline = time.monotonic() + effective_timeout(timeout_seconds)
        while True:
            if self.text_parts or self.reasoning_parts \
                    or self.returned_batches:
                self.conn._prompt_observed = True
            if self.client._is_cancelled(getattr(self, "cancel_token", None)):
                self.abort("cancelled")
                raise RuntimeError("OpenCode ACP request was cancelled")
            # Real segment deadline, racing prompt completion via
            # done: slicing to now+0.1 made wait_batch return empty
            # batches it then had to re-wait, and its announced-
            # sibling wait never saw the true deadline.
            batch = self.server.wait_batch(
                deadline,
                cancelled=getattr(self, "cancel_token", None) or self.client._cancelled,
                session_id=self.sid, done=self.done)
            if batch and self.done.is_set():
                # Batch-vs-done race: the prompt already finished
                # (executor aborted/errored) while calls were
                # parking.  Returning those calls would execute
                # tools whose executor is gone and then duplicate
                # on reseed; the prompt result/error wins.
                if self.error is not None:
                    self.server.abort("prompt failed",
                                      session_id=self.sid)
                    raise self.error
                batch = []
            if batch:
                self.returned_batches.append(batch)
                self.conn._prompt_observed = True  # parked event
                text, reasoning = self._segment_text()
                _diag("companion-parked", None, None, None, self.sid,
                      calls=len(batch))
                return _Outcome(text, reasoning,
                                calls=self._records(batch), parked=self)
            if self.done.is_set():
                # A batch may have parked in the same instant the
                # prompt finished (executor error path): prefer the
                # prompt result/error, parked calls are aborted.
                if self.error is not None:
                    self.server.abort("prompt failed",
                                      session_id=self.sid)
                    raise self.error
                result = self.result or {}
                stop_reason = result.get("stopReason")
                # Any calls still parked for this finished prompt
                # are dead: abort them so their executors fail fast
                # instead of blocking on a result nobody will send.
                self.server.abort("prompt finished",
                                  session_id=self.sid)
                text, reasoning = self._segment_text()
                if stop_reason == "cancelled":
                    raise RuntimeError("OpenCode ACP request was cancelled")
                if not text.strip() and not "".join(self.text_parts).strip() \
                        and stop_reason != "refusal":
                    raise RuntimeError(
                        "OpenCode returned no assistant text; "
                        "not treating this as success")
                return _Outcome(
                    text, reasoning,
                    usage=_usage_record(result.get("usage")),
                    stop_reason=stop_reason)
            if time.monotonic() >= deadline:
                self.abort("segment timeout")
                self.conn.dead = True
                raise TimeoutError(
                    "OpenCode ACP timed out during session/prompt; "
                    "connection marked dead")

    def abort(self, reason):
        if self.aborted:
            return
        self.aborted = True
        self.server.abort(reason, session_id=self.sid)
        if not self.done.is_set() and not self.conn.dead:
            try:
                self.conn.send(
                    {"jsonrpc": "2.0", "method": "session/cancel",
                     "params": {"sessionId": self.sid}},
                    deadline=time.monotonic() + 3, bypass_cancel=True)
            except Exception:
                self.conn.dead = True


def _terminal_remainder(final, streamed):
    """Unstreamed suffix of final, given what already streamed.

    Exact prefix -> suffix.  Final that is only the streamed text
    stripped/trimmed -> nothing (already sent).  Final extending the
    stripped streamed prefix (envelope prose folded into reasoning
    after a strip) -> only the extension.  Anything else is new
    transformed text and rides whole."""
    if not final:
        return ""
    if not streamed:
        return final
    if final.startswith(streamed):
        return final[len(streamed):]
    stripped = streamed.strip()
    if stripped and final.startswith(stripped):
        return final[len(stripped):].lstrip("\n")
    if stripped and stripped.startswith(final.strip()):
        return ""
    return final


class OpenCodeBridgeClient:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    # Stream sink is per-thread: concurrent calls sharing one client
    # (main + aux, or two scopes) must not overwrite each other's
    # sink and cross/lose fragments.  The streaming worker sets it
    # in its own thread; _prompt_on reads it in that same thread.
    @property
    def _stream_sink(self):
        local = self.__dict__.get("_stream_local")
        return getattr(local, "sink", None) if local is not None else None

    @_stream_sink.setter
    def _stream_sink(self, sink):
        local = self.__dict__.get("_stream_local")
        if local is None:
            local = threading.local()
            self.__dict__["_stream_local"] = local
        local.sink = sink

    def __init__(self, *, command=None, args=None, acp_command=None, acp_args=None, **kwargs):
        # Tool protocol mode: explicit kwarg (mode/companion_mode)
        # wins, else HERMES_OPENCODE_BRIDGE_MODE env, else companion.
        explicit = kwargs.pop("mode", None)
        if explicit is None:
            explicit = kwargs.pop("companion_mode", None)
        else:
            kwargs.pop("companion_mode", None)
        self.mode = resolve_mode(explicit)
        self.companion_mode = self.mode == "companion"
        self.catalog = resolve_catalog(kwargs.pop("catalog", None))
        self.command = acp_command or command or opencode_command()
        self.args = list(acp_args or args or ["acp"])
        self.workspace = str(WORKSPACE)
        self.base_url = BASE_URL
        self.chat = Record(completions=Record(create=self._create_chat_completion))
        self.is_closed = False
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._processes = set()
        self._connections = set()
        self._max_tokens = None
        self._last_stop_reason = None
        self._modalities_cache = ({}, 0.0)
        self._stream_local = threading.local()
        self._token_local = threading.local()
        self._active_tokens = set()

    # Per-request cancel token: concurrent main+aux on one client
    # must not poison each other.  cancel() with no token is the
    # Hermes client-lifecycle stop (all requests); cancel(token)
    # stops only that request (streaming generator close).
    def _begin_request(self, token=None):
        token = token or threading.Event()
        # Reuse after close(): a new request reopens the client.
        # (Reuse after cancel() still fails on _cancelled, which
        # close() does not set.)
        self.is_closed = False
        with self._lock:
            self._active_tokens.add(token)
        self._token_local.token = token
        return token

    def _end_request(self, token):
        with self._lock:
            self._active_tokens.discard(token)
        if getattr(self._token_local, "token", None) is token:
            self._token_local.token = None

    def _current_token(self):
        return getattr(self._token_local, "token", None)

    def _is_cancelled(self, token=None):
        return (self._cancelled.is_set()
                or (token is not None and token.is_set()))

    def cancel(self, token=None):
        if token is None:
            self._cancelled.set()
            with self._lock:
                tokens = tuple(self._active_tokens)
            for active in tokens:
                active.set()
        else:
            token.set()
        # is_closed only when actually closing the client: a
        # per-request token cancel (streaming generator close) must
        # not mark a client with other live requests closed.
        if token is None:
            self.is_closed = True
        with self._lock:
            connections = tuple(self._connections)
            processes = tuple(self._processes)
        # Idle pooled survives client close (pool-owned), UNLESS a
        # companion prompt is parked in Hermes tool execution /
        # approval: conn.busy is False then, but the OpenCode
        # prompt is live and interruption must abort it (session/
        # cancel bypass + executor abort), mark binding uncertain.
        stop_owners = set()
        sent_cancel = False
        for conn in connections:
            if token is not None and getattr(conn, "cancel_token", None) is not token:
                continue
            parked = getattr(conn, "_parked_prompt", None)
            if parked is not None and not parked.done.is_set():
                parked.abort("cancelled")
                sent_cancel = True
                conn.dead = True
                stop_owners.add(conn.owner)
                with _POOL_LOCK:
                    entries = list(_POOL.values())
                for entry in entries:
                    for attr, uncertain in (
                            ("parked", "uncertain"),
                            ("candidate_parked", "candidate_uncertain"),
                            ("fork_parked", None)):
                        if getattr(entry, attr, None) is parked:
                            if uncertain:
                                setattr(entry, uncertain, True)
                            elif attr == "fork_parked":
                                # Fork session has no binding of its
                                # own: pending-delete it or it
                                # orphans in OpenCode's GUI forever.
                                self._pending_delete(entry, parked.sid)
                            setattr(entry, attr, None)
                            try:
                                _write_state(entry)
                            except Exception:
                                pass
            elif getattr(conn, "companion", None) is not None and (
                    conn.busy
                    or getattr(conn, "_active_gen", None) is not None):
                conn.companion.abort("cancelled", session_id=None)
                if conn.sid and not conn.dead:
                    conn._send_cancel({"sessionId": conn.sid},
                                      timeout=0.5)
                    sent_cancel = True
            elif (conn.busy
                  or getattr(conn, "_active_gen", None) is not None) \
                    and conn.sid and not conn.dead:
                # Aux/discovery conns never set busy; an active
                # request generation is the busy signal there.
                # Synchronous session/cancel BEFORE stopping the
                # process: the request thread only polls its cancel
                # flag every 0.1s, so SIGTERM from owner.stop()
                # below could land before its cancel frame was
                # ever written. Writing it here puts the frame in
                # the pipe first; brief grace lets OpenCode act.
                conn._send_cancel({"sessionId": conn.sid}, timeout=0.5)
                sent_cancel = True
        if sent_cancel:
            time.sleep(0.2)
        pooled_owners = {conn.owner for conn in connections
                         if conn.pooled and not conn.busy
                         and conn.owner not in stop_owners}
        for owner in processes:
            if token is not None and owner not in stop_owners and any(
                    c.owner is owner and getattr(c, "cancel_token", None) is not token
                    for c in connections):
                continue
            if owner not in pooled_owners:
                try:
                    owner.stop()
                except Exception:
                    pass

    def close(self):
        """Normal Hermes request-client close (request_complete /
        error cleanup), NOT an interrupt: Hermes abort/stop/redirect
        calls cancel() directly (client_lifecycle abort path), while
        close() runs after every API call including a parked
        tool-call segment.  Aborting the parked prompt here killed
        the OpenCode session mid-tool-execution on every tool batch
        (log 2026-12-16 06:27: parked -> client closed
        request_complete -> pool-miss/resume/divergence/candidate
        seed, steering row lost).  Preserve ONLY pooled idle/parked
        connections for adoption by the next request client.  A
        pooled connection that is busy with a non-parked prompt is
        cancelled (session/cancel + stop), exactly like cancel():
        preserving it would leave a prompt running under a closed
        client with nobody able to steer or reap it.  Non-pooled
        (aux/discovery) processes stop as before."""
        self.is_closed = True
        with self._lock:
            connections = tuple(self._connections)
            processes = tuple(self._processes)
        preserve_owners = set()
        cancel_conns = []
        for conn in connections:
            parked = getattr(conn, "_parked_prompt", None)
            parked_live = parked is not None and not parked.done.is_set()
            # Pooled busy is conn.busy (set for the whole turn):
            # a parked prompt blocked in Hermes tool execution
            # still has an active request generation, but conn.busy
            # is False and it must be preserved.  A live
            # _parked_prompt on a busy conn is an active segment
            # still generating: busy non-parked, must cancel.
            # Non-pooled (aux) conns never set busy; there an
            # active generation is the busy signal.
            busy = bool(getattr(conn, "busy", False)
                        or (not conn.pooled
                            and getattr(conn, "_active_gen", None)
                            is not None))
            if conn.pooled and not busy:
                preserve_owners.add(conn.owner)
            elif busy:
                cancel_conns.append(conn)
        sent_cancel = False
        for conn in cancel_conns:
            parked = getattr(conn, "_parked_prompt", None)
            if parked is not None and not parked.done.is_set():
                parked.abort("cancelled")
                conn.dead = True
                sent_cancel = True
                continue
            if getattr(conn, "companion", None) is not None:
                try:
                    conn.companion.abort("cancelled",
                                         session_id=conn.sid)
                except Exception:
                    pass
            if conn.sid and not conn.dead:
                conn._send_cancel({"sessionId": conn.sid}, timeout=0.5)
                sent_cancel = True
        if sent_cancel:
            time.sleep(0.2)
        for owner in processes:
            if owner not in preserve_owners:
                try:
                    owner.stop()
                except Exception:
                    pass

    @staticmethod
    def _workspace_path(identity):
        """Deterministic workspace path for an identity, without
        creating it (fork pool-miss peek must not create a pooled
        workspace just to discover there is no binding)."""
        profile, _, scope = identity.partition("|")
        profile_hash = hashlib.sha256(
            (profile or "default").encode()).hexdigest()[:12]
        scope_hash = hashlib.sha256(
            (scope or identity).encode()).hexdigest()[:16]
        return os.path.join(_bridge_data_home(), profile_hash, scope_hash)

    def _make_workspace(self, identity, companion=False, tools=None,
                        tool_choice=None):
        """Durable workspace for one conversation/call, seeded with the
        bridge opencode.json (native-tool deny, no OpenCode compaction).

        Path: <data-home>/opencode-bridge/<profile-hash>/<scope-hash>/
        (identity is "<HERMES_HOME>|<scope...>"; stateless/discovery
        identities carry a uuid, so they are unique per call). One
        conversation = one OpenCode project, like a normal folder per
        task; the shared plugin workspace collided every chat into a
        single project whose free-limit bucket exhausted. Stateless
        (uuid) workspaces are removed when their connection closes;
        pooled scope workspaces are durable and persist with the
        binding state for resume."""
        path = self._workspace_path(identity)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Deterministic path, reused if a crash left it behind: sibling
        # suffix dirs accumulated as visible duplicate projects. Same-
        # scope concurrency is serialized by the pool/creation locks,
        # and stateless identities carry a uuid, so reuse is safe.
        os.makedirs(path, mode=0o700, exist_ok=True)
        self._sync_workspace_mode(path, companion, tools, tool_choice)
        return path

    def _sync_workspace_mode(self, path, companion, tools=None,
                             tool_choice=None):
        """Seed workspace config/plugin for one protocol mode,
        overwriting any file whose content differs (stale plugin
        from an older bridge version, stale policy, stale version
        stamp).  Returns True when any seeded file changed, so a
        live subprocess that loaded the old files can be restarted.

        Main and candidate subprocesses share this workspace, so
        callers must retire any live opposite-protocol connection
        before flipping it (see _ensure_main_mode/_ensure_candidate_
        mode): a new subprocess must never start in a workspace
        whose plugin/policy belong to the other protocol."""
        changed = False
        template = os.path.join(self.workspace, "opencode.json")
        config = {}
        if os.path.isfile(template):
            try:
                with open(template, encoding="utf-8") as fh:
                    config = json.load(fh)
            except (OSError, ValueError):
                config = {}
        if companion:
            # Pooled main/candidate/fork workspace: companion plugin
            # removes native catalog, registers exposed Hermes tools.
            # Policies deny everything except exact exposed names
            # (last match wins); never permissions deny *, which
            # free-tier refusal by emptying the tool snapshot.
            # No "plugins" config entry: a configured file path is
            # inert in OpenCode; .opencode/plugin/*.ts auto-discovery
            # loads the companion (proven live).  Endpoint/token come
            # from the subprocess environment.
            config.pop("plugins", None)
            if tools:
                allowed = [t["wire_name"] for t in exposed_tools(
                    tools, tool_choice, self.catalog)]
            else:
                # Compact exposed set is fixed regardless of manifest.
                allowed = ["shell_exec", "read_file", "write_file",
                           "patch", "search_files", "memory",
                           "clarify", "web_search", "branch_search",
                           "branch_describe", "branch_call"]
            allowed.append("noop")
            config["policies"] = [
                {"action": "tool.use", "resource": "*", "effect": "deny"},
            ] + [{"action": "tool.use", "resource": f"{name}:*",
                  "effect": "allow"} for name in dict.fromkeys(allowed)]
            plugin_dir = os.path.join(path, ".opencode", "plugin")
            os.makedirs(plugin_dir, mode=0o700, exist_ok=True)
            plugin_path = os.path.join(plugin_dir, "hermes-bridge.ts")
            changed |= _write_if_differs(plugin_path, _plugin_source())
        else:
            config.pop("plugins", None)
            # Mode switch companion -> acp on same pooled workspace:
            # remove companion plugin file, else OpenCode auto-
            # discovery loads it and native catalog disappears with
            # no parked endpoint behind it.
            try:
                os.unlink(os.path.join(
                    path, ".opencode", "plugin", "hermes-bridge.ts"))
                changed = True
            except OSError:
                pass
        changed |= _write_if_differs(
            os.path.join(path, "opencode.json"), json.dumps(config))
        changed |= _write_if_differs(
            os.path.join(path, _VERSION_STAMP_FILE), VERSION + "\n")
        return changed

    def _connect(self, timeout_seconds, identity, deadline=None):
        workspace = self._make_workspace(identity)
        try:
            return _Connection(self, timeout_seconds, workspace=workspace, owned_workspace=True, deadline=deadline)
        except BaseException:
            shutil.rmtree(workspace, ignore_errors=True)
            raise

    def _connect_pooled(self, timeout_seconds, scope, incoming,
                        tools=None, tool_choice=None):
        """Connect for a pooled conversation, always resuming its
        persisted main ACP session when one exists — even if the
        incoming transcript diverged (compression/undo after restart).
        Prefix proof decides delta vs candidate later; resuming first
        is what keeps old main intact until promotion proof, instead
        of deleting it on sight. Returns (conn, state); state is None
        only when no binding existed or resume failed (caller seeds a
        replacement and pending-deletes the unreachable old session
        only after the replacement proves itself)."""
        workspace_path = self._workspace_path(
            os.environ.get("HERMES_HOME", "") + "|" + scope)
        # Legacy bindings (pre-mode-persistence) carry no mode: the
        # plugin file still on disk is the evidence of which protocol
        # the resumed session was taught.  Read it before syncing
        # the workspace to the current mode overwrites it.
        legacy_companion = os.path.isfile(os.path.join(
            workspace_path, ".opencode", "plugin", "hermes-bridge.ts"))
        workspace = self._make_workspace(
            os.environ.get("HERMES_HOME", "") + "|" + scope,
            companion=self.companion_mode, tools=tools,
            tool_choice=tool_choice)
        state = _read_state(workspace)
        if state is not None and not state.get("mode"):
            state = dict(state)
            state["mode"] = "companion" if legacy_companion else "acp"
            candidate = state.get("candidate")
            if isinstance(candidate, dict) and not candidate.get("mode"):
                candidate = dict(candidate)
                candidate["mode"] = state["mode"]
                state["candidate"] = candidate
        delete_sids = []
        expired_dirs = {}  # dir -> sids that must be confirmed deleted
        # Prune sibling scope workspaces idle past the state TTL:
        # expired bridge-owned sessions would otherwise linger in the
        # GUI forever now that reap keeps them resumable.
        parent = os.path.dirname(workspace)
        try:
            siblings = os.listdir(parent)
        except OSError:
            siblings = []
        for name in siblings:
            sibling = os.path.join(parent, name)
            if sibling == workspace or not os.path.isdir(sibling):
                continue
            try:
                age = time.time() - os.path.getmtime(os.path.join(sibling, _STATE_FILE))
            except OSError:
                continue
            if age > _STATE_TTL_SECONDS:
                with _POOL_LOCK:
                    live = any(getattr(e.conn, "workspace", None) == sibling
                               and _entry_busy(e) for e in _POOL.values())
                if live:
                    continue
                expired = _read_state(sibling)
                if not expired:
                    # State file exists (age check passed) but is
                    # unreadable/corrupt: its sids are unknown, and
                    # removing the dir would destroy the only record.
                    # Retain + log; a later fix/manual cleanup can act.
                    _LOG.warning("opencode-bridge expired state "
                                 "unreadable, retaining workspace")
                    continue
                sids = [expired["sessionId"]]
                candidate = expired.get("candidate") or {}
                if candidate.get("sessionId"):
                    sids.append(candidate["sessionId"])
                sids.extend(expired.get("pendingDeleteSids") or [])
                delete_sids.extend(sids)
                expired_dirs[sibling] = sids
        # Durable workspace: never owned. An init failure inside
        # _Connection closes the half-open connection, and owned
        # cleanup would rmtree the workspace — destroying the
        # persisted binding a retry needs to resume.
        companion = CompanionServer(self.catalog) if self.companion_mode else None
        if companion is not None:
            companion.set_tools(tools, tool_choice)
        try:
            conn = _Connection(self, timeout_seconds, workspace=workspace, owned_workspace=False,
                               resume_sid=state["sessionId"] if state else None,
                               delete_sids=delete_sids, companion=companion)
        except BaseException:
            if companion is not None:
                companion.close()
            raise
        if companion is not None:
            companion.set_active_sid(conn.sid)
        conn.pooled = True
        for expired_dir, sids in expired_dirs.items():
            if set(sids) & set(conn.delete_failed_sids):
                # Unconfirmed delete: keep the expired record so the
                # next pooled creation retries, instead of orphaning
                # the session in OpenCode with no pending record.
                _LOG.warning("opencode-bridge expired delete "
                             "unconfirmed, retaining workspace")
                continue
            shutil.rmtree(expired_dir, ignore_errors=True)
        if state and conn.resumed:
            return conn, state
        if state and conn.resume_failed_sid:
            state = dict(state)
            state["_resume_failed_sid"] = conn.resume_failed_sid
            return conn, state
        return conn, None

    @contextmanager
    def _session(self, timeout_seconds, identity="discovery",
                 deadline=None):
        if self._is_cancelled(self._current_token()):
            raise RuntimeError("OpenCode ACP request was cancelled")
        if deadline is None:
            deadline = time.monotonic() + effective_timeout(timeout_seconds)
        conn = self._connect(
            max(0.01, deadline - time.monotonic()),
            os.environ.get("HERMES_HOME", "") + "|" + identity + "|" + uuid.uuid4().hex,
            deadline=deadline)
        try:
            yield conn.session, lambda m, p, timeout_seconds=None, **kw: conn.request(
                m, p,
                max(0.01, min(effective_timeout(timeout_seconds)
                              if timeout_seconds is not None
                              else deadline - time.monotonic(),
                              deadline - time.monotonic())), **kw)
        finally:
            conn.close()
            with self._lock:
                if not self._processes:
                    self.is_closed = True

    @staticmethod
    def _server_message(message, send, text_parts, reasoning_parts,
                        expected_sid=None, companion=None, conn=None):
        method = message["method"]
        if method == "session/update":
            params = message.get("params") if isinstance(message.get("params"), dict) else {}
            # Updates naming another session (main vs fork/candidate
            # sharing one subprocess) must never enter this prompt's
            # answer. A missing sessionId is accepted for CLI builds
            # that omit it; a present, different one is conclusive.
            sid = params.get("sessionId")
            if expected_sid and isinstance(sid, str) and sid \
                    and sid != expected_sid:
                return
            update = params.get("update") if isinstance(params.get("update"), dict) else {}
            kind = update.get("sessionUpdate")
            if conn is not None and kind in (
                    "agent_message_chunk", "agent_thought_chunk",
                    "tool_call", "tool_call_update", "usage_update"):
                # Output/tool event observed: OpenCode admission of
                # the in-flight prompt is acked, so steering
                # recovery may delta only the appended rows.
                conn._prompt_observed = True
            if kind in ("tool_call", "tool_call_update"):
                if companion is not None:
                    companion.note_tool_update(
                        sid or expected_sid,
                        update.get("toolCallId"),
                        update.get("status") or "pending")
                return
            if kind == "usage_update" and conn is not None:
                # Settle-time last-step total (incl. output): kept
                # as a diagnostic only, never as initial prompt
                # occupancy (see _usage_record).
                used = update.get("used")
                if isinstance(used, int) and not isinstance(used, bool) \
                        and used > 0:
                    conn.last_usage_used = used
                    conn.last_usage_cost = update.get("cost")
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

    def list_models_with_efforts(self, *, timeout_seconds=30.0,
                                 known_efforts=None):
        """Live (models, {model: effort variants}, {model: label}).

        Catalog first: variants from OpenCode model.list/cache
        records (known_efforts from the caller, else the local
        catalog cache) fill declarations without probing; ACP
        probing (select model, read its effort option, no prompt)
        runs ONLY for models the catalog left without variants.
        One shared deadline covers connect/initialize/session-new
        AND probing -- previously the probe deadline started after
        connect and the caller then spent a second full timeout on
        catalog metadata (~60s discovery). Unprobed models map to
        no entry: listed and usable, just no thinking picker until
        refresh. A probed model with no effort option maps to ()
        (probed truth); catalog-empty never maps to ()."""
        deadline = time.monotonic() + effective_timeout(timeout_seconds)
        if known_efforts is None:
            try:
                from .catalog_cache import cache_metadata
                known_efforts = {
                    encode_model_id(canonical):
                        tuple(record["reasoning_efforts"])
                    for canonical, record in cache_metadata().items()
                    if record.get("reasoning_efforts")}
            except Exception:
                known_efforts = {}
        with self._session(timeout_seconds, deadline=deadline) as (session, request):
            sid = session["sessionId"]
            model_option = config_option(session, "model")
            labels = {encode_model_id(item.get("value")): item.get("name")
                      for item in model_option.get("options") or []
                      if isinstance(item, dict) and item.get("name")}
            offered = [encode_model_id(m) for m in options(model_option)]
            models = ([m for m in FALLBACK_MODELS if m in offered]
                      + [m for m in offered if m not in FALLBACK_MODELS])
            efforts = {m: tuple(known_efforts[m]) for m in models
                       if known_efforts.get(m)}
            probe_order = ([m for m in models if m.startswith("opencode__")]
                           + [m for m in models if not m.startswith("opencode__")])
            for model in probe_order:
                if model in efforts:
                    continue  # catalog settled it; do not probe
                remaining = deadline - time.monotonic()
                if remaining <= 0.05:
                    break
                canonical = decode_model_id(model)
                try:
                    result = request("session/set_config_option",
                                     {"sessionId": sid, "configId": "model",
                                      "value": canonical},
                                     timeout_seconds=remaining)
                except RuntimeError:
                    continue  # catalog churn: listed but not selectable
                if selected_value(result, "model") != canonical:
                    continue
                option = effort_option(result)
                variants = tuple(
                    v for v in options(option)
                    if v not in ("default", "thinking")) if option else ()
                # Exact advertised ladder variants only; no synthetic
                # "none"/"thinking" (toggle spellings, clamped at
                # prompt from the live option).
                efforts[model] = variants
            return models, efforts, labels

    def _configure(self, conn, model, effort, timeout_seconds, sid=None):
        # Configure is always pre-prompt: a failure here sent no
        # prompt, so callers must not record an in-flight turn.
        try:
            return self._configure_inner(
                conn, model, effort, timeout_seconds, sid=sid)
        except BaseException as error:
            error._bridge_pre_prompt = True
            raise

    def _configure_inner(self, conn, model, effort, timeout_seconds,
                         sid=None):
        """Confirm mode+exact model+effort on a session before any prompt.
        Works on the pooled session itself (model/effort switch in place
        via set_config_option) or on a fork sid."""
        session, sid = conn.session, sid or conn.sid
        mode = config_option(session, "mode", BRIDGE_MODE)
        chosen = config_option(session, "model", model)
        confirmed = session
        # One budget for all set_config_option calls: each used to
        # receive the full timeout, so configure alone could spend
        # 3x the caller's deadline.
        deadline = time.monotonic() + effective_timeout(timeout_seconds)
        def remaining():
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(
                    "OpenCode ACP timed out during configure; "
                    "connection marked dead")
            return left
        for option, value in ((mode, BRIDGE_MODE), (chosen, model)):
            result = conn.request("session/set_config_option",
                                  {"sessionId": sid, "configId": option["id"], "value": value}, remaining())
            if selected_value(result, option["id"]) != value:
                raise RuntimeError(f"OpenCode did not confirm requested {option['id']}={value!r}; no prompt was sent")
            confirmed = result
        option = effort_option(confirmed)
        if option is None and not confirmed.get("configOptions"):
            option = effort_option(session)
        variant = clamp_effort(effort, options(option)) if option else None
        if variant is None and option and "default" in options(option):
            variant = "default"  # unset restores OpenCode default
        if variant is not None and selected_value(confirmed, option["id"]) != variant:
            result = conn.request("session/set_config_option",
                                  {"sessionId": sid, "configId": option["id"], "value": variant}, remaining())
            if selected_value(result, option["id"]) != variant:
                raise RuntimeError(f"OpenCode did not confirm requested {option['id']}={variant!r} "
                                   f"(Hermes reasoning effort {effort!r}); no prompt was sent")
        return variant

    def _companion_connection(self, timeout_seconds, workspace,
                              tools=None, tool_choice=None,
                              resume_sid=None):
        """Pooled-workspace connection with companion server in
        companion mode; plain ACP envelope connection in acp mode.
        Same workspace/session either way.  The workspace files are
        synced to this mode before spawning, so a candidate/resume
        connection never starts under the other protocol's plugin
        or policy; callers retire live opposite-protocol connections
        first (see _ensure_main_mode/_retire_main_conn)."""
        self._sync_workspace_mode(workspace, self.companion_mode,
                                  tools, tool_choice)
        companion = CompanionServer(self.catalog) if self.companion_mode else None
        if companion is not None:
            companion.set_tools(tools, tool_choice)
        try:
            conn = _Connection(
                self, timeout_seconds, workspace=workspace,
                owned_workspace=False, resume_sid=resume_sid,
                companion=companion)
        except BaseException:
            if companion is not None:
                companion.close()
            raise
        conn.pooled = True
        if companion is not None:
            companion.set_active_sid(conn.sid)
        return conn

    @staticmethod
    def _conn_mode(conn):
        return ("companion" if getattr(conn, "companion", None) is not None
                else "acp")

    def _retire_candidate_conn(self, pooled):
        """Close the candidate subprocess, keeping its session as
        persisted candidate state for later resume.  False when a
        live parked candidate prompt pins it."""
        conn = pooled.candidate_conn
        if conn is None:
            return True
        if _parked_live(pooled.candidate_parked):
            return False
        self._adopt_conn(conn)
        pooled.candidate_state = {
            "sessionId": conn.sid,
            "sentHashes": pooled.candidate_hashes,
            "sentRoles": pooled.candidate_roles,
            "lastAnswer": pooled.candidate_answer,
            "model": pooled.candidate_model,
            "effort": pooled.candidate_effort,
            "toolsHash": pooled.candidate_tools_hash,
            "mode": pooled.candidate_mode,
            "promptFormat": getattr(pooled, "candidate_prompt_format", None),
            "uncertain": bool(pooled.candidate_uncertain),
            "inflightHashes": list(pooled.candidate_inflight_hashes),
            "inflightRoles": list(pooled.candidate_inflight_roles),
            "inflightObserved": bool(
                pooled.candidate_inflight_observed),
        }
        conn.close(delete_session=False, remove_workspace=False)
        pooled.candidate_conn = None
        pooled.candidate_parked = None
        return True

    def _retire_main_conn(self, pooled):
        """Close the main subprocess, keeping the binding resumable
        by sid.  Used when the shared workspace must flip protocol
        for a candidate connection: the main session itself is
        untouched and resumes (with re-teach if needed) on its next
        turn.  False when a live parked main prompt pins it."""
        conn = pooled.conn
        if _parked_live(pooled.parked) or _parked_live(pooled.fork_parked):
            return False
        if getattr(conn, "_resumable", False):
            return True
        self._adopt_conn(conn)
        conn.close(delete_session=False, remove_workspace=False)
        conn._resumable = True
        conn.dead = True
        return True

    def _abort_candidate_parked(self, pooled):
        """Mode switch cannot flip the shared workspace under a live
        parked candidate prompt.  The candidate is only a divergent
        guess: abort it, pending-delete its session, and let the
        main turn proceed in the new protocol."""
        parked = pooled.candidate_parked
        if parked is not None:
            parked.abort("mode switch")
        if pooled.candidate_conn is not None:
            self._pending_delete(pooled, pooled.candidate_conn.sid)
            self._adopt_conn(pooled.candidate_conn)
            pooled.candidate_conn.close(delete_session=False,
                                        remove_workspace=False)
        elif pooled.candidate_state:
            self._pending_delete(
                pooled, pooled.candidate_state.get("sessionId"))
        pooled.clear_candidate()
        _write_state(pooled)

    def _ensure_main_mode(self, pooled, timeout_seconds, tools=None,
                          tool_choice=None):
        """Make pooled.conn a live connection in this client's mode,
        resuming the same main session across a mode switch (the
        caller re-teaches the protocol on the delta when
        pooled.mode differs).  Returns False only when resume
        definitively failed and pooled.conn is a fresh empty
        session: caller seeds a replacement and the old sid is
        already pending-delete.  Transient resume failure raises
        with the binding preserved."""
        conn = pooled.conn
        # A subprocess that died without conn.dead being set yet
        # (parked executor abort crashed it) is resumable by sid,
        # exactly like a marked-dead connection.
        resumable = (getattr(conn, "_resumable", False) or conn.dead
                     or conn.proc.poll() is not None)
        catalog_changed = bool(
            self.companion_mode and getattr(conn, "companion", None) is not None
            and conn.companion.catalog_changed(tools, tool_choice, self.catalog))
        # Stale seeded files / stale subprocess: a pooled connection
        # can survive a bridge update (gateway plugin reload keeps
        # the process and pool), still running the old companion
        # plugin from memory while the durable workspace holds the
        # old file.  Re-seed (overwrite on difference) and restart
        # the subprocess/resume the same session when either the
        # files changed or the connection's version stamp is old.
        # A live parked prompt pins the subprocess: defer the
        # restart until it clears (the version stamp still differs
        # next turn, so the restart is not lost by re-seeding now).
        stale_conn = (
            getattr(conn, "plugin_version", None) != VERSION
            and not _parked_live(pooled.parked)
            and not _parked_live(pooled.fork_parked))
        workspace_changed = False
        if (not resumable and not catalog_changed and not stale_conn
                and self._conn_mode(conn) == self.mode
                and pooled.workspace_mode in (None, self.mode)):
            workspace_changed = self._sync_workspace_mode(
                conn.workspace, self.companion_mode, tools, tool_choice)
            if not workspace_changed:
                pooled.workspace_mode = self.mode
                return True
            if (_parked_live(pooled.parked)
                    or _parked_live(pooled.fork_parked)):
                pooled.workspace_mode = self.mode
                return True
        # Workspace flip and/or connection replacement: no live
        # opposite-protocol candidate may keep using the workspace.
        if _parked_live(pooled.candidate_parked):
            self._abort_candidate_parked(pooled)
        elif pooled.candidate_conn is not None and (
                self._conn_mode(pooled.candidate_conn) != self.mode
                or pooled.workspace_mode != self.mode):
            self._retire_candidate_conn(pooled)
        if (not resumable and not catalog_changed
                and not stale_conn and not workspace_changed
                and self._conn_mode(conn) == self.mode):
            # Main subprocess already loaded its protocol; only the
            # workspace files were flipped by a candidate.  Restore
            # them before prompting main again.
            self._sync_workspace_mode(conn.workspace,
                                      self.companion_mode,
                                      tools, tool_choice)
            pooled.workspace_mode = self.mode
            return True
        old_sid, workspace = conn.sid, conn.workspace
        self._adopt_conn(conn)
        if not getattr(conn, "_resumable", False):
            conn.close(delete_session=False, remove_workspace=False)
        new_conn = self._companion_connection(
            timeout_seconds, workspace, tools=tools,
            tool_choice=tool_choice, resume_sid=old_sid)
        pooled.conn = new_conn
        pooled.workspace_mode = self.mode
        pooled.needs_configure = True
        if not new_conn.resumed:
            self._pending_delete(pooled, old_sid)
            return False
        return True

    @staticmethod
    def _seed_prompt(conn, messages, tools, tool_choice):
        if getattr(conn, "companion", None) is not None:
            return render_prompt_companion(messages, tool_choice)
        return render_prompt(messages, tools, tool_choice)

    @staticmethod
    def _delta_prompt(conn, messages, tools, tool_choice,
                      tools_changed=False, reteach=False,
                      format_changed=False):
        companion = getattr(conn, "companion", None) is not None
        if companion:
            delta = render_delta_companion(messages, tool_choice)
        else:
            delta = render_delta(
                messages,
                tools=tools if tools_changed else None,
                tool_choice=tool_choice)
        if reteach or format_changed:
            return (render_protocol_reteach(
                        companion, tools, tool_choice,
                        format_changed=format_changed,
                        protocol_changed=reteach)
                    + "\n\n" + delta)
        return delta

    def _model_modalities(self, model=None, timeout=10.0):
        """Live per-model input/output modalities, cached 10 min.

        Model-aware: a non-empty cache that lacks the routed model
        (or its input direction) does NOT settle it -- the server
        API is still asked, bounded by `timeout`. Cache DB first
        (file read); API only when the cache cannot settle the
        model being routed."""
        canonical = decode_model_id(model) if model else None
        def settles(found):
            if canonical is None:
                return bool(found)
            return bool((found.get(canonical) or {}).get("input"))
        cached, at = self._modalities_cache
        if cached and time.monotonic() - at <= 600.0 and settles(cached):
            return cached
        try:
            _windows, found = cache_catalog()
            if not settles(found):
                api = model_modalities(
                    self.command, self.workspace,
                    timeout=max(0.1, float(timeout)))
                for key, declared in (api or {}).items():
                    combined = dict(found.get(key) or {})
                    combined.update(declared)
                    found[key] = combined
        except Exception:
            found = cached or {}
        self._modalities_cache = (found, time.monotonic())
        return found

    def _gate_media(self, model, items, timeout=10.0):
        """Fail BEFORE prompting when the selected model's declared
        input modalities exclude an attached modality: no quota
        burn, no silent drop, no model answering blind. Unknown
        modalities (model absent from catalog) pass through and
        OpenCode's own gate answers."""
        if not items:
            return
        canonical = decode_model_id(model) or model
        declared = (self._model_modalities(model, timeout=timeout)
                    .get(canonical) or {}).get("input")
        for media in items:
            if not media.get("data") and not media.get("uri"):
                continue  # omitted-note placeholder only; nothing sent
            if modality_supported(declared, media["modality"],
                                  media.get("mime")) is False:
                error = ValueError(
                    f"Model {canonical} does not support "
                    f"{media['modality']} input (declared input: "
                    f"{', '.join(declared or [])}); attachment not "
                    f"sent. Switch to a model with "
                    f"{media['modality']} input.")
                error._bridge_pre_prompt = True
                raise error

    def _prompt_on(self, conn, prompt, timeout_seconds, sid=None,
                   tools=None, tool_choice=None, model=None,
                   effort=None, media_messages=None, on_dispatch=None):
        # on_dispatch runs exactly once, after the media gate and
        # immediately before the prompt frame is dispatched.
        # Callers persist the in-flight fingerprint there, never
        # before configure/gate: a pre-prompt failure sent nothing,
        # so it must leave the prior binding/fingerprint untouched
        # instead of recording a turn the session never received.
        conn._prompt_observed = False
        dispatched = False
        def _mark_dispatched():
            nonlocal dispatched
            dispatched = True
            if on_dispatch is not None:
                on_dispatch()
        try:
            return self._prompt_on_inner(
                conn, prompt, timeout_seconds, sid=sid, tools=tools,
                tool_choice=tool_choice, model=model, effort=effort,
                media_messages=media_messages,
                on_dispatch=_mark_dispatched)
        except BaseException as error:
            if not dispatched:
                error._bridge_pre_prompt = True
            raise

    def _prompt_on_inner(self, conn, prompt, timeout_seconds, sid=None,
                         tools=None, tool_choice=None, model=None,
                         effort=None, media_messages=None,
                         on_dispatch=None):
        # ACP session/prompt has no maxTokens parameter (verified in
        # OpenCode ACP source); the only honest lever is an explicit
        # output-limit instruction plus surfacing vendor stopReason.
        # Media in exactly the segment being sent (seed = full
        # transcript, delta = new rows only, so prior attachments
        # already in the OpenCode session are never re-sent or
        # re-gated after a model switch).
        # One deadline for gate + prompt: the modalities catalog
        # call used to run outside (before) the prompt timeout, so
        # a hung catalog added its full budget on top.
        prompt_deadline = time.monotonic() + effective_timeout(timeout_seconds)
        def prompt_remaining():
            left = prompt_deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(
                    "OpenCode ACP timed out during session/prompt; "
                    "connection marked dead")
            return left
        blocks = []
        if media_messages:
            try:
                self._gate_media(model, media_items(media_messages),
                                 timeout=prompt_remaining())
                blocks = media_blocks(media_messages)
            except Exception as error:
                error._bridge_pre_prompt = True
                raise
        if _REQUEST_PARALLEL.get() is False:
            # Render the constraint where the model can obey it
            # (companion catalog prompt and envelope alike) instead
            # of only rejecting a parallel batch after it parks.
            prompt += ("\n\nTool-call constraint: call at most ONE "
                       "tool at a time (parallel_tool_calls=false); "
                       "wait for its result before calling another.")
        limit = _REQUEST_MAX_TOKENS.get()
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            prompt += f"\n\nOutput limit: keep your entire response within about {limit} tokens."
        sid = sid or conn.sid
        companion = getattr(conn, "companion", None)
        # Seed/prompt diagnostic, content-free: exact prompt size,
        # tool count/names, mode, model, effort, session hash.  This
        # is the comparison trail against synthetic bisect variants
        # when OpenCode refuses a real Hermes seed (free-limit).
        _names = []
        for _tool in tools or []:
            _fn = _tool.get("function") if isinstance(_tool, dict) else None
            _names.append(str((_fn or {}).get("name") or "?"))
        _exposed_defs = None
        if companion is not None:
            # Diagnostics state the catalog OpenCode actually sees
            # (terminal exposed as shell_exec), so a
            # free-limit log proves which wire names were offered.
            from .companion import exposed_tools as _exposed
            _exposed_defs = _exposed(tools, tool_choice, self.catalog)
            _names = [t["wire_name"] for t in _exposed_defs]
        _scope, _hermes_sid, _incoming = _DIAG_CTX.get()
        _diag("prompt", _scope, _hermes_sid, _incoming, sid,
              mode="companion" if companion is not None else "acp",
              prompt_len=len(prompt), tools=len(_names),
              tool_names=",".join(_names), model=model or "unknown",
              effort=effort or "default",
              stream=bool(getattr(self, "_stream_sink", None)),
              media=len(blocks),
              tools_chars=len(json.dumps(
                  _exposed_defs if _exposed_defs is not None else tools or [],
                  ensure_ascii=False)))
        if companion is not None:
            companion.catalog = self.catalog
            companion.set_tools(tools, tool_choice, active_sid=sid)
            companion.begin_prompt(sid)
            if on_dispatch is not None:
                on_dispatch()
            parked = _ParkedPrompt(self, conn, prompt, sid,
                                   tools, tool_choice,
                                   model=model, effort=effort,
                                   media=blocks)
            return parked.wait_segment(prompt_remaining())
        # Envelope connection: content is withheld from the stream
        # until parsed, gated on the ACTUAL connection protocol --
        # not the client's configured mode.  A companion-mode client
        # queued behind an acp-mode pooled connection (or falling
        # back to a stateless envelope fork) must never stream raw
        # <hermes_tool_call> envelopes live.  Reasoning still streams.
        sink = getattr(self, "_stream_sink", None)
        text = _StreamParts("content", None)
        reasoning = _StreamParts("reasoning", sink)
        if on_dispatch is not None:
            on_dispatch()
        try:
            result = conn.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": prompt}, *blocks]},
                         prompt_remaining(), text_parts=text, reasoning_parts=reasoning)
        except BaseException:
            if text or reasoning:
                conn._prompt_observed = True
            raise
        stop_reason = result.get("stopReason") if isinstance(result, dict) else None
        answer = "".join(text)
        if stop_reason == "cancelled":
            raise RuntimeError("OpenCode ACP request was cancelled")
        if not answer.strip() and stop_reason != "refusal":
            raise RuntimeError("OpenCode returned no assistant text; not treating this as success")
        return _Outcome(answer, "".join(reasoning),
                        usage=_usage_record(result.get("usage")),
                        stop_reason=stop_reason)

    def _aux_checkout(self, deadline, timeout_seconds):
        """Warm stateless connection or fresh spawn.  Pool key is
        (command, args): a different CLI/launcher never reuses."""
        key = (self.command, tuple(self.args))
        stale = []
        with _AUX_POOL_LOCK:
            while _AUX_POOL:
                conn = _AUX_POOL.pop()
                if (getattr(conn, "_aux_key", None) == key
                        and not conn.dead and conn.proc.poll() is None):
                    break
                stale.append(conn)
            else:
                conn = None
        for old in stale:
            try:
                old.close()
            except Exception:
                pass
        if conn is not None:
            self._adopt_conn(conn)
            conn.deadline = deadline
            conn.stage_ms = {}
            if self._is_cancelled(self._current_token()):
                conn.close()
                raise RuntimeError("OpenCode ACP request was cancelled")
            return conn
        conn = self._connect(
            timeout_seconds,
            os.environ.get("HERMES_HOME", "") + "|stateless|" + uuid.uuid4().hex,
            deadline=deadline)
        conn._aux_key = key
        return conn

    def _aux_checkin(self, conn, deadline):
        """Reset session for reuse; close on any doubt.  Bounded by
        the caller's remaining deadline (session/new AND old-session
        delete), never deadline+10 holding the aux semaphore.
        Unregisters from the creating client BEFORE publishing to
        the pool: publishing first let another thread check the
        conn out and adopt it, after which this thread's unregister
        stripped the new owner's registries."""
        try:
            if conn.dead or conn.proc.poll() is not None:
                raise RuntimeError("dead")
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                raise TimeoutError("aux deadline exhausted at checkin")
            old_sid = conn.sid
            result = conn.request(
                "session/new", {"cwd": conn.workspace, "mcpServers": []},
                min(remaining, 10.0))
            if not isinstance(result.get("sessionId"), str):
                raise RuntimeError("no sid")
            conn.session = result
            conn.sid = result["sessionId"]
            if old_sid and old_sid != conn.sid:
                left = deadline - time.monotonic()
                if left > 0.05:
                    try:
                        conn.request("session/delete",
                                     {"sessionId": old_sid},
                                     min(left, 3.0))
                    except Exception:
                        pass
                else:
                    _LOG.warning(
                        "opencode-bridge aux old-session delete "
                        "skipped, deadline exhausted session_hash=%s",
                        _short_hash(old_sid))
        except Exception:
            conn.close()
            return
        with self._lock:
            self._processes.discard(conn.owner)
            self._connections.discard(conn)
            if not self._processes:
                self.is_closed = True
        with _AUX_POOL_LOCK:
            if len(_AUX_POOL) >= _AUX_POOL_MAX:
                conn.close()
                return
            _AUX_POOL.append(conn)

    def _run_prompt(self, prompt, *, model, timeout_seconds, effort=None,
                    messages=None):
        """Stateless aux/fork prompt: total deadline across semaphore
        wait, spawn, initialize, session/new, configure, media gate
        and prompt (not per stage), bounded concurrency, warm
        subprocess reuse, stage diagnostics (content-free timings,
        measured -- never fabricated)."""
        canonical = decode_model_id(model)
        if not canonical:
            raise ValueError(f"OpenCode Bridge cannot parse model id: {model!r}")
        total = effective_timeout(timeout_seconds)
        deadline = time.monotonic() + total
        token = self._current_token()
        wait_started = time.monotonic()
        while not _AUX_SEMAPHORE.acquire(timeout=0.05):
            if self._is_cancelled(token):
                raise RuntimeError("OpenCode ACP request was cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "OpenCode ACP timed out waiting for aux slot; "
                    "connection marked dead")
        semaphore_ms = int((time.monotonic() - wait_started) * 1000)
        conn = None
        started = time.monotonic()
        success = False
        try:
            t0 = time.monotonic()
            conn = self._aux_checkout(
                deadline, max(0.01, deadline - time.monotonic()))
            conn.stage_ms["semaphore_wait"] = semaphore_ms
            conn.stage_ms["checkout"] = int(
                (time.monotonic() - t0) * 1000)
            def remaining():
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(
                        "OpenCode ACP timed out during aux total deadline; "
                        "connection marked dead")
                return left
            for attempt in range(2):
                try:
                    t0 = time.monotonic()
                    self._configure(conn, canonical, effort, remaining())
                    conn._stage("configure", t0)
                    t0 = time.monotonic()
                    outcome = self._prompt_on(
                        conn, prompt, remaining(), tools=None,
                        model=canonical, effort=effort,
                        media_messages=messages)
                    conn._stage("prompt", t0)
                    break
                except BaseException as exc:
                    if attempt or not _session_gone(exc, conn.sid) \
                            or self._is_cancelled(token):
                        raise
                    # Warm aux sid deleted under the subprocess:
                    # require() failed pre-admission.  Reset to a
                    # fresh session on the same subprocess and
                    # retry once within the same total deadline.
                    result = conn.request(
                        "session/new",
                        {"cwd": conn.workspace, "mcpServers": []},
                        remaining())
                    if not isinstance(result.get("sessionId"), str) \
                            or not result["sessionId"]:
                        raise RuntimeError(
                            "OpenCode ACP did not return a session ID")
                    conn.session = result
                    conn.sid = result["sessionId"]
            success = True
            _LOG.info("opencode-bridge aux-stage model=%s total_ms=%d %s",
                      canonical, int((time.monotonic() - started) * 1000),
                      " ".join(f"{k}_ms={v}" for k, v in
                               sorted(conn.stage_ms.items())))
            return outcome
        except BaseException as exc:
            if conn is not None:
                _LOG.info(
                    "opencode-bridge aux-stage model=%s total_ms=%d "
                    "error=%s %s", canonical,
                    int((time.monotonic() - started) * 1000),
                    type(exc).__name__,
                    " ".join(f"{k}_ms={v}" for k, v in
                             sorted(conn.stage_ms.items())))
            raise
        finally:
            if conn is not None:
                # Checkin (session reset) only on success within the
                # deadline, bounded by what remains; a failed or
                # expired call closes instead of holding the
                # semaphore for a deadline+10 reset.
                if (success and not self._is_cancelled(token)
                        and not conn.dead
                        and time.monotonic() < deadline):
                    self._aux_checkin(conn, deadline)
                else:
                    conn.close()
            _AUX_SEMAPHORE.release()

    def _run_forked(self, pooled, delta, timeout_seconds, model=None, effort=None,
                    force_configure=False, tools=None, tool_choice=None,
                    incoming=None):
        """ACP session/fork from main: warm prefix/affinity, main intact.
        force_configure (main just resumed, live config unconfirmed)
        configures the fork even when state claims model/effort match;
        main itself stays unconfirmed for its own first prompt. Updated
        tool schemas/tool_choice ride the fork delta exactly like a
        main delta: the fork inherits main's seeded schemas, which are
        stale when the review toolset differs."""
        conn = pooled.conn
        pooled.fork_parked = None
        forked = conn.request("session/fork", {"sessionId": conn.sid, "cwd": conn.workspace, "mcpServers": []}, timeout_seconds)
        fork_sid = forked.get("sessionId")
        if not fork_sid or fork_sid == conn.sid:
            raise RuntimeError("OpenCode ACP fork returned no distinct session ID")
        try:
            if model and (force_configure or decode_model_id(model) != pooled.model or effort != pooled.effort):
                self._configure(conn, decode_model_id(model), effort, timeout_seconds, sid=fork_sid)
            try:
                outcome = self._prompt_on(
                    conn, self._delta_prompt(
                        conn, delta, tools, tool_choice,
                        tools_changed=_hash_json(tools) != pooled.tools_hash,
                        reteach=bool(pooled.mode
                                     and pooled.mode != self.mode),
                        format_changed=(
                            getattr(pooled, "prompt_format", None) != _PROMPT_FORMAT)),
                    timeout_seconds, sid=fork_sid,
                    tools=tools, tool_choice=tool_choice,
                    model=decode_model_id(model) if model else pooled.model,
                    effort=effort if model else pooled.effort,
                    media_messages=delta)
            except BaseException as exc:
                if getattr(exc, "_bridge_pre_prompt", False) \
                        or _session_gone(exc, fork_sid):
                    # Media gate, or fork sid gone before prompt
                    # admission: nothing sent/billed, caller may
                    # run the stateless first prompt safely.
                    raise
                # Prompt may have landed/billed: caller must not run a
                # second stateless prompt for the same Hermes turn.
                # Preserve structured attrs so Hermes classification
                # (status/body/error_name/retry) still sees them.
                wrapped = _ForkPromptFailed(str(exc))
                for attr in ("status_code", "body", "error_name",
                             "retry_after_ms", "code", "data"):
                    if hasattr(exc, attr):
                        setattr(wrapped, attr, getattr(exc, attr))
                raise wrapped from exc
            if outcome.parked is not None:
                outcome.parked.sent_hashes = _message_hashes(incoming or [])
                outcome.parked.sent_roles = _message_roles(incoming or [])
                pooled.fork_parked = outcome.parked
                return outcome
            return outcome
        finally:
            if pooled.fork_parked is None and not self._delete_sid_on(conn, fork_sid, timeout_seconds):
                # No silent orphan: pending-delete, persisted, flushed
                # on the next main proof.
                self._pending_delete(pooled, fork_sid)
                _write_state(pooled)

    @staticmethod
    def _delta_rest(messages, extension, last_answer):
        """(delta, system_update) if extension proves continuity and
        the first new assistant row matches the answer that session
        actually gave; else (None, [])."""
        if extension is None:
            return None, []
        rest_start, system_changed = extension
        rest = list(messages[rest_start:])
        if rest and rest[0].get("role") == "assistant":
            said = render_content(_effective_content(rest[0])).strip()
            if not _answer_matches(said, last_answer, rest[0]):
                return None, []
            rest = rest[1:]
        if not rest:
            return None, []
        system_update = (list(messages[:_leading_system_count(
            _canonical_messages(messages))]) if system_changed else [])
        return rest, system_update

    @staticmethod
    def _droppable_partial_assistant(row, next_row=None,
                                     parked_fallback=False):
        """True only for a placeholder/partial assistant row that
        the interrupted OpenCode prompt already holds, never for a
        real assistant row whose content the session still needs.

        Real Hermes redirect shape: a hidden placeholder assistant
        row (or a visible partial with no tool calls) followed by
        the correction user row carrying the scaffold in
        ``api_content``.  An assistant row with tool calls is real
        (keep it, with its tool results) except on the parked
        fallback, where the parked prompt itself generated that
        tool batch and only the results/steer are new."""
        if not isinstance(row, dict) or row.get("role") != "assistant":
            return False
        if row.get("hidden") or row.get("_hidden") \
                or row.get("is_hidden"):
            return True
        texts = [render_content(row.get("content")),
                 render_content(row.get("api_content"))]
        joined = "\n".join(texts).lower()
        if any(marker in joined for marker in (
                "[interrupted", "interrupted by user",
                "interrupt placeholder", "[redirect",
                "generation interrupted", "response interrupted")):
            return True
        if parked_fallback and row.get("tool_calls"):
            return True
        if row.get("tool_calls"):
            return False
        if not any(text.strip() for text in texts):
            return True  # empty placeholder, no tool calls
        # Visible partial: only when the following row is the
        # scaffolded Hermes correction (api_content present), which
        # proves this row is the interrupted generation's partial
        # output rather than a completed answer from elsewhere.
        # Without that proof the row rides the delta: visible
        # duplication beats silently losing it from the session.
        if isinstance(next_row, dict) \
                and next_row.get("role") == "user" \
                and next_row.get("api_content") not in (None, ""):
            return True
        return False

    @staticmethod
    def _inflight_delta(messages, incoming, hashes, roles, *,
                        observed=True, parked_fallback=False):
        """Recovery rows for a steering/interrupt retry, or None.

        Returns (delta, system_update, exact_continue, full_reseed).

        Observed output: the interrupted prompt's transcript is
        already recorded in the OpenCode session.  Hermes'
        redirect retry appends the placeholder/partial assistant
        row plus the scaffolded correction (or tool results plus
        the steer) to that exact transcript: extension proof
        against the in-flight fingerprint, drop only a
        placeholder/partial leading assistant row, delta the rest
        on the same session.

        No observed output: admission/promotion was never acked,
        so delta-ing only the correction could silently lose the
        original turn.  full_reseed=True and delta is the FULL
        incoming transcript, re-sent as a seed prompt on the SAME
        session (not a candidate/new chat): if the original was
        admitted this duplicates visibly, which beats silent loss.

        exact_continue: nothing new beyond the interrupted
        transcript (exact retry, or placeholder only).  A
        candidate must not be promoted / main deleted on this
        alone; it continues without promotion until a real
        extension proves it."""
        if not hashes:
            return None
        extension = _prefix_extension_hashes(hashes, roles, incoming)
        if extension is None:
            # Exact retry of the interrupted transcript itself
            # (leading system may still differ; that alone is not
            # an extension proof either).
            incoming_hashes = _message_hashes(incoming)
            sent_system = 0
            while sent_system < len(roles) \
                    and roles[sent_system] == "system":
                sent_system += 1
            incoming_system = _leading_system_count(incoming)
            if incoming_hashes[incoming_system:] == list(
                    hashes[sent_system:]) and hashes[sent_system:]:
                if not observed:
                    return list(messages), [], True, True
                return ([{"role": "user", "content": "Continue."}],
                        [], True, False)
            return None
        rest_start, system_changed = extension
        rest = list(messages[rest_start:])
        if rest and OpenCodeBridgeClient._droppable_partial_assistant(
                rest[0], rest[1] if len(rest) > 1 else None,
                parked_fallback=parked_fallback):
            rest = rest[1:]
        exact_continue = not rest
        if not observed:
            return list(messages), [], exact_continue, True
        if not rest:
            rest = [{"role": "user", "content": "Continue."}]
        system_update = (list(messages[:_leading_system_count(
            _canonical_messages(messages))]) if system_changed else [])
        return rest, system_update, exact_continue, False

    def _adopt_conn(self, conn):
        token = self._current_token()
        if token is not None:
            conn.cancel_token = token
        # Adoption is reuse: even when this same client already
        # owned the conn (close() preserved it idle/parked), the
        # client is open again.
        self.is_closed = False
        previous = conn.client
        if previous is not self:
            with previous._lock:
                previous._processes.discard(conn.owner)
                previous._connections.discard(conn)
            conn.client = self
            with self._lock:
                self._processes.add(conn.owner)
                self._connections.add(conn)
                self.is_closed = False

    def _delete_sid_on(self, conn, sid, timeout_seconds):
        """Delete a sid via conn. True only when session/delete is
        confirmed (or there is nothing to delete: empty sid, or the
        connection's own live session). Callers retain unconfirmed
        sids as pending deletes instead of orphaning them.
        timeout_seconds is the total budget for close+delete."""
        if not sid or sid == conn.sid:
            return True
        if conn.dead:
            return False
        deadline = time.monotonic() + min(
            effective_timeout(timeout_seconds), 10.0)
        deleted = False
        for method in ("session/close", "session/delete"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                conn.request(method, {"sessionId": sid}, remaining)
                if method == "session/delete":
                    deleted = True
            except TimeoutError:
                proc = getattr(conn, "proc", None)
                if proc is not None and proc.poll() is None:
                    conn.dead = False
            except Exception as exc:
                if method == "session/delete" and _definitively_gone(exc):
                    deleted = True
        return deleted

    @staticmethod
    def _pending_delete(pooled, sid):
        if sid and sid not in pooled.pending_delete_sids:
            pooled.pending_delete_sids.append(sid)

    @staticmethod
    def _mark_inflight(pooled, incoming, candidate=False):
        """Record the dispatched transcript as in-flight.  Called
        only from on_dispatch (after configure + media gate), so a
        pre-prompt failure never records a turn that was not sent
        and never clobbers the prior recovery fingerprint."""
        if candidate:
            pooled.candidate_uncertain = True
            pooled.candidate_inflight_hashes = _message_hashes(incoming)
            pooled.candidate_inflight_roles = _message_roles(incoming)
            pooled.candidate_inflight_observed = False
        else:
            pooled.uncertain = True
            pooled.inflight_hashes = _message_hashes(incoming)
            pooled.inflight_roles = _message_roles(incoming)
            pooled.inflight_observed = False

    @staticmethod
    def _note_prompt_failure(pooled, conn, candidate=False):
        """Persist observed-output for a dispatched prompt that
        failed/was interrupted, so the retry knows whether delta
        recovery is safe or a full same-session re-prompt is
        required.  Never downgrades an already-observed flag."""
        if getattr(conn, "_prompt_observed", False):
            if candidate:
                pooled.candidate_inflight_observed = True
            else:
                pooled.inflight_observed = True
        _write_state(pooled)

    def _close_unretained(self, pooled, conn):
        """Pre-prompt failure on a freshly created seed/replacement
        session: nothing was sent and the session is not retained,
        so close/delete the empty session instead of orphaning it.
        An unconfirmed delete is pending-delete persisted against
        the (untouched) pooled binding."""
        self._adopt_conn(conn)
        if not conn.close(delete_session=True, remove_workspace=False):
            if pooled is not None and conn.sid != pooled.conn.sid:
                self._pending_delete(pooled, conn.sid)
                _write_state(pooled)
            return False
        return True

    def _drop_candidate(self, pooled, timeout_seconds):
        """Retire candidate into pending-delete and stop its subprocess.
        The session itself is deleted by _persist_then_flush only
        after the binding that no longer references it is durable:
        deleting first and crashing would leave disk pointing at a
        deleted candidate (and a stale main fingerprint)."""
        if pooled.candidate_conn is not None:
            self._adopt_conn(pooled.candidate_conn)
            self._pending_delete(pooled, pooled.candidate_conn.sid)
            pooled.candidate_conn.close(delete_session=False,
                                        remove_workspace=False)
        elif pooled.candidate_state:
            self._pending_delete(
                pooled, pooled.candidate_state.get("sessionId"))
        pooled.clear_candidate()

    def _persist_then_flush(self, pooled, timeout_seconds, only=None):
        """Persist binding, then flush pending deletes, then persist
        the cleared list. If the first write fails, nothing is
        deleted: pending sids stay in memory (and the old binding on
        disk still references live sessions) for the next proof.
        `only` restricts the flush to sids whose proof just landed
        (e.g. a retired candidate): unrelated pending deletes, like a
        resume-failed old main awaiting extension proof, must not be
        flushed early by an unrelated candidate seed."""
        if not _write_state(pooled):
            _LOG.warning("opencode-bridge deferring pending deletes: "
                         "binding not durable")
            return False
        if only is None:
            self._flush_pending_deletes(pooled, timeout_seconds)
        else:
            pooled.pending_delete_sids = [
                sid for sid in dict.fromkeys(pooled.pending_delete_sids)
                if sid not in only
                or not self._delete_sid_on(pooled.conn, sid, timeout_seconds)]
        _write_state(pooled)
        return True

    def _flush_pending_deletes(self, pooled, timeout_seconds):
        """Bounded flush: at most _FLUSH_MAX_PER_CALL sids and
        _FLUSH_BUDGET_SECONDS total (capped by the caller's timeout),
        however long the pending list grew. Clear only confirmed
        deletes; attempted failures rotate behind unattempted sids
        so one hanging/refusing sid cannot starve the rest forever,
        and everything unconfirmed stays pending (persisted via
        _write_state) for the next proof/flush. This runs under
        pooled.lock after a successful prompt, so an unbounded
        flush would delay the answer and every queued same-scope
        turn by up to ~20s per accumulated sid."""
        budget = min(effective_timeout(timeout_seconds),
                     _FLUSH_BUDGET_SECONDS)
        deadline = time.monotonic() + budget
        pending = list(dict.fromkeys(pooled.pending_delete_sids))
        failures, remaining = [], []
        for index, sid in enumerate(pending):
            left = deadline - time.monotonic()
            if index >= _FLUSH_MAX_PER_CALL or left <= 0:
                remaining = pending[index:]
                break
            if not self._delete_sid_on(pooled.conn, sid, left):
                failures.append(sid)
        pooled.pending_delete_sids = remaining + failures

    def _prompt_delta_on(self, conn, current_model, current_effort,
                         current_tools_hash, *, canonical_model, effort,
                         delta, system_update, tools, tool_choice,
                         timeout_seconds, force_configure=False,
                         reteach=False, format_changed=False,
                         on_dispatch=None, full_transcript=False):
        tools_hash = _hash_json(tools)
        if (force_configure or getattr(conn, "_config_unknown", False)
                or canonical_model != current_model
                or effort != current_effort):
            try:
                self._configure(conn, canonical_model, effort, timeout_seconds)
            except BaseException:
                conn._config_unknown = True
                conn._prompt_failed = False  # configure: pre-prompt
                raise
            conn._config_unknown = False
        conn._prompt_failed = False
        try:
            # full_transcript: no-output recovery re-sends the
            # whole incoming transcript as a seed prompt on the
            # SAME session (delta holds the full messages then).
            prompt = (self._seed_prompt(conn, delta, tools, tool_choice)
                      if full_transcript else
                      self._delta_prompt(
                          conn, system_update + delta, tools, tool_choice,
                          tools_changed=tools_hash != current_tools_hash,
                          reteach=reteach,
                          format_changed=format_changed))
            outcome = self._prompt_on(
                conn, prompt,
                timeout_seconds, tools=tools, tool_choice=tool_choice,
                model=canonical_model, effort=effort,
                media_messages=(delta if full_transcript
                                else system_update + delta),
                on_dispatch=on_dispatch)
        except BaseException as exc:
            # Prompt phase (not configure): the turn may already be
            # recorded in the session. Caller marks it uncertain so a
            # Hermes retry never re-sends the same delta. A
            # pre-prompt gate failure (unsupported modality) sent
            # nothing, so it must not mark the session uncertain.
            conn._prompt_failed = not getattr(
                exc, "_bridge_pre_prompt", False)
            raise
        return outcome, tools_hash

    def _seed_candidate(self, pooled, *, model, canonical_model, messages,
                        incoming, tools, tool_choice, timeout_seconds, effort):
        """Divergence: seed a RETAINED candidate session with the
        divergent (e.g. Hermes-compacted) transcript. Main stays
        intact until a later turn extends candidate (promote) or main
        (drop candidate).

        Retention happens at dispatch, not before configure/gate:
        a pre-prompt failure sent nothing, so the old candidate
        stays intact and the empty new session is deleted.  At
        dispatch the new candidate + in-flight fingerprint are
        persisted and the old candidate is pending-delete/closed
        in that same durable state, so an interrupted replacement
        seed orphans neither session; the steering retry recovers
        on this same candidate."""
        if self._conn_mode(pooled.conn) != self.mode:
            # Shared workspace flips to this mode for the candidate
            # subprocess; retire the opposite-protocol main
            # subprocess first (session resumable, re-taught later).
            self._retire_main_conn(pooled)
        if pooled.candidate_conn is not None and \
                self._conn_mode(pooled.candidate_conn) != self.mode:
            # Opposite-protocol old candidate must not keep using
            # the flipped workspace; retire to resumable state so a
            # pre-prompt failure can still restore it.
            self._retire_candidate_conn(pooled)
        conn = self._companion_connection(
            timeout_seconds, pooled.conn.workspace,
            tools=tools, tool_choice=tool_choice)
        conn.busy = True
        pooled.workspace_mode = self.mode
        old_conn, old_state = pooled.candidate_conn, pooled.candidate_state
        retired = set()
        dispatched = False
        def retain_at_dispatch():
            nonlocal dispatched
            dispatched = True
            pooled.set_candidate(conn, incoming, "", canonical_model,
                                 effort, _hash_json(tools),
                                 mode=self.mode)
            self._mark_inflight(pooled, incoming, candidate=True)
            pooled.workspace_mode = self.mode
            if old_conn is not None:
                self._adopt_conn(old_conn)
                self._pending_delete(pooled, old_conn.sid)
                retired.add(old_conn.sid)
            elif old_state:
                self._pending_delete(
                    pooled, old_state.get("sessionId"))
                retired.add(old_state.get("sessionId"))
            # New candidate + old-candidate pending-delete durable
            # together, before the prompt frame is dispatched.
            _write_state(pooled)
            if old_conn is not None:
                old_conn.close(delete_session=False,
                               remove_workspace=False)
        try:
            self._configure(conn, canonical_model, effort, timeout_seconds)
            outcome = self._prompt_on(
                conn, self._seed_prompt(conn, messages, tools, tool_choice),
                timeout_seconds, tools=tools, tool_choice=tool_choice,
                model=canonical_model, effort=effort,
                media_messages=messages, on_dispatch=retain_at_dispatch)
            answer, reasoning = outcome
        except BaseException:
            if dispatched:
                # Keep candidate + in-flight fingerprint durable;
                # the subprocess may be dead, resume by sid on the
                # retry.  Old candidate already pending-delete.
                self._note_prompt_failure(pooled, conn, candidate=True)
            else:
                # Pre-prompt (configure/media gate): nothing sent,
                # old candidate untouched, empty session deleted.
                conn.busy = False
                self._close_unretained(pooled, conn)
            raise
        finally:
            conn.busy = False
        pooled.workspace_mode = self.mode
        pooled.pending_system = []
        pooled.set_candidate(conn, incoming, answer, canonical_model,
                             effort, _hash_json(tools), mode=self.mode)
        pooled.candidate_parked = outcome.parked
        if outcome.parked is not None:
            outcome.parked.sent_hashes = _message_hashes(incoming)
            outcome.parked.sent_roles = _message_roles(incoming)
            pooled.candidate_uncertain = True
        # New candidate durable before old candidate is deleted.
        self._persist_then_flush(pooled, timeout_seconds, only=retired)
        _diag("candidate", pooled.scope, pooled.hermes_session_id,
              len(incoming), conn.sid, main_hash=_short_hash(pooled.conn.sid))
        return outcome

    def _promote_candidate(self, pooled, *, delta, system_update,
                           canonical_model, effort, messages, incoming,
                           tools, tool_choice, timeout_seconds,
                           promote=True, full_transcript=False):
        """Incoming extends candidate: delta on candidate, then swap
        it to main and delete old main exactly once, after success.
        A dead live candidate is resumed by sid; an unreachable one
        (resume failed, or it dies mid-delta) is pending-deleted and
        a fresh candidate is seeded with the full transcript — never
        a permanently stuck promotion retrying a dead connection.

        promote=False is the exact-retry continue: no extension
        proof, so the candidate answers/continues in place and
        main is neither swapped nor deleted.  full_transcript is
        no-output recovery: the full incoming transcript is
        re-sent as a seed prompt on the candidate session itself."""
        conn = pooled.candidate_conn
        if conn is not None and self._conn_mode(conn) != self.mode:
            # Candidate connection belongs to the other protocol:
            # retire it to candidate state and resume the same
            # candidate session in this mode below (delta re-teaches
            # because candidate_mode still names the old protocol).
            self._retire_candidate_conn(pooled)
            conn = None
        if (conn is not None and self.companion_mode
                and getattr(conn, "companion", None) is not None
                and not _parked_live(pooled.candidate_parked)
                and (getattr(conn, "plugin_version", None) != VERSION
                     or conn.companion.catalog_changed(
                         tools, tool_choice, self.catalog))):
            # No context hook to reload catalog in-process (proven
            # free-limit trigger), and a candidate subprocess from
            # an older bridge version still runs its stale seeded
            # plugin: retire subprocess, resume same candidate
            # session below with fresh plugin registration.
            self._retire_candidate_conn(pooled)
            conn = None
        if conn is not None and (conn.dead or conn.proc.poll() is not None):
            # Live candidate subprocess died (kill/cancel/reap race):
            # keep its sid/fingerprint as persisted candidate state
            # and fall through to the resume path below.
            self._adopt_conn(conn)
            pooled.candidate_state = {
                "sessionId": conn.sid,
                "sentHashes": pooled.candidate_hashes,
                "sentRoles": pooled.candidate_roles,
                "lastAnswer": pooled.candidate_answer,
                "model": pooled.candidate_model,
                "effort": pooled.candidate_effort,
                "toolsHash": pooled.candidate_tools_hash,
                "mode": pooled.candidate_mode,
                "promptFormat": getattr(pooled, "candidate_prompt_format", None),
                "uncertain": bool(pooled.candidate_uncertain),
                "inflightHashes": list(
                    pooled.candidate_inflight_hashes),
                "inflightRoles": list(pooled.candidate_inflight_roles),
                "inflightObserved": bool(
                    pooled.candidate_inflight_observed),
            }
            conn.close(delete_session=False, remove_workspace=False)
            pooled.candidate_conn = None
            conn = None
        if conn is None:
            # Candidate persisted across restart/death: resume it now.
            # The shared workspace flips to this mode for the resumed
            # candidate subprocess, so retire an opposite-protocol
            # main subprocess first (busy/parked candidate workspace
            # mismatch must never spawn under the wrong plugin).
            if self._conn_mode(pooled.conn) != self.mode:
                self._retire_main_conn(pooled)
            state = pooled.candidate_state or {}
            conn = self._companion_connection(
                timeout_seconds, pooled.conn.workspace,
                tools=tools, tool_choice=tool_choice,
                resume_sid=state.get("sessionId"))
            if not conn.resumed:
                # Candidate unreachable: seed a fresh candidate with
                # the full current transcript; main still intact.
                # _Connection already created a new EMPTY session
                # after the failed resume: delete it, never orphan.
                failed = conn.resume_failed_sid
                empty_sid = conn.sid
                if not conn.close(delete_session=True,
                                  remove_workspace=False):
                    self._pending_delete(pooled, empty_sid)
                self._pending_delete(pooled, failed)
                pooled.clear_candidate()
                return self._seed_candidate(
                    pooled, model=None, canonical_model=canonical_model,
                    messages=messages, incoming=incoming, tools=tools,
                    tool_choice=tool_choice,
                    timeout_seconds=timeout_seconds, effort=effort)
            pooled.candidate_conn = conn
            pooled.workspace_mode = self.mode
            # Resumed candidate: live config unconfirmed, force
            # configure on this first prompt (see needs_configure).
            pooled.candidate_needs_configure = True
        elif pooled.workspace_mode not in (None, self.mode):
            # Live candidate in this mode, but workspace files were
            # flipped by main: restore before prompting candidate,
            # retiring an opposite-protocol main subprocess first.
            if self._conn_mode(pooled.conn) != self.mode:
                self._retire_main_conn(pooled)
            self._sync_workspace_mode(conn.workspace,
                                      self.companion_mode,
                                      tools, tool_choice)
            pooled.workspace_mode = self.mode
        self._adopt_conn(conn)
        conn.busy = True
        dispatched = False
        def mark_at_dispatch():
            nonlocal dispatched
            dispatched = True
            self._mark_inflight(pooled, incoming, candidate=True)
            pooled.candidate_prompt_format = _PROMPT_FORMAT
            pooled.candidate_conn = conn
            _write_state(pooled)
        try:
            outcome, tools_hash = self._prompt_delta_on(
                conn, pooled.candidate_model, pooled.candidate_effort,
                pooled.candidate_tools_hash,
                canonical_model=canonical_model, effort=effort,
                delta=delta, system_update=system_update, tools=tools,
                tool_choice=tool_choice, timeout_seconds=timeout_seconds,
                force_configure=pooled.candidate_needs_configure,
                reteach=bool(pooled.candidate_mode
                             and pooled.candidate_mode != self.mode),
                format_changed=(
                    getattr(pooled, "candidate_prompt_format", None) != _PROMPT_FORMAT),
                on_dispatch=mark_at_dispatch,
                full_transcript=full_transcript)
        except BaseException as exc:
            if _session_gone(exc, conn.sid) \
                    and not self._is_cancelled(self._current_token()):
                # Candidate deleted under its live subprocess:
                # require() failed pre-admission.  Pending-delete
                # the stale candidate and seed a fresh candidate
                # with the full transcript; main stays intact and
                # no provider fallback is triggered.
                conn.busy = False
                self._adopt_conn(conn)
                if not conn.close(delete_session=True,
                                  remove_workspace=False):
                    self._pending_delete(pooled, conn.sid)
                pooled.clear_candidate()
                _diag("candidate-session-gone-reseed", pooled.scope,
                      pooled.hermes_session_id, len(incoming), conn.sid)
                return self._seed_candidate(
                    pooled, model=None,
                    canonical_model=canonical_model,
                    messages=messages, incoming=incoming, tools=tools,
                    tool_choice=tool_choice,
                    timeout_seconds=timeout_seconds, effort=effort)
            if dispatched:
                # Candidate died/failed mid-delta (steering
                # interrupt): keep candidate + in-flight
                # fingerprint + observed flag; the retry recovers
                # on the resumed candidate session instead of
                # seeding yet another conversation.
                pooled.candidate_conn = conn
                self._note_prompt_failure(pooled, conn, candidate=True)
            # Pre-prompt (configure/media gate): prior candidate
            # sent/uncertain/in-flight state is untouched.
            raise
        finally:
            conn.busy = False
        if not promote:
            # Exact-retry continue without extension proof:
            # candidate stays candidate, main stays main.
            answer, reasoning = outcome
            pooled.workspace_mode = self.mode
            pooled.set_candidate(conn, incoming, answer,
                                 canonical_model, effort, tools_hash,
                                 mode=self.mode)
            pooled.candidate_parked = outcome.parked
            if outcome.parked is not None:
                outcome.parked.sent_hashes = _message_hashes(incoming)
                outcome.parked.sent_roles = _message_roles(incoming)
                pooled.candidate_uncertain = True
            _write_state(pooled)
            _diag("candidate-continue", pooled.scope,
                  pooled.hermes_session_id, len(incoming), conn.sid,
                  full_reseed=int(full_transcript))
            return outcome
        answer, reasoning = outcome
        old_conn = pooled.conn
        pooled.conn = conn
        pooled.workspace_mode = self.mode
        pooled.mode = self.mode
        pooled.prompt_format = _PROMPT_FORMAT
        pooled.model, pooled.effort = canonical_model, effort
        pooled.tools_hash = tools_hash
        pooled.needs_configure = False
        pooled.uncertain = outcome.parked is not None
        pooled.parked = outcome.parked
        if outcome.parked is not None:
            outcome.parked.sent_hashes = _message_hashes(incoming)
            outcome.parked.sent_roles = _message_roles(incoming)
        pooled.set_sent(incoming, answer)
        pooled.clear_candidate()
        pooled.candidate_parked = None
        pooled.pending_system = []
        self._adopt_conn(old_conn)
        self._pending_delete(pooled, old_conn.sid)
        old_conn.close(delete_session=False, remove_workspace=False)
        # New main durable BEFORE old main is deleted: crashing after
        # the delete with the old binding on disk would resume a
        # deleted session and pending-delete the real main.
        self._persist_then_flush(pooled, timeout_seconds)
        _diag("promote", pooled.scope, pooled.hermes_session_id,
              len(incoming), conn.sid, old_hash=_short_hash(old_conn.sid))
        return outcome

    def _replace_dead_locked(self, pooled, key, *, canonical_model,
                             messages, incoming, tools, tool_choice,
                             timeout_seconds, effort):
        """Dead main session: seed a replacement main with the full
        transcript.  The replacement is retained as MAIN (never as
        candidate: the old copy-paste set_candidate clobbered the
        real candidate, left candidate == main on success, and
        crashed with no candidate) only at dispatch, after
        configure/media gate.  At dispatch, old main and any old
        candidate are pending-delete persisted with the new main +
        in-flight fingerprint, so an interrupted replacement seed
        orphans nothing and the steering retry recovers on the
        replacement session.  A pre-prompt failure leaves pooled
        (old main, candidate, prior fingerprint) untouched and
        deletes the empty replacement session."""
        old_conn = pooled.conn
        if _parked_live(pooled.candidate_parked):
            self._abort_candidate_parked(pooled)
        elif pooled.candidate_conn is not None and \
                self._conn_mode(pooled.candidate_conn) != self.mode:
            self._retire_candidate_conn(pooled)
        # Durable workspace: never owned (see _connect_pooled) — an
        # init failure must not rmtree the persisted binding.
        conn = self._companion_connection(
            timeout_seconds, old_conn.workspace,
            tools=tools, tool_choice=tool_choice)
        conn.busy = True
        pooled.workspace_mode = self.mode
        cand_conn, cand_state = (pooled.candidate_conn,
                                 pooled.candidate_state)
        dispatched = False
        def retain_at_dispatch():
            nonlocal dispatched
            dispatched = True
            pooled.conn = conn
            pooled.mode = self.mode
            pooled.prompt_format = _PROMPT_FORMAT
            pooled.workspace_mode = self.mode
            pooled.model, pooled.effort = canonical_model, effort
            pooled.tools_hash = _hash_json(tools)
            pooled.needs_configure = False
            pooled.set_sent(incoming, "")
            self._mark_inflight(pooled, incoming)
            # Old main + old candidate retire into pending-delete
            # in the same durable write as the new main binding.
            if old_conn.sid != conn.sid:
                self._pending_delete(pooled, old_conn.sid)
            if cand_conn is not None:
                self._adopt_conn(cand_conn)
                self._pending_delete(pooled, cand_conn.sid)
            elif cand_state:
                self._pending_delete(
                    pooled, cand_state.get("sessionId"))
            pooled.clear_candidate()
            pooled.candidate_parked = None
            _write_state(pooled)
            self._adopt_conn(old_conn)
            old_conn.close(delete_session=False,
                           remove_workspace=False)
            if cand_conn is not None:
                cand_conn.close(delete_session=False,
                                remove_workspace=False)
        try:
            self._configure(conn, canonical_model, effort, timeout_seconds)
            outcome = self._prompt_on(
                conn, self._seed_prompt(conn, messages, tools, tool_choice),
                timeout_seconds, tools=tools, tool_choice=tool_choice,
                model=canonical_model, effort=effort,
                media_messages=messages, on_dispatch=retain_at_dispatch)
            answer, reasoning = outcome
        except BaseException:
            if dispatched:
                # Replacement main + in-flight fingerprint durable;
                # subprocess may be dead, resume by sid on retry.
                self._note_prompt_failure(pooled, conn)
            else:
                conn.busy = False
                self._close_unretained(pooled, conn)
            raise
        finally:
            conn.busy = False
        pooled.conn = conn
        pooled.workspace_mode = self.mode
        pooled.mode = self.mode
        pooled.prompt_format = _PROMPT_FORMAT
        pooled.model, pooled.effort = canonical_model, effort
        pooled.tools_hash = _hash_json(tools)
        pooled.needs_configure = False
        pooled.uncertain = outcome.parked is not None
        pooled.parked = outcome.parked
        if outcome.parked is not None:
            outcome.parked.sent_hashes = _message_hashes(incoming)
            outcome.parked.sent_roles = _message_roles(incoming)
        pooled.set_sent(incoming, answer)  # clears stale in-flight
        pooled.clear_candidate()
        pooled.candidate_parked = None
        pooled.pending_system = []
        self._persist_then_flush(pooled, timeout_seconds)
        _diag("replace-dead", pooled.scope, pooled.hermes_session_id,
              len(incoming), conn.sid)
        return outcome


    @staticmethod
    def _batch_choice_ok(batch, tools, tool_choice):
        """True when returning these calls respects the current
        tools/tool_choice.  An exact retry under tool_choice=none, a
        forced different function, or a toolset that no longer offers
        the call must not re-return it."""
        offered = {item["function"]["name"] for item in tools or []
                   if isinstance(item, dict)
                   and isinstance(item.get("function"), dict)
                   and isinstance(item["function"].get("name"), str)}
        if tool_choice == "none":
            return not batch
        forced = _forced_tool_name(tool_choice)
        return all(call.name in offered
                   and (not forced or call.name == forced)
                   for call in batch)


    def _tool_result_payload(self, content, model):
        """Hermes tool result -> parked executor payload.

        Text-only result stays a string. Image data-URL parts become
        structured companion content ({output, content:[text,file]})
        so pixels enter the running OpenCode prompt natively, gated
        on the parked prompt model's declared input modalities and
        OpenCode media budgeting. Unsupported modality (text-only
        model), non-image media (video/audio/pdf: aux lane owns
        those), remote links fall back to the
        text rendering (digest placeholder) instead of wedging or
        sending pixels the model cannot read."""
        text, media = _content_parts(content)
        if not media:
            return text
        images = [m for m in media
                  if m["modality"] == "image" and m.get("data")]
        if not images:
            return text
        # Mixed result (image + video/pdf/remote): deliver the image
        # parts natively; the non-image parts already ride as
        # placeholder text in `text`. Downgrading ALL to text lost
        # pixels the model could have read.
        canonical = decode_model_id(model) or model
        declared = (self._model_modalities(model).get(canonical)
                    or {}).get("input") if model else None
        for m in images:
            if modality_supported(declared, "image",
                                  m.get("mime")) is False:
                return text
        parts = [{"type": "text", "text": text}] if text else []
        for m in images:
            mime = m.get("mime") or "image/png"
            part = {"type": "file",
                    "uri": f"data:{mime};base64,{m['data']}",
                    "mime": mime}
            if m.get("name"):
                part["name"] = m["name"]
            parts.append(part)
        return {"output": text, "content": parts}

    def _continue_parked(self, parked, *, messages, incoming, tools,
                         tool_choice, timeout_seconds):
        """Deliver Hermes tool results to a parked companion prompt.

        Returns the next outcome segment, the same batch on exact
        retry / missing results, or None on transcript mismatch
        (caller aborts and reseeds; executed tools are never
        re-executed because results live in the reseeded transcript).

        Partial parallel delivery is safe: results for calls already
        answered in an earlier partial delivery are skipped (never
        reported unknown, which used to abort/reseed and duplicate),
        and every result is validated before any is delivered, so a
        mismatch aborts with nothing half-delivered."""
        if parked is None or parked.done.is_set():
            return None
        self._adopt_conn(parked.conn)
        parked.client = self
        # This Hermes turn's cancel token governs the continuation;
        # the token that started the parked prompt may already be
        # cancelled (stream close) and would abort the segment
        # before tool results could resume it.
        parked.cancel_token = self._current_token()
        sink = getattr(self, "_stream_sink", None)
        parked.text_parts._sink = sink
        parked.reasoning_parts._sink = sink
        if parked.server is not None:
            parked.server.catalog = self.catalog
            parked.server.set_tools(tools, tool_choice,
                                    active_sid=parked.sid)
        batch = parked.returned_batches[-1] if parked.returned_batches else []
        incoming_hashes = _message_hashes(incoming)
        if incoming_hashes == parked.sent_hashes:
            if not self._batch_choice_ok(batch, tools, tool_choice):
                return None
            return _Outcome("", "", calls=parked._records(batch),
                            parked=parked)
        extension = _prefix_extension_hashes(
            parked.sent_hashes, parked.sent_roles, incoming)
        if extension is None:
            # System-only change with the same body: still an exact
            # retry of the parked batch; record the system update as
            # owed instead of aborting the parked prompt.
            sent_system = 0
            while (sent_system < len(parked.sent_roles)
                   and parked.sent_roles[sent_system] == "system"):
                sent_system += 1
            incoming_system = _leading_system_count(incoming)
            if (parked.sent_hashes[sent_system:]
                    == incoming_hashes[incoming_system:]
                    and incoming_hashes[:incoming_system]
                    != parked.sent_hashes[:sent_system]):
                if not self._batch_choice_ok(batch, tools, tool_choice):
                    return None
                parked.pending_system = list(messages[:incoming_system])
                parked.sent_hashes = incoming_hashes
                parked.sent_roles = _message_roles(incoming)
                return _Outcome("", "", calls=parked._records(batch),
                                parked=parked)
            return None
        rest_start, system_changed = extension
        if system_changed:
            # The parked prompt cannot receive a new system prompt;
            # record it as owed so the next delta carries it instead
            # of silently dropping it when sent hashes advance.
            parked.pending_system = list(messages[:_leading_system_count(
                _canonical_messages(messages))])
        rest = list(messages[rest_start:])
        results = {}
        returned = {(getattr(call, "hermes_id", None) or call.call_id): call
                    for call in batch}
        for row in rest:
            role = row.get("role")
            if role == "assistant":
                for call in row.get("tool_calls") or []:
                    function = call.get("function") or {}
                    parked_call = returned.get(
                        call.get("id") or call.get("call_id"))
                    if parked_call is None:
                        return None
                    if function.get("name") != parked_call.name:
                        return None
                    try:
                        arguments = _decode_arguments(
                            function.get("arguments", "{}"))
                    except ValueError:
                        return None
                    if arguments != parked_call.arguments:
                        return None
            elif role == "tool":
                call_id = row.get("tool_call_id")
                if call_id not in returned:
                    return None
                try:
                    results[call_id] = self._tool_result_payload(
                        row.get("content"), parked.model)
                except ValueError:
                    # Unknown attachment part type: mismatch path
                    # aborts/reseeds and the reseed fails explicitly,
                    # instead of wedging every retry parked.
                    return None
            else:
                return None
        if not results:
            if not self._batch_choice_ok(batch, tools, tool_choice):
                return None
            return _Outcome("", "", calls=parked._records(batch),
                            parked=parked)
        # Validate everything before delivering anything.
        to_deliver = {}
        for call_id, text in results.items():
            call = returned[call_id]
            if call.answered:
                if call.result != text:
                    return None  # same call, different result: mismatch
                continue  # partial delivery already answered it
            if call.error:
                return None
            to_deliver[call_id] = text
        missing = [call for call in batch
                   if (getattr(call, "hermes_id", None) or call.call_id)
                   not in results and not call.answered]
        if missing and not self._batch_choice_ok(
                missing, tools, tool_choice):
            return None
        if to_deliver:
            delivered, unknown = parked.server.deliver(
                {returned[cid].call_id: text
                 for cid, text in to_deliver.items()},
                session_id=parked.sid)
            if unknown:
                return None
        if missing:
            return _Outcome("", "", calls=parked._records(missing),
                            parked=parked)
        outcome = parked.wait_segment(timeout_seconds)
        parked.sent_hashes = incoming_hashes
        parked.sent_roles = _message_roles(incoming)
        return outcome

    def _run_pooled_locked(self, pooled, key, *, model, canonical_model,
                           messages, incoming, tools, tool_choice,
                           timeout_seconds, effort):
        """Turn algorithm. Caller holds pooled.lock, busy=True.

        IDs identify the conversation; fingerprint proves continuity.
        Delta only on exact non-system prefix extension + last-answer
        match (system may change, rides delta). Fork signature ->
        ACP fork. Divergence -> retained candidate seeded with the
        divergent transcript; promotion/drop on the next proof."""
        _had_parked = {"main": pooled.parked is not None,
                       "candidate": pooled.candidate_parked is not None}
        # Steer while parked with no prior cancel: the parked
        # prompt is aborted in this loop (transcript mismatch),
        # and recovery below must still be allowed the
        # sent-fingerprint fallback for that kind instead of
        # reseeding a candidate and losing the steer row.
        _parked_aborted = {"main": False, "candidate": False}
        # Parked companion continuation first: tool results resume
        # the blocked prompt, never a new delta/seed.
        for kind in ("fork", "main", "candidate"):
            parked = {"fork": pooled.fork_parked,
                      "main": pooled.parked,
                      "candidate": pooled.candidate_parked}[kind]
            if parked is None:
                continue
            outcome = self._continue_parked(
                parked, messages=messages, incoming=incoming,
                tools=tools, tool_choice=tool_choice,
                timeout_seconds=timeout_seconds)
            if outcome is None:
                parked.abort("transcript mismatch")
                if kind == "fork":
                    pooled.fork_parked = None
                    if not self._delete_sid_on(
                            pooled.conn, parked.sid, timeout_seconds):
                        self._pending_delete(pooled, parked.sid)
                        _write_state(pooled)
                    if pooled.conn.companion is not None:
                        pooled.conn.companion.set_active_sid(pooled.conn.sid)
                elif kind == "main":
                    pooled.parked = None
                    pooled.uncertain = True
                    _parked_aborted["main"] = True
                    _write_state(pooled)
                else:
                    pooled.candidate_parked = None
                    pooled.candidate_uncertain = True
                    _parked_aborted["candidate"] = True
                    _write_state(pooled)
                continue
            answer, reasoning = outcome
            if parked.pending_system:
                # System changed while parked: owed to the session
                # on its next delta, never dropped.
                pooled.pending_system = list(parked.pending_system)
            if kind == "fork":
                if outcome.parked is None:
                    pooled.fork_parked = None
                    if not self._delete_sid_on(
                            pooled.conn, parked.sid, timeout_seconds):
                        self._pending_delete(pooled, parked.sid)
                        _write_state(pooled)
                    if pooled.conn.companion is not None:
                        pooled.conn.companion.set_active_sid(pooled.conn.sid)
                _diag("fork-companion", pooled.scope,
                      pooled.hermes_session_id, len(incoming), parked.sid)
                return outcome
            if kind == "candidate":
                # The parked prompt ran on its original model/effort;
                # a switch arriving with tool results is configured
                # on the next delta, not claimed now.
                _cand_format = getattr(
                    pooled, "candidate_prompt_format", None)
                pooled.set_candidate(
                    pooled.candidate_conn, incoming, answer,
                    parked.model or pooled.candidate_model,
                    parked.effort, _hash_json(tools),
                    mode=parked.mode)
                pooled.candidate_prompt_format = _cand_format
                pooled.candidate_parked = outcome.parked
                pooled.candidate_uncertain = outcome.parked is not None
                if outcome.parked is not None:
                    _write_state(pooled)
                    return outcome
                # Final candidate answer after extension proof:
                # promote by swapping, no extra prompt.
                conn = pooled.candidate_conn
                old_conn = pooled.conn
                pooled.conn = conn
                pooled.workspace_mode = parked.mode
                pooled.mode = parked.mode
                pooled.prompt_format = getattr(
                    pooled, "candidate_prompt_format", None)
                pooled.model = parked.model or canonical_model
                pooled.effort = parked.effort
                pooled.tools_hash = _hash_json(tools)
                pooled.needs_configure = (
                    pooled.model != canonical_model
                    or pooled.effort != effort)
                pooled.uncertain = False
                pooled.parked = None
                pooled.set_sent(incoming, answer)
                pooled.clear_candidate()
                pooled.candidate_parked = None
                self._adopt_conn(old_conn)
                self._pending_delete(pooled, old_conn.sid)
                old_conn.close(delete_session=False, remove_workspace=False)
                self._persist_then_flush(pooled, timeout_seconds)
                _diag("promote", pooled.scope, pooled.hermes_session_id,
                      len(incoming), conn.sid)
                return outcome
            # main: keep claiming the parked prompt's model/effort/
            # mode until a later delta actually configures a switch.
            pooled.model = parked.model or pooled.model
            pooled.effort = parked.effort
            pooled.mode = parked.mode
            if not hasattr(pooled, "prompt_format"):
                pooled.prompt_format = None
            pooled.workspace_mode = parked.mode
            pooled.tools_hash = _hash_json(tools)
            pooled.needs_configure = (
                pooled.model != canonical_model
                or pooled.effort != effort)
            pooled.parked = outcome.parked
            pooled.uncertain = outcome.parked is not None
            pooled.set_sent(incoming, answer)
            if outcome.parked is None:
                self._drop_candidate(pooled, timeout_seconds)
            self._persist_then_flush(pooled, timeout_seconds)
            _diag("companion-continue", pooled.scope,
                  pooled.hermes_session_id, len(incoming), pooled.conn.sid)
            return outcome
        extension = None
        if (not pooled.uncertain
                and (not pooled.conn.dead
                     or getattr(pooled.conn, "_resumable", False))):
            extension = _prefix_extension_hashes(
                pooled.sent_hashes, pooled.sent_roles, incoming)
        delta, system_update = self._delta_rest(
            messages, extension, pooled.last_answer)
        if not system_update and pooled.pending_system:
            system_update = list(pooled.pending_system)
        if delta and _is_fork_request(delta):
            if not self._ensure_main_mode(
                    pooled, timeout_seconds, tools, tool_choice):
                # Main session gone on resume: fork cannot run;
                # stateless is the first prompt, binding pending-
                # deletes already recorded for the next proof.
                _write_state(pooled)
                return self._run_prompt(
                    render_prompt(messages, tools, tool_choice),
                    model=model, timeout_seconds=timeout_seconds,
                    effort=effort, messages=messages)
            try:
                outcome = self._run_forked(
                    pooled, system_update + delta,
                    timeout_seconds, model=model, effort=effort,
                    force_configure=pooled.needs_configure,
                    tools=tools, tool_choice=tool_choice,
                    incoming=incoming)
                _diag("fork", pooled.scope, pooled.hermes_session_id,
                      len(incoming), pooled.conn.sid)
                return outcome
            except _ForkPromptFailed:
                raise  # already prompted once; never double-prompt
            except RuntimeError:
                if pooled.conn.dead:
                    raise
                # Fork creation/configure failed before any prompt:
                # stateless full prompt is the first prompt, safe.
                _diag("fork-stateless", pooled.scope,
                      pooled.hermes_session_id, len(incoming),
                      pooled.conn.sid)
                return self._run_prompt(
                    render_prompt(messages, tools, tool_choice),
                    model=model, timeout_seconds=timeout_seconds,
                    effort=effort, messages=messages)
        if delta:
            if not self._ensure_main_mode(
                    pooled, timeout_seconds, tools, tool_choice):
                return self._replace_dead_locked(
                    pooled, key, canonical_model=canonical_model,
                    messages=messages, incoming=incoming, tools=tools,
                    tool_choice=tool_choice,
                    timeout_seconds=timeout_seconds, effort=effort)
            dispatched = False
            def mark_at_dispatch():
                nonlocal dispatched
                dispatched = True
                self._mark_inflight(pooled, incoming)
                pooled.prompt_format = _PROMPT_FORMAT
                _write_state(pooled)
            try:
                outcome, tools_hash = self._prompt_delta_on(
                    pooled.conn, pooled.model, pooled.effort,
                    pooled.tools_hash, canonical_model=canonical_model,
                    effort=effort, delta=delta,
                    system_update=system_update, tools=tools,
                    tool_choice=tool_choice,
                    timeout_seconds=timeout_seconds,
                    force_configure=pooled.needs_configure,
                    reteach=bool(pooled.mode
                                 and pooled.mode != self.mode),
                    format_changed=(
                        getattr(pooled, "prompt_format", None) != _PROMPT_FORMAT),
                    on_dispatch=mark_at_dispatch)
            except BaseException as exc:
                if _session_gone(exc, pooled.conn.sid) \
                        and not self._is_cancelled(
                            self._current_token()):
                    # Stale pooled sid (deleted/pruned under the
                    # live subprocess): configure/prompt require()
                    # failed before admission, so nothing was sent
                    # or billed.  Reseed a replacement main with
                    # the full transcript in this same turn instead
                    # of surfacing provider failure -> Hermes
                    # fallback to another provider/model.
                    _diag("session-gone-reseed", pooled.scope,
                          pooled.hermes_session_id, len(incoming),
                          pooled.conn.sid)
                    return self._replace_dead_locked(
                        pooled, key, canonical_model=canonical_model,
                        messages=messages, incoming=incoming,
                        tools=tools, tool_choice=tool_choice,
                        timeout_seconds=timeout_seconds, effort=effort)
                if not dispatched:
                    # Configure/media gate: nothing sent, prior
                    # binding/fingerprint untouched; a dead conn
                    # resumes the same main session on retry.
                    raise
                # Turn may be recorded in main already. Persist
                # uncertainty + observed before raising/replacing
                # so a retry (even after restart) cannot re-delta
                # it or delta-skip an unacked seed.
                self._note_prompt_failure(pooled, pooled.conn)
                if not pooled.conn.dead:
                    raise
                return self._replace_dead_locked(
                    pooled, key, canonical_model=canonical_model,
                    messages=messages, incoming=incoming, tools=tools,
                    tool_choice=tool_choice,
                    timeout_seconds=timeout_seconds, effort=effort)
            answer, reasoning = outcome
            pooled.model, pooled.effort = canonical_model, effort
            pooled.mode = self.mode
            pooled.prompt_format = _PROMPT_FORMAT
            pooled.workspace_mode = self.mode
            pooled.tools_hash = tools_hash
            pooled.needs_configure = False
            pooled.uncertain = outcome.parked is not None
            pooled.parked = outcome.parked
            if outcome.parked is not None:
                outcome.parked.sent_hashes = _message_hashes(incoming)
                outcome.parked.sent_roles = _message_roles(incoming)
            pooled.set_sent(incoming, answer)  # clears in-flight
            pooled.pending_system = []
            # Main proved itself: candidate drops to pending, binding
            # persists, only then are pending sessions deleted.
            had_candidate = bool(pooled.candidate_conn
                                 or pooled.candidate_state)
            self._drop_candidate(pooled, timeout_seconds)
            self._persist_then_flush(pooled, timeout_seconds)
            _diag("delta", pooled.scope, pooled.hermes_session_id,
                  len(incoming), pooled.conn.sid,
                  candidate_dropped=int(had_candidate))
            return outcome
        # Steering/interrupt recovery: the interrupted turn is
        # already in the main (or candidate) session; delta only
        # the appended correction/steer/tool rows on that session.
        # With no observed output, admission was never acked, so
        # the full incoming transcript is re-sent as a seed prompt
        # on the SAME session instead (full_reseed).
        if pooled.uncertain:
            recovered = self._inflight_delta(
                messages, incoming, pooled.inflight_hashes,
                pooled.inflight_roles,
                observed=pooled.inflight_observed)
            if recovered is None and (not _had_parked["main"]
                                      or _parked_aborted["main"]):
                # Parked abort during tool execution (earlier
                # cancel, or steer aborted in the loop above with
                # no prior cancel): sent already holds the segment
                # transcript, retry appends the assistant tool-call
                # row + results + steer.  A parked event was
                # observed, so delta recovery is safe.
                recovered = self._inflight_delta(
                    messages, incoming, pooled.sent_hashes,
                    pooled.sent_roles, observed=True,
                    parked_fallback=True)
            if recovered is not None:
                (rec_delta, rec_system, _exact,
                 full_reseed) = recovered
                if not rec_system and pooled.pending_system:
                    rec_system = list(pooled.pending_system)
                if not self._ensure_main_mode(
                        pooled, timeout_seconds, tools, tool_choice):
                    # Main session gone on resume: replacement seed
                    # with the full transcript, like the delta path
                    # (previously this fell through to a candidate
                    # seed and orphaned the steering recovery).
                    return self._replace_dead_locked(
                        pooled, key, canonical_model=canonical_model,
                        messages=messages, incoming=incoming,
                        tools=tools, tool_choice=tool_choice,
                        timeout_seconds=timeout_seconds, effort=effort)
                dispatched = False
                def mark_at_dispatch():
                    nonlocal dispatched
                    dispatched = True
                    self._mark_inflight(pooled, incoming)
                    pooled.prompt_format = _PROMPT_FORMAT
                    _write_state(pooled)
                try:
                    outcome, tools_hash = self._prompt_delta_on(
                        pooled.conn, pooled.model, pooled.effort,
                        pooled.tools_hash,
                        canonical_model=canonical_model, effort=effort,
                        delta=rec_delta, system_update=rec_system,
                        tools=tools, tool_choice=tool_choice,
                        timeout_seconds=timeout_seconds,
                        force_configure=pooled.needs_configure,
                        reteach=bool(pooled.mode
                                     and pooled.mode != self.mode),
                        format_changed=(
                            getattr(pooled, "prompt_format", None)
                            != _PROMPT_FORMAT),
                        on_dispatch=mark_at_dispatch,
                        full_transcript=full_reseed)
                except BaseException as exc:
                    if _session_gone(exc, pooled.conn.sid) \
                            and not self._is_cancelled(
                                self._current_token()):
                        # Main session deleted under the live
                        # subprocess during steering recovery:
                        # require() failed pre-admission, reseed
                        # replacement main full transcript now.
                        _diag("session-gone-reseed", pooled.scope,
                              pooled.hermes_session_id, len(incoming),
                              pooled.conn.sid)
                        return self._replace_dead_locked(
                            pooled, key,
                            canonical_model=canonical_model,
                            messages=messages, incoming=incoming,
                            tools=tools, tool_choice=tool_choice,
                            timeout_seconds=timeout_seconds,
                            effort=effort)
                    if dispatched:
                        self._note_prompt_failure(pooled, pooled.conn)
                        if (isinstance(exc, RuntimeError)
                                and pooled.conn.dead
                                and not self._is_cancelled(
                                    self._current_token())):
                            # Session died mid-recovery (e.g.
                            # parked executor abort took the
                            # subprocess with it): replacement
                            # seed with the full transcript, like
                            # the delta path, instead of failing
                            # a turn Hermes will only retry into
                            # the same dead session.
                            return self._replace_dead_locked(
                                pooled, key,
                                canonical_model=canonical_model,
                                messages=messages, incoming=incoming,
                                tools=tools, tool_choice=tool_choice,
                                timeout_seconds=timeout_seconds,
                                effort=effort)
                    # Pre-prompt: prior in-flight/sent fingerprint
                    # preserved for the next retry.
                    raise
                answer, reasoning = outcome
                pooled.model, pooled.effort = canonical_model, effort
                pooled.mode = self.mode
                pooled.prompt_format = _PROMPT_FORMAT
                pooled.workspace_mode = self.mode
                pooled.tools_hash = tools_hash
                pooled.needs_configure = False
                pooled.uncertain = outcome.parked is not None
                pooled.parked = outcome.parked
                if outcome.parked is not None:
                    outcome.parked.sent_hashes = _message_hashes(incoming)
                    outcome.parked.sent_roles = _message_roles(incoming)
                pooled.set_sent(incoming, answer)  # clears in-flight
                pooled.pending_system = []
                self._drop_candidate(pooled, timeout_seconds)
                self._persist_then_flush(pooled, timeout_seconds)
                _diag("steer-recovery", pooled.scope,
                      pooled.hermes_session_id, len(incoming),
                      pooled.conn.sid, full_reseed=int(full_reseed))
                return outcome
        if pooled.candidate_uncertain and (
                pooled.candidate_conn is not None
                or pooled.candidate_state):
            recovered = self._inflight_delta(
                messages, incoming, pooled.candidate_inflight_hashes,
                pooled.candidate_inflight_roles,
                observed=pooled.candidate_inflight_observed)
            if recovered is None and (not _had_parked["candidate"]
                                      or _parked_aborted["candidate"]):
                # Candidate parked abort (earlier cancel or steer
                # aborted in-loop): candidate sent holds the
                # segment transcript; delta results + steer on the
                # candidate, exactly like the main fallback.
                recovered = self._inflight_delta(
                    messages, incoming, pooled.candidate_hashes,
                    pooled.candidate_roles, observed=True,
                    parked_fallback=True)
            if recovered is not None:
                (rec_delta, rec_system, exact_continue,
                 full_reseed) = recovered
                return self._promote_candidate(
                    pooled, delta=rec_delta, system_update=rec_system,
                    canonical_model=canonical_model, effort=effort,
                    messages=messages, incoming=incoming, tools=tools,
                    tool_choice=tool_choice,
                    timeout_seconds=timeout_seconds,
                    # Exact retry without extension proof must not
                    # promote/delete main; continue candidate only.
                    promote=not exact_continue,
                    full_transcript=full_reseed)
        # Divergence / nothing new.
        mismatch = (_mismatch_detail(pooled.sent, incoming)
                    if pooled.sent else
                    _mismatch_detail_hashes(pooled.sent_hashes,
                                            pooled.sent_roles, incoming))
        _diag("divergence", pooled.scope, pooled.hermes_session_id,
              len(incoming), pooled.conn.sid, mismatch=mismatch)
        if _is_fork_request(messages):
            _diag("fork-stateless", pooled.scope, pooled.hermes_session_id,
                  len(incoming), pooled.conn.sid)
            return self._run_prompt(render_prompt(messages, tools, tool_choice),
                                    model=model,
                                    timeout_seconds=timeout_seconds,
                                    effort=effort, messages=messages)
        candidate_hashes = pooled.candidate_hashes
        candidate_roles = pooled.candidate_roles
        if (candidate_hashes and not pooled.candidate_uncertain
                and candidate_hashes == _message_hashes(incoming)
                and pooled.candidate_answer
                and pooled.candidate_model == canonical_model
                and pooled.candidate_effort == effort
                and pooled.candidate_mode in (None, self.mode)
                and pooled.candidate_tools_hash == _hash_json(tools)):
            # Exact retry of the candidate turn (answer lost between
            # bridge and Hermes): the candidate already holds this
            # transcript and its answer. Reseeding would duplicate
            # the session and destroy the promotion proof; return the
            # stored answer, candidate retained for extension proof.
            # A stored answer that no longer parses under the current
            # tools/tool_choice falls through to a fresh seed, so a
            # malformed envelope cannot loop forever.
            try:
                calls, _ = parse_tool_calls(pooled.candidate_answer,
                                            tools, tool_choice)
                forced = _forced_tool_name(tool_choice)
                choice_ok = (
                    not (tool_choice == "none" and calls)
                    and not (forced and not calls)
                    and all(call.function.name == forced
                            for call in calls if forced))
                if choice_ok:
                    _diag("candidate-exact-retry", pooled.scope,
                          pooled.hermes_session_id, len(incoming),
                          pooled.candidate_conn.sid
                          if pooled.candidate_conn else None)
                    return pooled.candidate_answer, ""
            except ValueError:
                pass
        if candidate_hashes and not pooled.candidate_uncertain:
            cand_extension = _prefix_extension_hashes(
                candidate_hashes, candidate_roles, incoming)
            cand_delta, cand_system = self._delta_rest(
                messages, cand_extension, pooled.candidate_answer)
            if cand_delta and not cand_system and pooled.pending_system:
                cand_system = list(pooled.pending_system)
            if cand_delta:
                return self._promote_candidate(
                    pooled, delta=cand_delta, system_update=cand_system,
                    canonical_model=canonical_model, effort=effort,
                    messages=messages, incoming=incoming, tools=tools,
                    tool_choice=tool_choice,
                    timeout_seconds=timeout_seconds)
        return self._seed_candidate(
            pooled, model=model, canonical_model=canonical_model,
            messages=messages, incoming=incoming, tools=tools,
            tool_choice=tool_choice, timeout_seconds=timeout_seconds,
            effort=effort)

    def _retain_undeleted(self, pooled, conn):
        """Merge bounded-flush leftovers into pending deletes,
        excluding live main/candidate sids."""
        live = {conn.sid}
        if pooled.candidate_conn is not None:
            live.add(pooled.candidate_conn.sid)
        candidate = pooled.candidate_state or {}
        if candidate.get("sessionId"):
            live.add(candidate["sessionId"])
        for sid in getattr(conn, "undeleted_sids", []):
            if sid not in live:
                self._pending_delete(pooled, sid)

    def _retain_undeleted_in_state(self, conn, state):
        """Fork-stateless path: no pooled entry exists, so bounded-
        flush leftovers are appended to the persisted binding's
        pending deletes instead of being dropped with the dirs
        that named them."""
        undeleted = [sid for sid in getattr(conn, "undeleted_sids", [])
                     if sid and sid != (state or {}).get("sessionId")]
        if not undeleted or not state:
            return
        retained = {k: v for k, v in state.items()
                    if not k.startswith("_")}
        pending = list(dict.fromkeys(
            list(retained.get("pendingDeleteSids") or []) + undeleted))
        candidate = retained.get("candidate") or {}
        live = {retained.get("sessionId"), candidate.get("sessionId")}
        retained["pendingDeleteSids"] = [sid for sid in pending
                                         if sid not in live]
        path = os.path.join(conn.workspace, _STATE_FILE)
        try:
            tmp = path + ".tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(retained, fh)
            os.replace(tmp, path)
        except OSError:
            pass

    def _run_pooled(self, *, model, messages, tools, tool_choice,
                    timeout_seconds, effort, scope, hermes_session_id=""):
        """One Hermes logical conversation = one durable OpenCode main
        session. Binding key is (HERMES_HOME profile, cache_scope_id)
        — delegate sub_ scopes also include session_id (see
        _binding_scope). Model/effort/tools switches reconfigure the
        same session in place; /new and /branch change scope and so
        create a new binding naturally, no command detection.

        Locking/admission: reap and dead-entry teardown run outside
        _POOL_LOCK; creation reserves a pool slot before spawning
        (bounded admission); create-lock and pooled-turn waits are
        FIFO tickets reserved atomically with the claim and bounded
        by this call's timeout/cancellation, so a later turn can
        neither overtake an earlier/resumed turn nor execute stale
        after queueing past its deadline."""
        canonical_model = decode_model_id(model)
        if not canonical_model:
            raise ValueError(f"OpenCode Bridge cannot parse model id: {model!r}")
        key = (os.environ.get("HERMES_HOME", ""), scope)
        incoming = _canonical_messages(messages)
        _DIAG_CTX.set((scope, hermes_session_id, len(incoming)))
        wait_deadline = time.monotonic() + effective_timeout(timeout_seconds)
        claimed = False
        ticket = None
        pooled = None

        def release_claim():
            nonlocal claimed, ticket
            if claimed and pooled is not None:
                if ticket is not None:
                    pooled.lock.cancel_ticket(ticket)
                    ticket = None
                with _POOL_COND:
                    pooled.claims = max(0, pooled.claims - 1)
                    _POOL_COND.notify_all()
                claimed = False

        def claim_locked(entry):
            # Claim + FIFO turn ticket atomically under _POOL_LOCK:
            # reap/eviction must skip this entry while we queue, and
            # ticket order must equal claim (arrival) order.
            nonlocal claimed, ticket
            entry.claims += 1
            ticket = entry.lock.reserve()
            claimed = True

        def dead_entry_locked(entry):
            return (entry is not None and not _entry_busy(entry)
                    and (entry.conn.dead
                         or entry.conn.proc.poll() is not None
                         # Config mode switch: idle pooled connection
                         # built for other protocol; close subprocess
                         # only, creation resumes same session.
                         or (getattr(entry.conn, "companion", None) is not None)
                         != self.companion_mode))

        with _POOL_LOCK:
            victims = _pool_reap_locked()
            pooled = _POOL.get(key)
            if dead_entry_locked(pooled):
                # Dead subprocess (gateway kill/cancel/client close):
                # drop in-memory entry only; creation below resumes
                # the persisted session. Never delete main here, and
                # never tear down an entry another same-scope caller
                # is running/queued on (busy/claimed): that caller
                # owns recovery, this one queues on the turn ticket.
                victims.append(_pop_entry_locked(key))
                pooled = None
            elif pooled is not None:
                claim_locked(pooled)
        try:
            _close_victims(victims)
        except BaseException:
            release_claim()
            raise
        if pooled is None:
            _diag("pool-miss", scope, hermes_session_id, len(incoming),
                  None, pool_size=len(_POOL))
            create_lock, create_ticket = _create_lock_reserve(key)
            try:
                create_lock.wait(create_ticket, deadline=wait_deadline,
                                 cancelled=self._current_token() or self._cancelled)
            except BaseException:
                _create_lock_abandon(key, create_lock, create_ticket)
                raise
            seed_result = None
            insertion_victims = []
            create_held = True
            try:
                with _POOL_LOCK:
                    pooled = _POOL.get(key)
                    dead_victims = []
                    if dead_entry_locked(pooled):
                        dead_victims.append(_pop_entry_locked(key))
                        pooled = None
                    elif pooled is not None:
                        claim_locked(pooled)
                # Same-key teardown finishes before admission/connect
                # so resume never races the old subprocess stopping.
                _close_victims(dead_victims)
                if pooled is None:
                    if _is_fork_request(messages):
                        # Fork signature with no resumed binding must
                        # never seed/pollute a pooled main. With no
                        # persisted binding at all, go stateless
                        # without even creating a pooled session;
                        # with a binding, connect/resume below and
                        # the locked turn forks from main (or, if
                        # resume fails, the seed branch goes
                        # stateless and preserves the binding).
                        workspace = self._workspace_path(
                            os.environ.get("HERMES_HOME", "") + "|" + scope)
                        if _read_state(workspace) is None:
                            _diag("fork-stateless", scope,
                                  hermes_session_id, len(incoming), None)
                            raise _StatelessFork
                    _pool_admit(key, wait_deadline, self._current_token() or self._cancelled)
                    reservation = True
                    try:
                        _wait_teardown(key, wait_deadline,
                                       self._current_token() or self._cancelled)
                        try:
                            conn, state = self._connect_pooled(
                                timeout_seconds, scope, incoming,
                                tools=tools, tool_choice=tool_choice)
                        except _ResumeTransient:
                            if not _is_fork_request(messages):
                                raise
                            _diag("fork-stateless", scope,
                                  hermes_session_id, len(incoming), None)
                            raise _StatelessFork
                        if state is not None and conn.resumed:
                            # Missing state model/effort stays missing
                            # (None), never assumed to be the requested
                            # one; needs_configure forces confirmation
                            # on the first prompt after resume regardless.
                            pooled = _Pooled(
                                conn, state.get("model") or None,
                                state.get("effort") or None,
                                state.get("toolsHash") or "")
                            pooled.needs_configure = True
                            pooled.mode = state.get("mode")
                            pooled.prompt_format = state.get("promptFormat")
                            pooled.workspace_mode = self.mode
                            pooled.scope = scope
                            pooled.hermes_session_id = hermes_session_id
                            pooled.sent_hashes = list(state["sentHashes"])
                            pooled.sent_roles = list(state["sentRoles"])
                            pooled.last_answer = state["lastAnswer"]
                            pooled.pending_delete_sids = list(
                                state.get("pendingDeleteSids") or [])
                            pooled.uncertain = bool(state.get("uncertain"))
                            pooled.inflight_hashes = list(
                                state.get("inflightHashes") or [])
                            pooled.inflight_roles = list(
                                state.get("inflightRoles") or [])
                            # Legacy state without the flag: treat
                            # as unobserved (full same-session
                            # re-prompt), never delta-skip a seed
                            # whose admission was never acked.
                            pooled.inflight_observed = bool(
                                state.get("inflightObserved"))
                            candidate = state.get("candidate")
                            if isinstance(candidate, dict):
                                pooled.candidate_state = candidate
                                pooled.candidate_hashes = list(
                                    candidate["sentHashes"])
                                pooled.candidate_roles = list(
                                    candidate["sentRoles"])
                                pooled.candidate_answer = candidate["lastAnswer"]
                                pooled.candidate_model = (
                                    candidate.get("model") or None)
                                pooled.candidate_effort = (
                                    candidate.get("effort") or None)
                                pooled.candidate_tools_hash = (
                                    candidate.get("toolsHash") or "")
                                pooled.candidate_uncertain = bool(
                                    candidate.get("uncertain"))
                                pooled.candidate_inflight_hashes = list(
                                    candidate.get("inflightHashes") or [])
                                pooled.candidate_inflight_roles = list(
                                    candidate.get("inflightRoles") or [])
                                pooled.candidate_inflight_observed = bool(
                                    candidate.get("inflightObserved"))
                                pooled.candidate_mode = candidate.get("mode")
                                pooled.candidate_prompt_format = candidate.get(
                                    "promptFormat")
                            self._retain_undeleted(pooled, conn)
                            _diag("resume", scope, hermes_session_id,
                                  len(incoming), conn.sid)
                            # Claim + first turn ticket before
                            # insertion: the insertion reap cannot
                            # evict the just-resumed entry, and a
                            # later same-scope caller queueing on
                            # the create lock cannot overtake this
                            # resume turn however threads schedule.
                            pooled.claims = 1
                            ticket = pooled.lock.reserve()
                            claimed = True
                            _write_state(pooled)
                            with _POOL_COND:
                                _POOL[key] = pooled
                                _POOL_RESERVATIONS.discard(key)
                                reservation = False
                                insertion_victims = _pool_reap_locked(
                                    exclude=pooled)
                                _POOL_COND.notify_all()
                        else:
                            if _is_fork_request(messages):
                                # Binding exists but resume failed: fork
                                # goes stateless, the empty replacement
                                # session is deleted, and the persisted
                                # binding stays untouched for a later
                                # main turn to resume/retry.
                                self._retain_undeleted_in_state(conn, state)
                                conn.close(delete_session=True,
                                           remove_workspace=False)
                                _diag("fork-stateless", scope,
                                      hermes_session_id, len(incoming), None)
                                raise _StatelessFork
                            # No binding, or resume failed: seed replacement.
                            # Unreachable old session is pending-delete,
                            # flushed only after a later extension proof.
                            conn.busy = True
                            # Binding + in-flight fingerprint are
                            # persisted at dispatch (after configure
                            # + media gate), never before: a
                            # pre-prompt failure sent nothing and
                            # must leave any prior binding untouched,
                            # while a steering interrupt after
                            # dispatch resumes this same session and
                            # recovers the correction on it instead
                            # of seeding a new conversation and
                            # losing the steering row from both chats.
                            pooled = _Pooled(conn, canonical_model, effort,
                                             _hash_json(tools))
                            pooled.mode = self.mode
                            pooled.prompt_format = _PROMPT_FORMAT
                            pooled.workspace_mode = self.mode
                            pooled.scope = scope
                            pooled.hermes_session_id = hermes_session_id
                            pooled.set_sent(incoming, "")
                            if state and state.get("_resume_failed_sid"):
                                self._pending_delete(
                                    pooled, state["_resume_failed_sid"])
                                for sid in state.get("pendingDeleteSids") or []:
                                    self._pending_delete(pooled, sid)
                                candidate = state.get("candidate")
                                if isinstance(candidate, dict):
                                    self._pending_delete(
                                        pooled, candidate.get("sessionId"))
                            self._retain_undeleted(pooled, conn)
                            dispatched = False
                            def mark_at_dispatch():
                                nonlocal dispatched
                                dispatched = True
                                self._mark_inflight(pooled, incoming)
                                pooled.prompt_format = _PROMPT_FORMAT
                                _write_state(pooled)
                            try:
                                self._configure(conn, canonical_model, effort,
                                                timeout_seconds)
                                outcome = self._prompt_on(
                                    conn, self._seed_prompt(
                                        conn, messages, tools, tool_choice),
                                    timeout_seconds,
                                    tools=tools, tool_choice=tool_choice,
                                    model=canonical_model, effort=effort,
                                    media_messages=messages,
                                    on_dispatch=mark_at_dispatch)
                                answer, reasoning = outcome
                            except BaseException:
                                if dispatched:
                                    self._note_prompt_failure(
                                        pooled, conn)
                                else:
                                    # Nothing sent: delete the empty
                                    # seed session; prior binding on
                                    # disk stays exactly as it was.
                                    conn.busy = False
                                    if not conn.close(
                                            delete_session=True,
                                            remove_workspace=False):
                                        conn.undeleted_sids.append(
                                            conn.sid)
                                        self._retain_undeleted_in_state(
                                            conn, state)
                                raise
                            finally:
                                conn.busy = False
                            pooled.set_sent(incoming, answer)
                            pooled.parked = outcome.parked
                            pooled.uncertain = outcome.parked is not None
                            if outcome.parked is not None:
                                outcome.parked.sent_hashes = _message_hashes(incoming)
                                outcome.parked.sent_roles = _message_roles(incoming)
                            _write_state(pooled)
                            _diag("seed", scope, hermes_session_id,
                                  len(incoming), conn.sid,
                                  resume_failed=int(bool(
                                      state and state.get("_resume_failed_sid"))))
                            with _POOL_COND:
                                _POOL[key] = pooled
                                _POOL_RESERVATIONS.discard(key)
                                reservation = False
                                insertion_victims = _pool_reap_locked(
                                    exclude=pooled)
                                _POOL_COND.notify_all()
                            seed_result = outcome
                    finally:
                        if reservation:
                            _pool_release_reservation(key)
            except _StatelessFork:
                # Create lock released first: a stateless fork prompt
                # must not block a concurrent main turn for this scope.
                _create_lock_release(key, create_lock)
                create_held = False
                return self._run_prompt(
                    render_prompt(messages, tools, tool_choice),
                    model=model, timeout_seconds=timeout_seconds,
                    effort=effort, messages=messages)
            except BaseException:
                release_claim()
                raise
            finally:
                if create_held:
                    _create_lock_release(key, create_lock)
            try:
                _close_victims(insertion_victims)
            except BaseException:
                release_claim()
                raise
            if seed_result is not None:
                return seed_result
        try:
            pooled.lock.wait(ticket, deadline=wait_deadline,
                             cancelled=self._current_token() or self._cancelled)
        except BaseException:
            release_claim()
            raise
        ticket = None  # owner now; release() below, not cancel
        try:
            pooled.busy = True
            pooled.conn.busy = True
            pooled.scope = scope
            if hermes_session_id:
                pooled.hermes_session_id = hermes_session_id
            pooled.last_used = time.monotonic()
            self._adopt_conn(pooled.conn)
            if pooled.candidate_conn is not None:
                # Adopt the candidate too: its creating client
                # may be cancelled, which would refuse a later
                # candidate delete and orphan the session.
                self._adopt_conn(pooled.candidate_conn)
            try:
                return self._run_pooled_locked(
                    pooled, key, model=model,
                    canonical_model=canonical_model,
                    messages=messages, incoming=incoming, tools=tools,
                    tool_choice=tool_choice,
                    timeout_seconds=timeout_seconds, effort=effort)
            finally:
                pooled.busy = False
                pooled.conn.busy = False
                pooled.last_used = time.monotonic()
        finally:
            pooled.lock.release()
            release_claim()

    def _create_once(self, *, model, messages, tools, tool_choice,
                     timeout, kwargs, _token=None):
        token = self._begin_request(_token)
        try:
            return self._create_once_inner(
                model=model, messages=messages, tools=tools,
                tool_choice=tool_choice, timeout=timeout, kwargs=kwargs)
        finally:
            self._end_request(token)

    def _abort_parked_violation(self, parked):
        """Tool-choice/parallel violation on a parked batch: abort
        the parked prompt and mark the binding uncertain BEFORE
        raising. Raising alone wedged the conversation -- Hermes'
        retry re-returned the same parked batch and raised again
        forever, with OpenCode still blocked in the executor."""
        if parked is None:
            return
        try:
            parked.abort("tool-choice violation")
        except Exception:
            pass
        with _POOL_LOCK:
            entries = list(_POOL.values())
        for entry in entries:
            for attr, uncertain in (
                    ("parked", "uncertain"),
                    ("candidate_parked", "candidate_uncertain"),
                    ("fork_parked", None)):
                if getattr(entry, attr, None) is parked:
                    if uncertain:
                        setattr(entry, uncertain, True)
                    elif attr == "fork_parked":
                        self._pending_delete(entry, parked.sid)
                    setattr(entry, attr, None)
                    try:
                        _write_state(entry)
                    except Exception:
                        pass

    def _create_once_inner(self, *, model, messages, tools, tool_choice,
                     timeout, kwargs):
        _DIAG_MODE.set(self.mode)
        limit = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
        _REQUEST_MAX_TOKENS.set(
            limit if isinstance(limit, int) and limit > 0 else None)
        _REQUEST_PARALLEL.set(kwargs.get("parallel_tool_calls"))
        cache_scope_id = kwargs.get("hermes_cache_scope_id")
        hermes_session_id = str(kwargs.get("hermes_session_id") or "")
        if isinstance(tool_choice, dict):
            forced = _forced_tool_name(tool_choice)
            offered = {item["function"].get("name")
                       for item in tools or [] if isinstance(item, dict)
                       and isinstance(item.get("function"), dict)}
            if forced and forced not in offered:
                raise ValueError(
                    f"tool_choice forces unoffered tool {forced!r}")
        if tool_choice == "required" and not tools:
            raise ValueError("tool_choice=required with no tools offered")
        scope = _binding_scope(cache_scope_id, hermes_session_id)
        if scope:
            outcome = self._run_pooled(
                model=model, messages=messages, tools=tools, tool_choice=tool_choice,
                timeout_seconds=effective_timeout(timeout),
                effort=requested_effort(kwargs), scope=scope,
                hermes_session_id=hermes_session_id)
        else:
            # Aux/stateless: envelope fallback, never pooled, never
            # companion (no conversation identity to park against).
            _diag("aux-stateless", None, None, len(messages or []), None)
            prompt = render_prompt(messages, tools, tool_choice)
            outcome = self._run_prompt(
                prompt, model=model,
                timeout_seconds=effective_timeout(timeout),
                effort=requested_effort(kwargs), messages=messages)
        text, reasoning = outcome
        native_calls = getattr(outcome, "calls", [])
        parked = getattr(outcome, "parked", None)
        if kwargs.get("parallel_tool_calls") is False and len(native_calls) > 1:
            self._abort_parked_violation(parked)
            raise RuntimeError(
                "OpenCode returned parallel tool calls despite "
                "parallel_tool_calls=false")
        if native_calls:
            calls, content = list(native_calls), text
        else:
            calls, content = parse_tool_calls(text, tools, tool_choice)
            if kwargs.get("parallel_tool_calls") is False and len(calls) > 1:
                raise RuntimeError(
                    "OpenCode returned parallel tool calls despite "
                    "parallel_tool_calls=false")
            if calls and content:
                reasoning = (reasoning + "\n" + content).strip() if reasoning else content
                content = ""
        if tool_choice == "required" and not calls:
            self._abort_parked_violation(parked)
            raise RuntimeError(
                "OpenCode returned no tool call despite tool_choice=required")
        if isinstance(tool_choice, dict):
            forced = _forced_tool_name(tool_choice)
            if forced and not any(call.function.name == forced for call in calls):
                self._abort_parked_violation(parked)
                raise RuntimeError(
                    f"OpenCode returned no forced tool call {forced!r}")
        stop_reason = getattr(outcome, "stop_reason", None)
        finish = ("tool_calls" if calls else
                  "length" if stop_reason in ("max_tokens", "length") else
                  "content_filter" if stop_reason == "refusal" else "stop")
        # Canonical reasoning carrier only: mirroring the same text
        # in both reasoning and reasoning_content lets generic
        # consumers sum aliases and render the thought twice.
        message = Record(role="assistant", content=content, tool_calls=calls,
                         refusal=content if stop_reason == "refusal" else None,
                         reasoning=None, reasoning_content=reasoning or None, reasoning_details=None)
        return Record(id="acp_" + uuid.uuid4().hex, object="chat.completion", created=int(time.time()), model=model,
                        choices=[Record(index=0, message=message, finish_reason=finish)],
                        usage=getattr(outcome, "usage", None))

    def _create_chat_completion(self, *, model=None, messages=None, tools=None, tool_choice=None,
                                timeout=None, stream=False, **kwargs):
        model = model or DEFAULT_MODEL
        if not stream:
            return self._create_once(
                model=model, messages=messages, tools=tools,
                tool_choice=tool_choice, timeout=timeout, kwargs=kwargs)
        return self._stream_completion(
            model=model, messages=messages, tools=tools,
            tool_choice=tool_choice, timeout=timeout, kwargs=kwargs)

    def _stream_completion(self, *, model, messages, tools, tool_choice,
                           timeout, kwargs):
        """Live chunk generator.  Reasoning streams immediately;
        content streams live only from an actual companion
        connection (native tools, no envelope to leak) -- the gate
        is in _prompt_on on the connection protocol, not the
        client's configured mode, so an envelope connection queued
        behind a mode switch or a stateless fork fallback never
        leaks raw envelopes.  Heartbeat empty chunks prove liveness."""
        token = threading.Event()
        chunks = queue.Queue()
        streamed = {"content": "", "reasoning": ""}
        result_box = {}

        def sink(kind, fragment):
            streamed[kind] += fragment
            chunks.put((kind, fragment))

        def worker():
            self._stream_sink = sink
            try:
                result_box["result"] = self._create_once(
                    model=model, messages=messages, tools=tools,
                    tool_choice=tool_choice, timeout=timeout,
                    kwargs=kwargs, _token=token)
            except BaseException as exc:  # noqa: BLE001
                result_box["error"] = exc
            finally:
                self._stream_sink = None
                chunks.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        chunk_id = "acp_" + uuid.uuid4().hex
        created = int(time.time())

        def make_chunk(delta, finish_reason=None):
            return Record(
                id=chunk_id, object="chat.completion.chunk",
                created=created, model=model,
                choices=[Record(index=0, delta=delta,
                                finish_reason=finish_reason)],
                usage=None)

        try:
            while True:
                try:
                    item = chunks.get(timeout=15.0)
                except queue.Empty:
                    if thread.is_alive():
                        yield make_chunk(Record(
                            role="assistant", content=None,
                            tool_calls=None, reasoning_content=None,
                            reasoning=None))
                        continue
                    item = None
                if item is None:
                    break
                kind, fragment = item
                yield make_chunk(Record(
                    role="assistant",
                    content=fragment if kind == "content" else None,
                    tool_calls=None,
                    reasoning_content=fragment if kind == "reasoning" else None,
                    reasoning=None))
            if "error" in result_box:
                raise result_box["error"]
            result = result_box["result"]
            message = result.choices[0].message
            content = message.content or ""
            reasoning = message.reasoning_content or ""
            # Only the unstreamed remainder rides the terminal
            # chunk.  Final text may be a transformed form of what
            # streamed (stripped prose, envelope prose folded into
            # reasoning): never resend the whole final string when
            # it merely restates the streamed prefix.
            content = _terminal_remainder(content, streamed["content"])
            reasoning = _terminal_remainder(
                reasoning, streamed["reasoning"])
            deltas = [Record(index=index, id=call.id, type="function",
                             function=call.function)
                      for index, call in enumerate(message.tool_calls or [])]
            yield Record(
                id=result.id, object="chat.completion.chunk",
                created=result.created, model=model,
                choices=[Record(
                    index=0,
                    delta=Record(
                        role="assistant", content=content or None,
                        tool_calls=deltas or None,
                        reasoning_content=reasoning or None,
                        reasoning=None),
                    finish_reason=result.choices[0].finish_reason)],
                usage=result.usage)
        except GeneratorExit:
            self.cancel(token)
            raise


# Back-compat alias (pre-rename name).
OpenCodeFreeClient = OpenCodeBridgeClient
