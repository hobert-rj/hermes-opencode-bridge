"""Per-model limits/modalities the standard way: OpenCode's server API.

OpenCode's GUI/TUI read model metadata (limit.context/input/output,
cost, capabilities, variants) from the local server's `model.list`
operation (GET /api/model), which returns Model.Info records for
connected providers. We ask the user's CLI for exactly that via a
subprocess (`opencode api model.list`) — no plugin HTTP. Context
windows and input/output modalities (text/image/audio/video/pdf,
free and paid variants differ) sync from the same records, so a
catalog change needs no bridge release.

Unauthenticated, no provider is connected and that list is empty, yet
ACP still offers the free catalog. For that case only, fall back to
the CLI's own local catalog cache (`<data>/opencode/opencode.db`, kv
`models-dev:*:catalog`, gzip+base64 JSON — the models.dev snapshot the
server itself populates Model.Info from), opened read-only. Cache
records may carry `modalities` instead of `capabilities`; both shapes
are parsed. Any failure returns {} and the caller uses a conservative
bound / unknown modalities — never a guessed table.
"""
import base64
import gzip
import json
import os
import sqlite3
import subprocess
from urllib.parse import quote
from pathlib import Path


def _db_candidates():
    override = os.environ.get("HERMES_OPENCODE_DB")
    if override:
        yield Path(override)
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        yield Path(xdg) / "opencode" / "opencode.db"
    home = Path.home()
    yield home / ".local" / "share" / "opencode" / "opencode.db"
    yield home / "Library" / "Application Support" / "opencode" / "opencode.db"
    appdata = os.environ.get("APPDATA")
    if appdata:
        yield Path(appdata) / "opencode" / "opencode.db"
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "opencode" / "opencode.db"


def _context_of(model):
    limit = model.get("limit") if isinstance(model, dict) else None
    if not isinstance(limit, dict):
        return None
    # Effective window: an explicit input cap below the total context is
    # what a prompt can actually use.
    values = [limit.get(k) for k in ("input", "context")]
    values = [v for v in values if isinstance(v, int) and not isinstance(v, bool) and v > 0]
    return min(values) if values else None


def _modality_list(values):
    if not isinstance(values, list):
        return None
    out = []
    for value in values:
        if isinstance(value, str) and value.strip():
            item = value.strip().lower()
            if item not in out:
                out.append(item)
    return out or None


def _modalities_of(model):
    """{"input": [...], "output": [...]} from a Model.Info record, or
    None when the record declares neither. Entries are broad
    ("image") or MIME-detailed ("image/png", "application/pdf")
    depending on catalog source; both are kept verbatim (lowercased)
    and matched by prefix at the gate. A record declaring only one
    direction keeps the other absent = unknown, never guessed."""
    if not isinstance(model, dict):
        return None
    for key in ("capabilities", "modalities"):
        section = model.get(key)
        if not isinstance(section, dict):
            continue
        found = {}
        for direction in ("input", "output"):
            values = _modality_list(section.get(direction))
            if values:
                found[direction] = values
        if found:
            return found
    return None


def _record_id(model, provider_hint=None):
    if not isinstance(model, dict):
        return None
    provider_id = model.get("providerID") or provider_hint
    model_id = model.get("id") or model.get("modelID")
    if (isinstance(provider_id, str) and isinstance(model_id, str)
            and provider_id and model_id):
        return f"{provider_id}/{model_id}"
    return None


def parse_model_list(payload):
    """{canonical 'provider/model': context_window} from a model.list
    response ({"location": ..., "data": [Model.Info, ...]})."""
    windows = {}
    data = payload.get("data") if isinstance(payload, dict) else None
    for model in data if isinstance(data, list) else []:
        canonical = _record_id(model)
        context = _context_of(model)
        if canonical and context:
            windows[canonical] = context
    return windows


def parse_model_modalities(payload):
    """{canonical 'provider/model': {"input": [...], "output": [...]}}
    from a model.list response."""
    modalities = {}
    data = payload.get("data") if isinstance(payload, dict) else None
    for model in data if isinstance(data, list) else []:
        canonical = _record_id(model)
        found = _modalities_of(model)
        if canonical and found:
            modalities[canonical] = found
    return modalities


def _api_payload(command, cwd, timeout=20.0):
    """Standard source: `opencode api model.list` raw payload."""
    if not command:
        return None
    try:
        proc = subprocess.run(
            [command, "api", "model.list"],
            cwd=cwd, capture_output=True, text=True, timeout=max(1.0, min(float(timeout), 20.0)))
        if proc.returncode != 0:
            return None
        return json.loads(proc.stdout)
    except Exception:
        return None


def _cache_records():
    """Model records from the CLI catalog cache, [] on any failure."""
    for db in _db_candidates():
        try:
            if not db.is_file():
                continue
            con = sqlite3.connect("file:" + quote(str(db)) + "?mode=ro", uri=True, timeout=2.0)
            try:
                row = con.execute(
                    "SELECT value FROM kv WHERE key LIKE 'models-dev:%:catalog' "
                    "ORDER BY time_updated DESC LIMIT 1").fetchone()
            finally:
                con.close()
            if not row:
                continue
            payload = json.loads(row[0])
            catalog = json.loads(gzip.decompress(base64.b64decode(payload["base"])))
            records = []
            for provider in catalog if isinstance(catalog, list) else []:
                if not isinstance(provider, dict):
                    continue
                info = provider.get("info") if isinstance(provider.get("info"), dict) else {}
                for model in provider.get("models") or []:
                    if isinstance(model, dict):
                        records.append((model, info.get("id")))
            if records:
                return records
        except Exception:
            continue
    return []


def model_catalog_sources(command=None, cwd=None, timeout=20.0):
    """(windows, modalities, api_modalities), canonical-keyed.

    ``api_modalities`` is only what the server API itself listed
    (connected providers' actual models); the merged modalities also
    fill gaps from the CLI catalog cache, which names models the
    account may not currently be offered. Callers picking a model to
    prompt (aux vision) must prefer the API list."""
    windows, modalities = {}, {}
    for model, provider_hint in _cache_records():
        canonical = _record_id(model, provider_hint)
        if not canonical:
            continue
        context = _context_of(model)
        if context:
            windows[canonical] = context
        found = _modalities_of(model)
        if found:
            modalities[canonical] = found
    api_modalities = {}
    payload = _api_payload(command, cwd, timeout)
    if payload is not None:
        windows.update(parse_model_list(payload))
        api_modalities = parse_model_modalities(payload)
        modalities.update(api_modalities)
    return windows, modalities, api_modalities


def model_catalog(command=None, cwd=None, timeout=20.0):
    """({"provider/model": context_window},
        {"provider/model": {"input": [...], "output": [...]}})

    One pass over both sources: CLI catalog cache filling gaps,
    server API winning per model (it reflects the connected
    account's actual free/paid variants)."""
    windows, modalities, _api = model_catalog_sources(command, cwd, timeout)
    return windows, modalities


def model_context_windows(command=None, cwd=None, timeout=20.0):
    """{canonical 'provider/model': context_window}: server API first,
    CLI catalog cache filling gaps (unauthenticated free catalog)."""
    return model_catalog(command, cwd, timeout)[0]


def model_modalities(command=None, cwd=None, timeout=20.0):
    """{canonical 'provider/model': {"input": [...], "output": [...]}}
    synced the same way as context windows. Absent model/direction =
    unknown; callers must not declare a capability either way."""
    return model_catalog(command, cwd, timeout)[1]


def modality_supported(declared, modality, mime=None):
    """True/False when `declared` (a model's input list) settles
    whether `modality` (e.g. "image") / exact `mime` is accepted,
    None when declared is empty/unknown. Prefix match mirrors
    OpenCode's own gate: "image" and "image/png" both count for an
    image; when the list is MIME-detailed for that modality, a
    different subtype (image/gif vs image/png only) is unsupported."""
    if not declared:
        return None
    entries = [str(e).lower() for e in declared if isinstance(e, str)]
    if modality in entries:
        return True
    detailed = [e for e in entries if e.startswith(modality + "/")]
    if mime and mime.lower() in entries:
        return True
    if detailed:
        # MIME-detailed list for this modality: exact subtype decides.
        return bool(mime) and mime.lower() in detailed
    # pdf is declared bare ("pdf") or as application/pdf.
    if modality == "pdf" and "application/pdf" in entries:
        return True
    if mime == "application/pdf" and "pdf" in entries:
        return True
    return False


# Back-compat private names (older tests/tools import these).
def _api_context_windows(command, cwd, timeout=20.0):
    payload = _api_payload(command, cwd, timeout)
    return parse_model_list(payload) if payload is not None else {}


def _cache_context_windows():
    windows = {}
    for model, provider_hint in _cache_records():
        canonical = _record_id(model, provider_hint)
        context = _context_of(model)
        if canonical and context:
            windows[canonical] = context
    return windows
