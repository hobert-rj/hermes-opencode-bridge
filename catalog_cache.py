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


def _metadata_of(model):
    """Truthful per-model metadata from one catalog record.

    Only fields the record actually declares are present: context and
    output limits, input/output modalities, tool support, and whether
    temperature is accepted. Absent = unknown; callers must omit the
    corresponding Hermes declaration instead of inventing False/0.
    Cache records use models.dev spellings (``tool_call``); server
    Model.Info uses ``capabilities.tools`` / ``capabilities.temperature``.
    """
    if not isinstance(model, dict):
        return {}
    found = {}
    context = _context_of(model)
    if context:
        found["context_window"] = context
    limit = model.get("limit") if isinstance(model.get("limit"), dict) else {}
    output = limit.get("output")
    if isinstance(output, int) and not isinstance(output, bool) and output > 0:
        found["max_output_tokens"] = output
    modalities = _modalities_of(model)
    if modalities:
        found["modalities"] = modalities
    capabilities = model.get("capabilities") if isinstance(model.get("capabilities"), dict) else {}
    tools = capabilities.get("tools")
    if not isinstance(tools, bool):
        tools = model.get("tool_call")
    if isinstance(tools, bool):
        found["supports_tools"] = tools
    temperature = capabilities.get("temperature")
    if not isinstance(temperature, bool):
        temperature = model.get("temperature")
    if isinstance(temperature, bool):
        found["supports_temperature"] = temperature
    variants = model.get("variants")
    # Empty variants = UNKNOWN, not "no reasoning": OpenCode's
    # variant resolver returns [] when the model's package/protocol
    # is unknown (core/src/variant.ts resolve()), so declaring ()
    # would falsely strip the effort picker and overwrite an ACP
    # probe that settled real variants. Omit the key; the caller
    # probes. "thinking" is a toggle-on spelling, not a ladder
    # level: advertising it as an effort lets a clamp escalate a
    # low/none request into thinking-on, so it is filtered here
    # (a literal "none" toggle-off variant is kept).
    efforts = []
    if isinstance(variants, list):
        for variant in variants:
            value = variant.get("id") if isinstance(variant, dict) else variant
            if isinstance(value, str) and value and value not in (
                    "default", "thinking") and value not in efforts:
                efforts.append(value)
    elif isinstance(variants, dict):
        efforts = [key for key in variants
                   if isinstance(key, str) and key not in (
                       "default", "thinking")]
    if efforts:
        found["reasoning_efforts"] = tuple(efforts)
    family = model.get("family")
    if isinstance(family, str) and family:
        found["model_family"] = family
    cost = model.get("cost")
    if isinstance(cost, (dict, list)):
        found["cost"] = cost
    return found


def merge_metadata(base, overlay):
    """Field-level merge: overlay wins only for fields it actually
    declares. A wholesale dict.update loses known cache fields
    (context, modalities, variants) whenever the API record for the
    same model is thinner (context=0/missing, no variants). Nested
    modalities merge per direction; empty cost/variants in the
    overlay never erase a known base value."""
    merged = dict(base or {})
    for key, value in (overlay or {}).items():
        if key == "modalities" and isinstance(value, dict) \
                and isinstance(merged.get(key), dict):
            combined = dict(merged[key])
            combined.update({k: v for k, v in value.items() if v})
            merged[key] = combined
        elif value in (None, (), [], {}):
            continue
        else:
            merged[key] = value
    return merged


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
            cwd=cwd, capture_output=True, text=True, timeout=max(0.1, float(timeout)))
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


def cache_metadata():
    """{canonical: metadata} from the CLI catalog cache DB only."""
    metadata = {}
    for model, provider_hint in _cache_records():
        canonical = _record_id(model, provider_hint)
        found = _metadata_of(model)
        if canonical and found:
            metadata[canonical] = found
    return metadata


def model_metadata_sources(command=None, cwd=None, timeout=20.0):
    """(metadata, api_metadata), canonical-keyed.

    ``api_metadata`` is only what the server API itself listed
    (connected providers' actual models); merged metadata also fills
    gaps from the CLI catalog cache. Callers picking a model to
    prompt (aux vision) must prefer the API list."""
    metadata = cache_metadata()
    api_metadata = {}
    payload = _api_payload(command, cwd, timeout)
    data = payload.get("data") if isinstance(payload, dict) else None
    for model in data if isinstance(data, list) else []:
        canonical = _record_id(model)
        found = _metadata_of(model)
        if canonical and found:
            api_metadata[canonical] = found
    for canonical, found in api_metadata.items():
        metadata[canonical] = merge_metadata(
            metadata.get(canonical), found)
    return metadata, api_metadata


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
        for canonical, found in api_modalities.items():
            combined = dict(modalities.get(canonical) or {})
            combined.update(found)  # per-direction, cache fills gaps
            modalities[canonical] = combined
    return windows, modalities, api_modalities


def cache_catalog():
    """(windows, modalities) from the CLI catalog cache DB only.

    Local file read, no subprocess: fast enough for cold-process
    image routing, and immune to a hung/contended
    `opencode api model.list` server call."""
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
    return windows, modalities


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
