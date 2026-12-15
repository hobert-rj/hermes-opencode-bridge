"""Per-model limits the standard way: OpenCode's own server API first.

OpenCode's GUI/TUI read model metadata (limit.context/input/output,
cost, capabilities, variants) from the local server's `model.list`
operation (GET /api/model), which returns Model.Info records for
connected providers. We ask the user's CLI for exactly that via a
subprocess (`opencode api model.list`) — no plugin HTTP.

Unauthenticated, no provider is connected and that list is empty, yet
ACP still offers the free catalog. For that case only, fall back to
the CLI's own local catalog cache (`<data>/opencode/opencode.db`, kv
`models-dev:*:catalog`, gzip+base64 JSON — the models.dev snapshot the
server itself populates Model.Info from), opened read-only. Any
failure returns {} and the caller uses a conservative bound — never a
guessed table.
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


def parse_model_list(payload):
    """{canonical 'provider/model': context_window} from a model.list
    response ({"location": ..., "data": [Model.Info, ...]})."""
    windows = {}
    data = payload.get("data") if isinstance(payload, dict) else None
    for model in data if isinstance(data, list) else []:
        if not isinstance(model, dict):
            continue
        provider_id = model.get("providerID")
        model_id = model.get("id") or model.get("modelID")
        context = _context_of(model)
        if isinstance(provider_id, str) and isinstance(model_id, str) and provider_id and model_id and context:
            windows[f"{provider_id}/{model_id}"] = context
    return windows


def _api_context_windows(command, cwd, timeout=20.0):
    """Standard source: `opencode api model.list`."""
    if not command:
        return {}
    try:
        proc = subprocess.run(
            [command, "api", "model.list"],
            cwd=cwd, capture_output=True, text=True, timeout=max(1.0, min(float(timeout), 20.0)))
        if proc.returncode != 0:
            return {}
        return parse_model_list(json.loads(proc.stdout))
    except Exception:
        return {}


def _cache_context_windows():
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
            windows = {}
            for provider in catalog if isinstance(catalog, list) else []:
                if not isinstance(provider, dict):
                    continue
                for model in provider.get("models") or []:
                    if not isinstance(model, dict):
                        continue
                    info = provider.get("info") if isinstance(provider.get("info"), dict) else {}
                    provider_id = model.get("providerID") or info.get("id")
                    model_id = model.get("id") or model.get("modelID")
                    context = _context_of(model)
                    if isinstance(provider_id, str) and isinstance(model_id, str) and provider_id and model_id and context:
                        windows[f"{provider_id}/{model_id}"] = context
            if windows:
                return windows
        except Exception:
            continue
    return {}


def model_context_windows(command=None, cwd=None, timeout=20.0):
    """{canonical 'provider/model': context_window}: server API first,
    CLI catalog cache filling gaps (unauthenticated free catalog)."""
    windows = _cache_context_windows()
    windows.update(_api_context_windows(command, cwd, timeout))
    return windows
