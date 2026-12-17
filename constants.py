"""Non-secret release settings; no discovery, network, or filesystem writes."""
from pathlib import Path

from .launcher import resolve_opencode

VERSION = "0.5.5"
PROVIDER = "opencode-bridge"
DISPLAY_NAME = "OpenCode Bridge (ACP)"
# Hermes' external-process streaming marker: process:// (with
# auth_type="external_process" and supports_streaming) is Hermes'
# intended marker for a streaming external-process provider, whereas
# acp:// hard-blocks main-turn streaming in _should_stream.  The ACP
# transport itself is unchanged.  Legacy saved defaults carrying
# acp://opencode-bridge are still accepted by probe_models and
# canonicalized to BASE_URL there.
BASE_URL = "process://opencode-bridge"
LEGACY_BASE_URL = "acp://opencode-bridge"
# Tool protocol modes, side by side over the same ACP transport and
# process:// base URL. Default "companion": companion plugin removes
# native OpenCode tools and registers Hermes tools natively in pooled
# conversations. "acp" (alias "envelope"): previous ACP envelope
# protocol for pooled conversations. Envelope is retained either way
# for aux/stateless/recovery turns. Configure (restart gateway after
# changing), in precedence order:
#   1. HERMES_OPENCODE_BRIDGE_MODE in the gateway process environment
#   2. HERMES_OPENCODE_BRIDGE_MODE=acp in the profile's .env
#      (e.g. ~/.hermes/profiles/<profile>/.env) -- read directly by
#      the bridge, because a multiplexed gateway serving several
#      profiles does not put a served profile's .env into os.environ
#   3. providers.opencode-bridge.mode in the profile's config.yaml:
#        providers:
#          opencode-bridge:
#            mode: acp
MODE_ENV_VAR = "HERMES_OPENCODE_BRIDGE_MODE"
DEFAULT_MODE = "companion"
# Companion tool catalog: "compact" (default) core direct slim +
# branching hermes_search/describe/call manifest for the rest;
# "full" opt-out advertises every tool direct with real schemas.
# Same config routes as mode (env, profile .env, config.yaml
# providers.opencode-bridge.catalog).
CATALOG_ENV_VAR = "HERMES_OPENCODE_BRIDGE_CATALOG"
DEFAULT_CATALOG = "compact"


def _profile_home_candidates(environ):
    """Hermes profile homes that may carry this plugin's mode config,
    most specific first.  The installed plugin path identifies its
    profile exactly (<home>/plugins/<plugin>/constants.py); a
    multiplexed gateway's os.environ/HERMES_HOME names the host
    profile, not necessarily the served one."""
    import os
    homes = []
    here = Path(__file__).resolve()
    if len(here.parents) > 2 and here.parents[1].name == "plugins":
        homes.append(here.parents[2])
    try:
        from hermes_constants import get_hermes_home, get_hermes_home_override
        for getter in (get_hermes_home_override, get_hermes_home):
            try:
                home = getter()
            except Exception:
                home = None
            if home:
                homes.append(Path(str(home)))
    except Exception:
        pass
    if environ.get("HERMES_HOME"):
        homes.append(Path(environ["HERMES_HOME"]))
    homes.append(Path.home() / ".hermes")
    seen, unique = set(), []
    for home in homes:
        key = str(home)
        if key not in seen:
            seen.add(key)
            unique.append(home)
    return unique


def _mode_from_profile_files(environ, env_var=MODE_ENV_VAR, yaml_key="mode"):
    """Mode from profile .env, else config.yaml; None if unset.
    Reads only the mode key -- profile .env files hold secrets and
    nothing else in them is touched or logged."""
    for home in _profile_home_candidates(environ):
        try:
            lines = (home / ".env").read_text(
                encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        found = None
        for line in lines:
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, sep, val = line.partition("=")
            if sep and key.strip() == env_var:
                found = val.strip().strip("'\"")
        if found:
            return found
    for home in _profile_home_candidates(environ):
        try:
            lines = (home / "config.yaml").read_text(
                encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        # Minimal indentation parse for exactly:
        # providers: / opencode-bridge: / mode: <value>
        section = provider = None
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            key, sep, val = line.strip().partition(":")
            if not sep:
                continue
            if indent == 0:
                section, provider = key, None
            elif section == "providers" and indent <= 4 and not val.strip():
                provider = key
            elif (section == "providers" and provider == PROVIDER
                    and key == yaml_key and val.strip()):
                return val.strip().strip("'\"")
    return None


def _yaml_scalars(lines):
    """Minimal indentation parse: {(section, ..., key): scalar}.

    Only the plain nested mappings Hermes config uses for the keys
    streaming_blockers reads; lists/flow mappings are ignored rather
    than guessed at."""
    values, stack = {}, []
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        key, sep, val = line.strip().partition(":")
        if not sep or not key or key.startswith("-"):
            continue
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = tuple(item[1] for item in stack) + (key.strip(),)
        val = val.split(" #", 1)[0].strip().strip("'\"")
        if val:
            values[path] = val
        else:
            stack.append((indent, key.strip()))
    return values


_CONFIG_CACHE = {}


def _config_scalars(home):
    """_yaml_scalars for <home>/config.yaml, cached by (mtime, size):
    streaming_blockers runs on client-creation/setup paths and must
    not re-read/parse the file every call."""
    path = home / "config.yaml"
    try:
        stat = path.stat()
    except OSError:
        return None
    key = str(path)
    cached = _CONFIG_CACHE.get(key)
    if cached and cached[0] == (stat.st_mtime_ns, stat.st_size):
        return cached[1]
    try:
        lines = path.read_text(
            encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    values = _yaml_scalars(lines)
    _CONFIG_CACHE[key] = ((stat.st_mtime_ns, stat.st_size), values)
    return values


def streaming_blockers(environ=None):
    """Hermes config values that likely stop live thinking/response
    rendering for this provider, as human-readable fix lines.

    Hermes decides stream vs buffered before the client is called:
    ``model.streaming: false`` seeds ``_disable_streaming`` and a
    legacy ``acp://`` saved/launch base URL hard-blocks in
    ``_should_stream`` regardless of ``supports_streaming``.
    ``display.streaming``/``display.show_reasoning`` false hide CLI
    rendering, and per-platform ``display.platforms.<plat>.*``
    overrides can re-disable either for one surface. The bridge
    must not rewrite user config, so it names the likely blocking
    keys instead of silently rendering only final text.

    Only the profile home whose ``model.provider`` is this provider
    is authoritative: a multiplexed gateway has several homes, and
    stopping at the first home that merely has scalars reports
    another profile's gates (or misses this one's)."""
    import os
    env = environ if environ is not None else os.environ
    for home in _profile_home_candidates(env):
        values = _config_scalars(home)
        if not values:
            continue
        if values.get(("model", "provider"), "") != PROVIDER:
            continue
        blockers = []
        base_url = values.get(("model", "base_url"), "")
        if base_url.lower().startswith(("acp://", "acp+tcp://")):
            blockers.append(
                f"model.base_url={base_url} hard-blocks Hermes "
                f"streaming; re-select the bridge model/default so it "
                f"resaves as {BASE_URL} (or set model.base_url to "
                f"{BASE_URL})")
        if values.get(("model", "streaming"), "").lower() in (
                "false", "0", "no", "off"):
            blockers.append(
                "model.streaming=false disables provider streaming; "
                "set model.streaming to true")
        for key, effect in (("streaming", "hides token streaming"),
                            ("show_reasoning", "hides live reasoning")):
            if values.get(("display", key), "").lower() in (
                    "false", "0", "no", "off"):
                blockers.append(
                    f"display.{key}=false {effect}; "
                    f"set display.{key} to true (a per-platform "
                    f"display.platforms.<platform>.{key}=true "
                    f"exempts only that platform)")
            for path, value in sorted(values.items()):
                if (len(path) == 4 and path[:2] == ("display", "platforms")
                        and path[3] == key
                        and value.lower() in ("false", "0", "no", "off")):
                    blockers.append(
                        f"display.platforms.{path[2]}.{key}=false "
                        f"{effect} on {path[2]}; set "
                        f"display.platforms.{path[2]}.{key} to true")
        return tuple(blockers)
    return ()

def resolve_mode(value=None, environ=None):
    """Canonical mode name: "companion" (default) or "acp".
    Explicit value wins, else MODE_ENV_VAR from environ/os.environ,
    else the profile .env / config.yaml (skipped when a caller passes
    an explicit environ mapping, for test isolation).  An unset/empty
    environment value means the default; an explicit empty value is
    invalid (a caller passing "" meant something and silently
    guessing a tool protocol would reintroduce native-tool confusion
    or envelope malformation).  Boolean spellings are symmetric:
    1/true/on/yes select companion, 0/false/off/no select acp.
    Other invalid values raise ValueError."""
    import os
    explicit = value is not None
    raw = value
    if raw is None:
        env = environ if environ is not None else os.environ
        raw = env.get(MODE_ENV_VAR)
        if not (isinstance(raw, str) and raw.strip()) and environ is None:
            raw = _mode_from_profile_files(env) or raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if explicit:
            raise ValueError(
                f"Invalid {MODE_ENV_VAR}={raw!r}: expected "
                "'companion' or 'acp'")
        return DEFAULT_MODE
    if isinstance(raw, bool):
        return "companion" if raw else "acp"
    if isinstance(raw, int):
        if raw == 1:
            return "companion"
        if raw == 0:
            return "acp"
        raise ValueError(
            f"Invalid {MODE_ENV_VAR}={raw!r}: expected "
            "'companion' or 'acp'")
    mode = str(raw).strip().lower().replace("-", "_")
    if mode in ("companion", "plugin", "native",
                "true", "on", "yes", "1"):
        return "companion"
    if mode in ("acp", "envelope", "legacy",
                "false", "off", "no", "0"):
        return "acp"
    raise ValueError(
        f"Invalid {MODE_ENV_VAR}={raw!r}: expected 'companion' or 'acp'")
# Hermes-facing model ids encode OpenCode's canonical provider/model with
# "__" instead of "/": Hermes' main-model assignment treats an unknown
# plugin provider plus a slash model id as an aggregator slug, reassigns it
# to the current aggregator (e.g. OpenRouter) and then rejects the model.
# The ACP client decodes back to provider/model before talking to OpenCode.
DEFAULT_MODEL = "opencode__deepseek-v4.1-flash-free"
# Fallback snapshot only, used when the live ACP catalog cannot be read.
# At runtime every model the OpenCode CLI offers (free and paid) and each
# probed model's effort variants are read from the CLI itself (see
# acp_client.list_models_with_efforts); this snapshot just keeps the picker
# usable offline, and deliberately contains only free models so an offline
# fallback can never point at a paid default.
FALLBACK_MODELS = (
    DEFAULT_MODEL,
    "opencode__mimo-v2.6-flash-free",
    "opencode__nemotron-3.5-super-vl-free",
    "opencode__nemotron-3.5-lightning-free",
    "opencode__big-pickle",
)
# Back-compat alias for older imports.
FREE_MODELS = FALLBACK_MODELS
# Fallback thinking levels per model: exact effort variants each model
# advertised over ACP on OpenCode 2.5.1 (2026-12-14). No synthetic
# "none"; thinking-off is Hermes' toggle, clamped to weakest at prompt. Runtime discovery replaces these with the live
# variants; at prompt time the client re-reads the live option and clamps,
# so a catalog change can never make it send an unsupported variant.
MODEL_REASONING_EFFORTS = {
    "opencode__deepseek-v4.1-flash-free": ("low", "high", "max"),
    "opencode__nemotron-3.5-super-vl-free": ("none", "minimal", "low", "medium", "high", "xhigh"),
    "opencode__mimo-v2.6-flash-free": (),
    "opencode__nemotron-3.5-lightning-free": (),
    "opencode__big-pickle": (),
}
# Full Hermes ladder, used only as the clamp ranking in the ACP client.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Effort variants come from OpenCode model.list/cache records first.
# ACP probing runs only for models the catalog left without variants,
# inside the same shared discovery deadline as the catalog read and
# the ACP connect (no second timeout, no model-count cap).
WORKSPACE = Path(__file__).resolve().parent / "workspace"


def opencode_command():
    """Resolve an operator-owned executable, never a model-supplied command."""
    return resolve_opencode()


def encode_model_id(model):
    """Hermes-facing id for a canonical OpenCode provider/model id."""
    if not isinstance(model, str) or not model:
        return model
    if "/" in model:
        provider, _, rest = model.partition("/")
        return provider + "__" + rest.replace("/", "~2F")
    return model


def decode_model_id(model):
    """Canonical OpenCode provider/model id for any accepted input form:
    encoded (provider__model), canonical (provider/model), or a bare free
    name from the old free-only plugin (deepseek-v4.1-flash-free, big-pickle).
    Returns None for anything else."""
    if not isinstance(model, str) or not model.strip():
        return None
    model = model.strip()
    if "/" in model:
        return model
    if "__" in model:
        return model.replace("__", "/", 1).replace("~2F", "/")
    if model.endswith("-free") or model == "big-pickle":
        return "opencode/" + model
    return None


def normalize_model_id(model):
    """Hermes-facing encoded id, or None if the input is not a model id."""
    canonical = decode_model_id(model)
    return encode_model_id(canonical) if canonical else None


def is_free_model_id(model):
    """Suffix-only free check (fallback when no cost record exists)."""
    canonical = decode_model_id(model)
    return bool(canonical) and canonical.startswith("opencode/") and (
        canonical.endswith("-free") or canonical == "opencode/big-pickle")


def _cost_input_verdict(cost):
    """True = declared zero input cost, False = some input cost > 0,
    None = unknown (empty/missing/non-numeric cost). Shapes: server
    Model.Info cost is a list of tier records; models.dev cache cost
    is one dict. An empty list is unknown, NOT free: OpenCode's own
    preferFree treats [] as free only inside an already-signed-out
    free-only list (core/src/model.ts), which aux selection cannot
    assume."""
    records = cost if isinstance(cost, list) else [cost] \
        if isinstance(cost, dict) else []
    seen = False
    for record in records:
        if not isinstance(record, dict):
            continue
        value = record.get("input")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value != value or value in (float("inf"), float("-inf")):
            continue
        seen = True
        if value > 0:
            return False
    return True if seen else None


def is_free_model(model, metadata=None):
    """Cost-based free detection for aux/default-vision selection
    ("never silently paid"): OpenCode's definition is provider
    ``opencode`` with no cost record charging input > 0
    (core/src/model.ts preferFree). When a cost record is present
    it decides -- including empty/unknown cost, which is NOT free
    and does not fall through to the suffix guess. The ``-free``
    suffix is only the fallback when no cost record exists at all."""
    canonical = decode_model_id(model)
    if not canonical or not canonical.startswith("opencode/"):
        return False
    if isinstance(metadata, dict) and "cost" in metadata:
        return _cost_input_verdict(metadata.get("cost")) is True
    return is_free_model_id(canonical)



def resolve_catalog(value=None, environ=None):
    """Canonical catalog: "compact" (default) or "full".  Same
    precedence as resolve_mode; invalid values raise ValueError."""
    import os
    explicit = value is not None
    raw = value
    if raw is None:
        env = environ if environ is not None else os.environ
        raw = env.get(CATALOG_ENV_VAR)
        if not (isinstance(raw, str) and raw.strip()) and environ is None:
            raw = _mode_from_profile_files(
                env, CATALOG_ENV_VAR, "catalog") or raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if explicit:
            raise ValueError(
                f"Invalid {CATALOG_ENV_VAR}={raw!r}: expected "
                "'compact' or 'full'")
        return DEFAULT_CATALOG
    catalog = str(raw).strip().lower()
    if catalog in ("compact", "full"):
        return catalog
    raise ValueError(
        f"Invalid {CATALOG_ENV_VAR}={raw!r}: expected 'compact' or 'full'")
