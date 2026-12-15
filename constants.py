"""Non-secret release settings; no discovery, network, or filesystem writes."""
from pathlib import Path

from .launcher import resolve_opencode

VERSION = "0.4.0"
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
# for aux/stateless/recovery turns. Configure in the Hermes backend
# environment (restart gateway after changing):
#   HERMES_OPENCODE_BRIDGE_MODE=companion   # default
#   HERMES_OPENCODE_BRIDGE_MODE=acp
MODE_ENV_VAR = "HERMES_OPENCODE_BRIDGE_MODE"
DEFAULT_MODE = "companion"


def resolve_mode(value=None, environ=None):
    """Canonical mode name: "companion" (default) or "acp".
    Explicit value wins, else MODE_ENV_VAR from environ/os.environ.
    An unset/empty environment value means the default; an explicit
    empty value is invalid (a caller passing "" meant something and
    silently guessing a tool protocol would reintroduce native-tool
    confusion or envelope malformation).  Boolean spellings are
    symmetric: 1/true/on/yes select companion, 0/false/off/no
    select acp.  Other invalid values raise ValueError."""
    import os
    explicit = value is not None
    raw = value
    if raw is None:
        raw = (environ if environ is not None else os.environ).get(MODE_ENV_VAR)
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
# Effort probing selects a model in turn (no prompt). Measured ~10-50 ms
# per model on OpenCode 2.5.1, but an authenticated account can list
# hundreds of models, so probing is capped and time-boxed; unprobed models
# are still listed and usable, they just show no thinking picker until a
# later refresh probes them. opencode/* models are probed first.
MAX_EFFORT_PROBES = 80
EFFORT_PROBE_BUDGET_SECONDS = 20.0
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
    """True for OpenCode's own free models, in any accepted id form."""
    canonical = decode_model_id(model)
    return bool(canonical) and canonical.startswith("opencode/") and (
        canonical.endswith("-free") or canonical == "opencode/big-pickle")

# Conservative bound used ONLY when the OpenCode CLI cache has no limit
# for a model; never presented as the model's real window.
FALLBACK_CONTEXT_WINDOW = 131072
