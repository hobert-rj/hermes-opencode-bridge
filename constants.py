"""Non-secret release settings; no discovery, network, or filesystem writes."""
from pathlib import Path

from .launcher import resolve_opencode

VERSION = "0.3.0"
PROVIDER = "opencode-bridge"
DISPLAY_NAME = "OpenCode Bridge (ACP)"
BASE_URL = "acp://opencode-bridge"
# Hardcoded mode switch (for now): True = companion plugin removes
# native OpenCode tools and registers Hermes tools natively in pooled
# conversations; False = previous ACP envelope protocol everywhere.
# The envelope path is retained either way for aux/stateless/recovery
# turns and as the flag-off pooled protocol.  ACP transport and the
# acp:// base URL are unchanged in both modes.
COMPANION_MODE = True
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
