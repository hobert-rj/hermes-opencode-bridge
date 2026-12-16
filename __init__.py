"""OpenCode Bridge (ACP), using only Hermes's documented provider interface."""
import os
import shutil
import threading
import time

from providers import register_provider
from providers.base import OMIT_TEMPERATURE, ProviderProfile

from .catalog_cache import model_catalog, model_catalog_sources, modality_supported
from .constants import BASE_URL, LEGACY_BASE_URL, WORKSPACE, FALLBACK_CONTEXT_WINDOW, DEFAULT_MODEL, DISPLAY_NAME, FALLBACK_MODELS, MODEL_REASONING_EFFORTS, PROVIDER, VERSION, decode_model_id, encode_model_id, is_free_model_id, normalize_model_id as _normalize, opencode_command


# Live catalog cache, filled by fetch_models/discover_models reading the
# OpenCode CLI at runtime. setup_reasoning_efforts must be cache-only
# (Hermes calls it on picker/request paths), so it reads this cache and
# falls back to the constants snapshot before the first live probe.
_LIVE = {"models": None, "efforts": {}, "labels": {}, "contexts": {}, "modalities": {}, "at": 0.0, "command": None}
_LIVE_TTL = 600.0
_REFRESH_LOCK = threading.Lock()

# Capability seed: context/modalities read from the catalog records
# alone (`opencode api model.list` + CLI catalog cache), WITHOUT the
# ACP discovery session _refresh_live spawns. Hermes decides native
# vs describe image routing from profile.model_capabilities before
# any picker/fetch/probe runs in a cold CLI process, so a declaration
# that only _refresh_live populates arrives too late and every image
# detours through vision_analyze. Seeding is lazy (first capability
# access), TTL-cached, and negative-cached when the catalog is empty.
_SEED = {"at": 0.0, "command": None, "windows": {}, "modalities": {},
         "api_modalities": {}}
_SEED_LOCK = threading.Lock()
_SEEDING = threading.local()


def _seed_fresh():
    ttl = _LIVE_TTL if (_SEED["windows"] or _SEED["modalities"]) else 60.0
    return (_SEED["at"] > 0.0
            and _SEED.get("command") == opencode_command()
            and time.monotonic() - _SEED["at"] <= ttl)


def _apply_catalog_capabilities(encoded_models):
    """Declare context/vision/modalities for encoded model ids from
    the seeded catalog. Unknown (absent from catalog records) OMITS
    supports_vision instead of declaring False."""
    if not _SEED["windows"] and not _SEED["modalities"]:
        return  # catalog unreachable: keep any previous declaration
    owner = globals().get("profile")
    for encoded in encoded_models:
        if not encoded:
            continue
        canonical = decode_model_id(encoded)
        if not canonical:
            continue
        declared = _SEED["modalities"].get(canonical)
        if declared:
            _LIVE["modalities"][encoded] = declared
        window = _SEED["windows"].get(canonical)
        if window:
            _LIVE["contexts"][encoded] = window
        if owner is None:
            continue
        # dict.get, not .get: seeding must not re-enter itself.
        capabilities = dict(dict.get(owner.model_capabilities, encoded)
                            or {})
        if window:
            capabilities["context_window"] = window
        vision = modality_supported((declared or {}).get("input"), "image")
        if vision is None:
            capabilities.pop("supports_vision", None)
            capabilities.pop("input_modalities", None)
            capabilities.pop("output_modalities", None)
        else:
            capabilities["supports_vision"] = vision
            capabilities["input_modalities"] = list(
                declared.get("input") or [])
            capabilities["output_modalities"] = list(
                declared.get("output") or [])
        dict.__setitem__(owner.model_capabilities, encoded, capabilities)


def _ensure_capability_seed(model=None, timeout=10.0):
    """Seed catalog capabilities once per TTL; apply to `model`
    (any accepted id form) plus the fallback snapshot. Never raises:
    an unreachable catalog leaves capabilities unknown, exactly the
    pre-seed behaviour. No ACP session, no prompt, no quota."""
    if getattr(_SEEDING, "active", False):
        return
    encoded = _normalize(model) if model else None
    if _seed_fresh():
        _apply_catalog_capabilities([encoded, *FALLBACK_MODELS])
        return
    with _SEED_LOCK:
        if _seed_fresh():
            _apply_catalog_capabilities([encoded, *FALLBACK_MODELS])
            return
        _SEEDING.active = True
        try:
            windows, modalities, api_modalities = model_catalog_sources(
                opencode_command(), str(WORKSPACE), timeout=timeout)
        except Exception:
            windows, modalities, api_modalities = {}, {}, {}
        finally:
            _SEEDING.active = False
        _SEED.update(at=time.monotonic(), command=opencode_command(),
                     windows=windows, modalities=modalities,
                     api_modalities=api_modalities)
        _apply_catalog_capabilities([encoded, *FALLBACK_MODELS])


class _LiveCapabilities(dict):
    """model_capabilities that seeds itself on exact-model access.

    Hermes' one plugin seam for per-model capability is reading this
    dict (`agent.models_dev._provider_model_capabilities` does
    ``profile.model_capabilities.get(model, {})``); there is no
    callback hook before image routing. Seeding on `.get` is what
    makes the live declaration exist in a cold process. Iteration
    does not seed (picker/badge scans must not spawn the catalog
    read per row; the first exact get already seeded)."""

    def get(self, key, default=None):
        _ensure_capability_seed(key)
        encoded = _normalize(key) or key
        return dict.get(self, encoded, dict.get(self, key, default))


def _reasoning_efforts(model):
    """Levels Desktop / `hermes model` offer for a model: the live
    variants read from OpenCode when known, else the fallback snapshot.
    () means no effort control, so no picker."""
    encoded = _normalize(model)
    if encoded in _LIVE["efforts"]:
        return _LIVE["efforts"][encoded]
    return MODEL_REASONING_EFFORTS.get(encoded, ())


class OpenCodeBridgeProfile(ProviderProfile):
    def create_client(self, **client_kwargs):
        from .acp_client import OpenCodeBridgeClient

        if not client_kwargs.get("command") and not client_kwargs.get("acp_command"):
            client_kwargs["command"] = opencode_command()
        if not client_kwargs.get("args") and not client_kwargs.get("acp_args"):
            client_kwargs["args"] = ["acp"]
        return OpenCodeBridgeClient(**client_kwargs)

    def _refresh_live(self, timeout=30.0, force=False):
        """Read models + effort variants from the OpenCode CLI now.
        Cached for _LIVE_TTL: every refresh spawns a discovery ACP
        session (visible in OpenCode GUI until deleted on close), so
        picker/probe/fetch must not respawn it per call."""
        # Cache empty results too (short negative TTL): an unreachable
        # CLI otherwise respawns a discovery session on every picker
        # call. Command is part of the key: a changed override must
        # not serve the previous binary's catalog.
        ttl = _LIVE_TTL if _LIVE["models"] else 60.0
        fresh = (_LIVE["models"] is not None
                 and _LIVE.get("command") == opencode_command()
                 and time.monotonic() - _LIVE["at"] <= ttl)
        if not force and fresh:
            return _LIVE["models"]
        with _REFRESH_LOCK:
            ttl = _LIVE_TTL if _LIVE["models"] else 60.0
            if not force and _LIVE["models"] is not None and _LIVE.get("command") == opencode_command() and time.monotonic() - _LIVE["at"] <= ttl:
                return _LIVE["models"]
            return self._refresh_live_locked(timeout)

    def _refresh_live_locked(self, timeout=30.0):
        client = self.create_client()
        try:
            models, efforts, labels = client.list_models_with_efforts(timeout_seconds=timeout)
        finally:
            client.close()
        if not models:
            _LIVE.update(models=[], efforts={}, labels={}, contexts={},
                         modalities={}, at=time.monotonic(),
                         command=opencode_command())
        if models:
            from .constants import decode_model_id
            # Context windows AND input/output modalities sync from
            # the same live catalog records (free/paid variants
            # differ per model; nothing hardcoded).
            windows, all_modalities = model_catalog(
                opencode_command(), str(WORKSPACE), timeout=timeout)
            contexts = {m: windows[decode_model_id(m)] for m in models
                        if decode_model_id(m) in windows}
            modalities = {m: all_modalities[decode_model_id(m)]
                          for m in models
                          if decode_model_id(m) in all_modalities}
            _LIVE.update(models=models, efforts=efforts, labels=labels,
                         contexts=contexts, modalities=modalities,
                         at=time.monotonic(), command=opencode_command())
            # The refresh just read the same catalog records; mark
            # the capability seed fresh so the .get calls below (and
            # image routing after) do not re-read it.
            _SEED.update(
                at=time.monotonic(), command=opencode_command(),
                windows=windows, modalities=all_modalities,
                api_modalities={decode_model_id(m): all_modalities[
                    decode_model_id(m)] for m in models
                    if decode_model_id(m) in all_modalities})
            # Keep Hermes' capability catalog truthful: context window
            # from OpenCode's server API / catalog cache (free/paid
            # variants differ), conservative fallback only when unknown;
            # reasoning only where effort variants exist; vision
            # only where the live catalog declares image input.
            for model in models:
                # Unprobed models (probe cap) are absent from efforts:
                # keep fallback/previous declaration instead of
                # overwriting reasoning=False / fallback context.
                previous = self.model_capabilities.get(model) or {}
                declared = (efforts[model] if model in efforts
                            else MODEL_REASONING_EFFORTS.get(model)
                            or tuple(previous.get("reasoning_efforts") or ()))
                capabilities = {
                    "context_window": contexts.get(model) or previous.get("context_window") or FALLBACK_CONTEXT_WINDOW,
                    "supports_tools": True,
                    "supports_reasoning": bool(declared),
                    "reasoning_efforts": list(declared),
                }
                # Per-model vision truthfully from live modalities.
                # Unknown (model absent from catalog records) OMITS
                # the key: declaring False would actively strip
                # image routing in Hermes' catalog merge, while
                # omitting leaves its unknown-handling in charge.
                # A stale previous declaration is dropped the same
                # way when the catalog stops declaring the model.
                declared_input = (modalities.get(model) or {}).get("input")
                vision = modality_supported(declared_input, "image")
                if vision is not None:
                    capabilities["supports_vision"] = vision
                if modalities.get(model):
                    capabilities["input_modalities"] = list(
                        modalities[model].get("input") or [])
                    capabilities["output_modalities"] = list(
                        modalities[model].get("output") or [])
                self.model_capabilities[model] = capabilities
        return models

    def fetch_models(self, *, api_key=None, base_url=None, timeout=15.0):
        try:
            return self._refresh_live(timeout=timeout) or None
        except (OSError, RuntimeError, TimeoutError, ValueError):
            return None

    def discover_models(self, **kwargs):
        """Picker rows from the live OpenCode catalog (cached 10 minutes),
        falling back to the snapshot so Desktop can still offer and save
        this provider as an agent default when the CLI is unreachable from
        the backend. Inference re-checks live availability before prompts."""
        models = _LIVE["models"]
        if not models or time.monotonic() - _LIVE["at"] > _LIVE_TTL:
            try:
                models = self._refresh_live()
            except (OSError, RuntimeError, TimeoutError, ValueError):
                models = None
        rows = []
        for model in (models or FALLBACK_MODELS):
            efforts = _reasoning_efforts(model)
            note = ("free via OpenCode CLI" if is_free_model_id(model)
                    else "via OpenCode CLI; billed to your OpenCode/provider account")
            if efforts:
                note += "; thinking: " + "/".join(efforts)
            row_capabilities = {"reasoning": bool(efforts),
                                "reasoning_efforts": list(efforts)}
            model_modalities = _LIVE["modalities"].get(model) or {}
            vision = modality_supported(
                model_modalities.get("input"), "image")
            if vision is not None:
                row_capabilities["vision"] = vision
                row_capabilities["supports_vision"] = vision
            if model_modalities:
                row_capabilities["input_modalities"] = list(
                    model_modalities.get("input") or [])
                row_capabilities["output_modalities"] = list(
                    model_modalities.get("output") or [])
                extra = [m for m in model_modalities.get("input") or []
                         if m != "text"]
                if extra:
                    note += "; input: " + "/".join(extra)
            rows.append({"id": model,
                         "label": _LIVE["labels"].get(model) or model,
                         "note": note,
                         "reasoning_efforts": list(efforts),
                         "capabilities": row_capabilities})
        return rows

    def setup_status(self, **kwargs):
        """Login gate for `hermes model` / Desktop: the CLI binary resolving
        is the evidence (OpenCode owns its login; run `opencode auth login`
        for paid models). Never spawns the CLI, so it cannot hang a picker."""
        command = opencode_command()
        available = bool(shutil.which(command)) or (
            os.path.isabs(command) and os.access(command, os.X_OK))
        return {
            "available": available,
            "logged_in": available,
            "plan": "your OpenCode CLI account" if available else "",
            "detail": ("OpenCode CLI found; its models run inside it."
                       if available else
                       "OpenCode CLI not found. Install it, or set "
                       "HERMES_OPENCODE_ACP_COMMAND to its full path."),
            "login_command": [command, "auth", "login"],
        }

    def missing_command_hint(self):
        return ("Install the OpenCode CLI, or set HERMES_OPENCODE_ACP_COMMAND "
                "to its full path in the Hermes backend environment and "
                "restart the backend (Desktop backends start with a bare PATH, "
                "so a terminal-only PATH entry is not enough).")

    def supported_reasoning_efforts(self, model):
        return _reasoning_efforts(model)

    def build_api_kwargs_extras(self, *, reasoning_config=None, **context):
        """Forward Hermes' thinking level to the ACP client as a top-level
        `reasoning_effort`; the client maps it onto OpenCode's `effort`
        config option. Unset stays unset (OpenCode's default applies)."""
        extras = {}
        # Main-conversation identity for ACP session reuse. Aux calls do
        # not pass these (auxiliary_client omits them), so aux/stateless
        # work never joins a pooled main session.
        if context.get("session_id"):
            extras["hermes_session_id"] = str(context["session_id"])
        if context.get("cache_scope_id"):
            extras["hermes_cache_scope_id"] = str(context["cache_scope_id"])
        if isinstance(reasoning_config, dict):
            if reasoning_config.get("enabled") is False:
                extras["reasoning_effort"] = "none"
                return {}, extras
            effort = str(reasoning_config.get("effort") or "").strip().lower()
            if effort:
                extras["reasoning_effort"] = effort
        return {}, extras

    def default_vision_model(self):
        """Known image-capable FREE model from the live catalog, or
        None. Never silently paid; unknown modalities never count
        as vision-capable. Seeds from catalog records first: aux
        vision resolution runs in cold processes where no picker
        refresh has populated _LIVE yet. Candidates come from the
        server API list when it answered (models actually offered);
        the cache-filled merged catalog is only the fallback."""
        _ensure_capability_seed()
        models = _LIVE["models"] or []
        candidates = [m for m in models if is_free_model_id(m)
                      and modality_supported(
                          (_LIVE["modalities"].get(m) or {}).get("input"),
                          "image") is True]
        if not candidates:
            source = _SEED["api_modalities"] or _SEED["modalities"]
            candidates = [encode_model_id(canonical)
                          for canonical, declared in source.items()
                          if is_free_model_id(canonical)
                          and modality_supported(
                              declared.get("input"), "image") is True]
        if DEFAULT_MODEL in candidates:
            return DEFAULT_MODEL
        return candidates[0] if candidates else None

    def resolve_aux_model(self, *, vision=False):
        """Live cheap model for auxiliary tasks. Vision aux uses a
        known image-capable free model (live modalities); when none
        is known it returns "" so Hermes' aggregator fallback stays
        in charge instead of a blind text model 404ing."""
        if vision:
            return self.default_vision_model() or ""
        models = _LIVE["models"] or FALLBACK_MODELS
        if DEFAULT_MODEL in models:
            return DEFAULT_MODEL
        # Never silently put auxiliary tasks on a paid model.
        return next((m for m in models if is_free_model_id(m)), "")

    def normalize_model_id(self, model, *, api_key=""):
        """Hermes-facing encoded id ('opencode__deepseek-v4.1-flash-free');
        canonical slash form and old bare free names are also accepted."""
        return _normalize(model)

    def probe_models(self, *, base_url, api_key=None, timeout=5.0):
        # Accept the current process:// marker and the legacy acp://
        # marker from saved defaults; canonicalize the resolved base
        # URL to process:// so a legacy install migrates onto the
        # streaming-capable marker instead of staying hard-blocked.
        if not (base_url or "").startswith(("process://", "acp://")):
            return None
        try:
            models = self._refresh_live(timeout=timeout)
        except (OSError, RuntimeError, TimeoutError, ValueError):
            return None, BASE_URL, BASE_URL
        return models or None, BASE_URL, BASE_URL

    def invalidate_catalog_cache(self):
        _LIVE.update(models=None, efforts={}, labels={}, contexts={}, modalities={}, at=0.0, command=None)
        _SEED.update(at=0.0, command=None, windows={}, modalities={},
                     api_modalities={})
        for capabilities in dict.values(self.model_capabilities):
            if isinstance(capabilities, dict):
                capabilities.pop("supports_vision", None)
                capabilities.pop("input_modalities", None)
                capabilities.pop("output_modalities", None)

    def external_auth_evidence(self):
        status = self.setup_status()
        return (bool(status["available"]),
                "OpenCode CLI found" if status["available"] else None)

    def missing_credentials_hint(self):
        return ("No API key is used by Hermes: install the OpenCode CLI, "
                "run `opencode auth login` if you use paid models (or set "
                "HERMES_OPENCODE_ACP_COMMAND to its full path), and restart "
                "the Hermes backend.")

    def get_model_context_length(self, model):
        encoded = _normalize(model)
        if not encoded:
            return None
        _ensure_capability_seed(encoded)
        return _LIVE["contexts"].get(encoded, FALLBACK_CONTEXT_WINDOW)


profile = OpenCodeBridgeProfile(
    name=PROVIDER,
    display_name=DISPLAY_NAME,
    description=f"Real OpenCode CLI bridge, Hermes-owned tools, all CLI models free+paid (bridge {VERSION})",
    auth_type="external_process",
    api_mode="chat_completions",
    base_url=BASE_URL,
    process_command=opencode_command(),
    process_args=("acp",),
    process_command_env_vars=("HERMES_OPENCODE_ACP_COMMAND",),
    supports_health_check=False,
    # Provider-wide supports_vision declares tool-result images, NOT
    # user attachments (Hermes image routing deliberately ignores it
    # and reads per-model model_capabilities). The parked companion
    # executor returns text only, so tool-result pixels cannot enter
    # a running prompt: both stay False, vision_analyze aux-routes,
    # and user attachments go native per-model where declared.
    supports_vision=False,
    supports_vision_tool_messages=False,
    fixed_temperature=OMIT_TEMPERATURE,
    signup_url="https://opencode.ai",
    fallback_models=FALLBACK_MODELS,
    default_aux_model=DEFAULT_MODEL,
    # supports_vision omitted until live modalities sync: unknown
    # must not be declared False (that strips Hermes image routing).
    model_capabilities={model: {
        "context_window": FALLBACK_CONTEXT_WINDOW,
        "supports_tools": True,
        # True only where OpenCode advertises effort variants; upstream said
        # False for all, which hid the thinking picker entirely.
        "supports_reasoning": bool(MODEL_REASONING_EFFORTS.get(model)),
        "reasoning_efforts": list(MODEL_REASONING_EFFORTS.get(model) or ()),
    } for model in FALLBACK_MODELS},
)
# Lazy-seeding capability dict: first exact-model access reads the
# catalog records so supports_vision exists before Hermes routes an
# image in a cold process (see _LiveCapabilities).
profile.model_capabilities = _LiveCapabilities(profile.model_capabilities)
# Fields newer Hermes added after this plugin's first release. Assigned
# after construction so the same plugin still imports on Hermes versions
# whose ProviderProfile does not declare them yet.
profile.setup_reasoning_efforts = _reasoning_efforts
profile.static_models = FALLBACK_MODELS
profile.strict_client = True
profile.login_args = ("auth", "login")
# Client implements the stream=True chunk contract (live reasoning,
# companion-mode live content, heartbeat, terminal finish chunk).
# The process:// base URL plus external_process auth is Hermes'
# intended external-process streaming marker, so main turns stream;
# legacy acp:// saved defaults stay blocked until re-probed/resaved
# onto process:// (probe_models canonicalizes).
# Structured-output response formats are not honoured by the text
# transport, so auxiliary calls should omit them up front.
profile.supports_streaming = True
# Relay-aware catalog: Hermes must keep serving this provider's live
# catalog (picker/default-save) for the process:// external-process
# relay instead of treating the unknown scheme as uncatalogued.
# Assigned after construction like the other newer fields so older
# Hermes ProviderProfile versions still import the plugin.
profile.relay_aware_catalog = True
profile.unsupported_response_formats = ("json_schema", "json_object")
def _picker_catalog(force_refresh=False):
    try:
        rows = profile._refresh_live(force=force_refresh)
    except Exception:
        return None
    return rows or None
profile.picker_catalog = _picker_catalog
profile.account_status = lambda: {
    "logged_in": profile.setup_status()["available"],
    "source": "OpenCode CLI",
    "source_label": profile.setup_status()["detail"],
}
def _classify_api_error(error, *, status_code=None, error_code=None,
                        message="", body=None, model=None):
    """OpenCode free-tier limit is a rate limit, not an auth failure."""
    text = f"{error_code or ''} {message or ''} {error}".lower()
    if status_code == 429 or any(marker in text for marker in ("free-limit", "free usage limit", "rate limit", "rate_limit", "too many requests", "429", "quota exceeded")):
        return {"reason": "rate_limit", "category": "rate_limit", "retryable": True,
                "message": "OpenCode free usage limit reached; wait or switch models."}
    return None
profile.classify_api_error = _classify_api_error
register_provider(profile)

# Back-compat alias (pre-rename name).
OpenCodeFreeProfile = OpenCodeBridgeProfile
