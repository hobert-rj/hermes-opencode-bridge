"""OpenCode Bridge (ACP), using only Hermes's documented provider interface."""
import os
import shutil
import threading
import time

from providers import register_provider
from providers.base import OMIT_TEMPERATURE, ProviderProfile

from .catalog_cache import cache_metadata, model_metadata_sources, modality_supported
from .constants import BASE_URL, LEGACY_BASE_URL, WORKSPACE, DEFAULT_MODEL, DISPLAY_NAME, FALLBACK_MODELS, MODEL_REASONING_EFFORTS, PROVIDER, VERSION, decode_model_id, encode_model_id, is_free_model, normalize_model_id as _normalize, opencode_command, streaming_blockers


# Live catalog cache, filled by fetch_models/discover_models reading the
# OpenCode CLI at runtime. setup_reasoning_efforts must be cache-only
# (Hermes calls it on picker/request paths), so it reads this cache and
# falls back to the constants snapshot before the first live probe.
_LIVE = {"models": None, "efforts": {}, "labels": {}, "contexts": {}, "modalities": {}, "metadata": {}, "at": 0.0, "command": None}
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
         "api_modalities": {}, "metadata": {}, "api_metadata": {},
         "source": None, "api_attempted": False}
_SEED_LOCK = threading.Lock()
_SEEDING = threading.local()


def _seed_fresh():
    ttl = _LIVE_TTL if (_SEED["windows"] or _SEED["modalities"]) else 60.0
    return (_SEED["at"] > 0.0
            and _SEED.get("command") == opencode_command()
            and time.monotonic() - _SEED["at"] <= ttl)


def _apply_catalog_capabilities(encoded_models):
    """Declare context/vision/tools/family for encoded model ids
    from the seeded catalog. Unknown (absent from catalog records)
    OMITS the key instead of declaring False, and stale declarations
    for a model that disappeared from the catalog are popped.

    Only Hermes' canonical model_capabilities schema is emitted
    (context_window, supports_tools, supports_vision,
    supports_reasoning, model_family -- agent/models_dev.py
    _override_to_catalog_shape): max_output_tokens/input_modalities/
    output_modalities/reasoning_efforts in this dict are NOT
    consumed by Hermes, so emitting them only created false sync
    claims. Those fields stay in picker rows/internal metadata."""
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
        metadata = _SEED["metadata"].get(canonical) or {}
        window = _SEED["windows"].get(canonical)
        if declared:
            _LIVE["modalities"][encoded] = declared
        else:
            _LIVE["modalities"].pop(encoded, None)
        if metadata:
            _LIVE["metadata"][encoded] = metadata
        else:
            _LIVE["metadata"].pop(encoded, None)
        if window:
            _LIVE["contexts"][encoded] = window
        else:
            _LIVE["contexts"].pop(encoded, None)
        if owner is None:
            continue
        # dict.get, not .get: seeding must not re-enter itself.
        capabilities = dict(dict.get(owner.model_capabilities, encoded)
                            or {})
        # Drop dead/legacy keys a previous version emitted.
        for dead in ("max_output_tokens", "input_modalities",
                     "output_modalities", "reasoning_efforts"):
            capabilities.pop(dead, None)
        if window:
            capabilities["context_window"] = window
        else:
            capabilities.pop("context_window", None)
        if isinstance(metadata.get("supports_tools"), bool):
            capabilities["supports_tools"] = metadata["supports_tools"]
        else:
            capabilities.pop("supports_tools", None)
        if metadata.get("model_family"):
            capabilities["model_family"] = metadata["model_family"]
        else:
            capabilities.pop("model_family", None)
        vision = modality_supported((declared or {}).get("input"), "image")
        if vision is None:
            capabilities.pop("supports_vision", None)
        else:
            capabilities["supports_vision"] = vision
        dict.__setitem__(owner.model_capabilities, encoded, capabilities)


def _seed_settles(encoded):
    """True when the current seed declares INPUT modalities for the
    routed model. A seed that merely has some other model's
    modalities (or this model's output-only record) does not settle
    image routing for it."""
    if not encoded:
        return bool(_SEED["modalities"])
    canonical = decode_model_id(encoded)
    return bool(canonical
                and (_SEED["modalities"].get(canonical) or {}).get("input"))


def _ensure_capability_seed(model=None, timeout=10.0, prefer_api=False):
    """Seed catalog capabilities once per TTL; apply to `model`
    (any accepted id form) plus the fallback snapshot. Never raises.

    Cache-first for a specific routed model: the local catalog DB
    settles it only when that model's INPUT modalities are present;
    otherwise the server API is asked. A fresh seed whose source
    already asked the API is not re-asked for a model it lacks
    (negative cache), but a cache-only seed that cannot settle the
    routed model re-seeds through the API instead of serving stale
    unknown. Aux-vision (no specific model, prefer_api=True) prefers
    the API list -- models actually offered -- with cache fallback.
    A cache seed never wipes previously read api_* records."""
    if getattr(_SEEDING, "active", False):
        return
    encoded = _normalize(model) if model else None
    def fresh_enough():
        if not _seed_fresh():
            return False
        if prefer_api and not _SEED.get("api_attempted"):
            return False  # aux-vision wants the offered-models list
        if encoded and not _seed_settles(encoded) \
                and not _SEED.get("api_attempted"):
            return False  # routed model absent: ask the API
        return True
    if fresh_enough():
        _apply_catalog_capabilities([encoded, *FALLBACK_MODELS])
        return
    with _SEED_LOCK:
        if fresh_enough():
            _apply_catalog_capabilities([encoded, *FALLBACK_MODELS])
            return
        _SEEDING.active = True
        source = "none"
        api_attempted = False
        # Preserve api_* across a cache seed (same command only).
        keep_api = (_SEED.get("command") == opencode_command())
        prev_api_modalities = _SEED["api_modalities"] if keep_api else {}
        prev_api_metadata = _SEED["api_metadata"] if keep_api else {}
        try:
            metadata = cache_metadata()
            windows = {k: v["context_window"] for k, v in metadata.items()
                       if v.get("context_window")}
            modalities = {k: v["modalities"] for k, v in metadata.items()
                          if v.get("modalities")}
            api_modalities = prev_api_modalities
            api_metadata = prev_api_metadata
            canonical = decode_model_id(encoded) if encoded else None
            cache_settles = bool(
                modalities and canonical
                and (modalities.get(canonical) or {}).get("input"))
            if cache_settles and not prefer_api:
                source = "cache"
            elif not prefer_api and canonical is None and modalities:
                source = "cache"
            else:
                api_attempted = True
                metadata, api_metadata = model_metadata_sources(
                    opencode_command(), str(WORKSPACE), timeout=timeout)
                windows = {k: v["context_window"]
                           for k, v in metadata.items()
                           if v.get("context_window")}
                modalities = {k: v["modalities"]
                              for k, v in metadata.items()
                              if v.get("modalities")}
                api_modalities = {k: v["modalities"]
                                  for k, v in api_metadata.items()
                                  if v.get("modalities")}
                source = "api" if api_metadata else (
                    "cache" if modalities else "none")
                if source == "cache":
                    # API answered nothing: keep prior api_* records
                    # rather than wiping them with empties.
                    api_modalities = prev_api_modalities or api_modalities
                    api_metadata = prev_api_metadata or api_metadata
        except Exception:
            windows, modalities = {}, {}
            metadata = {}
            api_modalities, api_metadata = prev_api_modalities, prev_api_metadata
        finally:
            _SEEDING.active = False
        try:
            import logging
            logging.getLogger("opencode_bridge").info(
                "opencode-bridge seed source=%s models=%d model=%s "
                "vision=%s", source, len(modalities), encoded,
                modality_supported(
                    (modalities.get(decode_model_id(encoded) or "")
                     or {}).get("input"), "image") if encoded else None)
        except Exception:
            pass
        _SEED.update(at=time.monotonic(), command=opencode_command(),
                     windows=windows, modalities=modalities,
                     api_modalities=api_modalities,
                     metadata=metadata, api_metadata=api_metadata,
                     source=source, api_attempted=api_attempted)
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


def _setup_reasoning_efforts(model):
    """Setup picker levels: probed/catalog tuple, or () -- NEVER
    None. Hermes treats setup None as the generic ladder (incl.
    ultra, providers/base.py setup_reasoning_efforts), offering
    levels the model may not have; () offers no control until a
    probe/catalog read settles real variants."""
    return _supported_reasoning_efforts(model) or ()


def _supported_reasoning_efforts(model):
    """Hermes tri-state: tuple = probed variants (empty = probed, no
    effort control), None = unknown/unprobed. Returning () for
    unknown would falsely declare the model accepts no reasoning
    parameters at all."""
    encoded = _normalize(model)
    if encoded in _LIVE["efforts"]:
        return _LIVE["efforts"][encoded]
    if encoded in MODEL_REASONING_EFFORTS:
        return MODEL_REASONING_EFFORTS[encoded]
    return None


def _metadata_for(model):
    """Best known catalog metadata for a model (live refresh first,
    then seed API/cache records): free detection must see a cost
    record wherever it was read, not fall back to the suffix just
    because _LIVE has no entry yet."""
    encoded = _normalize(model)
    if encoded and _LIVE["metadata"].get(encoded):
        return _LIVE["metadata"][encoded]
    canonical = decode_model_id(model) if model else None
    if canonical:
        return (_SEED["api_metadata"].get(canonical)
                or _SEED["metadata"].get(canonical))
    return None


_STREAMING_BLOCKERS_WARNED = set()


def _warn_streaming_blockers():
    """Log Hermes config that forces buffered rendering, once each.

    Hermes decides stream vs buffered before calling the client
    (model.streaming seed + acp:// hard block in _should_stream), so
    a bridge that only declares supports_streaming renders final
    text only and looks broken. Naming the likely keys in the log and
    setup detail is the fix the plugin can make without rewriting
    user config."""
    try:
        blockers = streaming_blockers()
    except Exception:
        return ()
    fresh = [b for b in blockers if b not in _STREAMING_BLOCKERS_WARNED]
    if fresh:
        _STREAMING_BLOCKERS_WARNED.update(fresh)
        import logging
        logging.getLogger("opencode_bridge").warning(
            "opencode-bridge streaming blocked by Hermes config: %s",
            "; ".join(fresh))
    return blockers


class OpenCodeBridgeProfile(ProviderProfile):
    def create_client(self, **client_kwargs):
        from .acp_client import OpenCodeBridgeClient

        _warn_streaming_blockers()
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
        # ONE shared deadline: catalog read first, then ACP connect
        # + probing only models the catalog left without variants.
        # Previously probing spent the full timeout and catalog
        # metadata then spent it again (~60s discovery), and the
        # catalog overwrote probed variants incl. with ().
        deadline = time.monotonic() + max(0.1, float(timeout))
        def remaining():
            return max(0.01, deadline - time.monotonic())
        all_metadata, api_metadata = model_metadata_sources(
            opencode_command(), str(WORKSPACE), timeout=remaining())
        catalog_efforts = {
            encode_model_id(canonical): tuple(record["reasoning_efforts"])
            for canonical, record in all_metadata.items()
            if record.get("reasoning_efforts")}
        client = self.create_client()
        try:
            models, efforts, labels = client.list_models_with_efforts(
                timeout_seconds=remaining(),
                known_efforts=catalog_efforts)
        finally:
            client.close()
        if not models:
            _LIVE.update(models=[], efforts={}, labels={}, contexts={},
                         modalities={}, metadata={}, at=time.monotonic(),
                         command=opencode_command())
        if models:
            windows = {k: v["context_window"]
                       for k, v in all_metadata.items()
                       if v.get("context_window")}
            all_modalities = {k: v["modalities"]
                              for k, v in all_metadata.items()
                              if v.get("modalities")}
            contexts = {m: windows[decode_model_id(m)] for m in models
                        if decode_model_id(m) in windows}
            modalities = {m: all_modalities[decode_model_id(m)]
                          for m in models
                          if decode_model_id(m) in all_modalities}
            metadata = {m: all_metadata[decode_model_id(m)]
                        for m in models
                        if decode_model_id(m) in all_metadata}
            # Catalog fills only unprobed models; a probed tuple
            # (incl. probed ()) is never overwritten by catalog.
            for model in models:
                if model not in efforts and catalog_efforts.get(model):
                    efforts[model] = catalog_efforts[model]
            _LIVE.update(models=models, efforts=efforts, labels=labels,
                         contexts=contexts, modalities=modalities,
                         metadata=metadata,
                         at=time.monotonic(), command=opencode_command())
            _SEED.update(
                at=time.monotonic(), command=opencode_command(),
                windows=windows, modalities=all_modalities,
                api_modalities={k: v["modalities"]
                                for k, v in api_metadata.items()
                                if v.get("modalities")},
                metadata=all_metadata, api_metadata=api_metadata,
                source="api" if api_metadata else "cache",
                api_attempted=True)
            for model in models:
                previous = dict.get(self.model_capabilities, model) or {}
                declared = (efforts[model] if model in efforts
                            else MODEL_REASONING_EFFORTS.get(model)
                            or ())
                # Canonical schema only (see
                # _apply_catalog_capabilities); unknown omitted.
                capabilities = {}
                if contexts.get(model):
                    capabilities["context_window"] = contexts[model]
                elif previous.get("context_window"):
                    capabilities["context_window"] = previous["context_window"]
                model_metadata = metadata.get(model) or {}
                if isinstance(model_metadata.get("supports_tools"), bool):
                    capabilities["supports_tools"] = \
                        model_metadata["supports_tools"]
                if model_metadata.get("model_family"):
                    capabilities["model_family"] = \
                        model_metadata["model_family"]
                if declared:
                    capabilities["supports_reasoning"] = True
                declared_input = (modalities.get(model) or {}).get("input")
                vision = modality_supported(declared_input, "image")
                if vision is not None:
                    capabilities["supports_vision"] = vision
                dict.__setitem__(self.model_capabilities, model,
                                 capabilities)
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
            note = ("free via OpenCode CLI"
                    if is_free_model(model, _metadata_for(model))
                    else "via OpenCode CLI; billed to your OpenCode/provider account")
            if efforts:
                note += "; thinking: " + "/".join(efforts)
            row_capabilities = {"reasoning_efforts": list(efforts)}
            if _supported_reasoning_efforts(model) is not None:
                row_capabilities["reasoning"] = bool(efforts)
            model_modalities = _LIVE["modalities"].get(model) or {}
            vision = modality_supported(
                model_modalities.get("input"), "image")
            if vision is not None:
                row_capabilities["vision"] = vision
                row_capabilities["supports_vision"] = vision
            model_metadata = _LIVE["metadata"].get(model) or {}
            if isinstance(model_metadata.get("supports_tools"), bool):
                row_capabilities["tools"] = model_metadata["supports_tools"]
                row_capabilities["supports_tools"] = \
                    model_metadata["supports_tools"]
            if model_metadata.get("max_output_tokens"):
                row_capabilities["max_output_tokens"] = \
                    model_metadata["max_output_tokens"]
            if model_metadata.get("model_family"):
                row_capabilities["model_family"] = \
                    model_metadata["model_family"]
            if isinstance(model_metadata.get("supports_temperature"),
                          bool):
                row_capabilities["supports_temperature"] = \
                    model_metadata["supports_temperature"]
            if model_modalities:
                if model_modalities.get("input"):
                    row_capabilities["input_modalities"] = list(
                        model_modalities["input"])
                if model_modalities.get("output"):
                    row_capabilities["output_modalities"] = list(
                        model_modalities["output"])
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
        detail = ("OpenCode CLI found; its models run inside it."
                  if available else
                  "OpenCode CLI not found. Install it, or set "
                  "HERMES_OPENCODE_ACP_COMMAND to its full path.")
        blockers = _warn_streaming_blockers()
        if blockers:
            detail += (" Live streaming is blocked by Hermes config: "
                       + "; ".join(blockers) + ".")
        return {
            "available": available,
            "logged_in": available,
            "plan": "your OpenCode CLI account" if available else "",
            "detail": detail,
            "login_command": [command, "auth", "login"],
        }

    def missing_command_hint(self):
        return ("Install the OpenCode CLI, or set HERMES_OPENCODE_ACP_COMMAND "
                "to its full path in the Hermes backend environment and "
                "restart the backend (Desktop backends start with a bare PATH, "
                "so a terminal-only PATH entry is not enough).")

    def supported_reasoning_efforts(self, model):
        return _supported_reasoning_efforts(model)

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
        None. Free is cost-based where a cost record exists (empty
        cost = unknown, not free), suffix only as fallback. Never
        silently paid; unknown modalities never count. Seeds
        preferring the server API list (models actually offered)
        with cache fallback, for cold-process aux resolution."""
        _ensure_capability_seed(prefer_api=True)
        models = _LIVE["models"] or []
        candidates = [m for m in models
                      if is_free_model(m, _metadata_for(m))
                      and modality_supported(
                          (_LIVE["modalities"].get(m) or {}).get("input"),
                          "image") is True]
        if not candidates:
            if _SEED["api_modalities"]:
                source, records = _SEED["api_modalities"], _SEED["api_metadata"]
            else:
                source, records = _SEED["modalities"], _SEED["metadata"]
            candidates = [encode_model_id(canonical)
                          for canonical, declared in source.items()
                          if is_free_model(
                              canonical,
                              records.get(canonical)
                              or _SEED["metadata"].get(canonical))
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
        # Never silently put auxiliary tasks on a paid model: cost
        # record decides where present, suffix is fallback only.
        if DEFAULT_MODEL in models and is_free_model(
                DEFAULT_MODEL, _metadata_for(DEFAULT_MODEL)):
            return DEFAULT_MODEL
        return next((m for m in models
                     if is_free_model(m, _metadata_for(m))), "")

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
        _LIVE.update(models=None, efforts={}, labels={}, contexts={}, modalities={}, metadata={}, at=0.0, command=None)
        _SEED.update(at=0.0, command=None, windows={}, modalities={},
                     api_modalities={}, metadata={}, api_metadata={},
                     source=None, api_attempted=False)
        for capabilities in dict.values(self.model_capabilities):
            if isinstance(capabilities, dict):
                for key in ("supports_vision", "input_modalities",
                            "output_modalities", "supports_tools",
                            "max_output_tokens", "context_window",
                            "reasoning_efforts", "supports_reasoning",
                            "model_family"):
                    capabilities.pop(key, None)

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
        """Known live window only; None when unknown so Hermes'
        own resolution chain decides instead of a guessed bound
        pre-empting better sources."""
        encoded = _normalize(model)
        if not encoded:
            return None
        _ensure_capability_seed(encoded)
        return _LIVE["contexts"].get(encoded)

    def live_context_length(self, model, *, api_key="", base_url=""):
        return self.get_model_context_length(model)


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
    # user attachments (Hermes image routing reads per-model
    # model_capabilities for those). Companion executor now returns
    # structured content (text + file data-URL parts), so pixels
    # enter the running prompt natively: both True. Hermes gate
    # still requires decide_image_input_mode=native (per-model
    # vision declaration), so text-only models aux-route
    # vision_analyze instead; bridge also gates modality/size at
    # delivery and falls back to text summary when unsupported.
    supports_vision=True,
    fixed_temperature=OMIT_TEMPERATURE,
    signup_url="https://opencode.ai",
    fallback_models=FALLBACK_MODELS,
    default_aux_model=DEFAULT_MODEL,
    # supports_vision omitted until live modalities sync: unknown
    # must not be declared False (that strips Hermes image routing).
    # Unknown context/tools/vision omitted until live catalog sync;
    # reasoning declared only where snapshot variants exist. No
    # dumb False/0/guessed-bound declarations.
    model_capabilities={model: {
        **({"supports_reasoning": True}
           if MODEL_REASONING_EFFORTS.get(model) else {}),
    } for model in FALLBACK_MODELS},
)
# Lazy-seeding capability dict: first exact-model access reads the
# catalog records so supports_vision exists before Hermes routes an
# image in a cold process (see _LiveCapabilities).
profile.model_capabilities = _LiveCapabilities(profile.model_capabilities)
# Fields newer Hermes added after this plugin's first release. Assigned
# after construction so the same plugin still imports on Hermes versions
# whose ProviderProfile does not declare them yet.
profile.setup_reasoning_efforts = _setup_reasoning_efforts
# Assigned after construction (dataclass __init__ rejects unknown
# kwargs on Hermes versions predating a field; plain attribute
# assignment on the non-slots/non-frozen dataclass does not):
# live catalog listing via fetch/discover/picker; ACP has no
# prompt_cache_key wire field; companion returns structured
# vision tool-result content.
profile.supports_model_listing = True
profile.supports_prompt_cache_key = False
profile.supports_vision_tool_messages = True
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
# Client honours explicit max_tokens (soft output-limit instruction +
# finish_reason=length), so aux budgets must be forwarded, not dropped.
profile.forwards_max_tokens = True
# Relay-aware catalog: Hermes must keep serving this provider's live
# catalog (picker/default-save) for the process:// external-process
# relay instead of treating the unknown scheme as uncatalogued.
# Assigned after construction like the other newer fields so older
# Hermes ProviderProfile versions still import the plugin.
profile.relay_aware_catalog = True
# aggregator=True adds this provider to Hermes' picker aggregator
# set (_admit_plugin_provider -> _AGGREGATOR_PROVIDERS, alias
# resolution for vendor/model ids). It does NOT make
# hermes_cli.providers.is_aggregator() true -- that reads the
# static ProviderDef overlay, not plugin flags -- so model_switch
# routing-aggregator checks are unaffected.
profile.aggregator = True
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
    """Convert OpenCode structured errorName/status/retryAfterMs.

    Names are OpenCode's session-error types
    (core/src/session/to-session-error.ts); reasons are Hermes
    FailoverReason names. Content/format verdicts carry
    should_fallback=True: deterministic for THIS route/model, but
    another provider/model may serve the turn."""
    import math
    import time
    name = str(getattr(error, "error_name", "") or "")
    if not name and isinstance(error_code, str):
        name = error_code
    code = getattr(error, "code", None)
    if code == -32000 or error_code == -32000:
        # ACP authRequired: no structured data on the wire.
        name = name or "provider.auth"
        status_code = status_code or 401
    status = status_code or getattr(error, "status_code", None)
    if isinstance(status, bool) or not isinstance(status, int):
        status = None
    retry_ms = getattr(error, "retry_after_ms", None)
    text = f"{name} {message or ''} {error}".lower()
    context = {}
    if isinstance(retry_ms, (int, float)) \
            and not isinstance(retry_ms, bool) \
            and math.isfinite(retry_ms) and retry_ms >= 0:
        context["reset_at"] = time.time() + retry_ms / 1000.0
    def verdict(reason, **hints):
        return {"reason": reason, **hints,
                **({"error_context": context} if context else {})}
    if name in ("provider.free-limit", "provider.rate-limit",
                "provider.chatgpt-limit",
                "provider.chatgpt-workspace-limit",
                "provider.go-limit", "provider.go-active",
                "provider.budget-limit", "provider.model-budget-limit") \
            or status == 429 or "free usage limit" in text:
        return verdict("rate_limit", retryable=True, should_fallback=True)
    if name in ("provider.quota", "provider.go-access") \
            or "quota exceeded" in text:
        # go-access: lapsed/paused Go subscription standing (403),
        # not a credential to rotate -- billing/fallback.
        return verdict("billing", retryable=False, should_fallback=True)
    if name == "provider.auth" or status in (401, 403):
        return verdict("auth", retryable=False, should_fallback=True)
    if name == "provider.content-filter":
        return verdict("content_policy_blocked", retryable=False,
                       should_fallback=True)
    if name == "provider.no-route":
        return verdict("model_not_found", retryable=False,
                       should_fallback=True)
    if name in ("provider.invalid-output",
                "provider.unsupported-operation"):
        return verdict("format_error", retryable=False,
                       should_fallback=True)
    if name == "provider.invalid-request":
        if "context" in text or "too long" in text:
            return verdict("context_overflow", retryable=True,
                           should_compress=True)
        if "payload" in text or "too large" in text or status == 413:
            return verdict("payload_too_large", retryable=True,
                           should_compress=True)
        return verdict("format_error", retryable=False,
                       should_fallback=True)
    if name in ("provider.transport", "provider.timeout"):
        return verdict("timeout", retryable=True, should_fallback=True)
    if name in ("provider.internal", "provider.unknown", "unknown") \
            or (isinstance(status, int) and status >= 500):
        return verdict("server_error", retryable=True, should_fallback=True)
    return None
profile.classify_api_error = _classify_api_error
register_provider(profile)

# Back-compat alias (pre-rename name).
OpenCodeFreeProfile = OpenCodeBridgeProfile
