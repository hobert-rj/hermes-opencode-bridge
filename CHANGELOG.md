# Changelog

Release notes moved from the README user guide. Current version: 0.5.5 (documentation restructure only; no version bump).

## 0.5.5 notes

- Stale pooled session recovery: if the bound OpenCode session was deleted/pruned under the live ACP subprocess, configure/prompt now reseed a replacement session with the full transcript in the same turn (candidate and aux warm-pool paths likewise reset/reseed; fork falls back stateless) instead of surfacing `session not found` as a provider failure that makes Hermes fall back to another provider/model. Classification is precise — OpenCode `session not found`/`does not belong to cwd` with matching `sessionId` data only; `model/effort/mode not found` still surfaces as itself and never reseeds.

## 0.5.4 notes

- Transcript prompt format now follows Hermes' own flattening: seed history carries an "already happened" header with `[SYSTEM]`/`[USER]`/`[ASSISTANT]`/`[TOOL RESULT id=...]` labels and readable assistant tool calls; a lone user/steering delta is plain ACP prompt text; multi-row deltas (tool result + interrupt placeholder + correction, system update + user) stay labeled with tool-call ids. JSON role/content rows are gone from prompts. This is readability/standard-format alignment, not a security boundary — label-like or JSON-like content can still persuade a model, while Hermes tool validation/approvals remain the dispatch boundary. Internal canonical fingerprints are unchanged, so existing bindings still prove prefix continuity; restored pre-0.5.4 sessions re-teach the format once on their first delta (`promptFormat` persisted in binding state).

## 0.5.3 notes

- Steering/interrupt recovery: a prompt's transcript is recorded as in-flight only at dispatch (after configure + media gate, so a pre-prompt failure records nothing). If output/tool/parked events were observed, the Hermes redirect retry (hidden placeholder or visible partial assistant + scaffolded correction in `api_content`, or tool results + steer, including steer while parked with no prior cancel) deltas only the new rows on the same OpenCode session instead of seeding a new candidate conversation. If no output was observed, admission was never acked, so recovery re-sends the full transcript as a seed prompt on that same session (visible duplication beats silently losing the turn). An exact candidate retry continues the candidate without promoting it or deleting main until a real extension proves it. Normal request-client close preserves only idle/parked pooled connections (busy non-parked prompts are cancelled); explicit cancel/stop still aborts a parked prompt.
- Live thinking requires the saved route to be `process://opencode-bridge` with streaming on; a session still routed via legacy `acp://opencode-bridge` is buffered by Hermes (`stream=False` in bridge diagnostics) and thought only renders at turn end. Re-select the model/default and restart the gateway for existing sessions.

## 0.5.2 notes

Native vision tool-result lane + capability-declaration audit: `supports_vision`/`supports_vision_tool_messages` are declared, so Hermes' `vision_analyze` fast path (and screenshot tools) hand image bytes to a vision-capable main model as a multimodal tool result instead of aux-routing a separate session. Companion executor returns structured content (text + file data-URL parts, OpenCode `Tool.Content` shape) into the running prompt, gated on the parked prompt model's live-declared input modalities; text-only models, video/audio/pdf, and remote links fall back to the text summary/placeholder (Hermes aux lane still owns those). Capability declarations were audited against Hermes' consumed schema: streaming/model-listing/vision/tool-messages/max-tokens-forwarding declared true, health-check/prompt-cache-key false (no such ACP wire fields), per-model context/tools/vision/reasoning/family declared only when the live catalog or effort probe settles them — unknown omits the key instead of declaring false/0/a guessed bound. `supported_reasoning_efforts` returns None for unprobed models while the setup picker never receives None (that would offer Hermes' generic ladder incl. ultra). Output-token limits/modalities/effort lists ride picker rows and internal metadata only — Hermes does not consume them from `model_capabilities`, so they are not claimed as synced there. Proof: `tools/proof_v13_native_vision.py` (fake/loopback only, no live inference).

Interruption fixes: per-request cancel tokens (concurrent main+aux on one client no longer poison each other; streaming generator close cancels only its request), ACP `session/cancel` is actually written on prompt cancel/timeout (bypasses the cancelled check), and stopping during Hermes tool execution/approval aborts the parked companion prompt and marks the binding uncertain instead of leaving OpenCode parked. Aux/stateless calls get a warm subprocess pool (max 2, session reset + old sid deleted between calls), bounded concurrency (semaphore 2), one total deadline across spawn/initialize/session-new/configure/prompt instead of per-stage budgets, and content-free stage timing diagnostics (`opencode-bridge aux-stage ... initialize_ms= session_new_ms= configure_ms= prompt_ms=`).

Capability seed is cache-first: the local catalog cache DB settles per-model vision/context/tools/family with a file read only when that model's input modalities are present, and `opencode api model.list` is asked when the cache cannot settle the model being routed (aux-vision selection prefers the API's offered-models list, cache as fallback). A hung/contended server API call in a gateway environment previously stalled image routing up to the seed timeout and left the declaration unknown (text/describe routing). Seed source/vision is logged (`opencode-bridge seed source=cache|api|none ... vision=True|False|None`).

## 0.5.1 notes

Cold-process image routing: per-model `supports_vision` now seeds lazily from catalog records (`opencode api model.list` + catalog cache, no ACP discovery session) on first capability access, so Hermes routes user image attachments natively in a fresh CLI process instead of detouring through `vision_analyze` describe. Aux vision model choice seeds the same way. Note Hermes itself forces describe in `auto` mode when an explicit `auxiliary.vision` backend is configured; unset it or set `agent.image_input_mode: native`.

## 0.5.0 notes

Dynamic model modalities: input/output modalities (text/image/audio/video/pdf) sync from the same live OpenCode catalog records as context windows (`opencode api model.list`, catalog-cache fallback), so free and paid variants declare their real capabilities with no hardcoded table. Per-model `supports_vision` is declared only when the catalog settles it — unknown omits the key instead of declaring false. Image attachments ride ACP image blocks; pdf/video/audio ride resource blobs; a known-unsupported modality fails explicitly before prompting (no quota burn, no silent drop), unknown modalities pass through to OpenCode's own gate. Transcript text carries digest placeholders, never base64; delta turns send only new attachments; seed/reseed forwards every attachment in the segment and OpenCode/Hermes own media preparation and request budgeting (no bridge-invented media cap). Aux vision uses a known image-capable free model from the live catalog, never silently paid. Remote http(s) media forwards as a resource link (OpenCode degrades it to a text link; the placeholder says so). Compact-catalog core tool descriptions are now full and meaningful — first-sentence truncation removed operating guidance (live: `shell_exec` background-server rules) and caused misuse. Proof: `tools/proof_v12_image.py` (tiny PNG number on DeepSeek free + text-only gate check).

## 0.4.3 notes

Workspace seeding always overwrites the companion plugin, `opencode.json`, and the `.hermes-bridge-version` stamp when their content differs (identical re-seeds write nothing). The seeded plugin carries a version-stamp header. A pooled subprocess surviving a bridge update with an older version stamp (gateway plugin reload keeps the process and pool) is restarted and resumes the same OpenCode session before prompting, so a stale seeded plugin — e.g. the pre-0.4.2 context-hook plugin left in a durable workspace — can no longer keep running from memory or disk.

## 0.4.2 notes

Companion plugin session context hook removed entirely: live bisect (2026-12-15) proved fetch/register + execute.before pass, while context-filter and context-reload variants trigger OpenCode free-tier refusal. Dynamic catalog changes now restart the ACP subprocess and resume the same OpenCode session with fresh plugin registration. Prompt diagnostics now carry real scope/session/incoming and exposed-catalog chars.

## 0.4.1 notes

Companion catalog rename, proven by live bisect on the maintainer machine (2026-12-15): a companion catalog containing `terminal` in a 13+ tool set triggers OpenCode free-tier refusal, while renaming only that wire name to `shell_exec` passes the full 20-tool actual Hermes catalog (small and full schemas). Hermes-side name stays `terminal` everywhere outside the OpenCode catalog; parked calls map back. Mode config route (profile `.env`/`config.yaml` read directly) and per-prompt diagnostics (mode, prompt length, exposed wire tool names, model, effort) are included. Companion catalog is now compact by default: core tools direct with slim schemas (`shell_exec`, `read_file`, `write_file`, `patch`, `search_files`, `memory`, `clarify`, `web_search`), remaining advertised tools behind branching `branch_search`/`branch_describe`/`branch_call` over a manifest with name enums; arguments are validated before parking and `branch_call` maps back to the real Hermes tool for approvals. Live V7 compact proof on the maintainer machine: 11 exposed tools, 6,642 schema chars, describe/call/shell_exec pass. Opt out with `HERMES_OPENCODE_BRIDGE_CATALOG=full` (profile `.env` or `providers.opencode-bridge.catalog: full` in `config.yaml`), then restart the gateway.

## 0.4.0 notes

Tool protocol modes work side by side over the same ACP transport. Default is **companion mode**: a companion plugin inside OpenCode removes native OpenCode tools from the catalog and registers current Hermes tools natively as `hermes_*` with real schemas; the executor parks each call on a loopback endpoint, Hermes approves/executes, and the result resumes the same ACP session/prompt. Catalog removal + free-tier acceptance were proven live on the maintainer machine (28 native tools -> `hermes_echo`, model called it, `echo:proof123`). To use the previous ACP envelope protocol for pooled conversations instead, set the mode in the profile's `.env` (read directly by the bridge — a multiplexed gateway does not put a served profile's `.env` into its process environment) or in `config.yaml`, then restart the gateway:

```sh
# ~/.hermes/profiles/<profile>/.env
HERMES_OPENCODE_BRIDGE_MODE=acp        # envelope protocol
HERMES_OPENCODE_BRIDGE_MODE=companion  # default, native Hermes tools
```

```yaml
# ~/.hermes/profiles/<profile>/config.yaml
providers:
  opencode-bridge:
    mode: acp
```

Precedence: gateway process environment, then profile `.env`, then `config.yaml`, then the companion default. Every per-turn diagnostic log line states `mode=companion|acp`, so the log proves which protocol actually ran.

Invalid values fail client creation with a clear error rather than silently guessing a protocol (`1`/`true`/`on`/`yes` also select companion, `0`/`false`/`off`/`no` select acp; an explicit empty value is invalid, an unset/empty environment variable means the default). The envelope path is retained either way for aux/stateless/recovery turns. Switching modes on an existing conversation resumes the same OpenCode session and re-teaches the new tool protocol on the first delta (the taught mode is persisted in the binding, including for candidate sessions); the shared workspace plugin/policy are flipped only after retiring any live opposite-protocol subprocess, so a candidate connection never starts under the other mode's plugin. A model/effort switch arriving with parked tool results finishes that prompt on its original model and configures the switch on the next delta.

The provider base URL is now `process://opencode-bridge`: with `auth_type="external_process"` and `supports_streaming`, that is Hermes' intended external-process streaming marker, so main turns can stream live (reasoning always; content live only from an actual companion connection — envelope content is withheld until parsed so envelopes cannot leak, gated on the connection protocol rather than the configured mode). The profile also sets `relay_aware_catalog=True` so Hermes keeps serving the live catalog for the process relay. Legacy saved defaults carrying `acp://opencode-bridge` are still accepted by `probe_models` and canonicalized to `process://opencode-bridge`; if a saved default still shows the legacy URL, re-select the provider/model once so Hermes resaves it, otherwise Hermes keeps hard-blocking main-turn streaming for that saved `acp://` URL.

Live thinking/response rendering also needs Hermes' own streaming gates open — Hermes decides stream vs buffered before calling the client, so the bridge cannot override these and does not rewrite user config; it logs and reports the likely blocking keys for the profile whose `model.provider` is `opencode-bridge` (`opencode-bridge streaming blocked by Hermes config: ...`, also in the setup detail) instead of silently rendering only the final answer while tool calls show. Only apply these when that profile's provider is `opencode-bridge` (the `model.base_url` line only when a legacy `acp://` default is saved); per-platform `display.platforms.<platform>.streaming/show_reasoning=false` overrides can still block one surface:

```sh
hermes -p <profile> config set model.streaming true
hermes -p <profile> config set model.base_url process://opencode-bridge
hermes -p <profile> config set display.streaming true        # CLI token rendering
hermes -p <profile> config set display.show_reasoning true   # live reasoning
# gateway/Desktop surfaces only (not needed for a fresh CLI chat):
hermes -p <profile> gateway restart
```

`model.streaming: false` seeds Hermes' `_disable_streaming` for every provider; a legacy `acp://` saved/launch base URL hard-blocks in `_should_stream` regardless of `supports_streaming`. Per-turn diagnostics state `stream=True|False`, so the log proves whether Hermes actually requested a stream. Envelope-mode content stays withheld until parsed (reasoning still streams); companion content streams live. Messaging-platform progressive edits additionally follow Hermes' top-level `streaming.enabled` gateway config — Desktop/CLI local viewers read the delta/reasoning event stream directly.

When Hermes offers no tools for a turn, the companion plugin keeps one inert `noop` placeholder in the catalog instead of an empty tool snapshot (an empty snapshot triggered free-tier refusal); it never parks to Hermes.

## 0.3.0 notes

Session management redesign: durable (profile, cache_scope_id) binding to one OpenCode main session, resume after restart/reap/client-close, minimal delta prompts with the tool protocol sent once in the seed, Hermes-compression divergence handled by candidate seeding/promotion (OpenCode compaction stays disabled), fork-signature side-streams on ACP forks, aux calls stateless, and per-turn path diagnostics with hashes only. Envelope repair, bounded ACP transport/pool queues, and catalog/launcher hardening are included. Live inference on the maintainer machine still needs confirmation after updating; ACP lifecycle was verified against OpenCode 2.4.3 without inference.
