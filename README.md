# OpenCode Bridge for Hermes

Use the **real OpenCode CLI over ACP** as a Hermes model provider — **every model your OpenCode CLI offers, free and paid** — while **Hermes keeps its own tool loop and approvals**.

This is an unofficial community integration, not an OpenCode or Nous Research product. It is not a generic autonomous-agent handoff, HTTP compatibility shim, shared inference service, or API-key proxy.

> **Fork/rename, first public release 0.1.0,** of [cryptobredda/hermes-opencode-free-acp](https://github.com/cryptobredda/hermes-opencode-free-acp) (MIT, upstream attribution kept in LICENSE). The upstream plugin was free-models-only; this bridge generalizes it: discovery returns the CLI's whole live catalog, thinking/reasoning effort is advertised to Hermes and forwarded to OpenCode's ACP `effort` (thought_level) option clamped to the variants the selected model advertises, and Desktop default selection works (Hermes-facing model ids encode `provider/model` as `provider__model`, because a slash id makes Hermes reassign an unknown plugin provider to the current aggregator and reject the model).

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

## Requirements in one line

You install the OpenCode CLI yourself and authenticate it yourself (`opencode auth login`) if you want paid models. This plugin only bridges Hermes to that CLI; it holds no credentials of its own. **Paid models bill your OpenCode/provider account** — including when Hermes auxiliary or fallback routes point at them, so check those settings before selecting a paid default.

## What is different?

- The official installed `opencode acp` process makes model requests. The plugin does not imitate OpenCode HTTP headers or access its inference API directly.
- OpenCode runs its normal **Build** agent in a unique restricted workspace per conversation/call under the user data home (`~/.local/share/opencode-bridge/<profile-hash>/<scope-hash>/` on Linux, XDG/platform equivalents elsewhere; seeded from the included `workspace/opencode.json`; stateless workspaces are removed on close, pooled main workspaces persist for resume), so chats do not collide in one OpenCode project. In companion mode (default) a small TypeScript plugin seeded into the pooled workspace removes every native tool from the catalog and registers the current Hermes tools as `hermes_*`; its executor parks calls to the bridge over loopback and never executes. Workspace policy denies `tool.use *` except `hermes_*:*` (never permissions deny-all, which empties the tool snapshot and the free tier refuses — proven live 2026-12-14). ACP file/terminal requests are rejected and permission requests are cancelled.
- Hermes validates and executes parked native calls under its own approvals; results resume the same ACP prompt. Aux/stateless/recovery turns and flag-off mode use the retained `<hermes_tool_call>` envelope text protocol. The plugin never executes tool commands itself.
- Every model in the CLI's live catalog can be requested — free and paid. The exact requested model must be present in that catalog and confirmed selected before a prompt is sent; selection failure never continues on a different model.
- The transport is **Python standard library only**, with no private Hermes imports, monkey-patches, telemetry, Node/npm dependency of its own, or self-updater. OpenCode itself remains a separately installed runtime dependency.

The catalog-listed [oc-free-provider](https://github.com/anpicasso/hermes-oc-free-provider) takes a different, direct-HTTP approach. [opencode-hermes-acp](https://github.com/trojan-lord/opencode-hermes-acp) delegates actions to OpenCode's agent. This implementation instead combines actual CLI/ACP inference with Hermes-owned actions and a general model bridge.

## Requirements

- Hermes **1.0.0 or later** (`requires_hermes: ">=1.0.0"` in `plugin.yaml`; tested on 1.0.3; maintainer machine runs Hermes 1.0.4), with the documented external-process provider API.
- Python **3.11 or later** (normally the interpreter provided by Hermes).
- A separately installed, working **OpenCode v2 CLI** with `opencode acp` and ACP session config options, authenticated by you (`opencode auth login`) for any paid providers you use. Fork testing used OpenCode 2.4.3/2.5.1 and Hermes 1.0.3 tested, maintainer machine on Hermes 1.0.4, plus current Hermes source.
- `plugins.isolation: in_process` (the Hermes default). The provider returns a live client and does not support isolated plugin-host execution.

The plugin includes platform handling for **Linux, macOS and native Windows**. The plugin uses the same Python implementation on each platform; install a compatible OpenCode CLI for your OS/CPU. Windows under WSL is a Linux installation: install both Hermes and OpenCode inside WSL rather than mixing Linux Hermes with a Windows executable.

CI runs the offline transport suite and real OpenCode CLI/ACP checks on Linux, macOS and Windows. Full live model/Hermes tool-loop verification remains Linux-only: the cross-platform CLI checks confirm launch, handshake and Build/free-model selection without inference. See [the verification report](docs/VERIFICATION.md) for exact runs and scope.

## Install

Read the [security and privacy notes](#security-privacy-and-terms) first.

```sh
hermes plugins install hobert-rj/hermes-opencode-bridge --enable
```

Update later with `hermes plugins update opencode-bridge`. Plugins are per agent/profile: install into every agent that should use it (`hermes -p <profile> plugins install hobert-rj/hermes-opencode-bridge --enable`), then restart the Desktop backend so the already-imported module is reloaded.

Migrating from the old free-only plugin: remove it first so two providers do not compete, and clear Hermes' model-list cache so stale prefixed ids are not served to the picker:

```sh
hermes plugins disable opencode-free-acp
rm -rf ~/.hermes/plugins/opencode-free-acp
rm -f ~/.hermes/provider_models_cache.json
```

Select **OpenCode Bridge (ACP)** with `hermes model` or the Desktop model picker. Model ids are shown encoded (`opencode__deepseek-v4.1-flash-free`, `anthropic__claude-…`): the `__` stands for OpenCode's `provider/model` slash, which Hermes' Desktop default assignment cannot accept from a plugin provider. The canonical slash form and old bare free names are also accepted on input. To launch without changing the persistent default:

```sh
hermes chat --provider opencode-bridge --model opencode__deepseek-v4.1-flash-free
```

The default/auxiliary model is DeepSeek V4.1 Flash Free; auxiliary tasks are never silently moved onto a paid model (free selection is cost-based where a catalog cost record exists — empty/unknown cost is not free — with the `-free` suffix only as fallback when no cost record exists). Free availability, pricing, limits and privacy terms can change independently of this release; a name ending in `free` is not a perpetual pricing or access guarantee, and paid models bill your own OpenCode/provider account.

If the CLI is outside the gateway's PATH, the optional **non-secret** operator setting `HERMES_OPENCODE_ACP_COMMAND` names its executable. Only the `acp` argument is used by the provider; a model cannot choose the executable or its arguments.

### Platform setup

The installation and `hermes chat` commands above work in Linux/macOS terminals and Windows PowerShell; no Bash installer is required by this plugin. OpenCode must already be installed independently.

- **Linux:** PATH, `~/.opencode/bin`, `~/.bun/bin` and `~/.local/bin` are checked, followed by system bin directories.
- **macOS:** the same user paths plus Apple Silicon Homebrew (`/opt/homebrew/bin`) and Intel Homebrew (`/usr/local/bin`) are checked. This covers Desktop backends that do not inherit your interactive shell's PATH.
- **Windows:** PATH plus Bun, npm under `%APPDATA%`, Scoop shims and WinGet links are checked. Native `.exe` files and npm `.cmd`/`.bat` launchers are supported, including paths containing spaces or Unicode. PowerShell `.ps1` launchers are not executed and execution policy is never bypassed: use the native `.exe` or `.cmd` instead.

For a custom Windows install, set the executable path in the environment of the Hermes backend, for example:

```powershell
$env:HERMES_OPENCODE_ACP_COMMAND = 'C:\Users\you\AppData\Roaming\npm\opencode.cmd'
```

The setting is **one executable path**, not a shell command or a string containing arguments. A batch path containing `%` is refused rather than allowing environment expansion; point the override at the native `opencode.exe` instead (for npm v2, normally under `node_modules\@opencode\cli\bin`). Native executable paths do not have that batch-shell limitation. Restart an already-running backend after changing its environment.

Windows batch launch uses the OS command processor with AutoRun and delayed expansion disabled and fixed, quoted operator-owned arguments; model text never reaches that command line. Windows processes start suspended, join a private cleanup Job Object, and only then run, so a wrapper cannot spawn an untracked child before assignment. Cancellation/timeout closes that job; Linux/macOS use a separate process group. These are cleanup mechanisms, not OS sandboxes or permission grants. A Windows environment that disallows Job Objects fails closed rather than silently running without cleanup.

Installing does not intentionally change your default model, existing auxiliary/fallback routes, other profiles, or credentials. If you point auxiliary or fallback routes at a paid bridge model, those calls bill your account too — that remains your responsibility. If upgrading a manually copied earlier bridge, back it up outside the autoload directories first to avoid two profiles registering the same provider name.

### Running Desktop / cached revisions

A new plugin directory is discovered dynamically. Editing an already-imported Python module does **not** reliably reload it inside a running backend. Restart the appropriate backend after an in-place update, without interrupting unrelated active work. Test an existing GUI session as well as a fresh CLI worker; the earlier local prototype's stale Build-agent check was only visible on the long-running Desktop path.

## Security, privacy and terms

**Not an OS sandbox.** OpenCode is a trusted executable running as your OS user. This plugin's workspace policy and protocol refusals constrain the integration; they are not a kernel isolation boundary. OpenCode still loads its own normal configuration/login and may load operator-configured plugins or hooks. Broader OpenCode policies can override workspace policies: do not use this bridge with a configuration that re-enables native tools, and do not point its executable override at an untrusted program.

**Disclosure:**

- Discovery and stateless/aux calls start a short-lived local `opencode acp` subprocess in a unique data-home workspace; the ACP session is closed/deleted and the workspace removed after the call, so bridge chats do not accumulate in OpenCode's GUI. Pooled main sessions persist as one visible OpenCode conversation per Hermes conversation: the binding (session id + message hashes, not the transcript) is stored in the bridge workspace, so gateway restarts and idle reap/eviction resume the same session with a delta prompt instead of starting a new chat and orphaning the old one. Old main is deleted only after a replacement candidate proves itself by extension (promotion), or after 30-day idle expiry; reap/restart/client-close never delete main. There is no plugin daemon or background inference loop.
- Prompts, conversation history, tool schemas, tool arguments/results, and normal Hermes context are handed to OpenCode and leave the machine for OpenCode and the selected model provider. Their current terms and privacy/retention rules apply. Some free models use data for improvement or prohibit confidential data.
- OpenCode owns its own network calls, account/login handling, local configuration, caches and conversation records. The plugin never directly reads, copies, refreshes or writes vendor credential files, `.env`, Hermes `auth.json`, browser cookies or keychains. It neither acquires nor bundles a credential.
- The child receives an allowlist of OS/HOME/PATH/XDG, Windows profile, locale, certificate and proxy environment values, not arbitrary parent variables. The selected executable's directory is prepended to the child's PATH so installed launchers can find sibling runtimes. Hermes/provider API-key variables, inline OpenCode config, and inherited YOLO settings are excluded. Operator-configured proxy URLs are forwarded as network configuration and may themselves contain proxy credentials; they are not logged.
- The plugin itself performs no direct network requests, installs no tools, writes no runtime state files, sends no telemetry, auto-approves nothing and changes no Hermes core code. OpenCode's own ordinary data/config behavior still applies.
- This is not access authorization. Use only where OpenCode and the model provider permit your intended workload. Do not evade access restrictions, quotas, account requirements or rate limits, and do not use this as an inference service for third parties. If your intended use requires a supported client, login or paid access, comply with those requirements rather than treating this plugin as an exception.

See [OpenCode's model/privacy notices](https://opencode.ai/v2/docs/console/models/) and [terms](https://opencode.ai/legal/terms-of-service). Never send secrets or regulated/private data unless the applicable terms expressly permit it.

## Tested with

Hermes 1.0.3 tested (Ubuntu Desktop; maintainer machine now Hermes 1.0.4) and current Hermes source; OpenCode CLI
2.4.3 (maintainer) and 2.5.1 (sandbox). Paid-model paths are implemented
and unit-tested with a fake ACP catalog but not yet verified against a
paid OpenCode account — the maintainer has none; reports and fixes from
paid users are welcome.

Context windows are read at runtime the standard way OpenCode's own
GUI/TUI get them: the local server's `model.list` operation
(`GET /api/model`, asked via `opencode api model.list`),
whose Model.Info records carry `limit.context/input/output`. That list
only covers connected providers, so unauthenticated — when ACP still
offers the free catalog — the plugin falls back to the CLI's own local
catalog cache (its models.dev snapshot in `opencode.db`, opened
read-only), the same data the server populates Model.Info from. Free
and paid variants therefore report their real, different limits. When
neither source has a limit for a model, context is omitted/unknown,
never a guessed bound. Input/output modalities sync from the same records
(`capabilities.input/output`, or `modalities` in cache records):
per-model vision is declared truthfully, unknown omits the key.

## Limits

- Hermes function tools plus multimodal attachments per the selected model's live-declared input modalities: image via ACP image blocks, pdf/video/audio via resource blobs. A known-unsupported modality fails explicitly before prompting; unknown modalities pass through to OpenCode's own gate. Remote http(s) media is a resource link only (model may not see the content). Tool-result images enter natively for vision-declared models (structured companion content); text-only/video fall back to aux/text.
- `stream=True` yields live reasoning chunks and, from an actual companion connection, live content chunks with heartbeat liveness chunks; envelope content is withheld until parsed so envelopes cannot leak (gated on the connection protocol, including stateless fork fallback and mode-switch queueing). Main-turn streaming uses the `process://opencode-bridge` external-process marker; a legacy saved `acp://` default stays blocked by Hermes until re-probed/resaved onto `process://`. The terminal chunk carries only the unstreamed remainder.
- Token usage is converted from OpenCode ACP `session/prompt.usage` (input/output/thought/cache buckets; completion = visible output + thought, total = prompt + completion; no `initial_prompt_tokens` is fabricated from the settle-time `usage_update`, which reports the last step's total incl. output). Catalog cost records are used for free/paid aux selection; no cost is fabricated or synced into Hermes pricing.
- Main conversations reuse a persistent ACP session durably bound by (Hermes profile, cache_scope_id) — delegate sub_ scopes also key on session_id, since Hermes siblings share one sub_ scope (model/effort switches reconfigure the same session in place via ACP `set_config_option`, like OpenCode GUI — no new visible chat per switch): first call sends contract+tools+transcript, later calls send only the delta (new user/tool messages) after canonical prefix-hash verification. Hermes cache-parity forks (background review, /btw, refine — same scope/tools, signature prompt) run on an ACP `session/fork` of the main session: warm prefix/affinity, main session unpolluted, fork closed/deleted after. Divergence (edit, undo/retry, Hermes compaction — OpenCode compaction stays disabled, Hermes owns compression) seeds a retained candidate session with the divergent/compacted transcript, main intact; if the next turn extends the candidate it is promoted with a delta and old main is deleted once, if main extends instead the candidate drops. Continuing the old session after Hermes compression would execute uncompressed history, so candidate seeding is the only correct path; ACP has no clear/reset/compact method. Bridge detects ids/transcript only, never Hermes commands: /new changes scope so a new pooled session starts naturally. Aux calls (Hermes sends neither id, relation unknowable) are stateless and never pooled. Every turn logs its path decision (seed/delta/fork/candidate/promote/aux) with scope/session hashes only, never transcript content. Pool is capped, idle subprocesses reaped (session stays resumable), dead subprocesses resume the persisted session with a delta. A transient resume failure (timeout, DB lock, process exit) preserves the binding and fails the turn for retry instead of seeding over an intact session; only a definitive session-gone error reseeds. A prompt that was dispatched and then failed marks the session uncertain (persisted): a Hermes retry recovers via a full candidate seed, never by re-sending the same delta. Session deletions are gated on the updated binding being fsynced to disk first, and unconfirmed fork/expired deletes stay as pending records for retry instead of orphaning sessions. An exact retry of a candidate transcript returns the candidate's stored answer without reseeding.
- Thinking/reasoning effort: exact variants the selected model advertises over ACP are declared to Hermes (live-probed, e.g. DeepSeek flash free `low`/`high`/`max`, Nemotron Super VL `none`/`minimal`/`low`/`medium`/`high`/`xhigh`); no synthetic levels are added. Hermes Desktop builds its effort menu from explicit per-model declarations and may still show its generic ladder for plugin providers — a level the model lacks is clamped at prompt time (below), never sent as-is. The level is clamped onto the variants the selected OpenCode model advertises over ACP (e.g. a `low`/`high`/`max` model maps `medium`→`low`, `xhigh`→`max`); a model with no variants keeps OpenCode's default, and unset effort also keeps the default. `none` uses a literal `none` variant when offered, otherwise the weakest ladder variant — it may not fully disable thinking, and it never maps onto a `thinking` toggle-on variant; a ladder request a real variant can serve is never escalated onto `thinking` either. No temperature control is advertised. ACP has no hard output-token cap parameter, so `max_tokens` is passed as an explicit output-limit instruction and a vendor length stop is surfaced as `finish_reason="length"`; it is not a guaranteed cap.
- Effort variants sync from OpenCode `model.list`/catalog-cache `variants` first (empty catalog variants = unknown, never declared as no-reasoning, and never overwriting an ACP probe); ACP probing runs only for models the catalog left without variants, inside the same shared discovery deadline as the catalog read and ACP connect, with no bridge model-count cap.
- Pooled tool calls are native function calls in companion mode; aux/stateless/recovery and flag-off calls use the envelope text protocol. Malformed, incomplete, unadvertised or conflicting calls fail rather than being executed. A parked prompt cannot survive a gateway restart (blocked executor fiber); state marks the binding uncertain and recovery reseeds with the transcript including tool results, never re-executing them.

## Known gaps

Documented, not hidden; most stay gaps until Hermes/OpenCode expose a seam or live proof exists:

- **Fork marker:** Hermes cache-parity forks (background review, `/btw`, refine) are recognized by transcript signature; a plugin fork/side-question with an arbitrary prompt and no Hermes fork marker is undetectable at the provider boundary and can be mistaken for a divergent main turn (candidate reseed, never duplicate execution).
- **Multiplexed-profile identity / cross-process locking:** a multiplexed gateway serving several profiles does not put the served profile's identity in the process environment; mode/catalog config is read from profile files directly, but two Hermes processes driving the same conversation concurrently have no cross-process lock — run one gateway per profile/conversation.
- **Generic non-media files:** attachments that are not image/audio/video/pdf have no ACP content-block lane; they are not silently dropped into the prompt as bytes.
- **Remote media:** http(s) image/video/audio/pdf forwards as a resource link; OpenCode degrades it to a text link, so the model may not see the content. The bridge does not fetch remote bytes (SSRF/size policy belongs to Hermes/OpenCode).
- **Audio/video routes:** ACP has no audio prompt block (silently dropped by OpenCode), so audio/video/pdf ride resource blobs and OpenCode gates them per model/provider API; live acceptance per route is unproven. `vision_analyze` video remains aux-only in Hermes.
- **Free detection:** aux/default-vision "never silently paid" selection is cost-based where a catalog cost record exists (provider `opencode`, no input cost > 0; empty/unknown cost is NOT free and does not fall through to the suffix), with the `-free` suffix only when no cost record exists at all; a free model without either signal is treated as paid for aux purposes.
- **Envelope-mode vision:** native tool-result images exist only in companion mode. Envelope/acp mode (and aux/stateless turns) carry tool-result media as text placeholders; Hermes' aux vision lane owns those. A mixed tool result (image + video/pdf) delivers the image parts natively in companion mode with placeholder text for the rest; unknown input modalities pass through to OpenCode's own gate rather than being declared either way.
- **Unbounded parked/body sizes:** by design there is no bridge-invented cap on parked tool-call bodies, prompt size, or media bytes (Hermes/OpenCode own preparation and budgeting; invented caps were removed). A pathological tool result or attachment is bounded only by Hermes/OpenCode/memory, not by this bridge.
- **Live-unproven:** paid-model inference/multimodal (no paid account on the maintainer machine), Hermes 1.0.4 Desktop streaming + screenshot native lane end-to-end after updating, CLI `--image` cold-process routing, cancellation/aux contention under load, and free-limit return / IP-switch behavior. Sandbox/fake-ACP proofs do not substitute for these.

## Verify

The offline suite needs neither Hermes nor OpenCode, credentials, internet, nor live model access:

```sh
python -m unittest discover -s tests -v
```

It includes real stdio exchanges with an explicitly synthetic ACP server, not fabricated live-model results: exact model/Build selection, grouped options, tool/result replay, nested JSON, denied native operations, environment filtering, invalid frames, timeouts, process cleanup, and cancellation racing startup. Platform regressions cover GUI executable discovery, Windows quoting, Unicode/space-containing paths and protocol text. On Windows the suite also launches actual batch wrappers and verifies child-process cleanup without killing an unrelated process; those Windows-only tests are explicitly skipped elsewhere.

An optional, separate check negotiates ACP with the **real installed OpenCode CLI**, confirms Build/model selection, and stops before `session/prompt`. No conversation history or Hermes memory is loaded by this script:

```sh
python tests/smoke_cli.py
```

Unlike the offline suite, this requires OpenCode and may use its normal catalog network calls, configuration and local records. The CI workflow is configured to run both the offline Python 3.11/3.14 suite and a pinned official OpenCode 2.4.3 CLI check on Linux/macOS/Windows, including an ACP lifecycle smoke (new/configure/fork/resume/delete) with no inference. Live model inference is not run in CI.

Check the actual provider with Hermes:

```sh
hermes plugins validate /path/to/hermes-opencode-bridge --install-deps --json
hermes plugins doctor /path/to/hermes-opencode-bridge --ci
```

For a live smoke test, create your own harmless scratch file and ask the model to read it. The example below uses POSIX shell line continuations; in PowerShell use one line and substitute your Windows file path:

```sh
hermes chat --source gui --provider opencode-bridge \
  --model opencode__deepseek-v4.1-flash-free --ignore-rules --toolsets file \
  --max-turns 4 --format stream-json \
  -q 'Use the real Hermes read_file tool to read /absolute/path/to/test.txt and return its exact contents.'
```

Check for real `tool_use` and successful `tool_result` events and an exact matching final answer. `--ignore-rules` excludes private memory/project instructions from the synthetic check. Do not use `--safe-mode`, which disables user plugins; passing only an `--ignore-user-config` fresh-worker test does not establish that an existing Desktop backend loaded the current release.

Release verification notes are in [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Contributing / license

Changes must keep Hermes's tool loop intact, avoid private core imports and credential-store access, and never add silent model fallback, permission auto-approval, self-updating code or telemetry. Run the offline suite and Hermes validator before requesting review. Live inference is deliberately absent from CI.

MIT; see [LICENSE](LICENSE). Built on the public [Hermes model-provider interface](https://hermes-agent.nousresearch.com/docs/developer-guide/model-provider-plugin) and [Agent Client Protocol](https://agentclientprotocol.com/).
