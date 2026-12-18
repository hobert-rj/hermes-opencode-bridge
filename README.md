# OpenCode Bridge for Hermes

Use the **real OpenCode CLI over ACP** as a Hermes model provider — **every model your OpenCode CLI offers, free and paid** — while **Hermes keeps its own tool loop and approvals**.

Unofficial community integration, not an OpenCode or Nous Research product.

- Release notes: [CHANGELOG.md](CHANGELOG.md)
- Limits and known gaps: [docs/KNOWN_GAPS.md](docs/KNOWN_GAPS.md)
- Architecture notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Verification history: [docs/VERIFICATION.md](docs/VERIFICATION.md)
- Security policy: [SECURITY.md](SECURITY.md)

## Requirements

- Hermes **1.0.0 or later**, with `plugins.isolation: in_process` (the default).
- Python **3.11 or later** (normally provided by Hermes).
- A separately installed, working **OpenCode v2 CLI** (`opencode acp` must work).
- For paid models: authenticate OpenCode yourself, e.g. `opencode auth login`.

You install and authenticate OpenCode yourself. This plugin holds no credentials of its own. **Paid models bill your OpenCode/provider account** — including Hermes auxiliary/fallback routes if you point them at a paid model.

Linux, macOS, and native Windows are supported. Under WSL, install both Hermes and OpenCode inside WSL; do not mix Linux Hermes with a Windows executable.

## Install

Read [Security and privacy](#security-and-privacy) first.

```sh
hermes plugins install hobert-rj/hermes-opencode-bridge --enable
```

Plugins are per agent/profile. Install into every profile that should use it:

```sh
hermes -p <profile> plugins install hobert-rj/hermes-opencode-bridge --enable
hermes -p <profile> gateway restart
```

Update later:

```sh
hermes -p <profile> plugins update opencode-bridge
hermes -p <profile> gateway restart
```

Restarting the gateway/Desktop backend matters: an already-running backend may keep the old imported plugin code.

### Migrating from the old free-only plugin

Remove it first so two providers do not compete, and clear Hermes' model-list cache:

```sh
hermes plugins disable opencode-free-acp
rm -rf ~/.hermes/plugins/opencode-free-acp
rm -f ~/.hermes/provider_models_cache.json
```

## Choose a model

Select **OpenCode Bridge (ACP)** with `hermes model` or the Desktop model picker.

Model ids use `__` instead of OpenCode's `provider/model` slash, for example:

```text
opencode__deepseek-v4.1-flash-free
```

The slash form and old bare free names are also accepted on input.

Run one chat without changing your saved default:

```sh
hermes chat --provider opencode-bridge --model opencode__deepseek-v4.1-flash-free
```

Notes:

- The exact requested model must be in OpenCode's live catalog and confirmed selected before prompting. The bridge never silently falls back to a different model.
- Auxiliary tasks are never silently moved onto a paid model.
- Free availability, pricing, and limits can change. A name ending in `free` is not a perpetual guarantee.

## Configuration

Most users need no configuration.

### Tool protocol mode

Default is **companion mode**: Hermes tools are registered natively inside OpenCode, native OpenCode tools are removed from the catalog, and Hermes approves/executes every call.

The older ACP envelope protocol remains available:

```sh
# ~/.hermes/profiles/<profile>/.env
HERMES_OPENCODE_BRIDGE_MODE=acp        # envelope protocol
HERMES_OPENCODE_BRIDGE_MODE=companion  # default
```

or:

```yaml
# ~/.hermes/profiles/<profile>/config.yaml
providers:
  opencode-bridge:
    mode: acp
```

Restart the gateway after changing it. Bridge diagnostics log `mode=companion|acp` per turn.

### Tool catalog size

Companion mode uses a compact catalog by default: core tools direct, the rest behind `branch_search` / `branch_describe` / `branch_call`. To expose the full catalog instead:

```sh
# ~/.hermes/profiles/<profile>/.env
HERMES_OPENCODE_BRIDGE_CATALOG=full
```

Restart the gateway after changing it.

### OpenCode executable path

If `opencode` is outside the gateway's PATH, set the non-secret operator setting `HERMES_OPENCODE_ACP_COMMAND` to the executable path (one path, not a shell command with arguments), then restart the backend.

Platform lookup, when no override is set:

- **Linux:** PATH, `~/.opencode/bin`, `~/.bun/bin`, `~/.local/bin`, system bin directories.
- **macOS:** the same user paths, plus `/opt/homebrew/bin` and `/usr/local/bin`.
- **Windows:** PATH, Bun, npm under `%APPDATA%`, Scoop shims, WinGet links. Native `.exe` and npm `.cmd`/`.bat` launchers work; `.ps1` launchers are not executed.

```powershell
$env:HERMES_OPENCODE_ACP_COMMAND = 'C:\Users\you\AppData\Roaming\npm\opencode.cmd'
```

A Windows batch path containing `%` is refused; point the override at the native `opencode.exe` instead.

### Live thinking / streaming

Live reasoning needs the saved route to be `process://opencode-bridge` with streaming on. If thinking only appears after the answer finishes, check:

```sh
hermes -p <profile> config set model.streaming true
hermes -p <profile> config set model.base_url process://opencode-bridge
hermes -p <profile> config set display.streaming true
hermes -p <profile> config set display.show_reasoning true
hermes -p <profile> gateway restart
```

Only apply the `model.base_url` line when that profile's provider is `opencode-bridge` and a legacy `acp://opencode-bridge` default is saved.

Important: an **old chat can stay frozen** on the legacy `acp://` route even after config changes and restarts. Explicitly re-select the model in that chat, or start a new chat. Bridge diagnostics show `stream=True|False` per turn.

### Reasoning effort

Effort variants come from the selected model at runtime (for example DeepSeek flash free: `low` / `high` / `max`). Hermes Desktop may still show its generic ladder for plugin providers; a level the model does not offer is clamped to an offered variant at prompt time, never sent as-is. Unset effort keeps OpenCode's default.

### Images and media

Per-model input modalities (text/image/audio/video/pdf) sync from OpenCode's live catalog.

- Image attachments work natively for vision-capable models.
- `vision_analyze` / screenshots return images natively to a vision-capable main model in companion mode; text-only models fall back to Hermes' auxiliary vision lane.
- A known-unsupported modality fails explicitly before prompting.
- Remote http(s) media is forwarded as a link only; the model may not see its content.

See [docs/KNOWN_GAPS.md](docs/KNOWN_GAPS.md) for audio/video/pdf and envelope-mode details.

## How conversations behave

- One Hermes conversation maps to one OpenCode session. Later turns send only the new delta; model/effort switches reconfigure the same session.
- `/new` starts a new OpenCode session naturally. Hermes compression, undo/retry, and other divergence seed a replacement candidate; the old session is deleted only after the replacement proves itself.
- Steering/redirect messages continue the same OpenCode conversation.
- If the bound OpenCode session was deleted or pruned, the bridge reseeds a replacement with the full transcript in the same turn instead of failing the chat.
- Auxiliary calls (title, compression summary, aux vision) are stateless and do not enter your main OpenCode conversation.
- OpenCode compaction is disabled in bridge workspaces; Hermes owns compression.

## Troubleshooting

### Thinking only shows after the answer

Old chat frozen on legacy `acp://` route, or streaming config off. See [Live thinking / streaming](#live-thinking--streaming). Verify in logs: diagnostics should show `stream=True`.

### Model not found / wrong model in picker

- Confirm the model exists in your OpenCode CLI catalog and, for paid models, that OpenCode is authenticated.
- Clear stale Hermes model cache and restart: `rm -f ~/.hermes/provider_models_cache.json`
- Use the `provider__model` id form when setting a default.

### Free usage limit, but OpenCode GUI works

Free limits are enforced by OpenCode's server and can differ by request shape. Do not add workspace `permissions: deny *` — an empty tool snapshot triggers free-tier refusal (proven live). If it persists, test the same model directly:

```sh
opencode run --model opencode/deepseek-v4.1-flash-free "say ok"
```

If direct CLI works and Hermes does not, open an issue with bridge diagnostics (mode, model, `stream=`, path) — no prompt content or secrets.

### `session not found`

Update to the latest bridge and restart the gateway. Current versions reseed the same Hermes chat automatically when the bound OpenCode session is gone. A new Hermes chat also works, but should not be necessary.

### Plugin updated but behavior did not change

Plugins are per profile, and a running backend keeps imported code. Update the exact profile you use, verify its version, and restart its gateway:

```sh
hermes -p <profile> plugins update opencode-bridge
grep version ~/.hermes/profiles/<profile>/plugins/opencode-bridge/plugin.yaml
hermes -p <profile> gateway restart
```

### OpenCode executable not found

Install OpenCode, or set `HERMES_OPENCODE_ACP_COMMAND` to its full executable path in the Hermes backend environment and restart the backend.

### Effort menu shows levels the model does not have

Known Hermes Desktop limitation for plugin providers: the menu may show the generic ladder. The bridge clamps to the model's real variants at prompt time. See [docs/KNOWN_GAPS.md](docs/KNOWN_GAPS.md).

## Security and privacy

**Not an OS sandbox.** OpenCode is a trusted executable running as your OS user. Workspace policy and protocol refusals constrain the integration; they are not kernel isolation. OpenCode still loads its own config/login and may load operator-configured plugins or hooks. Do not use this bridge with an OpenCode configuration that re-enables native tools, and do not point the executable override at an untrusted program.

- Prompts, history, tool schemas, arguments/results, and normal Hermes context go to OpenCode and the selected model provider. Their terms and privacy/retention rules apply. Some free models use data for improvement or prohibit confidential data.
- The plugin never reads, copies, refreshes, or writes vendor credential files, `.env`, Hermes `auth.json`, browser cookies, or keychains.
- The OpenCode child receives an allowlist of OS/HOME/PATH/XDG, Windows profile, locale, certificate, and proxy environment values — not arbitrary parent variables. Hermes/provider API-key variables and inherited YOLO settings are excluded.
- The plugin performs no direct network requests, installs no tools, sends no telemetry, auto-approves nothing, and changes no Hermes core code.
- Use only where OpenCode and the model provider permit your workload. Do not evade access restrictions, quotas, account requirements, or rate limits, and do not use this as an inference service for third parties.

See [SECURITY.md](SECURITY.md), [OpenCode's model/privacy notices](https://opencode.ai/v2/docs/console/models/), and [OpenCode's terms](https://opencode.ai/legal/terms-of-service). Never send secrets or regulated/private data unless the applicable terms expressly permit it.

## Verify your install

Offline test suite (no Hermes, OpenCode, credentials, or network needed):

```sh
python -m unittest discover -s tests -v
```

Optional real-CLI ACP check (no inference prompt):

```sh
python tests/smoke_cli.py
```

Hermes plugin checks:

```sh
hermes plugins validate /path/to/hermes-opencode-bridge --install-deps --json
hermes plugins doctor /path/to/hermes-opencode-bridge --ci
```

## Contributing

Keep Hermes's tool loop intact. No private Hermes core imports, credential-store access, silent model fallback, permission auto-approval, self-updating code, or telemetry. Run the offline suite and Hermes validator before requesting review. Live inference is deliberately absent from CI.

## License and attribution

MIT; see [LICENSE](LICENSE).

Fork/rename of [cryptobredda/hermes-opencode-free-acp](https://github.com/cryptobredda/hermes-opencode-free-acp) (MIT, upstream attribution kept in LICENSE). The upstream plugin was free-models-only; this bridge generalizes it to every model the OpenCode CLI offers.

Built on the public [Hermes model-provider interface](https://hermes-agent.nousresearch.com/docs/developer-guide/model-provider-plugin) and [Agent Client Protocol](https://agentclientprotocol.com/).
