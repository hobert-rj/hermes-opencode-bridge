# Security policy

This policy covers the public repository
[hobert-rj/hermes-opencode-bridge](https://github.com/hobert-rj/hermes-opencode-bridge).
Only the latest release on `main` is supported with security fixes.

## Reporting a vulnerability

Use GitHub private vulnerability reporting for this repository if it is
enabled:
<https://github.com/hobert-rj/hermes-opencode-bridge/security/advisories/new>

If that page is unavailable, open a public issue that only asks the maintainer
for a private reporting channel. Do **not** put exploit details, secrets,
credentials, full private prompts, or unredacted logs in a public issue.

Include, through the private channel:

- affected bridge version/commit, Hermes version, OpenCode CLI version, OS;
- the smallest reproduction you can share, preferably with the offline tests;
- impact and any logs with secrets and private prompt content removed.

## Security model

This provider is an unofficial local integration. It is **not an OS sandbox**
and not authorization to use OpenCode or any model provider. OpenCode is a
trusted executable running as your OS user; OpenCode configuration, plugins,
hooks, and login state remain trusted code/data. Workspace policies, protocol
refusals, and validation are defense in depth, not kernel isolation. Broader
OpenCode or managed/system configuration can override bridge workspace policy,
so do not use the bridge with a configuration that re-enables native tools.

### Tool execution boundary

Hermes is the harness. The bridge does not execute model-supplied shell
commands and does not auto-approve permissions.

- **Companion mode (default):** a TypeScript plugin seeded into the private
  per-conversation workspace removes native OpenCode tools from the catalog
  and registers the current Hermes tools under their exposed names (no
  `hermes_` prefix; Hermes `terminal` is exposed as `shell_exec` and mapped
  back before dispatch). Workspace policy denies `tool.use *` and allows only
  the exact exposed names plus the inert `noop` placeholder. The plugin
  executor never executes: it parks each call on a per-connection loopback
  HTTP endpoint (`127.0.0.1`, ephemeral port, per-connection bearer token
  passed only through the OpenCode subprocess environment). Calls are
  validated against the bearer token, offered tool set, active session,
  prompt generation, and `tool_choice`; arguments must be a JSON object.
  Hermes validates, approves, and executes; the result resumes the same ACP
  prompt. Each call id is delivered and answered at most once per prompt
  generation.
- **Envelope mode (`HERMES_OPENCODE_BRIDGE_MODE=acp`) and aux/stateless
  turns:** native OpenCode tools remain visible to the model but execution is
  denied by policy; ACP permission requests are cancelled and file/terminal
  requests refused. Tool calls return to Hermes as validated envelopes.
  Malformed, incomplete, unadvertised, or `tool_choice`-violating calls fail
  rather than dispatch.

Transcript labels (`[USER]`, `[TOOL RESULT id=...]`, plain steering text) are
a readability format, **not a security boundary**. Injected content in tool
results, files, or web pages can still try to persuade the model. The actual
dispatch boundary is Hermes tool validation and approval.

### Model and billing boundary

- No inference on an unconfirmed or unadvertised model: the exact requested
  model must be in the OpenCode CLI's live catalog and confirmed selected
  before any prompt. There is no silent fallback to another model.
- Paid models explicitly selected bill the user's own OpenCode/provider
  account. Auxiliary selection never silently chooses a paid model.
- The bridge does not impersonate another client, access OpenCode's inference
  API directly, or evade quotas, account requirements, or rate limits.

### Credentials, environment, and data flow

- Plugin code does not read, copy, refresh, or write vendor credential files,
  Hermes `auth.json`, browser cookies, or keychains. OpenCode owns its own
  login under your home directory.
- The OpenCode child receives an allowlist of OS/HOME/PATH/XDG, Windows
  profile, locale, certificate, and proxy environment values. Hermes/provider
  API-key variables, inline OpenCode config, arbitrary parent variables, and
  inherited YOLO settings are excluded. Operator-configured proxy URLs are
  forwarded as network configuration and may contain proxy credentials; they
  are not logged.
- Prompts, conversation history, tool schemas, tool arguments/results,
  attachments, and normal Hermes context are handed to OpenCode and leave the
  machine for OpenCode and the selected model provider. Their terms and
  privacy/retention rules apply. Some free models use data for improvement or
  prohibit confidential data. Never send secrets or regulated/private data
  unless the applicable terms expressly permit it.
- Durable bridge state stores session ids and transcript hashes/roles, not
  transcript content. Diagnostics log hashes, mode, model, effort, counts,
  and stream state — not prompt content. Vendor error text is sanitized and
  truncated before display.
- The plugin itself makes no direct network requests, installs no tools,
  sends no telemetry, has no self-updater, imports no private Hermes modules,
  and monkey-patches nothing. OpenCode's own network, config, cache, and
  conversation-record behavior still applies.

### Process cleanup

Cancellation and timeout clean up only the bridge's own ACP subprocess tree;
unrelated user processes are not targeted. Linux/macOS use a separate process
group. On Windows, a suspended process joins a private Job Object before it
runs, so descendants cannot escape cleanup; the job is a cleanup mechanism,
not a sandbox. A Windows environment that disallows Job Objects fails closed.

On Windows the plugin may use the OS `cmd.exe` solely to run an
operator-selected `.cmd`/`.bat` OpenCode launcher. It uses fixed quoted
arguments, disables AutoRun and delayed expansion, rejects unsafe expansion,
and never passes model text to that shell. No PowerShell execution-policy
override, administrator elevation, or third-party process-killer is used. The
operator-selected executable override (`HERMES_OPENCODE_ACP_COMMAND`) is
trusted input: never point it at an untrusted program.

## Known limits

See [docs/KNOWN_GAPS.md](docs/KNOWN_GAPS.md). In particular: two Hermes
processes driving the same conversation concurrently have no cross-process
lock; remote media is link-only; and there is no bridge-invented cap on parked
tool-call bodies or media bytes (Hermes/OpenCode own preparation and
budgeting).

Use the offline tests to reproduce issues without exposing private model
inputs:

```sh
python -m unittest discover -s tests -v
```
