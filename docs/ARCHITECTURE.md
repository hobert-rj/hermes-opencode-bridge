# Architecture notes

How the bridge works internally. For install/use, see the [README](../README.md).

## What is different?

- The official installed `opencode acp` process makes model requests. The plugin does not imitate OpenCode HTTP headers or access its inference API directly.
- OpenCode runs its normal **Build** agent in a unique restricted workspace per conversation/call under the user data home (`~/.local/share/opencode-bridge/<profile-hash>/<scope-hash>/` on Linux, XDG/platform equivalents elsewhere; seeded from the included `workspace/opencode.json`; stateless workspaces are removed on close, pooled main workspaces persist for resume), so chats do not collide in one OpenCode project. In companion mode (default) a small TypeScript plugin seeded into the pooled workspace removes every native tool from the catalog and registers the current Hermes tools under their exposed names (no prefix; `terminal` as `shell_exec`); its executor parks calls to the bridge over loopback and never executes. Workspace policy denies `tool.use *` and allows only the exact exposed names plus `noop` (never permissions deny-all, which empties the tool snapshot and the free tier refuses — proven live 2026-12-14). ACP file/terminal requests are rejected and permission requests are cancelled.
- Hermes validates and executes parked native calls under its own approvals; results resume the same ACP prompt. Aux/stateless/recovery turns and flag-off mode use the retained `<hermes_tool_call>` envelope text protocol. The plugin never executes tool commands itself.
- Every model in the CLI's live catalog can be requested — free and paid. The exact requested model must be present in that catalog and confirmed selected before a prompt is sent; selection failure never continues on a different model.
- The transport is **Python standard library only**, with no private Hermes imports, monkey-patches, telemetry, Node/npm dependency of its own, or self-updater. OpenCode itself remains a separately installed runtime dependency.

The catalog-listed [oc-free-provider](https://github.com/anpicasso/hermes-oc-free-provider) takes a different, direct-HTTP approach. [opencode-hermes-acp](https://github.com/trojan-lord/opencode-hermes-acp) delegates actions to OpenCode's agent. This implementation instead combines actual CLI/ACP inference with Hermes-owned actions and a general model bridge.
