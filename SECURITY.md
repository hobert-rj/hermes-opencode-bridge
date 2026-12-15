# Security policy

Report a vulnerability privately using this repository's GitHub private vulnerability reporting feature when available, or privately to the repository owner. Do not put secrets, full private prompts, credentials or unredacted vendor logs in issues.

This provider is an unofficial local integration, not a security sandbox or authorization to use OpenCode. OpenCode itself and any user-configured vendor plugins/hooks remain trusted executable code. Workspace denial rules, protocol refusals and validation are defense in depth, not an OS isolation boundary.

The intended boundaries are:

- No direct credential-store access by plugin code, no arbitrary parent credential inheritance, and no client impersonation.
- Companion mode removes native tools from the catalog and parks `hermes_*` calls on a per-connection loopback HTTP endpoint (127.0.0.1, ephemeral port, per-connection bearer token passed only through the OpenCode subprocess environment). Calls are validated against the offered tool set, active session, prompt generation, and tool_choice; each call id is delivered and answered at most once per prompt generation, stale call ids from a previous prompt park fresh instead of replaying, answered/errored tombstones are bounded, and aborting one session (main vs fork) does not abort the other. Native tool-call notifications are ignored, not executed; permission requests are cancelled and file/terminal operations refused.
- No automatic permission approvals or execution of model-supplied shell commands by the bridge.
- No inference on an unconfirmed or unadvertised model: the exact requested model must be in the CLI's live catalog and confirmed selected before any prompt, with no silent fallback to another (e.g. paid) model. Paid models the user explicitly selects bill the user's own OpenCode/provider account.
- No direct dispatch of OpenCode-native tool calls; remote tool calls must match Hermes's supplied tool inventory and choice.
- No private Hermes imports, runtime monkey-patches, self-updater or telemetry.
- Cancellation and timeout clean up the plugin's own transport; unrelated user processes are not targeted.

On Windows the plugin may use the OS `cmd.exe` solely to run an operator-selected `.cmd`/`.bat` OpenCode launcher. It quotes fixed arguments, disables AutoRun/delayed expansion and rejects unsafe expansion; it never passes model text to that shell. A suspended process is assigned to a private Windows Job Object before it runs. The job is used for descendant cleanup, not as an authorization or OS sandbox. No PowerShell execution-policy override, administrator elevation or third-party process-killer is used.

Use the included offline tests to reproduce issues without exposing private model inputs. Consult README.md for data flow, subprocess/environment behavior, platform verification and known limits.
