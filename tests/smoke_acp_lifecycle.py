"""Opt-in real OpenCode ACP lifecycle smoke, without inference.

Proves session/new, model/mode confirmation, session/fork, fork
close/delete, subprocess stop without deletion, session/resume of the
same session ID in a fresh subprocess (gateway-restart equivalent),
main close/delete, and that resuming a deleted session fails over to
a new session instead of claiming success. Sends no chat prompt.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import uuid

from support import client as acp, constants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--command", help="Operator-selected OpenCode executable")
    source.add_argument("--npm-prefix", type=Path,
                        help="Test an npm install's actual platform-specific .bin launcher")
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    command = args.command
    if args.npm_prefix:
        name = "opencode.cmd" if os.name == "nt" else "opencode"
        command = str((args.npm_prefix / "node_modules/.bin" / name).resolve())
    client = acp.OpenCodeBridgeClient(command=command)
    identity = os.environ.get("HERMES_HOME", "") + "|lifecycle-smoke|" + uuid.uuid4().hex
    workspace = client._make_workspace(identity)
    steps = []
    main_sid = None
    try:
        conn = acp._Connection(client, args.timeout, workspace=workspace,
                               owned_workspace=False)
        main_sid = conn.sid
        advertised = set(acp.options(acp.config_option(conn.session, "model")))
        models = [constants.decode_model_id(m) for m in constants.FALLBACK_MODELS
                  if constants.decode_model_id(m) in advertised]
        if not models:
            raise RuntimeError("No fallback models advertised; no inference attempted")
        client._configure(conn, models[0], None, args.timeout)
        steps.append("session/new+configure")
        forked = conn.request("session/fork",
                              {"sessionId": main_sid, "cwd": workspace,
                               "mcpServers": []}, args.timeout)
        fork_sid = forked.get("sessionId")
        if not fork_sid or fork_sid == main_sid:
            raise RuntimeError("session/fork did not return a distinct session ID")
        steps.append("session/fork")
        for method in ("session/close", "session/delete"):
            conn.request(method, {"sessionId": fork_sid}, args.timeout)
        steps.append("fork close+delete")
        # Gateway restart equivalent: stop subprocess, keep session.
        conn.close(delete_session=False, remove_workspace=False)
        steps.append("subprocess stop, session kept")
        conn = acp._Connection(client, args.timeout, workspace=workspace,
                               owned_workspace=False, resume_sid=main_sid)
        if not conn.resumed or conn.sid != main_sid:
            raise RuntimeError(
                f"session/resume did not reattach main session "
                f"(resumed={conn.resumed}, same_sid={conn.sid == main_sid})")
        steps.append("session/resume same sid")
        client._configure(conn, models[0], None, args.timeout)
        steps.append("configure after resume")
        if not conn.close(delete_session=True, remove_workspace=False):
            raise RuntimeError("main session/delete was not confirmed")
        steps.append("main close+delete confirmed")
        conn = acp._Connection(client, args.timeout, workspace=workspace,
                               owned_workspace=False, resume_sid=main_sid)
        if conn.resumed or conn.resume_failed_sid != main_sid or conn.sid == main_sid:
            raise RuntimeError("resuming a deleted session did not fail over cleanly")
        steps.append("deleted-session resume fails over to new sid")
        conn.close(delete_session=True, remove_workspace=False)
        print(json.dumps({"ok": True, "platform": sys.platform,
                          "bridge_version": constants.VERSION,
                          "command": client.command, "model": models[0],
                          "steps": steps, "inference_requested": False},
                         ensure_ascii=True, indent=2))
    finally:
        client.close()
        import shutil
        shutil.rmtree(workspace, ignore_errors=True)


if __name__ == "__main__":
    main()
