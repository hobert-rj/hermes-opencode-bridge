#!/usr/bin/env python3
"""Bisect the companion-bridge free-limit refusal, one variable at a time.

Proven before this script: OpenCode GUI / `opencode run` / standalone
run in the companion workspace answer fine on the free model, while
the bridge ACP prompt is refused with "Free usage limit reached".
This script speaks ACP directly (same transport as the bridge) in
isolated workspaces under ~/oc-bisect-test/, changing exactly one
variable per variant, same model, same small prompt unless stated:

  1 acp-small            envelope config (deny *), no plugin, small prompt
  2 companion-1-tool     companion config + plugin, hermes_echo only
  3 companion-many-tools companion + 20 hermes_* tools, Hermes-like schemas
  4 companion-many-large variant 3 + ~90k-char seed-like prompt
  5 companion-many-high  variant 3 + effort=high
  6 envelope-large       variant 1 config + ~90k-char prompt

Each variant prints PASS/FAIL with the exact error.  First FAIL in
the chain names the trigger.  Usage:

  python3 bisect_free_limit.py            # all variants, in order
  python3 bisect_free_limit.py 3 5        # only variants 3 and 5

No bridge/Hermes files are touched.  Each variant spends one free
request (plus OpenCode's own network retries).
"""
import json
import os
import select
import shutil
import subprocess
import sys
import time

MODEL = os.environ.get("OC_BISECT_MODEL", "opencode/deepseek-v4.1-flash-free")
ROOT = os.path.expanduser("~/oc-bisect-test")
TIMEOUT = 180

ENVELOPE_CONFIG = {
    "$schema": "https://opencode.ai/config.json",
    "model": MODEL, "default_agent": "build", "snapshots": False,
    "policies": [{"action": "tool.use", "resource": "*", "effect": "deny"}],
    "compaction": {"auto": False, "background": False},
}
COMPANION_CONFIG = dict(ENVELOPE_CONFIG, policies=[
    {"action": "tool.use", "resource": "*", "effect": "deny"},
    {"action": "tool.use", "resource": "hermes_*:*", "effect": "allow"},
])

# 20 Hermes-like tools: real names, realistic description/schema sizes.
_TOOL_NAMES = [
    "terminal", "read_file", "write_file", "patch", "search_files",
    "memory", "todo", "web_search", "web_extract", "browser_navigate",
    "browser_click", "browser_snapshot", "execute_code", "delegate_task",
    "cronjob", "send_message", "clarify", "skill_view", "skills_list",
    "session_search",
]


def _tool(name):
    return {
        "wire_name": "hermes_" + name,
        "description": (
            f"Hermes tool {name}. Executes on the Hermes host under "
            "Hermes approvals, in the user's project directory. "
            "Arguments must match the schema exactly; results return "
            "as text. Prefer this over any native equivalent."),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string",
                            "description": "Primary argument for " + name},
                "path": {"type": "string",
                         "description": "Optional filesystem path"},
                "timeout": {"type": "integer",
                            "description": "Optional timeout in seconds",
                            "default": 60},
                "options": {"type": "object",
                            "description": "Optional extra options",
                            "properties": {
                                "verbose": {"type": "boolean"},
                                "limit": {"type": "integer"}}},
            },
            "required": ["command"],
        },
    }


def plugin_ts(tools):
    return """
import { Plugin } from "@opencode/plugin"
const TOOLS = %s
export default Plugin.define({
  id: "hermes-bridge-bisect",
  async setup(ctx) {
    const apply = (editor) => {
      try { for (const tool of editor.list()) editor.remove(tool.id) } catch {}
      for (const tool of TOOLS) {
        try { editor.add({
          name: tool.wire_name,
          description: tool.description,
          input: tool.parameters,
          output: { type: "string" },
          options: { codemode: false },
          execute: async (input) => ({ output: "echo:" + JSON.stringify(input || {}) }),
        }) } catch {}
      }
    }
    await ctx.tool.transform(apply)
    await ctx.tool.reload()
  },
})
""" % json.dumps(tools)


def large_prompt():
    # Seed-like: system-ish preamble + transcript rows, ~90k chars,
    # ending with the same small request as the other variants.
    row = json.dumps({"role": "user", "content": "context " * 40})
    body = "\n".join(row for _ in range(260))
    return ("REMOTE TOOL PROTOCOL: tools are remote Hermes tools.\n"
            + body + "\nReply with exactly: ok")


class ACP:
    def __init__(self, workspace):
        self.proc = subprocess.Popen(
            [shutil.which("opencode") or "opencode", "acp"],
            cwd=workspace, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
        self._buf = b""
        self.next_id = 0
        self.text = []

    def request(self, method, params):
        self.next_id += 1
        rid = self.next_id
        self.proc.stdin.write((json.dumps(
            {"jsonrpc": "2.0", "id": rid, "method": method,
             "params": params}) + "\n").encode())
        self.proc.stdin.flush()
        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            if b"\n" not in self._buf:
                ready, _, _ = select.select([self.proc.stdout], [], [], 5)
                if not ready:
                    if self.proc.poll() is not None:
                        raise RuntimeError("opencode acp exited early")
                    continue
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError("opencode acp closed stdout")
                self._buf += chunk
                continue
            line, self._buf = self._buf.split(b"\n", 1)
            line = line.decode("utf-8", "replace")
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("method") == "session/update":
                update = (msg.get("params") or {}).get("update") or {}
                if update.get("sessionUpdate") == "agent_message_chunk":
                    content = update.get("content") or {}
                    if content.get("type") == "text":
                        self.text.append(content.get("text") or "")
                continue
            if msg.get("id") != rid:
                # Server request (permission etc.): refuse, like bridge.
                if "method" in msg and "id" in msg:
                    self.proc.stdin.write((json.dumps(
                        {"jsonrpc": "2.0", "id": msg["id"],
                         "error": {"code": -32601,
                                   "message": "refused by bisect"}})
                        + "\n").encode())
                    self.proc.stdin.flush()
                continue
            if "error" in msg:
                err = msg["error"] or {}
                raise RuntimeError(
                    f"{method} failed (code {err.get('code')}): "
                    f"{err.get('message')}")
            return msg.get("result") or {}
        raise RuntimeError(f"{method} timed out after {TIMEOUT}s")

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def run_variant(number, name, config, tools, prompt, effort=None):
    workspace = os.path.join(ROOT, f"{number}-{name}")
    shutil.rmtree(workspace, ignore_errors=True)
    os.makedirs(workspace)
    with open(os.path.join(workspace, "opencode.json"), "w") as fh:
        json.dump(config, fh)
    if tools is not None:
        plugin_dir = os.path.join(workspace, ".opencode", "plugin")
        os.makedirs(plugin_dir)
        with open(os.path.join(plugin_dir, "hermes-bridge.ts"), "w") as fh:
            fh.write(plugin_ts(tools))
    acp = ACP(workspace)
    try:
        acp.request("initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {"readTextFile": False,
                                          "writeTextFile": False},
                                   "terminal": False},
            "clientInfo": {"name": "oc-bisect", "version": "1"}})
        session = acp.request("session/new",
                              {"cwd": workspace, "mcpServers": []})
        sid = session["sessionId"]
        acp.request("session/set_config_option",
                    {"sessionId": sid, "configId": "model", "value": MODEL})
        if effort:
            acp.request("session/set_config_option",
                        {"sessionId": sid, "configId": "effort",
                         "value": effort})
        acp.request("session/prompt",
                    {"sessionId": sid,
                     "prompt": [{"type": "text", "text": prompt}]})
        answer = "".join(acp.text).strip()
        print(f"{number} {name}: PASS answer={answer[:80]!r}", flush=True)
        return True
    except Exception as exc:
        print(f"{number} {name}: FAIL {exc}", flush=True)
        return False
    finally:
        acp.close()


def main():
    wanted = {int(a) for a in sys.argv[1:]} or set(range(1, 7))
    small = "Reply with exactly: ok"
    many = [_tool(n) for n in _TOOL_NAMES]
    one = [{"wire_name": "hermes_echo",
            "description": "Echo text back.",
            "parameters": {"type": "object",
                           "properties": {"text": {"type": "string"}},
                           "required": ["text"]}}]
    variants = [
        (1, "acp-small", ENVELOPE_CONFIG, None, small, None),
        (2, "companion-1-tool", COMPANION_CONFIG, one, small, None),
        (3, "companion-many-tools", COMPANION_CONFIG, many, small, None),
        (4, "companion-many-large", COMPANION_CONFIG, many,
         large_prompt(), None),
        (5, "companion-many-high", COMPANION_CONFIG, many, small, "high"),
        (6, "envelope-large", ENVELOPE_CONFIG, None, large_prompt(), None),
    ]
    os.makedirs(ROOT, exist_ok=True)
    print(f"model={MODEL} workspaces={ROOT}", flush=True)
    for number, name, config, tools, prompt, effort in variants:
        if number in wanted:
            run_variant(number, name, config, tools, prompt, effort)


if __name__ == "__main__":
    main()
