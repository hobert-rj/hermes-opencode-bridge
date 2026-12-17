"""Companion plugin mode tests: parked native Hermes tools.

Fake ACP simulates the companion executor by POSTing to the loopback
endpoint from inside session/prompt and blocking for the result, so
the full Hermes boundary is exercised: first call returns tool_calls
while the ACP prompt stays parked, second call delivers the result
and the same prompt/session finishes.  Flag-off envelope path and
aux envelope fallback are tested alongside.
"""
import json
import os
from pathlib import Path
import unittest
import urllib.request

from support import ROOT, client as acp
import importlib
import sys
import tempfile
companion = importlib.import_module(acp.__package__ + ".companion")
TOOLS = [{"type": "function", "function": {
    "name": "check_connection",
    "parameters": {"type": "object",
                   "properties": {"status": {"type": "string"}}}}}]


class CompanionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = str(Path(self.tmp.name) / "fake.log")
        self._saved_env = {k: os.environ.get(k) for k in
                           ("FAKE_ACP_LOG", "XDG_DATA_HOME", "HERMES_HOME")}
        os.environ["FAKE_ACP_LOG"] = self.log
        os.environ["XDG_DATA_HOME"] = str(Path(self.tmp.name) / "data")
        os.environ["HERMES_HOME"] = str(Path(self.tmp.name) / "profile")
        os.environ["HERMES_OPENCODE_BRIDGE_CATALOG"] = "full"
        acp._POOL.clear()

    def tearDown(self):
        for pooled in list(acp._POOL.values()):
            for parked in (pooled.parked, pooled.candidate_parked,
                           pooled.fork_parked):
                if parked is not None:
                    parked.abort("test teardown")
            pooled.conn.close()
            if pooled.candidate_conn:
                pooled.candidate_conn.close(delete_session=True,
                                            remove_workspace=False)
        acp._POOL.clear()
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        acp.drain_aux_pool()
        self.tmp.cleanup()

    def client(self, scenario="normal"):
        code = (f"import os, runpy, sys; os.environ['FAKE_ACP_LOG']={self.log!r}; "
                f"sys.argv=['fake_acp.py',{scenario!r}]; "
                f"runpy.run_path({str(ROOT / 'tests/fake_acp.py')!r}, run_name='__main__')")
        return acp.OpenCodeBridgeClient(command=sys.executable, args=["-c", code])

    def records(self):
        if not Path(self.log).exists():
            return []
        return [json.loads(line) for line in Path(self.log).read_text().splitlines()]

    def call(self, messages, scenario="companion-tool", scope="scope-1",
             tools=TOOLS, stream=False, **kwargs):
        return self.client(scenario).chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=messages, tools=tools, timeout=10, stream=stream,
            hermes_cache_scope_id=scope, **kwargs)

    def test_parked_tool_call_resumes_same_prompt(self):
        m1 = [{"role": "user", "content": "check it"}]
        r1 = self.call(m1)
        message = r1.choices[0].message
        self.assertEqual(r1.choices[0].finish_reason, "tool_calls")
        self.assertEqual(len(message.tool_calls), 1)
        call = message.tool_calls[0]
        self.assertTrue(call.id.startswith("call_"))
        self.assertNotEqual(call.id, "companion-call-1")
        self.assertEqual(call.function.name, "check_connection")
        self.assertEqual(json.loads(call.function.arguments),
                         {"status": "ok"})
        self.assertEqual(message.reasoning_content, "checking")
        # Prompt still parked: only one ACP prompt so far.
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len(prompts), 1)
        self.assertNotIn("REMOTE TOOL PROTOCOL", prompts[0]["text"])
        self.assertNotIn("check_connection", prompts[0]["text"])
        m2 = m1 + [
            {"role": "assistant", "content": message.content,
             "tool_calls": [{"id": call.id, "type": "function",
                             "function": {"name": call.function.name,
                                          "arguments": call.function.arguments}}]},
            {"role": "tool", "tool_call_id": call.id,
             "content": "all good"}]
        r2 = self.call(m2)
        self.assertEqual(r2.choices[0].message.content,
                         "COMPANION_RESULT:all good")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len(prompts), 1)  # same prompt resumed
        sessions = [r for r in self.records() if r["event"] == "session/new"]
        self.assertEqual(len(sessions), 1)

    def test_exact_retry_returns_same_call_no_duplicate_prompt(self):
        m1 = [{"role": "user", "content": "check it"}]
        r1 = self.call(m1)
        r2 = self.call(m1)  # Hermes retry, answer lost
        self.assertEqual(r2.choices[0].message.tool_calls[0].id,
                         r1.choices[0].message.tool_calls[0].id)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len(prompts), 1)

    def test_parallel_calls_batch_and_resume(self):
        m1 = [{"role": "user", "content": "check both"}]
        r1 = self.call(m1, scenario="companion-parallel")
        calls = r1.choices[0].message.tool_calls
        self.assertEqual(len({c.id for c in calls}), 2)
        self.assertTrue(all(c.id.startswith("call_") for c in calls))
        m2 = m1 + [{"role": "assistant", "content": "",
                    "tool_calls": [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.function.name,
                                      "arguments": c.function.arguments}}
                        for c in calls]}] + [
            {"role": "tool", "tool_call_id": next(
                c.id for c in calls
                if json.loads(c.function.arguments)["status"] == "one"),
             "content": "first"},
            {"role": "tool", "tool_call_id": next(
                c.id for c in calls
                if json.loads(c.function.arguments)["status"] == "two"),
             "content": "second"}]
        r2 = self.call(m2, scenario="companion-parallel")
        self.assertEqual(r2.choices[0].message.content,
                         "PARALLEL:first|second")

    def test_mismatch_aborts_parked_and_reseeds(self):
        m1 = [{"role": "user", "content": "check it"}]
        self.call(m1)
        # User ignores tool result, sends unrelated divergent turn.
        r = self.call([{"role": "user", "content": "different history"},
                       {"role": "assistant", "content": "x"},
                       {"role": "user", "content": "new ask"}],
                      scenario="normal")
        self.assertEqual(r.choices[0].message.content, "FAKE_ACP_OK")

    def test_streaming_reasoning_and_tool_calls(self):
        chunks = list(self.call(
            [{"role": "user", "content": "check it"}], stream=True))
        reasoning = "".join(
            c.choices[0].delta.reasoning_content or "" for c in chunks)
        self.assertEqual(reasoning, "checking")
        final = chunks[-1]
        self.assertEqual(final.choices[0].finish_reason, "tool_calls")
        self.assertEqual(
            final.choices[0].delta.tool_calls[0].function.name,
            "check_connection")

    def test_reasoning_once_canonical_carrier_not_content(self):
        chunks = list(self.call(
            [{"role": "user", "content": "check it"}], stream=True))
        self.assertEqual("".join(
            c.choices[0].delta.reasoning_content or "" for c in chunks),
            "checking")
        self.assertTrue(all(
            c.choices[0].delta.reasoning is None for c in chunks))
        self.assertNotIn("checking", "".join(
            c.choices[0].delta.content or "" for c in chunks))
        call = chunks[-1].choices[0].delta.tool_calls[0]
        messages = [
            {"role": "user", "content": "check it"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": call.id, "type": "function",
                             "function": {"name": call.function.name,
                                          "arguments": call.function.arguments}}]},
            {"role": "tool", "tool_call_id": call.id,
             "content": "all good"}]
        final = list(self.call(messages, stream=True))
        self.assertEqual("".join(
            c.choices[0].delta.content or "" for c in final),
            "COMPANION_RESULT:all good")
        self.assertEqual("".join(
            c.choices[0].delta.reasoning_content or "" for c in final), "")
        result = self.call(
            [{"role": "user", "content": "hi"}], scenario="thought",
            scope="scope-thought")
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")
        self.assertEqual(
            result.choices[0].message.reasoning_content,
            "private planning")
        self.assertIsNone(result.choices[0].message.reasoning)

    def test_workspace_seeds_plugin_and_policy(self):
        self.call([{"role": "user", "content": "hi"}], scenario="normal")
        pooled = next(iter(acp._POOL.values()))
        workspace = Path(pooled.conn.workspace)
        plugin = workspace / ".opencode" / "plugin" / "hermes-bridge.ts"
        self.assertTrue(plugin.is_file())
        text = plugin.read_text()
        self.assertIn("editor.remove(tool.id)", text)
        self.assertIn('output: { type: "string" }', text)
        self.assertIn("codemode: false", text)
        config = json.loads((workspace / "opencode.json").read_text())
        self.assertNotIn("plugins", config)  # auto-discovery loads it
        resources = [p["resource"] for p in config["policies"]]
        self.assertEqual(resources[0], "*")
        self.assertIn("check_connection:*", resources)
        self.assertIn("noop:*", resources)
        self.assertTrue(all(p["effect"] == "allow"
                            for p in config["policies"][1:]))
        self.assertNotIn("permissions", config)
        self.assertIn(f"companion plugin v{acp.VERSION}", text)
        self.assertEqual(
            (workspace / ".hermes-bridge-version").read_text(),
            acp.VERSION + "\n")

    def test_stale_pooled_plugin_restarts_and_reseeds(self):
        # Live failure 2026-12-15: after updating to 0.4.2, durable
        # workspaces still held the pre-0.4.2 context-hook plugin
        # and the pooled subprocess kept running it.  A stale
        # version stamp / stale seeded file must re-seed and
        # restart the subprocess, resuming the same session.
        self.call([{"role": "user", "content": "hi"}], scenario="normal")
        pooled = next(iter(acp._POOL.values()))
        workspace = Path(pooled.conn.workspace)
        plugin = workspace / ".opencode" / "plugin" / "hermes-bridge.ts"
        plugin.write_text(
            '// stale\nawait ctx.session.hook("context", async () => {})\n')
        (workspace / ".hermes-bridge-version").write_text("0.4.1\n")
        pooled.conn.plugin_version = "0.4.1"
        r = self.call(
            [{"role": "user", "content": "hi"},
             {"role": "assistant", "content": "FAKE_ACP_OK"},
             {"role": "user", "content": "again"}],
            scenario="normal")
        self.assertEqual(r.choices[0].message.content, "FAKE_ACP_OK")
        text = plugin.read_text()
        self.assertNotIn('session.hook("context"', text)
        self.assertIn(f"companion plugin v{acp.VERSION}", text)
        self.assertEqual(
            (workspace / ".hermes-bridge-version").read_text(),
            acp.VERSION + "\n")
        pooled = next(iter(acp._POOL.values()))
        self.assertEqual(pooled.conn.plugin_version, acp.VERSION)
        resumes = [r for r in self.records()
                   if r["event"] == "session/resume"]
        self.assertEqual(len(resumes), 1)

    def test_flag_off_envelope_path(self):
        os.environ["HERMES_OPENCODE_BRIDGE_MODE"] = "acp"
        try:
            r = self.call([{"role": "user", "content": "check it"}],
                          scenario="tool")
        finally:
            os.environ.pop("HERMES_OPENCODE_BRIDGE_MODE", None)
        self.assertEqual(
            r.choices[0].message.tool_calls[0].function.name,
            "check_connection")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertIn("REMOTE TOOL PROTOCOL", prompts[0]["text"])
        pooled = next(iter(acp._POOL.values()))
        self.assertIsNone(pooled.conn.companion)
        workspace = Path(pooled.conn.workspace)
        self.assertFalse(
            (workspace / ".opencode" / "plugin" / "hermes-bridge.ts").exists())

    def test_mode_config_default_env_kwarg_invalid(self):
        self.assertEqual(self.client().mode, "companion")
        os.environ["HERMES_OPENCODE_BRIDGE_MODE"] = "envelope"
        try:
            self.assertEqual(self.client().mode, "acp")
        finally:
            os.environ.pop("HERMES_OPENCODE_BRIDGE_MODE", None)
        code = "import sys; sys.argv=['fake_acp.py','normal']"
        explicit = acp.OpenCodeBridgeClient(
            command=sys.executable, args=["-c", code], mode="acp")
        self.assertEqual(explicit.mode, "acp")
        with self.assertRaises(ValueError):
            acp.OpenCodeBridgeClient(
                command=sys.executable, args=["-c", code], mode="bogus")

    def test_mode_switch_same_scope_removes_plugin(self):
        self.call([{"role": "user", "content": "hi"}], scenario="normal")
        pooled = next(iter(acp._POOL.values()))
        workspace = Path(pooled.conn.workspace)
        plugin = workspace / ".opencode" / "plugin" / "hermes-bridge.ts"
        self.assertTrue(plugin.is_file())
        os.environ["HERMES_OPENCODE_BRIDGE_MODE"] = "acp"
        try:
            r = self.call(
                [{"role": "user", "content": "hi"},
                 {"role": "assistant", "content": "FAKE_ACP_OK"},
                 {"role": "user", "content": "again"}],
                scenario="normal")
        finally:
            os.environ.pop("HERMES_OPENCODE_BRIDGE_MODE", None)
        self.assertEqual(r.choices[0].message.content, "FAKE_ACP_OK")
        self.assertFalse(plugin.exists())
        pooled = next(iter(acp._POOL.values()))
        self.assertIsNone(pooled.conn.companion)

    def test_aux_envelope_fallback_no_companion(self):
        result = self.client("tool").chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=[{"role": "user", "content": "aux"}],
            tools=TOOLS, timeout=10)
        self.assertEqual(
            result.choices[0].message.tool_calls[0].function.name,
            "check_connection")
        self.assertEqual(len(acp._POOL), 0)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertIn("REMOTE TOOL PROTOCOL", prompts[0]["text"])


class CompanionServerTests(unittest.TestCase):
    def setUp(self):
        self.server = companion.CompanionServer("full")
        self.server.set_tools(TOOLS, None, active_sid="ses-1")

    def tearDown(self):
        self.server.close()

    def post(self, payload, token=None):
        request = urllib.request.Request(
            self.server.url + "/call",
            data=json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + (token or self.server.token),
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_unauthorized_and_unoffered_and_foreign_refused(self):
        base = {"sessionID": "ses-1", "callID": "c1",
                "name": "check_connection", "input": {}}
        self.assertEqual(self.post(base, token="wrong")[0], 401)
        self.assertEqual(self.post({**base, "name": "shell"})[0], 403)
        self.assertEqual(self.post({**base, "sessionID": "other"})[0], 403)
        self.assertEqual(self.post({**base, "name": "shell"})[0], 403)

    def test_deliver_once_duplicate_unknown(self):
        import threading
        result = {}
        thread = threading.Thread(
            target=lambda: result.update(status=self.post(
                {"sessionID": "ses-1", "callID": "c1",
                 "name": "check_connection",
                 "input": {"status": "ok"}})[0]))
        thread.start()
        batch = self.server.wait_batch(
            __import__("time").monotonic() + 5)
        self.assertEqual([c.call_id for c in batch], ["c1"])
        delivered, unknown = self.server.deliver({"c1": "done"})
        self.assertEqual(delivered, ["c1"])
        delivered, unknown = self.server.deliver({"c1": "again"})
        self.assertEqual(delivered, [])
        self.assertEqual(unknown, ["c1"])
        thread.join(timeout=5)
        self.assertEqual(result["status"], 200)

    def test_exposed_tools_tool_choice(self):
        self.assertEqual(len(companion.exposed_tools(TOOLS, "none", "full")), 1)  # catalog kept, server refuses calls
        forced = companion.exposed_tools(
            TOOLS, {"type": "function",
                    "function": {"name": "check_connection"}})
        self.assertEqual(forced[0]["wire_name"],
                         "check_connection")
        self.assertEqual(companion.exposed_tools(
            TOOLS, {"type": "function",
                    "function": {"name": "missing"}}), [])



class NoContextHookTests(unittest.TestCase):
    def test_plugin_has_no_session_context_hook(self):
        self.assertNotIn('session.hook("context"', companion.PLUGIN_TS)
        self.assertIn('execute.before', companion.PLUGIN_TS)
        self.assertIn('/tools', companion.PLUGIN_TS)

    def test_sync_overwrites_stale_seed_only_when_differs(self):
        client = acp.OpenCodeBridgeClient(
            command=sys.executable, args=["-c", "pass"])
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            plugin = (workspace / ".opencode" / "plugin"
                      / "hermes-bridge.ts")
            plugin.parent.mkdir(parents=True)
            plugin.write_text(
                'await ctx.session.hook("context", async () => {})\n')
            (workspace / "opencode.json").write_text(
                '{"policies": [{"action": "tool.use",'
                ' "resource": "hermes_*:*", "effect": "allow"}]}')
            (workspace / ".hermes-bridge-version").write_text("0.4.1\n")
            changed = client._sync_workspace_mode(
                str(workspace), True, TOOLS, None)
            self.assertTrue(changed)
            text = plugin.read_text()
            self.assertNotIn('session.hook("context"', text)
            self.assertIn(f"companion plugin v{acp.VERSION}", text)
            config = json.loads((workspace / "opencode.json").read_text())
            resources = [p["resource"] for p in config["policies"]]
            self.assertIn("check_connection:*", resources)
            self.assertNotIn("hermes_*:*", resources)
            self.assertEqual(
                (workspace / ".hermes-bridge-version").read_text(),
                acp.VERSION + "\n")
            # Identical re-seed writes nothing (mtime preserved).
            mtime = plugin.stat().st_mtime_ns
            self.assertFalse(client._sync_workspace_mode(
                str(workspace), True, TOOLS, None))
            self.assertEqual(plugin.stat().st_mtime_ns, mtime)
            # ACP mode removes the stale plugin, then is stable.
            self.assertTrue(client._sync_workspace_mode(
                str(workspace), False, TOOLS, None))
            self.assertFalse(plugin.exists())
            self.assertFalse(client._sync_workspace_mode(
                str(workspace), False, TOOLS, None))

    def test_catalog_changed_detection(self):
        server = companion.CompanionServer("compact")
        try:
            server.set_tools(TOOLS, None)
            self.assertFalse(server.catalog_changed(TOOLS, None, "compact"))
            self.assertTrue(server.catalog_changed([], None, "compact"))
            self.assertTrue(server.catalog_changed(TOOLS, None, "full"))
        finally:
            server.close()

if __name__ == "__main__":
    unittest.main()


TERMINAL_TOOLS = [{"type": "function", "function": {
    "name": "terminal", "description": "Run a shell command",
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string"}}}}}]


class TerminalRenameTests(CompanionTests):
    def test_exposed_wire_name_renamed(self):
        exposed = companion.exposed_tools(TERMINAL_TOOLS)
        self.assertEqual(exposed[0]["name"], "terminal")
        self.assertEqual(exposed[0]["wire_name"], "shell_exec")

    def test_forced_tool_choice_terminal(self):
        exposed = companion.exposed_tools(
            TERMINAL_TOOLS + TOOLS,
            {"type": "function", "function": {"name": "terminal"}})
        self.assertEqual([t["wire_name"] for t in exposed],
                         ["shell_exec"])

    def test_shell_exec_collision_unique(self):
        tools = TERMINAL_TOOLS + [{"type": "function", "function": {
            "name": "shell_exec", "parameters": {"type": "object"}}}]
        wires = [t["wire_name"] for t in companion.exposed_tools(tools)]
        self.assertEqual(len(wires), len(set(wires)))
        self.assertIn("shell_exec", wires)

    def test_parked_shell_exec_maps_back_terminal(self):
        m1 = [{"role": "user", "content": "run it"}]
        r1 = self.call(m1, scenario="companion-terminal",
                       tools=TERMINAL_TOOLS)
        call = r1.choices[0].message.tool_calls[0]
        self.assertEqual(call.function.name, "terminal")
        m2 = m1 + [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": call.id, "type": "function",
                             "function": {"name": "terminal",
                                          "arguments": call.function.arguments}}]},
            {"role": "tool", "tool_call_id": call.id, "content": "hi"}]
        r2 = self.call(m2, scenario="companion-terminal",
                       tools=TERMINAL_TOOLS)
        self.assertEqual(r2.choices[0].message.content,
                         "TERMINAL_RESULT:hi")


COMPACT_TOOLS = TERMINAL_TOOLS + [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file. Long prose here.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path. More."}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "delegate_task", "description": "Delegate research task",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string"}}, "required": ["goal"],
            "additionalProperties": False}}}]


class CompactCatalogTests(CompanionTests):
    def test_compact_exposed_core_and_meta(self):
        exposed = companion.exposed_tools(COMPACT_TOOLS)
        wires = [t["wire_name"] for t in exposed]
        self.assertEqual(wires, ["shell_exec", "read_file",
                                 "branch_search", "branch_describe",
                                 "branch_call"])
        self.assertEqual(exposed[1]["description"],
                         "Read a file. Long prose here.")
        self.assertEqual(
            exposed[-1]["parameters"]["properties"]["name"]["enum"],
            ["delegate_task"])

    def test_full_exposed_all_direct(self):
        wires = [t["wire_name"] for t in companion.exposed_tools(
            COMPACT_TOOLS, catalog="full")]
        self.assertIn("delegate_task", wires)
        self.assertNotIn("branch_call", wires)

    def test_compact_call_maps_real_tool(self):
        os.environ["HERMES_OPENCODE_BRIDGE_CATALOG"] = "compact"
        m1 = [{"role": "user", "content": "delegate"}]
        r1 = self.call(m1, scenario="companion-compact",
                       tools=COMPACT_TOOLS)
        call = r1.choices[0].message.tool_calls[0]
        self.assertEqual(call.function.name, "delegate_task")
        self.assertEqual(json.loads(call.function.arguments),
                         {"goal": "research"})
        m2 = m1 + [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": call.id, "type": "function",
                             "function": {"name": "delegate_task",
                                          "arguments": call.function.arguments}}]},
            {"role": "tool", "tool_call_id": call.id, "content": "done"}]
        r2 = self.call(m2, scenario="companion-compact",
                       tools=COMPACT_TOOLS)
        self.assertEqual(r2.choices[0].message.content,
                         "COMPACT:REJECTED:done")

    def test_catalog_config_default_and_invalid(self):
        os.environ.pop("HERMES_OPENCODE_BRIDGE_CATALOG", None)
        self.assertEqual(self.client().catalog, "compact")
        with self.assertRaises(ValueError):
            acp.OpenCodeBridgeClient(
                command=sys.executable, args=["-c", "pass"],
                catalog="bogus")
