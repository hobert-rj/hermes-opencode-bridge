"""0.4.0 review-bug regressions: process:// marker, mode-switch
re-teach/persistence, companion lifecycle, parked continuation,
streaming gates.  Fake ACP only; no live model."""
import http.client
import importlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request

from support import ROOT, client as acp, constants
companion = importlib.import_module(acp.__package__ + ".companion")
TOOLS = [{"type": "function", "function": {
    "name": "check_connection",
    "parameters": {"type": "object",
                   "properties": {"status": {"type": "string"}}}}}]


def load_profile():
    providers = types.ModuleType("providers")
    base = types.ModuleType("providers.base")

    class ProviderProfile:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.model_capabilities = kwargs.get("model_capabilities") or {}

    base.ProviderProfile = ProviderProfile
    base.OMIT_TEMPERATURE = object()
    providers.base = base
    registered = []
    providers.register_provider = registered.append
    saved = {k: sys.modules.get(k) for k in ("providers", "providers.base")}
    sys.modules["providers"] = providers
    sys.modules["providers.base"] = base
    try:
        spec = importlib.util.spec_from_file_location(
            "_bridge_profile_test", ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["_bridge_profile_test"] = module
        spec.loader.exec_module(module)
        return module, registered
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


class ConstantsProfileTests(unittest.TestCase):
    def test_process_base_url_and_version(self):
        self.assertEqual(constants.BASE_URL, "process://opencode-bridge")
        self.assertEqual(constants.LEGACY_BASE_URL, "acp://opencode-bridge")
        self.assertEqual(constants.VERSION, "0.5.5")
        self.assertFalse(hasattr(constants, "COMPANION_MODE"))
        self.assertIn("version: 0.5.5",
                      (ROOT / "plugin.yaml").read_text())

    def test_resolve_mode_empty_and_boolean_spellings(self):
        self.assertEqual(constants.resolve_mode(environ={}), "companion")
        self.assertEqual(
            constants.resolve_mode(environ={"HERMES_OPENCODE_BRIDGE_MODE": ""}),
            "companion")
        with self.assertRaises(ValueError):
            constants.resolve_mode("")
        with self.assertRaises(ValueError):
            constants.resolve_mode("   ")
        for value in ("1", 1, True, "true", "on", "yes", "companion"):
            self.assertEqual(constants.resolve_mode(value), "companion", value)
        for value in ("0", 0, False, "false", "off", "no", "acp"):
            self.assertEqual(constants.resolve_mode(value), "acp", value)
        with self.assertRaises(ValueError):
            constants.resolve_mode(2)

    def test_profile_relay_catalog_and_probe_both_schemes(self):
        module, registered = load_profile()
        profile = module.profile
        self.assertEqual(profile.base_url, "process://opencode-bridge")
        self.assertTrue(profile.relay_aware_catalog)
        self.assertTrue(profile.supports_streaming)
        self.assertEqual(registered, [profile])
        profile._refresh_live = lambda timeout=5.0: ["m1"]
        for base in ("process://opencode-bridge",
                     "acp://opencode-bridge"):
            models, resolved, _ = profile.probe_models(base_url=base)
            self.assertEqual(models, ["m1"])
            self.assertEqual(resolved, "process://opencode-bridge")
        self.assertIsNone(profile.probe_models(
            base_url="https://example.invalid"))

    def test_terminal_remainder_no_duplicate(self):
        remainder = acp._terminal_remainder
        self.assertEqual(remainder("hello world", "hello "), "world")
        self.assertEqual(remainder("hello", "hello "), "")
        self.assertEqual(remainder("plan\nprose", "plan\n"), "prose")
        self.assertEqual(remainder("plan\nprose", "plan"), "\nprose")
        self.assertEqual(remainder("new", ""), "new")
        self.assertEqual(remainder("", "sent"), "")


class CompanionServerReviewTests(unittest.TestCase):
    def setUp(self):
        self.server = companion.CompanionServer("full")
        self.server.set_tools(TOOLS, None, active_sid="ses-1")
        self.server.begin_prompt("ses-1")

    def tearDown(self):
        self.server.close()

    def post_async(self, payload, token=None):
        result = {}

        def run():
            request = urllib.request.Request(
                self.server.url + "/call",
                data=json.dumps(payload).encode(),
                headers={"Authorization": "Bearer " + (token or self.server.token),
                         "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=5) as response:
                    result.update(status=response.status,
                                  body=json.loads(response.read()))
            except urllib.error.HTTPError as exc:
                result.update(status=exc.code,
                              body=json.loads(exc.read()))
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, result

    def call_payload(self, call_id="c1", session="ses-1", status="ok"):
        return {"sessionID": session, "callID": call_id,
                "name": "check_connection",
                "input": {"status": status}}

    def test_non_ascii_auth_is_401_not_crash(self):
        sock = socket.create_connection(("127.0.0.1", self.server.port),
                                        timeout=5)
        try:
            sock.sendall(
                b"GET /tools HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Authorization: Bearer caf\xc3\xa9\r\n"
                b"Connection: close\r\n\r\n")
            response = sock.recv(4096)
        finally:
            sock.close()
        self.assertIn(b"401", response.splitlines()[0])

    def test_wait_batch_abort_during_quiet_no_value_error(self):
        thread, result = self.post_async(self.call_payload())
        time.sleep(0.05)
        self.server.note_tool_update("ses-1", "sibling", "pending")
        waiter = threading.Thread(
            target=lambda: result.update(batch=self.server.wait_batch(
                time.monotonic() + 5, session_id="ses-1")), daemon=True)
        waiter.start()
        time.sleep(0.05)  # waiting for announced sibling
        self.server.abort("test abort", session_id="ses-1")
        waiter.join(timeout=5)
        thread.join(timeout=5)
        self.assertEqual(result["batch"], [])
        self.assertEqual(result["status"], 409)

    def test_batch_quiet_window_capped_from_first_arrival(self):
        now = time.monotonic()
        for index, arrived in enumerate((now - 10, now)):
            call = companion.ParkedCall(
                f"c{index}", "ses-1", "check_connection", {},
                generation=1)
            call.arrived = arrived
            self.server._calls[("ses-1", f"c{index}")] = call
        started = time.monotonic()
        batch = self.server.wait_batch(now + 5, session_id="ses-1")
        self.assertLess(time.monotonic() - started, 0.2)
        self.assertEqual(len(batch), 2)

    def test_call_id_lifecycle_stale_reuse_and_tombstone_bound(self):
        thread, result = self.post_async(self.call_payload())
        batch = self.server.wait_batch(time.monotonic() + 5,
                                       session_id="ses-1")
        self.assertEqual([c.call_id for c in batch], ["c1"])
        self.server.deliver({"c1": "first"}, session_id="ses-1")
        thread.join(timeout=5)
        self.assertEqual(result["body"]["output"], "first")
        # New prompt generation: same call id parks fresh, no replay.
        self.server.begin_prompt("ses-1")
        thread, result = self.post_async(self.call_payload())
        batch = self.server.wait_batch(time.monotonic() + 5,
                                       session_id="ses-1")
        self.assertEqual([c.call_id for c in batch], ["c1"])
        self.server.deliver({"c1": "second"}, session_id="ses-1")
        thread.join(timeout=5)
        self.assertEqual(result["body"]["output"], "second")
        # Answered tombstones neither 429 nor grow unbounded.
        for index in range(300):
            call = companion.ParkedCall(
                f"old{index}", "ses-1", "check_connection", {},
                generation=2)
            call.answered = True
            call.result = "x"
            self.server._calls[("ses-1", f"old{index}")] = call
        self.server.begin_prompt("ses-1")
        self.assertLessEqual(len(self.server._calls), 1)

    def test_abort_session_filter_and_late_call_fails_fast(self):
        thread, result = self.post_async(self.call_payload())
        self.server.wait_batch(time.monotonic() + 5, session_id="ses-1")
        self.server.abort("other session", session_id="ses-other")
        call = self.server.get_call("c1", session_id="ses-1")
        self.assertFalse(call.error)
        self.server.abort("dead prompt", session_id="ses-1")
        thread.join(timeout=5)
        self.assertEqual(result["status"], 409)
        # Late executor call for the aborted generation: fast 409.
        thread, result = self.post_async(self.call_payload("late"))
        thread.join(timeout=5)
        self.assertEqual(result["status"], 409)
        # Next prompt generation parks normally again.
        self.server.begin_prompt("ses-1")
        thread, result = self.post_async(self.call_payload("next"))
        batch = self.server.wait_batch(time.monotonic() + 5,
                                       session_id="ses-1")
        self.assertEqual([c.call_id for c in batch], ["next"])
        self.server.deliver({"next": "ok"}, session_id="ses-1")
        thread.join(timeout=5)
        self.assertEqual(result["status"], 200)

    def test_wait_batch_session_filter(self):
        for session in ("ses-1", "ses-2"):
            call = companion.ParkedCall(
                "c-" + session, session, "check_connection", {},
                generation=1)
            call.arrived = time.monotonic() - 10
            self.server._calls[(session, call.call_id)] = call
        batch = self.server.wait_batch(time.monotonic() + 5,
                                       session_id="ses-2")
        self.assertEqual([c.session_id for c in batch], ["ses-2"])

    def test_empty_catalog_placeholder_in_plugin(self):
        self.assertIn("noop", companion.PLUGIN_TS)
        self.assertEqual(companion.exposed_tools([], None), [])


class ClientReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = str(Path(self.tmp.name) / "fake.log")
        self._saved_env = {k: os.environ.get(k) for k in
                           ("FAKE_ACP_LOG", "XDG_DATA_HOME", "HERMES_HOME",
                            "HERMES_OPENCODE_BRIDGE_MODE",
                            "HERMES_OPENCODE_BRIDGE_CATALOG")}
        os.environ["FAKE_ACP_LOG"] = self.log
        os.environ["XDG_DATA_HOME"] = str(Path(self.tmp.name) / "data")
        os.environ["HERMES_HOME"] = str(Path(self.tmp.name) / "profile")
        os.environ.pop("HERMES_OPENCODE_BRIDGE_MODE", None)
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

    def client(self, scenario="normal", mode=None):
        code = (f"import os, runpy, sys; os.environ['FAKE_ACP_LOG']={self.log!r}; "
                f"sys.argv=['fake_acp.py',{scenario!r}]; "
                f"runpy.run_path({str(ROOT / 'tests/fake_acp.py')!r}, run_name='__main__')")
        kwargs = {"mode": mode} if mode else {}
        return acp.OpenCodeBridgeClient(
            command=sys.executable, args=["-c", code], **kwargs)

    def records(self):
        if not Path(self.log).exists():
            return []
        return [json.loads(line)
                for line in Path(self.log).read_text().splitlines()]

    def prompts(self):
        return [r for r in self.records() if r["event"] == "prompt"]

    def call(self, messages, scenario="normal", scope="scope-1",
             tools=TOOLS, stream=False, mode=None, **kwargs):
        return self.client(scenario, mode=mode).chat.completions.create(
            model=kwargs.pop("model",
                             "opencode__deepseek-v4.1-flash-free"),
            messages=messages, tools=tools, timeout=10, stream=stream,
            hermes_cache_scope_id=scope, **kwargs)

    def pooled(self):
        return next(iter(acp._POOL.values()))

    def state(self):
        workspace = Path(self.pooled().conn.workspace)
        return json.loads((workspace / "bridge-session.json").read_text())

    def test_mode_switch_resumed_reteach_and_persist_both_ways(self):
        m1 = [{"role": "user", "content": "hi"}]
        self.call(m1)  # companion seed
        self.assertEqual(self.state()["mode"], "companion")
        m2 = m1 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                   {"role": "user", "content": "again"}]
        result = self.call(m2, scenario="tool", mode="acp")
        self.assertEqual(
            result.choices[0].message.tool_calls[0].function.name,
            "check_connection")
        prompt = self.prompts()[-1]["text"]
        self.assertIn("TOOL PROTOCOL CHANGED", prompt)
        self.assertIn("REMOTE TOOL PROTOCOL", prompt)
        self.assertIn("check_connection", prompt)
        self.assertEqual(self.state()["mode"], "acp")
        self.assertFalse((Path(self.pooled().conn.workspace)
                          / ".opencode/plugin/hermes-bridge.ts").exists())
        m3 = m2 + [{"role": "assistant", "content": "",
                    "tool_calls": [{"id": "fake-call", "type": "function",
                                    "function": {
                                        "name": "check_connection",
                                        "arguments": '{"status":"ok"}'}}]},
                   {"role": "tool", "tool_call_id": "fake-call",
                    "content": "done"},
                   {"role": "assistant", "content": "checked"},
                   {"role": "user", "content": "third"}]
        # m3 does not extend the acp delta fingerprint (answer was the
        # envelope), so use a clean extension of m2's answer instead:
        m3 = m2 + [{"role": "assistant", "content": ""},
                   {"role": "user", "content": "third"}]
        result = self.call(m3, scenario="normal", mode="companion")
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")
        prompt = self.prompts()[-1]["text"]
        self.assertIn("TOOL PROTOCOL CHANGED", prompt)
        self.assertIn("native exposed tools", prompt)
        self.assertEqual(self.state()["mode"], "companion")
        self.assertTrue((Path(self.pooled().conn.workspace)
                         / ".opencode/plugin/hermes-bridge.ts").exists())

    def test_candidate_workspace_mode_mismatch_retires_main(self):
        m1 = [{"role": "user", "content": "hi"}]
        self.call(m1)  # companion main
        divergent = [{"role": "user", "content": "other history"},
                     {"role": "assistant", "content": "x"},
                     {"role": "user", "content": "side"}]
        # Claim the entry as a queued caller would, so the idle
        # mode-switch pop/recreate path cannot run: the acp candidate
        # seed must flip the shared workspace in-lock instead.
        self.pooled().claims += 1
        try:
            self.call(divergent, mode="acp")
        finally:
            self.pooled().claims -= 1
        pooled = self.pooled()
        workspace = Path(pooled.conn.workspace)
        self.assertFalse(
            (workspace / ".opencode/plugin/hermes-bridge.ts").exists())
        self.assertTrue(getattr(pooled.conn, "_resumable", False))
        self.assertEqual(pooled.candidate_mode, "acp")
        self.assertEqual(self.state()["candidate"]["mode"], "acp")
        # Main extension in companion mode resumes main and restores
        # the plugin; candidate drops only after main proves itself.
        m2 = m1 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                   {"role": "user", "content": "again"}]
        result = self.call(m2, mode="companion")
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")
        self.assertTrue(
            (workspace / ".opencode/plugin/hermes-bridge.ts").exists())
        self.assertIsNone(self.pooled().candidate_conn)
        self.assertIsNone(self.pooled().candidate_state)

    def test_partial_parallel_delivery_no_abort_duplicate(self):
        m1 = [{"role": "user", "content": "check both"}]
        r1 = self.call(m1, scenario="companion-parallel")
        calls = r1.choices[0].message.tool_calls
        assistant = {"role": "assistant", "content": "", "tool_calls": [
            {"id": c.id, "type": "function",
             "function": {"name": c.function.name,
                          "arguments": c.function.arguments}}
            for c in calls]}
        by_status = {json.loads(c.function.arguments)["status"]: c
                     for c in calls}
        m2 = m1 + [assistant,
                   {"role": "tool", "tool_call_id": by_status["one"].id,
                    "content": "first"}]
        r2 = self.call(m2, scenario="companion-parallel")
        self.assertEqual(
            [c.id for c in r2.choices[0].message.tool_calls],
            [by_status["two"].id])
        m3 = m2 + [{"role": "tool", "tool_call_id": by_status["two"].id,
                    "content": "second"}]
        r3 = self.call(m3, scenario="companion-parallel")
        self.assertEqual(r3.choices[0].message.content,
                         "PARALLEL:first|second")
        self.assertEqual(len(self.prompts()), 1)

    def test_model_effort_switch_parked_configures_next_delta(self):
        m1 = [{"role": "user", "content": "check"}]
        r1 = self.call(m1, scenario="companion-tool",
                       reasoning_effort="low")
        call = r1.choices[0].message.tool_calls[0]
        m2 = m1 + [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": call.id, "type": "function",
                             "function": {"name": call.function.name,
                                          "arguments": call.function.arguments}}]},
            {"role": "tool", "tool_call_id": call.id, "content": "ok"}]
        r2 = self.call(m2, scenario="companion-tool",
                       model="opencode__nemotron-3.5-super-vl-free",
                       reasoning_effort="medium")
        self.assertEqual(r2.choices[0].message.content,
                         "COMPANION_RESULT:ok")
        pooled = self.pooled()
        # Parked prompt ran on deepseek/low; switch not yet claimed.
        self.assertEqual(pooled.model,
                         "opencode/deepseek-v4.1-flash-free")
        self.assertEqual(pooled.effort, "low")
        self.assertTrue(pooled.needs_configure)
        m3 = m2 + [{"role": "assistant",
                    "content": "COMPANION_RESULT:ok"},
                   {"role": "user", "content": "next"}]
        self.call(m3, scenario="normal",
                  model="opencode__nemotron-3.5-super-vl-free",
                  reasoning_effort="medium")
        sets = [(r["configId"], r["value"]) for r in self.records()
                if r["event"] == "set_config"]
        self.assertIn(("model", "opencode/nemotron-3.5-super-vl-free"),
                      sets)
        self.assertIn(("effort", "medium"), sets)
        self.assertEqual(self.pooled().model,
                         "opencode/nemotron-3.5-super-vl-free")

    def test_exact_retry_tool_choice_none_not_returned(self):
        m1 = [{"role": "user", "content": "check"}]
        r1 = self.call(m1, scenario="companion-tool")
        self.assertEqual(r1.choices[0].finish_reason, "tool_calls")
        r2 = self.call(m1, scenario="normal", tool_choice="none")
        self.assertEqual(r2.choices[0].message.content, "FAKE_ACP_OK")
        self.assertFalse(r2.choices[0].message.tool_calls)

    def test_system_change_parked_rides_next_delta(self):
        m1 = [{"role": "system", "content": "SYSTEM_ONE"},
              {"role": "user", "content": "check"}]
        r1 = self.call(m1, scenario="companion-tool")
        call = r1.choices[0].message.tool_calls[0]
        m2 = [{"role": "system", "content": "SYSTEM_TWO"}] + m1[1:] + [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": call.id, "type": "function",
                             "function": {"name": call.function.name,
                                          "arguments": call.function.arguments}}]},
            {"role": "tool", "tool_call_id": call.id, "content": "ok"}]
        r2 = self.call(m2, scenario="companion-tool")
        self.assertEqual(r2.choices[0].message.content,
                         "COMPANION_RESULT:ok")
        self.assertEqual(self.pooled().pending_system,
                         [{"role": "system", "content": "SYSTEM_TWO"}])
        m3 = m2 + [{"role": "assistant",
                    "content": "COMPANION_RESULT:ok"},
                   {"role": "user", "content": "next"}]
        self.call(m3, scenario="normal")
        self.assertIn("SYSTEM_TWO", self.prompts()[-1]["text"])

    def test_non_text_tool_result_unwedges_parked(self):
        m1 = [{"role": "user", "content": "check"}]
        r1 = self.call(m1, scenario="companion-tool")
        call = r1.choices[0].message.tool_calls[0]
        m2 = m1 + [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": call.id, "type": "function",
                             "function": {"name": call.function.name,
                                          "arguments": call.function.arguments}}]},
            {"role": "tool", "tool_call_id": call.id,
             "content": [{"type": "image_url",
                          "image_url": {"url": "data:image/png;base64,x"}}]}]
        # 0.5.2: image tool result delivers structured content
        # (text + file data-URL part) to the parked executor, so
        # pixels enter the running prompt natively. Fake ACP echoes
        # the structured payload; assert the file part rode along.
        result = self.call(m2, scenario="normal")
        self.assertIn('"type": "file"',
                      result.choices[0].message.content)
        self.assertIn("data:image/png;base64,x",
                      result.choices[0].message.content)
        self.assertIsNone(self.pooled().parked)
        # A later text turn still works.
        result = self.call(
            [{"role": "user", "content": "fresh text turn"}],
            scenario="normal")
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")

    def test_envelope_stream_never_leaks_and_terminal_once(self):
        chunks = list(self.call(
            [{"role": "user", "content": "check"}],
            scenario="thinking-tool", mode="acp", stream=True))
        content = "".join(c.choices[0].delta.content or ""
                          for c in chunks)
        reasoning = "".join(c.choices[0].delta.reasoning_content or ""
                            for c in chunks)
        self.assertNotIn("hermes_tool_call", content)
        self.assertNotIn("hermes_tool_call", reasoning)
        self.assertEqual(reasoning.count("I should check"), 1)
        self.assertEqual(chunks[-1].choices[0].finish_reason,
                         "tool_calls")

    def test_companion_stream_content_once(self):
        chunks = list(self.call(
            [{"role": "user", "content": "hi"}],
            scenario="thought", stream=True))
        content = "".join(c.choices[0].delta.content or ""
                          for c in chunks)
        reasoning = "".join(c.choices[0].delta.reasoning_content or ""
                            for c in chunks)
        self.assertEqual(content, "FAKE_ACP_OK")
        self.assertEqual(reasoning, "private planning")

    def test_stream_chunks_arrive_live_not_buffered(self):
        # Fake ACP: thought, 0.6s, content piece, 0.6s, rest.
        # A buffered generator would deliver reasoning only with the
        # terminal chunk (~1.2s); live delivery lands it first.
        started = time.monotonic()
        arrivals = []
        for chunk in self.call(
                [{"role": "user", "content": "hi"}],
                scenario="stream-delay", stream=True):
            delta = chunk.choices[0].delta
            if delta.reasoning_content:
                arrivals.append(("reasoning", time.monotonic() - started))
            if delta.content:
                arrivals.append(("content", time.monotonic() - started))
        self.assertEqual([kind for kind, _ in arrivals],
                         ["reasoning", "content", "content"])
        self.assertLess(arrivals[0][1], 0.55)
        self.assertGreater(arrivals[-1][1], 1.1)

    def test_stream_sink_shared_client_concurrent_scopes(self):
        client = self.client("thought")
        results = {}

        def run(scope):
            chunks = list(client.chat.completions.create(
                model="opencode__deepseek-v4.1-flash-free",
                messages=[{"role": "user", "content": "hi " + scope}],
                tools=TOOLS, timeout=10, stream=True,
                hermes_cache_scope_id=scope))
            results[scope] = (
                "".join(c.choices[0].delta.content or "" for c in chunks),
                "".join(c.choices[0].delta.reasoning_content or ""
                        for c in chunks))
        threads = [threading.Thread(target=run, args=(f"scope-{i}",))
                   for i in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        self.assertEqual(results["scope-0"],
                         ("FAKE_ACP_OK", "private planning"))
        self.assertEqual(results["scope-1"],
                         ("FAKE_ACP_OK", "private planning"))

    def test_empty_tools_companion_still_seeds_plugin(self):
        result = self.call([{"role": "user", "content": "hi"}],
                           tools=[])
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")
        plugin = (Path(self.pooled().conn.workspace)
                  / ".opencode/plugin/hermes-bridge.ts")
        self.assertIn("noop", plugin.read_text())

    def test_batch_vs_done_race_prompt_result_wins(self):
        server = companion.CompanionServer("full")
        try:
            server.set_tools(TOOLS, None, active_sid="ses-1")
            server.begin_prompt("ses-1")
            call = companion.ParkedCall(
                "c1", "ses-1", "check_connection", {}, generation=1)
            call.arrived = time.monotonic() - 10
            server._calls[("ses-1", "c1")] = call
            parked = object.__new__(acp._ParkedPrompt)
            parked.client = self.client()
            parked.conn = types.SimpleNamespace(
                companion=server, sid="ses-1", dead=False,
                last_stop_reason=None, client=None)
            parked.sid = "ses-1"
            parked.server = server
            parked.done = threading.Event()
            parked.done.set()
            parked.error = None
            parked.result = {"stopReason": "end_turn"}
            parked.text_parts = acp._StreamParts("content", None)
            parked.text_parts.append("FINAL")
            parked.reasoning_parts = acp._StreamParts("reasoning", None)
            parked._text_offset = 0
            parked._reasoning_offset = 0
            parked.returned_batches = []
            parked.aborted = False
            outcome = parked.wait_segment(5)
            self.assertEqual(outcome.text, "FINAL")
            self.assertEqual(outcome.calls, [])
            self.assertTrue(call.error)  # dead executor aborted
        finally:
            server.close()

    def test_fork_stateless_envelope_stream_no_leak(self):
        chunks = list(self.call(
            [{"role": "user",
              "content": "Review the conversation above and consider "
                         "saving to memory"}],
            scenario="tool", scope="fork-scope", stream=True))
        content = "".join(c.choices[0].delta.content or ""
                          for c in chunks)
        self.assertNotIn("hermes_tool_call", content)
        self.assertEqual(chunks[-1].choices[0].finish_reason,
                         "tool_calls")

    def test_legacy_state_without_mode_infers_and_reteaches(self):
        m1 = [{"role": "user", "content": "hi"}]
        self.call(m1, mode="acp")
        workspace = Path(self.pooled().conn.workspace)
        state_path = workspace / "bridge-session.json"
        state = json.loads(state_path.read_text())
        del state["mode"]
        state_path.write_text(json.dumps(state))
        # Simulate restart: drop in-memory pool, keep binding/workspace.
        self.pooled().conn.close(delete_session=False,
                                 remove_workspace=False)
        acp._POOL.clear()
        m2 = m1 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                   {"role": "user", "content": "again"}]
        result = self.call(m2, mode="companion")
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")
        self.assertIn("TOOL PROTOCOL CHANGED",
                      self.prompts()[-1]["text"])
        self.assertEqual(self.state()["mode"], "companion")

    def test_legacy_json_format_reteaches_once_then_plain(self):
        m1 = [{"role": "user", "content": "hi"}]
        self.call(m1)
        workspace = Path(self.pooled().conn.workspace)
        state_path = workspace / "bridge-session.json"
        state = json.loads(state_path.read_text())
        state["promptFormat"] = "labels2"  # unknown/future: legacy
        state_path.write_text(json.dumps(state))
        self.pooled().conn.close(delete_session=False,
                                 remove_workspace=False)
        acp._POOL.clear()
        m2 = m1 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                   {"role": "user", "content": "report"}]
        self.call(m2)
        prompt = self.prompts()[-1]["text"]
        self.assertIn("TRANSCRIPT FORMAT CHANGED", prompt)
        self.assertNotIn("TOOL PROTOCOL CHANGED", prompt)
        self.assertTrue(prompt.endswith("report"))
        self.assertEqual(self.state()["promptFormat"], "labels")
        m3 = m2 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                   {"role": "user", "content": "again"}]
        self.call(m3)
        self.assertEqual(self.prompts()[-1]["text"], "again")

    def test_done_parked_does_not_pin_pool_entry(self):
        self.call([{"role": "user", "content": "hi"}])
        pooled = self.pooled()
        parked = types.SimpleNamespace(done=threading.Event())
        parked.done.set()
        pooled.parked = parked
        self.assertFalse(acp._entry_busy(pooled))
        parked.done.clear()
        self.assertTrue(acp._entry_busy(pooled))
        pooled.parked = None


if __name__ == "__main__":
    unittest.main()
