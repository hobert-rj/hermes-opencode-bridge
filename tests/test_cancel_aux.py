"""Cancellation + aux warm-pool tests (fake ACP only)."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from support import ROOT, client as acp

TOOLS = [{"type": "function", "function": {
    "name": "check_connection",
    "parameters": {"type": "object",
                   "properties": {"status": {"type": "string"}}}}}]


class CancelAuxBase:
    """Shared fixture (not a TestCase: subclasses must not
    re-run the base tests -- inheritance triple-ran them)."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = str(Path(self.tmp.name) / "fake.log")
        self.saved = {k: os.environ.get(k) for k in
                      ("FAKE_ACP_LOG", "XDG_DATA_HOME", "HERMES_HOME",
                       "HERMES_OPENCODE_BRIDGE_CATALOG")}
        os.environ["FAKE_ACP_LOG"] = self.log
        os.environ["XDG_DATA_HOME"] = str(Path(self.tmp.name) / "data")
        os.environ["HERMES_HOME"] = str(Path(self.tmp.name) / "profile")
        os.environ["HERMES_OPENCODE_BRIDGE_CATALOG"] = "full"
        acp._POOL.clear()
        self._drain_aux()

    def tearDown(self):
        for pooled in list(acp._POOL.values()):
            for parked in (pooled.parked, pooled.candidate_parked,
                           pooled.fork_parked):
                if parked is not None:
                    parked.abort("teardown")
            pooled.conn.close()
        acp._POOL.clear()
        self._drain_aux()
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tmp.cleanup()

    @staticmethod
    def _drain_aux():
        with acp._AUX_POOL_LOCK:
            conns, acp._AUX_POOL[:] = list(acp._AUX_POOL), []
        for conn in conns:
            conn.close()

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
        return [json.loads(x) for x in Path(self.log).read_text().splitlines()]

class CancelAuxTests(CancelAuxBase, unittest.TestCase):
    def test_envelope_cancel_sends_session_cancel_frame(self):
        item = self.client("slow", mode="acp")
        errors = []
        def run():
            try:
                item.chat.completions.create(
                    model="opencode__deepseek-v4.1-flash-free",
                    messages=[{"role": "user", "content": "hi"}],
                    timeout=10)
            except Exception as exc:
                errors.append(exc)
        thread = threading.Thread(target=run)
        thread.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(
                r["event"] == "prompt" for r in self.records()):
            time.sleep(0.01)
        item.cancel()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors)
        # Synchronous session/cancel from cancel() lands in the
        # pipe before owner.stop(): the fake must log the frame.
        self.assertTrue(any(r["event"] == "session/cancel"
                            for r in self.records()))
        self.assertEqual(item._processes, set())

    def test_cancel_token_isolation(self):
        item = self.client()
        token_a, token_b = threading.Event(), threading.Event()
        item.cancel(token_a)
        self.assertTrue(item._is_cancelled(token_a))
        self.assertFalse(item._is_cancelled(token_b))
        self.assertFalse(item._cancelled.is_set())
        # Per-request cancel does not close the whole client.
        self.assertFalse(item.is_closed)

    def test_parked_abort_during_tool_execution(self):
        item = self.client("companion-tool")
        result = item.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=[{"role": "user", "content": "check"}],
            tools=TOOLS, timeout=10, hermes_cache_scope_id="scope-x")
        self.assertEqual(result.choices[0].finish_reason, "tool_calls")
        pooled = next(iter(acp._POOL.values()))
        self.assertIsNotNone(pooled.parked)
        self.assertFalse(pooled.conn.busy)  # Hermes tool execution
        item.cancel()
        self.assertIsNone(pooled.parked)
        self.assertTrue(pooled.uncertain)
        # Fake ACP blocks on companion HTTP, so it cannot log the
        # cancel frame; abort send waits for pipe write before stop.
        self.assertTrue(pooled.conn.dead)

    def test_stream_close_cancels_only_its_token(self):
        item = self.client("slow", mode="acp")
        stream = item.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=[{"role": "user", "content": "hi"}],
            timeout=10, stream=True)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(
                r["event"] == "prompt" for r in self.records()):
            time.sleep(0.01)
        stream.close()
        self.assertFalse(item._cancelled.is_set())
        deadline = time.monotonic() + 5
        while item._processes and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(item._processes, set())

    def test_aux_warm_reuse_and_stage_diag(self):
        item = self.client()
        with self.assertLogs("opencode_bridge", level="INFO") as logs:
            for text in ("one", "two"):
                result = item.chat.completions.create(
                    model="opencode__deepseek-v4.1-flash-free",
                    messages=[{"role": "user", "content": text}],
                    timeout=10)
                self.assertIn("FAKE_ACP_OK",
                              result.choices[0].message.content)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertTrue(any("aux-stage" in line and "prompt_ms=" in line
                            for line in logs.output))
        # Measured stage timings, incl. semaphore wait + checkout;
        # no fabricated warm_ms=1.
        self.assertTrue(any("semaphore_wait_ms=" in line
                            and "checkout_ms=" in line
                            for line in logs.output))
        self.assertFalse(any("warm_ms=" in line for line in logs.output))
        # Warm conn pooled for reuse, unregistered from the client.
        self.assertEqual(len(acp._AUX_POOL), 1)
        self.assertEqual(item._connections, set())

    def test_aux_total_deadline_bounds_slow_prompt(self):
        item = self.client("slow", mode="acp")
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            item.chat.completions.create(
                model="opencode__deepseek-v4.1-flash-free",
                messages=[{"role": "user", "content": "hi"}], timeout=1)
        self.assertLess(time.monotonic() - started, 5)


def redirect_retry(original, steer="c"):
    """Real Hermes redirect shape: hidden placeholder assistant
    row + correction user row whose scaffold rides api_content
    (display content is just the steer text)."""
    return [original,
            {"role": "assistant", "content": "", "hidden": True},
            {"role": "user", "content": steer,
             "api_content": ("[System note: the user interrupted "
                             "and redirected the previous response. "
                             "Follow this correction instead: "
                             + steer)}]


class SteeringRecoveryTests(CancelAuxBase, unittest.TestCase):
    def _interrupt(self, scenario, scope, text="long task"):
        slow = self.client(scenario)
        errors = []
        def run():
            try:
                slow.chat.completions.create(
                    model="opencode__deepseek-v4.1-flash-free",
                    messages=[{"role": "user", "content": text}],
                    timeout=10, hermes_cache_scope_id=scope)
            except Exception as exc:
                errors.append(exc)
        thread = threading.Thread(target=run); thread.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and len(
                [r for r in self.records() if r["event"] == "prompt"]) < 1:
            time.sleep(0.01)
        # Let any slow-output chunks land before cancelling.
        time.sleep(0.3)
        slow.cancel(); thread.join(timeout=5)
        self.assertFalse(thread.is_alive()); self.assertTrue(errors)

    def test_steer_no_output_full_reprompt_same_session(self):
        # Cancelled before any output/tool/parked event: admission
        # unacked, so recovery re-sends the FULL transcript as a
        # seed prompt on the SAME session (not delta-only, which
        # could silently lose "long task", and not a candidate).
        self._interrupt("slow", "scope-steer")
        retry = self.client()
        result = retry.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=redirect_retry(
                {"role": "user", "content": "long task"}),
            timeout=10, hermes_cache_scope_id="scope-steer")
        self.assertIn("FAKE_ACP_OK", result.choices[0].message.content)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len({r["session"] for r in prompts}), 1)
        self.assertIn("long task", prompts[-1]["text"])
        self.assertIn("redirected", prompts[-1]["text"])  # scaffold
        pooled = next(iter(acp._POOL.values()))
        self.assertIsNone(pooled.candidate_conn)
        self.assertEqual(pooled.inflight_hashes, [])

    def test_steer_observed_output_deltas_correction_only(self):
        # Output was observed before cancel: admission acked, so
        # recovery deltas only the scaffolded correction on the
        # same session; hidden placeholder is dropped.
        self._interrupt("slow-output", "scope-steer-observed")
        states = [json.loads(path.read_text()) for path in
                  Path(self.tmp.name).rglob("bridge-session.json")]
        self.assertTrue(any(state.get("inflightObserved")
                            for state in states))
        retry = self.client()
        result = retry.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=redirect_retry(
                {"role": "user", "content": "long task"}),
            timeout=10, hermes_cache_scope_id="scope-steer-observed")
        self.assertIn("FAKE_ACP_OK", result.choices[0].message.content)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len({r["session"] for r in prompts}), 1)
        self.assertIn("redirected", prompts[-1]["text"])
        self.assertNotIn("long task", prompts[-1]["text"])


class ClosePreservesParkedTests(CancelAuxBase, unittest.TestCase):
    def test_request_client_close_keeps_parked_prompt(self):
        item = self.client("companion-tool")
        result = item.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=[{"role": "user", "content": "check"}],
            tools=TOOLS, timeout=10, hermes_cache_scope_id="scope-y")
        call = result.choices[0].message.tool_calls[0]
        pooled = next(iter(acp._POOL.values()))
        item.close()  # Hermes request_complete, not interrupt
        self.assertTrue(item.is_closed)
        self.assertIsNotNone(pooled.parked)
        self.assertFalse(pooled.conn.dead)
        nxt = self.client("companion-tool")
        result2 = nxt.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=[{"role": "user", "content": "check"},
                      {"role": "assistant", "content": "",
                       "tool_calls": [{"id": call.id, "type": "function",
                                       "function": {
                                           "name": "check_connection",
                                           "arguments": '{"status": "ok"}'}}]},
                      {"role": "tool", "tool_call_id": call.id,
                       "content": "connected"}],
            tools=TOOLS, timeout=10, hermes_cache_scope_id="scope-y")
        self.assertIn("connected", result2.choices[0].message.content)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len(prompts), 1)  # same parked prompt

    def test_close_cancels_busy_nonparked_pooled(self):
        item = self.client("slow")
        errors = []
        def run():
            try:
                item.chat.completions.create(
                    model="opencode__deepseek-v4.1-flash-free",
                    messages=[{"role": "user", "content": "long task"}],
                    timeout=10, hermes_cache_scope_id="scope-close-busy")
            except Exception as exc:
                errors.append(exc)
        thread = threading.Thread(target=run); thread.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(
                r["event"] == "prompt" for r in self.records()):
            time.sleep(0.01)
        item.close()  # busy, not parked: must cancel, not preserve
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive()); self.assertTrue(errors)
        self.assertTrue(any(r["event"] == "session/cancel"
                            for r in self.records()))
        # Seed pooled entry is not inserted on interrupt; the
        # durable binding carries the in-flight fingerprint.
        states = [json.loads(path.read_text()) for path in
                  Path(self.tmp.name).rglob("bridge-session.json")]
        self.assertTrue(any(state.get("inflightHashes")
                            for state in states))

    def test_close_idle_pooled_then_reuse_same_client(self):
        item = self.client()
        messages = [{"role": "user", "content": "first"}]
        result = item.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=messages, timeout=10,
            hermes_cache_scope_id="scope-close-idle")
        item.close()
        self.assertTrue(item.is_closed)
        pooled = next(iter(acp._POOL.values()))
        self.assertFalse(pooled.conn.dead)  # idle pooled preserved
        result2 = item.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=messages + [
                {"role": "assistant",
                 "content": result.choices[0].message.content},
                {"role": "user", "content": "second"}],
            timeout=10, hermes_cache_scope_id="scope-close-idle")
        self.assertFalse(item.is_closed)  # reuse reopens
        self.assertIn("FAKE_ACP_OK", result2.choices[0].message.content)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len({r["session"] for r in prompts}), 1)



class FakeAcpReaderTests(unittest.TestCase):
    def test_slow_reader_does_not_steal_later_frames(self):
        # After a slow prompt is cancelled, the next frame on the
        # same fake subprocess must reach the main loop (the old
        # per-prompt reader thread stole it from sys.stdin).
        import queue as queue_module
        import subprocess
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tests/fake_acp.py"), "slow"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        lines = queue_module.Queue()
        def reader():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)
        threading.Thread(target=reader, daemon=True).start()
        def send(frame):
            proc.stdin.write(json.dumps(frame) + "\n")
            proc.stdin.flush()
        def reply(rid, timeout=5):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                line = lines.get(timeout=max(0.01, deadline - time.monotonic()))
                self.assertIsNotNone(line)
                frame = json.loads(line)
                if frame.get("id") == rid:
                    return frame
            self.fail(f"no reply for id={rid}")
        try:
            send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {}})
            reply(1)
            send({"jsonrpc": "2.0", "id": 2, "method": "session/new",
                  "params": {"cwd": ".", "mcpServers": []}})
            sid = reply(2)["result"]["sessionId"]
            send({"jsonrpc": "2.0", "id": 3, "method": "session/prompt",
                  "params": {"sessionId": sid, "prompt": [
                      {"type": "text", "text": "long"}]}})
            time.sleep(0.3)
            send({"jsonrpc": "2.0", "method": "session/cancel",
                  "params": {"sessionId": sid}})
            send({"jsonrpc": "2.0", "id": 4, "method": "session/new",
                  "params": {"cwd": ".", "mcpServers": []}})
            self.assertIn("sessionId", reply(4)["result"])
        finally:
            proc.kill()
            proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
