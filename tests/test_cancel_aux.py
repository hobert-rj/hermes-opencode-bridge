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


class CancelAuxTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
