"""Session-reuse tests: pooled ACP session, delta prompts, separation."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

from support import ROOT, client as acp

TOOLS = [{"type": "function", "function": {"name": "check_connection", "parameters": {"type": "object"}}}]
REVIEW_TOOLS = [{"type": "function", "function": {"name": "memory", "parameters": {"type": "object"}}}]


class SessionReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = str(Path(self.tmp.name) / "fake.log")
        os.environ["FAKE_ACP_LOG"] = self.log
        acp._POOL.clear()

    def tearDown(self):
        for pooled in list(acp._POOL.values()):
            pooled.conn.close()
        acp._POOL.clear()
        os.environ.pop("FAKE_ACP_LOG", None)
        self.tmp.cleanup()

    def client(self):
        # Child env is allowlisted in production; inject log path via wrapper.
        code = (f"import os, runpy, sys; os.environ['FAKE_ACP_LOG']={self.log!r}; "
                f"sys.argv=['fake_acp.py','normal']; "
                f"runpy.run_path({str(ROOT / 'tests/fake_acp.py')!r}, run_name='__main__')")
        return acp.OpenCodeBridgeClient(command=sys.executable, args=["-c", code])

    def records(self):
        if not Path(self.log).exists():
            return []
        return [json.loads(line) for line in Path(self.log).read_text().splitlines()]

    def call(self, messages, scope="scope-1", tools=TOOLS, model="opencode__deepseek-v4.1-flash-free"):
        kwargs = {"hermes_cache_scope_id": scope} if scope else {}
        return self.client().chat.completions.create(
            model=model, messages=messages, tools=tools, timeout=10, **kwargs)

    def test_multi_turn_reuses_one_session_with_delta(self):
        m1 = [{"role": "system", "content": "SYS " * 200},
              {"role": "user", "content": "first question"}]
        r1 = self.call(m1)
        m2 = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                   {"role": "user", "content": "second question"}]
        self.call(m2)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        sessions = [r for r in self.records() if r["event"] == "session/new"]
        self.assertEqual(len(sessions), 1)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertIn("second question", prompts[1]["text"])
        self.assertNotIn("first question", prompts[1]["text"])
        self.assertLess(prompts[1]["chars"], prompts[0]["chars"] // 2)

    def test_tool_result_delta(self):
        m1 = [{"role": "user", "content": "check it"}]
        r1 = self.call(m1)
        m2 = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                   {"role": "tool", "tool_call_id": "t1", "content": "tool says ok"},
                   {"role": "user", "content": "continue"}]
        self.call(m2)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertIn("tool says ok", prompts[1]["text"])
        self.assertNotIn("check it", prompts[1]["text"].split("tool says ok")[0][-200:])

    def test_divergent_transcript_stateless_main_intact(self):
        m1 = [{"role": "user", "content": "original"}]
        r1 = self.call(m1)
        fork = [{"role": "user", "content": "edited history"},
                {"role": "assistant", "content": "something else"},
                {"role": "user", "content": "review this"}]
        self.call(fork)
        # Main session still reusable after fork.
        m2 = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                   {"role": "user", "content": "next"}]
        self.call(m2)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(prompts[0]["session"], prompts[2]["session"])
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertIn("edited history", prompts[1]["text"])  # full resend

    def test_aux_no_scope_never_pooled(self):
        self.call([{"role": "user", "content": "aux one"}], scope=None)
        self.call([{"role": "user", "content": "aux two"}], scope=None)
        sessions = [r for r in self.records() if r["event"] == "session/new"]
        self.assertEqual(len(sessions), 2)
        self.assertEqual(len(acp._POOL), 0)

    def test_background_review_forks_never_pollutes_main(self):
        # Hermes parity fork: same scope, SAME tools, snapshot + signature.
        m1 = [{"role": "user", "content": "main turn"}]
        r1 = self.call(m1)
        review = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                       {"role": "user", "content": "Review the conversation above and consider saving to memory if appropriate."}]
        self.call(review)  # same TOOLS as main
        # Main still delta-reusable after review.
        m2 = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                   {"role": "user", "content": "next main"}]
        self.call(m2)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        forks = [r for r in self.records() if r["event"] == "session/fork"]
        self.assertEqual(len(forks), 1)
        self.assertTrue(prompts[1]["session"].endswith("-fork"))
        self.assertNotIn("main turn", prompts[1]["text"])  # delta only on fork
        self.assertEqual(prompts[0]["session"], prompts[2]["session"])
        self.assertIn("next main", prompts[2]["text"])
        self.assertNotIn("Review the conversation", prompts[2]["text"])

    def test_new_scope_natural_new_session(self):
        self.call([{"role": "user", "content": "old chat"}], scope="scope-old")
        self.call([{"role": "user", "content": "new chat"}], scope="scope-new")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])

    def test_undo_retry_compress_diverge_resync(self):
        m1 = [{"role": "user", "content": "keep"}, {"role": "assistant", "content": "FAKE_ACP_OK"},
              {"role": "user", "content": "drop me"}]
        self.call(m1)
        # undo/retry: truncated transcript, same scope -> stateless, main intact
        self.call(m1[:2] + [{"role": "user", "content": "retry text"}])
        # compress: summary replaces history -> stateless full resend
        self.call([{"role": "system", "content": "summary of earlier"},
                   {"role": "user", "content": "after compress"}])
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertNotEqual(prompts[0]["session"], prompts[2]["session"])
        self.assertIn("summary of earlier", prompts[2]["text"])

    def test_branch_new_scope_full_replay_main_intact(self):
        # Hermes /branch: new child id + own cache scope, full history copy.
        # Bridge sees only new scope -> new pooled session, full replay;
        # parent session remains delta-reusable afterwards.
        m1 = [{"role": "user", "content": "parent turn"}]
        r1 = self.call(m1, scope="scope-parent")
        branch = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                       {"role": "user", "content": "branch turn"}]
        self.call(branch, scope="scope-branch")
        self.call(branch + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                            {"role": "user", "content": "branch next"}], scope="scope-branch")
        self.call(m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                        {"role": "user", "content": "parent next"}], scope="scope-parent")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertIn("parent turn", prompts[1]["text"])  # branch full replay
        self.assertEqual(prompts[1]["session"], prompts[2]["session"])  # branch delta
        self.assertNotIn("parent turn", prompts[2]["text"])
        self.assertEqual(prompts[0]["session"], prompts[3]["session"])  # parent intact
        self.assertIn("parent next", prompts[3]["text"])
        self.assertNotIn("branch turn", prompts[3]["text"])

    def test_rewind_fork_truncated_new_scope(self):
        # /rewind fork N: branch scope with truncated prefix. ACP fork has
        # no boundary parameter, so exact clone is impossible; fresh
        # session with truncated transcript is the correct handling.
        m1 = [{"role": "user", "content": "keep this"},
              {"role": "assistant", "content": "FAKE_ACP_OK"},
              {"role": "user", "content": "rewound away"}]
        self.call(m1, scope="scope-main")
        self.call(m1[:2] + [{"role": "user", "content": "rewind turn"}], scope="scope-rewind")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertIn("keep this", prompts[1]["text"])
        self.assertNotIn("rewound away", prompts[1]["text"])

    def test_resume_same_scope_reuse_and_evicted_full(self):
        m1 = [{"role": "user", "content": "before resume"}]
        r1 = self.call(m1, scope="scope-resume")
        m2 = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                   {"role": "user", "content": "resumed turn"}]
        self.call(m2, scope="scope-resume")  # exact extension: delta reuse
        for pooled in list(acp._POOL.values()):
            pooled.conn.close()
        acp._POOL.clear()  # evicted/restarted: resume must full-replay
        self.call(m2 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                        {"role": "user", "content": "after eviction"}], scope="scope-resume")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertNotIn("before resume", prompts[1]["text"])
        self.assertNotEqual(prompts[0]["session"], prompts[2]["session"])
        self.assertIn("before resume", prompts[2]["text"])

    def test_undo_then_continue_never_duplicates(self):
        m1 = [{"role": "user", "content": "first"},
              {"role": "assistant", "content": "FAKE_ACP_OK"},
              {"role": "user", "content": "undone turn"}]
        self.call(m1)
        undone = m1[:2] + [{"role": "user", "content": "replacement turn"}]
        self.call(undone)
        self.call(undone + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                            {"role": "user", "content": "continue after undo"}])
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        for prompt in prompts[1:]:
            self.assertNotIn("undone turn", prompt["text"])
            self.assertNotEqual(prompts[0]["session"], prompt["session"])

    def test_model_switch_new_session(self):
        m1 = [{"role": "user", "content": "hi"}]
        self.call(m1)
        self.call(m1 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                        {"role": "user", "content": "again"}],
                  model="openai__paid-test-only")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])

    def test_dead_pooled_process_recovers_full_resend(self):
        m1 = [{"role": "user", "content": "first"}]
        r1 = self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        pooled.conn.owner.stop(force=True)
        pooled.conn.proc.wait(timeout=5)
        m2 = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                   {"role": "user", "content": "second"}]
        r2 = self.call(m2)
        self.assertEqual(r2.choices[0].message.content, "FAKE_ACP_OK")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertIn("first", prompts[-1]["text"])  # full resend after death

    def test_concurrent_same_scope_serialized(self):
        m1 = [{"role": "user", "content": "base"}]
        r1 = self.call(m1)
        errors = []
        def worker(n):
            try:
                self.call(m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                                {"role": "user", "content": f"turn {n}"}])
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
        # Serialized by per-session lock: no corruption errors; divergent
        # later turns fall back stateless instead of interleaving.
        self.assertEqual(errors, [])

    def test_idle_reap(self):
        self.call([{"role": "user", "content": "hi"}])
        pooled = next(iter(acp._POOL.values()))
        pooled.last_used -= acp._POOL_IDLE_SECONDS + 1
        with acp._POOL_LOCK:
            acp._pool_reap_locked()
        self.assertEqual(len(acp._POOL), 0)
        self.assertTrue(pooled.conn.dead)


if __name__ == "__main__":
    unittest.main()
