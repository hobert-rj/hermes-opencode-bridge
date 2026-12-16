"""Session-reuse tests: pooled ACP session, delta prompts, separation."""
import copy
import json
import os
import stat
import time
import types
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
        self._saved_env = {k: os.environ.get(k) for k in
                           ("FAKE_ACP_LOG", "XDG_DATA_HOME", "HERMES_HOME")}
        os.environ["FAKE_ACP_LOG"] = self.log
        # Bridge workspaces live under the data home; isolate them.
        os.environ["XDG_DATA_HOME"] = str(Path(self.tmp.name) / "data")
        os.environ["HERMES_HOME"] = str(Path(self.tmp.name) / "profile")
        acp._POOL.clear()

    def tearDown(self):
        for pooled in list(acp._POOL.values()):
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
        self.tmp.cleanup()

    def client(self, scenario="normal"):
        # Child env is allowlisted in production; inject log path via wrapper.
        code = (f"import os, runpy, sys; os.environ['FAKE_ACP_LOG']={self.log!r}; "
                f"sys.argv=['fake_acp.py',{scenario!r}]; "
                f"runpy.run_path({str(ROOT / 'tests/fake_acp.py')!r}, run_name='__main__')")
        return acp.OpenCodeBridgeClient(command=sys.executable, args=["-c", code])

    def records(self):
        if not Path(self.log).exists():
            return []
        return [json.loads(line) for line in Path(self.log).read_text().splitlines()]

    def call(self, messages, scope="scope-1", tools=TOOLS, model="opencode__deepseek-v4.1-flash-free", effort=None, session_id=None):
        kwargs = {"hermes_cache_scope_id": scope} if scope else {}
        if session_id:
            kwargs["hermes_session_id"] = session_id
        if effort:
            kwargs["reasoning_effort"] = effort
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
        # Warm aux pool: spawn session + reset after each call;
        # second call reuses subprocess, prompts never share a sid.
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len(sessions), 3)
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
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

    def test_resume_same_scope_reuse_and_evicted_resumes_delta(self):
        m1 = [{"role": "user", "content": "before resume"}]
        r1 = self.call(m1, scope="scope-resume")
        m2 = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                   {"role": "user", "content": "resumed turn"}]
        self.call(m2, scope="scope-resume")  # exact extension: delta reuse
        for pooled in list(acp._POOL.values()):
            # Reap-style eviction: subprocess stops, session + durable
            # workspace binding stay resumable (never rmtree'd).
            pooled.conn.close(delete_session=False, remove_workspace=False)
            if pooled.candidate_conn:
                pooled.candidate_conn.close(delete_session=False,
                                            remove_workspace=False)
        acp._POOL.clear()  # evicted/restarted: resume same, delta only
        self.call(m2 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                        {"role": "user", "content": "after eviction"}], scope="scope-resume")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertNotIn("before resume", prompts[1]["text"])
        self.assertEqual(prompts[0]["session"], prompts[2]["session"])
        self.assertIn("after eviction", prompts[2]["text"])
        self.assertNotIn("before resume", prompts[2]["text"])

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

    def test_model_switch_reuses_session(self):
        m1 = [{"role": "user", "content": "hi"}]
        self.call(m1)
        self.call(m1 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                        {"role": "user", "content": "again"}],
                  model="openai__paid-test-only")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        # In-place set_config_option switch, like OpenCode GUI: same
        # session, delta only, no new visible chat per switch.
        self.assertEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertNotIn("hi", prompts[1]["text"].split("again")[0][-100:])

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
        # Persisted binding resumes the same session with a delta,
        # instead of a new visible conversation + full resend.
        self.assertEqual(prompts[0]["session"], prompts[-1]["session"])
        self.assertIn("second", prompts[-1]["text"])
        self.assertNotIn("first", prompts[-1]["text"])
        self.assertEqual(len([r for r in self.records() if r["event"] == "session/new"]), 1)
        self.assertEqual(len([r for r in self.records() if r["event"] == "session/resume"]), 1)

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
        acp._pool_reap()
        self.assertEqual(len(acp._POOL), 0)
        self.assertTrue(pooled.conn.dead)


if __name__ == "__main__":
    unittest.main()


class WorkspaceIsolationTests(unittest.TestCase):
    setUp = SessionReuseTests.setUp
    tearDown = SessionReuseTests.tearDown
    client = SessionReuseTests.client
    records = SessionReuseTests.records
    call = SessionReuseTests.call
    def test_unique_workspace_per_scope_with_config_and_resumable_reap(self):
        self.call([{"role": "user", "content": "one"}], scope="scope-a")
        self.call([{"role": "user", "content": "two"}], scope="scope-b")
        news = [r for r in self.records() if r["event"] == "session/new"]
        cwds = [r["cwd"] for r in news]
        self.assertEqual(len(cwds), 2)
        self.assertNotEqual(cwds[0], cwds[1])
        for cwd in cwds:
            self.assertNotEqual(cwd, str(ROOT / "workspace"))
            # Durable data-home path: <data>/opencode-bridge/<profile>/<scope>
            parts = Path(cwd).parts
            self.assertEqual(parts[-4:-2], ("data", "opencode-bridge"))
            self.assertEqual(len(parts[-2]), 12)   # profile hash
            self.assertEqual(len(parts[-1]), 16)   # scope hash
            config = json.loads((Path(cwd) / "opencode.json").read_text())
            self.assertIn({"action": "tool.use", "resource": "*", "effect": "deny"},
                          config["policies"])
            self.assertNotIn("permissions", config)
        self.assertEqual(Path(cwds[0]).parent, Path(cwds[1]).parent)
        # Idle reap deletes ACP sessions and removes workspaces.
        for pooled in acp._POOL.values():
            pooled.last_used -= acp._POOL_IDLE_SECONDS + 1
        acp._pool_reap()
        self.assertEqual(acp._POOL, {})
        # Reap stops subprocesses only: sessions + workspace state stay
        # resumable, so the next message continues the same visible
        # conversation instead of deleting it and starting a new one.
        deletes = [r for r in self.records() if r["event"] == "session/delete"]
        self.assertEqual(len(deletes), 0)
        for cwd in cwds:
            self.assertTrue((Path(cwd) / "bridge-session.json").exists())

    def test_stateless_call_deletes_session_and_workspace(self):
        # Warm pool reset: used sid deleted, fresh sid ready, the
        # stateless workspace is retained only for the warm conn.
        self.call([{"role": "user", "content": "aux"}], scope=None)
        news = [r for r in self.records() if r["event"] == "session/new"]
        deletes = [r for r in self.records() if r["event"] == "session/delete"]
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len(news), 2)
        self.assertEqual([d["session"] for d in deletes],
                         [prompts[0]["session"]])
        self.assertNotEqual(news[1]["session"], prompts[0]["session"])

    def test_data_home_platforms(self):
        env = {"HOME": "/home/u", "USERPROFILE": r"C:\Users\u",
               "LOCALAPPDATA": r"C:\Users\u\AppData\Local"}
        # _bridge_data_home uses target-platform path semantics
        # (posixpath/ntpath), not host os.path, so results are identical
        # on any runner. Normalize separators for the win32 case only.
        def norm(path):
            return path.replace("\\", "/")
        self.assertEqual(norm(acp._bridge_data_home({**env, "XDG_DATA_HOME": "/xdg"}, "linux")),
                         "/xdg/opencode-bridge")
        self.assertEqual(norm(acp._bridge_data_home(env, "linux")),
                         "/home/u/.local/share/opencode-bridge")
        self.assertEqual(norm(acp._bridge_data_home(env, "darwin")),
                         "/home/u/Library/Application Support/opencode-bridge")
        self.assertEqual(norm(acp._bridge_data_home(env, "win32")),
                         "C:/Users/u/AppData/Local/opencode-bridge")
        self.assertEqual(norm(acp._bridge_data_home(
            {**env, "XDG_DATA_HOME": r"C:\xdg"}, "win32")),
            "C:/xdg/opencode-bridge")
        # Relative XDG is invalid per spec; fall back to home-tree path.
        self.assertEqual(norm(acp._bridge_data_home({**env, "XDG_DATA_HOME": "rel"}, "linux")),
                         "/home/u/.local/share/opencode-bridge")

    def test_same_scope_recreated_workspace_same_path(self):
        self.call([{"role": "user", "content": "one"}], scope="scope-a")
        for pooled in acp._POOL.values():
            pooled.last_used -= acp._POOL_IDLE_SECONDS + 1
        acp._pool_reap()
        self.call([{"role": "user", "content": "two"}], scope="scope-a")
        cwds = [r["cwd"] for r in self.records() if r["event"] == "session/new"]
        self.assertEqual(len(cwds), 2)
        self.assertEqual(cwds[0], cwds[1])  # same conversation, same project

    def test_discovery_session_deleted(self):
        self.client().list_models(timeout_seconds=10)
        news = [r for r in self.records() if r["event"] == "session/new"]
        deletes = [r for r in self.records() if r["event"] == "session/delete"]
        self.assertEqual(len(news), 1)
        self.assertEqual(len(deletes), 1)
        self.assertFalse(Path(news[0]["cwd"]).exists())

    def test_model_and_effort_switch_reuse_same_session(self):
        m1 = [{"role": "user", "content": "first on deepseek"}]
        r1 = self.call(m1, effort="low")
        m2 = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                   {"role": "user", "content": "now nemotron medium"}]
        r2 = self.call(m2, model="opencode__nemotron-3.5-super-vl-free", effort="medium")
        m3 = m2 + [{"role": "assistant", "content": r2.choices[0].message.content},
                   {"role": "user", "content": "back to deepseek"}]
        self.call(m3, effort="medium")  # clamps to low on deepseek
        sessions = [r for r in self.records() if r["event"] == "session/new"]
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len(sessions), 1)  # no new visible session per switch
        self.assertEqual(len({p["session"] for p in prompts}), 1)
        self.assertIn("now nemotron", prompts[1]["text"])
        self.assertNotIn("first on deepseek", prompts[1]["text"])  # delta kept
        sets = [(r["configId"], r["value"]) for r in self.records() if r["event"] == "set_config"]
        self.assertIn(("model", "opencode/nemotron-3.5-super-vl-free"), sets)
        self.assertIn(("effort", "medium"), sets)
        self.assertIn(("model", "opencode/deepseek-v4.1-flash-free"), sets)
        self.assertEqual(sets[-1], ("effort", "low"))  # medium -> low clamp



class AuditRegressionTests(unittest.TestCase):
    setUp = SessionReuseTests.setUp
    tearDown = SessionReuseTests.tearDown
    client = SessionReuseTests.client
    records = SessionReuseTests.records
    call = SessionReuseTests.call

    def test_tools_change_reuses_session_updates_schemas_in_delta(self):
        # Full catalog: other_tool is offered directly (compact
        # catalog would expose branch_* instead).  Set explicitly
        # so the test does not depend on suite ordering/env leaks.
        saved = os.environ.get("HERMES_OPENCODE_BRIDGE_CATALOG")
        os.environ["HERMES_OPENCODE_BRIDGE_CATALOG"] = "full"
        self.addCleanup(
            lambda: os.environ.pop(
                "HERMES_OPENCODE_BRIDGE_CATALOG", None)
            if saved is None else os.environ.__setitem__(
                "HERMES_OPENCODE_BRIDGE_CATALOG", saved))
        m1 = [{"role": "user", "content": "hi"}]
        r1 = self.call(m1)
        other = [{"type": "function", "function": {"name": "other_tool", "parameters": {"type": "object"}}}]
        self.call(m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                        {"role": "user", "content": "again"}], tools=other)
        sessions = [r for r in self.records() if r["event"] == "session/new"]
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len(sessions), 1)  # no new session per tools change
        # Companion mode: schemas live in native catalog, not delta
        # text; catalog endpoint now offers other_tool only.
        self.assertNotIn("other_tool", prompts[1]["text"])
        pooled = next(iter(acp._POOL.values()))
        self.assertEqual(
            [t["name"] for t in pooled.conn.companion._tools],
            ["other_tool"])

    def test_reap_never_closes_busy_session(self):
        self.call([{"role": "user", "content": "hi"}])
        pooled = next(iter(acp._POOL.values()))
        pooled.busy = True
        pooled.last_used -= acp._POOL_IDLE_SECONDS + 1
        acp._pool_reap()
        self.assertEqual(len(acp._POOL), 1)
        self.assertFalse(pooled.conn.dead)
        pooled.busy = False
        acp._pool_reap()
        self.assertEqual(len(acp._POOL), 0)
        self.assertTrue(pooled.conn.dead)

    def test_concurrent_first_calls_one_session(self):
        errors = []
        def worker(n):
            try:
                self.call([{"role": "user", "content": f"first {n}"}], scope="scope-race")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
        self.assertEqual(errors, [])
        sessions = [r for r in self.records() if r["event"] == "session/new"]
        # One pooled creation; divergent later turns may go stateless,
        # but no sibling workspace dirs for the pooled scope.
        # No sibling suffix dirs (scope-hash-xxxxxxxx) from the race.
        self.assertTrue(all(len(Path(r["cwd"]).name) == 16 for r in sessions))
        self.assertEqual(len(acp._POOL), 1)

    def test_gateway_restart_resumes_same_session_delta(self):
        m1 = [{"role": "user", "content": "before restart"}]
        r1 = self.call(m1)
        # Simulate gateway restart: subprocess killed, pool (in-memory)
        # gone, workspace + persisted binding remain on disk.
        pooled = next(iter(acp._POOL.values()))
        pooled.conn.owner.stop(force=True)
        pooled.conn.proc.wait(timeout=5)
        acp._POOL.clear()
        m2 = m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                   {"role": "user", "content": "c"}]
        self.call(m2)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len([r for r in self.records() if r["event"] == "session/new"]), 1)
        self.assertEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertIn("c", prompts[1]["text"])
        self.assertNotIn("before restart", prompts[1]["text"])  # delta only

    def test_restart_with_divergent_transcript_keeps_old_until_promotion(self):
        self.call([{"role": "user", "content": "old history"}])
        pooled = next(iter(acp._POOL.values()))
        old_sid = pooled.conn.sid
        pooled.conn.owner.stop(force=True)
        pooled.conn.proc.wait(timeout=5)
        acp._POOL.clear()
        r_new = self.call([{"role": "user", "content": "completely new history"}])
        # Candidate seeded, old main NOT deleted before proof.
        deletes = [r["session"] for r in self.records() if r["event"] == "session/delete"]
        self.assertNotIn(old_sid, deletes)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertIn("completely new history", prompts[1]["text"])
        # Next turn extends candidate: promote, delta, old deleted once.
        self.call([{"role": "user", "content": "completely new history"},
                   {"role": "assistant", "content": r_new.choices[0].message.content},
                   {"role": "user", "content": "continue new"}])
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(prompts[1]["session"], prompts[2]["session"])
        self.assertEqual(prompts[2]["text"], '{"role": "user", "content": "continue new"}')
        deletes = [r["session"] for r in self.records() if r["event"] == "session/delete"]
        self.assertEqual(deletes.count(old_sid), 1)

    def test_divergence_candidate_promotion_replaces_once_then_delta(self):
        m1 = [{"role": "user", "content": "original"}]
        r1 = self.call(m1)
        # Compress/undo: divergent transcript seeds retained candidate.
        c1 = [{"role": "system", "content": "summary"},
              {"role": "user", "content": "after compress"}]
        rc = self.call(c1)
        # Next turn extends candidate: promote candidate itself with a
        # delta (no second full resend), old main deleted once.
        c2 = c1 + [{"role": "assistant", "content": rc.choices[0].message.content},
                   {"role": "user", "content": "next after compress"}]
        r2 = self.call(c2)
        # Then delta again on the replaced session.
        c3 = c2 + [{"role": "assistant", "content": r2.choices[0].message.content},
                   {"role": "user", "content": "third"}]
        self.call(c3)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertEqual(prompts[1]["session"], prompts[2]["session"])  # candidate promoted
        self.assertEqual(prompts[2]["session"], prompts[3]["session"])
        self.assertIn("summary", prompts[1]["text"])       # candidate seed full once
        self.assertEqual(prompts[2]["text"], '{"role": "user", "content": "next after compress"}')  # promote delta
        self.assertNotIn("summary", prompts[3]["text"])    # delta after
        deletes = [r["session"] for r in self.records() if r["event"] == "session/delete"]
        self.assertIn(prompts[0]["session"], deletes)      # old main deleted

    def test_volatile_system_prompt_each_turn_same_session_delta(self):
        # Hermes rebuilds/ephemerally appends system bytes per turn on
        # some surfaces (date/memory/model identity). That alone must
        # not spawn a new visible conversation per user message.
        m1 = [{"role": "system", "content": "SYS date=Mon memory=empty"},
              {"role": "user", "content": "first question"}]
        r1 = self.call(m1)
        m2 = [{"role": "system", "content": "SYS date=Tue memory=workspace=/x"}] + m1[1:] + [
            {"role": "assistant", "content": r1.choices[0].message.content},
            {"role": "user", "content": "c"}]
        r2 = self.call(m2)
        m3 = [{"role": "system", "content": "SYS date=Wed memory=more"}] + m2[1:] + [
            {"role": "assistant", "content": r2.choices[0].message.content},
            {"role": "user", "content": "d"}]
        self.call(m3)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len([r for r in self.records()
                              if r["event"] == "session/new"]), 1)
        self.assertEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertEqual(prompts[1]["session"], prompts[2]["session"])
        self.assertIn("memory=workspace=/x", prompts[1]["text"])  # update rides delta
        self.assertNotIn("first question", prompts[1]["text"])   # still delta
        self.assertIn("memory=more", prompts[2]["text"])

    def test_client_close_between_messages_keeps_pooled_session(self):
        # Hermes closing/replacing the creating client between user
        # messages (no gateway restart) must not kill the idle pooled
        # subprocess or poison it via the old client's cancelled flag.
        client = self.client()
        m1 = [{"role": "user", "content": "first"}]
        r1 = client.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free", messages=m1,
            tools=TOOLS, timeout=10, hermes_cache_scope_id="scope-1")
        client.close()
        self.call(m1 + [{"role": "assistant",
                         "content": r1.choices[0].message.content},
                        {"role": "user", "content": "c"}])
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len([r for r in self.records()
                              if r["event"] == "session/new"]), 1)
        self.assertEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertNotIn("first", prompts[1]["text"].split("c")[0][-100:])

    def test_assistant_representation_churn_same_session(self):
        # None vs "" content and dict vs string tool arguments are the
        # same history row replayed, not divergence.
        m1 = [{"role": "user", "content": "check"}]
        r1 = self.call(m1)
        call = {"id": "t1", "type": "function",
                "function": {"name": "check_connection",
                             "arguments": {"status": "ok"}}}
        m2 = m1 + [{"role": "assistant", "content": None, "tool_calls": [call]},
                   {"role": "tool", "tool_call_id": "t1", "content": "done"},
                   {"role": "user", "content": "next"}]
        r2 = self.call(m2)
        call2 = {"id": "t1", "type": "function",
                 "function": {"name": "check_connection",
                              "arguments": '{ "status" : "ok" }'}}
        m3 = m1 + [{"role": "assistant", "content": "", "tool_calls": [call2]},
                   {"role": "tool", "tool_call_id": "t1", "content": "done"},
                   {"role": "user", "content": "next"},
                   {"role": "assistant", "content": r2.choices[0].message.content},
                   {"role": "user", "content": "again"}]
        self.call(m3)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len([r for r in self.records()
                              if r["event"] == "session/new"]), 1)
        self.assertEqual(prompts[1]["session"], prompts[2]["session"])

    def test_resume_with_volatile_system_same_session(self):
        m1 = [{"role": "system", "content": "SYS v1"},
              {"role": "user", "content": "before"}]
        r1 = self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        pooled.conn.owner.stop(force=True)
        pooled.conn.proc.wait(timeout=5)
        acp._POOL.clear()
        m2 = [{"role": "system", "content": "SYS v2"}] + m1[1:] + [
            {"role": "assistant", "content": r1.choices[0].message.content},
            {"role": "user", "content": "c"}]
        self.call(m2)
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(len([r for r in self.records()
                              if r["event"] == "session/new"]), 1)
        self.assertEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertIn("SYS v2", prompts[1]["text"])
        self.assertNotIn("before", prompts[1]["text"])

    def test_reap_then_resume_same_session(self):
        m1 = [{"role": "user", "content": "hi"}]
        r1 = self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        pooled.last_used -= acp._POOL_IDLE_SECONDS + 1
        acp._pool_reap()
        self.assertEqual(len(acp._POOL), 0)
        self.call(m1 + [{"role": "assistant", "content": r1.choices[0].message.content},
                        {"role": "user", "content": "again"}])
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertNotIn("hi", prompts[1]["text"].split("again")[0][-100:])

    def test_reconstructed_s1_seamless_pool_miss_resumes_delta(self):
        # Reconstructed from uploaded s1/s2 OpenCode exports (2026-12-15):
        # s1 seed + 4 tool-loop delta turns in one session, final answer,
        # user "c", assistant reply, user seamless question. s2 was a
        # full resend in the SAME scope workspace, which proves pooled
        # creation after a pool miss (divergence would go stateless in a
        # uuid workspace and delete on close). Pool cleared before the
        # seamless turn simulates that proven miss; persisted binding
        # must resume the same session with a delta, not session/new.
        msgs = [{"role": "system", "content": "SYS"},
                {"role": "user", "content": "c"}]
        self.call(msgs)
        for call_id, name in [("ws_inspect_1", "terminal"), ("ws_setup_1", "terminal"),
                              ("ws_readme_1", "write_file"), ("mem_workspace_1", "memory")]:
            msgs = msgs + [
                {"role": "assistant", "content": None,
                 "tool_calls": [{"id": call_id, "type": "function",
                                 "function": {"name": name, "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": call_id, "content": "result"}]
            result = self.call(msgs)
        msgs = msgs + [{"role": "assistant",
                        "content": result.choices[0].message.content},
                       {"role": "user", "content": "c"}]
        result = self.call(msgs)
        msgs = msgs + [{"role": "assistant",
                        "content": result.choices[0].message.content}]
        pooled = next(iter(acp._POOL.values()))
        pooled.conn.owner.stop(force=True)
        pooled.conn.proc.wait(timeout=5)
        acp._POOL.clear()  # proven pool miss before seamless turn
        self.call(msgs + [{"role": "user",
                           "content": "what you suggest for windows seemless vm"}])
        records = self.records()
        prompts = [r for r in records if r["event"] == "prompt"]
        self.assertEqual(len([r for r in records if r["event"] == "session/new"]), 1)
        self.assertEqual(len({r["session"] for r in prompts}), 1)
        self.assertIn("seemless vm", prompts[-1]["text"])
        self.assertNotIn("SYS", prompts[-1]["text"])  # delta, not full resend
        # Delta prompts are minimal: tool turn = result only, user turn =
        # message only, no protocol reminder burying the new message.
        # Companion seed: short native-tool contract once, no
        # envelope protocol / duplicated tool schemas in prompt.
        self.assertEqual(prompts[0]["text"].count("branch_call"), 1)
        self.assertNotIn("REMOTE TOOL PROTOCOL", prompts[0]["text"])
        self.assertNotIn("hermes_tool_call", prompts[0]["text"])
        self.assertEqual(prompts[1]["text"],
                         '{"role": "tool", "content": "result", "tool_call_id": "ws_inspect_1"}')
        self.assertEqual(prompts[-2]["text"], '{"role": "user", "content": "c"}')
        self.assertEqual(prompts[-1]["text"],
                         '{"role": "user", "content": "what you suggest for windows seemless vm"}')


class FinalPlanTests(unittest.TestCase):
    setUp = SessionReuseTests.setUp
    tearDown = SessionReuseTests.tearDown
    client = SessionReuseTests.client
    records = SessionReuseTests.records
    call = SessionReuseTests.call

    def test_delegate_sibling_sub_scope_separate_sessions(self):
        # Hermes delegate siblings share sub_ cache scope; binding must
        # also key on session_id or siblings collide in one session.
        self.call([{"role": "user", "content": "sibling A task"}],
                  scope="sub_parenthash", session_id="child-a")
        self.call([{"role": "user", "content": "sibling B task"}],
                  scope="sub_parenthash", session_id="child-b")
        self.call([{"role": "user", "content": "sibling A task"},
                   {"role": "assistant", "content": "FAKE_ACP_OK"},
                   {"role": "user", "content": "A next"}],
                  scope="sub_parenthash", session_id="child-a")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertEqual(prompts[0]["session"], prompts[2]["session"])
        self.assertEqual(prompts[2]["text"], '{"role": "user", "content": "A next"}')
        self.assertEqual(len(acp._POOL), 2)

    def test_compression_end_to_end_candidate_promote(self):
        # Hermes owns compression: aux summary (no ids) stateless,
        # compacted transcript seeds candidate, old uncompressed main
        # intact until next turn extends candidate, then promoted +
        # old deleted once. OpenCode compaction stays disabled.
        m1 = [{"role": "system", "content": "SYS"},
              {"role": "user", "content": "long history " * 50}]
        r1 = self.call(m1, session_id="sess-1")
        self.call([{"role": "user", "content": "summarize the above"}],
                  scope=None)  # compression aux, no identity
        compacted = [{"role": "system", "content": "SYS"},
                     {"role": "user", "content": "SUMMARY of long history"},
                     {"role": "user", "content": "after compress"}]
        rc = self.call(compacted, session_id="sess-1")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertNotEqual(prompts[0]["session"], prompts[2]["session"])
        self.assertIn("SUMMARY", prompts[2]["text"])
        deletes = [r["session"] for r in self.records()
                   if r["event"] == "session/delete"]
        self.assertNotIn(prompts[0]["session"], deletes)  # old intact
        nxt = compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue compacted"}]
        self.call(nxt, session_id="sess-1")
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(prompts[2]["session"], prompts[3]["session"])
        self.assertEqual(prompts[3]["text"], '{"role": "user", "content": "continue compacted"}')
        deletes = [r["session"] for r in self.records()
                   if r["event"] == "session/delete"]
        self.assertEqual(deletes.count(prompts[0]["session"]), 1)

    def test_candidate_dropped_when_main_extends(self):
        m1 = [{"role": "user", "content": "main history"}]
        r1 = self.call(m1)
        self.call([{"role": "user", "content": "side stream"}])  # candidate
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        candidate_sid = prompts[1]["session"]
        self.call(m1 + [{"role": "assistant",
                         "content": r1.choices[0].message.content},
                        {"role": "user", "content": "main next"}])
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(prompts[0]["session"], prompts[2]["session"])
        self.assertEqual(prompts[2]["text"], '{"role": "user", "content": "main next"}')
        deletes = [r["session"] for r in self.records()
                   if r["event"] == "session/delete"]
        self.assertIn(candidate_sid, deletes)
        self.assertNotIn(prompts[0]["session"], deletes)

    def test_candidate_survives_restart_then_promotes(self):
        m1 = [{"role": "user", "content": "before compress"}]
        self.call(m1)
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after compress"}]
        rc = self.call(compacted)
        pooled = next(iter(acp._POOL.values()))
        pooled.conn.owner.stop(force=True)
        pooled.conn.proc.wait(timeout=5)
        if pooled.candidate_conn:
            pooled.candidate_conn.owner.stop(force=True)
            pooled.candidate_conn.proc.wait(timeout=5)
        acp._POOL.clear()  # gateway restart between candidate/promote
        self.call(compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"}])
        prompts = [r for r in self.records() if r["event"] == "prompt"]
        self.assertEqual(prompts[1]["session"], prompts[2]["session"])
        self.assertEqual(prompts[2]["text"], '{"role": "user", "content": "continue"}')
        deletes = [r["session"] for r in self.records()
                   if r["event"] == "session/delete"]
        self.assertEqual(deletes.count(prompts[0]["session"]), 1)

    def test_diagnostics_paths_hashes_no_content(self):
        import logging
        with self.assertLogs("opencode_bridge", level="INFO") as logs:
            m1 = [{"role": "user", "content": "secret main text"}]
            r1 = self.call(m1, session_id="sess-diag")
            self.call(m1 + [{"role": "assistant",
                             "content": r1.choices[0].message.content},
                            {"role": "user", "content": "c"}],
                      session_id="sess-diag")
            self.call([{"role": "user", "content": "aux secret"}],
                      scope=None)
        joined = "\n".join(logs.output)
        for path in ("path=seed", "path=delta", "path=aux-stateless"):
            self.assertIn(path, joined)
        self.assertIn("scope_hash=", joined)
        self.assertNotIn("secret main text", joined)
        self.assertNotIn("aux secret", joined)
        self.assertNotIn("scope-1", joined)

    def test_binding_state_records_session_metadata(self):
        self.call([{"role": "user", "content": "hi"}],
                  scope="scope-meta", session_id="sess-meta")
        pooled = next(iter(acp._POOL.values()))
        state = json.loads(
            (Path(pooled.conn.workspace) / "bridge-session.json").read_text())
        self.assertEqual(state["v"], 2)
        self.assertEqual(state["hermesSessionId"], "sess-meta")
        self.assertEqual(state["sessionId"], pooled.conn.sid)
        self.assertNotIn("hi", json.dumps(state["sentHashes"]))


class ReviewBugRegressionTests(unittest.TestCase):
    """Proven review bugs H1-H5/M1-M5/M8/M9: one regression each."""
    setUp = SessionReuseTests.setUp
    tearDown = SessionReuseTests.tearDown
    client = SessionReuseTests.client
    records = SessionReuseTests.records
    call = SessionReuseTests.call

    def call_scenario(self, messages, scenario, scope="scope-1",
                      tools=TOOLS, effort=None):
        kwargs = {"hermes_cache_scope_id": scope}
        if effort:
            kwargs["reasoning_effort"] = effort
        return self.client(scenario).chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free", messages=messages,
            tools=tools, timeout=10, **kwargs)

    def prompts(self):
        return [r for r in self.records() if r["event"] == "prompt"]

    def deletes(self):
        return [r["session"] for r in self.records()
                if r["event"] == "session/delete"]

    def kill_pool(self):
        for pooled in list(acp._POOL.values()):
            pooled.conn.close(delete_session=False, remove_workspace=False)
            if pooled.candidate_conn:
                pooled.candidate_conn.close(delete_session=False,
                                            remove_workspace=False)
        acp._POOL.clear()

    # H1: dead-pool eviction must not tear down a busy/queued entry.
    def test_dead_busy_entry_not_evicted_by_concurrent_same_scope(self):
        m1 = [{"role": "user", "content": "main history"}]
        r1 = self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        key = next(iter(acp._POOL))
        main_sid = pooled.conn.sid
        pooled.lock.acquire()
        pooled.busy = True
        pooled.conn.dead = True
        errors, results = [], []
        def worker():
            try:
                results.append(self.call(
                    m1 + [{"role": "assistant",
                           "content": r1.choices[0].message.content},
                          {"role": "user", "content": "next"}]))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        thread = threading.Thread(target=worker)
        thread.start()
        try:
            time.sleep(0.3)
            self.assertTrue(thread.is_alive())  # queued, not tearing down
            self.assertIs(acp._POOL.get(key), pooled)
        finally:
            pooled.lock.release()
        thread.join(timeout=20)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 1)
        self.assertIs(acp._POOL.get(key), pooled)
        self.assertNotIn(main_sid, self.deletes())

    # H2: candidate conn adopted, so its delete survives creator cancel.
    def test_candidate_delete_after_creating_client_cancelled(self):
        m1 = [{"role": "user", "content": "main history"}]
        r1 = self.call(m1)
        creator = self.client()
        creator.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=[{"role": "user", "content": "side stream"}],
            tools=TOOLS, timeout=10, hermes_cache_scope_id="scope-1")
        candidate_sid = self.prompts()[1]["session"]
        creator.close()  # cancelled: would refuse candidate delete
        self.call(m1 + [{"role": "assistant",
                         "content": r1.choices[0].message.content},
                        {"role": "user", "content": "main next"}])
        self.assertIn(candidate_sid, self.deletes())

    # H3: dead live candidate resumes by sid and promotes.
    def test_dead_live_candidate_resumes_and_promotes(self):
        self.call([{"role": "user", "content": "before compress"}])
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after compress"}]
        rc = self.call(compacted)
        pooled = next(iter(acp._POOL.values()))
        pooled.candidate_conn.owner.stop(force=True)
        pooled.candidate_conn.proc.wait(timeout=5)
        self.call(compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"}])
        prompts = self.prompts()
        self.assertEqual(prompts[1]["session"], prompts[2]["session"])
        self.assertEqual(prompts[2]["text"], '{"role": "user", "content": "continue"}')
        self.assertEqual(self.deletes().count(prompts[0]["session"]), 1)

    # H3 mid-delta death + M2 empty resume-fail session deleted.
    def test_candidate_resume_fail_reseeds_and_deletes_empty(self):
        self.call_scenario([{"role": "user", "content": "before"}],
                           "resume-fail")
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after compress"}]
        rc = self.call_scenario(compacted, "resume-fail")
        pooled = next(iter(acp._POOL.values()))
        pooled.candidate_conn.owner.stop(force=True)
        pooled.candidate_conn.proc.wait(timeout=5)
        extended = compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"}]
        r2 = self.call_scenario(extended, "resume-fail")
        prompts = self.prompts()
        news = [r["session"] for r in self.records()
                if r["event"] == "session/new"]
        # main, candidate1, empty (failed resume), reseeded candidate2
        self.assertEqual(len(news), 4)
        self.assertEqual(prompts[2]["session"], news[3])
        self.assertIn("SUMMARY", prompts[2]["text"])  # full reseed
        self.assertIn(news[2], self.deletes())       # empty not orphaned
        self.assertNotIn(prompts[1]["session"], self.deletes())  # pending
        self.call_scenario(extended + [
            {"role": "assistant", "content": r2.choices[0].message.content},
            {"role": "user", "content": "promote now"}], "resume-fail")
        prompts = self.prompts()
        self.assertEqual(prompts[2]["session"], prompts[3]["session"])
        self.assertIn(prompts[1]["session"], self.deletes())  # flushed
        self.assertIn(prompts[0]["session"], self.deletes())

    def test_candidate_dies_mid_delta_reseeds(self):
        # Steering semantics: candidate death mid-delta retains the
        # candidate; retry with appended steer promotes the SAME
        # candidate session instead of seeding a new conversation.
        # No output was observed from the dying delta, so admission
        # is unacked and the retry re-sends the FULL transcript on
        # that same candidate session (not delta-only).
        self.call([{"role": "user", "content": "before compress"}])
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after compress"}]
        rc = self.call(compacted)
        pooled = next(iter(acp._POOL.values()))
        old_candidate_sid = pooled.candidate_conn.sid
        real_request = pooled.candidate_conn.request
        def dying_request(*args, **kwargs):
            pooled.candidate_conn.dead = True
            raise RuntimeError("OpenCode ACP exited before replying")
        pooled.candidate_conn.request = dying_request
        extended = compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"}]
        with self.assertRaises(RuntimeError):
            self.call(extended)
        pooled.candidate_conn.request = real_request
        pooled.candidate_conn.dead = False
        r2 = self.call(extended + [
            {"role": "assistant", "content": "", "hidden": True},
            {"role": "user", "content": "c",
             "api_content": "[System note: redirected] c"}])
        prompts = self.prompts()
        self.assertEqual(prompts[-1]["session"], old_candidate_sid)
        self.assertIn("redirected", prompts[-1]["text"])
        self.assertIn("SUMMARY", prompts[-1]["text"])  # full re-prompt
        pooled = next(iter(acp._POOL.values()))
        self.assertEqual(pooled.conn.sid, old_candidate_sid)  # promoted
        self.assertIsNone(pooled.candidate_conn)
        self.assertEqual(pooled.inflight_hashes, [])

    # H4: durable workspace never rmtree'd on connection init failure.
    def test_connect_pooled_init_failure_preserves_binding(self):
        self.call([{"role": "user", "content": "hi"}])
        pooled = next(iter(acp._POOL.values()))
        state_path = Path(pooled.conn.workspace) / "bridge-session.json"
        before = state_path.read_text()
        self.kill_pool()
        with self.assertRaises(RuntimeError):
            self.client("invalid-json")._connect_pooled(5, "scope-1", [])
        self.assertEqual(state_path.read_text(), before)

    def test_replace_dead_init_failure_preserves_binding(self):
        m1 = [{"role": "user", "content": "hi"}]
        self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        state_path = Path(pooled.conn.workspace) / "bridge-session.json"
        before = state_path.read_text()
        with self.assertRaises(RuntimeError):
            self.client("invalid-json")._replace_dead_locked(
                pooled, next(iter(acp._POOL)),
                canonical_model="opencode/deepseek-v4.1-flash-free",
                messages=m1, incoming=acp._canonical_messages(m1),
                tools=TOOLS, tool_choice=None, timeout_seconds=5,
                effort=None)
        self.assertEqual(state_path.read_text(), before)

    # H5: first prompt after resume force-configures; missing state
    # model is not assumed to be the requested one.
    def test_resume_force_configures_even_if_state_model_missing(self):
        m1 = [{"role": "user", "content": "before restart"}]
        r1 = self.call(m1, effort="low")
        pooled = next(iter(acp._POOL.values()))
        main_sid = pooled.conn.sid
        state_path = Path(pooled.conn.workspace) / "bridge-session.json"
        state = json.loads(state_path.read_text())
        del state["model"], state["effort"]
        state_path.write_text(json.dumps(state))
        self.kill_pool()
        before = len([r for r in self.records()
                      if r["event"] == "set_config"])
        self.call(m1 + [{"role": "assistant",
                         "content": r1.choices[0].message.content},
                        {"role": "user", "content": "c"}], effort="low")
        sets = [r for r in self.records()
                if r["event"] == "set_config"][before:]
        self.assertIn((main_sid, "model",
                       "opencode/deepseek-v4.1-flash-free"),
                      [(r["session"], r["configId"], r["value"])
                       for r in sets])
        self.assertEqual(self.prompts()[-1]["text"], '{"role": "user", "content": "c"}')

    def test_candidate_resume_force_configures(self):
        self.call([{"role": "user", "content": "before compress"}])
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after compress"}]
        rc = self.call(compacted)
        candidate_sid = self.prompts()[1]["session"]
        self.kill_pool()
        before = len([r for r in self.records()
                      if r["event"] == "set_config"])
        self.call(compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"}])
        sets = [r for r in self.records()
                if r["event"] == "set_config"][before:]
        self.assertIn(candidate_sid,
                      [r["session"] for r in sets
                       if r["configId"] == "model"])

    def test_fork_after_resume_configures_fork_then_main(self):
        m1 = [{"role": "user", "content": "main turn"}]
        r1 = self.call(m1)
        main_sid = self.prompts()[0]["session"]
        self.kill_pool()
        review = m1 + [{"role": "assistant",
                        "content": r1.choices[0].message.content},
                       {"role": "user", "content":
                        "Review the conversation above and consider "
                        "saving to memory if appropriate."}]
        before = len([r for r in self.records()
                      if r["event"] == "set_config"])
        self.call(review)
        fork_sid = self.prompts()[1]["session"]
        sets = [r for r in self.records()
                if r["event"] == "set_config"][before:]
        self.assertIn(fork_sid, [r["session"] for r in sets
                                 if r["configId"] == "model"])
        before = len([r for r in self.records()
                      if r["event"] == "set_config"])
        self.call(m1 + [{"role": "assistant",
                         "content": r1.choices[0].message.content},
                        {"role": "user", "content": "main next"}])
        sets = [r for r in self.records()
                if r["event"] == "set_config"][before:]
        # Main was still unconfirmed after the fork: configure it too.
        self.assertIn(main_sid, [r["session"] for r in sets
                                 if r["configId"] == "model"])

    # M1: resume-failed seed pending-deletes the persisted candidate.
    def test_resume_failed_seed_pending_deletes_candidate(self):
        self.call([{"role": "user", "content": "main history"}])
        self.call([{"role": "user", "content": "side stream"}])
        main_sid, candidate_sid = (p["session"] for p in self.prompts())
        pooled = next(iter(acp._POOL.values()))
        workspace = pooled.conn.workspace
        self.kill_pool()
        m1 = [{"role": "user", "content": "main history"},
              {"role": "assistant", "content": "FAKE_ACP_OK"},
              {"role": "user", "content": "next"}]
        r = self.call_scenario(m1, "resume-fail")
        state = json.loads(
            (Path(workspace) / "bridge-session.json").read_text())
        self.assertIn(main_sid, state["pendingDeleteSids"])
        self.assertIn(candidate_sid, state["pendingDeleteSids"])
        self.call_scenario(m1 + [
            {"role": "assistant", "content": r.choices[0].message.content},
            {"role": "user", "content": "again"}], "resume-fail")
        self.assertIn(main_sid, self.deletes())
        self.assertIn(candidate_sid, self.deletes())

    # M4: fork signature on pool miss never seeds/pollutes main.
    def test_fork_pool_miss_no_binding_stateless(self):
        fork = [{"role": "user", "content": "history"},
                {"role": "assistant", "content": "FAKE_ACP_OK"},
                {"role": "user", "content":
                 "Review the conversation above and consider saving "
                 "to memory if appropriate."}]
        self.call(fork, scope="scope-fork")
        self.assertEqual(len(acp._POOL), 0)
        self.assertIn(self.prompts()[0]["session"], self.deletes())
        self.call([{"role": "user", "content": "real main"}],
                  scope="scope-fork")
        prompts = self.prompts()
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        self.assertIn("real main", prompts[1]["text"])
        self.assertNotIn("Review the conversation", prompts[1]["text"])
        self.assertEqual(len(acp._POOL), 1)

    def test_fork_resume_failed_preserves_binding_stateless(self):
        m1 = [{"role": "user", "content": "main turn"}]
        r1 = self.call(m1)
        main_sid = self.prompts()[0]["session"]
        pooled = next(iter(acp._POOL.values()))
        state_path = Path(pooled.conn.workspace) / "bridge-session.json"
        before = state_path.read_text()
        self.kill_pool()
        review = m1 + [{"role": "assistant",
                        "content": r1.choices[0].message.content},
                       {"role": "user", "content":
                        "Review the conversation above and consider "
                        "saving to memory if appropriate."}]
        self.call_scenario(review, "resume-fail")
        self.assertEqual(len(acp._POOL), 0)
        self.assertEqual(state_path.read_text(), before)
        news = [r["session"] for r in self.records()
                if r["event"] == "session/new"]
        self.assertIn(news[1], self.deletes())  # empty replacement
        self.call(m1 + [{"role": "assistant",
                         "content": r1.choices[0].message.content},
                        {"role": "user", "content": "main next"}])
        self.assertEqual(self.prompts()[-1]["session"], main_sid)
        self.assertEqual(self.prompts()[-1]["text"], '{"role": "user", "content": "main next"}')

    # M5: reap skips claimed entries; just-resumed/seeded survive
    # their insertion reap even over capacity.
    def test_reap_skips_claimed_entry(self):
        self.call([{"role": "user", "content": "hi"}])
        pooled = next(iter(acp._POOL.values()))
        pooled.claims = 1
        pooled.last_used -= acp._POOL_IDLE_SECONDS + 1
        acp._pool_reap()
        self.assertEqual(len(acp._POOL), 1)
        self.assertFalse(pooled.conn.dead)
        pooled.claims = 0
        acp._pool_reap()
        self.assertEqual(len(acp._POOL), 0)

    def _busy_fakes(self, count):
        for index in range(count):
            acp._POOL[("fake", index)] = types.SimpleNamespace(
                busy=True, claims=0, last_used=0,
                conn=types.SimpleNamespace(
                    dead=False, close=lambda **kwargs: None),
                candidate_conn=None)

    def _drop_fakes(self):
        for key in [k for k in acp._POOL if k[0] == "fake"]:
            del acp._POOL[key]

    def test_just_resumed_not_reaped_over_capacity(self):
        m1 = [{"role": "user", "content": "before restart"}]
        r1 = self.call(m1)
        main_sid = self.prompts()[0]["session"]
        self.kill_pool()
        self._busy_fakes(acp._POOL_MAX - 1)
        try:
            self.call(m1 + [{"role": "assistant",
                             "content": r1.choices[0].message.content},
                            {"role": "user", "content": "c"}])
            self.assertEqual(len(acp._POOL), acp._POOL_MAX)
            self.assertEqual(self.prompts()[-1]["session"], main_sid)
            self.assertEqual(self.prompts()[-1]["text"], '{"role": "user", "content": "c"}')
        finally:
            self._drop_fakes()

    def test_just_seeded_not_reaped_over_capacity(self):
        self._busy_fakes(acp._POOL_MAX - 1)
        try:
            self.call([{"role": "user", "content": "hi"}],
                      scope="scope-seed")
            self.assertEqual(len(acp._POOL), acp._POOL_MAX)
            pooled = [v for k, v in acp._POOL.items()
                      if k[0] != "fake"][0]
            self.assertFalse(pooled.conn.dead)
        finally:
            self._drop_fakes()

    # M8: state validation.
    def test_state_validation(self):
        workspace = Path(self.tmp.name) / "statews"
        workspace.mkdir()
        valid = {
            "v": 2, "sessionId": "main-sid",
            "sentHashes": ["a" * 64, "b" * 64],
            "sentRoles": ["user", "assistant"],
            "lastAnswer": "answer", "model": "m", "effort": None,
            "toolsHash": "c" * 64, "hermesSessionId": "s",
            "scopeHash": "d" * 16, "pendingDeleteSids": ["old-sid"],
            "candidate": {
                "sessionId": "cand-sid", "sentHashes": ["e" * 64],
                "sentRoles": ["user"], "lastAnswer": "cand answer",
                "model": None, "effort": "low", "toolsHash": ""},
        }
        def read(state):
            (workspace / "bridge-session.json").write_text(
                json.dumps(state))
            return acp._read_state(str(workspace))
        self.assertIsNotNone(read(valid))
        minimal = {k: v for k, v in valid.items()
                   if k not in ("model", "effort", "pendingDeleteSids",
                                "candidate")}
        self.assertIsNotNone(read(minimal))  # missing model is valid
        def mutated(path, value):
            state = copy.deepcopy(valid)
            target = state
            for part in path[:-1]:
                target = target[part]
            if value is ...:
                del target[path[-1]]
            else:
                target[path[-1]] = value
            return state
        invalid = [
            ("empty sessionId", mutated(["sessionId"], "")),
            ("empty hashes", mutated(["sentHashes"], [])),
            ("hash not hex", mutated(["sentHashes"], ["x" * 64, "b" * 64])),
            ("hash short", mutated(["sentHashes"], ["a" * 12, "b" * 64])),
            ("hash not str", mutated(["sentHashes"], [1, "b" * 64])),
            ("roles length", mutated(["sentRoles"], ["user"])),
            ("roles type", mutated(["sentRoles"], ["user", 3])),
            ("roles missing", mutated(["sentRoles"], ...)),
            ("lastAnswer type", mutated(["lastAnswer"], 3)),
            ("lastAnswer missing", mutated(["lastAnswer"], ...)),
            ("model type", mutated(["model"], 3)),
            ("pending not list", mutated(["pendingDeleteSids"], "old")),
            ("pending item type", mutated(["pendingDeleteSids"], [3])),
            ("pending empty item", mutated(["pendingDeleteSids"], [""])),
            ("pending names main",
             mutated(["pendingDeleteSids"], ["main-sid"])),
            ("candidate not dict", mutated(["candidate"], "cand")),
            ("candidate empty sid",
             mutated(["candidate", "sessionId"], "")),
            ("candidate sid is main",
             mutated(["candidate", "sessionId"], "main-sid")),
            ("candidate empty hashes",
             mutated(["candidate", "sentHashes"], [])),
            ("candidate roles length",
             mutated(["candidate", "sentRoles"], ["user", "user"])),
            ("candidate lastAnswer type",
             mutated(["candidate", "lastAnswer"], None)),
            ("candidate model type", mutated(["candidate", "model"], 3)),
        ]
        for name, state in invalid:
            with self.subTest(name=name):
                self.assertIsNone(read(state))

    # M9: state file permissions (lastAnswer is plaintext).
    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_state_file_mode_0600(self):
        m1 = [{"role": "user", "content": "hi"}]
        r1 = self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        state_path = Path(pooled.conn.workspace) / "bridge-session.json"
        self.assertEqual(stat.S_IMODE(state_path.stat().st_mode), 0o600)
        os.chmod(state_path, 0o644)
        self.call(m1 + [{"role": "assistant",
                         "content": r1.choices[0].message.content},
                        {"role": "user", "content": "again"}])
        self.assertEqual(stat.S_IMODE(state_path.stat().st_mode), 0o600)

    # M3: pending deletes clear only when confirmed.
    def test_delete_sid_bool_and_flush_retains_failures(self):
        client = acp.OpenCodeBridgeClient.__new__(
            acp.OpenCodeBridgeClient)
        stub = types.SimpleNamespace(sid="live", dead=False, fail=True)
        def request(method, params, timeout):
            if method == "session/delete" and stub.fail \
                    and params["sessionId"] == "bad":
                raise RuntimeError("delete refused")
            return {}
        stub.request = request
        self.assertTrue(client._delete_sid_on(stub, "good", 5))
        self.assertFalse(client._delete_sid_on(stub, "bad", 5))
        self.assertTrue(client._delete_sid_on(stub, "live", 5))
        self.assertTrue(client._delete_sid_on(stub, "", 5))
        stub.dead = True
        self.assertFalse(client._delete_sid_on(stub, "good", 5))
        stub.dead = False
        pooled = types.SimpleNamespace(
            conn=stub, pending_delete_sids=["bad", "good", "bad"])
        client._flush_pending_deletes(pooled, 5)
        self.assertEqual(pooled.pending_delete_sids, ["bad"])
        stub.fail = False
        client._flush_pending_deletes(pooled, 5)
        self.assertEqual(pooled.pending_delete_sids, [])

    def test_drop_candidate_unconfirmed_delete_becomes_pending(self):
        self.call([{"role": "user", "content": "main history"}])
        self.call([{"role": "user", "content": "side stream"}])
        pooled = next(iter(acp._POOL.values()))
        candidate_conn = pooled.candidate_conn
        candidate_sid = candidate_conn.sid
        real_close = candidate_conn.close
        candidate_conn.close = lambda **kwargs: False
        try:
            self.client()._drop_candidate(pooled, 5)
        finally:
            real_close(delete_session=True, remove_workspace=False)
        self.assertIsNone(pooled.candidate_conn)
        self.assertIn(candidate_sid, pooled.pending_delete_sids)


class SteeringReviewTests(unittest.TestCase):
    """0.5.3 review blockers: replace-dead, dispatch-time
    in-flight, parked steer, exact candidate, droppable rows."""
    client = SessionReuseTests.client
    records = SessionReuseTests.records
    call = SessionReuseTests.call
    call_scenario = ReviewBugRegressionTests.call_scenario

    def setUp(self):
        SessionReuseTests.setUp(self)
        self._saved_catalog = os.environ.get(
            "HERMES_OPENCODE_BRIDGE_CATALOG")
        os.environ["HERMES_OPENCODE_BRIDGE_CATALOG"] = "full"

    def tearDown(self):
        if self._saved_catalog is None:
            os.environ.pop("HERMES_OPENCODE_BRIDGE_CATALOG", None)
        else:
            os.environ["HERMES_OPENCODE_BRIDGE_CATALOG"] = (
                self._saved_catalog)
        SessionReuseTests.tearDown(self)
    prompts = ReviewBugRegressionTests.prompts
    deletes = ReviewBugRegressionTests.deletes
    kill_pool = ReviewBugRegressionTests.kill_pool

    @staticmethod
    def redirect(base, steer="c"):
        return base + [
            {"role": "assistant", "content": "", "hidden": True},
            {"role": "user", "content": steer,
             "api_content": "[System note: redirected] " + steer}]

    def interrupt_call(self, messages, scenario="slow", scope="scope-1"):
        item = self.client(scenario)
        errors = []
        def run():
            try:
                item.chat.completions.create(
                    model="opencode__deepseek-v4.1-flash-free",
                    messages=messages, tools=TOOLS, timeout=10,
                    hermes_cache_scope_id=scope)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        before = len(self.prompts())
        thread = threading.Thread(target=run)
        thread.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and len(self.prompts()) <= before:
            time.sleep(0.01)
        self.assertGreater(len(self.prompts()), before)
        item.cancel()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors)

    # 1. _replace_dead_locked success, no candidate.
    def test_replace_dead_success_no_candidate(self):
        m1 = [{"role": "user", "content": "main history"}]
        r1 = self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        old_sid = pooled.conn.sid
        m2 = m1 + [{"role": "assistant",
                    "content": r1.choices[0].message.content},
                   {"role": "user", "content": "next"}]
        outcome = self.client()._replace_dead_locked(
            pooled, next(iter(acp._POOL)),
            canonical_model="opencode/deepseek-v4.1-flash-free",
            messages=m2, incoming=acp._canonical_messages(m2),
            tools=TOOLS, tool_choice=None, timeout_seconds=10,
            effort=None)
        self.assertIn("FAKE_ACP_OK", outcome[0])
        self.assertNotEqual(pooled.conn.sid, old_sid)
        self.assertIsNone(pooled.candidate_conn)
        self.assertIsNone(pooled.candidate_state)
        self.assertEqual(pooled.inflight_hashes, [])
        self.assertFalse(pooled.uncertain)
        self.assertIn(old_sid, self.deletes())
        state = json.loads((Path(pooled.conn.workspace)
                            / "bridge-session.json").read_text())
        self.assertEqual(state["sessionId"], pooled.conn.sid)
        self.assertIsNone(state["candidate"])

    # 1. _replace_dead_locked success with a live candidate:
    # candidate must not be clobbered into candidate == main.
    def test_replace_dead_success_with_candidate(self):
        m1 = [{"role": "user", "content": "main history"}]
        r1 = self.call(m1)
        self.call([{"role": "user", "content": "side stream"}])
        pooled = next(iter(acp._POOL.values()))
        old_sid, candidate_sid = pooled.conn.sid, pooled.candidate_conn.sid
        pooled.inflight_hashes = ["0" * 64]  # stale, must clear
        pooled.inflight_roles = ["user"]
        m2 = m1 + [{"role": "assistant",
                    "content": r1.choices[0].message.content},
                   {"role": "user", "content": "next"}]
        self.client()._replace_dead_locked(
            pooled, next(iter(acp._POOL)),
            canonical_model="opencode/deepseek-v4.1-flash-free",
            messages=m2, incoming=acp._canonical_messages(m2),
            tools=TOOLS, tool_choice=None, timeout_seconds=10,
            effort=None)
        self.assertNotIn(pooled.conn.sid, (old_sid, candidate_sid))
        self.assertIsNone(pooled.candidate_conn)
        self.assertEqual(pooled.inflight_hashes, [])
        self.assertIn(old_sid, self.deletes())
        self.assertIn(candidate_sid, self.deletes())

    # 2. Pre-prompt configure failure: main delta.
    def test_preprompt_configure_failure_main_delta(self):
        m1 = [{"role": "user", "content": "main history"}]
        r1 = self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        main_sid = pooled.conn.sid
        m2 = m1 + [{"role": "assistant",
                    "content": r1.choices[0].message.content},
                   {"role": "user", "content": "next"}]
        real_request = pooled.conn.request
        def failing_configure(method, *args, **kwargs):
            if method == "session/set_config_option":
                raise RuntimeError("configure unconfirmed; no prompt sent")
            return real_request(method, *args, **kwargs)
        pooled.conn.request = failing_configure
        try:
            with self.assertRaises(RuntimeError):
                self.client().chat.completions.create(
                    model="opencode__nemotron-3.5-super-vl-free",
                    messages=m2, tools=TOOLS, timeout=10,
                    hermes_cache_scope_id="scope-1")
        finally:
            pooled.conn.request = real_request
        self.assertFalse(pooled.uncertain)
        self.assertEqual(pooled.inflight_hashes, [])
        self.assertEqual(len(self.prompts()), 1)  # nothing dispatched
        self.call(m2)  # retry deltas the same main session
        self.assertEqual(self.prompts()[-1]["session"], main_sid)
        self.assertIn("next", self.prompts()[-1]["text"])
        self.assertNotIn("main history", self.prompts()[-1]["text"])

    # 2. Pre-prompt configure failure: candidate seed keeps the
    # old candidate, deletes the empty new session.
    def test_preprompt_configure_failure_candidate_seed(self):
        self.call([{"role": "user", "content": "main history"}])
        self.call([{"role": "user", "content": "side one"}])
        pooled = next(iter(acp._POOL.values()))
        candidate_sid = pooled.candidate_conn.sid
        news_before = [r["session"] for r in self.records()
                       if r["event"] == "session/new"]
        with self.assertRaises(RuntimeError):
            self.client("unconfirmed-model").chat.completions.create(
                model="opencode__nemotron-3.5-super-vl-free",
                messages=[{"role": "user", "content": "side two"}],
                tools=TOOLS, timeout=10, hermes_cache_scope_id="scope-1")
        self.assertEqual(pooled.candidate_conn.sid, candidate_sid)
        self.assertFalse(pooled.candidate_uncertain)
        self.assertEqual(pooled.candidate_inflight_hashes, [])
        news = [r["session"] for r in self.records()
                if r["event"] == "session/new"]
        self.assertEqual(len(news), len(news_before) + 1)
        self.assertIn(news[-1], self.deletes())  # empty not orphaned

    # 2. Pre-prompt configure failure: candidate promote.
    def test_preprompt_configure_failure_candidate_promote(self):
        self.call([{"role": "user", "content": "before compress"}])
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after compress"}]
        rc = self.call(compacted)
        pooled = next(iter(acp._POOL.values()))
        main_sid, candidate_sid = pooled.conn.sid, pooled.candidate_conn.sid
        extended = compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"}]
        real_request = pooled.candidate_conn.request
        def failing_configure(method, *args, **kwargs):
            if method == "session/set_config_option":
                raise RuntimeError("configure unconfirmed; no prompt sent")
            return real_request(method, *args, **kwargs)
        pooled.candidate_conn.request = failing_configure
        try:
            with self.assertRaises(RuntimeError):
                self.client().chat.completions.create(
                    model="opencode__nemotron-3.5-super-vl-free",
                    messages=extended, tools=TOOLS, timeout=10,
                    hermes_cache_scope_id="scope-1")
        finally:
            pooled.candidate_conn.request = real_request
        self.assertEqual(pooled.conn.sid, main_sid)
        self.assertEqual(pooled.candidate_conn.sid, candidate_sid)
        self.assertFalse(pooled.candidate_uncertain)
        self.assertEqual(pooled.candidate_inflight_hashes, [])
        self.assertNotIn(main_sid, self.deletes())
        pooled.inflight_hashes = ["0" * 64]  # stale main in-flight
        pooled.inflight_roles = ["user"]
        self.call(extended)  # retry promotes, clears stale in-flight
        self.assertEqual(pooled.conn.sid, candidate_sid)
        self.assertEqual(pooled.inflight_hashes, [])
        self.assertIn(main_sid, self.deletes())

    # 2. Pre-prompt configure failure: main seed leaves no
    # binding and deletes the empty session; retry seeds cleanly.
    def test_preprompt_configure_failure_main_seed(self):
        with self.assertRaises(RuntimeError):
            self.call_scenario([{"role": "user", "content": "hi"}],
                               "unconfirmed-model")
        self.assertEqual(self.prompts(), [])
        news = [r["session"] for r in self.records()
                if r["event"] == "session/new"]
        self.assertEqual(len(news), 1)
        self.assertIn(news[0], self.deletes())
        states = list(Path(self.tmp.name).rglob("bridge-session.json"))
        self.assertEqual(states, [])
        self.call([{"role": "user", "content": "hi"}])
        self.assertEqual(len(self.prompts()), 1)
        self.assertNotEqual(self.prompts()[0]["session"], news[0])

    # 4. Steer while parked, no prior cancel: sent fallback.
    def test_steer_while_parked_main_no_prior_cancel(self):
        result = self.call_scenario(
            [{"role": "user", "content": "check"}], "companion-tool-once")
        call = result.choices[0].message.tool_calls[0]
        pooled = next(iter(acp._POOL.values()))
        main_sid = pooled.conn.sid
        self.assertIsNotNone(pooled.parked)
        result2 = self.call_scenario(
            [{"role": "user", "content": "check"},
             {"role": "assistant", "content": "", "tool_calls": [
                 {"id": call.id, "type": "function", "function": {
                     "name": "check_connection",
                     "arguments": '{"status": "ok"}'}}]},
             {"role": "tool", "tool_call_id": call.id,
              "content": "connected"},
             {"role": "user", "content": "steer instead"}],
            "companion-tool-once")
        prompts = self.prompts()
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[-1]["session"], main_sid)
        self.assertIn("connected", prompts[-1]["text"])
        self.assertIn("steer instead", prompts[-1]["text"])
        self.assertIsNone(pooled.candidate_conn)  # no candidate reseed

    # 4. Steer while candidate parked, no prior cancel.
    def test_steer_while_parked_candidate_no_prior_cancel(self):
        m1 = [{"role": "user", "content": "main history"}]
        r1 = self.call(m1)
        # Complete main, then divergent candidate parks on a tool.
        divergent = [{"role": "user", "content": "check side"}]
        result = self.call_scenario(divergent, "companion-tool-once")
        call = result.choices[0].message.tool_calls[0]
        pooled = next(iter(acp._POOL.values()))
        main_sid = pooled.conn.sid
        candidate_sid = pooled.candidate_conn.sid
        self.assertIsNotNone(pooled.candidate_parked)
        self.call_scenario(
            divergent + [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": call.id, "type": "function", "function": {
                        "name": "check_connection",
                        "arguments": '{"status": "ok"}'}}]},
                {"role": "tool", "tool_call_id": call.id,
                 "content": "connected"},
                {"role": "user", "content": "steer candidate"}],
            "companion-tool-once")
        prompts = self.prompts()
        self.assertEqual(prompts[-1]["session"], candidate_sid)
        self.assertIn("connected", prompts[-1]["text"])
        self.assertIn("steer candidate", prompts[-1]["text"])
        # Extension proof: candidate promoted, old main deleted.
        self.assertEqual(pooled.conn.sid, candidate_sid)
        self.assertIn(main_sid, self.deletes())

    # 5. Interrupted replacement candidate seed: old candidate is
    # pending-delete persisted at retention, never orphaned.
    def test_interrupted_candidate_seed_pending_deletes_old(self):
        self.call([{"role": "user", "content": "main history"}])
        self.call([{"role": "user", "content": "side one"}])
        pooled = next(iter(acp._POOL.values()))
        old_candidate_sid = pooled.candidate_conn.sid
        self.interrupt_call([{"role": "user", "content": "side two"}])
        pooled = next(iter(acp._POOL.values()))
        self.assertNotEqual(pooled.candidate_conn.sid, old_candidate_sid)
        self.assertIn(old_candidate_sid, pooled.pending_delete_sids)
        state = json.loads((Path(pooled.conn.workspace)
                            / "bridge-session.json").read_text())
        self.assertIn(old_candidate_sid, state["pendingDeleteSids"])
        self.assertEqual(state["candidate"]["sessionId"],
                         pooled.candidate_conn.sid)
        self.assertTrue(state["candidate"]["inflightHashes"])
        self.assertFalse(state["candidate"]["inflightObserved"])
        # No-output steer retry: full transcript on the SAME new
        # candidate, extension proof promotes it, and both the old
        # candidate and old main are deleted (never orphaned).
        main_sid = pooled.conn.sid
        new_candidate_sid = pooled.candidate_conn.sid
        self.call(self.redirect(
            [{"role": "user", "content": "side two"}]))
        self.assertEqual(pooled.conn.sid, new_candidate_sid)
        self.assertEqual(self.prompts()[-1]["session"],
                         new_candidate_sid)
        self.assertIn("side two", self.prompts()[-1]["text"])
        self.assertIn(old_candidate_sid, self.deletes())
        self.assertIn(main_sid, self.deletes())

    # 6. Steer recovery with _ensure_main_mode False replaces dead.
    def test_steer_recovery_ensure_false_replace_dead(self):
        m1 = [{"role": "user", "content": "main history"}]
        self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        old_sid = pooled.conn.sid
        pooled.uncertain = True
        incoming = acp._canonical_messages(m1)
        pooled.inflight_hashes = acp._message_hashes(incoming)
        pooled.inflight_roles = acp._message_roles(incoming)
        pooled.inflight_observed = True
        item = self.client()
        item._ensure_main_mode = lambda *a, **k: False
        result = item.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=self.redirect(m1), tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-1")
        self.assertIn("FAKE_ACP_OK", result.choices[0].message.content)
        self.assertNotEqual(pooled.conn.sid, old_sid)
        self.assertIsNone(pooled.candidate_conn)
        self.assertIn(old_sid, self.deletes())
        self.assertIn("main history", self.prompts()[-1]["text"])

    # 7. Exact-retry candidate: continue without promotion, then
    # a real extension promotes.
    def test_exact_candidate_retry_no_promotion(self):
        m1 = [{"role": "user", "content": "main history"}]
        self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        main_sid = pooled.conn.sid
        divergent = [{"role": "user", "content": "side stream"}]
        self.interrupt_call(divergent)
        pooled = next(iter(acp._POOL.values()))
        candidate_sid = pooled.candidate_conn.sid
        self.assertTrue(pooled.candidate_uncertain)
        self.call(divergent)  # exact retry, no extension proof
        self.assertEqual(pooled.conn.sid, main_sid)  # not promoted
        self.assertNotIn(main_sid, self.deletes())
        self.assertEqual(pooled.candidate_conn.sid, candidate_sid)
        self.assertFalse(pooled.candidate_uncertain)
        self.assertEqual(self.prompts()[-1]["session"], candidate_sid)
        self.assertIn("side stream", self.prompts()[-1]["text"])
        extended = divergent + [
            {"role": "assistant", "content": "FAKE_ACP_OK"},
            {"role": "user", "content": "continue"}]
        self.call(extended)  # extension proof promotes
        self.assertEqual(pooled.conn.sid, candidate_sid)
        self.assertIn(main_sid, self.deletes())

    # 7. _inflight_delta droppable-assistant shapes (unit).
    def test_inflight_delta_shapes(self):
        base = [{"role": "user", "content": "task"}]
        incoming = acp._canonical_messages(base)
        hashes, roles = (acp._message_hashes(incoming),
                         acp._message_roles(incoming))
        def recover(messages, **kwargs):
            return acp.OpenCodeBridgeClient._inflight_delta(
                messages, acp._canonical_messages(messages),
                hashes, roles, **kwargs)
        # Real redirect: hidden placeholder + scaffolded correction.
        delta, _, exact, full = recover(self.redirect(base))
        self.assertEqual([m["role"] for m in delta], ["user"])
        self.assertIn("redirected", delta[0]["api_content"])
        self.assertFalse(exact); self.assertFalse(full)
        # Visible partial + scaffolded correction: partial dropped.
        delta, _, _, _ = recover(base + [
            {"role": "assistant", "content": "partial answer"},
            {"role": "user", "content": "c",
             "api_content": "[System note: redirected] c"}])
        self.assertEqual([m["role"] for m in delta], ["user"])
        # Visible assistant + plain user: real row kept in delta.
        delta, _, _, _ = recover(base + [
            {"role": "assistant", "content": "complete answer"},
            {"role": "user", "content": "follow up"}])
        self.assertEqual([m["role"] for m in delta],
                         ["assistant", "user"])
        # Assistant tool calls + results: kept on in-flight path,
        # dropped only on parked fallback (batch already in session).
        tool_rows = base + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t1", "type": "function", "function": {
                    "name": "check_connection", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "ok"},
            {"role": "user", "content": "steer"}]
        delta, _, _, _ = recover(tool_rows)
        self.assertEqual([m["role"] for m in delta],
                         ["assistant", "tool", "user"])
        delta, _, _, _ = recover(tool_rows, parked_fallback=True)
        self.assertEqual([m["role"] for m in delta], ["tool", "user"])
        # No observed output: full transcript, same-session reseed.
        messages = self.redirect(base)
        delta, _, exact, full = recover(messages, observed=False)
        self.assertEqual(delta, messages)
        self.assertTrue(full); self.assertFalse(exact)
        # Exact retry, no output: full + exact-continue.
        delta, _, exact, full = recover(base, observed=False)
        self.assertEqual(delta, base)
        self.assertTrue(full); self.assertTrue(exact)
        # Exact retry, observed: Continue only.
        delta, _, exact, full = recover(base, observed=True)
        self.assertEqual(delta[0]["content"], "Continue.")
        self.assertTrue(exact); self.assertFalse(full)
