"""Residual root-cause regressions (area B): delete orphans, resume
transients, state durability, fork signature/tools/double-prompt,
prompt-failure duplicate, persist-before-delete, substring proof,
exact-retry candidate."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

from support import ROOT, client as acp

TOOLS = [{"type": "function", "function": {
    "name": "check_connection", "parameters": {"type": "object"}}}]
REVIEW = ("Review the conversation above and consider saving to "
          "memory if appropriate.")


class ResidualBTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = str(Path(self.tmp.name) / "fake.log")
        self._saved = {k: os.environ.get(k) for k in
                       ("FAKE_ACP_LOG", "XDG_DATA_HOME", "HERMES_HOME")}
        os.environ["FAKE_ACP_LOG"] = self.log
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
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tmp.cleanup()

    def client(self, scenario="normal"):
        code = (f"import os, runpy, sys; os.environ['FAKE_ACP_LOG']={self.log!r}; "
                f"sys.argv=['fake_acp.py',{scenario!r}]; "
                f"runpy.run_path({str(ROOT / 'tests/fake_acp.py')!r}, run_name='__main__')")
        return acp.OpenCodeBridgeClient(command=sys.executable,
                                        args=["-c", code])

    def records(self):
        if not Path(self.log).exists():
            return []
        return [json.loads(x) for x in Path(self.log).read_text().splitlines()]

    def prompts(self):
        return [r for r in self.records() if r["event"] == "prompt"]

    def deletes(self):
        return [r["session"] for r in self.records()
                if r["event"] == "session/delete"]

    def call(self, messages, scope="scope-1", tools=TOOLS,
             scenario="normal", **kwargs):
        return self.client(scenario).chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free", messages=messages,
            tools=tools, timeout=10, hermes_cache_scope_id=scope, **kwargs)

    def pooled(self):
        return next(iter(acp._POOL.values()))

    def kill_pool(self):
        for pooled in list(acp._POOL.values()):
            pooled.conn.close(delete_session=False, remove_workspace=False)
            if pooled.candidate_conn:
                pooled.candidate_conn.close(delete_session=False,
                                            remove_workspace=False)
        acp._POOL.clear()

    # 1a. Expired sibling: unconfirmed delete must keep the record.
    def test_expired_delete_failure_retains_dir_then_retries(self):
        self.call([{"role": "user", "content": "one"}], scope="scope-a")
        parent = Path(self.pooled().conn.workspace).parent
        expired = parent / "expiredscope0000"
        expired.mkdir()
        state = {"v": 2, "sessionId": "expired-sid",
                 "sentHashes": ["a" * 64], "sentRoles": ["user"],
                 "lastAnswer": "x", "pendingDeleteSids": ["expired-old"],
                 "candidate": None}
        state_path = expired / "bridge-session.json"
        state_path.write_text(json.dumps(state))
        old = time.time() - acp._STATE_TTL_SECONDS - 10
        os.utime(state_path, (old, old))
        self.call([{"role": "user", "content": "two"}], scope="scope-b",
                  scenario="delete-fail")
        self.assertTrue(expired.exists(),
                        "expired record destroyed despite failed delete")
        self.call([{"role": "user", "content": "three"}], scope="scope-c")
        self.assertFalse(expired.exists())
        self.assertIn("expired-sid", self.deletes())
        self.assertIn("expired-old", self.deletes())

    # 1b. Fork delete failure becomes a persisted pending delete.
    def test_fork_delete_failure_becomes_pending(self):
        m1 = [{"role": "user", "content": "main"}]
        # Pooled subprocess keeps the seed client's scenario.
        r1 = self.call(m1, scenario="delete-fail")
        review = m1 + [{"role": "assistant",
                        "content": r1.choices[0].message.content},
                       {"role": "user", "content": REVIEW}]
        self.call(review, scenario="delete-fail")
        pooled = self.pooled()
        fork_sid = self.prompts()[1]["session"]
        self.assertIn(fork_sid, pooled.pending_delete_sids)
        state = json.loads((Path(pooled.conn.workspace)
                            / "bridge-session.json").read_text())
        self.assertIn(fork_sid, state["pendingDeleteSids"])
        # Next main proof flushes it (healthy CLI after restart).
        self.kill_pool()
        self.call(m1 + [{"role": "assistant",
                         "content": r1.choices[0].message.content},
                        {"role": "user", "content": "next"}])
        self.assertIn(fork_sid, self.deletes())
        self.assertNotIn(fork_sid, self.pooled().pending_delete_sids)

    # 2. Transient resume error: binding preserved, no replacement seed.
    def test_resume_transient_preserves_binding_no_seed(self):
        m1 = [{"role": "user", "content": "main history"}]
        r1 = self.call(m1)
        main_sid = self.prompts()[0]["session"]
        state_path = Path(self.pooled().conn.workspace) / "bridge-session.json"
        before = state_path.read_text()
        self.kill_pool()
        m2 = m1 + [{"role": "assistant",
                    "content": r1.choices[0].message.content},
                   {"role": "user", "content": "next"}]
        with self.assertRaises(RuntimeError):
            self.call(m2, scenario="resume-transient")
        self.assertEqual(state_path.read_text(), before)
        self.assertEqual(len(self.prompts()), 1)  # no seed prompt
        self.assertNotIn(main_sid, self.deletes())
        # Retry with a healthy CLI resumes the same session, delta only.
        self.call(m2)
        self.assertEqual(self.prompts()[-1]["session"], main_sid)
        self.assertEqual(self.prompts()[-1]["text"], '{"role": "user", "content": "next"}')

    def test_candidate_resume_transient_preserves_candidate(self):
        self.call([{"role": "user", "content": "before"}])
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after"}]
        rc = self.call(compacted)
        cand_sid = self.prompts()[1]["session"]
        self.kill_pool()
        extended = compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"}]
        with self.assertRaises(RuntimeError):
            self.call(extended, scenario="resume-transient")
        self.assertEqual(len(self.prompts()), 2)  # no reseed
        self.assertNotIn(cand_sid, self.deletes())
        self.call(extended)
        self.assertEqual(self.prompts()[-1]["session"], cand_sid)
        self.assertEqual(self.prompts()[-1]["text"], '{"role": "user", "content": "continue"}')

    # 3. State write: fsync + visible failure (return + log).
    def test_write_state_fsync_and_failure_visible(self):
        self.call([{"role": "user", "content": "hi"}])
        pooled = self.pooled()
        with mock.patch.object(acp.os, "fsync") as fsync:
            self.assertTrue(acp._write_state(pooled))
            self.assertGreaterEqual(fsync.call_count, 1)
        with mock.patch.object(acp.os, "replace",
                               side_effect=OSError("disk full")):
            with self.assertLogs("opencode_bridge", level="WARNING"):
                self.assertFalse(acp._write_state(pooled))

    # 4. Quoted signature in a normal user turn is not a fork.
    def test_quoted_fork_signature_is_main_turn(self):
        self.assertFalse(acp._is_fork_request(
            [{"role": "user", "content": f'Why does Hermes say "{REVIEW}"?'}]))
        self.assertFalse(acp._is_fork_request(
            [{"role": "user", "content": f"> {REVIEW}"}]))
        self.assertTrue(acp._is_fork_request(
            [{"role": "user", "content": REVIEW}]))
        m1 = [{"role": "user", "content": "main"}]
        r1 = self.call(m1)
        self.call(m1 + [{"role": "assistant",
                         "content": r1.choices[0].message.content},
                        {"role": "user",
                         "content": f'Explain this prompt: "{REVIEW}"'}])
        self.assertEqual([r for r in self.records()
                          if r["event"] == "session/fork"], [])
        self.assertEqual(self.prompts()[0]["session"],
                         self.prompts()[1]["session"])  # delta on main

    # 5. Prompt dispatched then failed with NO observed output:
    # admission unacked, so exact retry re-sends the full
    # transcript on the SAME main session (visible duplication
    # beats silently losing the turn via a Continue delta-skip).
    def test_prompt_failure_retry_no_duplicate_delta(self):
        m1 = [{"role": "user", "content": "main"}]
        r1 = self.call(m1)
        pooled = self.pooled()
        main_sid = pooled.conn.sid
        real_request = pooled.conn.request
        def failing(method, params, timeout, **kwargs):
            if method == "session/prompt":
                raise RuntimeError("OpenCode ACP session/prompt failed "
                                   "(code -32603): provider error")
            return real_request(method, params, timeout, **kwargs)
        pooled.conn.request = failing
        m2 = m1 + [{"role": "assistant",
                    "content": r1.choices[0].message.content},
                   {"role": "user", "content": "retry me"}]
        with self.assertRaises(RuntimeError):
            self.call(m2)
        pooled.conn.request = real_request
        state = json.loads((Path(pooled.conn.workspace)
                            / "bridge-session.json").read_text())
        self.assertTrue(state.get("uncertain"))
        self.assertFalse(state.get("inflightObserved"))
        # Hermes retry, same transcript: full re-prompt on the
        # SAME main session, never a candidate/new chat.
        self.call(m2)
        prompts = self.prompts()
        self.assertEqual(prompts[-1]["session"], main_sid)
        self.assertIn("retry me", prompts[-1]["text"])
        self.assertIn("main", prompts[-1]["text"])  # full transcript

    # 6a. Fork carries updated tools + per-call tool_choice.
    def test_fork_gets_updated_tools_and_tool_choice(self):
        m1 = [{"role": "user", "content": "main"}]
        r1 = self.call(m1)
        review_tools = [{"type": "function", "function": {
            "name": "memory", "parameters": {"type": "object"}}}]
        review = m1 + [{"role": "assistant",
                        "content": r1.choices[0].message.content},
                       {"role": "user", "content": REVIEW}]
        self.call(review, tools=review_tools, tool_choice="none")
        fork_text = self.prompts()[1]["text"]
        self.assertIn("memory", fork_text)
        self.assertIn("tool choice", fork_text.lower())
        self.assertIn('"none"', fork_text)

    # 6b. Fork prompt failure: no second (stateless) prompt.
    def test_fork_prompt_failure_no_double_prompt(self):
        m1 = [{"role": "user", "content": "main"}]
        r1 = self.call(m1, scenario="fork-prompt-error")
        review = m1 + [{"role": "assistant",
                        "content": r1.choices[0].message.content},
                       {"role": "user", "content": REVIEW}]
        with self.assertRaises(RuntimeError):
            self.call(review, scenario="fork-prompt-error")
        # Seed + fork attempt only; no stateless full resend.
        self.assertEqual(len(self.prompts()), 2)

    # 6c. Fork creation failure (no prompt yet): stateless fallback ok.
    def test_fork_creation_failure_stateless_fallback(self):
        m1 = [{"role": "user", "content": "main"}]
        r1 = self.call(m1, scenario="fork-error")
        review = m1 + [{"role": "assistant",
                        "content": r1.choices[0].message.content},
                       {"role": "user", "content": REVIEW}]
        result = self.call(review, scenario="fork-error")
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")
        self.assertEqual(len(self.prompts()), 2)  # seed + stateless

    # 7. Old main deleted only after new binding persisted.
    def test_promote_write_failure_keeps_old_main(self):
        self.call([{"role": "user", "content": "old history"}])
        old_sid = self.prompts()[0]["session"]
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after"}]
        rc = self.call(compacted)
        pooled = self.pooled()
        real_write = acp._write_state
        acp._write_state = lambda p: False
        try:
            self.call(compacted + [
                {"role": "assistant",
                 "content": rc.choices[0].message.content},
                {"role": "user", "content": "continue"}])
        finally:
            acp._write_state = real_write
        self.assertNotIn(old_sid, self.deletes())
        self.assertIn(old_sid, pooled.pending_delete_sids)
        # Next successful turn persists, then flushes the old main.
        nxt = compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "FAKE_ACP_OK"},
            {"role": "user", "content": "more"}]
        self.call(nxt)
        self.assertIn(old_sid, self.deletes())

    # 8. Substring is not continuity proof; prose+envelope is.
    def test_substring_answer_not_continuity_proof(self):
        messages = [{"role": "user", "content": "a"},
                    {"role": "assistant", "content": "OK, I deleted it"},
                    {"role": "user", "content": "b"}]
        delta, _ = acp.OpenCodeBridgeClient._delta_rest(
            messages, (1, False), "OK")
        self.assertIsNone(delta)
        envelope = ('checking\n<hermes_tool_call>{"id":"t1","type":'
                    '"function","function":{"name":"x","arguments":"{}"}}'
                    '</hermes_tool_call>')
        messages[1] = {"role": "assistant", "content": "checking",
                       "tool_calls": [{"id": "t1", "type": "function",
                                       "function": {"name": "x",
                                                    "arguments": "{}"}}]}
        delta, _ = acp.OpenCodeBridgeClient._delta_rest(
            messages, (1, False), envelope)
        self.assertEqual([m["content"] for m in delta], ["b"])

    # 9. Exact retry of candidate transcript reuses stored answer.
    def test_exact_retry_candidate_no_reseed(self):
        self.call([{"role": "user", "content": "old"}])
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after"}]
        rc = self.call(compacted)
        cand_sid = self.prompts()[1]["session"]
        retry = self.call(compacted)  # exact retry, answer was lost
        self.assertEqual(retry.choices[0].message.content,
                         rc.choices[0].message.content)
        self.assertEqual(len(self.prompts()), 2)  # no reseed prompt
        self.assertNotIn(cand_sid, self.deletes())
        # Extension still promotes the same candidate.
        self.call(compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"}])
        self.assertEqual(self.prompts()[-1]["session"], cand_sid)
        self.assertEqual(self.prompts()[-1]["text"], '{"role": "user", "content": "continue"}')


    def test_delete_unsupported_not_confirmed_not_found_is(self):
        import types
        client = acp.OpenCodeBridgeClient.__new__(acp.OpenCodeBridgeClient)
        stub = types.SimpleNamespace(sid="live", dead=False)
        stub.request = lambda m, params, t: (_ for _ in ()).throw(
            acp._AcpRpcError(m, -32601, "method not found"))
        # "method not found" detail must not read as session gone either:
        # delete unsupported -> unconfirmed, stays pending.
        self.assertFalse(client._delete_sid_on(stub, "old", 5))
        stub.request = lambda m, params, t: (_ for _ in ()).throw(
            acp._AcpRpcError(m, -32603, "session not found"))
        self.assertTrue(client._delete_sid_on(stub, "old", 5))


if __name__ == "__main__":
    unittest.main()
