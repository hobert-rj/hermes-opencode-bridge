"""Stale pooled sid: session not found on configure/prompt must
reseed in-turn, never surface as provider failure (Hermes fallback).
OpenCode shape: invalidParams data={sessionId}, detail
"Invalid params: session not found: <sid>" (cli/src/acp/error.ts)."""
import unittest

from support import client as acp
import test_session_reuse as _reuse

TOOLS = _reuse.TOOLS

DEEPSEEK = "opencode__deepseek-v4.1-flash-free"
NEMOTRON = "opencode__nemotron-3.5-super-vl-free"


class SessionGoneTests(unittest.TestCase):
    setUp = _reuse.SessionReuseTests.setUp
    tearDown = _reuse.SessionReuseTests.tearDown
    client = _reuse.SessionReuseTests.client
    records = _reuse.SessionReuseTests.records
    call = _reuse.SessionReuseTests.call

    def prompts(self):
        return [r for r in self.records() if r["event"] == "prompt"]

    def test_classifier_precision(self):
        gone = acp._AcpRpcError(
            "session/set_config_option", -32602,
            "Invalid params: session not found: ses_x",
            {"sessionId": "ses_x"})
        self.assertTrue(acp._session_gone(gone, "ses_x"))
        self.assertFalse(acp._session_gone(gone, "ses_other"))
        for detail, data in (
                ("Invalid params: model not found: opencode/iceman-free",
                 {"modelId": "opencode/iceman-free"}),
                ("Invalid params: effort not found: ultra",
                 {"effort": "ultra"}),
                ("Invalid params: mode not found: build",
                 {"mode": "build"})):
            err = acp._AcpRpcError("session/set_config_option", -32602,
                                   detail, data)
            self.assertFalse(acp._session_gone(err, "ses_x"), detail)

    def test_model_switch_configure_gone_reseeds_same_turn(self):
        # Incident shape: switch to iceman-class model on a pooled
        # session deleted under the live subprocess.
        m1 = [{"role": "user", "content": "first question"}]
        r1 = self.client("gone-configure-switch").chat.completions.create(
            model=DEEPSEEK, messages=m1, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-gone")
        m2 = m1 + [{"role": "assistant",
                    "content": r1.choices[0].message.content},
                   {"role": "user", "content": "second question"}]
        r2 = self.client("gone-configure-switch").chat.completions.create(
            model=NEMOTRON, messages=m2, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-gone")
        self.assertEqual(r2.choices[0].message.content, "FAKE_ACP_OK")
        prompts = self.prompts()
        self.assertEqual(len(prompts), 2)
        self.assertNotEqual(prompts[0]["session"], prompts[1]["session"])
        # Replacement seeded with full transcript, not delta only.
        self.assertIn("first question", prompts[1]["text"])
        self.assertIn("second question", prompts[1]["text"])
        pooled = next(iter(acp._POOL.values()))
        self.assertEqual(pooled.conn.sid, prompts[1]["session"])
        self.assertEqual(pooled.model,
                         "opencode/nemotron-3.5-super-vl-free")

    def test_prompt_gone_reseeds_same_turn(self):
        m1 = [{"role": "user", "content": "first question"}]
        r1 = self.client("gone-prompt-continue").chat.completions.create(
            model=DEEPSEEK, messages=m1, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-gone-prompt")
        m2 = m1 + [{"role": "assistant",
                    "content": r1.choices[0].message.content},
                   {"role": "user", "content": "continue"}]
        r2 = self.client("gone-prompt-continue").chat.completions.create(
            model=DEEPSEEK, messages=m2, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-gone-prompt")
        self.assertEqual(r2.choices[0].message.content, "FAKE_ACP_OK")
        prompts = self.prompts()
        # seed, failed delta (logged, not admitted), replacement seed
        self.assertEqual(len(prompts), 3)
        self.assertNotEqual(prompts[0]["session"], prompts[2]["session"])
        self.assertIn("first question", prompts[2]["text"])

    def test_candidate_gone_reseeds_candidate_main_intact(self):
        m1 = [{"role": "user", "content": "before compress"}]
        self.client("gone-prompt-continue").chat.completions.create(
            model=DEEPSEEK, messages=m1, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-gone-cand")
        compacted = [{"role": "user", "content": "SUMMARY"},
                     {"role": "user", "content": "after compress"}]
        rc = self.client("gone-prompt-continue").chat.completions.create(
            model=DEEPSEEK, messages=compacted, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-gone-cand")
        extended = compacted + [
            {"role": "assistant", "content": rc.choices[0].message.content},
            {"role": "user", "content": "continue"}]
        r2 = self.client("gone-prompt-continue").chat.completions.create(
            model=DEEPSEEK, messages=extended, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-gone-cand")
        self.assertEqual(r2.choices[0].message.content, "FAKE_ACP_OK")
        prompts = self.prompts()
        # main seed, candidate seed, failed candidate delta,
        # fresh candidate seed with full transcript
        self.assertEqual(len(prompts), 4)
        self.assertNotEqual(prompts[1]["session"], prompts[3]["session"])
        self.assertIn("SUMMARY", prompts[3]["text"])
        pooled = next(iter(acp._POOL.values()))
        self.assertEqual(pooled.conn.sid, prompts[0]["session"])

    def test_fork_prompt_gone_stateless_no_double(self):
        m1 = [{"role": "user", "content": "main turn"}]
        r1 = self.client("gone-fork-prompt").chat.completions.create(
            model=DEEPSEEK, messages=m1, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-gone-fork")
        review = m1 + [
            {"role": "assistant", "content": r1.choices[0].message.content},
            {"role": "user", "content":
             "Review the conversation above and consider saving to memory "
             "if appropriate."}]
        r2 = self.client("gone-fork-prompt").chat.completions.create(
            model=DEEPSEEK, messages=review, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-gone-fork")
        self.assertEqual(r2.choices[0].message.content, "FAKE_ACP_OK")

    def test_aux_warm_gone_resets_and_retries(self):
        for text in ("aux one", "aux two"):
            r = self.client("gone-configure-once").chat.completions.create(
                model=DEEPSEEK,
                messages=[{"role": "user", "content": text}],
                tools=None, timeout=10, reasoning_effort="high")
            self.assertEqual(r.choices[0].message.content, "FAKE_ACP_OK")
        self.assertEqual(len(self.prompts()), 2)

    def test_model_not_found_does_not_reseed(self):
        m1 = [{"role": "user", "content": "first question"}]
        r1 = self.client("model-not-found").chat.completions.create(
            model=DEEPSEEK, messages=m1, tools=TOOLS, timeout=10,
            hermes_cache_scope_id="scope-model-gone")
        m2 = m1 + [{"role": "assistant",
                    "content": r1.choices[0].message.content},
                   {"role": "user", "content": "second question"}]
        with self.assertRaises(RuntimeError) as ctx:
            self.client("model-not-found").chat.completions.create(
                model=NEMOTRON, messages=m2, tools=TOOLS, timeout=10,
                hermes_cache_scope_id="scope-model-gone")
        self.assertIn("model not found", str(ctx.exception))
        self.assertEqual(len(self.prompts()), 1)  # no reseed prompt


if __name__ == "__main__":
    unittest.main()
