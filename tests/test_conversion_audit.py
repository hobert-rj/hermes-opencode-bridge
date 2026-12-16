import unittest
from support import client as acp

class ConversionAuditTests(unittest.TestCase):
    def test_usage_maps_cache_and_reasoning(self):
        usage = acp._usage_record({
            "inputTokens": 10, "outputTokens": 3, "totalTokens": 17,
            "thoughtTokens": 1, "cachedReadTokens": 4,
            "cachedWriteTokens": 0})
        self.assertEqual(usage.prompt_tokens, 14)
        # OpenCode output is visible-only; reasoning disjoint, so
        # completion = 3 + 1 and total = prompt + completion.
        self.assertEqual(usage.completion_tokens, 4)
        self.assertEqual(usage.total_tokens, 18)
        self.assertEqual(usage.prompt_tokens_details.cached_tokens, 4)
        self.assertEqual(usage.completion_tokens_details.reasoning_tokens, 1)
        self.assertFalse(hasattr(usage, "initial_prompt_tokens"))
        self.assertFalse(hasattr(usage, "initial_cached_tokens"))

    def test_structured_error_preserved(self):
        error = acp._AcpRpcError("session/prompt", -32603, "limited", {
            "errorName": "provider.free-limit", "status": 429,
            "retryAfterMs": 2500})
        self.assertEqual(error.status_code, 429)
        self.assertEqual(error.error_name, "provider.free-limit")
        self.assertEqual(error.retry_after_ms, 2500)
        self.assertEqual(error.body["error"]["code"], "provider.free-limit")
        # Hermes retry_utils reads body.error.retry_after (seconds).
        self.assertEqual(error.body["error"]["retry_after"], 2.5)

    def test_auth_required_and_bad_retry(self):
        error = acp._AcpRpcError("session/prompt", -32000,
                                 "provider authentication required", {})
        self.assertEqual(error.status_code, 401)
        self.assertEqual(error.error_name, "provider.auth")
        for bad in (True, float("inf"), float("nan"), -5):
            error = acp._AcpRpcError("session/prompt", -32603, "x",
                                     {"retryAfterMs": bad})
            self.assertIsNone(error.retry_after_ms)
            self.assertNotIn("retry_after", error.body["error"])

    def test_no_invented_semantic_caps(self):
        self.assertFalse(hasattr(acp, "MAX_MEDIA_B64_CHARS"))
        self.assertFalse(hasattr(acp, "MAX_FRAME"))
        from support import constants
        self.assertFalse(hasattr(constants, "MAX_EFFORT_PROBES"))
        self.assertFalse(hasattr(constants, "FALLBACK_CONTEXT_WINDOW"))

if __name__ == "__main__":
    unittest.main()
