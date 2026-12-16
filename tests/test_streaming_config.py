"""Streaming blockers: Hermes config that forces buffered rendering.

Regression: live thinking/response rendered only at final answer
while tool calls showed. Bridge declared supports_streaming and its
chunk generator is live, but Hermes decides stream vs buffered
before calling the client: model.streaming=false seeds
_disable_streaming and a legacy acp:// saved base_url hard-blocks in
_should_stream. The bridge must name those exact keys (log + setup
detail) instead of looking broken; it must not rewrite user config.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support import client as acp_client
import importlib
constants = importlib.import_module(acp_client.__package__ + ".constants")


class StreamingBlockerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        patcher = mock.patch.object(
            constants, "_profile_home_candidates",
            lambda environ: [self.home])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def write(self, text):
        (self.home / "config.yaml").write_text(text)

    def test_legacy_acp_and_model_streaming_false_named(self):
        self.write(
            "model:\n"
            "  provider: opencode-bridge\n"
            "  base_url: acp://opencode-bridge\n"
            "  streaming: false\n"
            "display:\n"
            "  streaming: true\n"
            "  show_reasoning: true\n")
        blockers = constants.streaming_blockers()
        self.assertEqual(len(blockers), 2)
        self.assertIn("model.base_url=acp://opencode-bridge", blockers[0])
        self.assertIn("process://opencode-bridge", blockers[0])
        self.assertIn("model.streaming=false", blockers[1])

    def test_display_gates_named(self):
        self.write(
            "model:\n"
            "  provider: opencode-bridge\n"
            "  base_url: process://opencode-bridge\n"
            "  streaming: true\n"
            "display:\n"
            "  streaming: false\n"
            "  show_reasoning: false\n")
        blockers = constants.streaming_blockers()
        self.assertEqual(len(blockers), 2)
        self.assertIn("display.streaming=false", blockers[0])
        self.assertIn("display.show_reasoning=false", blockers[1])

    def test_clean_config_no_blockers(self):
        self.write(
            "model:\n"
            "  provider: opencode-bridge\n"
            "  base_url: process://opencode-bridge\n"
            "  streaming: true\n"
            "display:\n"
            "  streaming: true\n"
            "  show_reasoning: true\n")
        self.assertEqual(constants.streaming_blockers(), ())

    def test_other_provider_acp_url_not_ours(self):
        self.write(
            "model:\n"
            "  provider: some-acp\n"
            "  base_url: acp://some-acp\n"
            "  streaming: true\n")
        self.assertEqual(constants.streaming_blockers(), ())

    def test_no_config_no_blockers(self):
        self.assertEqual(constants.streaming_blockers(), ())


if __name__ == "__main__":
    unittest.main()
