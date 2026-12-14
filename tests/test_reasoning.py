"""Thinking/reasoning effort: Hermes level -> OpenCode ACP effort variant."""
import sys
import unittest
from pathlib import Path

from support import client, constants

FAKE = Path(__file__).with_name("fake_acp.py")


def make(scenario="effort"):
    return client.OpenCodeBridgeClient(command=sys.executable, args=[str(FAKE), scenario])


def ask(scenario="effort", **kwargs):
    bridge = make(scenario)
    try:
        return bridge.chat.completions.create(
            model=constants.DEFAULT_MODEL,
            messages=[{"role": "user", "content": "hello"}], **kwargs,
        ).choices[0].message.content
    finally:
        bridge.close()


class ClampTests(unittest.TestCase):
    offered = ["low", "high", "max", "default"]

    def test_exact_and_clamped(self):
        cases = {"low": "low", "medium": "low", "high": "high",
                 "xhigh": "max", "ultra": "max", "max": "max",
                 "none": "low", "minimal": "low"}
        for requested, expected in cases.items():
            with self.subTest(requested=requested):
                self.assertEqual(client.clamp_effort(requested, self.offered), expected)

    def test_unset_or_unknown_leaves_default(self):
        for requested in (None, "", "default", "bogus"):
            self.assertIsNone(client.clamp_effort(requested, self.offered))
        self.assertIsNone(client.clamp_effort("high", []))
        self.assertIsNone(client.clamp_effort("high", ["default"]))

    def test_literal_none_variant_wins(self):
        self.assertEqual(client.clamp_effort("none", ["none", "low", "high"]), "none")

    def test_requested_effort_shapes(self):
        self.assertEqual(client.requested_effort({"reasoning_effort": "High"}), "high")
        self.assertEqual(client.requested_effort(
            {"extra_body": {"reasoning": {"effort": "low"}}}), "low")
        self.assertEqual(client.requested_effort(
            {"extra_body": {"reasoning": {"enabled": False}}}), "none")
        self.assertIsNone(client.requested_effort({}))


class EffortTransportTests(unittest.TestCase):
    def test_hermes_level_reaches_acp_effort(self):
        self.assertEqual(ask(reasoning_effort="high"), "FAKE_EFFORT:high")
        self.assertEqual(ask(reasoning_effort="xhigh"), "FAKE_EFFORT:max")
        self.assertEqual(ask(reasoning_effort="medium"), "FAKE_EFFORT:low")
        self.assertEqual(ask(extra_body={"reasoning": {"enabled": False}}),
                         "FAKE_EFFORT:low")

    def test_unset_keeps_opencode_default(self):
        self.assertEqual(ask(), "FAKE_EFFORT:default")

    def test_model_without_variants_still_answers(self):
        self.assertEqual(ask("no-effort", reasoning_effort="high"),
                         "FAKE_EFFORT:default")

    def test_unconfirmed_effort_sends_no_prompt(self):
        with self.assertRaisesRegex(RuntimeError, "did not confirm requested effort"):
            ask("unconfirmed-effort", reasoning_effort="high")


if __name__ == "__main__":
    unittest.main()
