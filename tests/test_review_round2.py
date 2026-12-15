import json
import unittest

from support import client as acp

TOOLS = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}]


def env(body):
    return acp.OPEN_TAG + json.dumps(body) + acp.CLOSE_TAG


class ReviewRound2Tests(unittest.TestCase):
    def test_fenced_envelope_example_not_dispatched(self):
        text = "Example:\n```\n" + env({"id": "1", "type": "function",
               "function": {"name": "terminal", "arguments": {"command": "ls"}}}) + "\n```"
        calls, prose = acp.parse_tool_calls(text, TOOLS)
        self.assertEqual(calls, [])
        self.assertIn("Example", prose)

    def test_dsml_closing_only_dispatches_last_body_once(self):
        old = {"id": "old", "type": "function",
               "function": {"name": "terminal", "arguments": {"command": "OLD"}}}
        new = {"id": "new", "type": "function",
               "function": {"name": "terminal", "arguments": {"command": "NEW"}}}
        text = json.dumps(old) + " then " + json.dumps(new) + "</｜DSML｜parameter>"
        calls, _ = acp.parse_tool_calls(text, TOOLS)
        self.assertEqual([c.id for c in calls], ["new"])

    def test_arguments_trailing_garbage_rejected(self):
        text = env({"id": "1", "type": "function",
                    "function": {"name": "terminal",
                                 "arguments": '{"command":"ls"} GARBAGE'}})
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(text, TOOLS)

    def test_parameters_alias_not_silent_empty(self):
        text = env({"id": "1", "type": "function",
                    "function": {"name": "terminal", "parameters": {"command": "ls"}}})
        calls, _ = acp.parse_tool_calls(text, TOOLS)
        self.assertEqual(json.loads(calls[0].function.arguments), {"command": "ls"})

    def test_empty_delta_explicit(self):
        self.assertEqual(
            acp.render_delta([{"role": "tool", "tool_call_id": "x", "content": ""}]),
            '{"role": "tool", "content": "", "tool_call_id": "x"}')
        self.assertEqual(acp.render_delta([{"role": "user", "content": ""}]),
                         '{"role": "user", "content": ""}')

    def test_binding_scope_collisions(self):
        self.assertNotEqual(acp._binding_scope("session:foo", ""),
                            acp._binding_scope("", "foo"))
        self.assertEqual(acp._binding_scope("sub_x", ""), "")
        self.assertNotEqual(acp._binding_scope("sub_a|session:b", "c"),
                            acp._binding_scope("sub_a", "b|session:c"))

    def test_diag_hashes_short_roles_no_crash(self):
        detail = acp._mismatch_detail_hashes(
            ["a" * 64], [],
            acp._canonical_messages([{"role": "user", "content": "hi"}]))
        self.assertIn("index", detail)

    def test_canonical_non_dict_function_no_crash(self):
        out = acp._canonical_messages(
            [{"role": "assistant", "content": "",
              "tool_calls": [{"id": "1", "function": "terminal"}]}])
        self.assertEqual(len(out), 1)

    def test_tool_choice_responses_shape(self):
        text = env({"id": "1", "type": "function",
                    "function": {"name": "terminal", "arguments": {}}})
        calls, _ = acp.parse_tool_calls(
            text, TOOLS, tool_choice={"type": "function", "name": "terminal"})
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
