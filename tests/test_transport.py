"""Offline unit and real-stdio transport tests; no live inference or credentials."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from support import ROOT, client as acp, constants

TOOLS = [{"type": "function", "function": {"name": "check_connection", "parameters": {"type": "object"}}}]


def envelope(name="check_connection", arguments=None, call_id="test-call"):
    body = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments or {"status": "ok"})}}
    return acp.OPEN_TAG + json.dumps(body) + acp.CLOSE_TAG


def fake(scenario="normal"):
    return acp.OpenCodeBridgeClient(command=sys.executable, args=[str(ROOT / "tests/fake_acp.py"), scenario])


class ProtocolTests(unittest.TestCase):
    def test_tool_round_trip(self):
        calls, text = acp.parse_tool_calls(envelope(), TOOLS)
        self.assertEqual(text, "")
        self.assertEqual(calls[0].function.name, "check_connection")
        self.assertEqual(json.loads(calls[0].function.arguments), {"status": "ok"})

    def test_nested_json_and_tag_like_strings(self):
        arguments = {"nested": {"list": [1, {"text": "braces } { and quotes \""}]}}
        calls, _ = acp.parse_tool_calls(envelope(arguments=arguments), TOOLS)
        self.assertEqual(json.loads(calls[0].function.arguments), arguments)

    def test_windows_tool_paths_are_preserved_literally(self):
        arguments = {"path": r"C:\Users\Test User\café\letter.txt", "content": "雪\nnext line"}
        calls, _ = acp.parse_tool_calls(envelope(arguments=arguments), TOOLS)
        self.assertEqual(json.loads(calls[0].function.arguments), arguments)

    def test_non_tool_prose_is_untouched(self):
        self.assertEqual(acp.parse_tool_calls("ordinary answer", TOOLS), ([], "ordinary answer"))

    def test_closing_tag_inside_arguments_is_not_the_envelope_end(self):
        arguments = {"content": "literal </hermes_tool_call> inside a source file"}
        calls, _ = acp.parse_tool_calls(envelope(arguments=arguments), TOOLS)
        self.assertEqual(json.loads(calls[0].function.arguments), arguments)

    def test_bare_json_does_not_execute_tools(self):
        self.assertEqual(acp.parse_tool_calls('{"name":"check_connection"}', TOOLS)[0], [])

    def test_native_tool_tags_do_not_execute_remote_tools(self):
        self.assertEqual(acp.parse_tool_calls("<tool_call>{}</tool_call>", TOOLS)[0], [])

    def test_dsml_wrapped_tool_call_is_repaired(self):
        tools = TOOLS + [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}]
        sample = (
            "checking dirs\n"
            "<\uff5cDSML\uff5cinvoke name=\"terminal\">"
            "{\"id\": \"inspect_workspace_1\", \"type\": \"function\", \"function\": "
            "{\"name\": \"terminal\", \"arguments\": \"{\\\"command\\\":\\\"ls -la\\\"}\"}}"
            "</\uff5cDSML\uff5c parameter> </\uff5cDSML\uff5c invoke>")
        calls, text = acp.parse_tool_calls(sample, tools)
        self.assertEqual(calls[0].function.name, "terminal")
        self.assertEqual(json.loads(calls[0].function.arguments), {"command": "ls -la"})
        self.assertEqual(text, "checking dirs")

    def test_unescaped_arguments_quotes_exact_sample_repaired(self):
        tools = TOOLS + [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}]
        command = ("echo '=== NEW WORKSPACE ==='; ls -la /home/hobert/Projects/agents/shalto 2>&1; "
                   "echo; echo '=== OLD PROPOSAL DIR ==='; ls -la /home/hobert/shalto-proposal 2>&1; "
                   "echo; echo '=== PROFILE SKILLS ==='; ls -la /home/hobert/.hermes/profiles/shalto-assistant/ 2>&1")
        # Exact observed shape: arguments string with unescaped inner
        # JSON quotes, DSML closing junk instead of envelope close.
        sample = ('{"id": "inspect_workspace_1", "type": "function", "function": '
                  '{"name": "terminal", "arguments": "{"command":"' + command + '"}"}}'
                  "</\uff5cDSML\uff5c parameter> </\uff5cDSML\uff5c invoke>")
        calls, text = acp.parse_tool_calls(sample, tools)
        self.assertEqual(text, "")
        self.assertEqual(calls[0].id, "inspect_workspace_1")
        self.assertEqual(calls[0].function.name, "terminal")
        self.assertEqual(json.loads(calls[0].function.arguments), {"command": command})

    def test_unescaped_arguments_unadvertised_tool_rejected(self):
        sample = (acp.OPEN_TAG +
                  '{"id":"x","type":"function","function":{"name":"shell","arguments":"{"command":"ls"}"}}'
                  + acp.CLOSE_TAG)
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(sample, TOOLS)

    def test_unescaped_arguments_broken_inner_rejected(self):
        sample = (acp.OPEN_TAG +
                  '{"id":"x","type":"function","function":{"name":"check_connection","arguments":"{"status":}"}}'
                  + acp.CLOSE_TAG)
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(sample, TOOLS)

    def test_bare_unescaped_json_prose_does_not_dispatch(self):
        sample = ('{"id":"x","type":"function","function":'
                  '{"name":"check_connection","arguments":"{"status":"ok"}"}}')
        self.assertEqual(acp.parse_tool_calls(sample, TOOLS)[0], [])

    def test_envelope_with_dsml_closing_junk_is_repaired(self):
        body = {"id": "x1", "type": "function",
                "function": {"name": "check_connection", "arguments": {"status": "ok"}}}
        sample = acp.OPEN_TAG + json.dumps(body) + "</\uff5cDSML\uff5c parameter>"
        calls, _ = acp.parse_tool_calls(sample, TOOLS)
        self.assertEqual(json.loads(calls[0].function.arguments), {"status": "ok"})

    def test_dsml_unadvertised_tool_is_rejected(self):
        sample = ("<\uff5cDSML\uff5cinvoke>"
                  "{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"arguments\":\"{}\"}}"
                  "</\uff5cDSML\uff5c invoke>")
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(sample, TOOLS)

    def test_dsml_invalid_arguments_rejected(self):
        sample = ("<\uff5cDSML\uff5cinvoke>"
                  "{\"type\":\"function\",\"function\":{\"name\":\"check_connection\",\"arguments\":\"[1]\" }}"
                  "</\uff5cDSML\uff5c invoke>")
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(sample, TOOLS)

    def test_unadvertised_tool_is_rejected(self):
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(envelope(name="shell"), TOOLS)

    def test_no_tools_means_no_tool_execution(self):
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(envelope(), [])

    def test_incomplete_envelope_is_rejected(self):
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(acp.OPEN_TAG + "{}", TOOLS)

    def test_invalid_json_is_rejected(self):
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(acp.OPEN_TAG + "broken" + acp.CLOSE_TAG, TOOLS)

    def test_non_object_envelope_is_rejected(self):
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(acp.OPEN_TAG + "[]" + acp.CLOSE_TAG, TOOLS)

    def test_duplicate_tool_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(envelope() + envelope(), TOOLS)

    def test_tool_choice_none_is_respected(self):
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(envelope(), TOOLS, "none")

    def test_named_tool_choice_is_respected(self):
        with self.assertRaises(ValueError):
            acp.parse_tool_calls(envelope(), TOOLS, {"type": "function", "function": {"name": "different"}})

    def test_tool_record_serializes(self):
        call = acp.parse_tool_calls(envelope(), TOOLS)[0][0]
        self.assertEqual(json.loads(json.dumps(call.model_dump()))["function"]["name"], "check_connection")

    def test_history_keeps_tool_call_and_result_ids(self):
        prompt = acp.render_prompt([
            {"role": "assistant", "content": None, "tool_calls": [{"id": "history-id", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "history-id", "content": "real result"},
        ])
        self.assertIn("history-id", prompt)
        self.assertIn("real result", prompt)
        self.assertIn("[ASSISTANT TOOL CALLS]", prompt)
        self.assertIn("[TOOL RESULT id=history-id]", prompt)

    def test_seed_carries_protocol_once(self):
        prompt = acp.render_prompt([{"role": "user", "content": "c"}], TOOLS)
        self.assertEqual(prompt.count("REMOTE TOOL PROTOCOL"), 1)
        self.assertIn('[USER]\nc', prompt)
        self.assertIn('already happened', prompt)

    def test_delta_tool_turn_is_result_only(self):
        delta = acp.render_delta([{"role": "tool", "tool_call_id": "mem_workspace_1",
                                   "content": '{"success": true}'}])
        self.assertEqual(delta, '[TOOL RESULT id=mem_workspace_1]\n{"success": true}')

    def test_delta_user_turn_is_message_only(self):
        self.assertEqual(acp.render_delta([{"role": "user", "content": "c"}]),
                         'c')

    def test_image_attachments_render_digest_placeholder(self):
        rendered = acp.render_content(
            [{"type": "text", "text": "look"},
             {"type": "image_url",
              "image_url": {"url": "data:image/png;base64,TEST"}}])
        self.assertIn("look", rendered)
        self.assertIn("[image attached: image/png sha256:", rendered)
        self.assertNotIn("TEST", rendered)  # base64 never in text

    def test_plain_content_blocks_work(self):
        self.assertEqual(acp.render_content([{"type": "text", "text": "hello"}]), "hello")

    def test_grouped_options(self):
        self.assertEqual(acp.options({"options": [{"group": "free", "options": [{"value": "exact/model-id"}]}]}), ["exact/model-id"])

    def test_mode_identifier_does_not_require_category(self):
        option = {"id": "mode", "options": [{"value": "build"}]}
        self.assertEqual(acp.config_option({"configOptions": [option]}, "mode", "build"), option)

    def test_mode_category_accepts_other_identifier(self):
        option = {"id": "agent", "category": "mode", "options": [{"value": "build"}]}
        self.assertEqual(acp.config_option({"configOptions": [option]}, "mode", "build"), option)

    def test_missing_build_reports_offered_modes(self):
        with self.assertRaisesRegex(RuntimeError, "offered=.*plan"):
            acp.config_option({"configOptions": [{"id": "mode", "options": [{"value": "plan"}]}]}, "mode", "build")

    def test_nonfinite_or_zero_timeouts_are_rejected(self):
        for value in (0, -1, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                acp.effective_timeout(value)

    def test_timeout_object_is_supported(self):
        self.assertEqual(acp.effective_timeout(acp.Record(read=5, write=2)), 5)

    def test_child_environment_excludes_credentials_and_yolo(self):
        fixture = {"HOME": "/test-home", "PATH": "/test-path", "OPENAI_API_KEY": "NOT_A_REAL_TOKEN", "HERMES_YOLO_MODE": "1", "OPENCODE_CONFIG_CONTENT": "private test config"}
        with patch.dict(os.environ, fixture, clear=True):
            self.assertEqual(acp.child_environment(), {"HOME": "/test-home", "PATH": "/test-path"})

    def test_workspace_is_fixed_not_caller_selected(self):
        item = acp.OpenCodeBridgeClient(acp_cwd="/unrelated")
        self.assertEqual(item.workspace, str(constants.WORKSPACE))
        item.close()

    def test_paid_model_in_catalog_is_bridged(self):
        # General bridge: a paid model the CLI offers is selectable, in
        # encoded Hermes form, and decoded for OpenCode.
        item = fake()
        result = item.chat.completions.create(
            model="openai__paid-test-only",
            messages=[{"role": "user", "content": "hello"}], timeout=5)
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")
        item.close()

    def test_unparseable_model_fails_before_spawn(self):
        item = fake()
        with patch.object(item, "_session") as session, self.assertRaises(ValueError):
            item.chat.completions.create(model="no-provider-prefix", messages=[])
        session.assert_not_called()
        item.close()

    def test_model_id_encoding_round_trip(self):
        self.assertEqual(constants.encode_model_id("anthropic/claude-x"), "anthropic__claude-x")
        self.assertEqual(constants.decode_model_id("anthropic__claude-x"), "anthropic/claude-x")
        self.assertEqual(constants.decode_model_id("anthropic/claude-x"), "anthropic/claude-x")
        self.assertEqual(constants.decode_model_id("deepseek-v4.1-flash-free"),
                         "opencode/deepseek-v4.1-flash-free")
        self.assertEqual(constants.normalize_model_id("big-pickle"), "opencode__big-pickle")
        self.assertIsNone(constants.normalize_model_id("gpt-5"))
        self.assertNotIn("/", constants.DEFAULT_MODEL)

    def test_unknown_model_fails_against_live_catalog(self):
        # Runtime policy: an ID not in OpenCode's live catalog is refused
        # at selection time, before any prompt is sent — never a fallback.
        item = fake()
        with self.assertRaisesRegex(RuntimeError, "was not advertised"):
            item.chat.completions.create(
                model="invented-free",
                messages=[{"role": "user", "content": "hello"}])
        item.close()

    def test_live_discovery_reads_models_and_efforts(self):
        item = fake()
        models, efforts, labels = item.list_models_with_efforts()
        self.assertEqual(models, [constants.DEFAULT_MODEL, "opencode__nemotron-3.5-super-vl-free", "openai__paid-test-only"])
        self.assertEqual(efforts[constants.DEFAULT_MODEL],
                         ("low", "high", "max"))
        item.close()

    def test_transport_build_is_not_a_bootstrap_variable(self):
        with patch.object(constants, "BRIDGE_MODE", "old-custom-agent", create=True):
            self.assertEqual(acp.BRIDGE_MODE, "build")

    def test_workspace_native_tools_are_denied(self):
        config = json.loads((ROOT / "workspace/opencode.json").read_text())
        self.assertIn({"action": "tool.use", "resource": "*", "effect": "deny"}, config["policies"])
        # No permissions deny-all: it empties the model-facing tool snapshot,
        # which the free tier refuses as free-limit (proven live 2026-12-14).
        # Native execution stays blocked by policy + cancelled ACP permission
        # requests + refused file/terminal operations.
        self.assertNotIn("permissions", config)
        self.assertEqual(config["model"], "opencode/deepseek-v4.1-flash-free")
        self.assertFalse(config["snapshots"])
        self.assertEqual(config["compaction"], {"auto": False, "background": False})
        self.assertEqual(config["default_agent"], "build")
        self.assertNotIn("build", config.get("agents", {}))

    def test_no_private_hermes_imports(self):
        for path in ROOT.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith(("agent.", "hermes_cli.")), (path.name, node.module))


class StdioTests(unittest.TestCase):
    def use(self, scenario="normal"):
        item = fake(scenario)
        self.addCleanup(item.close)
        return item

    def complete(self, item, **kwargs):
        return item.chat.completions.create(model=constants.DEFAULT_MODEL,
                                           messages=[{"role": "user", "content": "synthetic offline test"}], timeout=5, **kwargs)

    def test_real_stdio_handshake_and_exact_model_selection(self):
        result = self.complete(self.use())
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")
        self.assertEqual(result.model, constants.DEFAULT_MODEL)
        self.assertEqual(result.usage.prompt_tokens, 14)

    def test_model_discovery_includes_paid_models_encoded(self):
        models = self.use().list_models(timeout_seconds=5)
        self.assertEqual(models, [constants.DEFAULT_MODEL, "opencode__nemotron-3.5-super-vl-free", "openai__paid-test-only"])
        self.assertTrue(all("/" not in m for m in models))

    def test_real_stdio_remote_tool_parsing(self):
        result = self.complete(self.use("tool"), tools=TOOLS)
        self.assertEqual(result.choices[0].finish_reason, "tool_calls")
        self.assertEqual(result.choices[0].message.tool_calls[0].function.name, "check_connection")

    def test_thought_chunks_stay_out_of_content(self):
        message = self.complete(self.use("thought")).choices[0].message
        self.assertEqual(message.content, "FAKE_ACP_OK")
        self.assertEqual(message.reasoning_content, "private planning")

    def test_planning_prose_around_tool_call_moves_to_reasoning(self):
        message = self.complete(self.use("thinking-tool"), tools=TOOLS).choices[0].message
        self.assertEqual(message.content, "")
        self.assertEqual(message.tool_calls[0].function.name, "check_connection")
        self.assertIn("I should check the workspace first", message.reasoning_content)

    def test_stream_shape_has_usage(self):
        result = list(self.complete(self.use(), stream=True))
        contents = [c.choices[0].delta.content for c in result
                    if c.choices[0].delta.content]
        self.assertEqual("".join(contents), "FAKE_ACP_OK")
        self.assertEqual(result[-1].choices[0].finish_reason, "stop")
        self.assertEqual(result[-1].usage.prompt_tokens, 14)

    def test_unconfirmed_model_never_sends_prompt(self):
        with self.assertRaisesRegex(RuntimeError, "did not confirm"):
            self.complete(self.use("unconfirmed-model"))

    def test_missing_build_fails_before_inference(self):
        with self.assertRaisesRegex(RuntimeError, "required mode"):
            self.complete(self.use("missing-build"))

    def test_native_requests_are_denied(self):
        self.assertEqual(self.complete(self.use("denied-requests")).choices[0].message.content, "FAKE_ACP_OK")

    def test_native_tool_attempt_does_not_abort_or_execute(self):
        # Native tool notification + permission request: permission is
        # cancelled (asserted in fake_acp), request continues to text.
        result = self.complete(self.use("native-tool"))
        self.assertEqual(result.choices[0].message.content, "FAKE_ACP_OK")

    def test_empty_response_is_not_success(self):
        with self.assertRaisesRegex(RuntimeError, "no assistant text"):
            self.complete(self.use("empty"))

    def test_early_process_exit_is_not_success(self):
        with self.assertRaises(RuntimeError):
            self.complete(self.use("exit"))

    def test_invalid_json_is_not_success(self):
        with self.assertRaises(RuntimeError):
            self.complete(self.use("invalid-json"))

    def test_vendor_error_is_surfaced_sanitized(self):
        with self.assertRaises(RuntimeError) as caught:
            self.complete(self.use("rpc-error"))
        text = str(caught.exception)
        self.assertIn("-32603", text)
        self.assertIn("Free usage limit reached", text)
        self.assertNotIn("TESTSECRET", text)
        self.assertNotIn("example.test", text)

    def test_timeout_reaps_owned_process(self):
        item = self.use("slow")
        with self.assertRaises(TimeoutError):
            item.chat.completions.create(model=constants.DEFAULT_MODEL, messages=[], timeout=0.5)
        self.assertEqual(item._processes, set())

    def test_cancel_before_start_does_not_spawn(self):
        item = self.use()
        item.cancel()
        with patch.object(subprocess, "Popen") as spawn, self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.complete(item)
        spawn.assert_not_called()

    def test_cancel_inflight_is_prompt_and_reaps_process(self):
        item, errors = self.use("slow"), []
        def run():
            try:
                self.complete(item)
            except Exception as exc:
                errors.append(exc)
        thread = threading.Thread(target=run)
        thread.start()
        deadline = time.monotonic() + 3
        while not item._processes and time.monotonic() < deadline:
            time.sleep(0.01)
        item.cancel()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors)
        self.assertEqual(item._processes, set())

    def test_normal_request_leaves_no_owned_process(self):
        item = self.use()
        self.complete(item)
        self.assertEqual(item._processes, set())
        self.assertTrue(item.is_closed)

    def test_cancel_racing_process_startup_reaps_the_late_child(self):
        item, errors = self.use(), []
        entered, release = threading.Event(), threading.Event()
        original = subprocess.Popen
        def delayed(*args, **kwargs):
            entered.set()
            release.wait(timeout=3)
            return original(*args, **kwargs)
        def run():
            try:
                self.complete(item)
            except Exception as exc:
                errors.append(exc)
        with patch.object(subprocess, "Popen", delayed):
            thread = threading.Thread(target=run)
            thread.start()
            self.assertTrue(entered.wait(timeout=3))
            item.cancel()
            release.set()
            thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors)
        self.assertEqual(item._processes, set())


if __name__ == "__main__":
    unittest.main()


class CatalogCacheTests(unittest.TestCase):
    def test_context_windows_from_cli_cache_shape(self):
        import base64, gzip, json, os, sqlite3, tempfile
        from catalog_cache import model_context_windows
        catalog = [{"info": {"id": "opencode"}, "models": [
            {"id": "x-free", "providerID": "opencode",
             "limit": {"context": 200000, "output": 32000}},
            {"id": "y", "providerID": "opencode",
             "limit": {"context": 1000000, "input": 800000, "output": 64000}},
            {"id": "z", "providerID": "opencode", "limit": {}},
        ]}]
        payload = json.dumps({"base": base64.b64encode(
            gzip.compress(json.dumps(catalog).encode())).decode()})
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "opencode.db")
            con = sqlite3.connect(db)
            con.execute("CREATE TABLE kv (key TEXT, value TEXT, time_created INT, time_updated INT)")
            con.execute("INSERT INTO kv VALUES ('models-dev:v7:catalog', ?, 0, 1)", (payload,))
            con.commit(); con.close()
            old = os.environ.get("HERMES_OPENCODE_DB")
            os.environ["HERMES_OPENCODE_DB"] = db
            try:
                self.assertEqual(model_context_windows(),
                                 {"opencode/x-free": 200000, "opencode/y": 800000})
            finally:
                if old is None:
                    del os.environ["HERMES_OPENCODE_DB"]
                else:
                    os.environ["HERMES_OPENCODE_DB"] = old


class ModelListApiTests(unittest.TestCase):
    def test_parse_model_list_shape(self):
        # Shape from OpenCode server OpenAPI Model.Info (GET /api/model,
        # operation model.list): limit.context/input/output, cost, etc.
        from catalog_cache import parse_model_list
        payload = {"location": {"directory": "/x"}, "data": [
            {"id": "deepseek-v4.1-flash-free", "providerID": "opencode",
             "limit": {"context": 200000, "output": 32000}},
            {"id": "big-pickle", "providerID": "opencode",
             "limit": {"context": 200000, "input": 160000, "output": 32000}},
            {"id": "broken", "providerID": "opencode", "limit": {}},
        ]}
        self.assertEqual(parse_model_list(payload), {
            "opencode/deepseek-v4.1-flash-free": 200000,
            "opencode/big-pickle": 160000})
        self.assertEqual(parse_model_list({"data": []}), {})
