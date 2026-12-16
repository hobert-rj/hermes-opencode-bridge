"""Final-review fixes: usage/effort/free/seed/schema/batch/media."""
import base64
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from support import ROOT, client as acp, constants

catalog = importlib.import_module(acp.__package__ + ".catalog_cache")
companion = importlib.import_module(acp.__package__ + ".companion")
PNG = base64.b64encode(b"\x89PNG-fake").decode()


def load_profile_module():
    providers = types.ModuleType("providers")
    base = types.ModuleType("providers.base")

    class ProviderProfile:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.model_capabilities = kwargs.get("model_capabilities") or {}

    base.ProviderProfile = ProviderProfile
    base.OMIT_TEMPERATURE = object()
    providers.base = base
    providers.register_provider = lambda profile: None
    saved = {k: sys.modules.get(k) for k in ("providers", "providers.base")}
    sys.modules["providers"] = providers
    sys.modules["providers.base"] = base
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_bridge_profile_final_test", ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["_bridge_profile_final_test"] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


class CatalogEffortFreeTests(unittest.TestCase):
    def test_empty_variants_unknown_not_no_reasoning(self):
        self.assertNotIn("reasoning_efforts",
                         catalog._metadata_of({"variants": []}))
        self.assertNotIn("reasoning_efforts",
                         catalog._metadata_of({"variants": {}}))
        # thinking toggle filtered; none kept.
        meta = catalog._metadata_of(
            {"variants": [{"id": "none"}, {"id": "thinking"},
                          {"id": "default"}]})
        self.assertEqual(meta["reasoning_efforts"], ("none",))
        self.assertNotIn("reasoning_efforts", catalog._metadata_of(
            {"variants": [{"id": "thinking"}]}))

    def test_merge_metadata_field_level(self):
        merged = catalog.merge_metadata(
            {"context_window": 200000, "reasoning_efforts": ("low",),
             "modalities": {"input": ["text", "image"],
                            "output": ["text"]},
             "cost": [{"input": 0}]},
            {"modalities": {"output": ["text", "image"]},
             "cost": [], "reasoning_efforts": ()})
        self.assertEqual(merged["context_window"], 200000)
        self.assertEqual(merged["reasoning_efforts"], ("low",))
        self.assertEqual(merged["modalities"]["input"],
                         ["text", "image"])
        self.assertEqual(merged["cost"], [{"input": 0}])

    def test_free_cost_based(self):
        free = "opencode__deepseek-v4.1-flash-free"
        self.assertTrue(constants.is_free_model(
            free, {"cost": [{"input": 0, "output": 0}]}))
        self.assertTrue(constants.is_free_model(
            "opencode__big-pickle", {"cost": {"input": 0}}))
        # Paid cost beats -free suffix.
        self.assertFalse(constants.is_free_model(
            free, {"cost": [{"input": 1.5}]}))
        # Empty cost = unknown, NOT free, no suffix fallthrough.
        self.assertFalse(constants.is_free_model(free, {"cost": []}))
        self.assertFalse(constants.is_free_model(free, {"cost": {}}))
        # No cost record: suffix fallback.
        self.assertTrue(constants.is_free_model(free, {}))
        self.assertTrue(constants.is_free_model(free, None))
        self.assertFalse(constants.is_free_model(
            "anthropic__claude-x", {"cost": [{"input": 0}]}))


class ClampThinkingTests(unittest.TestCase):
    def test_thinking_edges(self):
        self.assertIsNone(acp.clamp_effort("none", ["thinking"]))
        self.assertEqual(acp.clamp_effort("low", ["low", "thinking"]),
                         "low")
        self.assertEqual(
            acp.clamp_effort("medium", ["low", "thinking"]), "low")
        self.assertEqual(acp.clamp_effort("none", ["none", "thinking"]),
                         "none")
        # Toggle-only model: positive request maps to thinking.
        self.assertEqual(acp.clamp_effort("high", ["none", "thinking"]),
                         "thinking")
        self.assertIsNone(acp.clamp_effort("bogus", ["thinking"]))


class SchemaTests(unittest.TestCase):
    def test_slim_preserves_literals(self):
        schema = {"type": "object", "properties": {"x": {
            "type": "object",
            "default": {"a": {"examples": [1]}},
            "const": {"b": 1},
            "enum": [{"c": 2}, "plain"],
            "examples": [{"d": 3}]}}}
        slim = companion._slim_schema(schema)
        prop = slim["properties"]["x"]
        self.assertEqual(prop["default"], {"a": {"examples": [1]}})
        self.assertEqual(prop["const"], {"b": 1})
        self.assertEqual(prop["enum"], [{"c": 2}, "plain"])
        self.assertNotIn("examples", prop)

    def test_validate_bool_schema(self):
        self.assertIsNotNone(companion.validate_arguments({}, False))
        self.assertIsNone(companion.validate_arguments({}, True))
        # not:false always passes (False matches nothing);
        # not:true always fails.
        self.assertIsNone(companion.validate_arguments(
            1, {"not": False}))
        self.assertIsNotNone(companion.validate_arguments(
            1, {"not": True}))
        self.assertIsNotNone(companion.validate_arguments(
            {"x": 1}, {"type": "object",
                       "properties": {"x": False}}))


class BatchWaitTests(unittest.TestCase):
    def test_wait_batch_done_race_and_pending_prune(self):
        server = companion.CompanionServer()
        try:
            server.begin_prompt("ses-1")
            server.note_tool_update("ses-1", "call-9", "pending")
            self.assertIn("call-9", server._pending_tool_ids["ses-1"])
            done = threading.Event()
            done.set()
            started = time.monotonic()
            # Real (long) deadline, but prompt-done wins promptly.
            self.assertEqual(server.wait_batch(
                started + 30, session_id="ses-1", done=done), [])
            self.assertLess(time.monotonic() - started, 2)
            server.begin_prompt("ses-1")
            self.assertNotIn("ses-1", server._pending_tool_ids)
            server.note_tool_update("ses-1", "call-1", "pending")
            server.abort("x", session_id="ses-1")
            self.assertNotIn("ses-1", server._pending_tool_ids)
        finally:
            server.close()


class MediaFinalTests(unittest.TestCase):
    def _client(self, modalities):
        client = acp.OpenCodeBridgeClient.__new__(
            acp.OpenCodeBridgeClient)
        client._model_modalities = lambda *a, **k: modalities
        return client

    def test_mixed_tool_result_delivers_image_plus_placeholder(self):
        client = self._client({"opencode/m": {"input": ["text", "image"]}})
        payload = client._tool_result_payload([
            {"type": "text", "text": "shot"},
            {"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{PNG}"}},
            {"type": "video_url", "video_url": {
                "url": f"data:video/mp4;base64,{PNG}"}}],
            "opencode__m")
        self.assertIsInstance(payload, dict)
        kinds = [p["type"] for p in payload["content"]]
        self.assertIn("file", kinds)
        self.assertIn("[video attached:", payload["output"])

    def test_omitted_attachment_note(self):
        rendered = acp.render_content([
            {"type": "image_url", "image_url": {"url": ""}}])
        self.assertIn("content omitted", rendered)
        self.assertIn("neither data nor URI", rendered)

    def test_modalities_model_aware_asks_api(self):
        client = acp.OpenCodeBridgeClient.__new__(
            acp.OpenCodeBridgeClient)
        client.command, client.workspace = "opencode", "/tmp"
        client._modalities_cache = (
            {"opencode/other": {"input": ["text"]}}, time.monotonic())
        with mock.patch.object(
                acp, "cache_catalog",
                return_value=({}, {"opencode/other":
                                   {"input": ["text"]}})), \
             mock.patch.object(
                acp, "model_modalities",
                return_value={"opencode/m": {"input": ["text", "image"]}}
             ) as api:
            found = client._model_modalities("opencode__m", timeout=5)
        api.assert_called_once()
        self.assertEqual(found["opencode/m"]["input"],
                         ["text", "image"])
        self.assertIn("opencode/other", found)


class ProfileFinalTests(unittest.TestCase):
    def test_setup_efforts_never_none_supported_tristate(self):
        module = load_profile_module()
        profile = module.profile
        self.assertEqual(
            profile.setup_reasoning_efforts("opencode__no-such-free"),
            ())
        self.assertIsNone(profile.supported_reasoning_efforts(
            "opencode__no-such-free"))
        self.assertEqual(
            profile.setup_reasoning_efforts(
                "opencode__deepseek-v4.1-flash-free"),
            ("low", "high", "max"))

    def test_seed_settle_requires_routed_input(self):
        module = load_profile_module()
        calls = []
        module.cache_metadata = lambda: {
            "opencode/other-free": {
                "modalities": {"input": ["text", "image"]}}}

        def sources(command, cwd, timeout=20.0):
            calls.append(1)
            meta = {"opencode/deepseek-v4.1-flash-free": {
                "context_window": 1000, "model_family": "deepseek",
                "modalities": {"input": ["text", "image"],
                               "output": ["text"]}}}
            return meta, meta

        module.model_metadata_sources = sources
        caps = module.profile.model_capabilities.get(
            "opencode__deepseek-v4.1-flash-free", {})
        self.assertEqual(len(calls), 1)  # cache lacked routed model
        self.assertIs(caps.get("supports_vision"), True)
        self.assertEqual(caps.get("model_family"), "deepseek")

    def test_seed_cache_settles_and_preserves_api(self):
        module = load_profile_module()
        module._SEED.update(
            api_modalities={"opencode/x": {"input": ["text"]}},
            api_metadata={"opencode/x": {"cost": [{"input": 0}]}},
            command=module.opencode_command())
        module.cache_metadata = lambda: {
            "opencode/deepseek-v4.1-flash-free": {
                "modalities": {"input": ["text", "image"]}}}
        module.model_metadata_sources = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("api must not be called"))
        caps = module.profile.model_capabilities.get(
            "opencode__deepseek-v4.1-flash-free", {})
        self.assertIs(caps.get("supports_vision"), True)
        self.assertIn("opencode/x", module._SEED["api_modalities"])

    def test_classify_new_names_and_fallback(self):
        module = load_profile_module()
        classify = module._classify_api_error
        cases = {
            "provider.chatgpt-workspace-limit": "rate_limit",
            "provider.go-access": "billing",
            "provider.go-active": "rate_limit",
            "provider.no-route": "model_not_found",
            "provider.unknown": "server_error",
            "unknown": "server_error",
            "provider.invalid-output": "format_error",
            "provider.unsupported-operation": "format_error",
            "provider.content-filter": "content_policy_blocked",
        }
        for name, reason in cases.items():
            err = types.SimpleNamespace(error_name=name, status_code=None,
                                        retry_after_ms=None)
            verdict = classify(err)
            self.assertEqual(verdict["reason"], reason, name)
            self.assertTrue(verdict["should_fallback"], name)
        err = types.SimpleNamespace(error_name="", status_code=None,
                                    retry_after_ms=True, code=-32000)
        verdict = classify(err)
        self.assertEqual(verdict["reason"], "auth")
        self.assertNotIn("error_context", verdict)

    def test_invalidate_clears_reasoning_and_family(self):
        module = load_profile_module()
        caps = dict.get(module.profile.model_capabilities,
                        "opencode__deepseek-v4.1-flash-free")
        caps.update(supports_reasoning=True, model_family="x",
                    reasoning_efforts=["low"])
        module.profile.invalidate_catalog_cache()
        self.assertNotIn("supports_reasoning", caps)
        self.assertNotIn("model_family", caps)
        self.assertNotIn("reasoning_efforts", caps)


class StreamingHomeTests(unittest.TestCase):
    def test_platform_override_and_home_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "other"
            mine = Path(tmp) / "mine"
            other.mkdir(); mine.mkdir()
            (other / "config.yaml").write_text(
                "model:\n  provider: someone-else\n"
                "display:\n  streaming: false\n")
            (mine / "config.yaml").write_text(
                "model:\n  provider: opencode-bridge\n"
                "  base_url: process://opencode-bridge\n"
                "display:\n  streaming: true\n"
                "  platforms:\n    telegram:\n"
                "      streaming: false\n")
            with mock.patch.object(
                    constants, "_profile_home_candidates",
                    lambda environ: [other, mine]):
                blockers = constants.streaming_blockers()
            self.assertEqual(len(blockers), 1)
            self.assertIn("display.platforms.telegram.streaming",
                          blockers[0])


class MiscFinalTests(unittest.TestCase):
    def test_gone_regex_no_invalid_session(self):
        err = acp._AcpRpcError("session/resume", -32603,
                               "invalid session", {})
        self.assertFalse(acp._definitively_gone(err))
        err = acp._AcpRpcError("session/resume", -32603,
                               "session not found: x", {})
        self.assertTrue(acp._definitively_gone(err))

    def test_tool_choice_dict_non_dict_function_no_crash(self):
        self.assertIsNone(acp._forced_tool_name(
            {"function": ["x"]}))
        self.assertIsNone(acp._forced_tool_name({"function": 1}))
        self.assertEqual(acp._forced_tool_name(
            {"function": "read_file"}), "read_file")
        exposed = companion.exposed_tools(
            [{"type": "function", "function": {"name": "read_file"}}],
            {"function": ["x"]}, "full")
        self.assertEqual([t["name"] for t in exposed], ["read_file"])

    def test_probing_only_models_lacking_catalog_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = str(Path(tmp) / "fake.log")
            code = (f"import os, runpy, sys; "
                    f"os.environ['FAKE_ACP_LOG']={log!r}; "
                    f"sys.argv=['fake_acp.py','normal']; "
                    f"runpy.run_path({str(ROOT / 'tests/fake_acp.py')!r},"
                    f" run_name='__main__')")
            client = acp.OpenCodeBridgeClient(
                command=sys.executable, args=["-c", code])
            try:
                models, efforts, _ = client.list_models_with_efforts(
                    timeout_seconds=10,
                    known_efforts={
                        "opencode__deepseek-v4.1-flash-free":
                            ("low", "high")})
            finally:
                client.close()
            records = [json.loads(x) for x in
                       Path(log).read_text().splitlines()]
            probed = [r["value"] for r in records
                      if r["event"] == "set_config"
                      and r["configId"] == "model"]
            self.assertNotIn("opencode/deepseek-v4.1-flash-free",
                             probed)
            self.assertEqual(
                efforts["opencode__deepseek-v4.1-flash-free"],
                ("low", "high"))


if __name__ == "__main__":
    unittest.main()
