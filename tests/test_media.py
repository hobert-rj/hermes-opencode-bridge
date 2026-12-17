"""Dynamic modalities + multimodal attachment tests (0.5.0).

Catalog shapes mirror the maintainer machine's live
`opencode api model.list` output (2026-12-16): DeepSeek free
input text/image, Nemotron Lightning text-only, MiMo
text/image/audio/video, Muse Ember text/image/video/pdf.
"""
import base64
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

from support import ROOT, client as acp

catalog = importlib.import_module(acp.__package__ + ".catalog_cache")
companion = importlib.import_module(acp.__package__ + ".companion")

PNG_B64 = base64.b64encode(b"\x89PNG-fake-bytes").decode()
LIVE_PAYLOAD = {"data": [
    {"providerID": "opencode", "id": "deepseek-v4.1-flash-free",
     "capabilities": {"input": ["text", "image"], "output": ["text"]},
     "limit": {"context": 200000, "output": 32000}},
    {"providerID": "opencode", "id": "nemotron-3.5-lightning-free",
     "capabilities": {"input": ["text"], "output": ["text"]},
     "limit": {"context": 262144, "output": 262144}},
    {"providerID": "opencode", "id": "mimo-v2.6-flash-free",
     "capabilities": {"input": ["text", "image", "audio", "video"],
                      "output": ["text"]},
     "limit": {"context": 200000, "output": 32000}},
    {"providerID": "freemodel", "id": "claude-haiku-5.5",
     "modalities": {"input": ["text", "image/png"], "output": ["text"]},
     "limit": {"context": 1000000, "output": 32000}},
]}


def image_message(text="what number?"):
    return {"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url",
         "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}}]}


class CatalogModalitiesTests(unittest.TestCase):
    def test_parse_live_shapes(self):
        modalities = catalog.parse_model_modalities(LIVE_PAYLOAD)
        self.assertEqual(
            modalities["opencode/deepseek-v4.1-flash-free"]["input"],
            ["text", "image"])
        self.assertEqual(
            modalities["opencode/nemotron-3.5-lightning-free"]["input"],
            ["text"])
        # Cache-record `modalities` shape + MIME-detailed entries.
        self.assertEqual(
            modalities["freemodel/claude-haiku-5.5"]["input"],
            ["text", "image/png"])
        windows = catalog.parse_model_list(LIVE_PAYLOAD)
        self.assertEqual(windows["opencode/deepseek-v4.1-flash-free"],
                         200000)

    def test_modality_supported(self):
        self.assertIs(catalog.modality_supported(
            ["text", "image"], "image", "image/png"), True)
        self.assertIs(catalog.modality_supported(
            ["text"], "image", "image/png"), False)
        self.assertIsNone(catalog.modality_supported(None, "image"))
        self.assertIsNone(catalog.modality_supported([], "image"))
        self.assertIs(catalog.modality_supported(
            ["image/png"], "image", "image/png"), True)
        self.assertIs(catalog.modality_supported(
            ["image/png"], "image", "image/gif"), False)
        self.assertIs(catalog.modality_supported(
            ["text", "pdf"], "pdf", "application/pdf"), True)
        self.assertIs(catalog.modality_supported(
            ["text", "application/pdf"], "pdf", "application/pdf"), True)


class MediaBlockTests(unittest.TestCase):
    def test_image_block_and_placeholder(self):
        blocks = acp.media_blocks([image_message()])
        self.assertEqual(blocks, [{"type": "image",
                                   "mimeType": "image/png",
                                   "data": PNG_B64}])
        rendered = acp.render_content(image_message()["content"])
        self.assertIn("[image attached: image/png sha256:", rendered)
        self.assertNotIn(PNG_B64, rendered)

    def test_pdf_video_audio_resource_blocks(self):
        messages = [{"role": "user", "content": [
            {"type": "file", "file": {
                "filename": "deck.pdf",
                "file_data": f"data:application/pdf;base64,{PNG_B64}"}},
            {"type": "video_url", "video_url": {
                "url": f"data:video/mp4;base64,{PNG_B64}"}},
            {"type": "input_audio", "input_audio": {
                "data": PNG_B64, "format": "wav"}},
        ]}]
        blocks = acp.media_blocks(messages)
        self.assertEqual([b["type"] for b in blocks],
                         ["resource", "resource", "resource"])
        self.assertEqual(
            [b["resource"]["mimeType"] for b in blocks],
            ["application/pdf", "video/mp4", "audio/wav"])
        items = acp.media_items(messages)
        self.assertEqual([i["modality"] for i in items],
                         ["pdf", "video", "audio"])

    def test_remote_image_is_resource_link(self):
        messages = [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": "https://example.test/x.png"}}]}]
        blocks = acp.media_blocks(messages)
        self.assertEqual(blocks[0]["type"], "resource_link")
        self.assertIn("remote link",
                      acp.render_content(messages[0]["content"]))

    def test_no_bridge_media_budget_forwards_all(self):
        big = base64.b64encode(b"x" * 300).decode()
        messages = [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{big}"}},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}},
        ]}]
        blocks = acp.media_blocks(messages)
        self.assertEqual([b["data"] for b in blocks], [big, PNG_B64])
        self.assertFalse(hasattr(acp, "MAX_MEDIA_B64_CHARS"))

    def test_unknown_part_type_raises(self):
        with self.assertRaises(ValueError):
            acp.render_content([{"type": "hologram", "data": "x"}])

    def test_canonical_hash_covers_bytes_not_base64_text(self):
        one = acp._canonical_messages([image_message()])
        other = acp._canonical_messages([{
            "role": "user", "content": [
                {"type": "text", "text": "what number?"},
                {"type": "image", "source": {
                    "media_type": "image/png", "data": PNG_B64}}]}])
        self.assertEqual(one, other)  # representation churn, same hash
        self.assertNotIn(PNG_B64, one[0])
        changed = acp._canonical_messages([{
            "role": "user", "content": [
                {"type": "text", "text": "what number?"},
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64,"
                           + base64.b64encode(b"other").decode()}}]}])
        self.assertNotEqual(one, changed)

    def test_no_bridge_frame_cap(self):
        self.assertFalse(hasattr(acp, "MAX_FRAME"))


class GateTests(unittest.TestCase):
    def client(self):
        client = acp.OpenCodeBridgeClient(
            command=sys.executable, args=["-c", "pass"])
        client._modalities_cache = (
            catalog.parse_model_modalities(LIVE_PAYLOAD), 1e18)
        # monotonic clock: far-future stamp stays fresh in tests
        import time
        client._modalities_cache = (
            catalog.parse_model_modalities(LIVE_PAYLOAD),
            time.monotonic())
        return client

    def test_known_unsupported_fails_before_prompt(self):
        client = self.client()
        with self.assertRaises(ValueError) as caught:
            client._gate_media(
                "opencode/nemotron-3.5-lightning-free",
                acp.media_items([image_message()]))
        self.assertIn("does not support image input",
                      str(caught.exception))
        self.assertTrue(caught.exception._bridge_pre_prompt)

    def test_supported_and_unknown_pass(self):
        client = self.client()
        client._gate_media("opencode/deepseek-v4.1-flash-free",
                           acp.media_items([image_message()]))
        client._gate_media("unknown/model",
                           acp.media_items([image_message()]))


class CompanionDescriptionTests(unittest.TestCase):
    def test_core_descriptions_full_not_truncated(self):
        description = (
            "Run a shell command. Foreground (default) returns when "
            "done. Health-check background servers separately; use "
            "background=true for servers that must keep running.")
        tools = [{"type": "function", "function": {
            "name": "terminal", "description": description,
            "parameters": {"type": "object", "properties": {
                "command": {"type": "string",
                            "description": "The command. Second "
                                           "sentence stays too."},
                "background": {"type": "boolean",
                               "description": "Only for commands that "
                                              "must keep running after "
                                              "this call returns."}},
                "required": ["command"]}}}]
        exposed = companion.exposed_tools(tools, catalog="compact")
        shell = next(t for t in exposed if t["wire_name"] == "shell_exec")
        self.assertEqual(shell["description"], description)
        self.assertEqual(
            shell["parameters"]["properties"]["background"]["description"],
            "Only for commands that must keep running after this "
            "call returns.")
        self.assertIn("Second sentence stays too.",
                      shell["parameters"]["properties"]["command"]
                      ["description"])


class EndToEndMediaTests(unittest.TestCase):
    """Fake ACP: image blocks reach session/prompt; delta does not
    re-send; text-only model gates with no prompt dispatched."""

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
        acp._POOL.clear()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        acp.drain_aux_pool()
        self.tmp.cleanup()

    def client(self, scenario="normal"):
        code = (f"import os, runpy, sys; "
                f"os.environ['FAKE_ACP_LOG']={self.log!r}; "
                f"sys.argv=['fake_acp.py',{scenario!r}]; "
                f"runpy.run_path({str(ROOT / 'tests/fake_acp.py')!r}, "
                f"run_name='__main__')")
        client = acp.OpenCodeBridgeClient(
            command=sys.executable, args=["-c", code], mode="acp")
        import time
        client._modalities_cache = (
            catalog.parse_model_modalities(LIVE_PAYLOAD),
            time.monotonic())
        return client

    def prompts(self):
        if not Path(self.log).exists():
            return []
        return [json.loads(line) for line in
                Path(self.log).read_text().splitlines()
                if '"prompt"' in line]

    def test_seed_sends_image_delta_does_not_resend(self):
        client = self.client()
        m1 = [image_message()]
        result = client.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free", messages=m1,
            timeout=10, hermes_cache_scope_id="media-scope")
        self.assertIn("FAKE_ACP_OK",
                      result.choices[0].message.content)
        prompts = self.prompts()
        self.assertEqual(len(prompts), 1)
        self.assertEqual(prompts[0]["blocks"][0]["type"], "image")
        self.assertEqual(prompts[0]["blocks"][0]["mimeType"],
                         "image/png")
        self.assertNotIn(PNG_B64, prompts[0]["text"])
        m2 = m1 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                   {"role": "user", "content": "thanks"}]
        client.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free", messages=m2,
            timeout=10, hermes_cache_scope_id="media-scope")
        prompts = self.prompts()
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1]["blocks"], [])  # delta: no resend

    def test_text_only_model_gates_no_prompt(self):
        client = self.client("media-gate")
        with self.assertRaises(ValueError):
            client.chat.completions.create(
                model="opencode__nemotron-3.5-lightning-free",
                messages=[image_message()], timeout=10,
                hermes_cache_scope_id="media-gate")
        self.assertEqual(self.prompts(), [])
        # Pre-prompt gate: no in-flight binding persisted for a
        # turn that was never dispatched; retry with a vision
        # model seeds cleanly instead of steer-recovering a
        # phantom turn.
        states = list(Path(self.tmp.name).rglob("bridge-session.json"))
        self.assertEqual(states, [])
        result = client.chat.completions.create(
            model="opencode__deepseek-v4.1-flash-free",
            messages=[image_message()], timeout=10,
            hermes_cache_scope_id="media-gate")
        self.assertIn("FAKE_ACP_OK", result.choices[0].message.content)
        self.assertEqual(len(self.prompts()), 1)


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
            "_bridge_profile_media_test", ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["_bridge_profile_media_test"] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


class ToolResultPayloadTests(unittest.TestCase):
    def _client(self, modalities):
        client = acp.OpenCodeFreeClient.__new__(acp.OpenCodeFreeClient)
        client._model_modalities = lambda *a, **k: modalities
        return client

    def test_image_structured_content_vision_model(self):
        client = self._client({"opencode/deepseek-v4.1-flash-free":
                               {"input": ["text", "image"]}})
        payload = client._tool_result_payload(
            [{"type": "text", "text": "Image loaded"},
             {"type": "image_url", "image_url": {
                 "url": f"data:image/png;base64,{PNG_B64}"}}],
            "opencode__deepseek-v4.1-flash-free")
        self.assertEqual(payload["content"][-1]["type"], "file")
        self.assertEqual(payload["content"][-1]["mime"], "image/png")
        self.assertTrue(payload["content"][-1]["uri"].startswith(
            "data:image/png;base64,"))

    def test_text_only_and_video_fall_back_to_text(self):
        client = self._client({"opencode/nemotron-3.5-lightning-free":
                               {"input": ["text"]},
                               "opencode/mimo-v2.6-flash-free":
                               {"input": ["text", "image", "video"]}})
        payload = client._tool_result_payload(
            [{"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{PNG_B64}"}}],
            "opencode__nemotron-3.5-lightning-free")
        self.assertIsInstance(payload, str)
        self.assertIn("[image attached:", payload)
        payload = client._tool_result_payload(
            [{"type": "video_url", "video_url": {
                "url": f"data:video/mp4;base64,{PNG_B64}"}}],
            "opencode__mimo-v2.6-flash-free")
        self.assertIsInstance(payload, str)

    def test_large_image_not_bridge_budgeted(self):
        client = self._client({})
        big = "A" * (20 * 1024 * 1024)
        payload = client._tool_result_payload(
            [{"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{big}"}}],
            "opencode__deepseek-v4.1-flash-free")
        self.assertIsInstance(payload, dict)
        self.assertIn(big, payload["content"][-1]["uri"])


class ProfileVisionTests(unittest.TestCase):
    def test_capability_declarations_no_dumb_false(self):
        module = load_profile_module()
        profile = module.profile
        # Provider-wide seams audited against Hermes ProviderProfile.
        self.assertTrue(profile.supports_vision)
        self.assertTrue(profile.supports_vision_tool_messages)
        self.assertTrue(profile.supports_streaming)
        self.assertTrue(profile.supports_model_listing)
        self.assertTrue(profile.forwards_max_tokens)
        self.assertFalse(profile.supports_health_check)
        self.assertFalse(profile.supports_prompt_cache_key)
        # Initial per-model: unknown omitted, never False/0/guessed.
        for caps in dict.values(profile.model_capabilities):
            self.assertNotIn("supports_vision", caps)
            self.assertNotIn("supports_tools", caps)
            self.assertNotIn("context_window", caps)
            for dead in ("reasoning_efforts", "max_output_tokens",
                         "input_modalities", "output_modalities"):
                self.assertNotIn(dead, caps)
        # Reasoning tri-state: snapshot probed, unknown None.
        self.assertEqual(
            profile.supported_reasoning_efforts(
                "opencode__deepseek-v4.1-flash-free"),
            ("low", "high", "max"))
        self.assertEqual(
            profile.supported_reasoning_efforts(
                "opencode__mimo-v2.6-flash-free"), ())
        self.assertIsNone(profile.supported_reasoning_efforts(
            "opencode__no-such-model-free"))
        # Unknown context: None, Hermes chain decides.
        module.cache_metadata = lambda: {}
        module.model_metadata_sources = lambda *a, **k: ({}, {})
        self.assertIsNone(profile.get_model_context_length(
            "opencode__no-such-model-free"))

    def test_native_tool_result_vision_declared(self):
        module = load_profile_module()
        self.assertTrue(module.profile.supports_vision)
        self.assertTrue(module.profile.supports_vision_tool_messages)
    def test_initial_capabilities_omit_vision_unknown(self):
        module = load_profile_module()
        for capabilities in module.profile.model_capabilities.values():
            self.assertNotIn("supports_vision", capabilities)

    def test_aux_vision_free_image_model_only(self):
        module = load_profile_module()
        profile = module.profile
        module._LIVE.update(
            models=["opencode__nemotron-3.5-lightning-free",
                    "opencode__deepseek-v4.1-flash-free",
                    "freemodel__claude-haiku-5.5"],
            modalities={
                "opencode__nemotron-3.5-lightning-free":
                    {"input": ["text"], "output": ["text"]},
                "opencode__deepseek-v4.1-flash-free":
                    {"input": ["text", "image"], "output": ["text"]},
                "freemodel__claude-haiku-5.5":
                    {"input": ["text", "image"], "output": ["text"]},
            })
        module._SEED.update(at=module.time.monotonic(),
                            command=module.opencode_command(),
                            source="api", api_attempted=True)
        self.assertEqual(profile.default_vision_model(),
                         "opencode__deepseek-v4.1-flash-free")
        self.assertEqual(profile.resolve_aux_model(vision=True),
                         "opencode__deepseek-v4.1-flash-free")
        # No known free image model -> "" (aggregator fallback),
        # never the paid/unknown one. Seed marked fresh-empty so
        # default_vision_model does not read the real catalog here.
        module._LIVE["modalities"] = {}
        module._SEED.update(at=module.time.monotonic(),
                            command=module.opencode_command(),
                            windows={}, modalities={}, api_modalities={}, metadata={}, api_metadata={},
                            source="api", api_attempted=True)
        self.assertIsNone(profile.default_vision_model())
        self.assertEqual(profile.resolve_aux_model(vision=True), "")

    def test_cold_capability_get_seeds_vision_before_routing(self):
        # Hermes image routing in a cold CLI process reads
        # profile.model_capabilities.get(encoded_model) with no
        # picker/fetch refresh first. That access must seed the
        # live declaration, or DeepSeek images detour to describe.
        module = load_profile_module()
        calls = []

        def fake_sources(command, cwd, timeout=20.0):
            calls.append(command)
            metadata = {
                "opencode/deepseek-v4.1-flash-free": {
                    "context_window": 200000, "max_output_tokens": 32000,
                    "supports_tools": True,
                    "modalities": {"input": ["text", "image"],
                                   "output": ["text"]}},
                "opencode/nemotron-3.5-lightning-free": {
                    "supports_tools": False,
                    "modalities": {"input": ["text"],
                                   "output": ["text"]}},
            }
            return metadata, metadata

        module.model_metadata_sources = fake_sources
        module.cache_metadata = lambda: {}
        profile = module.profile
        self.assertEqual(module._LIVE["models"], None)  # cold
        caps = profile.model_capabilities.get(
            "opencode__deepseek-v4.1-flash-free", {})
        self.assertIs(caps.get("supports_vision"), True)
        self.assertEqual(caps.get("context_window"), 200000)
        # Dead keys are not emitted into model_capabilities
        # (Hermes does not consume them there).
        self.assertNotIn("input_modalities", caps)
        self.assertNotIn("max_output_tokens", caps)
        self.assertIs(caps.get("supports_tools"), True)
        # Text-only declares False; canonical slash form resolves
        # to the same encoded declaration.
        caps = profile.model_capabilities.get(
            "opencode/nemotron-3.5-lightning-free", {})
        self.assertIs(caps.get("supports_vision"), False)
        # Unknown model: no declaration invented.
        caps = profile.model_capabilities.get(
            "opencode__no-such-model-free", {})
        self.assertNotIn("supports_vision", caps)
        # Aux vision also works cold, from the API list.
        self.assertEqual(profile.default_vision_model(),
                         "opencode__deepseek-v4.1-flash-free")
        # One catalog read per TTL, not per access.
        self.assertEqual(len(calls), 1)

    def test_cold_seed_cache_first_skips_hung_api(self):
        # Cache DB knows the model: seed must not wait on
        # `opencode api model.list` (hung/contended in gateway
        # environments -> 10s stall, unknown declaration, text
        # routing). API must not be called at all.
        module = load_profile_module()
        module.cache_metadata = lambda: {
            "opencode/deepseek-v4.1-flash-free": {
                "context_window": 200000,
                "modalities": {"input": ["text", "image"],
                               "output": ["text"]}}}

        def hung_sources(command, cwd, timeout=20.0):
            raise AssertionError("api must not be called")

        module.model_metadata_sources = hung_sources
        caps = module.profile.model_capabilities.get(
            "opencode__deepseek-v4.1-flash-free", {})
        self.assertIs(caps.get("supports_vision"), True)


if __name__ == "__main__":
    unittest.main()
