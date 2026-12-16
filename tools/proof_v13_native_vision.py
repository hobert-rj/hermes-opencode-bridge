"""Proof v13: native vision tool-result structured delivery (fake).

Parks a companion call over loopback HTTP, delivers a structured
{text + file data-URL} result like Hermes' vision_analyze native
envelope, asserts the executor payload carries the file part, and
checks the profile declares supports_vision_tool_messages so
Hermes' gate (_native_tool_result_images) can select the fast path
for vision-declared models. No OpenCode/Hermes inference needed.
Live check after update: screenshot + vision_analyze in Hermes
Desktop on a vision model; no aux session/new should appear.
"""
import importlib.util
import json
import sys
import threading
import types
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Stub Hermes providers package when running outside Hermes.
try:
    import providers  # noqa: F401
except ImportError:
    import types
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
    sys.modules["providers"] = providers
    sys.modules["providers.base"] = base
spec = importlib.util.spec_from_file_location(
    "_bridge_v13", ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)])
module = importlib.util.module_from_spec(spec)
sys.modules["_bridge_v13"] = module
spec.loader.exec_module(module)
companion = importlib.import_module("_bridge_v13.companion")

assert module.profile.supports_vision is True
assert module.profile.supports_vision_tool_messages is True
assert "payload.content" in companion.PLUGIN_TS
print("profile flags + plugin structured content: PASS")

server = companion.CompanionServer()
server.set_tools([{"type": "function", "function": {
    "name": "vision_analyze", "description": "analyze image",
    "parameters": {"type": "object", "properties": {}}}}],
    active_sid="ses-proof")
server.begin_prompt("ses-proof")
result = {}

def call():
    request = urllib.request.Request(
        server.url + "/call",
        data=json.dumps({"sessionID": "ses-proof", "callID": "c1",
                         "name": "branch_call",
                         "input": {"name": "vision_analyze",
                                   "arguments": {}}}).encode(),
        headers={"Authorization": "Bearer " + server.token,
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        result.update(json.loads(response.read()))

thread = threading.Thread(target=call)
thread.start()
batch = server.wait_batch(__import__("time").monotonic() + 10,
                          session_id="ses-proof")
assert batch and batch[0].name == "vision_analyze", batch
payload = {"output": "Image loaded into your context",
           "content": [
               {"type": "text", "text": "Image loaded into your context"},
               {"type": "file", "mime": "image/png",
                "uri": "data:image/png;base64,iVBORw0KGgo="}]}
delivered, unknown = server.deliver({"c1": payload},
                                    session_id="ses-proof")
thread.join(timeout=10)
server.close()
assert delivered == ["c1"] and not unknown
assert result["content"][-1]["type"] == "file"
assert result["content"][-1]["uri"].startswith("data:image/png;base64,")
print("fake companion structured delivery: PASS")
print("VERDICT: native vision tool-result lane wired; live Hermes "
      "screenshot check still required after update")
