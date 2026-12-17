"""Synthetic ACP server for offline tests. Never calls a model or reads user data."""
import io
import os
import queue
import uuid
import json
import subprocess
import sys
import threading
import time
import urllib.request

for stream in (sys.stdin, sys.stdout):
    if isinstance(stream, io.TextIOWrapper):
        stream.reconfigure(encoding="utf-8")

SCENARIO = sys.argv[1] if len(sys.argv) > 1 else "normal"
MODEL = "opencode/deepseek-v4.1-flash-free"
values = {"mode": "plan", "model": "openai/paid-test-only", "effort": "default"}
PROMPTS_SEEN = 0
child = None
if SCENARIO == "descendant":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)


SESSION_ID = "fake-" + uuid.uuid4().hex[:8]
LOG = os.environ.get("FAKE_ACP_LOG")
def log(record):
    if LOG:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

def send(message):
    print(json.dumps(message), flush=True)


# Single stdin reader for the whole process lifetime: every frame
# (main loop, slow-prompt cancel wait, server-request replies) is
# consumed from this queue.  A per-prompt reader thread stole
# subsequent frames from the main loop after a cancel, so the
# next prompt on the same subprocess was never seen.
_frames = queue.Queue()
def _stdin_reader():
    for line in sys.stdin:
        _frames.put(line)
    _frames.put(None)
threading.Thread(target=_stdin_reader, daemon=True).start()

_pending = []
def next_frame(timeout=None):
    if timeout is None and _pending:
        return _pending.pop(0)
    try:
        return _frames.get(timeout=timeout)
    except queue.Empty:
        return ""

def config():
    return [
        {"id": "mode", "category": "mode", "currentValue": values["mode"],
         "options": [{"value": "plan"}] + ([] if SCENARIO == "missing-build" else [{"value": "build"}])},
        {"id": "model", "category": "model", "currentValue": values["model"],
         "options": [{"value": MODEL}, {"value": "opencode/nemotron-3.5-super-vl-free"},
                     ] + ([{"value": "opencode/nemotron-3.5-lightning-free"}]
                          if SCENARIO == "media-gate" else []) + [
                     {"value": "openai/paid-test-only"}]},
    ] + ([] if SCENARIO == "no-effort" else [
        # Like OpenCode: effort variants belong to the model in force.
        {"id": "effort", "category": "thought_level", "currentValue": values["effort"],
         "options": [{"value": v} for v in (
             ("none", "minimal", "low", "medium", "high", "xhigh", "default")
             if "nemotron" in values["model"] else
             ("low", "high", "max", "default"))]},
    ])


def companion_call(call_id, name, arguments, session_id):
    endpoint = os.environ["HERMES_BRIDGE_COMPANION_URL"]
    token = os.environ["HERMES_BRIDGE_COMPANION_TOKEN"]
    request = urllib.request.Request(
        endpoint + "/call",
        data=json.dumps({"sessionID": session_id, "callID": call_id,
                         "name": name,
                         "input": arguments}).encode(),
        headers={"Authorization": "Bearer " + token,
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read())
        return json.dumps(payload) if payload.get("content") else payload["output"]

while True:
    line = next_frame()
    if line is None:
        break
    request = json.loads(line)
    method, rid = request.get("method"), request.get("id")
    if method == "initialize":
        if SCENARIO == "invalid-json":
            print("not-json", flush=True)
            continue
        result = {"protocolVersion": 1, "agentCapabilities": {}}
    elif method == "session/cancel":
        log({"event": "session/cancel", "session": request["params"].get("sessionId")})
        continue
    elif method == "session/new":
        SESSION_ID = "fake-" + uuid.uuid4().hex[:8]
        result = {"sessionId": SESSION_ID, "configOptions": config()}; log({"event": "session/new", "session": SESSION_ID, "cwd": request["params"].get("cwd")})
    elif method == "session/resume":
        if SCENARIO == "resume-transient":
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "database is locked"}})
            continue
        if SCENARIO == "resume-fail":
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "session not found"}})
            continue
        result = {"configOptions": config()}
        log({"event": "session/resume", "session": request["params"]["sessionId"],
             "cwd": request["params"].get("cwd")})
    elif method == "session/fork":
        if SCENARIO == "fork-error":
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "fork unavailable"}})
            continue
        result = {"sessionId": SESSION_ID + "-fork", "configOptions": config()}
        log({"event": "session/fork", "session": SESSION_ID + "-fork", "from": request["params"]["sessionId"]})
    elif method in ("session/close", "session/delete"):
        if SCENARIO == "delete-fail" and method == "session/delete":
            log({"event": "session/delete-failed", "session": request["params"]["sessionId"]})
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "delete refused"}})
            continue
        result = {}; log({"event": method, "session": request["params"]["sessionId"]})
    elif method == "session/set_config_option":
        params = request["params"]
        # Stale pooled sid: OpenCode require() error shape
        # (error.ts invalidParams data={sessionId}).
        _first_sid = None
        if SCENARIO == "gone-configure-switch" and LOG:
            try:
                for _line in open(LOG, encoding="utf-8"):
                    _rec = json.loads(_line)
                    if _rec.get("event") == "session/new":
                        _first_sid = _rec.get("session")
                        break
            except OSError:
                pass
        if SCENARIO == "gone-configure-switch" \
                and params["configId"] == "model" \
                and params["value"] != MODEL \
                and params["sessionId"] == _first_sid:
            send({"jsonrpc": "2.0", "id": rid, "error": {
                "code": -32602,
                "message": "Invalid params: session not found: " + params["sessionId"],
                "data": {"sessionId": params["sessionId"]}}})
            continue
        if SCENARIO == "model-not-found" \
                and params["configId"] == "model" \
                and params["value"] != MODEL:
            send({"jsonrpc": "2.0", "id": rid, "error": {
                "code": -32602,
                "message": "Invalid params: model not found: " + params["value"],
                "data": {"modelId": params["value"]}}})
            continue
        if SCENARIO == "gone-configure-once":
            globals()["CONFIGURES_SEEN"] = globals().get("CONFIGURES_SEEN", 0) + 1
            if CONFIGURES_SEEN == 4:  # 2nd aux call, first configure
                send({"jsonrpc": "2.0", "id": rid, "error": {
                    "code": -32602,
                    "message": "Invalid params: session not found: " + params["sessionId"],
                    "data": {"sessionId": params["sessionId"]}}})
                continue
        if not ((SCENARIO == "unconfirmed-model" and params["configId"] == "model")
                or (SCENARIO == "unconfirmed-effort" and params["configId"] == "effort")):
            values[params["configId"]] = params["value"]
        log({"event": "set_config", "session": params["sessionId"],
             "configId": params["configId"], "value": params["value"]})
        result = {"configOptions": config()}
    elif method == "session/prompt":
        PROMPTS_SEEN += 1
        log({"event": "prompt", "session": request["params"]["sessionId"],
             "chars": len(request["params"]["prompt"][0]["text"]),
             "text": request["params"]["prompt"][0]["text"],
             "blocks": [{"type": b.get("type"),
                         "mimeType": b.get("mimeType") or (b.get("resource") or {}).get("mimeType"),
                         "data_len": len(b.get("data") or (b.get("resource") or {}).get("blob") or ""),
                         "uri": b.get("uri")}
                        for b in request["params"]["prompt"][1:]]})
        if SCENARIO == "slow-output":
            # Observed output (thought + partial text), then block
            # like slow: steering recovery may delta only the
            # correction, admission was acked.
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": request["params"]["sessionId"], "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "working"}}}})
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": request["params"]["sessionId"], "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "partial answer"}}}})
            SCENARIO = "slow"
        if SCENARIO == "slow":
            # Block like a long prompt; consume frames from the
            # process-wide queue (logs session/cancel on every
            # platform; select on stdin is POSIX-only).  Frames
            # after the cancel stay queued for the main loop.
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                line = next_frame(timeout=0.1)
                if line == "":
                    continue
                if line is None:
                    sys.exit(0)
                frame = json.loads(line)
                if frame.get("method") == "session/cancel":
                    log({"event": "session/cancel",
                         "session": frame["params"].get("sessionId")})
                    break
                # Unexpected frame while slow: stash it for the
                # main loop (in order) and keep waiting for cancel;
                # never steal/drop a later prompt frame.
                _pending.append(line)
            continue
        if SCENARIO == "gone-prompt-continue" \
                and request["params"]["prompt"][0]["text"] == "continue":
            send({"jsonrpc": "2.0", "id": rid, "error": {
                "code": -32602,
                "message": "Invalid params: session not found: " + request["params"]["sessionId"],
                "data": {"sessionId": request["params"]["sessionId"]}}})
            continue
        if SCENARIO == "gone-fork-prompt" \
                and request["params"]["sessionId"].endswith("-fork"):
            send({"jsonrpc": "2.0", "id": rid, "error": {
                "code": -32602,
                "message": "Invalid params: session not found: " + request["params"]["sessionId"],
                "data": {"sessionId": request["params"]["sessionId"]}}})
            continue
        if SCENARIO == "exit":
            sys.exit(3)
        if SCENARIO == "fork-prompt-error" and request["params"]["sessionId"].endswith("-fork"):
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "provider error"}})
            continue
        if SCENARIO == "rpc-error":
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "Free usage limit reached (provider.free-limit, 429) token=sk-TESTSECRET123456789 https://example.test/x?key=abc"}})
            continue
        if SCENARIO == "native-tool":
            # Model tries a native tool: notification, then permission
            # request (must be cancelled, never approved), then it falls
            # back to normal text. Bridge must not abort.
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "title": "native read"}}})
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call_update", "status": "failed"}}})
            send({"jsonrpc": "2.0", "id": "server-perm", "method": "session/request_permission", "params": {}})
            reply = json.loads(next_frame())
            assert reply["result"]["outcome"]["outcome"] == "cancelled"
        if SCENARIO == "denied-requests":
            for index, operation in enumerate(("session/request_permission", "fs/read_text_file", "fs/write_text_file", "terminal/create")):
                send({"jsonrpc": "2.0", "id": "server-" + str(index), "method": operation, "params": {}})
                reply = json.loads(next_frame())
                if operation == "session/request_permission":
                    assert reply["result"]["outcome"]["outcome"] == "cancelled"
                else:
                    assert reply["error"]["code"] == -32601
        if (SCENARIO == "companion-tool" or (
                SCENARIO == "companion-tool-once" and PROMPTS_SEEN == 1)) \
                and 'Tool choice: "none"' not in request["params"]["prompt"][0]["text"]:
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "checking"}}}})
            if SCENARIO == "companion-tool-once":
                try:
                    output = companion_call(
                        "companion-call-1", "check_connection",
                        {"status": "ok"}, request["params"]["sessionId"])
                except Exception:
                    # Executor aborted (steer while parked): like
                    # OpenCode, the prompt ends and the session
                    # stays usable for the recovery prompt; the
                    # fake must not crash and take it with it.
                    output = "ABORTED"
            else:
                output = companion_call(
                    "companion-call-1", "check_connection",
                    {"status": "ok"}, request["params"]["sessionId"])
            text = "COMPANION_RESULT:" + output
        elif SCENARIO == "companion-terminal":
            output = companion_call(
                "terminal-call-1", "shell_exec",
                {"command": "echo hi"}, request["params"]["sessionId"])
            text = "TERMINAL_RESULT:" + output
        elif SCENARIO == "companion-compact":
            sid = request["params"]["sessionId"]
            found = companion_call("search-1", "branch_search",
                                   {"query": "delegate"}, sid)
            described = companion_call("describe-1", "branch_describe",
                                       {"name": "delegate_task"}, sid)
            try:
                companion_call("bad-1", "branch_call",
                               {"name": "delegate_task",
                                "arguments": {"goal": 123}}, sid)
                bad = "NOT_REJECTED"
            except Exception as exc:
                bad = "REJECTED"
            output = companion_call(
                "compact-call-1", "branch_call",
                {"name": "delegate_task",
                 "arguments": {"goal": "research"}}, sid)
            text = "COMPACT:" + bad + ":" + output
        elif SCENARIO == "companion-parallel":
            for cid in ("parallel-1", "parallel-2"):
                send({"jsonrpc": "2.0", "method": "session/update",
                      "params": {"sessionId": request["params"]["sessionId"],
                                 "update": {"sessionUpdate": "tool_call",
                                            "toolCallId": cid,
                                            "status": "pending"}}})
            outputs = {}
            def run_call(call_id, status):
                outputs[call_id] = companion_call(
                    call_id, "check_connection", {"status": status},
                    request["params"]["sessionId"])
            threads = [threading.Thread(target=run_call, args=(cid, st))
                       for cid, st in (("parallel-1", "one"),
                                       ("parallel-2", "two"))]
            for thread in threads: thread.start()
            for thread in threads: thread.join()
            text = "PARALLEL:" + outputs["parallel-1"] + "|" + outputs["parallel-2"]
        else:
            text = "FAKE_ACP_OK"
        if SCENARIO in ("effort", "no-effort", "unconfirmed-effort"):
            text = "FAKE_EFFORT:" + values["effort"]
        if SCENARIO == "descendant" and child is not None:
            text = "FAKE_CHILD_PID:" + str(child.pid)
        if SCENARIO == "unicode":
            text = "ACP café — 雪 👋"
            assert text in request["params"]["prompt"][0]["text"]
        if SCENARIO == "empty":
            text = ""
        if SCENARIO == "tool":
            text = '<hermes_tool_call>{"id":"fake-call","type":"function","function":{"name":"check_connection","arguments":"{\\"status\\":\\"ok\\"}"}}</hermes_tool_call>'
        if SCENARIO == "thought":
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "private planning"}}}})
        if SCENARIO == "stream-delay":
            # Thought, pause, content in two pieces: a buffered
            # consumer sees everything at once at the end; a live
            # stream consumer sees reasoning before content exists.
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "thinking live"}}}})
            time.sleep(0.6)
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "FAKE_"}}}})
            time.sleep(0.6)
            text = "ACP_OK"
        if SCENARIO == "thinking-tool":
            text = 'I should check the workspace first, then inspect files.\n<hermes_tool_call>{"id":"fake-call","type":"function","function":{"name":"check_connection","arguments":"{\\"status\\":\\"ok\\"}"}}</hermes_tool_call>'
        if text:
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}}})
        result = {"stopReason": "end_turn", "usage": {
            "inputTokens": 10, "outputTokens": 3, "totalTokens": 17,
            "thoughtTokens": 1, "cachedReadTokens": 4,
            "cachedWriteTokens": 0}}
    else:
        raise AssertionError("Unexpected synthetic request: " + str(method))
    send({"jsonrpc": "2.0", "id": rid, "result": result})
