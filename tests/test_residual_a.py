"""Residual-A regressions: pipe/inbox bounds, pool admission/lock fairness,
reap teardown locking, close finally-protection, sessionId filtering and
bounded pending-delete flush. Offline synthetic ACP only."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest

from support import ROOT, client as acp

TOOLS = [{"type": "function", "function": {
    "name": "check_connection", "parameters": {"type": "object"}}}]
MODEL = "opencode__deepseek-v4.1-flash-free"

# Generic synthetic server. Behaviour selected by argv[1] baked into code:
#  normal      - chunk text FAKE_ACP_OK, sessionId present on updates
#  wrong-sid   - prompt emits other-sid + own-sid + no-sid chunks
#  flood-idle  - after session/new, floods idle updates, then serves prompt
#  no-read     - handshake, then never reads stdin again
#  slow-prompt - first prompt sleeps 2s
#  slow-resume - session/resume sleeps 0.4s
SERVER = r'''
import json, sys, time
mode = sys.argv[1]
sid = "fake-sid-1"
def send(m):
    print(json.dumps(m), flush=True)
values = {"mode": "plan", "model": "opencode/deepseek-v4.1-flash-free", "effort": "default"}
def config():
    return [
        {"id": "mode", "category": "mode", "currentValue": values["mode"],
         "options": [{"value": "plan"}, {"value": "build"}]},
        {"id": "model", "category": "model",
         "currentValue": values["model"],
         "options": [{"value": "opencode/deepseek-v4.1-flash-free"}]},
        {"id": "effort", "category": "thought_level",
         "currentValue": values["effort"],
         "options": [{"value": v} for v in ("low", "high", "max", "default")]},
    ]
prompts = 0
for line in sys.stdin:
    req = json.loads(line)
    method, rid = req.get("method"), req.get("id")
    params = req.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": 1, "agentCapabilities": {}}
    elif method == "session/new":
        result = {"sessionId": sid, "configOptions": config()}
        send({"jsonrpc": "2.0", "id": rid, "result": result})
        if mode == "no-read":
            time.sleep(60)
        if mode == "idle-permission":
            time.sleep(0.4)
            send({"jsonrpc": "2.0", "id": "idle-perm",
                  "method": "session/request_permission",
                  "params": {"sessionId": sid}})
            reply = json.loads(sys.stdin.readline())
            assert reply["result"]["outcome"]["outcome"] == "cancelled"
        if mode == "flood-idle":
            time.sleep(0.4)
            for i in range(5000):
                send({"jsonrpc": "2.0", "method": "session/update",
                      "params": {"sessionId": sid, "update": {
                          "sessionUpdate": "agent_message_chunk",
                          "content": {"type": "text", "text": "STALE"}}}})
        continue
    elif method == "session/resume":
        if mode == "slow-resume":
            time.sleep(0.4)
        sid = params["sessionId"]
        result = {"configOptions": config()}
    elif method == "session/fork":
        result = {"sessionId": sid + "-fork", "configOptions": config()}
    elif method in ("session/close", "session/delete"):
        result = {}
    elif method == "session/set_config_option":
        values[params["configId"]] = params["value"]
        result = {"configOptions": config()}
    elif method == "session/prompt":
        prompts += 1
        if mode == "slow-prompt" and prompts == 1:
            time.sleep(2)
        psid = params.get("sessionId")
        if mode == "flood-active":
            for i in range(500):
                send({"jsonrpc": "2.0", "method": "session/update",
                      "params": {"sessionId": psid, "update": {
                          "sessionUpdate": "agent_message_chunk",
                          "content": {"type": "text",
                                      "text": "x" * 20000}}}})
        elif mode == "wrong-sid":
            for upd_sid, text in (("other-session", "WRONG"),
                                  (psid, "RIGHT"), (None, "LEGACY")):
                p = {"update": {"sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": text}}}
                if upd_sid is not None:
                    p["sessionId"] = upd_sid
                send({"jsonrpc": "2.0", "method": "session/update",
                      "params": p})
        else:
            send({"jsonrpc": "2.0", "method": "session/update",
                  "params": {"sessionId": psid, "update": {
                      "sessionUpdate": "agent_message_chunk",
                      "content": {"type": "text",
                                  "text": "FAKE_ACP_OK"}}}})
        result = {"stopReason": "end_turn"}
    else:
        result = {}
    send({"jsonrpc": "2.0", "id": rid, "result": result})
'''


class ResidualATests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._saved = {k: os.environ.get(k)
                       for k in ("XDG_DATA_HOME", "HERMES_HOME")}
        os.environ["XDG_DATA_HOME"] = str(Path(self.tmp.name) / "data")
        os.environ["HERMES_HOME"] = str(Path(self.tmp.name) / "profile")
        acp._POOL.clear()

    def tearDown(self):
        for pooled in list(acp._POOL.values()):
            for conn in (getattr(pooled, "conn", None),
                         getattr(pooled, "candidate_conn", None)):
                close = getattr(conn, "close", None)
                if close is not None:
                    try:
                        close(delete_session=False, remove_workspace=False)
                    except Exception:
                        pass
        acp._POOL.clear()
        # No registry may leak across calls: create locks,
        # reservations, admission tickets, teardown registrations.
        self.assertEqual(acp._CREATE_LOCKS, {})
        self.assertEqual(acp._POOL_RESERVATIONS, set())
        self.assertEqual(list(acp._POOL_ADMISSION), [])
        self.assertEqual(acp._POOL_TEARDOWN, {})
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        acp.drain_aux_pool()
        self.tmp.cleanup()

    def client(self, mode="normal"):
        code = (f"import sys; sys.argv=['srv',{mode!r}]; "
                f"exec({SERVER!r})")
        return acp.OpenCodeBridgeClient(
            command=sys.executable, args=["-c", code])

    def call(self, messages, scope="scope-1", mode="normal", timeout=10):
        return self.client(mode).chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, timeout=timeout,
            hermes_cache_scope_id=scope)

    # 1. Blocking send on a full pipe ignores timeout/cancel.
    def test_send_full_pipe_times_out(self):
        client = self.client("no-read")
        workspace = client._make_workspace("test|no-read")
        conn = acp._Connection(client, 5, workspace=workspace,
                               owned_workspace=False)
        outcome = {}

        def run():
            try:
                conn.request("session/prompt",
                             {"sessionId": conn.sid,
                              "prompt": [{"type": "text",
                                          "text": "x" * 2_000_000}]}, 1)
                outcome["result"] = "returned"
            except BaseException as exc:  # noqa: BLE001
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        started = time.monotonic()
        thread.start()
        thread.join(timeout=4)
        elapsed = time.monotonic() - started
        try:
            self.assertFalse(thread.is_alive(),
                             "send blocked past request timeout")
            self.assertLess(elapsed, 3.5)
            self.assertIsInstance(outcome.get("error"), TimeoutError)
            self.assertTrue(conn.dead)
        finally:
            conn.owner.stop(force=True)
            try:
                conn.proc.wait(timeout=5)
            except Exception:
                pass
            thread.join(timeout=5)
            conn.close(delete_session=False, remove_workspace=False)

    # 2. Idle inbox unbounded + stale updates contaminate next prompt.
    def test_idle_flood_bounded_and_not_stale(self):
        client = self.client("flood-idle")
        workspace = client._make_workspace("test|flood")
        conn = acp._Connection(client, 5, workspace=workspace,
                               owned_workspace=False)
        try:
            time.sleep(2.0)  # flood arrives while idle
            inbox = conn.inbox
            size = (inbox.qsize() if hasattr(inbox, "qsize")
                    else len(inbox))
            self.assertLessEqual(size, 1024,
                                 f"idle inbox grew to {size}")
            text, reasoning = [], []
            conn.request("session/prompt",
                         {"sessionId": conn.sid,
                          "prompt": [{"type": "text", "text": "hi"}]},
                         5, text_parts=text, reasoning_parts=reasoning)
            self.assertEqual("".join(text), "FAKE_ACP_OK")
        finally:
            conn.close(delete_session=False, remove_workspace=False)

    # 7. session/update for another sessionId must not enter the answer.
    def test_update_session_id_filtering(self):
        result = self.call([{"role": "user", "content": "hi"}],
                           mode="wrong-sid")
        content = result.choices[0].message.content
        self.assertNotIn("WRONG", content)
        self.assertIn("RIGHT", content)

    # 3. Reap teardown must not run under the global pool lock.
    def test_reap_teardown_not_under_pool_lock(self):
        self.call([{"role": "user", "content": "hi"}], scope="victim")
        pooled = next(iter(acp._POOL.values()))
        pooled.last_used -= acp._POOL_IDLE_SECONDS + 1
        seen = {}
        real_close = pooled.conn.close

        def slow_close(**kwargs):
            seen["pool_locked"] = acp._POOL_LOCK.locked()
            time.sleep(0.3)
            return real_close(**kwargs)

        pooled.conn.close = slow_close
        # A new-scope call triggers reap of the expired victim.
        self.call([{"role": "user", "content": "other"}], scope="other")
        self.assertEqual(seen.get("pool_locked"), False)

    # 4a. Pool admission: full of busy entries -> wait/timeout, no spawn.
    def test_pool_admission_bounded_when_all_busy(self):
        for index in range(acp._POOL_MAX):
            acp._POOL[("fake", index)] = types.SimpleNamespace(
                busy=True, claims=0, last_used=time.monotonic(),
                conn=types.SimpleNamespace(
                    dead=False, workspace="/nonexistent-fake",
                    close=lambda **kwargs: None),
                candidate_conn=None)
        started = time.monotonic()
        with self.assertRaises((TimeoutError, RuntimeError)):
            self.call([{"role": "user", "content": "hi"}],
                      scope="overflow", timeout=1)
        self.assertLess(time.monotonic() - started, 4)
        self.assertEqual(len(acp._POOL), acp._POOL_MAX)

    # 4b. Create locks must not leak per scope forever.
    def test_create_lock_not_leaked(self):
        self.call([{"role": "user", "content": "hi"}], scope="leak-check")
        key = (os.environ["HERMES_HOME"], "leak-check")
        self.assertNotIn(key, acp._CREATE_LOCKS)

    # 5a. close(): one teardown step raising must not skip the rest.
    def test_close_finally_protected_owner_stop_raises(self):
        client = self.client()
        conn = client._connect(5, "test|close-a")
        owner_closed = []
        real_owner_close = conn.owner.close
        conn.owner.stop = lambda force=False: (_ for _ in ()).throw(
            RuntimeError("stop failed"))
        conn.owner.close = lambda: (owner_closed.append(True),
                                    real_owner_close())[1]
        conn.close()
        self.assertTrue(owner_closed, "owner.close skipped after stop raised")
        self.assertTrue(conn.proc.stdin.closed)
        self.assertNotIn(conn, client._connections)
        self.assertFalse(Path(conn.workspace).exists())

    # 5b. close(): BaseException from delete request still tears down.
    def test_close_finally_protected_delete_interrupted(self):
        client = self.client()
        conn = client._connect(5, "test|close-b")

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt

        conn.request = interrupted
        with self.assertRaises(KeyboardInterrupt):
            conn.close()
        self.assertIsNotNone(conn.proc.poll(), "subprocess leaked")
        self.assertTrue(conn.proc.stdin.closed)
        self.assertNotIn(conn, client._connections)
        self.assertFalse(Path(conn.workspace).exists())

    # 6a. Pooled-lock wait honours timeout and releases its claim.
    def test_pooled_lock_wait_times_out(self):
        m1 = [{"role": "user", "content": "base"}]
        r1 = self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        pooled.lock.acquire()
        outcome = {}

        def run():
            try:
                outcome["result"] = self.call(
                    m1 + [{"role": "assistant",
                           "content": r1.choices[0].message.content},
                          {"role": "user", "content": "next"}],
                    timeout=1)
            except BaseException as exc:  # noqa: BLE001
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        started = time.monotonic()
        thread.start()
        thread.join(timeout=3)
        elapsed = time.monotonic() - started
        try:
            self.assertFalse(thread.is_alive(),
                             "pooled-lock wait ignored timeout")
            self.assertLess(elapsed, 2.5)
            self.assertIsInstance(outcome.get("error"), TimeoutError)
            self.assertEqual(pooled.claims, 0)
        finally:
            pooled.lock.release()
            thread.join(timeout=10)

    # 6b. Create-lock wait honours timeout (no stale turn after creator).
    def test_create_lock_wait_times_out(self):
        outcome = {}

        def creator():
            try:
                outcome["creator"] = self.call(
                    [{"role": "user", "content": "first"}],
                    scope="create-race", mode="slow-prompt", timeout=10)
            except BaseException as exc:  # noqa: BLE001
                outcome["creator_error"] = exc

        thread = threading.Thread(target=creator, daemon=True)
        thread.start()
        time.sleep(0.5)  # creator holds create lock, seed prompt sleeping
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.call([{"role": "user", "content": "second"}],
                      scope="create-race", mode="slow-prompt", timeout=0.5)
        self.assertLess(time.monotonic() - started, 1.5)
        thread.join(timeout=10)
        self.assertIn("creator", outcome)

    # 6c. Resume turn must not be overtaken by a later same-scope turn.
    def test_resume_turn_not_overtaken(self):
        # Deterministic deschedule: creator A is delayed between
        # releasing the create lock and acquiring pooled.lock; B,
        # arriving later, must still not overtake A's resume turn.
        real_init = acp._Pooled.__init__

        def patched_init(pooled_self, *args, **kwargs):
            real_init(pooled_self, *args, **kwargs)
            real_lock = pooled_self.lock
            state = {"delayed": False}

            class Proxy:
                def acquire(self, *a, **k):
                    if not state["delayed"]:
                        state["delayed"] = True
                        time.sleep(0.5)
                    return real_lock.acquire(*a, **k)

                def release(self):
                    return real_lock.release()

                def __enter__(self):
                    self.acquire()
                    return self

                def __exit__(self, *exc):
                    self.release()
                    return False

                def __getattr__(self, name):
                    return getattr(real_lock, name)

            pooled_self.lock = Proxy()

        acp._Pooled.__init__ = patched_init
        self.addCleanup(setattr, acp._Pooled, "__init__", real_init)
        for trial in range(2):
            scope = f"resume-race-{trial}"
            m1 = [{"role": "user", "content": "base"}]
            r1 = self.call(m1, scope=scope)
            # Simulate gateway restart: subprocess gone, binding on disk.
            for pooled in list(acp._POOL.values()):
                pooled.conn.close(delete_session=False,
                                  remove_workspace=False)
            acp._POOL.clear()
            m2 = m1 + [{"role": "assistant",
                        "content": r1.choices[0].message.content},
                       {"role": "user", "content": "turn-a"}]
            # Answer to turn-a will be FAKE_ACP_OK (synthetic server).
            m3 = m2 + [{"role": "assistant", "content": "FAKE_ACP_OK"},
                       {"role": "user", "content": "turn-b"}]
            errors = []

            def run_a():
                try:
                    self.call(m2, scope=scope, mode="slow-resume")
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            thread = threading.Thread(target=run_a, daemon=True)
            thread.start()
            time.sleep(0.15)  # A is resuming; B arrives second
            self.call(m3, scope=scope, mode="slow-resume")
            thread.join(timeout=10)
            self.assertEqual(errors, [])
            pooled = next(iter(acp._POOL.values()))
            self.assertIsNone(
                pooled.candidate_conn,
                "later turn overtook resume and seeded a candidate")
            self.assertEqual(pooled.candidate_hashes, [])
            for entry in list(acp._POOL.values()):
                entry.conn.close(delete_session=False,
                                 remove_workspace=False)
            acp._POOL.clear()

    # 8. Pending-delete flush is time/count bounded and retains rest.
    def test_flush_pending_deletes_bounded(self):
        client = acp.OpenCodeBridgeClient.__new__(
            acp.OpenCodeBridgeClient)
        calls = []

        def request(method, params, timeout):
            calls.append((method, params["sessionId"]))
            time.sleep(0.2)
            return {}

        stub = types.SimpleNamespace(sid="live", dead=False,
                                     request=request)
        pooled = types.SimpleNamespace(
            conn=stub,
            pending_delete_sids=[f"old-{i}" for i in range(20)])
        started = time.monotonic()
        client._flush_pending_deletes(pooled, 1)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 2.5, f"flush took {elapsed:.1f}s")
        self.assertTrue(pooled.pending_delete_sids,
                        "unattempted sids must stay pending")
        # Confirmed deletes cleared; unattempted and any
        # budget-exhausted attempt stay pending.
        self.assertNotIn("old-0", pooled.pending_delete_sids)
        self.assertNotIn("old-1", pooled.pending_delete_sids)
        self.assertGreaterEqual(len(pooled.pending_delete_sids), 12)

    def test_connect_delete_sids_bounded_and_retained(self):
        client = self.client()
        workspace = client._make_workspace("test|delete-bound")
        conn = acp._Connection(
            client, 5, workspace=workspace, owned_workspace=False,
            delete_sids=[f"expired-{i}" for i in range(20)])
        try:
            # Bounded per connect; the rest are retained for the
            # caller to pending-delete, never silently dropped.
            self.assertEqual(len(conn.undeleted_sids), 12)
        finally:
            conn.close(delete_session=False, remove_workspace=False)

    def test_flush_pending_deletes_rotates_failures(self):
        client = acp.OpenCodeBridgeClient.__new__(
            acp.OpenCodeBridgeClient)

        def request(method, params, timeout):
            if params["sessionId"] == "hang":
                time.sleep(0.6)
                raise RuntimeError("delete refused")
            return {}

        stub = types.SimpleNamespace(sid="live", dead=False,
                                     request=request)
        pooled = types.SimpleNamespace(
            conn=stub, pending_delete_sids=["hang", "good"])
        client._flush_pending_deletes(pooled, 1)
        # Bounded: "good" was not reached yet, and rotates ahead of the
        # attempted failure so it cannot starve behind "hang" forever.
        self.assertEqual(pooled.pending_delete_sids, ["good", "hang"])
        # Second flush must reach "good" even though "hang" still fails.
        client._flush_pending_deletes(pooled, 1)
        self.assertEqual(pooled.pending_delete_sids, ["hang"])

    # Guard: cancellation interrupts a blocked send promptly.
    def test_send_cancel_interrupts(self):
        client = self.client("no-read")
        workspace = client._make_workspace("test|send-cancel")
        conn = acp._Connection(client, 5, workspace=workspace,
                               owned_workspace=False)
        outcome = {}

        def run():
            try:
                conn.request("session/prompt",
                             {"sessionId": conn.sid,
                              "prompt": [{"type": "text",
                                          "text": "x" * 2_000_000}]}, 30)
            except BaseException as exc:  # noqa: BLE001
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        time.sleep(0.5)
        started = time.monotonic()
        client.cancel()
        thread.join(timeout=3)
        try:
            self.assertFalse(thread.is_alive())
            self.assertLess(time.monotonic() - started, 2.5)
            self.assertIsInstance(outcome.get("error"), RuntimeError)
        finally:
            conn.owner.stop(force=True)
            thread.join(timeout=5)
            conn.close(delete_session=False, remove_workspace=False)

    # Guard: active-prompt chunks are backpressured, never dropped.
    def test_active_flood_preserved(self):
        client = self.client("flood-active")
        workspace = client._make_workspace("test|flood-active")
        conn = acp._Connection(client, 5, workspace=workspace,
                               owned_workspace=False)
        try:
            text = []
            conn.request("session/prompt",
                         {"sessionId": conn.sid,
                          "prompt": [{"type": "text", "text": "hi"}]},
                         10, text_parts=text, reasoning_parts=[])
            self.assertEqual(sum(len(part) for part in text),
                             500 * 20000)
        finally:
            conn.close(delete_session=False, remove_workspace=False)

    # Guard: idle server request gets its refusal promptly, and the
    # next prompt is not poisoned by a stale queued request.
    def test_idle_permission_answered(self):
        client = self.client("idle-permission")
        workspace = client._make_workspace("test|idle-perm")
        conn = acp._Connection(client, 5, workspace=workspace,
                               owned_workspace=False)
        try:
            time.sleep(1.0)
            text = []
            conn.request("session/prompt",
                         {"sessionId": conn.sid,
                          "prompt": [{"type": "text", "text": "hi"}]},
                         5, text_parts=text, reasoning_parts=[])
            self.assertEqual("".join(text), "FAKE_ACP_OK")
        finally:
            conn.close(delete_session=False, remove_workspace=False)

    # Guard: cancellation interrupts a pooled-turn wait, claim freed.
    def test_pooled_lock_wait_cancelled(self):
        m1 = [{"role": "user", "content": "base"}]
        r1 = self.call(m1)
        pooled = next(iter(acp._POOL.values()))
        pooled.lock.acquire()
        waiter = self.client()
        outcome = {}

        def run():
            try:
                waiter.chat.completions.create(
                    model=MODEL,
                    messages=m1 + [{"role": "assistant",
                                    "content":
                                        r1.choices[0].message.content},
                                   {"role": "user", "content": "next"}],
                    tools=TOOLS, timeout=30,
                    hermes_cache_scope_id="scope-1")
            except BaseException as exc:  # noqa: BLE001
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        time.sleep(0.4)
        waiter.cancel()
        thread.join(timeout=3)
        try:
            self.assertFalse(thread.is_alive())
            self.assertIsInstance(outcome.get("error"), RuntimeError)
            self.assertEqual(pooled.claims, 0)
            self.assertFalse(pooled.conn.dead)
        finally:
            pooled.lock.release()
            thread.join(timeout=10)


if __name__ == "__main__":
    unittest.main()
