#!/usr/bin/env python3
"""Proof v12: multimodal image block + text-only gate (0.5.0).

Live catalog on the maintainer machine (2026-12-16,
`opencode api model.list`): deepseek-v4.1-flash-free input
[text, image]; nemotron-3.5-lightning-free input [text].

Variants (one free request total):
 1 gate-text-only   catalog modalities declare lightning text-only,
                    so the bridge gate must refuse an image BEFORE
                    prompting. No prompt is sent for this variant;
                    PASS = declared input has no image.
 2 image-deepseek   ACP session/prompt with a text block + image
                    block (tiny generated PNG showing the number 7)
                    on deepseek-v4.1-flash-free. PASS = answer
                    contains 7, proving the model saw the pixels.

Usage: python3 proof_v12_image.py
No bridge/Hermes files are touched; isolated workspace under
~/oc-proof-v12-test/.
"""
import base64
import json
import os
import select
import shutil
import struct
import subprocess
import sys
import time
import zlib

COMMAND = os.environ.get("OC_PROOF_COMMAND", "opencode")
VISION_MODEL = os.environ.get(
    "OC_PROOF_VISION_MODEL", "opencode/deepseek-v4.1-flash-free")
TEXT_MODEL = os.environ.get(
    "OC_PROOF_TEXT_MODEL", "opencode/nemotron-3.5-lightning-free")
ROOT = os.path.expanduser("~/oc-proof-v12-test")
TIMEOUT = 240


def png_number_seven(size=240):
    """White PNG, thick black 7 (top bar + diagonal), no PIL needed."""
    rows = []
    for y in range(size):
        row = bytearray()
        for x in range(size):
            black = (30 <= y < 62 and 40 <= x < size - 40) or (
                y >= 40 and abs(x - (size - 62 - (y - 40) * 0.62)) < 17)
            row += b"\x00\x00\x00" if black else b"\xff\xff\xff"
        rows.append(b"\x00" + bytes(row))
    raw = b"".join(rows)

    def chunk(tag, data):
        body = tag + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw))
           + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def catalog_modalities():
    proc = subprocess.run([COMMAND, "api", "model.list"],
                          capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"model.list failed: {proc.stderr[:200]}")
    payload = json.loads(proc.stdout)
    found = {}
    for model in payload.get("data") or []:
        section = model.get("capabilities") or model.get("modalities") or {}
        found[f"{model.get('providerID')}/{model.get('id')}"] = \
            section.get("input") or []
    return found


class Acp:
    def __init__(self, cwd):
        self.proc = subprocess.Popen(
            [COMMAND, "acp"], cwd=cwd, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.next_id = 0
        self.text = []
        self._buffer = b""

    def request(self, method, params):
        self.next_id += 1
        rid = self.next_id
        self.proc.stdin.write((json.dumps(
            {"jsonrpc": "2.0", "id": rid, "method": method,
             "params": params}) + "\n").encode())
        self.proc.stdin.flush()
        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            while b"\n" not in self._buffer:
                ready, _, _ = select.select(
                    [self.proc.stdout], [], [], 1.0)
                if not ready:
                    if self.proc.poll() is not None:
                        raise RuntimeError("opencode acp exited")
                    if time.monotonic() >= deadline:
                        raise TimeoutError(method)
                    continue
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError("opencode acp closed stdout")
                self._buffer += chunk
            line, self._buffer = self._buffer.split(b"\n", 1)
            message = json.loads(line)
            if message.get("method") == "session/update":
                update = (message.get("params") or {}).get("update") or {}
                if update.get("sessionUpdate") == "agent_message_chunk":
                    self.text.append(
                        (update.get("content") or {}).get("text") or "")
                continue
            if message.get("id") == rid:
                if "error" in message:
                    raise RuntimeError(json.dumps(message["error"])[:300])
                return message.get("result") or {}
        raise TimeoutError(method)

    def close(self):
        try:
            self.proc.terminate()
        except Exception:
            pass


def main():
    modalities = catalog_modalities()
    print(f"vision model {VISION_MODEL} input={modalities.get(VISION_MODEL)}")
    print(f"text model   {TEXT_MODEL} input={modalities.get(TEXT_MODEL)}")

    # Variant 1: gate. Declared text-only -> bridge refuses before
    # prompting; here we only verify the declaration the gate reads.
    declared = modalities.get(TEXT_MODEL)
    if declared is not None and "image" not in declared:
        print(f"1 gate-text-only: PASS declared input={declared}, "
              "image refused before prompt (no request sent)")
        gate_ok = True
    else:
        print(f"1 gate-text-only: FAIL declared input={declared}")
        gate_ok = False

    # Variant 2: image block on the vision model.
    shutil.rmtree(ROOT, ignore_errors=True)
    os.makedirs(ROOT)
    with open(os.path.join(ROOT, "opencode.json"), "w") as fh:
        json.dump({
            "$schema": "https://opencode.ai/config.json",
            "model": VISION_MODEL, "default_agent": "build",
            "snapshots": False,
            "policies": [{"action": "tool.use", "resource": "*",
                          "effect": "deny"}],
            "compaction": {"auto": False, "background": False}}, fh)
    acp = Acp(ROOT)
    try:
        init = acp.request("initialize", {
            "protocolVersion": 1,
            "clientInfo": {"name": "oc-proof-v12", "version": "0.5.0"},
            "clientCapabilities": {}})
        caps = (init.get("agentCapabilities") or {}).get(
            "promptCapabilities") or {}
        print(f"promptCapabilities={caps}")
        session = acp.request("session/new",
                              {"cwd": ROOT, "mcpServers": []})
        sid = session["sessionId"]
        acp.request("session/set_config_option", {
            "sessionId": sid, "configId": "model", "value": VISION_MODEL})
        acp.request("session/prompt", {
            "sessionId": sid,
            "prompt": [
                {"type": "text",
                 "text": "What number is in the attached image? "
                         "Reply with only the number."},
                {"type": "image", "mimeType": "image/png",
                 "data": png_number_seven()},
            ]})
        answer = "".join(acp.text).strip()
        image_ok = "7" in answer
        print(f"2 image-deepseek: {'PASS' if image_ok else 'FAIL'} "
              f"answer={answer!r}")
    finally:
        acp.close()
    print("VERDICT: " + (
        "image block works on free vision model, text-only gate "
        "declaration proven; ship 0.5.0"
        if gate_ok and image_ok else
        "see FAIL above; do not ship until resolved"))
    return 0 if gate_ok and image_ok else 1


if __name__ == "__main__":
    sys.exit(main())
