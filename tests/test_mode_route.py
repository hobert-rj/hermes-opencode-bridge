"""Mode config route: profile .env / config.yaml must reach bridge.

Regression: user appended HERMES_OPENCODE_BRIDGE_MODE=acp to
~/.hermes/profiles/shalto-assistant/.env, restarted gateway, bridge
still ran companion (332-byte companion workspace config).  A
multiplexed gateway does not put a served profile's .env into
os.environ, so the bridge reads the mode key from profile files
directly.  Diagnostics must state mode= so logs prove which ran.
"""
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support import client as acp_client
import importlib
constants = importlib.import_module(acp_client.__package__ + ".constants")


class ModeRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        patcher = mock.patch.object(
            constants, "_profile_home_candidates",
            lambda environ: [self.home])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(constants.MODE_ENV_VAR, None)

    def test_profile_env_reaches_bridge(self):
        (self.home / ".env").write_text(
            "SOME_SECRET=not-read\n"
            "HERMES_OPENCODE_BRIDGE_MODE=acp\n")
        self.assertEqual(constants.resolve_mode(), "acp")

    def test_profile_env_last_wins_and_quotes(self):
        (self.home / ".env").write_text(
            "HERMES_OPENCODE_BRIDGE_MODE=companion\n"
            "export HERMES_OPENCODE_BRIDGE_MODE='acp'\n")
        self.assertEqual(constants.resolve_mode(), "acp")

    def test_config_yaml_mode(self):
        (self.home / "config.yaml").write_text(
            "model:\n  provider: opencode-bridge\n"
            "providers:\n  opencode-bridge:\n    mode: acp\n"
            "  other:\n    mode: companion\n")
        self.assertEqual(constants.resolve_mode(), "acp")

    def test_process_env_beats_profile_files(self):
        (self.home / ".env").write_text(
            "HERMES_OPENCODE_BRIDGE_MODE=acp\n")
        os.environ[constants.MODE_ENV_VAR] = "companion"
        self.assertEqual(constants.resolve_mode(), "companion")

    def test_explicit_environ_skips_files(self):
        (self.home / ".env").write_text(
            "HERMES_OPENCODE_BRIDGE_MODE=acp\n")
        self.assertEqual(constants.resolve_mode(environ={}), "companion")

    def test_no_config_defaults_companion(self):
        self.assertEqual(constants.resolve_mode(), "companion")

    def test_diag_line_states_mode(self):
        with self.assertLogs("opencode_bridge", level="INFO") as logs:
            token = acp_client._DIAG_MODE.set("acp")
            try:
                acp_client._diag("pool-miss", "scope", "sess", 2, "sid")
            finally:
                acp_client._DIAG_MODE.reset(token)
        self.assertIn("path=pool-miss mode=acp", logs.output[0])


if __name__ == "__main__":
    unittest.main()
