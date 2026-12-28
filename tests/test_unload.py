"""Unit tests for the unload command."""

import unittest
from unittest import mock

from support import mullmux


class UnloadAllTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        for name in ("strata_unload", "unload_ollama"):
            patcher = mock.patch.object(
                mullmux, name, lambda name=name: self.calls.append(name)
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        self.router = mock.Mock()
        self.router.stop.side_effect = lambda: self.calls.append("router.stop")
        patcher = mock.patch.object(mullmux, "ROUTER", self.router)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_unloads_loaded_strata_model(self):
        with mock.patch.object(mullmux, "strata_loaded", lambda: True), \
                mock.patch.object(mullmux, "vram_used_mib", lambda: 100):
            self.assertEqual(mullmux.unload_all(), 0)
        self.assertEqual(
            self.calls, ["strata_unload", "unload_ollama", "router.stop"]
        )

    def test_skips_strata_when_nothing_loaded(self):
        with mock.patch.object(mullmux, "strata_loaded", lambda: False), \
                mock.patch.object(mullmux, "vram_used_mib", lambda: 100):
            self.assertEqual(mullmux.unload_all(), 0)
        self.assertEqual(self.calls, ["unload_ollama", "router.stop"])

    def test_main_dispatches_unload(self):
        with mock.patch.object(mullmux, "unload_all", return_value=0) as unload:
            self.assertEqual(mullmux.main(["unload"]), 0)
        unload.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
