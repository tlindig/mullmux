"""Unit tests for serialized backend switching."""

import threading
import unittest
from unittest import mock

from support import mullmux


class RecordingCondition(threading.Condition):
    def __init__(self):
        super().__init__()
        self.waiting = threading.Event()

    def wait(self, timeout=None):
        self.waiting.set()
        return super().wait(timeout)


class BackendSwitcherTest(unittest.TestCase):
    def setUp(self):
        self.switcher = mullmux.BackendSwitcher()
        self.calls = []
        self.router = mock.Mock()
        self.router.start.side_effect = lambda: self.calls.append("router.start")
        self.router.stop.side_effect = lambda: self.calls.append("router.stop")
        for name in (
            "strata_unload",
            "unload_ollama",
            "strata_start",
            "strata_load",
        ):
            patcher = mock.patch.object(
                mullmux,
                name,
                lambda *args, name=name: self.calls.append(
                    (name,) + args if args else name
                ),
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(mullmux, "ROUTER", self.router)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(
            mullmux.time, "sleep", lambda seconds: self.calls.append("sleep")
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(mullmux, "router_up", return_value=True)
        self.router_up = patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(
            mullmux, "strata_state", return_value={"status": "ok", "loaded": True}
        )
        self.strata_state = patcher.start()
        self.addCleanup(patcher.stop)

    def test_router_switch_order_and_release(self):
        with self.switcher.use("router"):
            self.assertEqual(self.switcher.current, "router")
            self.assertEqual(self.switcher.active["router"], 1)
        self.assertEqual(self.switcher.active["router"], 0)
        self.assertEqual(
            self.calls, ["strata_unload", "unload_ollama", "router.start"]
        )

    def test_same_backend_is_not_switched_again(self):
        with self.switcher.use("router"):
            pass
        self.calls.clear()
        with self.switcher.use("router"):
            self.assertEqual(self.switcher.active["router"], 1)
        self.assertEqual(self.calls, [])
        self.router_up.assert_called()

    def test_ollama_switch_stops_router_and_sleeps(self):
        with self.switcher.use("router"):
            pass
        self.calls.clear()
        with self.switcher.use("ollama"):
            self.assertEqual(self.switcher.current, "ollama")
        self.assertEqual(self.calls, ["strata_unload", "router.stop", "sleep"])

    def test_strata_switch_order_and_reuse(self):
        self.strata_state.return_value = {"status": "ok", "loaded": False}
        with self.switcher.use("strata"):
            self.assertEqual(self.switcher.current, "strata")
            self.assertEqual(
                self.calls,
                ["unload_ollama", "router.stop", "strata_start", "strata_load"],
            )
        self.calls.clear()
        self.strata_state.return_value = {"status": "ok", "loaded": True}
        with self.switcher.use("strata"):
            pass
        self.assertEqual(self.calls, [])

    def test_strata_model_switch_uses_model_id(self):
        self.strata_state.return_value = {
            "status": "ok",
            "loaded": True,
            "model": "alpha",
        }
        with self.switcher.use("strata", "beta"):
            self.assertEqual(self.switcher.current, "strata")
        self.assertEqual(
            self.calls,
            ["unload_ollama", "router.stop", ("strata_start", "beta"), "strata_load"],
        )
        self.calls.clear()
        self.strata_state.return_value = {
            "status": "ok",
            "loaded": True,
            "model": "beta",
        }
        with self.switcher.use("strata", "beta"):
            pass
        self.assertEqual(self.calls, [])

    def test_failed_switch_resets_state(self):
        self.router.start.side_effect = mullmux.BackendError("boom")
        with self.assertRaises(mullmux.BackendError):
            with self.switcher.use("router"):
                pass
        self.assertIsNone(self.switcher.current)
        self.assertFalse(self.switcher.switching)
        self.assertEqual(
            self.switcher.active, {"router": 0, "ollama": 0, "strata": 0}
        )
        self.calls.clear()
        self.router.start.side_effect = lambda: self.calls.append("router.start")
        with self.switcher.use("router"):
            self.assertEqual(self.switcher.current, "router")
        self.assertEqual(
            self.calls, ["strata_unload", "unload_ollama", "router.start"]
        )

    def test_waits_for_active_request_before_switching(self):
        condition = RecordingCondition()
        self.switcher.condition = condition
        acquired = []
        worker = None
        try:
            with self.switcher.use("router"):
                def other_request():
                    with self.switcher.use("ollama"):
                        acquired.append("ollama")

                worker = threading.Thread(target=other_request)
                worker.start()
                self.assertTrue(condition.waiting.wait(5.0))
                self.assertEqual(acquired, [])
        finally:
            if worker is not None:
                worker.join(timeout=5.0)
        self.assertFalse(worker.is_alive())
        self.assertEqual(acquired, ["ollama"])
        self.assertEqual(self.switcher.current, "ollama")
        self.assertEqual(
            self.switcher.active, {"router": 0, "ollama": 0, "strata": 0}
        )
