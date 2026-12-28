"""Unit tests for HTTP handler validation without live backends."""

import contextlib
import json
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from support import make_model, mullmux


class FakeRegistry:
    def __init__(self, models):
        self.models = list(models)

    def refresh(self, force=False):
        return list(self.models)

    def get(self, model_id):
        for model in self.models:
            if model_id == model.id or model_id.endswith("/" + model.id):
                return model
        return None


class FakeSwitcher:
    def __init__(self):
        self.targets = []

    def use(self, target, model_id=None):
        self.targets.append(target)
        return contextlib.nullcontext()


class HandlerTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(mullmux, "log")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.server = mullmux.Server(("127.0.0.1", 0), mullmux.Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.models = [
            make_model("inkling-2-mini", "router"),
            make_model("gemma4:12b", "ollama"),
        ]

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5.0)

    def request(self, method, path, body=None):
        url = "http://127.0.0.1:%d%s" % (self.port, path)
        data = body.encode("utf-8") if isinstance(body, str) else body
        request = urllib.request.Request(url, data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                code = response.getcode()
                raw = response.read()
        except urllib.error.HTTPError as error:
            try:
                code = error.code
                raw = error.read()
            finally:
                error.close()
        return code, json.loads(raw.decode("utf-8"))

    def test_health_returns_ok(self):
        code, body = self.request("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual(body, {"status": "ok"})

    def test_root_reports_service_and_model_count(self):
        with mock.patch.object(mullmux, "REGISTRY", FakeRegistry(self.models)):
            code, body = self.request("GET", "/")
        self.assertEqual(code, 200)
        self.assertEqual(
            body,
            {
                "service": "mullmux",
                "version": mullmux.__version__,
                "models": 2,
                "router_port": mullmux.ROUTER_PORT,
            },
        )

    def test_models_lists_openai_entries(self):
        with mock.patch.object(mullmux, "REGISTRY", FakeRegistry(self.models)):
            code, body = self.request("GET", "/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual(body["object"], "list")
        self.assertEqual(
            [item["id"] for item in body["data"]],
            ["inkling-2-mini", "gemma4:12b"],
        )
        self.assertEqual(body["data"][1]["owned_by"], "ollama")

    def test_model_by_id_returns_entry(self):
        with mock.patch.object(mullmux, "REGISTRY", FakeRegistry(self.models)):
            code, body = self.request("GET", "/v1/models/gemma4:12b")
        self.assertEqual(code, 200)
        self.assertEqual(body["id"], "gemma4:12b")
        self.assertEqual(body["owned_by"], "ollama")

    def test_unknown_model_returns_404(self):
        with mock.patch.object(mullmux, "REGISTRY", FakeRegistry(self.models)):
            code, body = self.request("GET", "/v1/models/nope")
        self.assertEqual(code, 404)
        self.assertEqual(body["error"]["code"], 404)
        self.assertEqual(body["error"]["type"], "mullmux_error")
        self.assertEqual(body["error"]["message"], "unknown model 'nope'")

    def test_unknown_path_returns_404(self):
        code, body = self.request("GET", "/nope")
        self.assertEqual(code, 404)
        self.assertEqual(body["error"]["message"], "not found")

    def test_admin_status_reports_backend_state(self):
        with mock.patch.object(
            mullmux,
            "strata_state",
            return_value={
                "status": "ok",
                "loaded": True,
                "model": "strata-model",
                "max_context": 65536,
            },
        ), mock.patch.object(
            mullmux, "loaded_router_models", return_value=["inkling-2-mini"]
        ), mock.patch.object(
            mullmux, "router_up", return_value=True
        ), mock.patch.object(
            mullmux,
            "ollama_loaded",
            return_value=[{"name": "gemma4:12b", "size": 7}],
        ):
            code, body = self.request("GET", "/admin/status")
        self.assertEqual(code, 200)
        self.assertEqual(
            body,
            {
                "mullmux": {
                    "version": mullmux.__version__,
                    "port": mullmux.MULLMUX_PORT,
                    "router_port": mullmux.ROUTER_PORT,
                },
                "llama": {"running": True, "loaded": ["inkling-2-mini"]},
                "ollama": [{"name": "gemma4:12b", "size": 7}],
                "strata": {
                    "running": True,
                    "loaded": True,
                    "model": "strata-model",
                    "context": 65536,
                },
            },
        )

    def test_post_invalid_json_returns_400(self):
        with mock.patch.object(mullmux, "REGISTRY", FakeRegistry(self.models)):
            code, body = self.request("POST", "/v1/chat/completions", "{bad")
        self.assertEqual(code, 400)
        self.assertEqual(body["error"]["message"], "request body is not valid JSON")

    def test_post_missing_model_returns_400(self):
        with mock.patch.object(mullmux, "REGISTRY", FakeRegistry(self.models)):
            code, body = self.request("POST", "/v1/chat/completions", "{}")
        self.assertEqual(code, 400)
        self.assertEqual(body["error"]["message"], "missing model")

    def test_post_outside_v1_returns_404(self):
        code, body = self.request("POST", "/other", b"")
        self.assertEqual(code, 404)
        self.assertEqual(body["error"]["message"], "not found")

    def test_post_unknown_model_returns_404(self):
        with mock.patch.object(mullmux, "REGISTRY", FakeRegistry(self.models)):
            code, body = self.request(
                "POST", "/v1/chat/completions", '{"model": "nope"}'
            )
        self.assertEqual(code, 404)
        self.assertEqual(
            body["error"]["message"],
            "unknown model 'nope'; known models: gemma4:12b, inkling-2-mini",
        )

    def test_post_rewrites_model_id_and_proxies(self):
        switcher = FakeSwitcher()
        captured = []

        def fake_proxy(handler, path, body, backend):
            captured.append((path, json.loads(body.decode("utf-8")), backend))
            handler.send_json(200, {"proxied": True})

        with mock.patch.object(
            mullmux, "REGISTRY", FakeRegistry(self.models)
        ), mock.patch.object(mullmux, "SWITCHER", switcher), mock.patch.object(
            mullmux.Handler, "proxy", fake_proxy
        ):
            code, body = self.request(
                "POST",
                "/v1/chat/completions",
                '{"model": "org/inkling-2-mini", "messages": []}',
            )
        self.assertEqual(code, 200)
        self.assertEqual(body, {"proxied": True})
        self.assertEqual(switcher.targets, ["router"])
        self.assertEqual(
            captured,
            [
                (
                    "/v1/chat/completions",
                    {"model": "inkling-2-mini", "messages": []},
                    "router",
                )
            ],
        )
