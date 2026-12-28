"""Unit tests for the throughput benchmark command."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support import make_model, mullmux


class BenchOnceTest(unittest.TestCase):
    def test_router_reads_predicted_per_second(self):
        model = make_model("alpha", "router")
        calls = []

        def fake_http_json(url, payload=None, timeout=10.0):
            calls.append((url, payload))
            return {"timings": {"predicted_per_second": 61.5}}

        with mock.patch.object(mullmux, "http_json", fake_http_json):
            rate = mullmux.bench_once(model)
        self.assertEqual(rate, 61.5)
        self.assertEqual(calls[0][0], mullmux.CHAT_URL)
        self.assertEqual(calls[0][1]["max_tokens"], mullmux.BENCH_MAX_TOKENS)
        self.assertEqual(
            calls[0][1]["messages"][0]["content"], mullmux.THROUGHPUT_PROMPT
        )

    def test_ollama_uses_eval_timings_directly(self):
        model = make_model("beta", "ollama")

        def fake_http_json(url, payload=None, timeout=10.0):
            self.assertTrue(url.endswith("/api/generate"))
            return {"eval_count": 100, "eval_duration": 2_000_000_000}

        with mock.patch.object(mullmux, "http_json", fake_http_json):
            self.assertEqual(mullmux.bench_once(model), 50.0)

    def test_strata_uses_wall_clock_and_usage(self):
        model = make_model("gamma", "strata")
        clock = iter([10.0, 12.0])

        def fake_http_json(url, payload=None, timeout=10.0):
            return {"usage": {"completion_tokens": 100}}

        with mock.patch.object(mullmux, "http_json", fake_http_json), mock.patch.object(
            mullmux.time, "monotonic", lambda: next(clock)
        ):
            self.assertAlmostEqual(mullmux.bench_once(model), 50.0)

    def test_missing_timing_raises(self):
        model = make_model("alpha", "router")
        with mock.patch.object(mullmux, "http_json", lambda *a, **k: {}):
            with self.assertRaises(ValueError):
                mullmux.bench_once(model)


class BenchModelsTest(unittest.TestCase):
    def test_three_runs_median_rounded_and_written(self):
        model = make_model("alpha", "router")
        rates = iter([10.0, 12.0, 11.0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "measurements.json"
            path.write_text('{"other": 99}', encoding="utf-8")
            out = io.StringIO()
            with mock.patch.object(mullmux, "REGISTRY") as registry, mock.patch.object(
                mullmux, "MEASUREMENTS_FILE", path
            ), mock.patch.object(mullmux, "bench_warmup"), mock.patch.object(
                mullmux, "bench_once", lambda model: next(rates)
            ), mock.patch.object(
                mullmux.time, "sleep"
            ), contextlib.redirect_stdout(out):
                registry.refresh.return_value = [model]
                result = mullmux.bench_models()
            self.assertEqual(result, 0)
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"alpha": 11, "other": 99},
            )
            self.assertIn("alpha: 11t/s (10.0, 12.0, 11.0)", out.getvalue())

    def test_failed_measurement_keeps_file_and_returns_error(self):
        model = make_model("alpha", "router")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "measurements.json"
            path.write_text("{}", encoding="utf-8")
            out = io.StringIO()
            with mock.patch.object(mullmux, "REGISTRY") as registry, mock.patch.object(
                mullmux, "MEASUREMENTS_FILE", path
            ), mock.patch.object(
                mullmux, "bench_model", lambda model: (None, [])
            ), mock.patch.object(
                mullmux, "log"
            ), contextlib.redirect_stdout(out):
                registry.refresh.return_value = [model]
                result = mullmux.bench_models()
            self.assertEqual(result, 1)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {})
            self.assertIn("alpha: keine Messung", out.getvalue())

    def test_unknown_model_id_returns_error(self):
        out = io.StringIO()
        err = io.StringIO()
        with mock.patch.object(mullmux, "REGISTRY") as registry, contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(err):
            registry.refresh.return_value = []
            registry.get.return_value = None
            self.assertEqual(mullmux.bench_models(["missing"]), 1)
        self.assertIn("Unbekanntes Modell: missing", err.getvalue())


class BenchDispatchTest(unittest.TestCase):
    def test_main_dispatches_bench(self):
        with mock.patch.object(mullmux, "bench_models", return_value=0) as bench:
            self.assertEqual(mullmux.main(["bench", "alpha", "beta"]), 0)
        bench.assert_called_once_with(["alpha", "beta"])


if __name__ == "__main__":
    unittest.main()
