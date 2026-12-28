"""Unit tests for preset parsing and the model registry."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support import make_model, mullmux


def _gguf_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_gguf(values, tensors):
    """Minimal GGUF v3 with scalar/string/string-array values and tensor infos."""
    body = b""
    for key, value in values:
        body += _gguf_string(key)
        if isinstance(value, str):
            body += struct.pack("<I", 8) + _gguf_string(value)
        elif isinstance(value, list):
            body += struct.pack("<I", 9) + struct.pack("<I", 8)
            body += struct.pack("<Q", len(value))
            for item in value:
                body += _gguf_string(item)
        else:
            body += struct.pack("<I", 5) + struct.pack("<i", value)
    for dims in tensors:
        body += _gguf_string("blk.0.weight") + struct.pack("<I", len(dims))
        for dim in dims:
            body += struct.pack("<Q", dim)
        body += struct.pack("<I", 0) + struct.pack("<Q", 0)
    header = b"GGUF" + struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(values))
    return header + body


class GgufMetadataTest(unittest.TestCase):
    def test_reads_metadata_skips_arrays_and_counts_parameters(self):
        content = build_gguf(
            [
                ("general.name", "Test-Model-7B"),
                ("test.expert_count", 8),
                ("tokenizer.ggml.tokens", ["alpha", "beta"]),
            ],
            [(10, 2), (3, 4)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(content)
            info = mullmux.read_gguf_info(path, count_params=True)
        self.assertEqual(info["general.name"], "Test-Model-7B")
        self.assertEqual(info["expert_count"], 8)
        self.assertEqual(info["parameter_count"], 32)

    def test_reads_nothing_from_missing_file(self):
        self.assertEqual(
            mullmux.read_gguf_info("/nonexistent/model.gguf"), {}
        )


class PresetMetadataTest(unittest.TestCase):
    def test_qwen4_label_quant_size_and_arch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
            model.write_bytes(b"x" * 100)
            (root / "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf").write_bytes(b"x" * 200)
            (root / "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf").write_bytes(b"x" * 300)
            config = {"model": str(model)}
            with mock.patch.object(
                mullmux,
                "read_gguf_info",
                return_value={"general.name": "Qwen4-35B-A3B", "expert_count": 256},
            ):
                label, quant, size_gb, arch = mullmux.llama_metadata(config)
        self.assertEqual(label, "Qwen-4:35B-A3B")
        self.assertEqual(quant, "Q4_K_M")
        self.assertEqual(round(size_gb * 1e9), 600)
        self.assertEqual(arch, "MoE")

    def test_missing_params_in_name_uses_tensor_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "Inkling-2-Mini-UD-IQ3_XXS.gguf"
            model.write_bytes(b"x")
            config = {"model": str(model)}
            responses = [
                {"general.name": "Inkling-2-Mini", "expert_count": 128},
                {"general.name": "Inkling-2-Mini", "parameter_count": 26_070_390_272},
            ]
            with mock.patch.object(
                mullmux, "read_gguf_info", side_effect=responses
            ):
                label, quant, _, arch = mullmux.llama_metadata(config)
        self.assertEqual(label, "Inkling-2-Mini:26B")
        self.assertEqual(quant, "IQ3_XXS")
        self.assertEqual(arch, "MoE")


class StrataMetadataTest(unittest.TestCase):
    def test_metadata_from_profile(self):
        profile = {
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
            "args": [
                "--pack",
                "/tmp/pack",
                "--native",
                "/tmp/trunk.gguf",
                "--expert-profile",
                "/tmp/expert.bin",
                "--expert-cache",
                "auto",
            ],
            "mmproj": "/tmp/mmproj.gguf",
            "mtp": "/tmp/mtp-rt",
        }
        captured = {}

        def fake_size(paths):
            captured["paths"] = list(paths)
            return 38.29

        with mock.patch.object(mullmux, "total_size_gb", fake_size):
            label, quant, size, arch = mullmux.strata_metadata(profile)
        self.assertEqual(
            (label, quant, size, arch),
            ("Qwen-4:35B-A3B", "Q4_K_XL", 38.29, "MoE"),
        )
        self.assertIn("/tmp/pack", captured["paths"])
        self.assertIn("/tmp/mmproj.gguf", captured["paths"])
        self.assertIn("/tmp/mtp-rt", captured["paths"])


class StrataModelsTest(unittest.TestCase):
    def test_lists_installed_models_from_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "strata-nemochonk-ultra.json"
            config_path.write_text(
                json.dumps(
                    {
                        "model_name": "nemochonk-ultra",
                        "args": [
                            "--model",
                            "/tmp/ultra.strata",
                            "--vision",
                            "/tmp/vision.strata",
                            "--dmtp5",
                            "/tmp/dmtp5.strata",
                        ],
                        "thinking": True,
                    }
                ),
                encoding="utf-8",
            )
            cli = {
                "schema_version": 1,
                "ok": True,
                "models": [
                    {
                        "id": "nemochonk-ultra",
                        "source_config": str(config_path),
                        "context_tokens": 131072,
                        "component_status": "present",
                    },
                    {
                        "id": "broken",
                        "source_config": "",
                        "context_tokens": 4096,
                        "component_status": "missing",
                    },
                ],
            }
            completed = mock.Mock(returncode=0, stdout=json.dumps(cli), stderr="")
            with mock.patch.object(
                mullmux.subprocess, "run", return_value=completed
            ) as run, mock.patch.object(
                mullmux, "total_size_gb", lambda paths: 49.84
            ):
                models = mullmux.strata_models()
        self.assertEqual(run.call_args[0][0][1:], ["models", "list", "--json"])
        self.assertEqual(
            [
                (m.id, m.backend, m.context, m.vision, m.thinking, m.arch, m.size_gb)
                for m in models
            ],
            [("nemochonk-ultra", "strata", 131072, True, True, "MoE", 49.84)],
        )

    def test_cli_failure_returns_empty_list(self):
        completed = mock.Mock(returncode=2, stdout="", stderr="boom")
        with mock.patch.object(
            mullmux.subprocess, "run", return_value=completed
        ), mock.patch.object(mullmux, "log"):
            self.assertEqual(mullmux.strata_cli_models(), [])

    def test_launch_command_uses_target_and_installed_context(self):
        with mock.patch.object(
            mullmux,
            "strata_cli_models",
            return_value=[{"id": "nemochonk-ultra", "context_tokens": 131072}],
        ):
            cmd = mullmux.strata_launch_command(8090, "nemochonk-ultra")
        self.assertEqual(cmd[cmd.index("--family") + 1], "nemochonk")
        self.assertEqual(cmd[cmd.index("--model") + 1], "Ultra")
        self.assertEqual(cmd[cmd.index("--context") + 1], "131072")
        self.assertEqual(cmd[cmd.index("--port") + 1], "8090")
        with self.assertRaises(mullmux.BackendError):
            mullmux.strata_launch_command(8090, "unknown-model")


class OllamaModelsTest(unittest.TestCase):
    def show(self, **overrides):
        data = {
            "capabilities": ["completion", "vision", "tools"],
            "details": {"parameter_size": "11.9B", "quantization_level": "Q4_K_M"},
            "serving_context_length": 98304,
            "model_info": {
                "gemma4.context_length": 262144,
                "gemma4.expert_count": 0,
            },
        }
        data.update(overrides)
        return data

    def test_maps_metadata_and_effective_context(self):
        tags = {"models": [{"name": "gemma4:12b", "size": 8_021_618_941}]}
        shown = self.show()
        calls = []

        def fake_http_json(url, payload=None, timeout=10.0):
            calls.append((url, payload))
            return shown if url.endswith("/api/show") else tags

        with mock.patch.object(mullmux, "http_json", fake_http_json):
            models = mullmux.ollama_models()
        self.assertEqual(len(models), 1)
        model = models[0]
        self.assertEqual(model.label, "Gemma-4:12B")
        self.assertEqual(model.quant, "Q4_K_M")
        self.assertEqual(model.arch, "Dense")
        self.assertAlmostEqual(model.size_gb, 8.02, places=2)
        self.assertEqual(model.context, 98304)

    def test_moe_flag_and_fallback_context(self):
        tags = {"models": [{"name": "gemma4:26b", "size": 1000}]}
        shown = self.show(
            details={"parameter_size": "25.8B", "quantization_level": "Q4_K_M"},
            serving_context_length=None,
            model_info={
                "gemma4.context_length": 262144,
                "gemma4.expert_count": 128,
            },
        )

        def fake_http_json(url, payload=None, timeout=10.0):
            return shown if url.endswith("/api/show") else tags

        with mock.patch.object(mullmux, "http_json", fake_http_json):
            model = mullmux.ollama_models()[0]
        self.assertEqual(model.label, "Gemma-4:26B")
        self.assertEqual(model.arch, "MoE")
        self.assertEqual(model.context, 262144)


class MeasurementsTest(unittest.TestCase):
    def test_roundtrip_and_tolerant_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mullmux" / "measurements.json"
            with mock.patch.object(mullmux, "MEASUREMENTS_FILE", path):
                mullmux.save_measurements({"alpha": 28})
                self.assertEqual(mullmux.load_measurements(), {"alpha": 28})
            path.write_text(
                '{"a": 1.6, "b": {"tok_s": 5}, "c": "x", "d": 0}',
                encoding="utf-8",
            )
            with mock.patch.object(mullmux, "MEASUREMENTS_FILE", path):
                self.assertEqual(mullmux.load_measurements(), {"a": 2, "b": 5})

PRESET_ALPHA = (
    "[alpha]\n"
    "model = /x/alpha.gguf\n"
    "c = 32768\n"
    "mmproj = /x/alpha-mmproj.gguf\n"
    "reasoning-effort = high\n"
    "# mullmux: reasoning-efforts = low, medium, high\n"
)
PRESET_BETA = "[beta]\nmodel = /x/beta.gguf\n"


class ReadPresetsTest(unittest.TestCase):
    def test_defaults_merge_into_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            preset_file = Path(tmp) / "models.ini"
            preset_file.write_text(
                "[*]\n"
                "ngl = 99\n"
                "fit = off\n"
                "\n"
                "[alpha]\n"
                "model = /x/alpha.gguf\n"
                "c = 32768\n"
                "\n"
                "[beta]\n"
                "model = /x/beta.gguf\n"
                "ngl = 41\n",
                encoding="utf-8",
            )
            with mock.patch.object(mullmux, "PRESET_FILE", preset_file):
                presets = mullmux.read_presets()
        self.assertEqual(sorted(presets), ["alpha", "beta"])
        self.assertEqual(presets["alpha"]["ngl"], "99")
        self.assertEqual(presets["alpha"]["fit"], "off")
        self.assertEqual(presets["beta"]["ngl"], "41")

    def test_mullmux_comment_metadata_is_parsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            preset_file = Path(tmp) / "models.ini"
            preset_file.write_text(
                "[alpha]\n"
                "model = /x/alpha.gguf\n"
                "; mullmux: reasoning-efforts = low,medium,high\n"
                "# ordinary comment\n",
                encoding="utf-8",
            )
            with mock.patch.object(mullmux, "PRESET_FILE", preset_file):
                presets = mullmux.read_presets()
        self.assertEqual(
            presets["alpha"]["reasoning-efforts"], "low,medium,high"
        )


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.preset_file = Path(self.tmp.name) / "models.ini"
        self.preset_file.write_text(
            PRESET_ALPHA + "\n" + PRESET_BETA, encoding="utf-8"
        )
        measurements_file = Path(self.tmp.name) / "measurements.json"
        for name, replacement in (
            ("PRESET_FILE", self.preset_file),
            ("MEASUREMENTS_FILE", measurements_file),
            ("ollama_models", lambda: []),
            ("strata_models", lambda: []),
        ):
            patcher = mock.patch.object(mullmux, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.registry = mullmux.Registry()

    def test_maps_presets_to_router_models(self):
        by_id = {model.id: model for model in self.registry.refresh()}
        self.assertEqual(sorted(by_id), ["alpha", "beta"])
        alpha = by_id["alpha"]
        self.assertEqual(alpha.backend, "router")
        self.assertEqual(alpha.context, 32768)
        self.assertTrue(alpha.vision)
        self.assertTrue(alpha.tools)
        self.assertTrue(alpha.thinking)
        self.assertEqual(alpha.efforts, ("low", "medium", "high"))
        self.assertEqual(alpha.default_effort, "high")
        beta = by_id["beta"]
        self.assertEqual(beta.backend, "router")
        self.assertEqual(beta.context, 0)
        self.assertFalse(beta.vision)
        self.assertTrue(beta.tools)
        self.assertFalse(beta.thinking)
        self.assertEqual(beta.efforts, ())
        self.assertEqual(beta.default_effort, "")

    def test_includes_ollama_and_strata_models(self):
        ollama = [make_model("gemma4:12b", "ollama")]
        strata = [make_model("strata-model", "strata")]
        with mock.patch.object(mullmux, "ollama_models", lambda: ollama), \
            mock.patch.object(mullmux, "strata_models", lambda: strata):
            models = self.registry.refresh()
        self.assertEqual(
            [(model.id, model.backend) for model in models],
            [
                ("alpha", "router"),
                ("beta", "router"),
                ("gemma4:12b", "ollama"),
                ("strata-model", "strata"),
            ],
        )

    def test_caches_until_expired_or_forced(self):
        self.assertEqual(
            [model.id for model in self.registry.refresh()], ["alpha", "beta"]
        )
        self.preset_file.write_text(PRESET_BETA, encoding="utf-8")
        self.assertEqual(
            [model.id for model in self.registry.refresh()], ["alpha", "beta"]
        )
        self.registry._loaded_at -= mullmux.REGISTRY_TTL + 1
        self.assertEqual([model.id for model in self.registry.refresh()], ["beta"])
        self.preset_file.write_text(PRESET_ALPHA, encoding="utf-8")
        self.assertEqual([model.id for model in self.registry.refresh()], ["beta"])
        self.assertEqual(
            [model.id for model in self.registry.refresh(force=True)], ["alpha"]
        )

    def test_get_resolves_prefixed_id_and_rejects_unknown(self):
        self.assertEqual(self.registry.get("alpha").id, "alpha")
        self.assertEqual(self.registry.get("org/alpha").id, "alpha")
        self.assertIsNone(self.registry.get("org/missing"))
        self.assertIsNone(self.registry.get("missing"))

    def test_applies_measurements_to_models(self):
        measurements_file = Path(self.tmp.name) / "measurements.json"
        measurements_file.write_text(
            json.dumps({"alpha": 42}), encoding="utf-8"
        )
        with mock.patch.object(mullmux, "MEASUREMENTS_FILE", measurements_file):
            by_id = {model.id: model for model in self.registry.refresh(force=True)}
        self.assertEqual(by_id["alpha"].tok_s, 42)
        self.assertEqual(by_id["beta"].tok_s, 0)
