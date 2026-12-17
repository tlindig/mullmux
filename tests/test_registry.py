"""Unit tests for preset parsing and the model registry."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support import make_model, mullmux

PRESET_ALPHA = (
    "[alpha]\n"
    "model = /x/alpha.gguf\n"
    "c = 32768\n"
    "mmproj = /x/alpha-mmproj.gguf\n"
    "reasoning-effort = high\n"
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


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.preset_file = Path(self.tmp.name) / "models.ini"
        self.preset_file.write_text(
            PRESET_ALPHA + "\n" + PRESET_BETA, encoding="utf-8"
        )
        for name, replacement in (
            ("PRESET_FILE", self.preset_file),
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
        beta = by_id["beta"]
        self.assertEqual(beta.backend, "router")
        self.assertEqual(beta.context, 0)
        self.assertFalse(beta.vision)
        self.assertTrue(beta.tools)
        self.assertFalse(beta.thinking)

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
