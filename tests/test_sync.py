"""Unit tests for sync_models writing VS Code and OpenCode model lists."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support import make_model, mullmux


def provider(models):
    return {
        "name": "mullmux",
        "vendor": "customendpoint",
        "apiKey": "local",
        "apiType": "chat-completions",
        "models": models,
    }


class SyncModelsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.vscode = self.tmp_path / "chatLanguageModels.json"
        self.opencode = self.tmp_path / "opencode.jsonc"
        self.models = [
            make_model("inkling-2-mini", "router"),
            make_model("gemma4:12b", "ollama"),
        ]
        self.write_vscode([])
        self.write_opencode({})
        for name, replacement in (
            ("VSCODE_JSON", self.vscode),
            ("OPENCODE_JSONC", self.opencode),
        ):
            patcher = mock.patch.object(mullmux, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        refresh = mock.patch.object(
            mullmux.REGISTRY, "refresh", return_value=self.models
        )
        refresh.start()
        self.addCleanup(refresh.stop)

    def write_vscode(self, models):
        self.vscode.write_text(json.dumps([provider(models)]), encoding="utf-8")

    def write_opencode(self, models):
        self.opencode.write_text(
            json.dumps({"providers": {"mullmux": {"models": models}}}),
            encoding="utf-8",
        )

    def read_opencode(self):
        return json.loads(self.opencode.read_text(encoding="utf-8"))["providers"][
            "mullmux"
        ]["models"]

    def run_sync(self, check_only=False):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = mullmux.sync_models(check_only=check_only)
        return result, out.getvalue(), err.getvalue()

    def backups(self, pattern="*.bak-*"):
        return list(self.tmp_path.glob(pattern))

    def test_writes_vscode_and_opencode(self):
        original_vscode = self.vscode.read_text(encoding="utf-8")
        original_opencode = self.opencode.read_text(encoding="utf-8")
        result, out, err = self.run_sync()
        written = json.loads(self.vscode.read_text(encoding="utf-8"))
        names = {item["id"]: item["name"] for item in written[0]["models"]}
        opencode = self.read_opencode()
        self.assertEqual(result, 0)
        self.assertEqual(names["inkling-2-mini"], "inkling-2-mini (llama)")
        self.assertEqual(names["gemma4:12b"], "gemma4:12b (ollama)")
        self.assertIn("VS Code: 2 Modelle geschrieben", out)
        self.assertIn("OpenCode: 2 Modelle geschrieben", out)
        self.assertEqual(
            opencode["inkling-2-mini"]["capabilities"],
            {"tools": True, "input": ["text", "image"]},
        )
        self.assertEqual(
            opencode["gemma4:12b"]["limit"],
            {
                "context": 32768,
                "input": 32768 - mullmux.MAX_OUTPUT_TOKENS,
                "output": mullmux.MAX_OUTPUT_TOKENS,
            },
        )
        vscode_backups = self.backups("chatLanguageModels.json.bak-*")
        opencode_backups = self.backups("opencode.jsonc.bak-*")
        self.assertEqual(len(vscode_backups), 1)
        self.assertEqual(len(opencode_backups), 1)
        self.assertEqual(vscode_backups[0].read_text(encoding="utf-8"), original_vscode)
        self.assertEqual(
            opencode_backups[0].read_text(encoding="utf-8"), original_opencode
        )

    def test_second_run_writes_nothing(self):
        first_result, _, _ = self.run_sync()
        self.assertEqual(first_result, 0)
        self.write_opencode(self.read_opencode())
        backups_before = self.backups()
        original_vscode = self.vscode.read_text(encoding="utf-8")
        original_opencode = self.opencode.read_text(encoding="utf-8")
        result, out, err = self.run_sync()
        self.assertEqual(result, 0)
        self.assertIn("VS Code: aktuell, nichts geschrieben (2 Modelle)", out)
        self.assertIn("OpenCode: aktuell, nichts geschrieben (2 Modelle)", out)
        self.assertEqual(self.vscode.read_text(encoding="utf-8"), original_vscode)
        self.assertEqual(self.opencode.read_text(encoding="utf-8"), original_opencode)
        self.assertEqual(self.backups(), backups_before)

    def test_check_reports_differences_without_writing(self):
        original_vscode = self.vscode.read_text(encoding="utf-8")
        original_opencode = self.opencode.read_text(encoding="utf-8")
        result, out, err = self.run_sync(check_only=True)
        self.assertEqual(result, 0)
        self.assertEqual(self.vscode.read_text(encoding="utf-8"), original_vscode)
        self.assertEqual(self.opencode.read_text(encoding="utf-8"), original_opencode)
        self.assertEqual(self.backups(), [])
        self.assertIn("VS Code: abweichend (2 Einträge, 2 neu, 0 entfallen)", out)
        self.assertIn("OpenCode: abweichend (2 Einträge, 2 neu, 0 entfallen)", out)

    def test_missing_vscode_provider_returns_error(self):
        self.vscode.write_text(json.dumps([{"name": "other"}]), encoding="utf-8")
        original_vscode = self.vscode.read_text(encoding="utf-8")
        original_opencode = self.opencode.read_text(encoding="utf-8")
        result, out, err = self.run_sync()
        self.assertEqual(result, 1)
        self.assertEqual(out, "")
        self.assertIn('kein Provider mit name="mullmux" gefunden', err)
        self.assertEqual(self.vscode.read_text(encoding="utf-8"), original_vscode)
        self.assertEqual(self.opencode.read_text(encoding="utf-8"), original_opencode)
        self.assertEqual(self.backups(), [])

    def test_missing_opencode_provider_returns_error(self):
        self.opencode.write_text(json.dumps({"providers": {}}), encoding="utf-8")
        original_vscode = self.vscode.read_text(encoding="utf-8")
        result, out, err = self.run_sync()
        self.assertEqual(result, 1)
        self.assertIn("kein Provider providers.mullmux gefunden", err)
        self.assertEqual(self.vscode.read_text(encoding="utf-8"), original_vscode)
        self.assertEqual(self.backups(), [])

    def test_reports_missing_and_extra_opencode_models(self):
        self.write_opencode({"gemma4:12b": {}, "legacy-model": {}})
        before = self.opencode.read_text(encoding="utf-8")
        result, out, err = self.run_sync(check_only=True)
        self.assertEqual(result, 0)
        self.assertIn("OpenCode: abweichend (2 Einträge, 1 neu, 1 entfallen)", out)
        self.assertIn("  fehlt: inkling-2-mini", out)
        self.assertIn("  überzählig: legacy-model", out)
        self.assertEqual(self.opencode.read_text(encoding="utf-8"), before)

    def test_writes_effort_levels_and_preserves_unmanaged_fields(self):
        self.models[:] = [
            make_model(
                "alpha",
                "router",
                efforts=("low", "medium", "high"),
                default_effort="medium",
            )
        ]
        self.write_opencode(
            {
                "alpha": {
                    "name": "Custom name (llama.cpp)",
                    "compatibility": {"reasoningField": "reasoning_content"},
                }
            }
        )
        result, out, err = self.run_sync()
        self.assertEqual(result, 0)
        written = json.loads(self.vscode.read_text(encoding="utf-8"))[0]["models"]
        self.assertEqual(
            written[0]["supportsReasoningEffort"], ["low", "medium", "high"]
        )
        self.assertEqual(written[0]["defaultReasoningEffort"], "medium")
        entry = self.read_opencode()["alpha"]
        self.assertEqual(entry["name"], "alpha (llama)")
        self.assertEqual(
            entry["capabilities"]["reasoning"],
            {"supported": True, "effort": ["low", "medium", "high"], "toggle": True},
        )
        self.assertEqual(
            entry["compatibility"], {"reasoningField": "reasoning_content"}
        )

    def test_stale_router_reasoning_removed_but_strata_kept(self):
        self.models[:] = [
            make_model("inkling-2-mini", "router"),
            make_model("strata-model", "strata"),
        ]
        reasoning = {
            "supported": True,
            "effort": ["low", "medium", "high"],
            "toggle": True,
        }
        self.write_opencode(
            {
                "inkling-2-mini": {
                    "name": "inkling-2-mini (llama.cpp)",
                    "capabilities": {
                        "tools": True,
                        "input": ["text"],
                        "reasoning": reasoning,
                    },
                },
                "strata-model": {
                    "name": "strata-model (Strata)",
                    "capabilities": {
                        "tools": True,
                        "input": ["text", "image"],
                        "reasoning": reasoning,
                    },
                    "compatibility": {"reasoningField": "reasoning_content"},
                },
            }
        )
        result, out, err = self.run_sync()
        self.assertEqual(result, 0)
        opencode = self.read_opencode()
        self.assertNotIn("reasoning", opencode["inkling-2-mini"]["capabilities"])
        self.assertEqual(
            opencode["strata-model"]["capabilities"]["reasoning"], reasoning
        )
        self.assertEqual(
            opencode["strata-model"]["compatibility"],
            {"reasoningField": "reasoning_content"},
        )

    def test_vision_false_omits_image_input(self):
        self.models[:] = [make_model("text-only", "router", vision=False)]
        result, out, err = self.run_sync()
        self.assertEqual(result, 0)
        written = json.loads(self.vscode.read_text(encoding="utf-8"))[0]["models"]
        self.assertFalse(written[0]["vision"])
        entry = self.read_opencode()["text-only"]
        self.assertEqual(entry["capabilities"]["input"], ["text"])
