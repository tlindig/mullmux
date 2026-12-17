"""Unit tests for sync_models writing VS Code and checking OpenCode."""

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

    def run_sync(self, check_only=False):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = mullmux.sync_models(check_only=check_only)
        return result, out.getvalue(), err.getvalue()

    def backups(self):
        return list(self.tmp_path.glob("chatLanguageModels.json.bak-*"))

    def test_writes_vscode_and_checks_opencode(self):
        self.write_opencode({"gemma4:12b": {}, "inkling-2-mini": {}})
        original = self.vscode.read_text(encoding="utf-8")
        result, out, err = self.run_sync()
        written = json.loads(self.vscode.read_text(encoding="utf-8"))
        names = {item["id"]: item["name"] for item in written[0]["models"]}
        self.assertEqual(result, 0)
        self.assertEqual(names["inkling-2-mini"], "inkling-2-mini (llama.cpp)")
        self.assertEqual(names["gemma4:12b"], "gemma4:12b (Ollama)")
        self.assertIn("VS Code: 2 Modelle geschrieben", out)
        self.assertIn("OpenCode: aktuell (2 Modelle)", out)
        backups = self.backups()
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), original)

    def test_check_reports_differences_without_writing(self):
        self.write_opencode({"inkling-2-mini": {}, "gemma4:12b": {}})
        original = self.vscode.read_text(encoding="utf-8")
        result, out, err = self.run_sync(check_only=True)
        self.assertEqual(result, 0)
        self.assertEqual(self.vscode.read_text(encoding="utf-8"), original)
        self.assertEqual(self.backups(), [])
        self.assertIn("VS Code: abweichend (2 Einträge, 2 neu, 0 entfallen)", out)
        self.assertIn("OpenCode: aktuell (2 Modelle)", out)

    def test_unchanged_vscode_is_not_rewritten(self):
        entries = [
            {
                "id": "inkling-2-mini",
                "name": "inkling-2-mini (llama.cpp)",
                "url": mullmux.CHAT_URL,
                "toolCalling": True,
                "vision": True,
                "maxInputTokens": 32768 - mullmux.MAX_OUTPUT_TOKENS,
                "maxOutputTokens": mullmux.MAX_OUTPUT_TOKENS,
            },
            {
                "id": "gemma4:12b",
                "name": "gemma4:12b (Ollama)",
                "url": mullmux.CHAT_URL,
                "toolCalling": True,
                "vision": True,
                "maxInputTokens": 32768 - mullmux.MAX_OUTPUT_TOKENS,
                "maxOutputTokens": mullmux.MAX_OUTPUT_TOKENS,
            },
        ]
        self.write_vscode(entries)
        self.write_opencode({"inkling-2-mini": {}, "gemma4:12b": {}})
        original = self.vscode.read_text(encoding="utf-8")
        result, out, err = self.run_sync()
        self.assertEqual(result, 0)
        self.assertEqual(self.vscode.read_text(encoding="utf-8"), original)
        self.assertEqual(self.backups(), [])
        self.assertIn("VS Code: aktuell, nichts geschrieben (2 Modelle)", out)

    def test_missing_provider_returns_error(self):
        self.vscode.write_text(json.dumps([{"name": "other"}]), encoding="utf-8")
        original = self.vscode.read_text(encoding="utf-8")
        result, out, err = self.run_sync()
        self.assertEqual(result, 1)
        self.assertEqual(out, "")
        self.assertIn('kein Provider mit name="mullmux" gefunden', err)
        self.assertEqual(self.vscode.read_text(encoding="utf-8"), original)
        self.assertEqual(self.backups(), [])

    def test_reports_missing_and_extra_opencode_models(self):
        self.write_opencode({"gemma4:12b": {}, "legacy-model": {}})
        before = self.opencode.read_text(encoding="utf-8")
        result, out, err = self.run_sync()
        self.assertEqual(result, 0)
        self.assertIn("OpenCode: 1 fehlen, 1 überzählig", out)
        self.assertIn("  fehlt: inkling-2-mini", out)
        self.assertIn("  überzählig: legacy-model", out)
        self.assertIn(
            '"inkling-2-mini": { "name": "inkling-2-mini (llama.cpp)" },', out
        )
        self.assertIn('"gemma4:12b": { "name": "gemma4:12b (Ollama)" }', out)
        self.assertEqual(self.opencode.read_text(encoding="utf-8"), before)
