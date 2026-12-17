"""Unit tests for mullmux pure helpers and client sync (no live backends)."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mullmux", ROOT / "mullmux.py")
mullmux = importlib.util.module_from_spec(SPEC)
sys.modules["mullmux"] = mullmux
SPEC.loader.exec_module(mullmux)


def make_model(model_id, backend="router"):
    return mullmux.Model(
        id=model_id,
        backend=backend,
        context=32768,
        vision=True,
        tools=True,
        thinking=False,
    )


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


class StripJsoncTest(unittest.TestCase):
    def test_line_and_block_comments_removed(self):
        text = '{\n  // comment\n  "a": 1, /* block */\n  "b": "http://x"\n}\n'
        stripped = mullmux.strip_jsonc(text)
        self.assertEqual(json.loads(stripped), {"a": 1, "b": "http://x"})


class DisplayNameTest(unittest.TestCase):
    def test_adds_backend_suffix(self):
        model = make_model("gemma4:12b", backend="ollama")
        self.assertEqual(
            mullmux.display_name(model, "gemma4:12b"), "gemma4:12b (Ollama)"
        )

    def test_replaces_existing_suffix(self):
        model = make_model("qwen4-35b-a3b-ud-q4_k_xl", backend="strata")
        self.assertEqual(
            mullmux.display_name(model, "Qwen4 35B-A3B (Ollama)"),
            "Qwen4 35B-A3B (Strata)",
        )

    def test_router_label_is_llama_cpp(self):
        model = make_model("inkling-2-mini", backend="router")
        self.assertEqual(
            mullmux.display_name(model, "Inkling 2 Mini"), "Inkling 2 Mini (llama.cpp)"
        )


class EntryAndModelTest(unittest.TestCase):
    def test_vscode_entry_fields(self):
        model = make_model("sample", backend="router")
        model.thinking = True
        entry = mullmux.vscode_entry(model, {})
        self.assertEqual(entry["id"], "sample")
        self.assertEqual(entry["name"], "sample (llama.cpp)")
        self.assertEqual(entry["url"], mullmux.CHAT_URL)
        self.assertTrue(entry["toolCalling"])
        self.assertTrue(entry["vision"])
        self.assertTrue(entry["thinking"])
        self.assertEqual(entry["maxOutputTokens"], mullmux.MAX_OUTPUT_TOKENS)
        self.assertEqual(
            entry["maxInputTokens"], model.context - mullmux.MAX_OUTPUT_TOKENS
        )

    def test_openai_owned_by_mapping(self):
        self.assertEqual(make_model("a", "router").openai()["owned_by"], "llamacpp")
        self.assertEqual(make_model("b", "ollama").openai()["owned_by"], "ollama")
        self.assertEqual(make_model("c", "strata").openai()["owned_by"], "strata")


class SyncModelsTest(unittest.TestCase):
    def test_writes_vscode_and_checks_opencode(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            vscode = tmp_path / "chatLanguageModels.json"
            vscode.write_text(
                json.dumps(
                    [
                        {
                            "name": "mullmux",
                            "vendor": "customendpoint",
                            "apiKey": "local",
                            "apiType": "chat-completions",
                            "models": [],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            opencode = tmp_path / "opencode.jsonc"
            opencode.write_text(
                json.dumps(
                    {
                        "providers": {
                            "mullmux": {
                                "models": {
                                    "gemma4:12b": {},
                                    "inkling-2-mini": {},
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            models = [
                make_model("inkling-2-mini", "router"),
                make_model("gemma4:12b", "ollama"),
            ]
            out = io.StringIO()
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(mullmux, "VSCODE_JSON", vscode))
                stack.enter_context(
                    mock.patch.object(mullmux, "OPENCODE_JSONC", opencode)
                )
                stack.enter_context(
                    mock.patch.object(
                        mullmux.REGISTRY, "refresh", return_value=models
                    )
                )
                stack.enter_context(contextlib.redirect_stdout(out))
                result = mullmux.sync_models(check_only=False)
            written = json.loads(vscode.read_text(encoding="utf-8"))
            names = {item["id"]: item["name"] for item in written[0]["models"]}
            self.assertEqual(result, 0)
            self.assertEqual(names["inkling-2-mini"], "inkling-2-mini (llama.cpp)")
            self.assertEqual(names["gemma4:12b"], "gemma4:12b (Ollama)")
            self.assertIn("VS Code: 2 Modelle geschrieben", out.getvalue())
            self.assertIn("OpenCode: aktuell (2 Modelle)", out.getvalue())


class VersionTest(unittest.TestCase):
    def test_version_flag(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as context:
                mullmux.main(["--version"])
        self.assertEqual(context.exception.code, 0)
        self.assertEqual(
            out.getvalue().strip(), "mullmux %s" % mullmux.__version__
        )


if __name__ == "__main__":
    unittest.main()
