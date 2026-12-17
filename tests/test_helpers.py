"""Unit tests for mullmux pure helpers and formatting."""

import contextlib
import io
import json
import unittest

from support import make_model, mullmux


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
