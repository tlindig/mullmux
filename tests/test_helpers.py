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


class MetadataHelpersTest(unittest.TestCase):
    def test_normalize_model_base(self):
        cases = {
            "gemma4": "Gemma-4",
            "qwen3.8": "Qwen-3.8",
            "bonsai-2": "Bonsai-2",
            "mimo-v2.6": "MiMo-v2.6",
            "Qwen4": "Qwen-4",
            "Muse-Glimmer-1.5": "Muse-Glimmer-1.5",
        }
        for raw, expected in cases.items():
            self.assertEqual(mullmux.normalize_model_base(raw), expected)

    def test_split_params(self):
        self.assertEqual(
            mullmux.split_params("Qwen4-35B-A3B"), ("Qwen4", "35B-A3B")
        )
        self.assertEqual(
            mullmux.split_params("Inkling-2-Mini"), ("Inkling-2-Mini", "")
        )
        self.assertEqual(
            mullmux.split_params("qwen4-35b-a3b"), ("qwen4", "35B-A3B")
        )

    def test_format_context_and_size(self):
        self.assertEqual(mullmux.format_context(98304), "96K")
        self.assertEqual(mullmux.format_context(0), "?")
        self.assertEqual(mullmux.format_size(8.26), "8.3GB")
        self.assertEqual(mullmux.format_size(0), "?")


class DisplayNameTest(unittest.TestCase):
    def test_order_and_metadata(self):
        model = make_model(
            "gemma4:12b",
            backend="ollama",
            context=98304,
            label="Gemma-4:12B",
            quant="Q4_K_M",
            size_gb=8.02,
            arch="Dense",
            tok_s=73,
        )
        self.assertEqual(
            mullmux.display_name(model),
            "Gemma-4:12B Q4_K_M 73t/s 8.0GB Dense (ollama)",
        )

    def test_omits_missing_measurement(self):
        model = make_model(
            "muse-1.5-q4",
            label="Muse-Glimmer-1.5:30B",
            quant="Q4_K_XL",
            size_gb=17.74,
            arch="Dense",
            context=32768,
        )
        self.assertEqual(
            mullmux.display_name(model),
            "Muse-Glimmer-1.5:30B Q4_K_XL 17.7GB Dense (llama)",
        )

    def test_vision_does_not_change_name(self):
        model = make_model(
            "inkling-2-mini",
            vision=False,
            context=98304,
            label="Inkling-2-Mini:26B",
            quant="IQ3_XXS",
            size_gb=11.66,
            arch="MoE",
            tok_s=38,
        )
        name = mullmux.display_name(model)
        self.assertEqual(
            name,
            "Inkling-2-Mini:26B IQ3_XXS 38t/s 11.7GB MoE (llama)",
        )
        model.vision = True
        self.assertEqual(mullmux.display_name(model), name)

    def test_falls_back_to_id(self):
        model = make_model("sample", backend="strata")
        self.assertEqual(mullmux.display_name(model), "sample (strata)")

    def test_list_labels_llama_backend(self):
        class Registry:
            def refresh(self, force=False):
                return [
                    make_model("alpha", "router"),
                    make_model("beta", "ollama"),
                    make_model("gamma", "strata"),
                ]

        original = mullmux.REGISTRY
        mullmux.REGISTRY = Registry()
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                mullmux.print_list()
        finally:
            mullmux.REGISTRY = original
        rows = {
            line.split()[0]: line.split()[1]
            for line in out.getvalue().splitlines()[2:]
        }
        self.assertEqual(
            rows, {"alpha": "llama", "beta": "ollama", "gamma": "strata"}
        )


class EntryAndModelTest(unittest.TestCase):
    def test_vscode_entry_fields(self):
        model = make_model("sample", backend="router")
        model.thinking = True
        entry = mullmux.vscode_entry(model, {})
        self.assertEqual(entry["id"], "sample")
        self.assertEqual(entry["name"], "sample (llama)")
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
