"""Shared helpers for the mullmux unit tests."""

import importlib.util
import sys
from pathlib import Path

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
