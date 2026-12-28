"""Shared helpers for the mullmux unit tests."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mullmux", ROOT / "mullmux.py")
mullmux = importlib.util.module_from_spec(SPEC)
sys.modules["mullmux"] = mullmux
SPEC.loader.exec_module(mullmux)


def make_model(
    model_id,
    backend="router",
    vision=True,
    efforts=(),
    default_effort="",
    context=32768,
    label="",
    quant="",
    size_gb=0.0,
    arch="",
    tok_s=0,
):
    return mullmux.Model(
        id=model_id,
        backend=backend,
        context=context,
        vision=vision,
        tools=True,
        thinking=bool(efforts),
        efforts=tuple(efforts),
        default_effort=default_effort,
        label=label,
        quant=quant,
        size_gb=size_gb,
        arch=arch,
        tok_s=tok_s,
    )
