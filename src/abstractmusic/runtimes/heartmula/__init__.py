"""AbstractMusic-owned runtime for the HeartMuLa (language model) and HeartCodec weights.

`contract` describes the two checkpoints (prompt layout, sampling recipe, codec window
plan) in plain Python; `weights` locates the three Hugging Face repositories;
`torch_modules` and `torch_runtime` run them on CUDA, Apple MPS or CPU with PyTorch,
numpy, safetensors and tokenizers only. No upstream package is imported.

Importing this package imports no model runtime.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
from typing import Any, Tuple

from ...errors import OptionalDependencyMissingError
from .contract import (
    CODEC_MODEL_ID,
    MODEL_ID,
    TOKENIZER_REPO,
    HeartMuLaResult,
    HeartMuLaRuntime,
    HeartMuLaSettings,
)
from .weights import Snapshots

__all__ = [
    "CODEC_MODEL_ID",
    "MODEL_ID",
    "TOKENIZER_REPO",
    "HeartMuLaResult",
    "HeartMuLaRuntime",
    "HeartMuLaSettings",
    "Snapshots",
    "create_runtime",
    "select_runtime",
]

RUNTIMES = ("torch",)
TORCH_DEVICES = ("cuda", "mps", "cpu")
INSTALL_HINT = "pip install 'abstractmusic[heartmula]'"


def _has_module(name: str) -> bool:
    try:
        importlib.metadata.version(name)
        return True
    except Exception:
        pass
    try:
        spec = importlib.util.find_spec(name)
    except Exception:
        return False
    return spec is not None and spec.origin is not None


def select_runtime(runtime: str = "auto", device: str = "auto") -> Tuple[str, str]:
    """Choose `(runtime, device)` without importing a model runtime.

    HeartMuLa ships one runtime, torch; `auto` resolves to it. The device may be `auto`
    (CUDA, then MPS, then CPU), `cuda`, `cuda:N`, `mps` or `cpu`.
    """

    wanted = str(runtime or "auto").strip().lower()
    dev = str(device or "auto").strip().lower()
    if wanted not in ("auto",) + RUNTIMES:
        raise ValueError(f"Unknown HeartMuLa runtime {runtime!r}; use one of: auto, torch.")
    if dev == "mps:0":
        dev = "mps"
    if dev == "gpu":
        dev = "auto"
    if dev not in ("auto",) + TORCH_DEVICES and not re.fullmatch(r"cuda:\d+", dev):
        raise ValueError(f"Unknown device {device!r}; use one of: auto, cuda, cuda:N, mps, cpu.")
    if not _has_module("torch"):
        raise OptionalDependencyMissingError(f"Optional dependency missing: torch. Install via: {INSTALL_HINT}")
    return "torch", dev


def create_runtime(
    snapshots: Snapshots,
    *,
    runtime: str = "auto",
    device: str = "auto",
    dtype: str = "auto",
    **options: Any,
) -> HeartMuLaRuntime:
    """Build (without loading weights) the runtime selected by `select_runtime`."""

    _, dev = select_runtime(runtime, device)
    from .torch_runtime import TorchHeartMuLaRuntime

    return TorchHeartMuLaRuntime(snapshots, device=dev, dtype=dtype, **options)
