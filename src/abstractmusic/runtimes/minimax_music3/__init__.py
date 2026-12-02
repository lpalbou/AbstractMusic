"""AbstractMusic-owned runtimes for the MiniMax Music 3 weights.

`contract` describes the checkpoint (prompt format, sampling recipe, window plan) in
plain Python. `torch_runtime` runs it on CUDA, Apple MPS or CPU; `mlx_runtime` runs it
on Apple silicon through MLX. Neither depends on `diffusers` or `transformers`.

Importing this package imports no model runtime.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
import platform
import sys
from typing import Any, Tuple

from ...errors import OptionalDependencyMissingError
from .contract import (
    MODEL_ID,
    MiniMaxMusic3Result,
    MiniMaxMusic3Runtime,
    MiniMaxMusic3Settings,
)

__all__ = [
    "MODEL_ID",
    "MiniMaxMusic3Result",
    "MiniMaxMusic3Runtime",
    "MiniMaxMusic3Settings",
    "create_runtime",
    "select_runtime",
]

RUNTIMES = ("mlx", "torch")
TORCH_DEVICES = ("cuda", "mps", "cpu")


def _has_module(name: str) -> bool:
    # Installed-distribution lookup: imports nothing, and is not fooled by a stray
    # directory of the same name on sys.path (which find_spec reports as a namespace
    # package). find_spec stays as the fallback for source checkouts.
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


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def select_runtime(runtime: str = "auto", device: str = "auto") -> Tuple[str, str]:
    """Choose `(runtime, device)` without importing a model runtime.

    * an explicit `runtime` wins;
    * an explicit torch device (`cuda`, `mps`, `cpu`) selects the torch runtime;
    * otherwise MLX on Apple silicon when `mlx` is installed, else torch (which then
      resolves `auto` to CUDA, MPS or CPU, in that order).
    """

    wanted = str(runtime or "auto").strip().lower()
    dev = str(device or "auto").strip().lower()
    if wanted not in ("auto",) + RUNTIMES:
        raise ValueError(f"Unknown MiniMax Music 3 runtime {runtime!r}; use one of: auto, mlx, torch.")
    if dev in ("mps:0",):
        dev = "mps"
    if dev not in ("auto", "mlx", "gpu") + TORCH_DEVICES and not re.fullmatch(r"cuda:\d+", dev):
        raise ValueError(f"Unknown device {device!r}; use one of: auto, mlx, cuda, cuda:N, mps, cpu.")
    if dev == "gpu":
        # What select_runtime itself reports for MLX; with torch it means "the best GPU".
        dev = "mlx" if wanted == "mlx" else "auto"
    if dev == "mlx":
        if wanted == "torch":
            raise ValueError("device='mlx' cannot be combined with runtime='torch'.")
        wanted, dev = "mlx", "auto"
    if wanted == "auto":
        if dev != "auto":
            wanted = "torch"
        elif _is_apple_silicon() and _has_module("mlx"):
            wanted = "mlx"
        elif _has_module("torch"):
            wanted = "torch"
        elif _has_module("mlx"):
            wanted = "mlx"
        else:
            raise OptionalDependencyMissingError(
                "MiniMax Music 3 needs a model runtime: neither `torch` nor `mlx` is installed. "
                "Install via: pip install 'abstractmusic[minimax-music3]' (torch: CUDA, MPS, CPU) "
                "or 'abstractmusic[minimax-music3-mlx]' (Apple silicon)."
            )
    if wanted == "mlx":
        if dev not in ("auto",):
            raise ValueError(f"The MLX runtime runs on the Apple GPU; device={device!r} needs runtime='torch'.")
        if not _has_module("mlx"):
            raise OptionalDependencyMissingError(
                "Optional dependency missing: mlx (the Apple silicon runtime). Install via: "
                "pip install 'abstractmusic[minimax-music3-mlx]' on an Apple silicon Mac, "
                "or use runtime='torch' (CUDA, MPS, CPU) with 'abstractmusic[minimax-music3]'."
            )
        return "mlx", "gpu"
    if not _has_module("torch"):
        raise OptionalDependencyMissingError(
            "Optional dependency missing: torch. Install via: pip install 'abstractmusic[minimax-music3]'"
        )
    return "torch", dev


def create_runtime(
    snapshot_dir: Any,
    *,
    runtime: str = "auto",
    device: str = "auto",
    dtype: str = "auto",
    **options: Any,
) -> MiniMaxMusic3Runtime:
    """Build (without loading weights) the runtime selected by `select_runtime`."""

    name, dev = select_runtime(runtime, device)
    if name == "mlx":
        from .mlx_runtime import MlxMiniMaxMusic3Runtime

        return MlxMiniMaxMusic3Runtime(snapshot_dir, dtype=dtype, **options)
    from .torch_runtime import TorchMiniMaxMusic3Runtime

    return TorchMiniMaxMusic3Runtime(snapshot_dir, device=dev, dtype=dtype, **options)
