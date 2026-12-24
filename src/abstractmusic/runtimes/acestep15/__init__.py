"""AbstractMusic-owned runtime for the ACE-Step 1.5 turbo checkpoint (native layout).

`contract` describes the checkpoint (prompt strings, schedule, durations) in plain Python;
`weights` locates the repository files; `torch_modules` and `torch_runtime` run them on
CUDA, Apple MPS or CPU with PyTorch, numpy, safetensors and tokenizers only. No upstream
package (`acestep`, `transformers`, `diffusers`) is imported.

Importing this package imports no model runtime.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
from typing import Any, Tuple

from ...errors import OptionalDependencyMissingError
from .contract import MODEL_ID, AceStep15Result, AceStep15Runtime, AceStep15Settings
from .weights import Snapshot

__all__ = [
    "MODEL_ID",
    "AceStep15Result",
    "AceStep15Runtime",
    "AceStep15Settings",
    "Snapshot",
    "create_runtime",
    "select_runtime",
]

RUNTIMES = ("torch",)
TORCH_DEVICES = ("cuda", "mps", "cpu")
INSTALL_HINT = "pip install 'abstractmusic[acestep15]'"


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
    """Choose `(runtime, device)` without importing a model runtime. One runtime exists,
    torch; the device may be `auto` (CUDA, then MPS, then CPU), `cuda`, `cuda:N`, `mps` or `cpu`."""

    wanted = str(runtime or "auto").strip().lower()
    dev = str(device or "auto").strip().lower()
    if wanted not in ("auto",) + RUNTIMES:
        raise ValueError(f"Unknown ACE-Step 1.5 runtime {runtime!r}; use one of: auto, torch.")
    if dev == "mps:0":
        dev = "mps"
    if dev == "gpu":
        dev = "auto"
    if dev not in ("auto",) + TORCH_DEVICES and not re.fullmatch(r"cuda:\d+", dev):
        raise ValueError(f"Unknown device {device!r}; use one of: auto, cuda, cuda:N, mps, cpu.")
    if not _has_module("torch"):
        raise OptionalDependencyMissingError(f"Optional dependency missing: torch. Install via: {INSTALL_HINT}")
    return "torch", dev


def create_runtime(snapshot: Snapshot, *, runtime: str = "auto", device: str = "auto", dtype: str = "auto", **options: Any) -> AceStep15Runtime:
    """Build (without loading weights) the runtime selected by `select_runtime`."""

    _, dev = select_runtime(runtime, device)
    from .torch_runtime import TorchAceStep15Runtime

    return TorchAceStep15Runtime(snapshot, device=dev, dtype=dtype, **options)
