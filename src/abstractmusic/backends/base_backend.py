"""
AbstractMusic backend interface.

Backends implement the actual inference/generation logic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Protocol, Sequence

from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities, ProviderModelInfo

if TYPE_CHECKING:  # pragma: no cover
    from ..capabilities import MusicModelCapabilities


def registry_block(model_id: Optional[str]) -> Optional["MusicModelCapabilities"]:
    """The registry's capability block for the model a backend runs; None when the
    registry does not list that id (its capabilities are then not established)."""

    from ..model_capabilities import model_capabilities_for

    return model_capabilities_for(model_id)


def generic_block(backend_kind: str) -> "MusicModelCapabilities":
    """The block of a backend that runs arbitrary checkpoints (what its code does)."""

    from ..model_capabilities import default_registry

    return default_registry().generic_capabilities(backend_kind)


class MusicBackend(Protocol):
    """Protocol for music/audio generation backends."""

    backend_id: str

    def get_capabilities(self) -> Optional[MusicBackendCapabilities]:
        """Return backend-level capability constraints, when known."""
        return None

    def list_provider_models(self, *, task: Optional[str] = None) -> Sequence[ProviderModelInfo]:
        """Return provider-advertised model entries, when available."""
        _ = task
        return ()

    def preload(self) -> None:
        """Best-effort: load model weights into memory."""
        return None

    def unload(self) -> None:
        """Best-effort: release model weights from memory."""
        return None

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset: ...


def run_before_load(holder: object) -> None:
    """Run (once) the callback a host set on a backend for the moment just before it loads
    weights (`set_before_load`): the AbstractCore plugin releases the previously resident
    checkpoint there, so a request refused earlier (its fields, its weights) never costs it."""

    hook = getattr(holder, "_before_load", None)
    if callable(hook):
        setattr(holder, "_before_load", None)
        hook()


def module_weights_bytes(*modules: object) -> Optional[int]:
    """The bytes of the parameters and buffers of torch modules (a pipeline's components, a
    model), or None when nothing countable is there. Reads tensors' sizes; loads nothing."""

    total, seen = 0, False
    for module in modules:
        components = getattr(module, "components", None)
        parts = list(components.values()) if isinstance(components, dict) else [module]
        for part in parts:
            for name in ("parameters", "buffers"):
                tensors = getattr(part, name, None)
                if not callable(tensors):
                    continue
                try:
                    for tensor in tensors():
                        total += int(tensor.numel()) * int(tensor.element_size())
                        seen = True
                except Exception:
                    continue
    return total if seen else None
