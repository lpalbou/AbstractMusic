"""
AbstractMusic backend implementations.
"""

from __future__ import annotations

from .base_backend import MusicBackend

__all__ = [
    "MusicBackend",
    "AceMusicBackend",
    "AceMusicBackendConfig",
    "ElevenLabsMusicBackend",
    "ElevenLabsMusicBackendConfig",
    "AceStepBackend",
    "AceStepBackendConfig",
    "DiffusersAudioBackend",
    "DiffusersAudioBackendConfig",
    "MusicGenBackend",
    "MusicGenBackendConfig",
    "StableAudioBackend",
    "StableAudioBackendConfig",
    "StableAudio3Backend",
    "StableAudio3BackendConfig",
    "MiniMaxMusic3Backend",
    "MiniMaxMusic3BackendConfig",
    "HeartMuLaBackend",
    "HeartMuLaBackendConfig",
    "AceStep15Backend",
    "AceStep15BackendConfig",
    "MossSoundEffectBackend",
    "MossSoundEffectBackendConfig",
]


def __getattr__(name: str):
    """Backend and config classes import on first use, through the engine table, so importing
    this package pulls no runtime (Torch, Diffusers, ...)."""

    import importlib

    from ..engines import ENGINES

    for spec in ENGINES:
        if name in {spec.backend_class, spec.config_class}:
            return getattr(importlib.import_module(spec.module), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
