"""
AbstractMusic.

Local-first text-to-music / text-to-audio primitives intended to integrate with
AbstractCore via the capability plugin system (`abstractcore.capabilities_plugins`).
"""

from __future__ import annotations

from ._version import __version__
from .model_capabilities import MusicModelCapabilitiesRegistry
from .music_manager import MusicManager
from .types import MusicCompositionPlan, MusicSectionPlan

__all__ = [
    "__version__",
    "MusicManager",
    "MusicModelCapabilitiesRegistry",
    "MusicCompositionPlan",
    "MusicSectionPlan",
]
