"""
AbstractMusic errors.

This module is intentionally dependency-light.
"""

from __future__ import annotations


class AbstractMusicError(RuntimeError):
    """Base class for AbstractMusic errors."""


class OptionalDependencyMissingError(AbstractMusicError):
    """Raised when an optional dependency is missing or failed to import."""


class BackendNotConfiguredError(AbstractMusicError):
    """Raised when no backend is configured on a manager/capability."""


class CapabilityNotSupportedError(AbstractMusicError):
    """Raised when a backend does not support a requested operation/parameter."""


class UnknownModelError(AbstractMusicError):
    """Raised when a model id is not present in the capability registry."""


class MusicConfigError(AbstractMusicError, ValueError):
    """A host configuration value or environment variable that cannot be used as given
    (unparseable, out of range); the message names the key or variable."""
