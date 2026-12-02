"""
AbstractMusic errors.

This module is intentionally dependency-light.
"""

from __future__ import annotations


class AbstractMusicError(RuntimeError):
    """Base class for AbstractMusic errors."""

    #: The contract hosts read (AbstractCore's capability contract): True on an error that
    #: refuses the request as asked, so the caller must change the request or the settings.
    #: A host answers it as a client error and never retries it. False: generation failed.
    request_refused: bool = False


class OptionalDependencyMissingError(AbstractMusicError):
    """Raised when an optional dependency is missing or failed to import."""


class BackendNotConfiguredError(AbstractMusicError):
    """Raised when no backend is configured on a manager/capability."""


class CapabilityNotSupportedError(AbstractMusicError):
    """Raised when a backend does not support a requested operation/parameter."""

    request_refused = True


class UnknownModelError(AbstractMusicError):
    """Raised when a model id is not present in the capability registry."""

    request_refused = True


class MusicConfigError(AbstractMusicError, ValueError):
    """A host configuration value or environment variable that cannot be used as given
    (unparseable, out of range); the message names the key or variable."""

    request_refused = True
    #: Who named the refused value, for hosts: a setting of the host, not the request.
    named_by = "host"


class MusicRequestError(CapabilityNotSupportedError, ValueError):
    """A request value this package refuses (out of range, unrecognised, contradictory).

    A package error (`AbstractMusicError`) that is also a `ValueError`; the CLI reports
    it as a one-line usage error (exit status 2).
    """


class DeviceRunError(AbstractMusicError):
    """A generation failed on the device that was selected; nothing was retried elsewhere."""


class AceMusicEndpointRetiredError(AbstractMusicError):
    """The server at the configured base URL has retired the ACE-Step chat-completions API."""

    request_refused = True  # the configured base URL must change; a retry cannot succeed
