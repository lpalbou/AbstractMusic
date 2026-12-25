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
    """Raised when an optional dependency is missing or failed to import.

    `dependency_missing` is the contract a host reads (AbstractCore answers 501, "not part
    of this install", instead of a server failure)."""

    dependency_missing = True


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


class ModelWeightsMissingError(AbstractMusicError):
    """The weights of the model a request would run are not (completely) on this machine, and
    this package does not fetch them unasked.

    Deterministic: retrying cannot succeed until the weights are downloaded (an explicit
    request) or another model is named, so it refuses the request (`request_refused`); the
    refused value is the machine's state, set on the host, not a field of the request
    (`named_by = "host"`, `named_by_source = "weights"`: a host can tell this refusal from any
    other and offer the download).
    """

    request_refused = True
    named_by = "host"
    named_by_source = "weights"


def explicit_download_ways(backend: str, model_id: str) -> str:
    """The ways an explicit download of `model_id` for `backend` (a short backend name such as
    `minimax-music3`) can be asked for, as one sentence for an error message."""

    return (
        f"the AbstractMusic CLI with --download (abstractmusic --backend {backend} --model-id {model_id} "
        f"--download t2m ...), Python local_files_only=False on the backend config, or an AbstractCore that "
        f"downloads declared models: abstractcore models download {backend} {model_id}"
    )
