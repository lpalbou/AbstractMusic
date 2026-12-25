"""One backend per engine kind, built the way a Python caller would build it.

`make_manager` is the whole "how do I construct a backend" demonstration, driven by the engine
table (`abstractmusic.engines`): the engine's config dataclass, `model_id` from the registry,
`local_files_only=False` only when the user asked for a download (large weights are never
fetched unasked), the credential a remote engine needs, and `MusicManager(backend=...)`.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Callable, Optional

from ..engines import engine, load_backend
from ..errors import MusicConfigError
from ..music_manager import MusicManager

Progress = Callable[[str, int, int], None]


def credential(*names: str) -> Optional[str]:
    """The first credential set among `names` (environment variables hold credentials only)."""

    for name in names:
        value = os.environ.get(str(name), "").strip()
        if value:
            return value
    return None


def make_manager(
    backend_kind: str,
    model_id: str,
    *,
    allow_download: bool = False,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    progress: Optional[Progress] = None,
) -> MusicManager:
    spec = engine(backend_kind)
    if spec is None:
        raise MusicConfigError(f"No backend for engine {backend_kind!r}.")
    Backend, Config = load_backend(spec.name)
    fields = {f.name for f in dataclasses.fields(Config)}
    kwargs: dict[str, Any] = {}
    if "model_id" in fields:
        kwargs["model_id"] = model_id
    if "local_files_only" in fields:
        # A backend without the field (MusicGen) lets its library fetch a missing checkpoint: the
        # page offers that model only once it is in the cache or the user asked for the download.
        kwargs["local_files_only"] = not allow_download
    if "progress" in fields and progress is not None:
        kwargs["progress"] = progress
    if spec.remote:
        key = api_key or credential(*spec.credentials)
        if "api_key" in spec.needs and not key:
            raise MusicConfigError(f"{spec.title} needs an API key: paste one in the page or set {spec.credentials[0]}.")
        if "base_url" in spec.needs and not base_url:
            raise MusicConfigError(f"{spec.title} needs the URL of a self-hosted ACE-Step API server (the hosted API is retired).")
        if key:
            kwargs["api_key"] = key
        if base_url:
            kwargs["base_url"] = base_url
    return MusicManager(backend=Backend(config=Config(**kwargs)))


__all__ = ["credential", "make_manager"]
