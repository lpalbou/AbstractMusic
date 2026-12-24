"""One backend per engine kind, built the way a Python caller would build it.

`make_manager` is the whole "how do I construct a backend" demonstration: a config dataclass
per engine, `model_id` from the registry, `local_files_only=False` only when the user asked
for a download (large weights are never fetched unasked), and `MusicManager(backend=...)`.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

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
    kind = str(backend_kind).strip().lower()
    local_only = not allow_download

    if kind == "acestep15":
        from ..backends.acestep15 import AceStep15Backend, AceStep15BackendConfig

        return MusicManager(backend=AceStep15Backend(config=AceStep15BackendConfig(
            model_id=model_id, local_files_only=local_only, progress=progress)))
    if kind == "heartmula":
        from ..backends.heartmula import HeartMuLaBackend, HeartMuLaBackendConfig

        return MusicManager(backend=HeartMuLaBackend(config=HeartMuLaBackendConfig(
            model_id=model_id, local_files_only=local_only, progress=progress)))
    if kind == "minimax-music3":
        from ..backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

        return MusicManager(backend=MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(
            model_id=model_id, local_files_only=local_only, progress=progress)))
    if kind == "acestep":
        from ..backends.acestep import AceStepBackend, AceStepBackendConfig

        return MusicManager(backend=AceStepBackend(config=AceStepBackendConfig(model_id=model_id, local_files_only=local_only)))
    if kind == "stable-audio-3":
        from ..backends.stable_audio_3 import StableAudio3Backend, StableAudio3BackendConfig

        return MusicManager(backend=StableAudio3Backend(config=StableAudio3BackendConfig(model_id=model_id, local_files_only=local_only)))
    if kind == "stable-audio":
        from ..backends.stable_audio import StableAudioBackend, StableAudioBackendConfig

        return MusicManager(backend=StableAudioBackend(config=StableAudioBackendConfig(model_id=model_id, local_files_only=local_only)))
    if kind == "musicgen":
        from ..backends.musicgen import MusicGenBackend, MusicGenBackendConfig

        # Transformers fetches a missing checkpoint itself: the page offers this model only once
        # it is in the cache or the user asked for the download.
        return MusicManager(backend=MusicGenBackend(config=MusicGenBackendConfig(model_id=model_id)))
    if kind == "diffusers":
        from ..backends.diffusers_audio import DiffusersAudioBackend, DiffusersAudioBackendConfig

        return MusicManager(backend=DiffusersAudioBackend(config=DiffusersAudioBackendConfig(model_id=model_id, local_files_only=local_only)))
    if kind == "elevenlabs":
        from ..backends.elevenlabs_music import ElevenLabsMusicBackend, ElevenLabsMusicBackendConfig

        key = api_key or credential("ELEVENLABS_API_KEY")
        if not key:
            raise MusicConfigError("ElevenLabs needs an API key: paste one in the page or set ELEVENLABS_API_KEY.")
        return MusicManager(backend=ElevenLabsMusicBackend(config=ElevenLabsMusicBackendConfig(api_key=key)))
    if kind == "acemusic":
        from ..backends.acemusic import AceMusicBackend, AceMusicBackendConfig

        if not base_url:
            raise MusicConfigError("ACE Music needs the URL of a self-hosted ACE-Step API server (the hosted API is retired).")
        return MusicManager(backend=AceMusicBackend(config=AceMusicBackendConfig(
            base_url=base_url, api_key=api_key or credential("ACEMUSIC_API_KEY"))))
    raise MusicConfigError(f"No backend for engine {backend_kind!r}.")


__all__ = ["credential", "make_manager"]
