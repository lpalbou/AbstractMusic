"""The packaged capabilities registry (462 model records) is parsed once per process: every
reader goes through `default_registry()`, so the AbstractCore plugin's discovery calls and the
generation path do not re-read the asset per call or per candidate backend."""

from __future__ import annotations

import pytest

from abstractmusic.model_capabilities import MusicModelCapabilitiesRegistry, default_registry
from abstractmusic.music_manager import MusicManager
from abstractmusic.types import GeneratedAsset, MusicBackendCapabilities

MOSS = "OpenMOSS-Team/MOSS-SoundEffect-v2.0"


class _Registry:
    def __init__(self):
        self.factories = {}

    def register_music_backend(self, *, backend_id, factory, **kw):
        self.factories[backend_id] = factory


class _Owner:
    def __init__(self, config=None):
        self.config = dict(config or {})


class _Backend:
    backend_id = "test:fake"

    def get_capabilities(self):
        return MusicBackendCapabilities(model_id=MOSS, model_capabilities=default_registry().capabilities(MOSS))

    def generate_audio(self, request):
        return GeneratedAsset(data=b"RIFF", mime_type="audio/wav", metadata={"backend": self.backend_id})


@pytest.mark.unit
def test_the_registry_asset_is_parsed_once_across_discovery_and_generation(monkeypatch):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    parses = []
    real_load = MusicModelCapabilitiesRegistry._load_default_data
    monkeypatch.setattr(MusicModelCapabilitiesRegistry, "_load_default_data", lambda self: parses.append(1) or real_load(self))
    default_registry.cache_clear()

    registry = _Registry()
    plugin.register(registry)
    capabilities = [factory(_Owner()) for factory in registry.factories.values()]
    assert len(capabilities) >= 10
    for _round in range(2):
        for cap in capabilities:
            cap.list_operations()
            cap.list_operations(task="text_to_audio")
    # The generation path: the plugin's manager and its task-aware default.
    cap = registry.factories["abstractmusic:moss-soundeffect"](_Owner({"music_backend_instance": _Backend()}))
    cap.t2m("a door", planning=False)
    MusicManager(backend=_Backend()).resolved_task(None)
    assert len(parses) == 1
    assert default_registry() is default_registry()
