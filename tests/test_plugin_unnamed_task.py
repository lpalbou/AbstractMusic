"""A request that names no task runs the model's own task (`MusicManager.resolved_task`, the one
rule): the AbstractCore plugin takes its text-planning decision and its load notes from that task,
never from a default of its own, so a sound-effect-only model (MOSS-SoundEffect) answers a host
request that names only the model."""

from __future__ import annotations

import io
import wave

import pytest

from abstractmusic.model_capabilities import default_registry
from abstractmusic.prompt_planner import MusicRequestError
from abstractmusic.types import GeneratedAsset, MusicBackendCapabilities

MOSS = "OpenMOSS-Team/MOSS-SoundEffect-v2.0"
MINIMAX = "MiniMaxAI/MiniMax-Music3"


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 80)
    return buf.getvalue()


class FakeBackend:
    """A backend reporting a registry model's block, that can be preloaded and says what it holds."""

    backend_id = "test:fake"

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.requests = []
        self.loaded = False

    def get_capabilities(self):
        block = default_registry().capabilities(self.model_id)
        return MusicBackendCapabilities(
            supported_tasks=tuple(block.tasks), output_formats=tuple(block.output.formats),
            model_id=self.model_id, model_capabilities=block,
        )  # fmt: skip

    def generate_audio(self, request):
        self.requests.append(request)
        return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"backend": "test:fake", "model_id": self.model_id})

    def preload(self):
        self.loaded = True

    def loaded_state(self):
        return {"model": self.model_id, "runtime": "fake"} if self.loaded else None


class _Registry:
    def __init__(self):
        self.factories = {}

    def register_music_backend(self, *, backend_id, factory, **kw):
        self.factories[backend_id] = factory


class _Owner:
    def __init__(self, config=None):
        self.config = dict(config or {})


def _capability(backend_id: str, backend: FakeBackend):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    registry = _Registry()
    plugin.register(registry)
    return registry.factories[backend_id](_Owner({"music_backend_instance": backend}))


@pytest.mark.unit
def test_resolved_task_is_the_managers_one_rule():
    from abstractmusic.music_manager import MusicManager

    assert MusicManager(backend=FakeBackend(MOSS)).resolved_task() == ("text_to_audio", "model_default")
    assert MusicManager(backend=FakeBackend(MINIMAX)).resolved_task() == ("text_to_music", "default")
    assert MusicManager(backend=FakeBackend(MINIMAX)).resolved_task("lyrics_to_music") == ("lyrics_to_music", "request")


@pytest.mark.unit
def test_a_sound_effect_model_runs_its_own_task_when_none_is_named():
    backend = FakeBackend(MOSS)
    cap = _capability("abstractmusic:moss-soundeffect", backend)
    out = cap.t2m("a door slams")  # no task, no planning flag: the host's planner mode (auto) applies to music only
    assert backend.requests[-1].prompt == "a door slams"
    assert out.metadata["task"] == "text_to_audio" and out.metadata["task_source"] == "model_default"
    assert "planner_backend" not in out.metadata, "a sound-effect prompt is not sent through the music text planner"
    assert [note["task"] for note in cap._load_notes.values()] == ["text_to_audio"]


@pytest.mark.unit
def test_a_music_model_runs_text_to_music_when_none_is_named():
    backend = FakeBackend(MINIMAX)
    cap = _capability("abstractmusic:minimax-music3", backend)
    out = cap.t2m("a calm piece", planning=False)
    assert out.metadata["task"] == "text_to_music" and out.metadata["task_source"] == "default"
    assert [note["task"] for note in cap._load_notes.values()] == ["text_to_music"]


@pytest.mark.unit
def test_a_named_task_the_model_does_not_do_is_refused_not_replaced():
    backend = FakeBackend(MOSS)
    cap = _capability("abstractmusic:moss-soundeffect", backend)
    with pytest.raises(MusicRequestError, match="does not do the task 'text_to_music'"):
        cap.t2m("x", task="text_to_music")
    assert backend.requests == []


@pytest.mark.unit
def test_a_load_that_names_no_task_records_the_models_own():
    backend = FakeBackend(MOSS)
    cap = _capability("abstractmusic:moss-soundeffect", backend)
    record = cap.load_resident_model({})
    assert record["state"] == "resident" and record["loaded_new"] is True
    assert record["task"] == "text_to_audio"
    assert cap.load_resident_model({"task": "sfx"})["task"] == "text_to_audio"
    assert cap.list_loaded_models()[0]["task"] == "text_to_audio"


class _Store:
    def __init__(self):
        self.calls = []

    def store(self, content, *, content_type=None, run_id=None, tags=None, artifact_id=None, **_kw):
        self.calls.append({"tags": dict(tags or {}), "content_type": content_type, "size": len(bytes(content))})
        return {"artifact_id": f"art-{len(self.calls)}"}


@pytest.mark.unit
def test_a_stored_artifact_is_tagged_with_the_task_that_ran():
    store = _Store()
    cap = _capability("abstractmusic:moss-soundeffect", FakeBackend(MOSS))
    cap.t2m("a door slams", artifact_store=store)  # no task named: the model's own
    assert store.calls[-1]["tags"]["task"] == "text_to_audio"
    cap = _capability("abstractmusic:minimax-music3", FakeBackend(MINIMAX))
    cap.t2m("a calm piece", artifact_store=store, planning=False)
    assert store.calls[-1]["tags"]["task"] == "text_to_music"
    cap.t2m("a calm piece", artifact_store=store, planning=False, task="lyrics_to_music", lyrics="[verse]\nla")
    assert store.calls[-1]["tags"]["task"] == "lyrics_to_music"
