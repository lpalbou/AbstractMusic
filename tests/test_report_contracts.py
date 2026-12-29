"""Two contracts every surface honours.

The model report: a result names the model that ran (`model_id`, the backend's capabilities'
id) and who named it (`model_id_source`: `request`, `host_config` or `backend_default`, the
`MODEL_ID_SOURCES` vocabulary), on every shipped backend, through MusicManager, the CLI and the
AbstractCore plugin, consistently with the plugin's `settings_sources`.

The refusal contract: a refusal carries `request_refused`, `named_by` ("request" or "host") and
`named_by_source` (the request field or the host key), set where the refusal is raised."""

from __future__ import annotations

import argparse
import dataclasses
import io
import wave

import pytest

import abstractmusic.backends as backends
from abstractmusic.errors import AbstractMusicError, MusicConfigError, MusicRequestError
from abstractmusic.model_capabilities import default_registry
from abstractmusic.music_manager import MODEL_ID_SOURCES, MusicManager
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


def _bare_generate(self, request):
    """A backend's generation replaced by a fake that reports nothing about the model."""

    return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"backend": self.backend_id})


class FakeBackend:
    """A third-party-like backend reporting a registry model's block, and whatever `metadata`."""

    backend_id = "test:fake"

    def __init__(self, model_id=MINIMAX, *, metadata=None, capabilities=True):
        self.model_id = model_id
        self.metadata = dict(metadata or {"backend": "test:fake"})
        self.requests = []
        if not capabilities:
            self.get_capabilities = None  # the protocol's default: a backend reporting none

    def get_capabilities(self):
        block = default_registry().capabilities(self.model_id)
        return MusicBackendCapabilities(
            supported_tasks=tuple(block.tasks), output_formats=tuple(block.output.formats),
            model_id=self.model_id, model_capabilities=block,
        )  # fmt: skip

    def generate_audio(self, request):
        self.requests.append(request)
        return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata=dict(self.metadata))


class _Registry:
    def __init__(self):
        self.factories = {}

    def register_music_backend(self, *, backend_id, factory, **kw):
        self.factories[backend_id] = factory


class _Owner:
    def __init__(self, config=None):
        self.config = dict(config or {})


def _capability(backend_id: str, config=None):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    registry = _Registry()
    plugin.register(registry)
    return registry.factories[backend_id](_Owner(config))


# --------------------------------------------------------------------------- the model report


_SHIPPED = [n for n in backends.__all__ if n.endswith("Backend") and n != "MusicBackend"]


def _shipped_backend(name: str):
    """A shipped backend with its default configuration (nothing loaded; the generic Diffusers
    backend, which has no default checkpoint, gets one named)."""

    Backend, Config = getattr(backends, name), getattr(backends, name + "Config")
    kwargs = {}
    if Config.__dataclass_fields__.get("model_id") is not None and Config.__dataclass_fields__["model_id"].default is dataclasses.MISSING:
        kwargs["model_id"] = "cvssp/audioldm2"
    return Backend(config=Config(**kwargs))


#: The registry id a caller names for a backend whose capabilities use the service's own
#: short name (ElevenLabs); the generic Diffusers backend's checkpoint is no registry model, so
#: `MusicManager(model_id=...)` (a registry model by contract) has no name for it.
_REGISTRY_ID = {"ElevenLabsMusicBackend": "elevenlabs/music_v1", "DiffusersAudioBackend": None}


@pytest.mark.unit
@pytest.mark.parametrize("name", _SHIPPED)
def test_every_shipped_backend_result_names_the_model_that_ran_and_who_named_it(name, monkeypatch):
    """The manager's report, from the backend's capabilities: the model that ran, and
    `backend_default` when nothing above the backend named it, `request` when the caller did."""

    backend = _shipped_backend(name)
    running = backend.get_capabilities().model_id
    assert running, name
    monkeypatch.setattr(type(backend), "generate_audio", _bare_generate)
    meta = MusicManager(backend=backend).generate_audio("x", planning=False).metadata
    assert (meta["model_id"], meta["model_id_source"]) == (running, "backend_default"), name
    named = _REGISTRY_ID.get(name, running)
    if named is not None:
        meta = MusicManager(backend=backend, model_id=named).generate_audio("x", planning=False).metadata
        assert (meta["model_id"], meta["model_id_source"]) == (running, "request"), name


@pytest.mark.unit
def test_the_vocabulary_is_the_one_duration_and_format_sources_use():
    assert MODEL_ID_SOURCES == ("request", "host_config", "backend_default")


@pytest.mark.unit
def test_a_third_party_backend_reporting_nothing_gets_model_id_from_its_capabilities():
    meta = MusicManager(backend=FakeBackend(MOSS)).generate_audio("x").metadata
    assert (meta["model_id"], meta["model_id_source"]) == (MOSS, "backend_default")
    # Without capabilities: the caller's model, else what the backend wrote.
    named = MusicManager(backend=FakeBackend(MOSS, capabilities=False), model_id=MOSS).generate_audio("x").metadata
    assert (named["model_id"], named["model_id_source"]) == (MOSS, "request")
    own = FakeBackend(MOSS, capabilities=False, metadata={"backend": "test:fake", "model": "their/model"})
    meta = MusicManager(backend=own).generate_audio("x").metadata
    assert (meta["model_id"], meta["model"], meta["model_id_source"]) == ("their/model", "their/model", "backend_default")


@pytest.mark.unit
def test_model_id_source_is_the_managers_not_a_backends():
    """Who named the model is known to the manager and the surfaces above it, never to a
    backend: a backend's value for the key is not what the result says."""

    for theirs in ("host_config", "response", "configured"):
        meta = MusicManager(backend=FakeBackend(MOSS, metadata={"model_id_source": theirs})).generate_audio("x").metadata
        assert meta["model_id_source"] == "backend_default", theirs
        meta = MusicManager(backend=FakeBackend(MOSS, metadata={"model_id_source": theirs}), model_id=MOSS).generate_audio("x").metadata
        assert meta["model_id_source"] == "request", theirs


@pytest.mark.unit
def test_a_backend_reporting_a_model_other_than_the_one_it_declares_is_an_error():
    """The declared capabilities say which model runs; a result naming another ran a model the
    backend does not declare: the forbidden substitution, said even after generation."""

    backend = FakeBackend(MOSS, metadata={"backend": "test:fake", "model_id": MINIMAX})
    with pytest.raises(AbstractMusicError, match=f"declares model '{MOSS}' in its capabilities and reports model_id='{MINIMAX}'"):
        MusicManager(backend=backend).generate_audio("x")
    # The same id, or no report, agrees; a `model` key is the backend's own wording and stays.
    meta = MusicManager(backend=FakeBackend(MOSS, metadata={"model_id": MOSS, "model": "/weights/moss"})).generate_audio("x").metadata
    assert (meta["model_id"], meta["model"]) == (MOSS, "/weights/moss")


@pytest.mark.unit
def test_a_backends_own_model_key_stays_as_written():
    meta = MusicManager(backend=FakeBackend(MOSS, metadata={"model": MOSS, "model_id": MOSS})).generate_audio("x").metadata
    assert meta["model"] == MOSS and meta["model_id"] == MOSS


@pytest.mark.unit
def test_the_cli_records_a_model_the_command_named_as_the_request():
    from abstractmusic import cli

    mm = MusicManager(backend=FakeBackend(MOSS))
    _data, meta, _wall = cli._generate_asset(argparse.Namespace(model_id=MOSS), mm, "x", planning=False)
    assert (meta["model_id"], meta["model_id_source"]) == (MOSS, "request")
    _data, meta, _wall = cli._generate_asset(argparse.Namespace(model_id=None), mm, "x", planning=False)
    assert (meta["model_id"], meta["model_id_source"]) == (MOSS, "backend_default")


@pytest.mark.unit
@pytest.mark.parametrize(
    "config, request_model, source, setting",
    [
        ({}, None, "backend_default", "backend default"),
        ({}, MOSS, "request", "request"),
        ({"music_model_id": MOSS}, None, "host_config", "shared config key music_model_id"),
        ({"music_moss_model_id": MOSS}, None, "host_config", "per-backend config key music_moss_model_id"),
        ({"music_model_id": MOSS}, MOSS, "request", "request"),
    ],
)
def test_the_plugin_says_who_named_the_model_consistently_with_settings_sources(monkeypatch, config, request_model, source, setting):
    from abstractmusic.backends.moss_soundeffect import MossSoundEffectBackend

    monkeypatch.setattr(MossSoundEffectBackend, "generate_audio", _bare_generate)
    cap = _capability("abstractmusic:moss-soundeffect", config)
    kwargs = {"model": request_model} if request_model else {}
    out = cap.t2m("a door", planning=False, **kwargs)
    assert out.metadata["model_id"] == MOSS
    assert out.metadata["model_id_source"] == source
    assert out.metadata["settings_sources"]["model_id"] == setting


@pytest.mark.unit
def test_the_plugin_reads_a_remote_services_model_setting(monkeypatch):
    from abstractmusic.backends.elevenlabs_music import ElevenLabsMusicBackend

    monkeypatch.setattr(ElevenLabsMusicBackend, "generate_audio", _bare_generate)
    cap = _capability("abstractmusic:elevenlabs-music", {"music_elevenlabs_api_key": "k", "music_elevenlabs_model": "music_v1"})
    out = cap.t2m("a song", planning=False)
    assert (out.metadata["model_id"], out.metadata["model_id_source"]) == ("music_v1", "host_config")
    assert out.metadata["settings_sources"]["model"] == "per-backend config key music_elevenlabs_model"
    out = cap.t2m("a song", planning=False, model="music_v1")
    assert out.metadata["model_id_source"] == "request" and out.metadata["settings_sources"]["model"] == "request"


@pytest.mark.unit
def test_an_injected_backend_runs_the_hosts_model():
    backend = FakeBackend(MOSS)
    cap = _capability("abstractmusic:moss-soundeffect", {"music_backend_instance": backend})
    out = cap.t2m("a door", planning=False)
    assert (out.metadata["model_id"], out.metadata["model_id_source"]) == (MOSS, "host_config")
    assert out.metadata["settings_sources"] == {
        "backend": "injected by the host: its settings are the host's",
        "duration_s": "model default (registry)",
    }
    assert cap.t2m("a door", planning=False, model=MOSS).metadata["model_id_source"] == "request"


@pytest.mark.unit
def test_a_blank_model_in_the_request_names_none(monkeypatch):
    from abstractmusic.backends.moss_soundeffect import MossSoundEffectBackend

    monkeypatch.setattr(MossSoundEffectBackend, "generate_audio", _bare_generate)
    out = _capability("abstractmusic:moss-soundeffect").t2m("a door", planning=False, model="")
    assert out.metadata["model_id_source"] == "backend_default" and out.metadata["settings_sources"]["model_id"] == "backend default"


# --------------------------------------------------------------------------- the refusal contract


def _refusal(exc_type, call):
    with pytest.raises(exc_type) as info:
        call()
    error = info.value
    assert error.request_refused is True
    return error


@pytest.mark.unit
def test_the_errors_carry_the_contract_at_their_definition():
    assert (MusicRequestError("x").named_by, MusicRequestError("x").named_by_source) == ("request", None)
    error = MusicRequestError("x", named_by="host", named_by_source="music_model_id")
    assert (error.named_by, error.named_by_source, str(error), isinstance(error, ValueError)) == ("host", "music_model_id", "x", True)
    error = MusicConfigError("y", named_by_source="music_duration_s")
    assert (error.named_by, error.named_by_source, error.request_refused) == ("host", "music_duration_s", True)
    assert (AbstractMusicError("z").request_refused, AbstractMusicError("z").named_by) == (False, None)


@pytest.mark.unit
def test_a_decision_refusal_names_the_request_field():
    from abstractmusic.capabilities import decide_request

    moss = default_registry().capabilities(MOSS)
    decision = decide_request(moss, {"task": "text_to_music", "prompt": "x"}, model_id=MOSS)
    assert decision.refusals[0].field == "task"
    error = decision.refusal_error()
    assert (error.named_by, error.named_by_source) == ("request", "task") and "does not do the task" in str(error)
    fields = {
        "lyrics": {"lyrics": "[Verse]\nla", "prompt": "x"},
        "duration_s": {"duration_s": 99, "prompt": "x"},
        "format": {"format": "ogg", "prompt": "x"},
        "bpm": {"bpm": 120, "prompt": "x"},
    }
    for field, request in fields.items():
        decision = decide_request(moss, request, model_id=MOSS)
        assert decision.refused and decision.refusals[0].field == field, (field, decision.refusals)


@pytest.mark.unit
def test_the_plugins_task_refusal_is_named_by_the_request():
    cap = _capability("abstractmusic:moss-soundeffect", {"music_backend_instance": FakeBackend(MOSS)})
    error = _refusal(MusicRequestError, lambda: cap.t2m("x", task="text_to_music"))
    assert (error.named_by, error.named_by_source) == ("request", "task")


@pytest.mark.unit
def test_a_model_named_elsewhere_is_named_by_the_request_or_by_the_host_key():
    cap = _capability("abstractmusic:moss-soundeffect", {"music_backend_instance": FakeBackend(MOSS)})
    error = _refusal(MusicRequestError, lambda: cap.t2m("x", model=MINIMAX))
    assert (error.named_by, error.named_by_source) == ("request", "model")
    assert f"names model '{MINIMAX}'" in str(error)
    # The same refusal about a host key names the key.
    for key in ("music_moss_model_id", "music_model_id"):
        cap = _capability("abstractmusic:moss-soundeffect", {key: MINIMAX})
        error = _refusal(MusicRequestError, lambda: cap.t2m("x", planning=False))
        assert (error.named_by, error.named_by_source) == ("host", key), key
        assert f"config key {key} = " in str(error)


@pytest.mark.unit
def test_a_host_length_the_model_cannot_make_is_named_by_its_key():
    """The plugin's own check against the model's block (an injected backend: the backend's
    configuration is the host's and checks nothing here)."""

    for key in ("music_duration_s", "music_moss_duration_s"):
        cap = _capability("abstractmusic:moss-soundeffect", {key: 60, "music_backend_instance": FakeBackend(MOSS)})
        error = _refusal(MusicConfigError, lambda: cap.t2m("x", planning=False))
        assert (error.named_by, error.named_by_source) == ("host", key), key
        assert "makes at most 30 s" in str(error)


@pytest.mark.unit
def test_a_setting_the_backends_own_configuration_refuses_names_the_one_key_in_play():
    """MOSS-SoundEffect's config refuses 60 s itself: with one host key set, that key is the
    refused value; with several, no single key can be named."""

    cap = _capability("abstractmusic:moss-soundeffect", {"music_duration_s": 60})
    error = _refusal(MusicConfigError, lambda: cap.t2m("x", planning=False))
    assert (error.named_by, error.named_by_source) == ("host", "music_duration_s")
    assert "duration_s must be between 0.1 and 30 seconds" in str(error) and "config key music_duration_s=60" in str(error)
    cap = _capability("abstractmusic:moss-soundeffect", {"music_duration_s": 60, "music_num_inference_steps": 8})
    error = _refusal(MusicConfigError, lambda: cap.t2m("x", planning=False))
    assert (error.named_by, error.named_by_source) == ("host", None)


@pytest.mark.unit
def test_an_unparseable_host_setting_is_named_by_its_key():
    cap = _capability("abstractmusic:moss-soundeffect", {"music_num_inference_steps": "many"})
    error = _refusal(MusicConfigError, lambda: cap.t2m("x", planning=False))
    assert (error.named_by, error.named_by_source) == ("host", "music_num_inference_steps")


@pytest.mark.unit
def test_the_plugins_request_field_refusals_name_their_field():
    cap = _capability("abstractmusic:moss-soundeffect", {"music_backend_instance": FakeBackend(MOSS)})
    assert _refusal(MusicRequestError, lambda: cap.t2m("x", seconds="abc")).named_by_source == "seconds"
    assert _refusal(MusicRequestError, lambda: cap.t2m("x", duration_s=-1)).named_by_source == "duration_s"
    # A refusal the manager decides names the field as it knows it; the answer names the key
    # the request sent: `seconds` for `duration_s`, `model_id` for `model`.
    error = _refusal(MusicRequestError, lambda: cap.t2m("x", seconds=99, planning=False))
    assert (error.named_by_source, "makes at most 30 s" in str(error)) == ("seconds", True)
    assert _refusal(MusicRequestError, lambda: cap.t2m("x", duration_s=99, planning=False)).named_by_source == "duration_s"
    assert _refusal(MusicRequestError, lambda: cap.t2m("x", model_id=MINIMAX)).named_by_source == "model_id"
    assert _refusal(MusicRequestError, lambda: cap.t2m("x", model=MINIMAX)).named_by_source == "model"
    # Two lengths that disagree: no single field is the one to change.
    assert _refusal(MusicRequestError, lambda: cap.t2m("x", seconds=3, duration_s=4)).named_by_source is None
    error = _refusal(MusicRequestError, lambda: cap.t2m("x", music_runtime="torch"))
    assert (error.named_by, error.named_by_source) == ("request", "music_runtime")
    error = _refusal(MusicRequestError, lambda: cap.t2m("x", planning=False, bpm=120))
    assert (error.named_by, error.named_by_source) == ("request", "bpm")


@pytest.mark.unit
def test_the_managers_own_refusals_name_their_field():
    backend = FakeBackend(MOSS)
    error = _refusal(MusicRequestError, lambda: MusicManager(backend=backend, model_id=MINIMAX).generate_audio("x"))
    assert error.named_by_source == "model_id"
    error = _refusal(MusicRequestError, lambda: MusicManager(backend=backend).generate_audio("x", planning="maybe"))
    assert error.named_by_source == "planning"
    error = _refusal(MusicRequestError, lambda: MusicManager(backend=backend).generate_audio("x", positive_styles=[1]))
    assert error.named_by_source == "positive_styles"


@pytest.mark.unit
def test_the_shared_request_checks_name_their_field():
    from abstractmusic.backends import _request_checks as checks
    from abstractmusic.types import AudioGenerationRequest

    assert _refusal(MusicRequestError, lambda: checks.parse_int("x", field="num_inference_steps", backend="b")).named_by_source == "num_inference_steps"
    assert _refusal(MusicRequestError, lambda: checks.parse_seed(-1, backend="b")).named_by_source == "seed"
    assert _refusal(MusicRequestError, lambda: checks.resolve_format("ogg", ("wav",), backend="b")).named_by_source == "format"
    one = AudioGenerationRequest(prompt="x", bpm=120)
    assert _refusal(MusicRequestError, lambda: checks.refuse_unsupported_fields(one, (), backend="b")).named_by_source == "bpm"
    two = AudioGenerationRequest(prompt="x", bpm=120, keyscale="C major")
    assert _refusal(MusicRequestError, lambda: checks.refuse_unsupported_fields(two, (), backend="b")).named_by_source is None


# --------------------------------------------------------------------------- residency records


@pytest.mark.unit
def test_a_residency_record_carries_the_models_own_task_never_a_constant():
    """`unload {"model": MOSS}` for a model that is not loaded answers the model's own task
    (`text_to_audio`), resolved by the manager's rule; a load without a task does the same; a
    model with no single own task, or unknown here, gets None."""

    cap = _capability("abstractmusic:moss-soundeffect")  # the real capability, no weights
    record = cap.unload_resident_model({"model": MOSS})
    assert (record["state"], record["task"]) == ("not_loaded", "text_to_audio")
    assert cap.unload_resident_model({})["task"] == "text_to_audio"  # this capability's own model
    assert cap.unload_resident_model({"model": "nobody/knows-this-model"})["task"] is None
    assert cap.unload_resident_model({"model": MOSS, "task": "text_to_audio"})["task"] == "text_to_audio"
    failed = cap.load_resident_model({})  # no weights on this machine: a failed record, with the model's task
    assert failed["state"] == "failed" and failed["task"] == "text_to_audio"
    assert cap._own_task(MINIMAX) == "text_to_music"


@pytest.mark.unit
def test_a_remote_load_record_names_the_services_own_task_not_an_empty_string():
    cap = _capability("abstractmusic:elevenlabs-music", {"music_elevenlabs_api_key": "k"})
    record = cap.load_resident_model({"provider": "abstractmusic:elevenlabs-music"})
    assert (record["state"], record["task"]) == ("stateless", "text_to_music")
    assert cap.unload_resident_model({})["task"] == "text_to_music"
    for record in cap.list_loaded_models():
        assert record.get("task") != ""
