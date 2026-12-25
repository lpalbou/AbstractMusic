"""Findings of the adversarial review of the AbstractCore integration (2026-12-25): each test
is the reproduction that failed before its fix."""

import pytest

from abstractmusic.capabilities import decide_request
from abstractmusic.errors import MusicConfigError, MusicRequestError
from abstractmusic.model_capabilities import default_registry
from abstractmusic.types import GeneratedAsset, MusicBackendCapabilities


class _Registry:
    def __init__(self):
        self.factories = {}

    def register_music_backend(self, *, backend_id, factory, **kw):
        self.factories[backend_id] = factory


class _Owner:
    def __init__(self, config=None):
        self.config = dict(config or {})


class _FakeBackend:
    """Stands in for a local backend: records the request, loads nothing."""

    def __init__(self, model_id, backend_id):
        self.model_id, self.backend_id, self.requests = model_id, backend_id, []

    def get_capabilities(self):
        return MusicBackendCapabilities(model_id=self.model_id, model_capabilities=default_registry().capabilities(self.model_id))

    def generate_audio(self, request):
        self.requests.append(request)
        return GeneratedAsset(data=b"RIFF" + b"\0" * 40, mime_type="audio/wav", metadata={"backend": self.backend_id})


def _capability(backend_id, config=None, fake=None):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    registry = _Registry()
    plugin.register(registry)
    cap = registry.factories[backend_id](_Owner(config))
    if fake is not None:
        cap._backend = fake
    return cap


@pytest.mark.unit
@pytest.mark.parametrize("kwargs", [{"seconds": "ten"}, {"seconds": True}, {"seconds": 20, "duration_s": 30}, {"duration_s": -1}])
def test_a_length_that_is_not_a_positive_number_is_a_refused_request_not_a_failed_generation(kwargs):
    fake = _FakeBackend("ACE-Step/Ace-Step1.5", "abstractmusic:acestep15")
    with pytest.raises(MusicRequestError) as info:
        _capability("abstractmusic:acestep15", fake=fake).t2m("a song", planning=False, **kwargs)
    assert info.value.request_refused is True and not fake.requests


@pytest.mark.unit
def test_a_host_configured_length_the_model_cannot_make_is_the_hosts_refusal_naming_the_key():
    fake = _FakeBackend("ACE-Step/Ace-Step1.5", "abstractmusic:acestep15")  # makes 10 to 600 s
    with pytest.raises(MusicConfigError, match="config key music_duration_s=5: ACE-Step/Ace-Step1.5 makes at least 10 s"):
        _capability("abstractmusic:acestep15", {"music_duration_s": 5}, fake=fake).t2m("a song", planning=False)
    assert not fake.requests
    # The request's own length is the request's business: the model's check applies.
    with pytest.raises(MusicRequestError, match="requested 5 s"):
        _capability("abstractmusic:acestep15", {"music_duration_s": 30}, fake=fake).t2m("a song", planning=False, seconds=5)


@pytest.mark.unit
def test_lyrics_to_music_names_the_models_that_sing_and_their_providers():
    registry = default_registry()
    singers = {spec.id for spec in registry.list_models(task="lyrics_to_music")}
    assert {"ACE-Step/Ace-Step1.5", "HeartMuLa/HeartMuLa-oss-3B-happy-new-year", "AbstractFramework/minimax-music3-8bit", "elevenlabs/music_v1"} <= singers
    assert "stabilityai/stable-audio-3-small-sfx" not in singers
    assert registry.get("ACE-Step/Ace-Step1.5").effective_tasks == ("text_to_music", "lyrics_to_music")
    cap = _capability("abstractmusic:elevenlabs-music")  # remote: listed without weights
    records = cap.list_models(task="lyrics_to_music")
    assert records and all("lyrics_to_music" in r["tasks"] for r in records)
    assert [op["task"] for op in cap.list_operations(task="lyrics_to_music")] == ["lyrics_to_music"]


@pytest.mark.unit
def test_the_acestep_backend_reads_the_guidance_scale_keys():
    from abstractmusic.integrations import abstractcore_plugin as plugin

    cap = _capability("abstractmusic:acestep", {"music_acestep_guidance_scale": 3.0, "music_guidance_scale": 2.0})
    backend = cap._build_backend_for_model("ACE-Step/acestep-v15-xl-sft-diffusers")
    assert backend._config.guidance_scale == 3.0
    sources = plugin._settings_sources(cap._owner, "acestep", [])
    assert sources["guidance_scale"] == "per-backend config key music_acestep_guidance_scale"
    with pytest.raises(MusicConfigError, match="config key music_guidance_scale"):
        _capability("abstractmusic:acestep", {"music_guidance_scale": "high"})._build_backend_for_model("ACE-Step/acestep-v15-xl-sft-diffusers")


@pytest.mark.unit
def test_a_language_code_the_model_lists_is_accepted_as_written():
    block = default_registry().capabilities("ACE-Step/Ace-Step1.5")
    assert "yue" in block.inputs.vocal_language.values
    for value in ("yue", "Cantonese", "fr", "French"):
        decision = decide_request(block, {"prompt": "x", "lyrics": "la", "vocal_language": value})
        assert not decision.refused, (value, decision.refusals)
    assert decide_request(block, {"prompt": "x", "lyrics": "la", "vocal_language": "klingon"}).refused


@pytest.mark.unit
def test_the_generic_diffusers_capability_refuses_lyrics_instead_of_folding_them_into_the_prompt():
    fake = _FakeBackend("ACE-Step/acestep-v15-xl-turbo-diffusers", "abstractmusic:diffusers")

    class _Generic(_FakeBackend):
        def get_capabilities(self):
            return MusicBackendCapabilities(model_id=self.model_id, model_capabilities=default_registry().generic_capabilities("diffusers"))

    fake = _Generic("someone/any-audio-pipeline", "abstractmusic:diffusers")
    with pytest.raises(MusicRequestError, match="has no lyrics input"):
        _capability("abstractmusic:diffusers", {"music_model_id": "someone/any-audio-pipeline"}, fake=fake).t2m("calm piano", lyrics="la la la", planning=False)
    assert not fake.requests


@pytest.mark.unit
def test_a_host_configuration_key_sent_as_a_request_field_is_refused_before_any_model_loads():
    fake = _FakeBackend("ACE-Step/Ace-Step1.5", "abstractmusic:acestep15")
    cap = _capability("abstractmusic:acestep15", fake=fake)
    with pytest.raises(MusicRequestError, match="`music_duration_s` is a host configuration key"):
        cap.t2m("x", music_duration_s=20)
    assert fake.requests == []


@pytest.mark.unit
def test_a_missing_runtime_error_carries_the_dependency_missing_contract():
    from abstractmusic.errors import OptionalDependencyMissingError

    error = OptionalDependencyMissingError("Optional dependency missing (or failed to import): torch.")
    assert error.dependency_missing is True and getattr(error, "request_refused", False) is False
