import pytest

from abstractmusic.types import GeneratedAsset, MusicBackendCapabilities
from abstractmusic.errors import AbstractMusicError, CapabilityNotSupportedError


class _StubBackend:
    backend_id = "stub"

    def generate_audio(self, request):
        return GeneratedAsset(data=b"wav-bytes", mime_type="audio/wav", metadata={"k": "v"})


class _CaptureBackend:
    backend_id = "capture"

    def __init__(self):
        self.last_request = None

    def get_capabilities(self):
        return MusicBackendCapabilities(
            supported_tasks=("text_to_music",),
            output_formats=("wav",),
            supports_lyrics=True,
            model_id="fake-model",
        )

    def generate_audio(self, request):
        self.last_request = request
        return GeneratedAsset(data=b"planned-wav", mime_type="audio/wav", metadata={"backend": "capture"})


class _RemoteCaptureBackend(_CaptureBackend):
    def get_capabilities(self):
        return MusicBackendCapabilities(
            supported_tasks=("text_to_music",),
            output_formats=("wav", "mp3", "flac"),
            supports_lyrics=True,
            supports_guidance_scale=True,
            model_id="remote-model",
        )

    def generate_audio(self, request):
        self.last_request = request
        return GeneratedAsset(data=b"remote-audio", mime_type=f"audio/{request.format}", metadata={"backend": "remote"})


class _WarmableBackend(_CaptureBackend):
    def __init__(self):
        super().__init__()
        self.preload_calls = 0
        self.unload_calls = 0

    def preload(self):
        self.preload_calls += 1

    def unload(self):
        self.unload_calls += 1

    def loaded_state(self):
        # What it holds: loaded by a preload, released by an unload.
        return {"model": "fake-model"} if self.preload_calls > self.unload_calls else None


class _DummyOwner:
    def __init__(self, config):
        self.config = dict(config)


class _HostContext:
    def __init__(self, service):
        self.text_generation = service


class _CoreLikeHostContext:
    def __init__(self, service):
        self._service = service

    @property
    def text(self):
        return self._service

    def service(self, name):
        if str(name) in {"text", "text_generation", "core_text", "abstractcore.text"}:
            return self._service
        raise KeyError(name)


class _OwnerWithHostTextService(_DummyOwner):
    def __init__(self, config, service):
        super().__init__(config)
        self.capability_host_context = _HostContext(service)


class _OwnerWithCoreLikeHostTextService(_DummyOwner):
    def __init__(self, config, service):
        super().__init__(config)
        self.capability_host_context = _CoreLikeHostContext(service)


class _FakeCoreTextService:
    def __init__(self):
        self.structured_calls = []

    def generate_structured(self, prompt, *, json_schema=None, system_prompt=None, purpose=None, metadata=None):
        self.structured_calls.append(
            {
                "prompt": prompt,
                "json_schema": json_schema,
                "system_prompt": system_prompt,
                "purpose": purpose,
                "metadata": metadata,
            }
        )
        return {
            "prompt": (
                "Original retro arcade space shooter battle cue with rapid synth bass, "
                "punchy drums, minor chord stabs, laser-like arpeggios, and no vocal melody."
            ),
            "lyrics": "[Instrumental]",
            "vocal_language": "en",
            "bpm": 150,
            "keyscale": "C minor",
            "timesignature": "4",
            "instrumental": True,
            "generated_fields": ["prompt", "lyrics", "bpm", "keyscale", "timesignature"],
            "confidence": 0.82,
        }


class _FakeCoreTextOnlyResult:
    text = '{"prompt": "text-only host planned synth battle cue", "lyrics": "[Instrumental]", "bpm": 148}'
    model = "fake-text-model"


class _FakeCoreTextOnlyService:
    def __init__(self):
        self.text_calls = []

    def generate_text(self, prompt, *, system_prompt=None, max_output_tokens=None, temperature=None, purpose=None, metadata=None):
        self.text_calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
                "purpose": purpose,
                "metadata": metadata,
            }
        )
        return _FakeCoreTextOnlyResult()


class _FakeCoreTextServiceWithoutJsonSchema:
    def __init__(self):
        self.structured_calls = []
        self.text_calls = []

    def generate_structured(self, prompt, *, json_schema=None, system_prompt=None, purpose=None, metadata=None):
        self.structured_calls.append(
            {
                "prompt": prompt,
                "json_schema": json_schema,
                "system_prompt": system_prompt,
                "purpose": purpose,
                "metadata": metadata,
            }
        )
        if json_schema is not None:
            raise ValueError("json_schema structured host text generation is not exposed by this service yet")
        return _FakeCoreTextOnlyResult()

    def generate_text(self, prompt, *, system_prompt=None, max_output_tokens=None, temperature=None, purpose=None, metadata=None):
        self.text_calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
                "purpose": purpose,
                "metadata": metadata,
            }
        )
        return _FakeCoreTextOnlyResult()


class _Registry:
    """A registry that resolves backends itself, as AbstractCore's does since 2.42.0: the plugin
    then leaves selection to it (the 2.41.0 guards have their own tests, with their own fakes,
    in test_plugin_selection_guards.py)."""

    def __init__(self):
        self.registrations = []

    def register_music_backend(self, **kwargs):
        self.registrations.append(dict(kwargs))

    def resolve_backend_id(self, capability, selector=None, **kwargs):
        return selector


class _ArtifactStore:
    def __init__(self):
        self.calls = []

    def store(self, content: bytes, *, content_type: str = "application/octet-stream", run_id=None, tags=None, artifact_id=None):
        self.calls.append(
            {
                "content": bytes(content),
                "content_type": str(content_type),
                "run_id": run_id,
                "tags": dict(tags) if isinstance(tags, dict) else tags,
                "artifact_id": artifact_id,
            }
        )
        return {"artifact_id": "a1"}


@pytest.mark.unit
def test_plugin_registers_backend_factory():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    assert len(reg.registrations) == 10
    backend_ids = {r["backend_id"] for r in reg.registrations}
    assert backend_ids == {
        "abstractmusic:acemusic",
        "abstractmusic:elevenlabs-music",
        "abstractmusic:acestep",
        "abstractmusic:stable-audio",
        "abstractmusic:stable-audio-3",
        "abstractmusic:minimax-music3",
        "abstractmusic:heartmula",
        "abstractmusic:acestep15",
        "abstractmusic:moss-soundeffect",
        "abstractmusic:diffusers",
    }
    priorities = {r["backend_id"]: r["priority"] for r in reg.registrations}
    # The hosted ACE Music API is retired: its capability is never the no-preference pick.
    assert priorities["abstractmusic:acemusic"] < min(v for k, v in priorities.items() if k != "abstractmusic:acemusic")
    assert sorted(priorities, key=priorities.get, reverse=True) == [
        "abstractmusic:acestep",
        "abstractmusic:acestep15",
        "abstractmusic:minimax-music3",
        "abstractmusic:heartmula",
        "abstractmusic:moss-soundeffect",
        "abstractmusic:stable-audio-3",
        "abstractmusic:stable-audio",
        "abstractmusic:diffusers",
        "abstractmusic:elevenlabs-music",
        "abstractmusic:acemusic",
    ]
    # A request that names no backend never leaves the machine: every remote capability
    # ranks below every local one.
    remote = {"abstractmusic:acemusic", "abstractmusic:elevenlabs-music"}
    assert max(priorities[b] for b in remote) < min(v for b, v in priorities.items() if b not in remote)
    assert all(callable(r["factory"]) for r in reg.registrations)


def _get_factory(reg: _Registry, backend_id: str):
    for r in reg.registrations:
        if r.get("backend_id") == backend_id:
            return r["factory"]
    raise KeyError(backend_id)


@pytest.mark.unit
def test_capability_t2m_returns_bytes_without_artifact_store():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")

    owner = _DummyOwner({"music_backend_instance": _StubBackend()})
    cap = factory(owner)
    out = cap.t2m("hello", format="wav")
    assert out == b"wav-bytes"


@pytest.mark.unit
def test_acemusic_capability_accepts_remote_formats_with_injected_backend():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acemusic")
    backend = _RemoteCaptureBackend()

    owner = _DummyOwner({"music_backend_instance": backend})
    cap = factory(owner)
    out = cap.t2m("hello", format="mp3", duration_s=20)

    assert out == b"remote-audio"
    assert backend.last_request.format == "mp3"
    assert backend.last_request.duration_s == 20


@pytest.mark.unit
def test_acemusic_capability_configures_remote_backend_without_hf_model_validation():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acemusic")

    owner = _DummyOwner(
        {
            "music_acemusic_api_key": "secret-token",
            "music_acemusic_base_url": "https://api.example.test",
            "music_acemusic_model": "provider-model-name",
            "music_acemusic_timeout_s": 12,
        }
    )
    cap = factory(owner)
    backend = cap._get_backend()

    assert backend.config.api_key == "secret-token"
    assert backend.config.base_url == "https://api.example.test"
    assert backend.config.model == "provider-model-name"
    assert backend.config.timeout_s == 12


@pytest.mark.unit
def test_elevenlabs_music_capability_configures_music_only_backend_without_hf_model_validation():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:elevenlabs-music")

    owner = _DummyOwner(
        {
            "music_elevenlabs_api_key": "secret-token",
            "music_elevenlabs_base_url": "https://api.example.test",
            "music_elevenlabs_model": "music_v1",
            "music_elevenlabs_output_format": "mp3_44100_128",
            "music_composition_mode": "plan",
            "music_elevenlabs_timeout_s": 12,
        }
    )
    cap = factory(owner)
    backend = cap._get_backend()

    assert backend.config.api_key == "secret-token"
    assert backend.config.base_url == "https://api.example.test"
    assert backend.config.model == "music_v1"
    assert backend.config.output_format == "mp3_44100_128"
    assert backend.config.composition_mode == "plan"
    assert backend.config.timeout_s == 12


@pytest.mark.unit
def test_capability_t2m_stores_when_artifact_store_provided():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")

    owner = _DummyOwner({"music_backend_instance": _StubBackend()})
    cap = factory(owner)

    store = _ArtifactStore()
    ref = cap.t2m("hello", format="wav", artifact_store=store, run_id="r1", tags={"foo": "bar"}, metadata={"m": 1})
    assert isinstance(ref, dict)
    assert ref.get("$artifact") == "a1"
    assert store.calls and store.calls[0]["content"] == b"wav-bytes"
    assert store.calls[0]["content_type"] == "audio/wav"
    assert store.calls[0]["run_id"] == "r1"
    assert store.calls[0]["tags"]["foo"] == "bar"


@pytest.mark.unit
def test_capability_rejects_non_wav_format():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")

    owner = _DummyOwner({"music_backend_instance": _StubBackend()})
    cap = factory(owner)
    with pytest.raises(CapabilityNotSupportedError):
        cap.t2m("hello", format="mp3")


@pytest.mark.unit
def test_capability_requires_model_id_when_not_injected():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:diffusers")

    owner = _DummyOwner({"music_backend": "diffusers"})
    cap = factory(owner)
    with pytest.raises(AbstractMusicError):
        cap.t2m("hello", format="wav")


@pytest.mark.unit
def test_capability_rejects_local_model_path():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:diffusers")

    owner = _DummyOwner({"music_backend": "diffusers", "music_model_id": "./local-model"})
    cap = factory(owner)
    with pytest.raises(AbstractMusicError, match="local filesystem path"):
        cap.t2m("hello", format="wav")


@pytest.mark.unit
def test_capability_uses_injected_text_planner_without_abstractcore_import():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")
    backend = _CaptureBackend()
    calls = []

    def planner(request):
        calls.append(dict(request))
        return {
            "prompt": "planned fantasy cue with brass theme",
            "lyrics": "[Instrumental]",
            "vocal_language": "en",
            "bpm": 96,
            "keyscale": "D minor",
            "timesignature": "4",
            "planner_backend": "host-text-planner",
            "generated_fields": ["prompt", "lyrics", "bpm"],
        }

    owner = _DummyOwner({"music_backend_instance": backend, "music_text_planner": planner})
    cap = factory(owner)
    out = cap.t2m("heroic fantasy", duration_s=30)

    assert out == b"planned-wav"
    assert calls and calls[0]["prompt"] == "heroic fantasy"
    assert backend.last_request.prompt == "planned fantasy cue with brass theme"
    assert backend.last_request.lyrics == "[Instrumental]"
    assert backend.last_request.vocal_language == "en"
    assert backend.last_request.bpm == 96
    assert backend.last_request.keyscale == "D minor"


@pytest.mark.unit
def test_capability_text_planner_mode_off_does_not_call_injected_planner():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")
    backend = _CaptureBackend()
    calls = []

    def planner(request):
        calls.append(dict(request))
        return {"prompt": "should not be used"}

    owner = _DummyOwner(
        {
            "music_backend_instance": backend,
            "music_text_planner": planner,
            "music_text_planner_mode": "off",
        }
    )
    cap = factory(owner)
    out = cap.t2m("raw user prompt", duration_s=30)

    assert out == b"planned-wav"
    assert calls == []
    assert backend.last_request.prompt == "raw user prompt"


@pytest.mark.unit
def test_capability_text_planner_required_mode_needs_provider():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")
    owner = _DummyOwner({"music_backend_instance": _CaptureBackend(), "music_text_planner_mode": "required"})
    cap = factory(owner)

    from abstractmusic.prompt_planner import MusicRequestError

    with pytest.raises(MusicRequestError, match="required"):
        cap.t2m("raw user prompt", duration_s=30)


@pytest.mark.unit
def test_capability_uses_abstractcore_host_text_service_for_planning():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")
    backend = _CaptureBackend()
    service = _FakeCoreTextService()
    owner = _OwnerWithHostTextService({"music_backend_instance": backend}, service)
    cap = factory(owner)
    store = _ArtifactStore()

    out = cap.t2m("game music of the space shooter rtype", duration_s=120, artifact_store=store)

    assert out["$artifact"] == "a1"
    assert out["metadata"]["planner_backend"] == "abstractcore-host-text-service"
    assert out["metadata"]["planner_confidence"] == 0.82
    assert store.calls and store.calls[0]["content"] == b"planned-wav"
    assert service.structured_calls
    call = service.structured_calls[0]
    assert call["purpose"] == "abstractmusic.text_planning"
    assert call["json_schema"]["required"] == ["prompt"]
    assert call["metadata"]["capability"] == "music"
    assert "space shooter" in call["prompt"]
    assert backend.last_request.prompt.startswith("Original retro arcade space shooter")
    assert backend.last_request.lyrics == "[Instrumental]"
    assert backend.last_request.vocal_language == "en"
    assert backend.last_request.bpm == 150
    assert backend.last_request.keyscale == "C minor"


@pytest.mark.unit
def test_capability_text_planner_mode_off_ignores_host_text_service():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")
    backend = _CaptureBackend()
    service = _FakeCoreTextService()
    owner = _OwnerWithHostTextService(
        {"music_backend_instance": backend, "music_text_planner_mode": "off"},
        service,
    )
    cap = factory(owner)

    out = cap.t2m("raw user prompt", duration_s=30)

    assert out == b"planned-wav"
    assert service.structured_calls == []
    assert backend.last_request.prompt == "raw user prompt"


@pytest.mark.unit
def test_capability_host_text_service_can_fall_back_to_json_text():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")
    backend = _CaptureBackend()
    service = _FakeCoreTextOnlyService()
    owner = _DummyOwner({"music_backend_instance": backend, "music_host_text_service": service})
    cap = factory(owner)
    store = _ArtifactStore()

    out = cap.t2m("space shooter boss stage", duration_s=60, artifact_store=store)

    assert out["$artifact"] == "a1"
    assert out["metadata"]["planner_backend"] == "abstractcore-host-text-service"
    assert out["metadata"]["planner_model"] == "fake-text-model"
    assert service.text_calls
    assert service.text_calls[0]["purpose"] == "abstractmusic.text_planning"
    assert backend.last_request.prompt == "text-only host planned synth battle cue"
    assert backend.last_request.lyrics == "[Instrumental]"
    assert backend.last_request.bpm == 148


@pytest.mark.unit
def test_capability_uses_core_like_host_context_text_service():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")
    backend = _CaptureBackend()
    service = _FakeCoreTextServiceWithoutJsonSchema()
    owner = _OwnerWithCoreLikeHostTextService({"music_backend_instance": backend}, service)
    cap = factory(owner)

    out = cap.t2m("space shooter boss stage", duration_s=60)

    assert out == b"planned-wav"
    assert service.structured_calls
    assert service.text_calls
    assert service.text_calls[0]["purpose"] == "abstractmusic.text_planning"
    assert backend.last_request.prompt == "text-only host planned synth battle cue"
    assert backend.last_request.lyrics == "[Instrumental]"


@pytest.mark.unit
def test_capability_exposes_truthful_backend_and_model_discovery_without_vendor_labels(
    monkeypatch, cache_model
):
    import abstractmusic.integrations.abstractcore_plugin as plugin
    from abstractmusic import availability
    from abstractmusic.integrations.abstractcore_plugin import register

    monkeypatch.setenv("ACEMUSIC_API_KEY", "test-acemusic-key")
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)
    monkeypatch.setattr(
        plugin,
        "_runtime_installed",
        lambda extra: extra in {"acestep", "stable-audio", "stable-audio-3"},
    )
    monkeypatch.setattr(
        availability,
        "probe_endpoint",
        lambda endpoint, timeout_s=0.0: availability.RemoteProbe(
            status="available" if "acemusic" in endpoint.url else "unreachable"
        ),
    )
    for repo_id in (
        "ACE-Step/Ace-Step1.5",  # cached but incompatible layout: must stay hidden
        "ACE-Step/acestep-v15-xl-turbo-diffusers",
        "ACE-Step/acestep-v15-xl-sft-diffusers",
        "ACE-Step/acestep-v15-xl-base-diffusers",
        "stabilityai/stable-audio-open-small",
        "t5-base",  # the text encoder Stable Audio Open loads: usable only with it in the cache
        "stabilityai/stable-audio-3-small-music",
    ):
        cache_model(repo_id)
    # Usable only when every file its declared download states is here.
    cache_model("stabilityai/stable-audio-open-small", weight_name="model_config.json")
    for name in ("model_config.json", "t5gemma-b-b-ul2/model.safetensors"):
        cache_model("stabilityai/stable-audio-3-small-music", weight_name=name)
    for name in ("config.json", "spiece.model", "tokenizer.json"):
        cache_model("t5-base", weight_name=name)

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")
    # The hosted ACE Music API is retired: ACE Music is a provider only with a self-hosted server.
    cap = factory(_DummyOwner({"music_acemusic_base_url": "http://acemusic.self-hosted.local:8001"}))

    providers = cap.available_providers(task="t2m")
    provider_ids = {item["provider_id"] for item in providers}
    assert provider_ids == {
        "acemusic",
        "acestep",
        "stable-audio-3",
    }
    audio_provider_ids = {item["provider_id"] for item in cap.available_providers(task="text_to_audio")}
    assert "stable-audio" in audio_provider_ids
    assert all(item["capability"] == "music" for item in providers)
    assert "heartmula" not in provider_ids
    assert "yue" not in provider_ids
    assert "musicgen" not in provider_ids
    assert "elevenlabs-music" not in provider_ids

    remote_provider = next(item for item in providers if item["provider_id"] == "acemusic")
    assert remote_provider["remote"] is True
    assert remote_provider["local"] is False
    assert remote_provider["configured"] is True
    assert remote_provider["backend_id"] == "abstractmusic:acemusic"

    models = cap.list_models(task="text_to_music", provider="acestep")
    model_ids = {item["model_id"] for item in models}
    assert "ACE-Step/acestep-v15-xl-turbo-diffusers" in model_ids
    assert "ACE-Step/acestep-v15-xl-sft-diffusers" in model_ids
    assert "ACE-Step/acestep-v15-xl-base-diffusers" in model_ids
    # Native-runtime-layout checkpoints are cached on disk but cannot load
    # through AceStepPipeline; discovery must not offer them as runnable.
    assert "ACE-Step/Ace-Step1.5" not in model_ids
    assert "ACE-Step/acestep-v15-base" not in model_ids
    assert "ACE-Step/acestep-v15-sft" not in model_ids
    diffusers_record = next(item for item in models if item["model_id"] == "ACE-Step/acestep-v15-xl-turbo-diffusers")
    assert diffusers_record["provider_id"] == "acestep"
    assert diffusers_record["backend_id"] == "abstractmusic:acestep"
    assert diffusers_record["formats"] == ["wav"]
    assert diffusers_record["metadata"]["supports_lyrics"] is True
    assert "ACE-Step/acestep-5Hz-lm-0.6B" not in model_ids
    assert not any(model_id.startswith("Runware/acestep-") for model_id in model_ids)

    stability_models = cap.list_models(task="text_to_audio", provider="stable-audio")
    stability_model_ids = {item["model_id"] for item in stability_models}
    assert "stabilityai/stable-audio-open-small" in stability_model_ids
    stable_open = next(item for item in stability_models if item["model_id"] == "stabilityai/stable-audio-open-small")
    assert stable_open["provider_id"] == "stable-audio"
    assert stable_open["backend_id"] == "abstractmusic:stable-audio"
    assert "stabilityai/stable-audio-3-small-music" not in stability_model_ids

    music_stability_models = cap.list_models(task="text_to_music", provider="stable-audio")
    assert "stabilityai/stable-audio-open-small" not in {item["model_id"] for item in music_stability_models}

    all_models = cap.list_models(task="text_to_music")
    all_provider_ids = {item["provider_id"] for item in all_models}
    assert "musicgen" not in all_provider_ids
    assert "heartmula" in all_provider_ids  # a shipped backend since 0.4.0
    assert "yue" not in all_provider_ids

    operations = cap.list_operations(task="text2music")
    assert operations and operations[0]["task"] == "text_to_music"
    assert operations[0]["artifact_output"] is True
    assert operations[0]["parameter_schema"]["required"] == ["prompt"]
    assert operations[0]["metadata"]["formats"] == ["wav"]

    remote_factory = _get_factory(reg, "abstractmusic:acemusic")
    remote_cap = remote_factory(_DummyOwner({}))
    remote_ops = remote_cap.list_operations(task="text_to_music")
    assert remote_ops[0]["metadata"]["formats"] == ["wav", "mp3", "flac"]

    eleven_factory = _get_factory(reg, "abstractmusic:elevenlabs-music")
    eleven_cap = eleven_factory(_DummyOwner({}))
    eleven_ops = eleven_cap.list_operations(task="text_to_music")
    assert eleven_ops[0]["metadata"]["formats"] == ["mp3"]  # the API returns MP3 only

    catalog = cap.capability_catalog(task="text_to_music")
    assert catalog["capability"] == "music"
    assert catalog["providers"]
    assert catalog["models"]
    assert catalog["operations"]


@pytest.mark.unit
def test_runtime_dependency_probe_requires_real_local_backend_runtime(monkeypatch):
    import abstractmusic.integrations.abstractcore_plugin as plugin

    available_specs = {"torch", "numpy", "diffusers", "transformers", "accelerate", "safetensors", "huggingface_hub"}

    monkeypatch.setattr(
        plugin.importlib.util,
        "find_spec",
        lambda name: object() if name in available_specs else None,
    )
    # ACE-Step needs `diffusers.AceStepPipeline`; older diffusers do not ship it.
    monkeypatch.setattr(plugin, "_package_ships_module", lambda package, *parts: False)
    assert plugin._runtime_installed("acestep") is False
    assert plugin._runtime_installed("stable-audio") is False

    monkeypatch.setattr(plugin, "_package_ships_module", lambda package, *parts: True)
    assert plugin._runtime_installed("acestep") is True

@pytest.mark.unit
def test_capability_residency_load_list_unload_for_local_backend():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acestep")
    backend = _WarmableBackend()

    owner = _DummyOwner({"music_backend_instance": backend})
    cap = factory(owner)

    loaded = cap.load_resident_model({"task": "t2m"})
    assert backend.preload_calls == 1
    assert loaded["resident"] is True
    assert loaded["loaded"] is True
    assert loaded["state"] == "resident"

    listed = cap.list_loaded_models()
    assert len(listed) == 1
    assert listed[0]["load_id"] == loaded["load_id"]

    resident = cap.list_resident_models()
    assert len(resident) == 1
    assert resident[0]["resident"] is True

    # While a generation holds the checkpoint (here: another thread holds the lock that a
    # generation holds from its model choice to its result), an unload is refused, not applied.
    import threading

    holding, done = threading.Event(), threading.Event()

    def generation():
        with cap._model_use_lock:
            holding.set()
            done.wait(timeout=5)

    worker = threading.Thread(target=generation)
    worker.start()
    assert holding.wait(timeout=5)
    busy = cap.unload_resident_model({"load_id": loaded["load_id"]})
    assert backend.unload_calls == 0 and busy["error"]["code"] == "in_use" and busy["resident"] is True
    done.set()
    worker.join(timeout=5)

    unloaded = cap.unload_resident_model({"load_id": loaded["load_id"]})
    assert backend.unload_calls == 1
    assert unloaded["state"] == "unloaded"
    assert cap.list_loaded_models() == []


@pytest.mark.unit
def test_capability_residency_is_stateless_for_remote_backends():
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    factory = _get_factory(reg, "abstractmusic:acemusic")
    backend = _WarmableBackend()

    owner = _DummyOwner({"music_backend_instance": backend})
    cap = factory(owner)

    loaded = cap.load_resident_model({"task": "t2m"})
    assert loaded["state"] == "stateless" and loaded["scope"] == "remote"
    assert loaded["resident"] is False
    assert loaded["loaded"] is False
    assert backend.preload_calls == 0


@pytest.mark.unit
def test_capability_residency_loads_the_model_a_request_names(monkeypatch):
    """A load that names its model loads THAT model (a registry model of another backend is
    refused, naming the backend that runs it), never the capability's current one in its place;
    while a generation runs, switching is answered `in_use`."""
    import threading

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend
    from abstractmusic.errors import AbstractMusicError
    from abstractmusic.integrations.abstractcore_plugin import register

    preloaded, held = [], set()

    def preload(self):
        preloaded.append(self._config.model_id)
        held.add(id(self))

    monkeypatch.setattr(MiniMaxMusic3Backend, "preload", preload)
    monkeypatch.setattr(MiniMaxMusic3Backend, "unload", lambda self: held.discard(id(self)))
    monkeypatch.setattr(
        MiniMaxMusic3Backend, "loaded_state", lambda self: {"model": self._config.model_id} if id(self) in held else None
    )
    reg = _Registry()
    register(reg)
    cap = _get_factory(reg, "abstractmusic:minimax-music3")(_DummyOwner({}))

    package = "AbstractFramework/minimax-music3-4bit"
    loaded = cap.load_resident_model({"task": "t2m", "model": package})
    assert (loaded["model"], loaded["resident"], preloaded) == (package, True, [package])
    with pytest.raises(AbstractMusicError) as refused:
        cap.load_resident_model({"model": "ACE-Step/acestep-v15-xl-turbo-diffusers"})
    assert refused.value.request_refused is True and preloaded == [package]

    holding, done = threading.Event(), threading.Event()

    def generation():
        with cap._model_use_lock:
            holding.set()
            done.wait(timeout=5)

    worker = threading.Thread(target=generation)
    worker.start()
    assert holding.wait(timeout=5)
    busy = cap.load_resident_model({"model": "AbstractFramework/minimax-music3-8bit"})
    done.set()
    worker.join(timeout=5)
    assert busy["error"]["code"] == "in_use" and busy["loaded"] is False and preloaded == [package]
    assert [r["model"] for r in cap.list_loaded_models()] == [package]


@pytest.mark.unit
def test_a_residency_load_without_the_weights_reads_as_failed_with_the_typed_refusal():
    """A load that loads nothing never reads as `active`: state `failed`, not loaded, not listed,
    and the error carries the refusal the backend raised (`request_refused`, `named_by: host`)."""
    from abstractmusic.integrations.abstractcore_plugin import register

    reg = _Registry()
    register(reg)
    cap = _get_factory(reg, "abstractmusic:minimax-music3")(_DummyOwner({}))  # hermetic empty cache
    out = cap.load_resident_model({"task": "t2m"})
    assert (out["state"], out["loaded"], out["resident"]) == ("failed", False, False)
    assert out["error"]["code"] == "weights_missing" and out["error"]["type"] == "ModelWeightsMissingError"
    assert out["error"]["request_refused"] is True and out["error"]["named_by"] == "host"
    assert out["error"]["named_by_source"] == "weights"
    assert "not complete on this machine" in out["error"]["message"]
    assert cap.list_loaded_models() == []


@pytest.mark.unit
def test_list_models_lists_every_declared_model_with_its_weights_and_whether_it_runs_now(monkeypatch, cache_model):
    """One discovery round answers `downloaded: false` for a declared model whose weights are not
    here: `list_models` lists every model the backend declares, each with `metadata.cached`,
    `metadata.usable` (it can run now) and the provider's `cached_models`, as `provider_details`."""
    import abstractmusic.integrations.abstractcore_plugin as plugin
    from abstractmusic.integrations.abstractcore_plugin import declared_models, register

    monkeypatch.setattr(plugin, "_runtime_installed", lambda extra: True)
    turbo = "ACE-Step/acestep-v15-xl-turbo-diffusers"
    cache_model(turbo)
    reg = _Registry()
    register(reg)
    cap = _get_factory(reg, "abstractmusic:acestep")(_DummyOwner({}))
    records = {r["model_id"]: r["metadata"] for r in cap.list_models(task="text_to_music", provider="acestep")}
    assert set(records) == set(declared_models()["abstractmusic:acestep"])  # declared, downloaded or not
    assert (records[turbo]["cached"], records[turbo]["usable"]) == (True, True)
    base = "ACE-Step/acestep-v15-xl-base-diffusers"
    assert (records[base]["cached"], records[base]["usable"]) == (False, False)
    details = [d for d in cap.provider_details(task="text_to_music") if d["backend_id"] == "abstractmusic:acestep"][0]
    assert records[base]["cached_models"] == details["metadata"]["cached_models"] == [turbo]
    monkeypatch.setattr(plugin, "_runtime_installed", lambda extra: False)  # runtime missing: listed, not usable
    assert not any(r["metadata"]["usable"] for r in cap.list_models(task="text_to_music", provider="acestep"))


class _Param:
    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n

    def element_size(self):
        return 2


class _Module:
    """Torch-module-shaped: parameters and buffers with numel/element_size."""

    def parameters(self):
        return [_Param(1000), _Param(500)]

    def buffers(self):
        return [_Param(10)]


def _local_backends():
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig
    from abstractmusic.backends.diffusers_audio import DiffusersAudioBackend, DiffusersAudioBackendConfig
    from abstractmusic.backends.stable_audio import StableAudioBackend, StableAudioBackendConfig
    from abstractmusic.backends.stable_audio_3 import StableAudio3Backend, StableAudio3BackendConfig

    return {
        "acestep": (AceStepBackend(config=AceStepBackendConfig()), "_pipe", "_load_pipe"),
        "diffusers": (DiffusersAudioBackend(config=DiffusersAudioBackendConfig(model_id="cvssp/audioldm2", local_files_only=True)), "_pipe", "_load_pipe"),
        "stable-audio": (StableAudioBackend(config=StableAudioBackendConfig(local_files_only=True)), "_model", "preload"),
        "stable-audio-3": (StableAudio3Backend(config=StableAudio3BackendConfig(local_files_only=True)), "_runtime.model", "preload"),
    }


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["acestep", "diffusers", "stable-audio", "stable-audio-3"])
def test_each_local_backend_reports_what_it_holds_from_its_own_state(kind):
    backend, attr, _load = _local_backends()[kind]
    holder = backend._runtime if attr.startswith("_runtime.") else backend
    name = attr.split(".")[-1]
    assert backend.loaded_state() is None  # nothing loaded yet
    setattr(holder, name, _Module())
    state = backend.loaded_state()
    assert state["model"] == backend._config.model_id and state["size_bytes"] == (1000 + 500 + 10) * 2
    setattr(holder, name, None)  # what unload() leaves
    assert backend.loaded_state() is None


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["acestep", "diffusers", "stable-audio", "stable-audio-3"])
def test_each_local_backend_refuses_missing_weights_before_its_before_load_callback(kind):
    """A switch releases the resident checkpoint in this callback: a load refused for missing
    weights (empty hermetic cache) never reaches it."""
    from abstractmusic.errors import ModelWeightsMissingError

    backend, _attr, load = _local_backends()[kind]
    released = []
    backend.set_before_load(lambda: released.append(kind))
    with pytest.raises(ModelWeightsMissingError):
        getattr(backend, load)()
    assert released == []


class _WeightsLoadStarted(Exception):
    pass


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["acestep", "diffusers", "stable-audio", "stable-audio-3"])
def test_each_local_backend_calls_its_before_load_callback_before_reading_weights(kind, monkeypatch, tmp_path):
    """The other side of the test above: when nothing refuses the load, the callback runs, and
    before the weights are read (here the weights-reading call raises at once)."""
    import types

    import abstractmusic.backends.acestep as ace
    import abstractmusic.backends.diffusers_audio as dif
    import abstractmusic.backends.stable_audio as sao
    import abstractmusic.backends.stable_audio_3 as sa3

    events = []

    class Pipeline:
        @classmethod
        def from_pretrained(cls, *a, **k):
            events.append("weights")
            raise _WeightsLoadStarted()

    def started(*a, **k):
        events.append("weights")
        raise _WeightsLoadStarted()

    backend, _attr, load = _local_backends()[kind]
    if kind == "acestep":
        monkeypatch.setattr(ace, "_lazy_import_acestep_pipeline", lambda: Pipeline)
        monkeypatch.setattr(ace, "_weights_missing_error", lambda *a, **k: None)
    elif kind == "diffusers":
        monkeypatch.setattr(dif, "_lazy_import_diffusers", lambda: (types.SimpleNamespace(), Pipeline))
        monkeypatch.setattr(backend, "_config", backend._config.__class__(model_id="cvssp/audioldm2"))
    elif kind == "stable-audio":
        backend = sao.StableAudioBackend(config=sao.StableAudioBackendConfig())
        monkeypatch.setattr(sao, "_lazy_import_torch", started)
    else:
        backend = sa3.StableAudio3Backend(config=sa3.StableAudio3BackendConfig())
        (tmp_path / "f").write_text("{}")
        monkeypatch.setattr(sa3, "_lazy_import_huggingface_hub", lambda: (lambda **k: str(tmp_path / "f")))
        monkeypatch.setattr(sa3, "_normalize_config_for_selected_repo", lambda cfg, model_id, **k: cfg)
        import abstractmusic.vendor.stable_audio3_min.factory as factory

        monkeypatch.setattr(factory, "create_diffusion_cond_from_config", started)
    backend.set_before_load(lambda: events.append("released"))
    with pytest.raises(_WeightsLoadStarted):
        getattr(backend, load)()
    assert events == ["released", "weights"]
