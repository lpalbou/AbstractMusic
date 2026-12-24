import types
import wave

import pytest

from abstractmusic.types import AudioGenerationRequest


@pytest.mark.unit
def test_acestep_maps_unified_request(monkeypatch, cache_pipeline):
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig

    cache_pipeline("ACE-Step/acestep-v15-xl-turbo-diffusers")  # its weights are here: the stub loads

    calls = {}

    class _FakeGenerator:
        def __init__(self, device=None):
            self.device = device
            self.seed = None

        def manual_seed(self, seed):
            self.seed = seed
            return self

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        Generator=_FakeGenerator,
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
    )

    class _FakeVae:
        def __init__(self):
            self.tiling_enabled = False

        def enable_tiling(self):
            self.tiling_enabled = True

    class _FakePipe:
        sample_rate = 48000

        def __init__(self):
            self.vae = _FakeVae()
            self.device = None

        @classmethod
        def from_pretrained(cls, model_id, torch_dtype=None, local_files_only=False):
            calls["load"] = (model_id, torch_dtype, local_files_only)
            return cls()

        def to(self, device):
            self.device = device
            calls["device"] = device
            return self

        def __call__(
            self,
            *,
            prompt,
            lyrics,
            audio_duration,
            vocal_language,
            num_inference_steps,
            guidance_scale=7.0,
            shift,
            generator=None,
        ):
            calls["call"] = {
                "prompt": prompt,
                "lyrics": lyrics,
                "audio_duration": audio_duration,
                "vocal_language": vocal_language,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "shift": shift,
                "generator_device": getattr(generator, "device", None),
                "generator_seed": getattr(generator, "seed", None),
                "tiling_enabled": self.vae.tiling_enabled,
            }
            left = [0.2 if (i // 2400) % 2 == 0 else -0.2 for i in range(int(round(audio_duration * 48000)))]
            right = list(left)
            return types.SimpleNamespace(audios=[[left, right]])

    monkeypatch.setattr("abstractmusic.backends.acestep._lazy_import_torch", lambda: fake_torch)
    monkeypatch.setattr("abstractmusic.backends.acestep._lazy_import_acestep_pipeline", lambda: _FakePipe)

    backend = AceStepBackend(
        config=AceStepBackendConfig(
            model_id="ACE-Step/acestep-v15-xl-turbo-diffusers",
            device="auto",
            torch_dtype="auto",
            duration_s=5.0,
        )
    )
    asset = backend.generate_audio(
        AudioGenerationRequest(
            prompt="bright synthwave",
            lyrics="[Verse]\nNeon night",
            vocal_language="en",
            duration_s=10.0,
            num_inference_steps=8,
            seed=42,
        )
    )

    assert calls["load"] == ("ACE-Step/acestep-v15-xl-turbo-diffusers", "fp32", True)
    assert calls["device"] == "mps"
    assert calls["call"]["prompt"] == "bright synthwave"
    assert calls["call"]["lyrics"] == "[Verse]\nNeon night"
    assert calls["call"]["audio_duration"] == 10.0
    assert calls["call"]["vocal_language"] == "en"
    assert calls["call"]["num_inference_steps"] == 8
    # A turbo checkpoint: no guidance given, the variant default 1.0 is sent and recorded.
    assert calls["call"]["guidance_scale"] == 1.0
    assert asset.metadata["guidance_scale"] == 1.0 and asset.metadata["guidance_scale_source"] == "variant_default"
    assert calls["call"]["shift"] == 3.0
    assert calls["call"]["generator_device"] == "mps"
    assert calls["call"]["generator_seed"] == 42
    assert calls["call"]["tiling_enabled"] is True

    with wave.open(__import__("io").BytesIO(asset.data), "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnchannels() == 2
        assert wf.getnframes() == 480000
    assert asset.metadata["backend"] == "abstractmusic:acestep"
    assert asset.metadata["audio_stats"]["probably_noise_or_invalid"] is False
    assert asset.metadata["energy_continuity_stats"]["has_long_low_energy_gap"] is False


@pytest.mark.unit
def test_acestep_rejects_negative_prompt():
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig

    backend = AceStepBackend(config=AceStepBackendConfig())
    with pytest.raises(ValueError, match="negative_prompt"):
        backend.generate_audio(AudioGenerationRequest(prompt="x", negative_prompt="noise"))


@pytest.mark.unit
def test_acestep_accepts_batched_pipeline_audio_shape():
    np = pytest.importorskip("numpy")

    from abstractmusic.backends.acestep import _encode_wav_bytes

    audio = np.zeros((1, 2, 48000), dtype=np.float32)
    audio[0, 0, :] = 0.1
    audio[0, 1, :] = -0.1
    data = _encode_wav_bytes(audio, sample_rate=48000)

    with wave.open(__import__("io").BytesIO(data), "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnchannels() == 2
        assert wf.getnframes() == 48000


@pytest.mark.unit
def test_acestep_prefers_mps_bfloat16_when_supported(monkeypatch):
    from abstractmusic.backends.acestep import _resolve_dtype

    class _FakeTensor:
        dtype = "bf16"

        def __add__(self, _other):
            return self

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        ones=lambda *_a, **_k: _FakeTensor(),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
    )

    assert _resolve_dtype(fake_torch, "auto", device="mps") == "bf16"


@pytest.mark.unit
def test_acestep_defaults_follow_checkpoint_variant():
    from abstractmusic.backends.acestep import _default_guidance_scale, _default_num_inference_steps

    assert _default_num_inference_steps("ACE-Step/Ace-Step1.5") == 8
    assert _default_guidance_scale("ACE-Step/Ace-Step1.5") == 1.0
    assert _default_num_inference_steps("ACE-Step/acestep-v15-xl-turbo-diffusers") == 8
    assert _default_guidance_scale("ACE-Step/acestep-v15-xl-turbo-diffusers") == 1.0
    assert _default_num_inference_steps("ACE-Step/acestep-v15-base") == 50
    assert _default_guidance_scale("ACE-Step/acestep-v15-base") == 7.0
    assert _default_num_inference_steps("ACE-Step/acestep-v15-sft") == 50
    assert _default_guidance_scale("ACE-Step/acestep-v15-sft") == 7.0
    # The loadable Diffusers-layout XL checkpoints follow the model card:
    # 50 steps and guidance 7.0 because they are not guidance-distilled.
    assert _default_num_inference_steps("ACE-Step/acestep-v15-xl-sft-diffusers") == 50
    assert _default_guidance_scale("ACE-Step/acestep-v15-xl-sft-diffusers") == 7.0
    assert _default_num_inference_steps("ACE-Step/acestep-v15-xl-base-diffusers") == 50
    assert _default_guidance_scale("ACE-Step/acestep-v15-xl-base-diffusers") == 7.0


@pytest.mark.unit
def test_acestep_rejects_native_layout_checkpoints_with_actionable_error():
    """Explicitly selecting a native-layout id must fail fast and name the fix,
    not surface a misleading network error from from_pretrained."""

    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig
    from abstractmusic.errors import CapabilityNotSupportedError

    backend = AceStepBackend(config=AceStepBackendConfig(model_id="ACE-Step/acestep-v15-base"))
    with pytest.raises(CapabilityNotSupportedError) as excinfo:
        backend._load_pipe()
    message = str(excinfo.value)
    assert "native ACE-Step repository layout" in message
    assert "acestep-v15-xl-turbo-diffusers" in message  # names a working alternative
    assert "connect" not in message.lower()  # not a network-shaped error
    # The native-layout turbo repository has its own backend: this one says so instead of loading.
    backend = AceStepBackend(config=AceStepBackendConfig(model_id="ACE-Step/Ace-Step1.5"))
    with pytest.raises(CapabilityNotSupportedError, match="runs on the acestep15 backend"):
        backend._load_pipe()


@pytest.mark.unit
def test_generic_diffusers_backend_also_rejects_native_layout_checkpoints():
    """The generic diffusers backend must not become an escape hatch that turns a
    known-incompatible checkpoint back into a misleading 404 at load time."""

    from abstractmusic.backends.diffusers_audio import DiffusersAudioBackend, DiffusersAudioBackendConfig
    from abstractmusic.errors import CapabilityNotSupportedError

    backend = DiffusersAudioBackend(
        config=DiffusersAudioBackendConfig(model_id="ACE-Step/acestep-v15-base", pipeline_class="AceStepPipeline")
    )
    with pytest.raises(CapabilityNotSupportedError) as excinfo:
        backend._load_pipe()
    assert "repository layout" in str(excinfo.value)
    assert "404" not in str(excinfo.value)


@pytest.mark.unit
def test_acestep_explicit_dtype_is_not_retried_in_another_dtype(monkeypatch, cache_pipeline):
    cache_pipeline("ACE-Step/acestep-v15-xl-turbo-diffusers")  # its weights are here: the stub loads
    # Inverted (2026-12-02, no silent fallback): an explicit float16 on MPS that yields non-finite
    # audio is an error; it is no longer retried in bfloat16.
    from abstractmusic.backends._request_checks import DeviceRunError
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig

    loads = []

    class _FakeGenerator:
        def __init__(self, device=None):
            self.device = device

        def manual_seed(self, seed):
            self.seed = seed
            return self

    class _FakeTensor:
        dtype = "bf16"

        def __add__(self, _other):
            return self

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        Generator=_FakeGenerator,
        ones=lambda *_a, **_k: _FakeTensor(),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
    )

    class _FakePipe:
        sample_rate = 48000

        def __init__(self, dtype):
            self.dtype = dtype
            self.device = None
            self.vae = types.SimpleNamespace(enable_tiling=lambda: None)

        @classmethod
        def from_pretrained(cls, model_id, torch_dtype=None, local_files_only=False):
            loads.append((model_id, torch_dtype, local_files_only))
            return cls(torch_dtype)

        def to(self, device):
            self.device = device
            return self

        def __call__(
            self,
            *,
            prompt,
            lyrics,
            audio_duration,
            vocal_language,
            num_inference_steps,
            shift,
            generator=None,
        ):
            _ = prompt, lyrics, audio_duration, vocal_language, num_inference_steps, shift, generator
            if self.dtype == "fp16":
                return types.SimpleNamespace(audios=[[[float("nan")] * 48000, [float("nan")] * 48000]])
            return types.SimpleNamespace(audios=[[[0.0] * 48000, [0.0] * 48000]])

    monkeypatch.setattr("abstractmusic.backends.acestep._lazy_import_torch", lambda: fake_torch)
    monkeypatch.setattr("abstractmusic.backends.acestep._lazy_import_acestep_pipeline", lambda: _FakePipe)

    backend = AceStepBackend(
        config=AceStepBackendConfig(
            model_id="ACE-Step/acestep-v15-xl-turbo-diffusers",
            device="mps",
            torch_dtype="float16",
        )
    )
    with pytest.raises(DeviceRunError, match="generation in float16 failed on device 'mps' \\(named explicitly\\)") as info:
        backend.generate_audio(AudioGenerationRequest(prompt="x", duration_s=10.0, seed=7))

    assert isinstance(info.value.__cause__, ValueError) and "non-finite" in str(info.value.__cause__)
    assert loads == [("ACE-Step/acestep-v15-xl-turbo-diffusers", "fp16", True)]  # no second dtype


@pytest.mark.unit
@pytest.mark.parametrize("cached", [False, True])
def test_acestep_weights_not_on_this_machine_refuse_the_request(monkeypatch, cache_model, cached):
    """A checkpoint that is not in the Hugging Face cache, with downloads off (the default), is a
    deterministic refusal a host must not retry (`ModelWeightsMissingError`, `request_refused`,
    `named_by = "host"`), naming the explicit ways to download it; with the weights cached, the
    load's own error is unchanged."""
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig
    from abstractmusic.errors import ModelWeightsMissingError

    model = "ACE-Step/acestep-v15-xl-turbo-diffusers"
    if cached:
        cache_model(model)

    class _MissingPipe:
        @classmethod
        def from_pretrained(cls, model_id, torch_dtype=None, local_files_only=False):
            raise OSError(f"Cannot find the requested files in the local cache for {model_id}")

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16", float16="fp16", float32="fp32",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr("abstractmusic.backends.acestep._lazy_import_torch", lambda: fake_torch)
    monkeypatch.setattr("abstractmusic.backends.acestep._lazy_import_acestep_pipeline", lambda: _MissingPipe)
    backend = AceStepBackend(config=AceStepBackendConfig(model_id=model, device="cpu"))
    if cached:
        with pytest.raises(OSError, match="Cannot find the requested files"):
            backend._load_pipe()
        return
    with pytest.raises(ModelWeightsMissingError) as info:
        backend._load_pipe()
    message = str(info.value)
    assert "not in the Hugging Face cache" in message and "about 11.09 GB" in message
    assert "--download" in message and f"abstractcore models download acestep {model}" in message
    assert info.value.request_refused is True and info.value.named_by == "host"
