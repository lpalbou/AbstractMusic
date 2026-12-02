"""Generic Diffusers backend: named device/dtype/fields are used or the call fails."""

import io
import types
import wave

import pytest

SR = 16000


class _Gen:
    def __init__(self, device=None):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = int(seed)
        return self


FAKE_TORCH = types.SimpleNamespace(
    float16="float16", float32="float32", bfloat16="bfloat16", Generator=_Gen,
    cuda=types.SimpleNamespace(is_available=lambda: False),
    backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
)


def _install(monkeypatch, *, fail_on=None, short=False, minimal=False):
    loads, calls = [], []

    class _Pipe:
        vocoder = types.SimpleNamespace(config=types.SimpleNamespace(sampling_rate=SR))

        def __init__(self, dtype):
            self.dtype, self.device = dtype, None

        @classmethod
        def from_pretrained(cls, model_id, torch_dtype=None):
            loads.append(torch_dtype)
            return cls(torch_dtype)

        def to(self, device):
            self.device = device
            loads.append(device)
            return self

        def _run(self, prompt, kw):
            calls.append({"device": self.device, "dtype": self.dtype, **kw})
            if fail_on and self.device == fail_on:
                raise NotImplementedError("Output channels > 65536 not supported at the MPS device.")
            seconds = kw.get("audio_length_in_s") or 10.0
            n = int(round(seconds * SR * (0.5 if short else 1.02)))
            return types.SimpleNamespace(audios=[[0.1] * n])

    if minimal:
        def __call__(self, prompt, *, num_inference_steps=None, generator=None):
            return self._run(prompt, {"num_inference_steps": num_inference_steps, "generator": generator})
    else:
        def __call__(self, prompt, *, num_inference_steps=None, guidance_scale=None, negative_prompt=None,
                     generator=None, audio_length_in_s=None, num_waveforms_per_prompt=1):
            return self._run(prompt, {"num_inference_steps": num_inference_steps, "negative_prompt": negative_prompt,
                                      "generator": generator, "audio_length_in_s": audio_length_in_s,
                                      "num_waveforms_per_prompt": num_waveforms_per_prompt})
    _Pipe.__call__ = __call__
    _Pipe.__name__ = "FakeAudioLDMPipeline"

    monkeypatch.setattr("abstractmusic.backends.diffusers_audio._lazy_import_torch", lambda: FAKE_TORCH)
    monkeypatch.setattr(
        "abstractmusic.backends.diffusers_audio._lazy_import_diffusers",
        lambda: (types.SimpleNamespace(), _Pipe),
    )
    return loads, calls


def _backend(**cfg):
    from abstractmusic.backends.diffusers_audio import DiffusersAudioBackend, DiffusersAudioBackendConfig

    cfg.setdefault("model_id", "cvssp/audioldm2")
    cfg.setdefault("num_inference_steps", 2)
    return DiffusersAudioBackend(config=DiffusersAudioBackendConfig(**cfg))


def _req(**kw):
    from abstractmusic.types import AudioGenerationRequest

    kw.setdefault("prompt", "sci fi music")
    kw.setdefault("duration_s", 2.0)
    return AudioGenerationRequest(**kw)


@pytest.mark.unit
def test_b2_explicit_mps_failure_raises_and_never_loads_on_cpu(monkeypatch):
    from abstractmusic.backends._request_checks import DeviceRunError

    loads, _ = _install(monkeypatch, fail_on="mps")
    with pytest.raises(DeviceRunError, match="named explicitly"):
        _backend(device="mps").generate_audio(_req())
    assert "cpu" not in loads


@pytest.mark.unit
def test_b2_auto_with_opt_in_retries_on_cpu_and_records(monkeypatch):
    loads, calls = _install(monkeypatch, fail_on="mps")
    backend = _backend(device="auto", auto_retry_cpu_on_mps_error=True)
    meta = backend.generate_audio(_req(seed=3)).metadata
    assert calls[-1]["device"] == "cpu" and calls[-1]["dtype"] == "float32"
    assert meta["device"] == "cpu" and meta["device_fallback_from"] == "mps" and meta["dtype"] == "float32"
    assert calls[-1]["generator"].seed == 3
    assert backend._config.device == "auto" and backend._config.torch_dtype == "auto"


@pytest.mark.unit
@pytest.mark.parametrize("dtype,device", [("float16", "cpu"), ("bfloat16", "mps"), ("int8", "cpu")])
def test_b3_explicit_dtype_that_cannot_run_is_an_error(monkeypatch, dtype, device):
    from abstractmusic.prompt_planner import MusicRequestError

    loads, _ = _install(monkeypatch)
    with pytest.raises(MusicRequestError, match="torch_dtype"):
        _backend(device=device, torch_dtype=dtype).generate_audio(_req())
    assert loads == []


@pytest.mark.unit
def test_b3_auto_dtype_is_chosen_and_recorded(monkeypatch):
    loads, _ = _install(monkeypatch)
    meta = _backend(device="cpu").generate_audio(_req()).metadata
    assert loads[0] == "float32" and meta["dtype"] == "float32" and meta["dtype_requested"] == "auto"


@pytest.mark.unit
def test_b8_fields_the_pipeline_cannot_take_name_the_field_and_pipeline(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    _install(monkeypatch, minimal=True)
    for kw, field in (({"negative_prompt": "noise"}, "negative_prompt"), ({"guidance_scale": 3.0}, "guidance_scale"),
                      ({"duration_s": 5.0}, "duration_s")):
        with pytest.raises(MusicRequestError, match=f"FakeAudioLDMPipeline .*takes no {field}"):
            _backend(device="cpu").generate_audio(_req(**kw))


@pytest.mark.unit
def test_b12_extra_must_be_a_pipeline_argument(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    _, calls = _install(monkeypatch)
    _backend(device="cpu").generate_audio(_req(extra={"num_waveforms_per_prompt": 1}))
    assert calls[-1]["num_waveforms_per_prompt"] == 1
    with pytest.raises(MusicRequestError, match="bpm"):
        _backend(device="cpu").generate_audio(_req(extra={"bpm": 100}))
    with pytest.raises(MusicRequestError, match="produces 16000 Hz"):
        _backend(device="cpu").generate_audio(_req(sample_rate=44100))


@pytest.mark.unit
def test_b7_exact_length_or_error(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    _install(monkeypatch)
    asset = _backend(device="cpu").generate_audio(_req(duration_s=2.0))
    with wave.open(io.BytesIO(asset.data), "rb") as w:
        assert w.getnframes() == 2 * SR
    _install(monkeypatch, short=True)
    with pytest.raises(AbstractMusicError, match="shorter than requested"):
        _backend(device="cpu").generate_audio(_req(duration_s=2.0))


@pytest.mark.unit
def test_b13_configured_sampling_rate_cannot_relabel_the_pipeline_rate(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    _install(monkeypatch)
    with pytest.raises(MusicRequestError, match="mislabelled"):
        _backend(device="cpu", sampling_rate=44100).generate_audio(_req())


@pytest.mark.unit
def test_b10_seed_text_is_applied_and_recorded(monkeypatch):
    _, calls = _install(monkeypatch)
    meta = _backend(device="cpu").generate_audio(_req(seed="5")).metadata
    assert calls[-1]["generator"].seed == 5 and meta["seed"] == 5


@pytest.mark.unit
def test_values_not_sent_are_recorded_as_the_pipeline_default_used(monkeypatch):
    _install(monkeypatch)
    meta = _backend(device="cpu").generate_audio(_req()).metadata
    assert meta["guidance_scale"] is None and meta["guidance_scale_source"] == "pipeline_default"
    assert meta["num_inference_steps"] == 2 and meta["num_inference_steps_source"] == "config"
    meta = _backend(device="cpu").generate_audio(_req(guidance_scale=2.5)).metadata
    assert meta["guidance_scale"] == 2.5 and meta["guidance_scale_source"] == "request"
