"""ACE-Step: the named device/dtype/fields are used, or the call fails (fake torch and pipeline)."""

import io
import types
import wave

import pytest

SR = 48000


class _Gen:
    def __init__(self, device=None):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


def _fake_torch(*, mps=True, cuda=False):
    return types.SimpleNamespace(
        bfloat16="bf16", float16="fp16", float32="fp32", Generator=_Gen,
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
    )


def _install(monkeypatch, *, seconds=None, fail_on=None, nan_on=None, with_metadata_args=True, torch=None):
    """Fake AceStepPipeline: returns ceil(d*25)*1920 samples like the real one unless `seconds` is set."""

    loads, calls = [], []

    class _Pipe:
        sample_rate = SR

        def __init__(self, dtype):
            self.dtype = dtype
            self.device = None
            self.vae = types.SimpleNamespace(enable_tiling=lambda: None)

        @classmethod
        def from_pretrained(cls, model_id, torch_dtype=None, local_files_only=False):
            loads.append(torch_dtype)
            return cls(torch_dtype)

        def to(self, device):
            self.device = device
            loads.append(device)
            return self

        def _run(self, audio_duration, generator, kw):
            calls.append({"device": self.device, "dtype": self.dtype, "seed": getattr(generator, "seed", None), **kw})
            if fail_on and self.device == fail_on:
                raise NotImplementedError("Output channels > 65536 not supported at the MPS device.")
            n = int(round((seconds if seconds is not None else -(-audio_duration * 25 // 1) / 25) * SR))
            value = float("nan") if (nan_on and self.device == nan_on) else 0.1
            return types.SimpleNamespace(audios=[[[value] * n, [value] * n]])

    if with_metadata_args:
        def __call__(self, *, prompt, lyrics, audio_duration, vocal_language, num_inference_steps,
                     guidance_scale=7.0, shift=3.0, generator=None, bpm=None, keyscale=None, timesignature=None):
            return self._run(audio_duration, generator, {"lyrics": lyrics, "bpm": bpm, "keyscale": keyscale})
    else:
        def __call__(self, *, prompt, lyrics, audio_duration, vocal_language, num_inference_steps,
                     guidance_scale=7.0, shift=3.0, generator=None):
            return self._run(audio_duration, generator, {"lyrics": lyrics})
    _Pipe.__call__ = __call__

    monkeypatch.setattr("abstractmusic.backends.acestep._lazy_import_torch", lambda: torch or _fake_torch())
    monkeypatch.setattr("abstractmusic.backends.acestep._lazy_import_acestep_pipeline", lambda: _Pipe)
    return loads, calls


def _backend(**cfg):
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig

    from _hf_layout import cache_whole_pipeline

    cfg.setdefault("model_id", "ACE-Step/acestep-v15-xl-turbo-diffusers")
    cache_whole_pipeline(cfg["model_id"])  # its weights are here, as in a real run: the stub loads
    return AceStepBackend(config=AceStepBackendConfig(**cfg))


def _req(**kw):
    from abstractmusic.types import AudioGenerationRequest

    kw.setdefault("prompt", "synthwave")
    kw.setdefault("duration_s", 10.0)
    return AudioGenerationRequest(**kw)


def _frames(data):
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getnframes()


@pytest.mark.unit
def test_b2_explicit_mps_failure_raises_and_never_loads_on_cpu(monkeypatch):
    from abstractmusic.backends._request_checks import DeviceRunError

    loads, _ = _install(monkeypatch, fail_on="mps")
    backend = _backend(device="mps", torch_dtype="float32")
    with pytest.raises(DeviceRunError, match="'mps' \\(named explicitly\\)") as info:
        backend.generate_audio(_req())
    assert isinstance(info.value.__cause__, NotImplementedError)
    assert "cpu" not in loads


@pytest.mark.unit
def test_b2_auto_device_with_opt_in_retries_on_cpu_and_records_it_on_every_call(monkeypatch):
    loads, _ = _install(monkeypatch, fail_on="mps")
    backend = _backend(device="auto", auto_retry_cpu_on_mps_error=True)
    meta = backend.generate_audio(_req()).metadata
    assert meta["device"] == "cpu" and meta["device_fallback_from"] == "mps"
    assert "Output channels" in meta["device_fallback_reason"]
    assert backend._config.device == "auto"  # the configuration is not rewritten
    assert backend.generate_audio(_req()).metadata["device_fallback_from"] == "mps"


@pytest.mark.unit
def test_b2_auto_device_without_opt_in_does_not_retry(monkeypatch):
    from abstractmusic.backends._request_checks import DeviceRunError

    _install(monkeypatch, fail_on="mps")
    with pytest.raises(DeviceRunError, match="chosen by device='auto'"):
        _backend(device="auto").generate_audio(_req())


@pytest.mark.unit
def test_b2_opt_in_with_an_explicit_device_is_refused():
    from abstractmusic.prompt_planner import MusicRequestError

    with pytest.raises(MusicRequestError, match="applies only to device='auto'"):
        _backend(device="mps", auto_retry_cpu_on_mps_error=True)


@pytest.mark.unit
def test_b3_explicit_fp16_non_finite_on_mps_raises_without_a_dtype_retry(monkeypatch):
    from abstractmusic.backends._request_checks import DeviceRunError

    loads, calls = _install(monkeypatch, nan_on="mps")
    with pytest.raises(DeviceRunError, match="float16"):
        _backend(device="mps", torch_dtype="float16").generate_audio(_req())
    assert {c["dtype"] for c in calls} == {"fp16"}


@pytest.mark.unit
@pytest.mark.parametrize("dtype,device", [("bfloat16", "cpu"), ("float16", "cpu"), ("fp8", "cpu")])
def test_b3_explicit_dtype_the_device_cannot_run_is_an_error(monkeypatch, dtype, device):
    from abstractmusic.prompt_planner import MusicRequestError

    loads, _ = _install(monkeypatch)
    with pytest.raises(MusicRequestError, match="torch_dtype"):
        _backend(device=device, torch_dtype=dtype).generate_audio(_req())
    assert loads == []


@pytest.mark.unit
def test_b3_auto_dtype_is_recorded(monkeypatch):
    _install(monkeypatch)
    meta = _backend(device="cpu").generate_audio(_req()).metadata
    assert meta["dtype"] == "float32" and meta["dtype_requested"] == "auto"


@pytest.mark.unit
def test_b7_result_has_exactly_the_requested_length(monkeypatch):
    _install(monkeypatch)  # the pipeline rounds up to whole latent frames (10.04 s for 10.01 s)
    asset = _backend(device="cpu").generate_audio(_req(duration_s=10.01))
    assert _frames(asset.data) == round(10.01 * SR)
    assert asset.metadata["duration_enforcement"]["trimmed_samples"] > 0


@pytest.mark.unit
def test_b7_shorter_result_is_an_error(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    _install(monkeypatch, seconds=5.0)
    with pytest.raises(AbstractMusicError, match="shorter than requested"):
        _backend(device="cpu").generate_audio(_req(duration_s=10.0))


@pytest.mark.unit
def test_instrumental_is_sent_as_the_instrumental_marker_or_refused_with_lyrics(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    _, calls = _install(monkeypatch)
    meta = _backend(device="cpu").generate_audio(_req(extra={"instrumental": True})).metadata
    assert calls[-1]["lyrics"] == "[Instrumental]"
    assert meta["instrumental"] is True and meta["instrumental_marker_added"] is True
    with pytest.raises(MusicRequestError, match="lyrics would be sung"):
        _backend(device="cpu").generate_audio(_req(lyrics="[Verse]\nhi", extra={"instrumental": "true"}))


@pytest.mark.unit
def test_b8_b12_fields_the_pipeline_or_backend_cannot_take_are_errors(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    _install(monkeypatch, with_metadata_args=False)
    with pytest.raises(MusicRequestError, match="takes no bpm"):
        _backend(device="cpu").generate_audio(_req(extra={"bpm": 120}))
    _install(monkeypatch)
    for extra in ({"reference_audio": object()}, {"voice": "x"}):
        with pytest.raises(MusicRequestError, match="accepts in extra"):
            _backend(device="cpu").generate_audio(_req(extra=extra))
    with pytest.raises(MusicRequestError, match="produces 48000 Hz"):
        _backend(device="cpu").generate_audio(_req(sample_rate=44100))
    with pytest.raises(MusicRequestError, match="format"):
        _backend(device="cpu").generate_audio(_req(format="mp3"))


@pytest.mark.unit
def test_b10_seed_text_applied_and_random_seed_recorded(monkeypatch):
    _, calls = _install(monkeypatch)
    meta = _backend(device="cpu").generate_audio(_req(seed="7")).metadata
    assert calls[-1]["seed"] == 7 and meta["seed"] == 7 and meta["seed_source"] == "request"
    meta = _backend(device="cpu").generate_audio(_req()).metadata
    assert calls[-1]["seed"] == meta["seed"] and meta["seed_source"] == "random"


@pytest.mark.unit
@pytest.mark.parametrize("kw,pattern", [
    ({"duration_s": 5.0}, "duration_s=5 is outside the documented range 10-600"),
    ({"duration_s": 601.0}, "duration_s=601 is outside the documented range 10-600"),
    ({"extra": {"bpm": 20}}, "bpm=20 is outside the documented range 30-300"),
    ({"extra": {"bpm": "301"}}, "bpm=301 is outside the documented range 30-300"),
])
def test_values_outside_the_documented_ranges_are_refused(monkeypatch, kw, pattern):
    from abstractmusic.prompt_planner import MusicRequestError

    loads, _ = _install(monkeypatch)
    with pytest.raises(MusicRequestError, match=pattern):
        _backend(device="cpu").generate_audio(_req(**kw))
    assert loads == []  # refused before anything is loaded


@pytest.mark.unit
@pytest.mark.parametrize("lyrics", ["[inst]", "instrumental", "inst", "[instrumental]"])
def test_undocumented_instrumental_spellings_are_sung_text_not_reinterpreted(monkeypatch, lyrics):
    _, calls = _install(monkeypatch)
    meta = _backend(device="cpu").generate_audio(_req(lyrics=lyrics)).metadata
    assert calls[-1]["lyrics"] == lyrics
    assert meta["instrumental"] is False


@pytest.mark.unit
def test_no_format_means_wav_recorded_as_backend_default(monkeypatch):
    _install(monkeypatch)
    meta = _backend(device="cpu").generate_audio(_req(format=None)).metadata
    assert meta["format"] == "wav" and meta["format_source"] == "backend_default"
    meta = _backend(device="cpu").generate_audio(_req(format="wav")).metadata
    assert meta["format_source"] == "request"


@pytest.mark.unit
@pytest.mark.parametrize("where", ["request", "config"])
def test_turbo_refuses_a_guidance_value_before_loading(monkeypatch, where):
    from abstractmusic.prompt_planner import MusicRequestError

    loads, calls = _install(monkeypatch)
    monkeypatch.setattr("abstractmusic.backends.acestep._cached_is_turbo", lambda model_id, revision: True)
    backend = _backend(device="cpu", **({"guidance_scale": 3.0} if where == "config" else {}))
    request = _req(**({"guidance_scale": 7.0} if where == "request" else {}))
    with pytest.raises(MusicRequestError, match=r"turbo .*does not use guidance.*guidance_scale > 1.0 is ignored.*xl-sft-diffusers"):
        backend.generate_audio(request)
    assert loads == [] and calls == []


@pytest.mark.unit
def test_turbo_known_only_from_the_loaded_pipeline_is_refused_before_generating(monkeypatch):
    from abstractmusic.backends import acestep
    from abstractmusic.prompt_planner import MusicRequestError

    loads, calls = _install(monkeypatch)
    monkeypatch.setattr(acestep, "_cached_is_turbo", lambda model_id, revision: None)
    pipe_cls = acestep._lazy_import_acestep_pipeline()
    monkeypatch.setattr(pipe_cls, "is_turbo", True, raising=False)
    with pytest.raises(MusicRequestError, match="does not use guidance"):
        _backend(device="cpu", model_id="someone/acestep-finetune").generate_audio(_req(guidance_scale=1.0))
    assert calls == []


@pytest.mark.unit
def test_turbo_without_a_value_sends_and_records_the_variant_default(monkeypatch):
    loads, calls = _install(monkeypatch)
    monkeypatch.setattr("abstractmusic.backends.acestep._cached_is_turbo", lambda model_id, revision: True)
    meta = _backend(device="cpu", model_id="someone/acestep-finetune").generate_audio(_req()).metadata
    assert meta["guidance_scale"] == 1.0 and meta["guidance_scale_source"] == "variant_default"
    assert meta["num_inference_steps"] == 8 and meta["num_inference_steps_source"] == "variant_default"


@pytest.mark.unit
def test_guided_checkpoint_records_the_value_used_and_its_source(monkeypatch):
    loads, calls = _install(monkeypatch)
    monkeypatch.setattr("abstractmusic.backends.acestep._cached_is_turbo", lambda model_id, revision: False)
    meta = _backend(device="cpu", model_id="ACE-Step/acestep-v15-xl-sft-diffusers").generate_audio(_req(guidance_scale=5.0)).metadata
    assert meta["guidance_scale"] == 5.0 and meta["guidance_scale_source"] == "request"
    # An unknown non-turbo checkpoint: nothing sent, the pipeline's own default is what was used.
    meta = _backend(device="cpu", model_id="someone/acestep-finetune").generate_audio(_req()).metadata
    assert meta["guidance_scale"] == 7.0 and meta["guidance_scale_source"] == "pipeline_default"
