"""MusicGen: named dtype or error, exact length, applied and recorded seed, no dropped fields."""

import io
import sys
import types
import wave

import numpy as np
import pytest

SR = 32000


class _Batch(dict):
    def to(self, device):
        return self


def _install(monkeypatch, *, frames_per_token=640, codebooks=4):
    calls = {"seeds": []}

    class Processor:
        @classmethod
        def from_pretrained(cls, model_id):
            return cls()

        def __call__(self, **kw):
            return _Batch({"input_ids": np.asarray([[1]])})

    class Model:
        config = types.SimpleNamespace(
            audio_encoder=types.SimpleNamespace(sampling_rate=SR),
            decoder=types.SimpleNamespace(num_codebooks=codebooks) if codebooks else types.SimpleNamespace(),
        )

        @classmethod
        def from_pretrained(cls, model_id, torch_dtype=None):
            calls["dtype"] = torch_dtype
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kw):
            calls["generate"] = kw
            # Like transformers: the delay pattern costs (num_codebooks - 1) frames.
            frames = kw["max_new_tokens"] - ((codebooks or 4) - 1)
            return np.zeros((1, 1, frames * frames_per_token), dtype=np.float32)

    mod = types.ModuleType("transformers")
    mod.AutoProcessor = Processor
    mod.MusicgenForConditionalGeneration = Model
    monkeypatch.setitem(sys.modules, "transformers", mod)
    fake_torch = types.SimpleNamespace(
        float16="float16", float32="float32", bfloat16="bfloat16",
        manual_seed=lambda s: calls["seeds"].append(s),
        no_grad=lambda: __import__("contextlib").nullcontext(),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr("abstractmusic.backends.musicgen._lazy_import_torch", lambda: fake_torch)
    return calls


def _backend(**cfg):
    from abstractmusic.backends.musicgen import MusicGenBackend, MusicGenBackendConfig

    cfg.setdefault("device", "cpu")
    return MusicGenBackend(config=MusicGenBackendConfig(**cfg))


def _req(**kw):
    from abstractmusic.types import AudioGenerationRequest

    kw.setdefault("prompt", "lo-fi")
    kw.setdefault("duration_s", 2.0)
    return AudioGenerationRequest(**kw)


@pytest.mark.unit
def test_b3_explicit_float16_on_cpu_is_an_error_auto_is_recorded(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    calls = _install(monkeypatch)
    with pytest.raises(MusicRequestError, match="float16"):
        _backend(torch_dtype="float16").generate_audio(_req())
    meta = _backend().generate_audio(_req()).metadata
    assert calls["dtype"] == "float32" and meta["dtype"] == "float32"


@pytest.mark.unit
def test_b7_result_is_exactly_the_requested_length(monkeypatch):
    _install(monkeypatch)
    asset = _backend().generate_audio(_req(duration_s=2.0))
    with wave.open(io.BytesIO(asset.data), "rb") as w:
        assert w.getnframes() == 2 * SR  # formerly (100 - 3) * 640 samples: 1.94 s
    assert asset.metadata["duration_s"] == 2.0


@pytest.mark.unit
def test_b7_explicit_too_few_tokens_is_an_error(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    _install(monkeypatch)
    with pytest.raises(AbstractMusicError, match="shorter than requested"):
        _backend().generate_audio(_req(duration_s=2.0, extra={"max_new_tokens": 50}))


@pytest.mark.unit
def test_b10_seed_applied_or_drawn_and_recorded(monkeypatch):
    calls = _install(monkeypatch)
    meta = _backend().generate_audio(_req(seed="3")).metadata
    assert calls["seeds"][-1] == 3 and meta["seed"] == 3
    meta = _backend().generate_audio(_req()).metadata
    assert calls["seeds"][-1] == meta["seed"] and meta["seed_source"] == "random"


@pytest.mark.unit
def test_b12_dropped_fields_are_errors(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    _install(monkeypatch)
    for kw, pattern in (
        ({"extra": {"bpm": 90}}, "bpm"),
        ({"num_inference_steps": 10}, "num_inference_steps"),
        ({"sample_rate": 44100}, "produces 32000 Hz"),
        ({"negative_prompt": "drums"}, "negative_prompt"),
        ({"extra": {"do_sample": "perhaps"}}, "do_sample"),
    ):
        with pytest.raises(MusicRequestError, match=pattern):
            _backend().generate_audio(_req(**kw))


@pytest.mark.unit
def test_token_count_matches_the_documented_30s_budget(monkeypatch):
    calls = _install(monkeypatch, codebooks=4)
    _backend().generate_audio(_req(duration_s=30.0))
    assert calls["generate"]["max_new_tokens"] == 1503  # Transformers docs: 30 s = 1503 tokens


@pytest.mark.unit
def test_a_model_without_a_codebook_count_is_an_error_not_assumed(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    _install(monkeypatch, codebooks=None)
    with pytest.raises(AbstractMusicError, match="states no codebook count"):
        _backend().generate_audio(_req())
