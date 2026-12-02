"""Silent truncation is a silent drop: text a model's tokenizer would cut is refused (stub tokenizers)."""

import types

import numpy as np
import pytest


class _Tok:
    """One token per word plus one end token, like a tokenizer that appends EOS."""

    def __init__(self, model_max_length=None):
        self.model_max_length = model_max_length
        self.calls = []

    def __call__(self, text, truncation=None, **kwargs):
        self.calls.append(truncation)
        return {"input_ids": [7] * len(str(text).split()) + [1]}


def _words(n):
    return " ".join(["w"] * n)


# --------------------------------------------------------------------------- ACE-Step

def _acestep(monkeypatch, *, tokenizer=True, limits=True):
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig

    ran = []

    class _Pipe:
        sample_rate = 48000

        def __init__(self):
            self.tokenizer = _Tok() if tokenizer else None

        def _format_prompt(self, prompt, lyrics, vocal_language, audio_duration, instruction, bpm, keyscale, timesignature):
            # A three-word template around the caption, a two-word header before the lyrics.
            return f"# Instruction x {prompt}", f"# Languages {lyrics}"

        if limits:
            def __call__(self, *, prompt, lyrics, audio_duration, vocal_language, num_inference_steps,
                         guidance_scale=7.0, shift=3.0, generator=None, max_text_length=256, max_lyric_length=2048):
                ran.append(prompt)
                n = int(round(audio_duration * 48000))
                return types.SimpleNamespace(audios=[[[0.1] * n, [0.1] * n]])
        else:
            def __call__(self, *, prompt, lyrics, audio_duration, vocal_language, num_inference_steps,
                         guidance_scale=7.0, shift=3.0, generator=None):
                ran.append(prompt)
                n = int(round(audio_duration * 48000))
                return types.SimpleNamespace(audios=[[[0.1] * n, [0.1] * n]])

    gen = type("G", (), {"__init__": lambda self, device=None: None, "manual_seed": lambda self, s: self})
    fake_torch = types.SimpleNamespace(bfloat16="bf16", float16="fp16", float32="fp32", Generator=gen,
                                       cuda=types.SimpleNamespace(is_available=lambda: False),
                                       backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr("abstractmusic.backends.acestep._lazy_import_torch", lambda: fake_torch)
    backend = AceStepBackend(config=AceStepBackendConfig(device="cpu", model_id="someone/acestep-finetune"))
    pipe = _Pipe()
    monkeypatch.setattr(backend, "_load_pipe", lambda **kw: pipe)
    backend._pipe_device = "cpu"
    return backend, ran


def _req(**kw):
    from abstractmusic.types import AudioGenerationRequest

    kw.setdefault("prompt", "calm piano")
    kw.setdefault("duration_s", 10.0)
    return AudioGenerationRequest(**kw)


@pytest.mark.unit
def test_acestep_prompt_over_256_tokens_as_formatted_is_refused_before_generation(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend, ran = _acestep(monkeypatch)
    # 252 words + 3 template words + end token = 256: accepted. One more word: refused.
    meta = backend.generate_audio(_req(prompt=_words(252))).metadata
    assert meta["text_lengths"]["prompt"]["tokens"] == 256 and meta["text_lengths"]["prompt"]["limit"] == 256
    with pytest.raises(MusicRequestError, match=r"prompt is 257 tokens .*at most 256 tokens .*Nothing is cut"):
        backend.generate_audio(_req(prompt=_words(253)))
    assert len(ran) == 1


@pytest.mark.unit
def test_acestep_lyrics_over_2048_tokens_are_refused(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend, ran = _acestep(monkeypatch)
    with pytest.raises(MusicRequestError, match=r"lyrics is 2049 tokens .*at most 2048"):
        backend.generate_audio(_req(lyrics=_words(2046)))
    assert ran == []


@pytest.mark.unit
def test_acestep_pipeline_that_truncates_but_cannot_be_counted_is_refused(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend, ran = _acestep(monkeypatch, tokenizer=False)
    with pytest.raises(MusicRequestError, match="cut unseen"):
        backend.generate_audio(_req())
    assert ran == []


# --------------------------------------------------------------------------- Stable Audio Open / 3

def _conditioned_model(limit):
    cond = types.SimpleNamespace(tokenizer=_Tok(), max_length=limit)
    return types.SimpleNamespace(conditioner=types.SimpleNamespace(conditioners={"prompt": cond}))


@pytest.mark.unit
def test_stable_audio_open_prompt_over_the_configured_max_length_is_refused(monkeypatch):
    from abstractmusic.backends import stable_audio as sa
    from abstractmusic.prompt_planner import MusicRequestError

    backend = sa.StableAudioBackend(config=sa.StableAudioBackendConfig(device="cpu"))
    generated = []

    def _preload(device_override=None):
        backend._model = _conditioned_model(64)  # model_config.json of stable-audio-open-small: max_length 64
        backend._model_config = {"sample_rate": 44100, "sample_size": 524288}
        backend._device = "cpu"

    monkeypatch.setattr(backend, "preload", _preload)
    monkeypatch.setattr(backend, "_generate_with_current_device",
                        lambda **kw: generated.append(kw) or [np.zeros((2, 524288), dtype=np.float32)])
    meta = backend.generate_audio(_req(prompt=_words(63), duration_s=3.0)).metadata
    assert meta["text_lengths"]["prompt"]["tokens"] == 64
    with pytest.raises(MusicRequestError, match=r"prompt is 65 tokens .*max_length 64"):
        backend.generate_audio(_req(prompt=_words(64), duration_s=3.0))
    assert len(generated) == 1


@pytest.mark.unit
def test_stable_audio3_runtime_refuses_before_sampling():
    from abstractmusic.backends import stable_audio_3 as sa3
    from abstractmusic.prompt_planner import MusicRequestError

    runtime = sa3._StableAudio3Runtime(sa3.StableAudio3BackendConfig(device="cpu"))
    runtime.model = _conditioned_model(256)  # model_config.json of the SA3 checkpoints: max_length 256
    runtime.load = lambda: None
    with pytest.raises(MusicRequestError, match=r"prompt is 257 tokens .*T5Gemma prompt conditioner's max_length 256"):
        runtime.generate(prompt=_words(256), duration_s=5.0, steps=8, cfg_scale=1.0, seed=1, sampler_type="pingpong",
                         duration_padding_sec=6.0, apg_scale=1.0, chunked_decode=True)
    assert sa3._prompt_length(_conditioned_model(256), _words(255), backend="B", encoder="T5Gemma")["tokens"] == 256


# --------------------------------------------------------------------------- MusicGen

@pytest.mark.unit
def test_musicgen_prompt_over_model_max_length_is_refused(monkeypatch):
    import sys

    from abstractmusic.backends.musicgen import MusicGenBackend, MusicGenBackendConfig
    from abstractmusic.prompt_planner import MusicRequestError

    generated = []

    class Processor:
        tokenizer = _Tok(model_max_length=512)

        @classmethod
        def from_pretrained(cls, model_id):
            return cls()

        def __call__(self, **kw):
            return {"input_ids": np.asarray([[1]])}

    class Model:
        config = types.SimpleNamespace(audio_encoder=types.SimpleNamespace(sampling_rate=32000),
                                       decoder=types.SimpleNamespace(num_codebooks=4))

        @classmethod
        def from_pretrained(cls, model_id, torch_dtype=None):
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kw):
            generated.append(kw)
            return np.zeros((1, 1, (kw["max_new_tokens"] - 3) * 640), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=Processor, MusicgenForConditionalGeneration=Model))
    fake_torch = types.SimpleNamespace(float16="float16", float32="float32", bfloat16="bfloat16", manual_seed=lambda s: None,
                                       no_grad=lambda: __import__("contextlib").nullcontext(),
                                       cuda=types.SimpleNamespace(is_available=lambda: False),
                                       backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr("abstractmusic.backends.musicgen._lazy_import_torch", lambda: fake_torch)
    backend = MusicGenBackend(config=MusicGenBackendConfig(device="cpu"))
    meta = backend.generate_audio(_req(prompt=_words(511), duration_s=2.0)).metadata
    assert meta["text_lengths"]["prompt"] == {"tokens": 512, "limit": 512, "unit": "tokens",
                                              "source": "the text encoder tokenizer's model_max_length 512"}
    with pytest.raises(MusicRequestError, match=r"prompt is 513 tokens"):
        backend.generate_audio(_req(prompt=_words(512), duration_s=2.0))
    assert len(generated) == 1


# --------------------------------------------------------------------------- generic Diffusers

@pytest.mark.unit
def test_diffusers_text_over_a_tokenizer_model_max_length_is_refused_and_vits_is_skipped():
    from abstractmusic.backends.diffusers_audio import _pipeline_text_lengths
    from abstractmusic.prompt_planner import MusicRequestError

    VitsTokenizer = type("VitsTokenizer", (_Tok,), {})
    pipe = types.SimpleNamespace(tokenizer=_Tok(model_max_length=8), tokenizer_2=VitsTokenizer(model_max_length=2))
    out = _pipeline_text_lengths(pipe, _words(7), "noise", backend="B")
    assert out["prompt@tokenizer"]["tokens"] == 8 and "prompt@tokenizer_2" not in out
    with pytest.raises(MusicRequestError, match=r"negative_prompt is 9 tokens"):
        _pipeline_text_lengths(pipe, "ok", _words(8), backend="B")
    huge = types.SimpleNamespace(tokenizer=_Tok(model_max_length=int(1e30)))
    assert _pipeline_text_lengths(huge, "x", None, backend="B")["checked"] is False
