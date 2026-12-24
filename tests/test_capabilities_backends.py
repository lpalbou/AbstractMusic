"""Every shipped backend agrees with the capability block of the model it runs.

A DIRECT call to the backend's real `generate_audio` (no MusicManager in between), with
the runtime replaced by a stub that stops at the stage where the request would run:
the HTTP call (remote backends), the pipeline call (ACE-Step, generic Diffusers), the
runtime call (Stable Audio 3, MiniMax-Music3) or the model load (MusicGen, Stable Audio
Open). Nothing is downloaded, loaded or sent.

For every input and control the block establishes:
  unsupported               -> the backend refuses a request that uses it;
  native/prompt/post/inherent -> the backend accepts it (and, where the stage shows the
                               request, the value reaches the HTTP body, the pipeline
                               arguments or the caption);
plus every `requires` / `excludes` relation, the duration limits and the formats.
The expectations are read from the block at run time, so flipping a block value turns
this test red. A value the block leaves null is not asserted.
"""

from __future__ import annotations

import io
import json
import types
import urllib.request
import wave
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from abstractmusic.capabilities import Feature, MusicModelCapabilities
from abstractmusic.model_capabilities import default_registry
from abstractmusic.types import AudioGenerationRequest


class _Reached(Exception):
    """The request got to the stage where it would run (payload = what reached it)."""

    def __init__(self, payload: Any):
        super().__init__("reached")
        self.payload = payload


# --------------------------------------------------------------------------- harnesses


class _Tokenizer:
    """A Hugging Face-style tokenizer: one token per word plus two special tokens (a lower bound
    for any real tokenizer, so a text over the limit here is over it for the real one)."""

    def __init__(self, model_max_length=None):
        self.model_max_length = model_max_length

    def __call__(self, text, truncation=False, **kwargs):
        return {"input_ids": [1] * (len(str(text).split()) + 2)}




def _remote(monkeypatch) -> None:
    def urlopen(req, *args, **kwargs):
        body = getattr(req, "data", None)
        raise _Reached({"url": getattr(req, "full_url", str(req)), "body": body.decode("utf-8") if body else ""})

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


def _acemusic(monkeypatch, model_id):
    from abstractmusic.backends.acemusic import AceMusicBackend, AceMusicBackendConfig

    _remote(monkeypatch)
    return AceMusicBackend(config=AceMusicBackendConfig(base_url="http://acestep.self-hosted.test:8001", api_key="test-key"))


def _elevenlabs(monkeypatch, model_id):
    from abstractmusic.backends.elevenlabs_music import ElevenLabsMusicBackend, ElevenLabsMusicBackendConfig

    _remote(monkeypatch)
    return ElevenLabsMusicBackend(config=ElevenLabsMusicBackendConfig(api_key="test-key"))


def _acestep(monkeypatch, model_id):
    from abstractmusic.backends import acestep
    from abstractmusic.backends.acestep import AceStepBackend, AceStepBackendConfig

    class _Gen:
        def __init__(self, device=None):
            self.device, self.seed = device, None

        def manual_seed(self, seed):
            self.seed = seed
            return self

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16", float16="fp16", float32="fp32", Generator=_Gen,
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )

    class _Pipe:
        """The AceStepPipeline call signature (diffusers 0.38), stopping at the call."""

        sample_rate = 48000
        vae = types.SimpleNamespace(enable_tiling=lambda: None)
        tokenizer = _Tokenizer()

        @staticmethod
        def _format_prompt(*, prompt, lyrics, vocal_language, audio_duration, instruction, bpm, keyscale, timesignature):
            """Shaped like AceStepPipeline._format_prompt (diffusers 0.38): an instruction template,
            the caption and a metadata line; the lyrics under a language header."""

            text = (f"# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n{prompt}\n\n"
                    f"# Metas\n- bpm: {bpm}\n- timesignature: {timesignature}\n- keyscale: {keyscale}\n- duration: {audio_duration}")
            return text, f"# Languages\n{vocal_language}\n\n# Lyric\n{lyrics}"

        @classmethod
        def from_pretrained(cls, model, **kwargs):
            return cls()

        def to(self, device):
            return self

        def __call__(self, *, prompt, lyrics, audio_duration, vocal_language, num_inference_steps,
                     guidance_scale=7.0, shift=3.0, generator=None, bpm=None, keyscale=None, timesignature=None,
                     max_text_length=256, max_lyric_length=2048):
            raise _Reached({**{k: v for k, v in locals().items() if k not in ("self", "generator")},
                            "seed": getattr(generator, "seed", None)})

    monkeypatch.setattr(acestep, "_lazy_import_torch", lambda: fake_torch)
    monkeypatch.setattr(acestep, "_lazy_import_acestep_pipeline", lambda: _Pipe)
    from _hf_layout import cache_whole_pipeline

    cache_whole_pipeline(model_id)  # its weights are here, as in a real run: the stub loads
    return AceStepBackend(config=AceStepBackendConfig(model_id=model_id, device="cpu"))


def _musicgen(monkeypatch, model_id):
    from abstractmusic.backends import musicgen
    from abstractmusic.backends.musicgen import MusicGenBackend, MusicGenBackendConfig

    import contextlib

    seeds = []

    class _Processor:
        tokenizer = _Tokenizer(model_max_length=512)  # the T5 tokenizer's model_max_length (checkpoint files)

        def __call__(self, text, **kwargs):
            return {"text": text[0]}

    class _Model:
        config = types.SimpleNamespace(decoder=types.SimpleNamespace(num_codebooks=4),
                                       audio_encoder=types.SimpleNamespace(sampling_rate=32000))

        def generate(self, **kwargs):
            raise _Reached({**kwargs, "seed": seeds[-1] if seeds else None})

    def preload(self):
        self._processor, self._model, self._device = _Processor(), _Model(), "cpu"

    fake_torch = types.SimpleNamespace(manual_seed=seeds.append, no_grad=contextlib.nullcontext,
                                       cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(MusicGenBackend, "preload", preload)
    monkeypatch.setattr(musicgen, "_lazy_import_torch", lambda: fake_torch)
    return MusicGenBackend(config=MusicGenBackendConfig(model_id=model_id))


def _stable_audio(monkeypatch, model_id):
    from abstractmusic.backends.stable_audio import StableAudioBackend, StableAudioBackendConfig

    cond = types.SimpleNamespace(tokenizer=_Tokenizer(), max_length=64)  # model_config.json (backends worker)

    def preload(self, *, device_override=None):
        self._model = types.SimpleNamespace(conditioner=types.SimpleNamespace(conditioners={"prompt": cond}))
        self._model_config = {"sample_rate": 44100, "sample_size": 524288}
        self._device = "cpu"

    def generate(self, **settings):
        raise _Reached(settings)

    monkeypatch.setattr(StableAudioBackend, "preload", preload)
    monkeypatch.setattr(StableAudioBackend, "_generate_with_current_device", generate)
    return StableAudioBackend(config=StableAudioBackendConfig(model_id=model_id))


def _stable_audio_3(monkeypatch, model_id):
    from abstractmusic.backends.stable_audio_3 import StableAudio3Backend, StableAudio3BackendConfig

    from abstractmusic.backends import stable_audio_3

    backend = StableAudio3Backend(config=StableAudio3BackendConfig(model_id=model_id))
    runtime = backend._runtime
    cond = types.SimpleNamespace(tokenizer=_Tokenizer(), max_length=256)  # model_config.json (backends worker)

    def load():
        runtime.model = types.SimpleNamespace(conditioner=types.SimpleNamespace(conditioners={"prompt": cond}))

    def torch_stage():
        raise _Reached(None)

    monkeypatch.setattr(runtime, "load", load)
    monkeypatch.setattr(stable_audio_3, "_apply_runtime_flags", lambda config: None)
    monkeypatch.setattr(stable_audio_3, "_lazy_import_torch", torch_stage)
    real = runtime.generate

    def generate(**settings):
        try:
            real(**settings)
        except _Reached:
            raise _Reached(settings) from None
        raise AssertionError("the stub stage was not reached")

    monkeypatch.setattr(runtime, "generate", generate)
    return backend


def _minimax(monkeypatch, model_id, tmp_path):
    import abstractmusic.backends.minimax_music3 as mm3
    from abstractmusic.runtimes.minimax_music3 import contract

    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_check_runtime_installed", lambda self: None)

    class _Encoding:
        def __init__(self, ids):
            self.ids = ids

    class _Tokenizer:
        """One token per whitespace-separated word, wrapped in the checkpoint's structure ids
        (the MiniMax-Music3 tests' fake), so the backend's token budget check runs."""

        def encode(self, text):
            head, tail = list(contract.TEMPLATE_TOKEN_IDS[:5]), list(contract.TEMPLATE_TOKEN_IDS[5:])
            return _Encoding(head[:2] + [1] * max(1, len(str(text).split())) + head[2:] + tail)

    monkeypatch.setattr(mm3, "_load_tokenizer", lambda snapshot: _Tokenizer())
    root = tmp_path / "mm3"
    for name in contract.COMPONENT_FOLDERS:
        (root / name).mkdir(parents=True)
        if name == "tokenizer":
            (root / name / "tokenizer.json").write_text("{}")
            continue
        (root / name / "config.json").write_text("{}")
        weights = "model.safetensors" if name == "language_model" else "diffusion_pytorch_model.safetensors"
        (root / name / weights).write_bytes(b"\0")

    class _Runtime:
        runtime_name = "stub"
        is_loaded = True

        def __init__(self, snapshot, **options):
            pass

        def load(self):
            pass

        def unload(self):
            pass

        def describe(self):
            return {"runtime": "stub", "device": "cpu", "dtype": "float32"}

        def generate(self, caption, lyrics, settings, *, progress=None):
            raise _Reached({"caption": caption, "lyrics": lyrics, "settings": repr(settings)})

    return mm3.MiniMaxMusic3Backend(
        config=mm3.MiniMaxMusic3BackendConfig(model_id=str(root), runtime_factory=lambda s, **kw: _Runtime(s, **kw))
    )


def _heartmula(monkeypatch, model_id, tmp_path):
    import json

    import abstractmusic.backends.heartmula as hm

    monkeypatch.setattr(hm.HeartMuLaBackend, "_check_runtime_installed", lambda self: None)

    class _Encoding:
        def __init__(self, ids):
            self.ids = ids

    class _Tokenizer:
        """One token per word plus BOS and EOS, like the real tokenizer's encode(); the
        backend's position-budget check runs on it."""

        def encode(self, text):
            return _Encoding([128000] + [1] * max(1, len(str(text).split())) + [128001])

    monkeypatch.setattr(hm, "_load_tokenizer", lambda snapshots: _Tokenizer())
    root = tmp_path / "heartmula"
    for name in ("model", "codec"):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}))
        (folder / "model-00001-of-00001.safetensors").write_bytes(b"\0")
    (root / "tokenizer").mkdir()
    (root / "tokenizer" / "tokenizer.json").write_text("{}")
    (root / "tokenizer" / "gen_config.json").write_text("{}")

    class _Runtime:
        runtime_name = "stub"
        is_loaded = True

        def __init__(self, snapshots, **options):
            pass

        def load(self):
            pass

        def unload(self):
            pass

        def describe(self):
            return {"runtime": "stub", "device": "cpu", "dtype": "float32"}

        def generate(self, tags, lyrics, settings, progress=None):
            raise _Reached({"tags": tags, "lyrics": lyrics, "settings": repr(settings)})

    return hm.HeartMuLaBackend(
        config=hm.HeartMuLaBackendConfig(
            model_id=str(root / "model"),
            codec_dir=str(root / "codec"),
            tokenizer_dir=str(root / "tokenizer"),
            runtime_factory=lambda s, **kw: _Runtime(s, **kw),
        )
    )


def _diffusers(monkeypatch, model_id):
    from abstractmusic.backends import diffusers_audio
    from abstractmusic.backends.diffusers_audio import DiffusersAudioBackend, DiffusersAudioBackendConfig

    class _Gen:
        def __init__(self, device=None):
            self.seed = None

        def manual_seed(self, seed):
            self.seed = seed
            return self

    class _Pipe:
        """An AudioLDM2-like pipeline signature, stopping at the call."""

        vae = types.SimpleNamespace(sampling_rate=16000)
        tokenizer = _Tokenizer(model_max_length=77)  # read at load time from the pipeline's tokenizer

        def __call__(self, prompt, num_inference_steps=50, guidance_scale=3.5, negative_prompt=None, generator=None,
                     audio_length_in_s=None):
            raise _Reached({"prompt": prompt, "num_inference_steps": num_inference_steps, "guidance_scale": guidance_scale,
                            "negative_prompt": negative_prompt, "seed": getattr(generator, "seed", None),
                            "audio_length_in_s": audio_length_in_s})

    monkeypatch.setattr(diffusers_audio, "_lazy_import_torch", lambda: types.SimpleNamespace(Generator=_Gen))
    monkeypatch.setattr(DiffusersAudioBackend, "_load_pipe", lambda self, **kw: _Pipe())
    return DiffusersAudioBackend(config=DiffusersAudioBackendConfig(model_id="someone/audio-model"))


#: block key -> (harness, model id given to the backend)
SHIPPED: Dict[str, Tuple[Callable[..., Any], str]] = {
    "acemusic/ace-step-api": (_acemusic, "acemusic/ace-step-api"),
    "elevenlabs/music_v1": (_elevenlabs, "elevenlabs/music_v1"),
    "ACE-Step/acestep-v15-xl-turbo-diffusers": (_acestep, "ACE-Step/acestep-v15-xl-turbo-diffusers"),
    "ACE-Step/acestep-v15-xl-sft-diffusers": (_acestep, "ACE-Step/acestep-v15-xl-sft-diffusers"),
    "ACE-Step/acestep-v15-xl-base-diffusers": (_acestep, "ACE-Step/acestep-v15-xl-base-diffusers"),
    "facebook/musicgen-small": (_musicgen, "facebook/musicgen-small"),
    "stabilityai/stable-audio-open-small": (_stable_audio, "stabilityai/stable-audio-open-small"),
    "stabilityai/stable-audio-3-small-music": (_stable_audio_3, "small-music"),
    "stabilityai/stable-audio-3-small-sfx": (_stable_audio_3, "small-sfx"),
    "stabilityai/stable-audio-3-medium": (_stable_audio_3, "medium"),
    "MiniMaxAI/MiniMax-Music3": (_minimax, "MiniMaxAI/MiniMax-Music3"),
    "HeartMuLa/HeartMuLa-oss-3B-happy-new-year": (_heartmula, "HeartMuLa/HeartMuLa-oss-3B-happy-new-year"),
    "generic:diffusers": (_diffusers, "someone/audio-model"),
}


def _block(key: str) -> MusicModelCapabilities:
    reg = default_registry()
    return reg.generic_capabilities("diffusers") if key == "generic:diffusers" else reg.capabilities(key)


def _make(key, monkeypatch, tmp_path):
    harness, model_id = SHIPPED[key]
    if harness in (_minimax, _heartmula):
        return harness(monkeypatch, model_id, tmp_path)
    return harness(monkeypatch, model_id)


def _run(backend, **fields) -> Tuple[str, Any]:
    """("accepted", payload) when the request reached the stub stage, else ("refused", error)."""

    extra = fields.pop("extra", {})
    fields.setdefault("prompt", "a calm piano piece")
    request = AudioGenerationRequest(extra=dict(extra), **fields)
    try:
        backend.generate_audio(request)
    except _Reached as reached:
        return "accepted", reached.payload
    except (ValueError, RuntimeError) as error:  # MusicRequestError, CapabilityNotSupportedError, ValueError
        cause = error
        while cause is not None:
            if isinstance(cause, _Reached):
                return "accepted", cause.payload
            cause = cause.__cause__ or cause.__context__
        return "refused", error
    return "accepted", None


# --------------------------------------------------------------------------- request values

#: capability -> (request fields, text expected at the stage when it shows the request)
SAMPLES: Dict[str, Tuple[Dict[str, Any], Optional[Tuple[str, ...]]]] = {
    "lyrics": ({"lyrics": "[verse]\nla la lune"}, ("la la lune",)),
    "vocal_language": ({"vocal_language": "fr", "lyrics": "[verse]\nla la lune"}, ("fr", "French")),
    "negative_prompt": ({"negative_prompt": "accordion"}, ("accordion",)),
    "reference_audio": ({"extra": {"reference_audio": "reference.wav"}}, None),
    "source_audio": ({"extra": {"source_audio": "source.wav"}}, None),
    "video": ({"extra": {"video": "clip.mp4"}}, None),
    "composition_plan": (
        {"composition_plan": {"sections": [{"section_name": "Verse", "duration_ms": 10000, "lines": ["la la lune"]}]}},
        ("la la lune",),
    ),
    "seed": ({"seed": 7351}, ("7351",)),
    "inference_steps": ({"num_inference_steps": 13}, ("13",)),
    "guidance_scale": ({"guidance_scale": 2.25}, ("2.25",)),
    "tempo": ({"extra": {"bpm": 123}}, ("123",)),
    "key": ({"extra": {"keyscale": "A minor"}}, ("A minor", "key is A, and scale is minor")),
    "time_signature": ({"extra": {"timesignature": "3/4"}}, ("3/4",)),
    "style_tags": ({"extra": {"positive_styles": ["bossa nova"]}}, ("bossa nova",)),
    "instrumental_switch": ({"extra": {"instrumental": True}}, ("nstrumental",)),
    "early_end": ({"extra": {"allow_early_end": True}}, None),
    "fade": ({"extra": {"fade_out_s": 1.0}}, None),
}
#: Not request fields of their own: section tags and structure live in the lyrics;
#: negative styles are an input of the planning step (tested through MusicManager below).
NOT_DIRECT = ("prompt", "section_tags", "structure", "negative_styles")


def _merge(*parts: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for part in parts:
        for key, value in part.items():
            if key == "extra":
                out.setdefault("extra", {}).update(value)
            else:
                out[key] = value
    return out


def _request_for(block: MusicModelCapabilities, name: str) -> Dict[str, Any]:
    fields, _ = SAMPLES[name]
    feature = block.feature(name)
    parts = [fields]
    if isinstance(feature, Feature) and feature.range is not None:
        low, high = feature.range
        key, value = next(iter((fields.get("extra") or {k: v for k, v in fields.items() if k != "extra"}).items()))
        if not low <= float(value) <= high:
            value = feature.default if feature.default is not None else (low + high) / 2
            parts = [{"extra": {key: value}} if "extra" in fields else {key: value}]
    if isinstance(feature, Feature) and feature.requires:
        parts.append(SAMPLES[feature.requires[0]][0])
    if isinstance(feature, Feature) and feature.excludes and "prompt" in feature.excludes:
        parts.append({"prompt": ""})
    if name not in ("lyrics", "vocal_language") and block.inputs.lyrics.supported and name != "instrumental_switch":
        pass  # a singing model accepts a request without lyrics (an instrumental)
    return _merge(*parts)


def _cases():
    for key in SHIPPED:
        block = _block(key)
        for group in (block.inputs, block.controls):
            for name, feature in group.items():
                if name in NOT_DIRECT or feature.support is None:
                    continue
                yield pytest.param(key, name, id=f"{key}:{name}")


# --------------------------------------------------------------------------- tests


@pytest.mark.unit
@pytest.mark.parametrize("key", list(SHIPPED))
def test_a_plain_request_reaches_the_stub_stage(key, monkeypatch, tmp_path):
    """The harness works: a request with nothing in it is accepted (otherwise every refusal
    below could be a broken harness)."""

    outcome, detail = _run(_make(key, monkeypatch, tmp_path))
    assert outcome == "accepted", detail


@pytest.mark.unit
@pytest.mark.parametrize("key, name", list(_cases()))
def test_the_backend_honours_or_refuses_what_the_block_says(key, name, monkeypatch, tmp_path):
    block = _block(key)
    feature = block.feature(name)
    backend = _make(key, monkeypatch, tmp_path)
    fields = _request_for(block, name)
    outcome, detail = _run(backend, **fields)
    if feature.support == "unsupported":
        assert outcome == "refused", f"{key}: block says {name} unsupported, the backend accepted {fields} ({detail})"
        return
    assert outcome == "accepted", f"{key}: block says {name} {feature.support}, the backend refused {fields}: {detail}"
    expected = SAMPLES[name][1]
    if expected is not None and detail is not None and feature.support != "inherent":  # inherent: nothing is sent
        shown = json.dumps(detail, default=str) if not isinstance(detail, str) else detail
        assert any(needle in shown for needle in expected), f"{key}: {name} accepted but {expected} not in {shown[:400]}"


def _relation_cases():
    for key in SHIPPED:
        block = _block(key)
        for group in (block.inputs, block.controls):
            for name, feature in group.items():
                if not feature.supported or name in NOT_DIRECT:
                    continue
                for other in feature.requires or ():
                    yield pytest.param(key, name, "requires", other, id=f"{key}:{name}-requires-{other}")
                for other in feature.excludes or ():
                    if other in SAMPLES or other == "prompt":
                        yield pytest.param(key, name, "excludes", other, id=f"{key}:{name}-excludes-{other}")


@pytest.mark.unit
@pytest.mark.parametrize("key, name, relation, other", list(_relation_cases()))
def test_requires_and_excludes_hold_in_the_backend(key, name, relation, other, monkeypatch, tmp_path):
    block = _block(key)
    backend = _make(key, monkeypatch, tmp_path)
    fields = dict(SAMPLES[name][0])
    if relation == "requires":
        alone = _merge(fields, {"prompt": ""} if "prompt" in (block.feature(name).excludes or ()) else {})
        outcome, detail = _run(backend, **alone)
        assert outcome == "refused", f"{key}: {name} requires one of {block.feature(name).requires}, accepted alone ({detail})"
        companion = SAMPLES[other][0]
        if isinstance(block.feature(other), Feature) and "prompt" in (block.feature(other).excludes or ()):
            companion = _merge(companion, {"prompt": ""})
        outcome, detail = _run(backend, **_merge(fields, companion))
        assert outcome == "accepted", f"{key}: {name} with {other} refused: {detail}"
    else:
        with_other = _merge(fields, {"prompt": "a calm piano piece"} if other == "prompt" else SAMPLES[other][0])
        outcome, detail = _run(backend, **with_other)
        assert outcome == "refused", f"{key}: {name} excludes {other}, the backend accepted both ({detail})"


@pytest.mark.unit
@pytest.mark.parametrize("key", list(SHIPPED))
def test_duration_limits_and_formats_hold_in_the_backend(key, monkeypatch, tmp_path):
    block = _block(key)
    out = block.output
    backend = _make(key, monkeypatch, tmp_path)
    problems: List[str] = []
    singing: Dict[str, Any] = {}
    if out.max_duration_s is not None:
        outcome, detail = _run(backend, duration_s=out.max_duration_s, **singing)
        if outcome != "accepted":
            problems.append(f"max {out.max_duration_s:g} s refused: {detail}")
        outcome, detail = _run(backend, duration_s=out.max_duration_s + 1, **singing)
        if outcome != "refused":
            problems.append(f"{out.max_duration_s + 1:g} s (above the block's maximum) accepted")
    if out.min_duration_s:
        outcome, detail = _run(backend, duration_s=out.min_duration_s / 2, **singing)
        if outcome != "refused":
            problems.append(f"{out.min_duration_s / 2:g} s (below the block's minimum) accepted")
    for fmt in out.formats:
        outcome, detail = _run(backend, format=fmt)
        if outcome != "accepted":
            problems.append(f"format {fmt} (in the block) refused: {detail}")
    for fmt in ("wav", "mp3", "flac"):
        if fmt in out.formats:
            continue
        outcome, detail = _run(backend, format=fmt)
        if outcome != "refused":
            problems.append(f"format {fmt} (not in the block) accepted")
    assert problems == [], f"{key}: {problems}"


@pytest.mark.unit
@pytest.mark.parametrize("key", [k for k in SHIPPED if k not in ("generic:diffusers",)])
def test_negative_styles_through_planning_follow_the_block(key, monkeypatch, tmp_path):
    """negative_styles is an input of the planning step: MusicManager with planning=True
    honours it exactly where the block says the model supports it."""

    from abstractmusic.music_manager import MusicManager
    from abstractmusic.prompt_planner import MusicRequestError

    block = _block(key)
    backend = _make(key, monkeypatch, tmp_path)
    try:
        MusicManager(backend=backend).generate_audio("a calm piano piece", planning=True, negative_styles=["accordion"])
        outcome, detail = "accepted", None
    except _Reached as reached:
        outcome, detail = "accepted", reached.payload
    except (MusicRequestError, ValueError) as error:
        outcome, detail = "refused", error
    if block.controls.negative_styles.support == "unsupported":
        assert outcome == "refused", f"{key}: block says negative_styles unsupported, planning accepted it"
    elif block.controls.negative_styles.supported:
        assert outcome == "accepted", f"{key}: block says negative_styles {block.controls.negative_styles.support}: {detail}"
        if isinstance(detail, dict) and "body" in detail:
            assert "accordion" in detail["body"], detail


def _range_cases():
    for key in SHIPPED:
        block = _block(key)
        for group in (block.inputs, block.controls):
            for name, feature in group.items():
                if feature.supported and feature.range is not None and name in SAMPLES:
                    yield pytest.param(key, name, id=f"{key}:{name}")


@pytest.mark.unit
@pytest.mark.parametrize("key, name", list(_range_cases()))
def test_a_ranged_value_is_accepted_inside_and_refused_outside(key, name, monkeypatch, tmp_path):
    block = _block(key)
    feature = block.feature(name)
    backend = _make(key, monkeypatch, tmp_path)
    fields = SAMPLES[name][0]
    field_key = next(iter(fields.get("extra") or {k: v for k, v in fields.items() if k != "extra"}))
    in_extra = "extra" in fields
    extras = [SAMPLES[r][0] for r in (feature.requires or ())[:1]]
    low, high = (int(v) if float(v).is_integer() else v for v in feature.range)
    for value, expected in ((low, "accepted"), (high, "accepted"), (low - 1, "refused"), (high + 1, "refused")):
        request = _merge({"extra": {field_key: value}} if in_extra else {field_key: value}, *extras)
        outcome, detail = _run(backend, **request)
        assert outcome == expected, f"{key}: {field_key}={value} with range {list(feature.range)}: {outcome} ({detail})"


#: Combinations a backend may refuse although each part alone is accepted.
COMBINATIONS = [("instrumental_switch", "lyrics"), ("composition_plan", "prompt"), ("seed", "prompt")]


def _combination_cases():
    for key in SHIPPED:
        for name, other in COMBINATIONS:
            yield pytest.param(key, name, other, id=f"{key}:{name}+{other}")


@pytest.mark.unit
@pytest.mark.parametrize("key, name, other", list(_combination_cases()))
def test_a_combination_the_backend_refuses_is_declared_in_the_block(key, name, other, monkeypatch, tmp_path):
    """Read from the backend, checked against the block: the block's `excludes` lists exactly
    the combinations the backend refuses (dropping a relation from the block turns this red)."""

    block = _block(key)
    feature = block.feature(name)
    if not feature.supported or (other != "prompt" and not block.feature(other).supported):
        pytest.skip("not both supported")
    backend = _make(key, monkeypatch, tmp_path)
    alone = _merge(SAMPLES[name][0], {"prompt": ""} if "prompt" in (feature.excludes or ()) else {})
    for required in (feature.requires or ())[:1]:
        alone = _merge(alone, SAMPLES[required][0])
    if _run(backend, **alone)[0] != "accepted":
        pytest.skip(f"{name} is refused alone on this backend (covered elsewhere)")
    both = _merge(alone, {"prompt": "a calm piano piece"} if other == "prompt" else SAMPLES[other][0])
    refused = _run(backend, **both)[0] == "refused"
    assert refused == (other in (feature.excludes or ())), f"{key}: {name}+{other} refused={refused}, excludes={feature.excludes}"



#: A limit read at load time (generic Diffusers: max null in the block): the stub's number.
STUB_LIMITS = {("generic:diffusers", "prompt"): 77}


def _limit_cases():
    for key in SHIPPED:
        block = _block(key)
        for field in ("prompt", "lyrics"):
            limit = getattr(block.limits, field)
            if limit.overflow is None or (limit.max is None and (key, field) not in STUB_LIMITS):
                continue
            if field == "lyrics" and not block.inputs.lyrics.supported:
                continue
            yield pytest.param(key, field, id=f"{key}:{field}")


@pytest.mark.unit
@pytest.mark.parametrize("key, field", list(_limit_cases()))
def test_a_text_over_the_limit_is_refused_or_cut_as_the_block_says(key, field, monkeypatch, tmp_path):
    """limits.<field>: one unit over `max` is refused by a direct backend call when the block
    says "refused", and accepted (the pipeline cuts it) when it says "truncated"; at `max`
    (characters) it is accepted. Tokens are counted as one per word, a lower bound for
    every tokenizer, so max + 1 words is over a token limit."""

    block = _block(key)
    limit = getattr(block.limits, field)
    top = limit.max if limit.max is not None else STUB_LIMITS[(key, field)]
    backend = _make(key, monkeypatch, tmp_path)

    def text(units: int) -> str:
        return "a" * units if limit.unit == "characters" else " ".join(["la"] * units)

    over = text(top + 1)
    fields = {"prompt": over} if field == "prompt" else {"lyrics": "[verse]\n" + over}
    outcome, detail = _run(backend, **fields)
    expected = "refused" if limit.overflow == "refused" else "accepted"
    assert outcome == expected, f"{key}: {field} of {top + 1} {limit.unit} with overflow {limit.overflow}: {outcome} ({detail})"
    # Well under the limit (half of it, leaving room for a template the backend adds) is accepted.
    under = text(max(1, top // 2))
    outcome, detail = _run(backend, **({"prompt": under} if field == "prompt" else {"lyrics": "[verse]\n" + under}))
    assert outcome == "accepted", f"{key}: a {field} of {top // 2} {limit.unit or 'units'} (under {top}) refused: {detail}"
    if limit.unit == "tokens" and limit.max is not None and not key.startswith(("ACE-Step/", "MiniMaxAI/", "HeartMuLa/")):
        # (HeartMuLa: the budget is shared with the lyrics and the audio frames, so "exactly max" never fits.)
        # No template is added: max - 2 words is exactly `max` tokens with the two special
        # tokens, so a block limit above the model's real one turns this red.
        at = text(limit.max - 2)
        outcome, detail = _run(backend, **({"prompt": at} if field == "prompt" else {"lyrics": at}))
        assert outcome == "accepted", f"{key}: a {field} of exactly {limit.max} tokens refused: {detail}"
    if limit.unit == "characters" and field == "prompt":
        outcome, detail = _run(backend, prompt=text(limit.max))
        assert outcome == "accepted", f"{key}: a prompt of exactly {limit.max} characters refused: {detail}"
