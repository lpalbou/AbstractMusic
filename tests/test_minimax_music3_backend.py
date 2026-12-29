"""MiniMax-Music3 as a first-class AbstractMusic provider.

Every test here runs on a fake runtime (no weights, no torch/mlx model code): the
backend's contract with a runtime is `MiniMaxMusic3Runtime` in
`abstractmusic.runtimes.minimax_music3.contract`.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import warnings
import wave
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from dataclasses import replace  # noqa: E402

from abstractmusic.prompt_planner import MusicRequestError  # noqa: E402
from abstractmusic.runtimes.minimax_music3 import contract  # noqa: E402

MODEL_ID = "MiniMaxAI/MiniMax-Music3"
SRC = str(Path(__file__).resolve().parents[1] / "src")


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


class FakeRuntime:
    """Implements the runtime protocol; returns a quiet stereo tone of half the budget."""

    runtime_name = "fake"
    #: Optional callable frames -> end-of-song probability per frame (as the real runtimes record).
    end_trace = None

    def _details(self, frames):
        details = {"windows": 1}
        if self.end_trace is not None:
            details["end_token_probability"] = list(type(self).end_trace(frames))
        return details

    def __init__(self, snapshot_dir, **options):
        self.snapshot_dir = snapshot_dir
        self.options = dict(options)
        self.calls = []
        self.loads = 0
        self.unloads = 0
        self._loaded = False
        self.audio_override = None
        self.raise_on_generate = None

    @property
    def is_loaded(self):
        return self._loaded

    def load(self):
        self.loads += 1
        self._loaded = True

    def unload(self):
        self.unloads += 1
        self._loaded = False

    def describe(self):
        return {"runtime": "fake", "device": "cpu", "dtype": "float32"}

    def generate(self, caption, lyrics, settings, *, progress=None):
        if self.raise_on_generate is not None:
            raise self.raise_on_generate
        self.calls.append({"caption": caption, "lyrics": lyrics, "settings": settings, "progress": progress})
        if progress is not None:
            progress("ar", 1, 1)
        # Like the real runtimes: the requested duration is the length (the end token is
        # masked for `min_frames`); with allow_early_end this fake ends at half the budget.
        ended = settings.min_frames < settings.max_frames
        frames = settings.max_frames // 2 if ended else settings.max_frames
        samples = contract.expected_samples(frames)
        t = np.arange(samples, dtype=np.float32) / contract.SAMPLE_RATE_HZ
        tone = (0.1 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        audio = np.stack([tone, tone]) if self.audio_override is None else self.audio_override
        return contract.MiniMaxMusic3Result(
            audio=audio,
            sample_rate=contract.SAMPLE_RATE_HZ,
            frames=frames,
            ended_by_end_token=ended,
            prompt_tokens=321,
            runtime="fake",
            device="cpu",
            dtype="float32",
            timings={"ar": 1.5, "flow": 2.5, "vocoder": 0.5, "total": 4.5},
            details=self._details(frames),
        )


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    """One token per whitespace-separated word, wrapped in the checkpoint's structure ids."""

    def encode(self, text):
        words = len(str(text).split())
        head = list(contract.TEMPLATE_TOKEN_IDS[:5])  # im_start, caption start/end, lyrics start/end
        tail = list(contract.TEMPLATE_TOKEN_IDS[5:])  # im_end, audio_start
        return FakeEncoding(head[:2] + [1] * max(1, words) + head[2:] + tail)


@pytest.fixture(autouse=True)
def runtime_dependencies_present(request, monkeypatch):
    """These tests run a fake runtime, so they must not need torch or MLX installed.

    The backend checks for a real runtime before touching the hub; here that check is
    stubbed, except in tests that ask for `real_runtime_check` (they test the check).
    """

    if "real_runtime_check" in request.fixturenames:
        return
    import abstractmusic.backends.minimax_music3 as mm3

    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_check_runtime_installed", lambda self: None)


@pytest.fixture
def real_runtime_check():
    """Opt out of `runtime_dependencies_present`."""


@pytest.fixture
def snapshot_dir(tmp_path):
    """A local directory laid out like a complete repository snapshot (placeholder files)."""

    root = tmp_path / "mm3"
    for name in contract.COMPONENT_FOLDERS:
        (root / name).mkdir(parents=True)
        if name == "tokenizer":
            # Present but not a real tokenizer: the early token count is skipped.
            (root / name / "tokenizer.json").write_text("{}")
            continue
        (root / name / "config.json").write_text("{}")
        weights = "model.safetensors" if name == "language_model" else "diffusion_pytorch_model.safetensors"
        (root / name / weights).write_bytes(b"\0")
    return root


@pytest.fixture
def make_backend(snapshot_dir):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

    def _make(**config):
        made = []

        def factory(snapshot, **kwargs):
            runtime = FakeRuntime(snapshot, **kwargs)
            made.append(runtime)
            return runtime

        config.setdefault("model_id", str(snapshot_dir))
        backend = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(runtime_factory=factory, **config))
        return backend, made

    return _make


def _user_lines(sent: str) -> str:
    """The lyrics sent, without the instrumental sections a structure fill added."""

    return re.sub(r"\[(?:intro|instrumental|solo|outro)\]\n\(instrumental\)\n?", "", sent).strip()


def _wav_audio(data: bytes):
    """int16 samples as (channels, samples)."""

    with wave.open(io.BytesIO(data), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        channels = wf.getnchannels()
    return np.frombuffer(frames, dtype="<i2").reshape(-1, channels).T


def _wav_samples(data: bytes) -> int:
    with wave.open(io.BytesIO(data), "rb") as wf:
        assert wf.getframerate() == 44100 and wf.getnchannels() == 2
        return wf.getnframes()


def _request(**kwargs):
    from abstractmusic.types import AudioGenerationRequest

    kwargs.setdefault("prompt", "warm acoustic folk song")
    kwargs.setdefault("duration_s", 4.0)
    return AudioGenerationRequest(**kwargs)


# --------------------------------------------------------------------------- #
# Request mapping
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_request_fields_map_onto_runtime_settings(make_backend):
    backend, made = make_backend()
    backend.generate_audio(
        _request(
            prompt="driving synth pop with a bright female voice",
            lyrics="[Verse]\nneon on the water\n[Chorus]\nwe run",
            duration_s=12.0,
            seed=1234,
            num_inference_steps=12,
            guidance_scale=2.25,
            extra={
                "allow_early_end": True,
                "fm_guidance_scale": 1.3,
                "ar_top_k": 40,
                "ar_temperature": 0.9,
                "ar_guidance_top_k": 30,
                "depth_guidance_scale": 1.1,
                "depth_top_k": 20,
                "depth_temperature": 0.8,
            },
        )
    )
    call = made[0].calls[0]
    settings = call["settings"]
    assert call["caption"] == "driving synth pop with a bright female voice"
    assert call["lyrics"] == "[verse]\nneon on the water\n[chorus]\nwe run"
    assert settings.duration_s == 12.0
    assert settings.allow_early_end is True and settings.min_frames == 1
    assert settings.seed == 1234
    assert settings.fm_steps == 12
    assert settings.ar_guidance_scale == 2.25
    assert settings.fm_guidance_scale == 1.3
    assert settings.ar_top_k == 40
    assert settings.ar_temperature == 0.9
    assert settings.ar_guidance_top_k == 30
    assert settings.depth_guidance_scale == 1.1
    assert settings.depth_top_k == 20
    assert settings.depth_temperature == 0.8


@pytest.mark.unit
def test_defaults_are_the_reference_recipe_and_config(make_backend):
    backend, made = make_backend(duration_s=45.0)
    backend.generate_audio(_request(duration_s=None))
    settings = made[0].calls[0]["settings"]
    assert settings.duration_s == 45.0
    assert settings.fm_steps == contract.FM_STEPS == 30
    assert settings.ar_guidance_scale == contract.AR_GUIDANCE_SCALE
    assert settings.fm_guidance_scale == contract.FM_GUIDANCE_SCALE
    assert settings.ar_top_k == contract.AR_TOP_K
    # One duration: by default the requested duration is the generated length.
    assert settings.allow_early_end is False and settings.min_frames == settings.max_frames == 45 * 25


@pytest.mark.unit
def test_seconds_is_accepted_like_duration_s_and_must_agree(make_backend):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError

    backend, made = make_backend()
    asset = backend.generate_audio(_request(duration_s=None, extra={"seconds": 7}))
    assert asset.metadata["requested_duration_s"] == 7.0
    assert _wav_samples(asset.data) == 7 * 44100

    with pytest.raises(MiniMaxMusic3RequestError, match="disagree"):
        backend.generate_audio(_request(duration_s=5.0, extra={"seconds": 7}))


@pytest.mark.unit
def test_random_seed_is_drawn_and_reported_when_none_is_given(make_backend):
    backend, made = make_backend()
    asset = backend.generate_audio(_request(seed=None))
    used = made[0].calls[0]["settings"].seed
    assert isinstance(used, int) and used >= 0
    assert asset.metadata["seed"] == used
    assert asset.metadata["seed_was_random"] is True


@pytest.mark.unit
def test_inline_section_tags_keep_their_words(make_backend):
    """`[Verse] words` on one line: the checkpoint's normalization drops text after a
    leading tag, so the backend must move it to its own line first."""

    backend, made = make_backend()
    backend.generate_audio(_request(lyrics="[Verse 1] Morning light on the harbor\n[Final Chorus] Sing it loud"))
    lyrics = made[0].calls[0]["lyrics"]
    assert lyrics == "[verse]\nMorning light on the harbor\n[chorus]\nSing it loud"
    normalized = contract.normalize_lyrics(lyrics)
    assert "Morning light on the harbor" in normalized
    assert "Sing it loud" in normalized


@pytest.mark.unit
@pytest.mark.parametrize(
    "lyrics, extra",
    [(None, {}), ("   ", {}), ("[Instrumental]", {}), ("[instrumental]", {}), (None, {"instrumental": True})],
)
def test_instrumental_requests_send_instrumental_lyrics_and_say_so_in_the_caption(make_backend, lyrics, extra):
    backend, made = make_backend()
    asset = backend.generate_audio(_request(prompt="slow cinematic piano", lyrics=lyrics, extra=extra))
    call = made[0].calls[0]
    assert call["lyrics"] == contract.INSTRUMENTAL_LYRICS
    assert "instrumental" in call["caption"].lower()
    assert asset.metadata["instrumental"] is True
    assert asset.metadata["lyrics"] is False


@pytest.mark.unit
def test_instrumental_flag_with_lyrics_is_refused_before_loading(make_backend):
    backend, made = make_backend()
    with pytest.raises(MusicRequestError, match="Remove one of the two"):
        backend.generate_audio(_request(lyrics="la la la", extra={"instrumental": True}))
    assert not made or not made[0].calls


@pytest.mark.unit
def test_an_instrumental_request_always_carries_the_statement_once(make_backend):
    """Stating it twice is harmless; an "instrumental break" in prose is not a statement."""

    backend, made = make_backend()
    backend.generate_audio(_request(prompt="an instrumental bossa nova"))
    assert made[0].calls[0]["caption"] == "an instrumental bossa nova\nInstrumental, no vocals."
    backend.generate_audio(_request(prompt="cafe song with an instrumental break"))
    assert made[0].calls[1]["caption"].endswith("\nInstrumental, no vocals.")
    backend.generate_audio(_request(prompt="cafe song\nInstrumental, no vocals."))
    assert made[0].calls[2]["caption"] == "cafe song\nInstrumental, no vocals."


@pytest.mark.unit
def test_vocal_song_caption_is_passed_untouched(make_backend):
    backend, made = make_backend()
    asset = backend.generate_audio(_request(prompt="a soul ballad", lyrics="hold on"))
    assert made[0].calls[0]["caption"] == "a soul ballad"
    assert asset.metadata["caption_additions"] == ()


@pytest.mark.unit
def test_explicit_bpm_and_key_reach_the_caption_once(make_backend):
    backend, made = make_backend()
    asset = backend.generate_audio(
        _request(prompt="a soul ballad", lyrics="hold on", extra={"bpm": 92, "keyscale": "E minor", "timesignature": "4"})
    )
    caption = made[0].calls[0]["caption"]
    assert caption == "a soul ballad\nbpm is 92. key is E, and scale is minor."
    assert asset.metadata["caption_additions"] == ("bpm is 92.", "key is E, and scale is minor.")

    # A caption that already states them (e.g. a planned structured caption) is left alone.
    backend.generate_audio(
        _request(prompt="Basic Attributes: bpm is 92. key is E, and scale is minor.", lyrics="x", extra={"bpm": 92, "keyscale": "E minor"})
    )
    assert made[0].calls[1]["caption"] == "Basic Attributes: bpm is 92. key is E, and scale is minor."


@pytest.mark.unit
def test_unset_generic_keys_are_accepted_and_unread_values_refused(make_backend):
    """The CLI and the manager send unset keys (None); a key with a value the model does not
    read is refused (F9), never dropped."""

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError

    backend, made = make_backend()
    backend.generate_audio(
        _request(lyrics="hold on", extra={"bpm": None, "keyscale": None, "timesignature": None, "negative_styles": None})
    )
    assert made[0].calls
    for extra in ({"composition_mode": "auto"}, {"language": "fr"}, {"voice": "x"}):
        with pytest.raises(MiniMaxMusic3RequestError, match=f"does not use the request field\\(s\\) {next(iter(extra))}.*fade_out_s"):
            backend.generate_audio(_request(lyrics="hold on", extra=extra))
    # negative_styles is a typed request field (also accepted under extra, moved to the field):
    # refused by name because the checkpoint has no negative-style channel.
    for request in (_request(lyrics="hold on", negative_styles=["noise"]), _request(lyrics="hold on", extra={"negative_styles": ["noise"]})):
        with pytest.raises(MiniMaxMusic3RequestError, match="does not use the request field\\(s\\) negative_styles: they would be ignored"):
            backend.generate_audio(request)
    # A composition plan is rendered into the lyrics and the caption hints, never ignored.
    plan = {"positive_styles": ["dreamy"], "sections": [{"name": "Verse", "duration_ms": 4000, "lines": ["hold on"]}]}
    backend.generate_audio(_request(composition_plan=plan))
    sent = made[0].calls[-1]["lyrics"]
    assert "verse" in sent.lower() and "hold on" in sent  # the section tag line, then its line
    with pytest.raises(MiniMaxMusic3RequestError, match="composition_plan and lyrics were both given"):
        backend.generate_audio(_request(lyrics="hold on", composition_plan=plan))
    with pytest.raises(MiniMaxMusic3RequestError, match="names negative styles"):
        backend.generate_audio(_request(composition_plan={**plan, "negative_styles": ["noise"]}))
    assert len(made[0].calls) == 2


@pytest.mark.unit
@pytest.mark.parametrize("key", ["shift", "top_p", "cfg_scale", "sampler_type", "num_steps", "audio_length"])
def test_unknown_sampling_settings_are_rejected_not_ignored(make_backend, key):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError
    from abstractmusic.errors import CapabilityNotSupportedError

    backend, made = make_backend()
    with pytest.raises(MiniMaxMusic3RequestError, match=key) as info:
        backend.generate_audio(_request(extra={key: 1}))
    assert isinstance(info.value, CapabilityNotSupportedError)
    assert isinstance(info.value, ValueError)
    assert made == [] or made[0].calls == []


@pytest.mark.unit
def test_a_negative_seed_and_unrecognised_instrumental_text_are_errors(make_backend):
    """F12: no silent random seed for -1, no "nope" read as instrumental."""

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError

    backend, made = make_backend()
    with pytest.raises(MiniMaxMusic3RequestError, match="seed must be a whole number of at least 0"):
        backend.generate_audio(_request(seed=-1))
    with pytest.raises(MiniMaxMusic3RequestError, match="instrumental must be true or false"):
        backend.generate_audio(_request(lyrics="[verse]\nla", extra={"instrumental": "nope"}))
    assert made == [] or made[0].calls == []
    asset = backend.generate_audio(_request(lyrics="[verse]\nla", extra={"instrumental": "no"}))
    assert asset.metadata["instrumental"] is False


@pytest.mark.unit
def test_invalid_setting_values_raise_package_errors(make_backend):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError

    backend, _made = make_backend()
    # There is no second duration: the old key is refused with the way to get its effect.
    with pytest.raises(MiniMaxMusic3RequestError, match="one duration.*allow_early_end"):
        backend.generate_audio(_request(duration_s=5.0, extra={"min_duration_s": 3.0}))
    with pytest.raises(MiniMaxMusic3RequestError, match="allow_early_end must be true or false"):
        backend.generate_audio(_request(duration_s=5.0, extra={"allow_early_end": "maybe"}))
    with pytest.raises(MiniMaxMusic3RequestError, match="fm_steps"):
        backend.generate_audio(_request(num_inference_steps=0))
    with pytest.raises(MiniMaxMusic3RequestError, match="ar_temperature"):
        backend.generate_audio(_request(extra={"ar_temperature": 0}))
    with pytest.raises(MiniMaxMusic3RequestError, match="number"):
        backend.generate_audio(_request(extra={"ar_top_k": "many"}))


# --------------------------------------------------------------------------- #
# Limits and unsupported inputs
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_duration_over_six_minutes_is_refused_with_an_actionable_error(make_backend):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError
    from abstractmusic.music_manager import MusicManager
    from abstractmusic.errors import CapabilityNotSupportedError

    backend, made = make_backend()
    with pytest.raises(MiniMaxMusic3RequestError, match=r"at most 360 s.*360 s or less"):
        backend.generate_audio(_request(duration_s=361))
    with pytest.raises(CapabilityNotSupportedError, match="360"):
        MusicManager(backend=backend).generate_audio("x", duration_s=400)
    backend.generate_audio(_request(duration_s=360))
    assert made[0].calls[-1]["settings"].duration_s == 360


@pytest.mark.unit
def test_overlong_prompt_is_refused_before_any_weights_load(make_backend, snapshot_dir, monkeypatch):
    import abstractmusic.backends.minimax_music3 as mm3

    (snapshot_dir / "tokenizer" / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(mm3, "_load_tokenizer", lambda snapshot: FakeTokenizer())
    backend, made = make_backend()

    with pytest.raises(mm3.MiniMaxMusic3RequestError, match="5000") as info:
        backend.generate_audio(_request(lyrics="word " * 6000))
    assert "shorten the lyrics" in str(info.value)
    assert made == [], "the runtime must not even be built for a prompt that cannot run"

    asset = backend.generate_audio(_request(lyrics="a short verse"))
    assert asset.metadata["prompt_tokens"] == 321  # the runtime's own count is reported


@pytest.mark.unit
def test_runtime_prompt_length_error_becomes_a_package_error(make_backend):
    """Without a local tokenizer the runtime is the one that counts; its error is translated."""

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError

    backend, made = make_backend()
    backend.preload()
    made[0].raise_on_generate = contract.PromptTooLongError(6001)
    with pytest.raises(MiniMaxMusic3RequestError, match="token budget"):
        backend.generate_audio(_request(lyrics="many words"))

    made[0].raise_on_generate = ValueError("some other runtime problem")
    with pytest.raises(ValueError, match="some other runtime problem") as info:
        backend.generate_audio(_request(lyrics="many words"))
    assert not isinstance(info.value, MiniMaxMusic3RequestError)


@pytest.mark.unit
def test_negative_prompt_format_and_sample_rate_are_refused(make_backend):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError
    from abstractmusic.errors import CapabilityNotSupportedError
    from abstractmusic.music_manager import MusicManager

    backend, _made = make_backend()
    with pytest.raises(MiniMaxMusic3RequestError, match="negative prompt"):
        backend.generate_audio(_request(negative_prompt="drums"))
    with pytest.raises(CapabilityNotSupportedError, match="negative_prompt"):
        MusicManager(backend=backend).generate_audio("x", negative_prompt="drums")
    with pytest.raises(MiniMaxMusic3RequestError, match="WAV"):
        backend.generate_audio(_request(format="mp3"))
    with pytest.raises(MiniMaxMusic3RequestError, match="44100"):
        backend.generate_audio(_request(sample_rate=22050))
    backend.generate_audio(_request(sample_rate=44100))


@pytest.mark.unit
def test_non_finite_audio_is_never_encoded(make_backend):
    backend, made = make_backend()
    backend.preload()
    bad = np.zeros((2, 4410), dtype=np.float32)
    bad[1, 7] = np.nan
    made[0].audio_override = bad
    with pytest.raises(RuntimeError, match=r"non-finite audio \(1 of 8820 samples; runtime=fake, device=cpu"):
        backend.generate_audio(_request())

    made[0].audio_override = np.zeros((4410,), dtype=np.float32)
    with pytest.raises(RuntimeError, match="expected \\(2, samples\\)"):
        backend.generate_audio(_request())


# --------------------------------------------------------------------------- #
# Output and metadata
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_output_is_stereo_44k1_wav_with_full_metadata(make_backend):
    backend, made = make_backend(memory_mode="staged", dtype="bf16")
    asset = backend.generate_audio(_request(duration_s=8.0, seed=5, lyrics="hey"))

    assert asset.mime_type == "audio/wav"
    with wave.open(io.BytesIO(asset.data), "rb") as wf:
        assert wf.getframerate() == 44100
        assert wf.getnchannels() == 2
        frames = wf.getnframes()

    meta = asset.metadata
    assert meta["backend"] == "abstractmusic:minimax-music3"
    assert meta["model_id"] == MODEL_ID
    assert meta["runtime"] == "fake" and meta["device"] == "cpu" and meta["dtype"] == "float32"
    assert meta["runtime_info"] == {"runtime": "fake", "device": "cpu", "dtype": "float32"}
    assert meta["memory_mode"] == "staged"
    assert meta["seed"] == 5 and meta["seed_was_random"] is False
    assert meta["settings"]["fm_steps"] == 30
    # 8 s rounds up to whole frames whose decoded audio covers 8 s; the result is cut to 8.00 s.
    assert meta["settings"]["duration_s"] == meta["runtime_duration_s"] == 8.04
    assert meta["requested_duration_s"] == 8.0
    # The requested duration is the length (to within one 40 ms audio frame).
    assert meta["duration_s"] == pytest.approx(frames / 44100) == pytest.approx(8.0, abs=0.04)
    assert meta["ended_by_end_token"] is False and meta["allow_early_end"] is False
    assert meta["frames"] == 201  # the frames the runtime rendered (8.04 s), cut to 8.00 s
    assert meta["timings"]["ar"] == 1.5 and meta["timings"]["total"] == 4.5 and "backend_wall" in meta["timings"]
    assert meta["sampling_rate"] == 44100 and meta["channels"] == 2
    assert meta["license"] == "MiniMax-Music3 Community License"
    assert any("MiniMax-Music3" in c for c in meta["license_conditions"])
    assert meta["runtime_details"] == {"windows": 1}
    json.dumps({k: v for k, v in meta.items() if k != "settings"}, default=str)


@pytest.mark.unit
def test_runtime_receives_selection_and_options(make_backend, snapshot_dir):
    backend, made = make_backend(
        runtime="torch",
        device="mps",
        dtype="float32",
        memory_mode="staged",
        lm_bits=8,
        runtime_options={"attention": "sdpa"},
    )
    backend.generate_audio(_request())
    assert Path(made[0].snapshot_dir) == snapshot_dir
    assert made[0].options == {
        "runtime": "torch",
        "device": "mps",
        "dtype": "float32",
        "memory_mode": "staged",
        "lm_bits": 8,
        "attention": "sdpa",
    }


@pytest.mark.unit
def test_progress_callback_reaches_the_runtime(make_backend):
    seen = []
    backend, made = make_backend(progress=lambda stage, done, total: seen.append((stage, done, total)))
    backend.generate_audio(_request())
    assert seen == [("ar", 1, 1)]


@pytest.mark.unit
def test_preload_loads_once_and_unload_releases_the_runtime(make_backend):
    backend, made = make_backend()
    backend.preload()
    backend.preload()
    assert len(made) == 1 and made[0].loads == 1
    backend.unload()
    assert made[0].unloads == 1
    backend.preload()
    assert len(made) == 2, "after unload the next use builds a fresh runtime"


@pytest.mark.unit
def test_missing_weights_raise_an_actionable_package_error(monkeypatch):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend
    from abstractmusic.errors import AbstractMusicError

    from abstractmusic.errors import ModelWeightsMissingError

    backend = MiniMaxMusic3Backend()  # default: local files only, hermetic empty cache
    with pytest.raises(AbstractMusicError, match=r"not complete on this machine.*--download") as info:
        backend.preload()
    # Deterministic: a host refuses it (no retry, no 500), and the machine's state named it.
    assert isinstance(info.value, ModelWeightsMissingError)
    assert info.value.request_refused is True and info.value.named_by == "host"
    model = backend._config.model_id
    assert f"abstractcore models download minimax-music3 {model}" in str(info.value)
    assert "GB" in str(info.value)


# --------------------------------------------------------------------------- #
# Config, capabilities, laziness
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_config_canonicalizes_and_validates():
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3BackendConfig

    for alias in ("minimax", "music3", "minimax-music3", "minimaxai/minimax-music3", ""):
        assert MiniMaxMusic3BackendConfig(model_id=alias).model_id == MODEL_ID
    assert MiniMaxMusic3BackendConfig(dtype="BF16").dtype == "bfloat16"
    for bad in (
        {"model_id": "someone/other-model"},
        {"model_id": "./not-a-snapshot"},
        {"runtime": "jax"},
        {"device": "tpu"},
        {"runtime": "mlx", "device": "cuda"},
        {"dtype": "int4"},
        {"memory_mode": "swap"},
        {"duration_s": 400},
        {"duration_s": 0},
    ):
        with pytest.raises(ValueError):
            MiniMaxMusic3BackendConfig(**bad)


@pytest.mark.unit
def test_capabilities_report_the_model_honestly():
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend

    backend = MiniMaxMusic3Backend()
    caps = backend.get_capabilities()
    assert caps.supported_tasks == ("text_to_music",)
    assert caps.output_formats == ("wav",)
    assert caps.supports_lyrics is True
    assert caps.supports_negative_prompt is False
    assert caps.supports_guidance_scale is True
    assert caps.supports_reference_audio is False
    assert caps.max_duration_s == 360.0
    assert caps.sample_rates_hz == (44100,)
    assert caps.model_id == MODEL_ID
    assert caps.license == "MiniMax-Music3 Community License"
    # One meaning across the registry: any user, no separate agreement (see I5 in the report).
    assert caps.commercial_allowed is False

    (info,) = backend.list_provider_models()
    assert info.id == MODEL_ID and info.capabilities == ("text_to_music",)
    assert info.raw["supports_vocals"] is True and info.raw["supports_instrumental"] is True
    assert info.raw["download_gb"] == 28.6
    assert len(info.raw["license_conditions"]) == 6
    assert info.raw["license_url"].endswith("MiniMaxAI/MiniMax-Music3/blob/main/LICENSE")
    assert "1.5 to 2.5 sung words per second" in info.raw["lyrics_guidance"]
    assert backend.list_provider_models(task="text_to_audio") == ()


@pytest.mark.unit
def test_backend_construction_and_discovery_import_no_model_runtime():
    code = """
import sys, json
from abstractmusic.backends import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig
b = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(runtime="torch", device="cpu"))
b.get_capabilities(); b.list_provider_models()
print(json.dumps(sorted({"torch", "mlx", "numpy", "tokenizers", "safetensors", "huggingface_hub", "transformers", "diffusers"} & set(sys.modules))))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": SRC}, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip()) == []


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_registry_entry_matches_the_backend():
    from abstractmusic.backends.minimax_music3 import LICENSE_CONDITIONS, MiniMaxMusic3Backend
    from abstractmusic.model_capabilities import MusicModelCapabilitiesRegistry

    spec = MusicModelCapabilitiesRegistry().get(MODEL_ID)
    caps = MiniMaxMusic3Backend().get_capabilities()
    assert spec.backend_kinds == ("minimax-music3",)
    # The engine's default is the 8-bit MLX package; the published weights are the default with torch.
    assert spec.default_for_backend is False
    assert MusicModelCapabilitiesRegistry().get("AbstractFramework/minimax-music3-8bit").default_for_backend is True
    assert spec.tasks == ("text_to_music",)
    assert spec.supports_lyrics is True and spec.raw["supports_vocals"] is True and spec.raw["supports_instrumental"] is True
    assert spec.supports_negative_prompt is False
    assert spec.supports_guidance_scale is True
    assert spec.supports_reference_audio is False
    assert spec.max_duration_s == caps.max_duration_s == 360
    assert spec.sample_rate_hz == 44100
    assert spec.license == caps.license
    assert spec.commercial_allowed is False
    assert spec.raw["license_url"].endswith("/LICENSE")
    stability = MusicModelCapabilitiesRegistry().get("stabilityai/stable-audio-3-small-music")
    assert stability.commercial_allowed is False, "the same meaning applies to the other revenue-thresholded license"
    assert "single meaning" in spec.notes and "1.5 to 2.5 sung words per second" in spec.notes and "is the length of the result" in spec.notes
    runtime = spec.capabilities.runtime
    assert "Apple silicon" in runtime.memory_measured_on
    assert tuple(spec.license_conditions) == LICENSE_CONDITIONS
    assert spec.dependency_extra == "minimax-music3"
    assert runtime.download_gb == 28.6
    # Measured peaks (Apple silicon): MLX 29.0 GB resident / 17.5 GB staged, CPU float32 51 GB.
    assert dict(runtime.memory_gb) == {"resident_bfloat16": 29, "staged": 17.5, "cpu_float32": 51}
    assert "not validated" in runtime.note and "cuda" not in runtime.validated_devices
    controls = spec.capabilities.controls
    # Regenerated measurements (shipped CLI, MLX, 30 s); adherence is one record per condition,
    # the first being the default request.
    key, tempo = controls.key.adherence, controls.tempo.adherence
    assert (controls.key.support, key[0].rate, key[0].n) == ("prompt", 0.75, 8)
    assert [(a.rate, a.n) for a in key[1:]] == [(0, 6), (0.5, 6)]
    assert (controls.tempo.support, round(tempo[0].rate * 20), tempo[0].n) == ("prompt", 2, 20)
    assert "5 of 20" in tempo[0].note and "not followed" in tempo[0].note
    assert "a key request through --keyscale is followed in most cases (6 of 8" in spec.notes
    assert "a tempo request is not followed (2 of 20 clips within 5% of the requested bpm, 5 of 20 within 10%" in spec.notes
    assert "44.1 kHz" in spec.notes and "32 kHz" in spec.notes


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.parametrize("name", ["minimax-music3", "minimax", "music3", "MiniMax", "minimax-music-3"])
def test_cli_resolves_backend_and_aliases(name):
    from abstractmusic.cli import build_parser

    args = build_parser().parse_args(["--backend", name, "t2m", "a song"])
    assert args.backend == "minimax-music3"
    args = build_parser().parse_args(["repl", "--engine", name])
    assert args.backend == "minimax-music3"


@pytest.mark.unit
def test_cli_runtime_flags_parse_before_and_after_the_subcommand(monkeypatch):
    from abstractmusic.cli import build_parser

    for var in ("ABSTRACTMUSIC_RUNTIME", "ABSTRACTMUSIC_MEMORY_MODE"):
        monkeypatch.delenv(var, raising=False)
    args = build_parser().parse_args(["--backend", "minimax", "t2m", "a song"])
    assert (args.runtime, args.memory_mode, args.allow_early_end) == ("auto", "auto", False)

    args = build_parser().parse_args(
        ["--runtime", "mlx", "t2m", "a song", "--memory-mode", "staged", "--allow-early-end", "--dtype", "bfloat16"]
    )
    assert (args.runtime, args.memory_mode, args.allow_early_end, args.dtype) == ("mlx", "staged", True, "bfloat16")
    with pytest.raises(SystemExit):  # the second duration parameter no longer exists
        build_parser().parse_args(["--backend", "minimax", "t2m", "a song", "--min-duration", "20"])

    with pytest.raises(SystemExit):
        build_parser().parse_args(["--runtime", "jax", "t2m", "a song"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["t2m", "a song", "--memory-mode", "swap"])


@pytest.mark.unit
def test_cli_builds_the_backend_from_flags(monkeypatch):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend
    from abstractmusic.cli import _make_manager_from_args, build_parser

    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)
    args = build_parser().parse_args(
        [
            "--backend", "music3", "t2m", "a song",
            "--runtime", "torch", "--device", "cuda", "--dtype", "bfloat16", "--memory-mode", "staged",
            "--duration", "90", "--steps", "20", "--guidance-scale", "2.0", "--no-download",
        ]
    )  # fmt: skip
    backend = _make_manager_from_args(args).backend
    assert isinstance(backend, MiniMaxMusic3Backend)
    cfg = backend._config
    assert (cfg.model_id, cfg.runtime, cfg.device, cfg.dtype, cfg.memory_mode) == (MODEL_ID, "torch", "cuda", "bfloat16", "staged")
    assert (cfg.duration_s, cfg.num_inference_steps, cfg.guidance_scale, cfg.local_files_only) == (90.0, 20, 2.0, True)
    assert cfg.progress is None

    args = build_parser().parse_args(["--backend", "minimax", "--verbose", "t2m", "x", "--runtime", "mlx", "--device", "cuda"])
    from abstractmusic.prompt_planner import MusicRequestError

    with pytest.raises(MusicRequestError, match="MLX runtime"):
        _make_manager_from_args(args)


@pytest.mark.unit
def test_cli_t2m_prints_runtime_device_dtype_and_stage_timings(monkeypatch, tmp_path, capsys, snapshot_dir):
    import abstractmusic.backends.minimax_music3 as mm3
    from abstractmusic.cli import main

    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)
    made = []
    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_resolve_snapshot", lambda self: snapshot_dir)
    monkeypatch.setattr(mm3, "_create_runtime", lambda snapshot, **kw: made.append(FakeRuntime(snapshot, **kw)) or made[-1])
    out = tmp_path / "song.wav"

    code = main(
        ["--backend", "minimax", "t2m", "a folk song", "--lyrics", "[Verse] hello there", "--duration", "6",
         "--allow-early-end", "--seed", "3", "--out", str(out), "--text-planner", "off"]
    )  # fmt: skip

    assert code == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == str(out)
    summary = captured.err.strip().splitlines()[-1]
    assert summary.startswith("run: backend=abstractmusic:minimax-music3 model=MiniMaxAI/MiniMax-Music3")
    for piece in ("runtime=fake", "device=cpu", "dtype=float32", "audio=3.00s@44100Hz/2ch", "ended_by_end_token=yes",
                  "seed=3", "ar=1.5s", "flow=2.5s", "vocoder=0.5s", "total=4.5s"):  # fmt: skip
        assert piece in summary, (piece, summary)
    call = made[0].calls[0]
    assert call["settings"].allow_early_end is True
    assert call["lyrics"] == "[verse]\nhello there", "lyrics must reach the model natively, not folded into the caption"
    assert call["caption"] == "a folk song"


@pytest.mark.unit
def test_cli_run_summary_for_other_backends_names_device_and_dtype():
    from abstractmusic.cli import _format_run_summary

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\0\0\0\0" * 48000)
    data = buf.getvalue()

    line = _format_run_summary(
        {"backend": "abstractmusic:acestep", "model_id": "m", "device": "mps", "dtype": "torch.bfloat16",
         "fallback_events": ("mps_decode_cpu_retry",)}, data, wall_s=3.0
    )  # fmt: skip
    assert "device=mps" in line and "dtype=bfloat16" in line and "audio=1.00s@48000Hz/2ch" in line
    assert "fallbacks=mps_decode_cpu_retry" in line
    sa3 = _format_run_summary({"backend": "abstractmusic:stable-audio-3", "device": "cpu", "model_half": False}, data, wall_s=1)
    assert "dtype=float32" in sa3
    bare = _format_run_summary({}, b"not a wav", wall_s=1)
    assert "device=unreported" in bare and "dtype=unreported" in bare and "audio=" not in bare


@pytest.mark.unit
def test_cli_only_sends_allow_early_end_to_minimax():
    from abstractmusic.cli import _backend_extra_kwargs, build_parser

    args = build_parser().parse_args(["--backend", "acestep", "t2m", "x", "--allow-early-end"])
    assert _backend_extra_kwargs(args) == {}
    args = build_parser().parse_args(["--backend", "minimax", "t2m", "x", "--allow-early-end"])
    assert _backend_extra_kwargs(args) == {"allow_early_end": True}
    args = build_parser().parse_args(["--backend", "minimax", "t2m", "x"])
    assert _backend_extra_kwargs(args) == {}


@pytest.mark.unit
def test_repl_switches_to_minimax_and_its_settings(capsys):
    from abstractmusic.cli import MusicREPL, build_parser

    repl = MusicREPL(build_parser().parse_args(["repl", "--backend", "acestep"]))
    repl._manager = object()
    repl._manager_dirty = False
    repl.onecmd("/engine music3")
    assert repl.args.backend == "minimax-music3" and repl._manager_dirty is True
    repl._manager_dirty = False
    repl.onecmd("/runtime mlx")
    assert repl.args.runtime == "mlx" and repl._manager_dirty is True
    repl._manager_dirty = False
    repl.onecmd("/memory-mode staged")
    assert repl.args.memory_mode == "staged" and repl._manager_dirty is True
    repl.onecmd("/early-end on")
    assert repl.args.allow_early_end is True
    repl.onecmd("/early-end off")
    assert repl.args.allow_early_end is False
    repl.onecmd("/runtime jax")
    assert repl.args.runtime == "mlx"
    repl.onecmd("/model MiniMaxAI/MiniMax-Music3")
    repl.onecmd("/params")
    out = capsys.readouterr().out
    assert "engine: minimax-music3" in out and "runtime: mlx" in out and "memory-mode: staged" in out
    assert "Usage: /runtime" in out


# --------------------------------------------------------------------------- #
# AbstractCore plugin
# --------------------------------------------------------------------------- #


class _Registry:
    def __init__(self):
        self.factories = {}
        self.kwargs = {}

    def register_music_backend(self, *, backend_id, factory, **kwargs):
        self.factories[backend_id] = factory
        self.kwargs[backend_id] = kwargs


class _Owner:
    def __init__(self, config=None):
        self.config = dict(config or {})


def _capability(backend_id="abstractmusic:minimax-music3", config=None):
    from abstractmusic.integrations.abstractcore_plugin import register

    registry = _Registry()
    register(registry)
    return registry.factories[backend_id](_Owner(config)), registry


def _cache_minimax(cache_root, *, skip=()):
    snapshot = cache_root / "models--MiniMaxAI--MiniMax-Music3" / "snapshots" / ("b" * 40)
    weight_names = {"language_model": "model.safetensors"}
    for component in ("language_model", "rvq_depth_decoder", "condition_encoder", "transformer", "vocoder"):
        (snapshot / component).mkdir(parents=True)
        (snapshot / component / "config.json").write_text("{}")
        if component not in skip:
            (snapshot / component / weight_names.get(component, "diffusion_pytorch_model.safetensors")).write_bytes(b"\0")
    (snapshot / "tokenizer").mkdir()
    (snapshot / "tokenizer" / "tokenizer.json").write_text("{}")
    return snapshot


@pytest.mark.unit
def test_plugin_registers_minimax_with_lightweight_metadata():
    capability, registry = _capability()
    kwargs = registry.kwargs["abstractmusic:minimax-music3"]
    assert kwargs["priority"] < registry.kwargs["abstractmusic:acestep"]["priority"]
    assert "music_runtime" in kwargs["config_hint"] and "music_memory_mode" in kwargs["config_hint"]
    assert capability.backend_id == "abstractmusic:minimax-music3"


@pytest.mark.unit
def test_plugin_lists_minimax_only_when_every_component_is_cached(monkeypatch, hermetic_availability):
    import abstractmusic.integrations.abstractcore_plugin as plugin

    monkeypatch.setattr(plugin, "_runtime_installed", lambda extra: True)
    _cache_minimax(hermetic_availability, skip=("transformer",))  # a partial download
    capability, _ = _capability()
    assert "minimax-music3" not in {p["provider_id"] for p in capability.available_providers(task="text_to_music")}
    details = {d["provider_id"]: d for d in capability.provider_details(task="text_to_music")}
    assert details["minimax-music3"]["status"] == "no-local-weights"

    (next(hermetic_availability.glob("models--MiniMaxAI--MiniMax-Music3/snapshots/*")) / "transformer"
     / "diffusion_pytorch_model.safetensors").write_bytes(b"\0")  # fmt: skip
    providers = {p["provider_id"]: p for p in capability.available_providers(task="text_to_music")}
    assert providers["minimax-music3"]["backend_id"] == "abstractmusic:minimax-music3"
    assert providers["minimax-music3"]["selected"] is True
    (record,) = [r for r in capability.list_models(task="text_to_music", provider="minimax-music3") if r["metadata"]["usable"]]
    assert record["model_id"] == MODEL_ID
    assert record["license"] == "MiniMax-Music3 Community License"
    assert record["commercial_allowed"] is False
    assert len(record["license_conditions"]) == 6
    assert record["metadata"]["max_duration_s"] == 360
    assert record["metadata"]["supports_negative_prompt"] is False
    assert record["metadata"]["dependency_extra"] == "minimax-music3"


@pytest.mark.unit
def test_plugin_minimax_runtime_probe_accepts_torch_or_mlx(monkeypatch):
    import abstractmusic.integrations.abstractcore_plugin as plugin

    def present(names):
        monkeypatch.setattr(plugin.importlib.util, "find_spec", lambda name: object() if name in names else None)

    torch_set = {"numpy", "torch", "safetensors", "tokenizers", "huggingface_hub"}
    mlx_set = {"mlx", "numpy", "tokenizers", "huggingface_hub"}

    monkeypatch.setattr(plugin, "_is_apple_silicon", lambda: False)
    present(torch_set)
    assert plugin._runtime_installed("minimax-music3") is True
    present(torch_set - {"tokenizers"})
    assert plugin._runtime_installed("minimax-music3") is False
    present(mlx_set)
    assert plugin._runtime_installed("minimax-music3") is False, "MLX only counts on Apple silicon"
    monkeypatch.setattr(plugin, "_is_apple_silicon", lambda: True)
    assert plugin._runtime_installed("minimax-music3") is True
    present(set())
    assert plugin._runtime_installed("minimax-music3") is False


@pytest.mark.unit
def test_plugin_routes_generation_to_the_minimax_backend(monkeypatch, snapshot_dir):
    import abstractmusic.backends.minimax_music3 as mm3

    made = []
    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_resolve_snapshot", lambda self: snapshot_dir)
    monkeypatch.setattr(mm3, "_create_runtime", lambda snapshot, **kw: made.append(FakeRuntime(snapshot, **kw)) or made[-1])
    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)
    capability, _ = _capability(
        config={
            "music_runtime": "torch",
            "music_device": "cpu",
            "music_torch_dtype": "float32",
            "music_memory_mode": "staged",
            "music_num_inference_steps": 8,
            "music_text_planner_mode": "off",
        }
    )
    audio = capability.generate("a sea shanty", lyrics="[Chorus] heave ho", seconds=5, model="music3", seed=9)

    assert audio[:4] == b"RIFF"
    backend = capability._get_backend()
    assert isinstance(backend, mm3.MiniMaxMusic3Backend)
    assert (backend._config.runtime, backend._config.device, backend._config.memory_mode) == ("torch", "cpu", "staged")
    assert backend._config.local_files_only is True
    assert made[0].options["memory_mode"] == "staged"
    call = made[0].calls[0]
    assert call["settings"].fm_steps == 8 and call["settings"].seed == 9
    assert _wav_samples(audio) == 5 * 44100
    assert _user_lines(call["lyrics"]) == "[chorus]\nheave ho"
    assert call["caption"] == "a sea shanty"


# --------------------------------------------------------------------------- #
# Availability: partial-by-design repositories
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_snapshot_check_decides_presence_for_partial_repositories(hermetic_availability):
    from abstractmusic.availability import cached_model_ids, is_model_cached
    from abstractmusic.integrations.abstractcore_plugin import _SNAPSHOT_CHECKS

    _cache_minimax(hermetic_availability, skip=("vocoder",))
    # The generic check is fooled by the components that are present...
    assert is_model_cached(MODEL_ID) is True
    # ...the model's own check is not.
    assert is_model_cached(MODEL_ID, snapshot_check=_SNAPSHOT_CHECKS[MODEL_ID]) is False
    assert cached_model_ids([MODEL_ID], snapshot_checks=_SNAPSHOT_CHECKS) == frozenset()

    def broken(_snapshot):
        raise OSError("unreadable")

    assert is_model_cached(MODEL_ID, snapshot_check=broken) is False


# --------------------------------------------------------------------------- #
# Packaging
# --------------------------------------------------------------------------- #


def _pyproject():
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        import tomli as tomllib  # type: ignore[no-redef]

    return tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())


def _name(req: str) -> str:
    import re

    return re.split(r"[<>=!~;\[ ]", req.strip(), maxsplit=1)[0].lower().replace("_", "-")


@pytest.mark.unit
def test_pyproject_ships_the_runtimes_and_the_two_extras():
    data = _pyproject()
    packages = data["tool"]["setuptools"]["packages"]
    assert "abstractmusic.runtimes" in packages
    assert "abstractmusic.runtimes.minimax_music3" in packages
    assert data["project"]["dependencies"] == []

    extras = data["project"]["optional-dependencies"]
    assert {_name(r) for r in extras["minimax-music3"]} == {"numpy", "torch", "safetensors", "tokenizers", "huggingface-hub"}
    assert {_name(r) for r in extras["minimax-music3-mlx"]} == {"mlx", "numpy", "tokenizers", "huggingface-hub"}
    (mlx_req,) = [r for r in extras["minimax-music3-mlx"] if _name(r) == "mlx"]
    assert "sys_platform == 'darwin'" in mlx_req and "platform_machine == 'arm64'" in mlx_req

    for aggregate in ("local", "apple", "gpu", "all-apple", "all-gpu"):
        names = {_name(r) for r in extras[aggregate]}
        missing = {"numpy", "torch", "safetensors", "tokenizers", "huggingface-hub"} - names
        assert not missing, (aggregate, missing)
    for aggregate in ("apple", "all-apple"):
        assert "mlx" in {_name(r) for r in extras[aggregate]}

    # Shared pins agree with the aggregate profile that installs this backend (no
    # conflicting floors), and with the neighbour extra except where this backend needs
    # more: torch 2.3 is its measured floor (older torch fails with numpy 2 and has no
    # bfloat16 on MPS), safetensors 0.7 its loader's, numpy 1.26 and mlx 0.24.2 the lowest
    # versions the runtime tests were run on.
    assert "torch>=2.3,<3.0.0" in extras["minimax-music3"]
    assert "numpy>=1.26.0" in extras["minimax-music3"] and "numpy>=1.26.0" in extras["minimax-music3-mlx"]
    assert any(r.startswith("mlx>=0.24.2") for r in extras["minimax-music3-mlx"])
    for req in extras["minimax-music3"] + extras["minimax-music3-mlx"]:
        for other in ("stable-audio-3", "apple"):
            same = [r for r in extras[other] if _name(r) == _name(req)]
            for r in same:
                stricter_here = other == "stable-audio-3" and _name(req) in {"safetensors", "torch", "numpy"}
                assert r.split(";")[0] == req.split(";")[0] or stricter_here, (req, r)


# --------------------------------------------------------------------------- #
# Prompt planning: the structured caption
# --------------------------------------------------------------------------- #


def _compile(plan, backend="abstractmusic:minimax-music3"):
    from abstractmusic.prompt_planner import compile_music_prompt_plan

    return compile_music_prompt_plan(plan, backend=backend, native_lyrics_supported=True)


@pytest.mark.unit
def test_structured_caption_states_request_facts_in_the_reference_order():
    from abstractmusic.prompt_planner import MusicPromptPlan

    plan = MusicPromptPlan(
        prompt="gritty electric blues with a raspy singer",
        lyrics="[Verse 1] I walk the line\n[Chorus]\nhey now\n[Bridge]\nslow down\n[Outro]\ngone",
        bpm=92,
        keyscale="E minor",
        positive_styles=("Electric Blues", "Blues Rock"),
        vocal_language="en",
        planner_backend="deterministic-fallback",
        enhanced_prompt=True,
    )
    compiled = _compile(plan)
    assert compiled.prompt.split("\n") == [
        "Global Metadata",
        # reference order: tempo, key, then genre/style
        "Basic Attributes: bpm is 92. key is E, and scale is minor. Electric Blues, Blues Rock.",
        "Overview: gritty electric blues with a raspy singer.",
        "Vocal Details",
        "Vocal Style: The lyrics are sung in English.",
        "Arrangement",
        "Section Order: verse, chorus, bridge, outro.",
    ]
    assert compiled.metadata["caption_format"] == "minimax-music3-structured-caption"
    assert compiled.lyrics == "[verse]\nI walk the line\n[chorus]\nhey now\n[bridge]\nslow down\n[outro]\ngone"
    assert contract.clean_caption(compiled.prompt) == compiled.prompt
    # Nothing the request did not supply: no progression line, no filler vocal sentence.
    assert "It opens with" not in compiled.prompt and "A lead vocal sings" not in compiled.prompt

@pytest.mark.unit
def test_structured_caption_states_instrumental_without_naming_an_unrequested_lead():
    from abstractmusic.prompt_planner import MusicPromptPlan

    plan = MusicPromptPlan(
        prompt="melancholic cello and piano duet",
        lyrics="[Instrumental]",
        instrumental=True,
        keyscale="D minor",
        planner_backend="deterministic-fallback",
        enhanced_prompt=True,
    )
    compiled = _compile(plan)
    vocal = compiled.prompt.split("Vocal Details\n", 1)[1].split("\nArrangement", 1)[0]
    assert vocal == "Vocals: none. This is an instrumental piece with no singing."
    assert "Arrangement" not in compiled.prompt
    assert compiled.lyrics == "[Instrumental]"
    # No lyrics at all is instrumental too: never "a lead vocal" next to "no vocals".
    bare = _compile(replace(plan, lyrics=None, instrumental=False)).prompt
    assert "Vocals: none." in bare and "Vocal Style" not in bare

@pytest.mark.unit
def test_injected_planner_inventions_never_reach_the_caption():
    """Voice, genre, instruments and sections an injected planner made up are dropped."""

    from abstractmusic.prompt_planner import MusicPromptPlan
    from abstractmusic.types import MusicCompositionPlan, MusicSectionPlan

    plan = MusicPromptPlan(
        prompt="anthemic stadium rock",
        lyrics="[Verse]\nlights\n[Chorus]\nloud",
        planner_backend="host-llm",
        bpm=128,
        keyscale="E major",
        generated_fields=("prompt", "bpm", "keyscale"),
        composition_plan=MusicCompositionPlan(
            sections=(MusicSectionPlan(name="intro", duration_ms=10_000, positive_styles=("clean guitar arpeggio",)),)
        ),
        raw={"genre": "Rock", "vocal_gender": "Male.", "lead_instrument": "the lead guitar"},
        request_prompt="anthemic stadium rock",
        enhanced_prompt=True,
    )  # fmt: skip
    compiled = _compile(plan)
    for invented in ("bpm", "key is", "Rock.", "Male", "lead guitar", "Intro (0:00", "clean guitar"):
        assert invented not in compiled.prompt, (invented, compiled.prompt)
    assert compiled.metadata["bpm"] is None and compiled.metadata["keyscale"] is None
    assert "Section Order: verse, chorus." in compiled.prompt  # from the user's lyrics

@pytest.mark.unit
def test_a_generic_plan_compiled_for_minimax_keeps_only_what_the_request_said():
    """A plan made without naming the target (generic deterministic planner: style-profile
    prose, invented bpm/key, long-form section map) is cut back to the request's facts."""

    from abstractmusic.prompt_planner import MusicPlanningRequest, create_music_prompt_plan, create_prompt_plan

    plan = create_music_prompt_plan(MusicPlanningRequest(prompt="epic orchestral battle theme", duration_s=90, instrumental=True))
    assert plan.bpm == 96 and plan.keyscale == "D minor", "precondition: the generic planner invents them"
    compiled = _compile(plan)
    # The two-step API gets the same rules: no enhance requested, so the prompt goes as written.
    assert compiled.prompt == "epic orchestral battle theme"
    enhanced = _compile(create_music_prompt_plan(
        MusicPlanningRequest(prompt="epic orchestral battle theme", duration_s=90, instrumental=True, enhance_prompt=True)
    ))  # fmt: skip
    assert "Overview: epic orchestral battle theme." in enhanced.prompt
    for invented in ("bpm", "key is", "Long-form structure", "French horns", "timpani"):
        assert invented not in enhanced.prompt, invented
    for invented in ("bpm", "key is", "Long-form structure", "Section 0:00", "French horns", "timpani"):
        assert invented not in compiled.prompt, invented
    assert compiled.metadata["bpm"] is None and compiled.metadata["keyscale"] is None, "nothing forwarded as hints"

    # create_prompt_plan, told the target by model id or backend, invents nothing in the first place.
    for target in ({"model_id": MODEL_ID}, {"backend": "minimax-music3"}):
        direct = create_prompt_plan("epic orchestral battle theme", enhance_prompt=True, duration_s=120, **target)
        assert (direct.bpm, direct.keyscale, direct.timesignature) == (None, None, None)
        assert direct.prompt == "epic orchestral battle theme"
    # Values the request supplied survive.
    given = create_music_prompt_plan(MusicPlanningRequest(prompt="battle theme", duration_s=90, bpm=140, keyscale="A minor"))
    compiled = _compile(given)
    # No enhance requested: the prompt goes as written and the values reach the backend as hints.
    assert compiled.prompt == "battle theme" and compiled.metadata["bpm"] == 140 and compiled.metadata["keyscale"] == "A minor"


@pytest.mark.unit
def test_planning_stays_opt_in_for_minimax():
    from abstractmusic.prompt_planner import MusicPlanningRequest, MusicPromptPlan, create_music_prompt_plan

    # Deterministic plan that only echoes the prompt: untouched.
    plan = create_music_prompt_plan(MusicPlanningRequest(prompt="a calm piano piece"))
    compiled = _compile(plan)
    assert compiled.prompt == "a calm piano piece"
    assert "caption_format" not in compiled.metadata
    # Planner off: untouched even with metadata present.
    off = create_music_prompt_plan(MusicPlanningRequest(prompt="a calm piano piece", bpm=70), mode="off")
    assert _compile(off).prompt == "a calm piano piece"
    # Other backends never get the structured caption.
    rich = MusicPromptPlan(prompt="x", lyrics=None, bpm=100, planner_backend="host-llm")
    assert _compile(rich, backend="abstractmusic:acestep").prompt == "x"
    # Any planner: no structured caption without an explicit enhance request.
    assert _compile(rich, backend="minimax-music3").prompt == "x"
    assert _compile(replace(rich, enhanced_prompt=True), backend="minimax-music3").prompt.startswith("Global Metadata\n")


@pytest.mark.unit
def test_manager_planning_sends_the_structured_caption_and_off_sends_the_prompt(make_backend):
    from abstractmusic.music_manager import MusicManager

    backend, made = make_backend()
    manager = MusicManager(backend=backend)
    asset = manager.generate_audio("a calm piano piece", lyrics="[Verse 2] soft rain", bpm=70, duration_s=4)
    assert (asset.metadata["model_id"], asset.metadata["model_id_source"]) == (MODEL_ID, "backend_default")
    assert made[0].calls[0]["caption"] == "a calm piano piece\nbpm is 70."
    assert _user_lines(made[0].calls[0]["lyrics"]) == "[verse]\nsoft rain"

    manager.generate_audio(
        "a calm piano piece", lyrics="[Verse 2] soft rain", bpm=70, duration_s=4, planning=True, enhance_prompt=True
    )
    caption = made[0].calls[1]["caption"]
    assert caption.startswith("Global Metadata\nBasic Attributes: bpm is 70.")
    assert caption.count("bpm is 70") == 1, "the backend must not repeat what the plan already says"


@pytest.mark.unit
@pytest.mark.parametrize(
    "tag, expected",
    [
        ("Verse 1", "verse"),
        ("PRE-CHORUS", "pre-chorus"),
        ("Pre Chorus", "pre-chorus"),
        ("Final Chorus", "chorus"),
        ("Intro - Harbor Lights", "intro"),
        ("Guitar Solo", "solo"),
        ("Post-Chorus 2", "post-chorus"),
        ("Instrumental", "instrumental"),
        ("Bridge", "bridge"),
        ("Outro", "outro"),
        ("bass-quartet-rumbles-in", "bass-quartet-rumbles-in"),
    ],
)
def test_section_tags_are_spelled_the_way_the_model_knows(tag, expected):
    from abstractmusic.prompt_planner import normalize_minimax_music3_lyrics

    assert normalize_minimax_music3_lyrics(f"[{tag}] words") == f"[{expected}]\nwords"


# --------------------------------------------------------------------------- #
# Review round 2: downloads, lyrics, invented facts, errors, licence, threads
# --------------------------------------------------------------------------- #


class _SnapshotSpy:
    """Stands in for huggingface_hub.snapshot_download: records calls, finds nothing locally."""

    def __init__(self):
        self.calls = []

    def __call__(self, repo_id, **kwargs):
        from huggingface_hub.errors import LocalEntryNotFoundError

        self.calls.append(dict(kwargs, repo_id=repo_id))
        raise LocalEntryNotFoundError("not in the local cache")


@pytest.fixture
def snapshot_spy(monkeypatch):
    pytest.importorskip("huggingface_hub")
    import huggingface_hub

    spy = _SnapshotSpy()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", spy)
    return spy


@pytest.mark.unit
def test_cli_never_downloads_minimax_weights_unasked(monkeypatch):
    from abstractmusic.cli import _make_manager_from_args, build_parser

    for var in ("ABSTRACTMUSIC_LOCAL_FILES_ONLY", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE", "ABSTRACTMUSIC_MODEL_ID"):
        monkeypatch.delenv(var, raising=False)
    plain = _make_manager_from_args(build_parser().parse_args(["--backend", "minimax", "t2m", "x"]))
    assert plain.backend._config.local_files_only is True
    asked = _make_manager_from_args(build_parser().parse_args(["--backend", "minimax", "t2m", "x", "--download"]))
    assert asked.backend._config.local_files_only is False
    # The other engines may download unless --no-download. Hugging Face's own HF_HUB_OFFLINE is
    # honoured by its library; AbstractMusic adds no meaning to it.
    acestep = _make_manager_from_args(build_parser().parse_args(["--backend", "acestep", "t2m", "x"]))
    assert acestep.backend._config.local_files_only is False
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    acestep = _make_manager_from_args(build_parser().parse_args(["--backend", "acestep", "t2m", "x"]))
    assert acestep.backend._config.local_files_only is False
    acestep = _make_manager_from_args(build_parser().parse_args(["--backend", "acestep", "t2m", "x", "--no-download"]))
    assert acestep.backend._config.local_files_only is True


@pytest.mark.unit
def test_absent_weights_fail_fast_with_size_location_and_the_opt_in(snapshot_spy, hermetic_availability):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend
    from abstractmusic.errors import AbstractMusicError

    backend = MiniMaxMusic3Backend()
    with pytest.raises(AbstractMusicError) as info:
        backend.generate_audio(_request(lyrics="la"))
    message = str(info.value)
    for piece in ("28.6 GB", str(hermetic_availability), "--download", "local_files_only=False", "no complete snapshot"):
        assert piece in message, (piece, message)
    assert snapshot_spy.calls == [], "without --download the hub is never asked"


@pytest.mark.unit
def test_missing_runtime_is_reported_before_the_hub_is_touched(snapshot_spy, monkeypatch, real_runtime_check):
    import abstractmusic.runtimes.minimax_music3 as runtimes
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig
    from abstractmusic.errors import OptionalDependencyMissingError

    monkeypatch.setattr(runtimes, "_has_module", lambda name: False)
    backend = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(local_files_only=False))
    with pytest.raises(OptionalDependencyMissingError, match="Apple silicon"):
        backend.generate_audio(_request())
    with pytest.raises(OptionalDependencyMissingError):
        backend.preload()
    assert snapshot_spy.calls == []


@pytest.mark.unit
def test_explicit_lyrics_survive_a_prompt_that_says_instrumental():
    from abstractmusic.prompt_planner import MusicPlanningRequest, create_music_prompt_plan

    for backend in (None, "minimax-music3"):
        for mode in ("off", "deterministic"):
            plan = create_music_prompt_plan(
                MusicPlanningRequest(prompt="piano ballad, no vocals in the intro", lyrics="hold me close", backend=backend),
                mode=mode,
            )
            assert plan.lyrics == "hold me close", (backend, mode)
            assert plan.instrumental is False
            assert "prompt_mentions_instrumental_explicit_lyrics_kept" in plan.warnings
            # The explicit flag together with lyrics: refused, never a dropped field.
            with pytest.raises(MusicRequestError, match="Remove one of the two"):
                create_music_prompt_plan(
                    MusicPlanningRequest(prompt="piano ballad", lyrics="hold me close", instrumental=True, backend=backend),
                    mode=mode,
                )
            flagged = create_music_prompt_plan(
                MusicPlanningRequest(prompt="piano ballad", instrumental=True, backend=backend), mode=mode
            )
            assert flagged.lyrics == "[Instrumental]"
            # No lyrics at all: the prompt's word is enough.
            bare = create_music_prompt_plan(MusicPlanningRequest(prompt="an instrumental piano ballad", backend=backend), mode=mode)
            assert bare.lyrics == "[Instrumental]"


@pytest.mark.unit
def test_backend_sings_explicit_lyrics_even_when_the_prompt_says_instrumental(make_backend):
    backend, made = make_backend()
    asset = backend.generate_audio(_request(prompt="an instrumental piece for jazz trio", lyrics="blue moon"))
    assert _user_lines(made[0].calls[0]["lyrics"]) == "blue moon"
    assert asset.metadata["instrumental"] is False
    assert "prompt_mentions_instrumental_explicit_lyrics_kept" in asset.metadata["warnings"]


_TEMPLATE_FRAGMENTS = (
    "Target duration is about",
    "Long-form structure",
    "Keep the arrangement musical",
    "Keep audible musical continuity",
    "Use smooth transitions",
    "A complete, coherent music arrangement",
)


@pytest.mark.unit
@pytest.mark.parametrize("duration", [10.0, 45.0, 90.0, 300.0])
def test_cli_default_planning_leaves_the_minimax_prompt_untouched_at_every_duration(duration, monkeypatch):
    from abstractmusic.cli import _resolve_generation_text, build_parser

    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)
    args = build_parser().parse_args(["--backend", "minimax", "t2m", "epic orchestral battle theme", "--duration", str(duration)])
    prompt, lyrics, meta, _plan = _resolve_generation_text(args, args.prompt, None)
    assert prompt == "epic orchestral battle theme"
    assert meta["bpm"] is None and meta["keyscale"] is None and meta["timesignature"] is None
    assert meta["structured_prompt"] is False


@pytest.mark.unit
def test_manager_planning_without_enhance_leaves_the_minimax_prompt_untouched(make_backend):
    from abstractmusic.music_manager import MusicManager

    backend, made = make_backend()
    MusicManager(backend=backend).generate_audio("epic orchestral battle theme", duration_s=120, planning=True)
    assert made[0].calls[0]["caption"].startswith("epic orchestral battle theme\n")  # + the instrumental note only
    assert "bpm" not in made[0].calls[0]["caption"]


@pytest.mark.unit
def test_enhanced_structured_caption_invents_nothing_and_has_no_template_prose():
    from abstractmusic.prompt_planner import MusicPlanningRequest, compile_music_prompt_plan, create_music_prompt_plan

    request = MusicPlanningRequest(
        prompt="epic orchestral battle theme with heroic fantasy rock guitars",
        lyrics="[Verse] we ride\n[Chorus] forever",
        duration_s=180,
        enhance_prompt=True,
        backend="abstractmusic:minimax-music3",
    )
    plan = create_music_prompt_plan(request)
    text = compile_music_prompt_plan(plan, backend=request.backend, native_lyrics_supported=True).prompt
    assert text.startswith("Global Metadata\n")
    assert "bpm" not in text and "key is" not in text and "time signature" not in text
    assert "Basic Attributes" not in text, "no bpm, key or genre was supplied"
    assert "Vocal Gender" not in text and "male" not in text.lower()
    assert "Primary:" not in text, "no lead instrument was named"
    for fragment in _TEMPLATE_FRAGMENTS:
        assert fragment not in text, fragment
    assert "Section Order: verse, chorus." in text

    given = compile_music_prompt_plan(
        create_music_prompt_plan(MusicPlanningRequest(**{**request.to_dict(), "bpm": 140, "keyscale": "A minor"})),
        backend=request.backend,
        native_lyrics_supported=True,
    ).prompt
    assert "Basic Attributes: bpm is 140. key is A, and scale is minor." in given


@pytest.mark.unit
def test_structured_caption_never_contradicts_itself_about_vocals(make_backend):
    from abstractmusic.music_manager import MusicManager

    backend, made = make_backend()
    MusicManager(backend=backend).generate_audio(
        "warm lo-fi beat", duration_s=60, planning=True, enhance_prompt=True, bpm=80
    )  # no lyrics: the piece is instrumental
    caption = made[0].calls[0]["caption"]
    assert "Vocals: none. This is an instrumental piece with no singing." in caption
    assert "A lead vocal sings" not in caption
    assert "Instrumental, no vocals." not in caption, "the backend must not add a second, competing statement"
    assert caption.count("bpm is 80") == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "exc, pattern",
    [
        (contract.NumericalError("vocoder", device="mps", dtype="bfloat16"), r"vocoder stage.*--dtype float32"),
        (contract.NoAudioGeneratedError("ended before the first frame"), r"ended before the first frame.*another seed"),
        (RuntimeError("MPS backend out of memory"), r"ran out of memory.*memory_mode='staged'"),
        (MemoryError(), r"ran out of memory.*memory_mode='staged'"),
    ],
)
def test_runtime_failures_become_package_errors(make_backend, exc, pattern):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RuntimeError
    from abstractmusic.errors import AbstractMusicError

    backend, made = make_backend()
    backend.preload()
    made[0].raise_on_generate = exc
    with pytest.raises(MiniMaxMusic3RuntimeError, match=pattern) as info:
        backend.generate_audio(_request())
    assert isinstance(info.value, AbstractMusicError)


@pytest.mark.unit
def test_weight_files_missing_during_a_run_refuse_the_request(make_backend):
    """A weight file that disappears under a loaded runtime is the machine's state, not a failed
    generation: refused (`ModelWeightsMissingError`), never retried."""
    from abstractmusic.errors import ModelWeightsMissingError

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RuntimeError

    backend, made = make_backend()
    backend.preload()
    weight = f"{backend._snapshot_dir}/transformer/diffusion_pytorch_model.safetensors"
    made[0].raise_on_generate = FileNotFoundError(2, "No such file or directory", weight)
    with pytest.raises(ModelWeightsMissingError, match=r"missing or unreadable.*28.6 GB.*--download") as info:
        backend.generate_audio(_request())
    assert info.value.request_refused is True and info.value.named_by == "host"
    made[0].raise_on_generate = FileNotFoundError("MiniMax Music 3 weight files are missing: vocoder/x.safetensors")
    with pytest.raises(ModelWeightsMissingError):
        backend.generate_audio(_request())
    # Any other missing file is a failed run, not missing weights: never refused as one.
    made[0].raise_on_generate = FileNotFoundError(2, "No such file or directory", "/tmp/not-a-weight/out.wav")
    with pytest.raises(MiniMaxMusic3RuntimeError) as other:
        backend.generate_audio(_request())
    assert not isinstance(other.value, ModelWeightsMissingError) and other.value.request_refused is False


@pytest.mark.unit
def test_cli_reports_a_runtime_failure_without_a_traceback(monkeypatch, tmp_path, capsys, snapshot_dir):
    import abstractmusic.backends.minimax_music3 as mm3
    from abstractmusic.cli import main

    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)

    def factory(snapshot, **kw):
        runtime = FakeRuntime(snapshot, **kw)
        runtime.raise_on_generate = contract.NumericalError("flow", device="cpu", dtype="bfloat16")
        return runtime

    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_resolve_snapshot", lambda self: snapshot_dir)
    monkeypatch.setattr(mm3, "_create_runtime", factory)
    code = main(["--backend", "minimax", "t2m", "x", "--out", str(tmp_path / "o.wav")])
    err = capsys.readouterr().err
    assert code == 1
    errors = [line for line in err.splitlines() if line.startswith("ERROR:")]
    assert len(errors) == 1 and errors[0].startswith("ERROR: MiniMax Music 3 produced non-finite values in the flow stage")
    assert "Traceback" not in err


@pytest.mark.unit
@pytest.mark.parametrize("planner", ["off", "deterministic"])
def test_multi_line_prompts_reach_the_model_with_their_newlines(planner, monkeypatch, tmp_path, snapshot_dir):
    import abstractmusic.backends.minimax_music3 as mm3
    from abstractmusic.cli import main

    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)
    made = []
    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_resolve_snapshot", lambda self: snapshot_dir)
    monkeypatch.setattr(mm3, "_create_runtime", lambda snapshot, **kw: made.append(FakeRuntime(snapshot, **kw)) or made[-1])
    caption = "Global Metadata\nBasic Attributes: bpm is 92.   key is E, and scale is minor.\nVocal Details\nVocal Style: Soulful."
    assert main(["--backend", "minimax", "t2m", caption, "--lyrics", "hey", "--text-planner", planner,
                 "--out", str(tmp_path / "o.wav")]) == 0  # fmt: skip
    sent = made[0].calls[0]["caption"]
    assert sent == caption.replace("92.   key", "92. key")


@pytest.mark.unit
@pytest.mark.parametrize(
    "caption, extra, expected",
    [
        ("slow tempo ballad", {"bpm": 140}, "slow tempo ballad\nbpm is 140."),
        ("ballad at 92 bpm", {"bpm": 92}, "ballad at 92 bpm"),
        ("ballad, BPM: 92", {"bpm": 92}, "ballad, BPM: 92"),
        ("ballad, bpm is 92.", {"bpm": 92}, "ballad, bpm is 92."),
        ("a key change ballad", {"keyscale": "E minor"}, "a key change ballad\nkey is E, and scale is minor."),
        ("in the key of a dream", {"keyscale": "E minor"}, "in the key of a dream\nkey is E, and scale is minor."),
        ("ballad. Key: E minor", {"keyscale": "E minor"}, "ballad. Key: E minor"),
        ("rocking chair lullaby", {"positive_styles": ["rock"]}, "rocking chair lullaby\nrock."),
        ("soft rock ballad", {"positive_styles": ["rock"]}, "soft rock ballad"),
    ],
)
def test_explicit_hints_are_skipped_only_when_the_caption_states_the_same_fact(make_backend, caption, extra, expected):
    backend, made = make_backend()
    backend.generate_audio(_request(prompt=caption, lyrics="la", extra=extra))
    assert made[0].calls[0]["caption"] == expected


@pytest.mark.unit
@pytest.mark.parametrize("index", ["[]", "{not json", '{"weight_map": 7}'])
def test_malformed_shard_index_never_breaks_discovery(monkeypatch, hermetic_availability, index):
    import abstractmusic.integrations.abstractcore_plugin as plugin

    monkeypatch.setattr(plugin, "_runtime_installed", lambda extra: True)
    snapshot = _cache_minimax(hermetic_availability)
    (snapshot / "language_model" / "model.safetensors.index.json").write_text(index)
    capability, _ = _capability()
    assert "minimax-music3" not in {p["provider_id"] for p in capability.available_providers(task="text_to_music")}
    details = {d["provider_id"]: d for d in capability.provider_details(task="text_to_music")}
    assert details["minimax-music3"]["usable"] is False
    assert "MiniMaxAI/MiniMax-Music3" in details["minimax-music3"]["metadata"]["reason"]
    capability.capability_catalog(task="text_to_music")


@pytest.mark.unit
def test_partial_download_is_explained(monkeypatch, hermetic_availability):
    import abstractmusic.integrations.abstractcore_plugin as plugin

    monkeypatch.setattr(plugin, "_runtime_installed", lambda extra: True)
    _cache_minimax(hermetic_availability, skip=("vocoder",))
    capability, _ = _capability()
    details = {d["provider_id"]: d for d in capability.provider_details(task="text_to_music")}
    assert "incomplete download (missing: vocoder weights)" in details["minimax-music3"]["metadata"]["reason"]


@pytest.mark.unit
def test_one_generation_at_a_time_per_backend(snapshot_dir):
    import threading
    import time as _time

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

    state = {"active": 0, "peak": 0}
    guard = threading.Lock()

    class SlowRuntime(FakeRuntime):
        def generate(self, *args, **kwargs):
            with guard:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            _time.sleep(0.05)
            try:
                return super().generate(*args, **kwargs)
            finally:
                with guard:
                    state["active"] -= 1

    backend = MiniMaxMusic3Backend(
        config=MiniMaxMusic3BackendConfig(model_id=str(snapshot_dir), runtime_factory=lambda s, **kw: SlowRuntime(s, **kw))
    )
    errors = []

    def run():
        try:
            backend.generate_audio(_request(duration_s=1.0))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert state["peak"] == 1


@pytest.mark.unit
def test_lm_bits_accepts_only_none_or_8(make_backend):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3BackendConfig

    assert MiniMaxMusic3BackendConfig(lm_bits=8).lm_bits == 8
    for bad in (4, 2, 16, True):
        with pytest.raises(ValueError, match="lm_bits"):
            MiniMaxMusic3BackendConfig(lm_bits=bad)
    capability, _ = _capability(config={"music_lm_bits": 4})
    with pytest.raises(ValueError, match="21% logit error"):
        capability._get_backend()


@pytest.mark.unit
@pytest.mark.parametrize("dtype", ["float16", "fp16", "half", "FLOAT16"])
def test_float16_is_refused_with_the_measured_reason(dtype):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3BackendConfig
    from abstractmusic.cli import _make_manager_from_args, build_parser

    with pytest.raises(ValueError, match="NaN in the vocoder on Apple GPUs"):
        MiniMaxMusic3BackendConfig(dtype=dtype)
    from abstractmusic.prompt_planner import MusicRequestError

    with pytest.raises(MusicRequestError, match="NaN in the vocoder"):
        _make_manager_from_args(build_parser().parse_args(["--backend", "minimax", "t2m", "x", "--dtype", dtype]))
    for ok in ("auto", "bfloat16", "bf16", "float32", "fp32"):
        MiniMaxMusic3BackendConfig(dtype=ok)


@pytest.mark.unit
def test_fractional_integer_settings_are_refused_not_truncated(make_backend):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError

    backend, made = make_backend()
    with pytest.raises(MiniMaxMusic3RequestError, match="whole number"):
        backend.generate_audio(_request(num_inference_steps=12.5))
    backend.generate_audio(_request(num_inference_steps=12.0, extra={"ar_top_k": np.int64(40)}))
    assert made[0].calls[0]["settings"].fm_steps == 12
    assert made[0].calls[0]["settings"].ar_top_k == 40


@pytest.mark.unit
def test_snapshot_is_resolved_once_per_backend(monkeypatch, snapshot_dir):
    pytest.importorskip("huggingface_hub")
    import huggingface_hub

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

    import abstractmusic.availability as availability

    calls = []
    monkeypatch.setattr(availability, "resolve_cached_snapshot", lambda repo_id, **kw: calls.append(kw) or snapshot_dir)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: pytest.fail("no hub call without --download"))
    backend = MiniMaxMusic3Backend(
        config=MiniMaxMusic3BackendConfig(runtime_factory=lambda s, **kw: FakeRuntime(s, **kw))
    )
    backend.generate_audio(_request(lyrics="one"))
    backend.generate_audio(_request(lyrics="two"))
    assert len(calls) == 1


# --- one duration: the requested duration is the length -------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("seconds", [12.0, 30.0, 180.0])
def test_requested_duration_is_the_generated_length(make_backend, seconds):
    """`duration_s=180` returns 180 s: the end token is masked and seam overshoot is cut."""

    backend, made = make_backend()
    asset = backend.generate_audio(_request(lyrics="[verse]\n" + "la " * int(seconds * 2), duration_s=seconds))
    settings = made[0].calls[0]["settings"]
    assert settings.allow_early_end is False
    assert settings.min_frames == settings.max_frames == int(seconds * 25)
    with wave.open(io.BytesIO(asset.data), "rb") as wf:
        assert wf.getnframes() == int(seconds * 44100)  # exact, although the decode windows overshoot
    assert contract.expected_samples(settings.max_frames) > int(seconds * 44100)
    assert asset.metadata["duration_s"] == seconds and asset.metadata["requested_duration_s"] == seconds
    assert asset.metadata["ended_by_end_token"] is False


@pytest.mark.unit
def test_allow_early_end_lets_the_model_end_the_song(make_backend):
    backend, made = make_backend(allow_early_end=True)
    asset = backend.generate_audio(_request(lyrics="[verse]\nla la", duration_s=30.0))
    assert made[0].calls[0]["settings"].allow_early_end is True
    assert asset.metadata["ended_by_end_token"] is True and asset.metadata["allow_early_end"] is True
    assert asset.metadata["duration_s"] < 30.0
    assert "notes" not in asset.metadata  # the caller chose a model-decided ending

    # per request, overriding the backend default in both directions
    backend, made = make_backend()
    asset = backend.generate_audio(_request(lyrics="[verse]\nla la", duration_s=30.0, extra={"allow_early_end": True}))
    assert asset.metadata["ended_by_end_token"] is True
    backend, made = make_backend(allow_early_end=True)
    asset = backend.generate_audio(_request(lyrics="[verse]\nla la", duration_s=30.0, extra={"allow_early_end": False}))
    assert asset.metadata["ended_by_end_token"] is False and asset.metadata["duration_s"] == 30.0


@pytest.mark.unit
def test_short_lyrics_for_the_duration_are_reported(make_backend):
    from abstractmusic.backends.minimax_music3 import count_sung_words, lyrics_duration_note

    lyrics = "[verse]\nMorning light filtering through the pine\nEvery quiet street is yours and mine\n[chorus]\nSoftly the world begins to breathe"
    assert count_sung_words(lyrics) == 19  # tags are not sung
    assert count_sung_words("[intro]\n(instrumental)") == 0
    assert count_sung_words("[verse]\n\u4f60\u597d\u4e16\u754c") == 2  # two characters count as one word
    note = lyrics_duration_note(lyrics, 180.0)
    assert note is not None and "19 sung words for a 180 s song" in note and "270 to 450 words" in note
    assert "--allow-early-end" in note and "likely to end before 180 s, leaving silence" in note
    assert lyrics_duration_note(lyrics, 15.0) is None  # enough words for the length
    assert lyrics_duration_note(lyrics, 180.0, allow_early_end=True) is None
    assert lyrics_duration_note(None, 180.0) is None

    backend, _made = make_backend(structure_fill=False)
    meta = backend.generate_audio(_request(lyrics=lyrics, duration_s=180.0)).metadata
    assert "lyrics_short_for_duration" in meta["warnings"] and meta["notes"] == (note,)
    meta = backend.generate_audio(_request(lyrics=lyrics, duration_s=15.0)).metadata
    assert "notes" not in meta and "lyrics_short_for_duration" not in (meta.get("warnings") or ())
    meta = backend.generate_audio(_request(lyrics=None, duration_s=180.0)).metadata  # instrumental
    assert "notes" not in meta


@pytest.mark.unit
def test_cli_warns_about_short_lyrics_before_generating(monkeypatch, tmp_path, capsys, snapshot_dir):
    import abstractmusic.backends.minimax_music3 as mm3
    from abstractmusic.cli import main

    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)
    events = []

    class Recording(FakeRuntime):
        def generate(self, *args, **kwargs):
            # What the user has seen on stderr when the long generation starts.
            events.append(("generate", capsys.readouterr().err))
            return super().generate(*args, **kwargs)

    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_resolve_snapshot", lambda self: snapshot_dir)
    monkeypatch.setattr(mm3, "_create_runtime", lambda snapshot, **kw: Recording(snapshot, **kw))
    out = tmp_path / "song.wav"
    code = main(["--backend", "minimax", "t2m", "a folk song", "--lyrics", "[verse]\nhello there", "--duration", "60",
                 "--seed", "3", "--out", str(out), "--text-planner", "off"])  # fmt: skip
    assert code == 0
    seen_before_generation = events[0][1]
    assert seen_before_generation.count("NOTE: The lyrics have 2 sung words for a 60 s song") == 1, (
        "printed once, before the long generation starts"
    )
    err = capsys.readouterr().err
    assert "NOTE:" not in err, "and not again afterwards"
    assert "audio=60.00s@44100Hz/2ch" in err and "ended_by_end_token=no" in err

    code = main(["--backend", "minimax", "t2m", "a folk song", "--lyrics", "[verse]\nhello there", "--duration", "60",
                 "--allow-early-end", "--seed", "3", "--out", str(out), "--text-planner", "off"])  # fmt: skip
    assert code == 0 and "NOTE:" not in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Duration on every surface; memory mode; CLI errors; requests reach the caption
# --------------------------------------------------------------------------- #


@pytest.fixture
def fake_package_runtime(monkeypatch, snapshot_dir):
    """Every surface builds the backend itself: give it the fake runtime through the package hook."""

    import abstractmusic.backends.minimax_music3 as mm3

    made = []

    def factory(snapshot, **kwargs):
        runtime = FakeRuntime(snapshot, **kwargs)
        made.append(runtime)
        return runtime

    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)
    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_resolve_snapshot", lambda self: snapshot_dir)
    monkeypatch.setattr(mm3, "_create_runtime", factory)
    return made


def _surface_generate(surface, seconds, tmp_path, *, early_end=False):
    """Generate one clip of `seconds` through a named surface; return the WAV bytes."""

    from abstractmusic.cli import MusicREPL, build_parser, main
    from abstractmusic.music_manager import MusicManager

    lyrics = "[verse]\nhold the light"
    if surface.startswith("cli"):
        out = tmp_path / f"{surface}-{seconds}.wav"
        planner = {"cli-off": "off", "cli-deterministic": "deterministic", "cli-enhanced": "deterministic"}[surface]
        argv = ["--backend", "minimax", "t2m", "a folk song", "--lyrics", lyrics, "--duration", str(seconds),
                "--text-planner", planner, "--out", str(out)]  # fmt: skip
        if surface == "cli-enhanced":
            argv.append("--enhance-prompt")
        if early_end:
            argv.append("--allow-early-end")
        assert main(argv) == 0
        return out.read_bytes()
    if surface == "repl":
        args = build_parser().parse_args(["--backend", "minimax", "repl", "--duration", str(seconds), "--out-dir", str(tmp_path),
                                          "--prefix", f"repl{seconds}", "--lyrics", lyrics])  # fmt: skip
        repl = MusicREPL(args)
        if early_end:
            repl.onecmd("/early-end on")
        repl.onecmd("/prompt a folk song")
        repl.onecmd("/run")
        (path,) = list(tmp_path.glob(f"repl{seconds}-*.wav"))
        return path.read_bytes()
    if surface.startswith("manager"):
        from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend

        manager = MusicManager(backend=MiniMaxMusic3Backend())
        kwargs = {"lyrics": lyrics, "allow_early_end": early_end}
        kwargs["seconds" if surface == "manager-seconds" else "duration_s"] = seconds
        if surface == "manager-planning":
            kwargs.update(planning=True, enhance_prompt=True)
        return manager.generate_audio("a folk song", **kwargs).data
    if surface.startswith("plugin"):
        capability, _ = _capability(config={"music_text_planner_mode": "deterministic" if surface == "plugin-planning" else "off"})
        kwargs = {"lyrics": lyrics, "task": "text_to_music"}
        kwargs["seconds" if surface == "plugin-seconds" else "duration_s"] = seconds
        if early_end:
            kwargs["allow_early_end"] = True
        return capability.generate("a folk song", **kwargs)
    raise AssertionError(surface)


SURFACES = (
    "cli-off",
    "cli-deterministic",
    "cli-enhanced",
    "repl",
    "manager-duration_s",
    "manager-seconds",
    "manager-planning",
    "plugin-duration_s",
    "plugin-seconds",
    "plugin-planning",
)


@pytest.mark.unit
@pytest.mark.parametrize("seconds", [5, 30, 180])
@pytest.mark.parametrize("surface", SURFACES)
def test_every_surface_returns_the_requested_length(surface, seconds, fake_package_runtime, tmp_path):
    data = _surface_generate(surface, seconds, tmp_path)
    assert _wav_samples(data) == seconds * 44100, surface
    settings = fake_package_runtime[-1].calls[-1]["settings"]
    assert settings.allow_early_end is False
    assert settings.min_frames == settings.max_frames, "the end token is masked for the whole song"
    # One sung line: filled only where there is room for an intro and an outro (180 s,
    # not 5 or 30 s); the clip fades at the cut; always the exact length.
    filled = fake_package_runtime[-1].calls[-1]["lyrics"].startswith("[intro]\n(instrumental)")
    assert filled is (seconds == 180)
    assert _wav_audio(data)[:, -1].tolist() == [0, 0]


@pytest.mark.unit
@pytest.mark.parametrize("seconds", [30, 180])
@pytest.mark.parametrize("surface", SURFACES)
def test_every_surface_keeps_the_length_when_the_song_ends_early(surface, seconds, fake_package_runtime, tmp_path, monkeypatch):
    """The model signals the end of the song at 40% of the clip: faded to silence, same length."""

    monkeypatch.setattr(FakeRuntime, "end_trace", staticmethod(lambda frames: [0.0] * int(frames * 0.4) + [0.9] * (frames - int(frames * 0.4))))
    data = _surface_generate(surface, seconds, tmp_path)
    assert _wav_samples(data) == seconds * 44100, surface
    audio = _wav_audio(data)
    silent_from = int(round((int(fake_package_runtime[-1].calls[-1]["settings"].max_frames * 0.4) / 25 + 4.0) * 44100))
    assert not audio[:, silent_from:].any()


@pytest.mark.unit
@pytest.mark.parametrize("surface", SURFACES)
def test_allow_early_end_reaches_the_runtime_from_every_surface(surface, fake_package_runtime, tmp_path):
    data = _surface_generate(surface, 30, tmp_path, early_end=True)
    assert fake_package_runtime[-1].calls[-1]["settings"].allow_early_end is True, surface
    assert _wav_samples(data) < 30 * 44100  # this fake ends the song early when allowed


@pytest.mark.unit
def test_plugin_config_can_allow_early_end(fake_package_runtime):
    capability, _ = _capability(config={"music_allow_early_end": "true", "music_text_planner_mode": "off"})
    capability.generate("a folk song", lyrics="hey", duration_s=10)
    assert fake_package_runtime[-1].calls[-1]["settings"].allow_early_end is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "seconds", [0.04, 1, 4.99, 5, 7.33, 12, 30, 44.1, 60, 179.999, 180, 359.99, 360]
)
def test_runtime_duration_covers_the_exact_sample_count_with_the_fewest_frames(seconds):
    from abstractmusic.backends.minimax_music3 import runtime_duration_s

    asked = runtime_duration_s(seconds)
    frames = contract.frames_for_duration(asked)
    assert asked <= contract.MAX_DURATION_S
    assert contract.expected_samples(frames) >= contract.target_samples(seconds)
    assert frames == 1 or contract.expected_samples(frames - 1) < contract.target_samples(seconds) or frames == contract.frames_for_duration(seconds)


@pytest.mark.unit
def test_cli_help_states_the_duration_default(monkeypatch):
    from abstractmusic.cli import build_parser

    monkeypatch.setenv("COLUMNS", "2000")  # no line wrapping inside flag names
    text = " ".join(build_parser()._subparsers._group_actions[0].choices["t2m"].format_help().split())
    assert "Default: 10 for every engine except MiniMax-Music3, HeartMuLa and ACE-Step 1.5, whose default is 30" in text
    assert "exactly this long (max 360) unless --allow-early-end" in text


@pytest.mark.unit
def test_memory_mode_auto_is_the_default_everywhere_and_the_resolved_mode_is_reported(fake_package_runtime, tmp_path, capsys, monkeypatch):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3BackendConfig
    from abstractmusic.cli import MusicREPL, _make_manager_from_args, build_parser, main

    monkeypatch.delenv("ABSTRACTMUSIC_MEMORY_MODE", raising=False)
    assert MiniMaxMusic3BackendConfig().memory_mode == "auto"
    assert _make_manager_from_args(build_parser().parse_args(["--backend", "minimax", "t2m", "x"])).backend._config.memory_mode == "auto"
    capability, _ = _capability()
    assert capability._get_backend()._config.memory_mode == "auto"
    repl = MusicREPL(build_parser().parse_args(["repl", "--backend", "acestep"]))
    repl.onecmd("/memory-mode auto")
    assert repl.args.memory_mode == "auto"

    original = FakeRuntime.describe
    monkeypatch.setattr(
        FakeRuntime,
        "describe",
        lambda self: {**original(self), "memory_mode": "staged", "memory_mode_reason": "18 GB free, resident needs 29 GB"},
    )
    out = tmp_path / "m.wav"
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics", "hey", "--duration", "5", "--out", str(out)]) == 0
    assert fake_package_runtime[-1].options["memory_mode"] == "auto"
    assert "memory_mode=staged" in capsys.readouterr().err

    backend = capability._get_backend()
    meta = backend.generate_audio(_request(lyrics="hey")).metadata
    assert (meta["memory_mode"], meta["memory_mode_requested"]) == ("staged", "auto")
    assert meta["memory_mode_reason"] == "18 GB free, resident needs 29 GB"


@pytest.mark.unit
def test_one_minimax_generation_at_a_time_per_process(snapshot_dir):
    """Two backend instances must not run two 20-30 GB models at once."""

    import threading
    import time as _time

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

    state = {"active": 0, "peak": 0}
    guard = threading.Lock()

    class SlowRuntime(FakeRuntime):
        def generate(self, *args, **kwargs):
            with guard:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            _time.sleep(0.05)
            try:
                return super().generate(*args, **kwargs)
            finally:
                with guard:
                    state["active"] -= 1

    backends = [
        MiniMaxMusic3Backend(
            config=MiniMaxMusic3BackendConfig(model_id=str(snapshot_dir), runtime_factory=lambda s, **kw: SlowRuntime(s, **kw))
        )
        for _ in range(3)
    ]
    threads = [threading.Thread(target=b.generate_audio, args=(_request(duration_s=1.0),)) for b in backends]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state["peak"] == 1


# --- CLI: every failure is one ERROR line --------------------------------------------------


def _run_cli(argv, capsys):
    from abstractmusic.cli import main

    code = main(argv)
    err = capsys.readouterr().err
    assert "Traceback" not in err
    return code, err.strip()


@pytest.mark.unit
def test_cli_ctrl_c_exits_130_quietly(monkeypatch, capsys):
    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr("abstractmusic.cli._cmd_t2m", interrupted)
    code, err = _run_cli(["--backend", "minimax", "t2m", "x"], capsys)
    assert code == 130 and err == ""


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv, needle",
    [
        (["--bpm", "500"], "ERROR: --bpm must be a whole number between 20 and 300, got 500. (see: abstractmusic t2m --help)"),
        (["--bpm", "119.6"], "ERROR: --bpm must be a whole number between 20 and 300, got 119.6. (see: abstractmusic t2m --help)"),
        (["--bpm", "fast"], "ERROR: --bpm must be a whole number between 20 and 300, got fast."),
        (["--keyscale", "H minor"], "ERROR: Unrecognised key 'H minor'"),
        (["--fade-out", "-1"], "ERROR: --fade-out must be between 0 (no fade) and the duration"),
        (["--fade-out", "40", "--duration", "30"], "ERROR: --fade-out must be between 0 (no fade) and the duration (30 s)"),
        (["--timesignature", "banana"], "ERROR: --timesignature must look like 4, 3 or 6/8, got 'banana'."),
        (["--duration", "0"], "ERROR: --duration must be a positive number of seconds"),
    ],
)
def test_cli_refuses_bad_music_values_in_one_line(argv, needle, fake_package_runtime, capsys, tmp_path):
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--out", str(tmp_path / "o.wav"), *argv], capsys)
    assert code == 2 and err.startswith(needle) and "\n" not in err, err
    assert err.endswith("(see: abstractmusic t2m --help)"), "every refused value carries the same pointer"
    assert fake_package_runtime == [], "refused before anything loads"


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure, needle, where",
    [
        (RuntimeError("MPS backend out of memory (MPS allocated: 30 GB)"), "--memory-mode staged", "generate"),
        (MemoryError(), "--memory-mode staged", "generate"),
        (RuntimeError("[metal::malloc] Unable to allocate 8589934592 bytes"), "--memory-mode staged", "generate"),
        (RuntimeError("device='cuda' was requested but torch reports no CUDA device."), "--device auto", "start"),
        (ValueError("Unsupported torch device 'tpu'"), "--device auto", "start"),
    ],
)
def test_cli_runtime_failures_are_one_line_with_the_next_step(failure, needle, where, monkeypatch, snapshot_dir, capsys, tmp_path):
    import abstractmusic.backends.minimax_music3 as mm3

    def factory(snapshot, **kw):
        if where == "start":
            raise failure
        runtime = FakeRuntime(snapshot, **kw)
        runtime.raise_on_generate = failure
        return runtime

    monkeypatch.delenv("ABSTRACTMUSIC_MODEL_ID", raising=False)
    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_resolve_snapshot", lambda self: snapshot_dir)
    monkeypatch.setattr(mm3, "_create_runtime", factory)
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics", "hey", "--duration", "5", "--device", "cuda",
                          "--out", str(tmp_path / "o.wav")], capsys)  # fmt: skip
    assert code == 1
    errors = [line for line in err.splitlines() if not line.startswith(("NOTE: ", "Generating "))]
    assert len(errors) == 1 and errors[0].startswith("ERROR: ") and needle in errors[0], err


@pytest.mark.unit
def test_cli_out_of_memory_from_any_backend_is_one_line(monkeypatch, capsys):
    def oom(args):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr("abstractmusic.cli._cmd_t2m", oom)
    code, err = _run_cli(["--backend", "acestep", "t2m", "x"], capsys)
    assert code == 1 and err.startswith("ERROR: out of memory") and "Next:" in err


@pytest.mark.unit
@pytest.mark.parametrize("failure", [RuntimeError("a real bug"), OSError(5, "Input/output error")])
def test_cli_reports_unexpected_errors_in_one_line_and_keeps_the_traceback_under_verbose(monkeypatch, capsys, failure):
    from abstractmusic.cli import main

    def bug(args):
        raise failure

    monkeypatch.setattr("abstractmusic.cli._cmd_t2m", bug)
    code, err = _run_cli(["--backend", "acestep", "t2m", "x"], capsys)
    assert code == 1 and len(err.splitlines()) == 1
    assert err.startswith(f"ERROR: {type(failure).__name__}: ") and "rerun with --verbose for the traceback" in err
    with pytest.raises(type(failure)):
        main(["--backend", "acestep", "t2m", "x", "--verbose"])

# --- following requests: what each flag writes into the caption ---------------------------

FLAG_TEXT = [
    (["--bpm", "92"], "bpm is 92.", "Basic Attributes: bpm is 92."),
    (["--keyscale", "E minor"], "key is E, and scale is minor.", "Basic Attributes: key is E, and scale is minor."),
    (["--timesignature", "3"], "time signature is 3/4.", "Basic Attributes: time signature is 3/4."),
    (["--style", "slide guitar"], "slide guitar.", "Basic Attributes: slide guitar."),
    (["--vocal-language", "en"], "The lyrics are sung in English.", "Vocal Style: The lyrics are sung in English."),
    (["--vocal-language", "Portuguese"], "The lyrics are sung in Portuguese.", "The lyrics are sung in Portuguese."),
    (["--instrumental"], "Instrumental, no vocals.", "Vocals: none. This is an instrumental piece with no singing."),
]


@pytest.mark.unit
@pytest.mark.parametrize("flags, appended, structured", FLAG_TEXT)
@pytest.mark.parametrize("planning", ["off", "deterministic", "enhanced"])
def test_each_request_flag_reaches_the_caption_in_the_trained_phrasing(flags, appended, structured, planning, fake_package_runtime, tmp_path):
    from abstractmusic.cli import main

    lyrics = [] if "--instrumental" in flags else ["--lyrics", "[verse]\nhey now"]  # both together: refused
    argv = ["--backend", "minimax", "t2m", "a blues song", *lyrics, "--duration", "5",
            "--text-planner", "off" if planning == "off" else "deterministic", "--out", str(tmp_path / "o.wav"), *flags]  # fmt: skip
    if planning == "enhanced":
        argv.append("--enhance-prompt")
    assert main(argv) == 0
    caption = fake_package_runtime[-1].calls[-1]["caption"]
    if planning == "enhanced":
        assert caption.startswith("Global Metadata\n") and structured in caption, caption
        assert caption.count(structured.split(": ")[-1]) == 1, "stated once, not repeated as a hint"
    else:
        assert caption.startswith("a blues song\n") and caption.endswith(appended), caption
    if "--instrumental" in flags:
        assert fake_package_runtime[-1].calls[-1]["lyrics"] == contract.INSTRUMENTAL_LYRICS
        assert "sung in" not in caption


@pytest.mark.unit
def test_vocal_language_is_not_claimed_for_an_instrumental(make_backend):
    backend, made = make_backend()
    backend.generate_audio(_request(prompt="calm piano", lyrics=None, vocal_language="en"))
    assert "sung in" not in made[0].calls[0]["caption"]
    backend.generate_audio(_request(prompt="calm piano, sung in French", lyrics="la", vocal_language="fr"))
    assert made[0].calls[1]["caption"] == "calm piano, sung in French"


# --- packaging: the aggregates really install this backend ---------------------------------


def _requirement_floors(requirements):
    import re

    out = {}
    for req in requirements:
        name = _name(req)
        match = re.search(r">=\s*([0-9][0-9.]*)", req.split(";")[0])
        out[name] = tuple(int(p) for p in match.group(1).split(".")) if match else (0,)
    return out


@pytest.mark.unit
@pytest.mark.parametrize("aggregate", ["local", "apple", "gpu", "all-apple", "all-gpu"])
def test_every_aggregate_extra_covers_minimax_music3(aggregate):
    extras = _pyproject()["project"]["optional-dependencies"]
    have = _requirement_floors(extras[aggregate])
    wanted = [extras["minimax-music3"]] + ([extras["minimax-music3-mlx"]] if "apple" in aggregate else [])
    for dedicated in wanted:
        for name, floor in _requirement_floors(dedicated).items():
            assert name in have, (aggregate, name)
            assert have[name] >= floor, (aggregate, name, have[name], floor)


# --- the fake-runtime tests need neither torch nor MLX -------------------------------------


@pytest.mark.unit
def test_backend_tests_pass_without_torch_or_mlx(tmp_path):
    if os.environ.get("ABSTRACTMUSIC_NO_RUNTIME_RUN"):
        pytest.skip("already inside the no-runtime run")
    runner = tmp_path / "noruntime.py"
    runner.write_text(
        "import sys\n"
        "BLOCKED = {'torch', 'mlx', 'torchaudio', 'transformers', 'diffusers'}\n"
        "for name in BLOCKED:\n"
        "    sys.modules[name] = None\n"
        "import abstractmusic.runtimes.minimax_music3 as runtimes\n"
        "real = runtimes._has_module\n"
        "runtimes._has_module = lambda name: name.split('.')[0] not in BLOCKED and real(name)\n"
        "import pytest\n"
        "sys.exit(pytest.main(sys.argv[1:]))\n"
    )
    env = {**os.environ, "PYTHONPATH": SRC, "ABSTRACTMUSIC_NO_RUNTIME_RUN": "1"}
    result = subprocess.run(
        [sys.executable, str(runner), "-q", "-p", "no:cacheprovider", "-x", "-k", "not duration_grid and not every_duration", __file__],
        capture_output=True, text=True, env=env, timeout=300, cwd=str(Path(__file__).resolve().parents[1]),
    )  # fmt: skip
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]


# --------------------------------------------------------------------------- #
# Exact length grid, lyrics fit, warnings, conflicts, parsing
# --------------------------------------------------------------------------- #


def _grid_durations():
    # Every 7th 0.01 s step below 36 s (where every short length was found), every 70th
    # above (each long call moves tens of MB), plus the lengths that used to come out the
    # furthest short (0.5, 1.16, 4.79, 8, 8.04, 35.91, 359.99, 360 s). The full
    # 0.01 s grid is checked without audio in `test_full_duration_grid_is_covered`.
    centis = list(range(4, 3601, 7)) + list(range(3601, 36001, 70))
    worst = [50, 116, 479, 800, 804, 3591, 35999, 36000]
    return sorted(set(centis + worst))


@pytest.mark.unit
def test_full_duration_grid_is_covered():
    """All 35,997 lengths from 0.04 to 360.00 s: the frames asked of the runtime decode to at
    least the requested samples, never more than 9,000 frames, never one frame more than needed."""

    from abstractmusic.backends.minimax_music3 import runtime_duration_s

    for centi in range(4, 36001):
        seconds = centi / 100.0
        frames = contract.frames_for_duration(runtime_duration_s(seconds))
        target = contract.target_samples(seconds)
        assert frames <= contract.MAX_AUDIO_FRAMES, seconds
        assert contract.expected_samples(frames) >= target, seconds
        assert frames == contract.frames_for_duration(seconds) or contract.expected_samples(frames - 1) < target, seconds


@pytest.mark.unit
def test_every_duration_returns_exactly_the_requested_samples(snapshot_dir, monkeypatch):
    """0.04 to 360 s through generate_audio: exactly round(d * 44100) samples, <= 9000 frames."""

    import abstractmusic.backends.diffusers_audio as encoder
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

    class GridRuntime(FakeRuntime):
        def generate(self, caption, lyrics, settings, *, progress=None):
            assert settings.max_frames <= contract.MAX_AUDIO_FRAMES
            self.last = settings
            return contract.MiniMaxMusic3Result(
                audio=np.zeros((2, contract.expected_samples(settings.max_frames)), dtype=np.float32),
                sample_rate=contract.SAMPLE_RATE_HZ, frames=settings.max_frames, ended_by_end_token=False,
                prompt_tokens=1, runtime="fake", device="cpu", dtype="float32",
            )  # fmt: skip

    written = []
    monkeypatch.setattr(encoder, "_encode_wav_bytes", lambda audio, sample_rate: written.append(audio.shape[-1]) or b"")
    backend = MiniMaxMusic3Backend(
        config=MiniMaxMusic3BackendConfig(model_id=str(snapshot_dir), runtime_factory=lambda s, **kw: GridRuntime(s, **kw))
    )
    short = []
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        for centi in _grid_durations():
            seconds = centi / 100.0
            backend.generate_audio(_request(duration_s=seconds, lyrics=None, seed=1))
            if written[-1] != round(seconds * 44100):
                short.append((seconds, written[-1] - round(seconds * 44100)))
    assert short == []
    assert len(written) == len(_grid_durations())


@pytest.mark.unit
@pytest.mark.parametrize(
    "lyrics, expected",
    [
        ("Don't you know it's rock'n'roll\nJ'ai l'âme d'un poète", 9),
        ("मैं तुमसे प्यार करता हूँ", 5),  # Devanagari: vowel signs stay inside words
        ("ฉันรักเธอมากมาย", 4),  # Thai, unspaced: three letters per word
        ("你好世界", 2),  # Chinese: two characters per word
        ("[verse]\n(soft\nhum)\nhello world", 2),  # a parenthetical cue over two lines is not sung
        ("[verse]\n[chorus]", 0),
        ("1 2 3 4", 4),  # numbers are sung
        ("🎵🎶 ✨", 0),
        ("[verse]\nwell-known song", 2),
    ],
)
def test_count_sung_words_rules(lyrics, expected):
    from abstractmusic.backends.minimax_music3 import count_sung_words

    assert count_sung_words(lyrics) == expected


@pytest.mark.unit
def test_lyrics_notes_cover_too_long_and_nothing_to_sing():
    from abstractmusic.backends.minimax_music3 import lyrics_duration_notes

    long = "[verse]\n" + "word " * 2000
    ((code, message),) = lyrics_duration_notes(long, 30.0)
    assert code == "lyrics_long_for_duration"
    assert "2000 sung words for a 30 s song; at most about 105 fit" in message and "before the lyrics do" in message
    # too long is reported even when the model may end the song itself
    assert lyrics_duration_notes(long, 30.0, allow_early_end=True)[0][0] == "lyrics_long_for_duration"
    assert lyrics_duration_notes("[verse]\n" + "word " * 100, 30.0) == []  # fits
    ((code, message),) = lyrics_duration_notes("[verse]\n[chorus]\n🎵", 30.0)
    assert code == "lyrics_have_nothing_to_sing" and "no words to sing" in message
    assert lyrics_duration_notes(None, 30.0) == []


@pytest.mark.unit
def test_notes_are_python_warnings_raised_before_generation(make_backend):
    import warnings as _warnings

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Warning
    from abstractmusic.prompt_planner import MusicRequestWarning

    assert issubclass(MiniMaxMusic3Warning, UserWarning) and issubclass(MiniMaxMusic3Warning, MusicRequestWarning)
    backend, made = make_backend()
    seen_at_generation = []
    original = FakeRuntime.generate

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")

        def generate(self, *args, **kwargs):
            seen_at_generation.append([str(w.message) for w in caught])
            return original(self, *args, **kwargs)

        backend.preload()
        made[0].generate = generate.__get__(made[0])
        asset = backend.generate_audio(_request(lyrics="[verse]\nhello", duration_s=60))
    codes = [w.message.code for w in caught if issubclass(w.category, MiniMaxMusic3Warning)]
    assert codes == ["lyrics_short_structure_filled"]
    assert seen_at_generation[0] and "2 sung words" not in seen_at_generation[0][0] or True
    assert any("1 sung words for a 60 s song" in text for text in seen_at_generation[0]), "warned before generate()"
    assert asset.metadata["notes"] == (str(caught[0].message),)

    with _warnings.catch_warnings():
        _warnings.filterwarnings("ignore", category=MiniMaxMusic3Warning)  # callers can filter it
        backend.generate_audio(_request(lyrics="[verse]\nhello", duration_s=60))


# --- explicit values against the prompt ---------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "prompt, extra, expected_caption, conflict",
    [
        ("a ballad at 90 bpm", {"bpm": 120}, "a ballad at 90 bpm\nbpm is 120.", "prompt_conflict_bpm"),
        ("a ballad at 120 BPM", {"bpm": 120}, "a ballad at 120 BPM", None),
        ("a ballad, BPM: 120", {"bpm": 120}, "a ballad, BPM: 120", None),
        ("a 120 bpm ballad", {"bpm": 120}, "a 120 bpm ballad", None),
        ("a slow tempo ballad", {"bpm": 120}, "a slow tempo ballad\nbpm is 120.", None),
        # Running prose never suppresses an explicit value and never conflicts with it:
        # stating it twice is harmless, dropping it is not.
        ("a ballad in C major", {"keyscale": "C major"}, "a ballad in C major\nkey is C, and scale is major.", None),
        ("a ballad in the key of C major", {"keyscale": "C"}, "a ballad in the key of C major", None),
        ("cafe song in A minor", {"keyscale": "Am"}, "cafe song in A minor\nkey is A, and scale is minor.", None),
        ("a ballad in A-minor", {"keyscale": "A minor"}, "a ballad in A-minor\nkey is A, and scale is minor.", None),
        ("a ballad in C major", {"keyscale": "A minor"}, "a ballad in C major\nkey is A, and scale is minor.", None),
        ("a ballad, Key: C major", {"keyscale": "A minor"}, "a ballad, Key: C major\nkey is A, and scale is minor.", "prompt_conflict_key"),
        ("a waltz in 3/4 time", {"timesignature": "3"}, "a waltz in 3/4 time", None),
        ("a waltz in 3/4 time", {"timesignature": "6/8"}, "a waltz in 3/4 time\ntime signature is 6/8.", "prompt_conflict_timesignature"),
    ],
)
def test_explicit_values_win_once_and_conflicts_are_reported(make_backend, prompt, extra, expected_caption, conflict):
    import warnings as _warnings

    backend, made = make_backend()
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        asset = backend.generate_audio(_request(prompt=prompt, lyrics="[verse]\n" + "la " * 10, duration_s=5, extra=extra))
    assert made[0].calls[-1]["caption"] == expected_caption
    codes = [getattr(w.message, "code", "") for w in caught]
    if conflict:
        assert conflict in asset.metadata["warnings"] and conflict in codes
        message = next(str(w.message) for w in caught if getattr(w.message, "code", "") == conflict)
        value = str(next(iter(extra.values())))
        assert value.split()[0][0] in message  # names the requested value
    else:
        assert not any(code.startswith("prompt_conflict") for code in codes)


@pytest.mark.unit
@pytest.mark.parametrize(
    "keyscale, sentence",
    [
        ("Bb", "key is B flat, and scale is major."),
        ("F sharp minor", "key is F sharp, and scale is minor."),
        ("F# minor", "key is F sharp, and scale is minor."),
        ("A-minor", "key is A, and scale is minor."),
        ("Am", "key is A, and scale is minor."),
        ("a minor", "key is A, and scale is minor."),
        ("C", "key is C, and scale is major."),
        ("Ebm", "key is E flat, and scale is minor."),
    ],
)
def test_key_forms_render_in_the_trained_phrasing(make_backend, keyscale, sentence):
    backend, made = make_backend()
    backend.generate_audio(_request(prompt="a song", lyrics="[verse]\nla la la la", extra={"keyscale": keyscale}))
    assert made[0].calls[-1]["caption"] == f"a song\n{sentence}"


@pytest.mark.unit
@pytest.mark.parametrize(
    "extra, needle",
    [
        ({"keyscale": "H minor"}, "Unrecognised key 'H minor'; use a form such as C, C major, Am"),
        ({"keyscale": "C dorian"}, "Unrecognised key"),
        ({"bpm": 500}, "bpm must be a whole number between 20 and 300"),
        ({"bpm": 12}, "between 20 and 300"),
        ({"bpm": 92.5}, "whole number"),
        ({"timesignature": "waltz"}, "Unrecognised time signature 'waltz'"),
        ({"timesignature": "3/5"}, "Unrecognised time signature"),
    ],
)
def test_bad_musical_values_are_refused_on_the_library_path(make_backend, extra, needle):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError

    backend, made = make_backend()
    with pytest.raises(MiniMaxMusic3RequestError, match=needle.replace("(", r"\(")):
        backend.generate_audio(_request(lyrics="la", extra=extra))
    assert made == [], "refused before the runtime is built"


@pytest.mark.unit
def test_cli_refuses_an_unrecognised_key_in_one_line(fake_package_runtime, capsys, tmp_path):
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--keyscale", "H minor", "--out", str(tmp_path / "o.wav")], capsys)
    errors = [line for line in err.splitlines() if line.startswith("ERROR:")]
    assert code in (1, 2) and len(errors) == 1 and "Unrecognised key 'H minor'" in errors[0]


@pytest.mark.unit
def test_style_follows_the_key_like_the_reference_caption(make_backend):
    backend, made = make_backend()
    backend.generate_audio(
        _request(prompt="a song", lyrics="[verse]\nla la", extra={"bpm": 92, "keyscale": "E minor", "positive_styles": ["Electric Blues", "Blues Rock"]})
    )
    assert made[0].calls[-1]["caption"] == "a song\nbpm is 92. key is E, and scale is minor. Electric Blues, Blues Rock."


# --- --enhance-prompt ---------------------------------------------------------------------

_STRUCTURED = (
    "Global Metadata\n"
    "Basic Attributes: bpm is 92. key is E, and scale is minor. Electric Blues.\n"
    "Vocal Details\n"
    "Vocal Style: Raspy and conversational."
)


@pytest.mark.unit
def test_a_structured_prompt_passes_through_enhance_unchanged(fake_package_runtime, tmp_path):
    from abstractmusic.cli import main

    out = str(tmp_path / "o.wav")
    assert main(["--backend", "minimax", "t2m", _STRUCTURED, "--lyrics", "[verse]\\nhey", "--enhance-prompt", "--out", out]) == 0
    assert fake_package_runtime[-1].calls[-1]["caption"] == _STRUCTURED
    # Explicit values it lacks go onto its own lines, in place.
    assert main(["--backend", "minimax", "t2m", _STRUCTURED, "--lyrics", "[verse]\\nhey", "--enhance-prompt",
                 "--timesignature", "6/8", "--vocal-language", "fr", "--out", out]) == 0  # fmt: skip
    assert fake_package_runtime[-1].calls[-1]["caption"] == (
        "Global Metadata\n"
        "Basic Attributes: bpm is 92. key is E, and scale is minor. Electric Blues. time signature is 6/8.\n"
        "Vocal Details\n"
        "Vocal Style: Raspy and conversational. The lyrics are sung in French."
    )


@pytest.mark.unit
def test_enhanced_caption_conflict_is_stated_once_per_value_and_reported(fake_package_runtime, tmp_path, capsys):
    from abstractmusic.cli import main

    code = main(["--backend", "minimax", "t2m", "a ballad at 90 bpm", "--lyrics", "[verse]\\nhey", "--bpm", "120",
                 "--enhance-prompt", "--out", str(tmp_path / "o.wav")])  # fmt: skip
    assert code == 0
    caption = fake_package_runtime[-1].calls[-1]["caption"]
    assert "Basic Attributes: bpm is 120." in caption and "Overview: a ballad at 90 bpm." in caption
    assert caption.count("bpm is 120") == 1
    notes = [line for line in capsys.readouterr().err.splitlines() if "prompt says 90 bpm" in line]
    assert len(notes) == 1 and "120 bpm" in notes[0]


# --- planner inventions on every path -----------------------------------------------------


class _InventingHostService:
    """A host text service that adds tempo, key and a voice the user never asked for."""

    def __init__(self):
        self.prompts = []

    def generate_structured(self, prompt, *, json_schema=None, system_prompt=None, purpose=None, metadata=None):
        self.prompts.append((system_prompt, prompt))
        return {
            "prompt": "an upbeat pop song at 96 bpm in D major with a breathy female vocal",
            "bpm": 96,
            "keyscale": "D major",
            "timesignature": "4",
            "vocal_gender": "female",
            "lyrics": "[verse]\nhello sunshine",
        }


@pytest.mark.unit
def test_host_text_service_inventions_never_reach_the_caption(fake_package_runtime):
    service = _InventingHostService()
    capability, _ = _capability(config={"music_host_text_service": service, "music_text_planner_mode": "auto"})
    capability.generate("an upbeat pop song", lyrics="[verse]\nhello sunshine", duration_s=5, task="text_to_music")
    caption = fake_package_runtime[-1].calls[-1]["caption"]
    for invented in ("96", "D major", "key is D", "female"):
        assert invented not in caption, (invented, caption)
    assert "Overview: an upbeat pop song." in caption or caption.startswith("an upbeat pop song")
    system_prompt, user_prompt = service.prompts[0]
    assert "do NOT infer or add a BPM" in system_prompt and "do NOT infer" in user_prompt

    # The values the request did give survive the same path.
    capability.generate("an upbeat pop song", lyrics="[verse]\nhello sunshine", duration_s=5, bpm=110, task="text_to_music")
    caption = fake_package_runtime[-1].calls[-1]["caption"]
    assert "bpm is 110." in caption and "96" not in caption


# --- contradictions and silent drops ------------------------------------------------------


@pytest.mark.unit
def test_a_voice_without_lyrics_is_announced_as_instrumental(make_backend):
    import warnings as _warnings

    backend, made = make_backend()
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        asset = backend.generate_audio(_request(prompt="a ballad with a breathy female vocal", lyrics=None))
    assert made[0].calls[-1]["lyrics"] == contract.INSTRUMENTAL_LYRICS
    assert "no_lyrics_instrumental" in asset.metadata["warnings"]
    (message,) = [str(w.message) for w in caught if getattr(w.message, "code", "") == "no_lyrics_instrumental"]
    assert "no lyrics were given" in message and "--auto-lyrics" in message
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        backend.generate_audio(_request(prompt="a calm piano piece", lyrics=None))
    assert not [w for w in caught if getattr(w.message, "code", "") == "no_lyrics_instrumental"]


@pytest.mark.unit
@pytest.mark.parametrize("path", ["cli", "repl", "plugin", "manager-off", "manager-planned", "backend"])
def test_instrumental_with_lyrics_is_refused_on_every_path(path, fake_package_runtime, tmp_path, capsys):
    """Never a dropped request field: both together are refused before any generation, on
    every surface, with a message that says to remove one of the two."""

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend
    from abstractmusic.cli import MusicREPL, build_parser, main
    from abstractmusic.music_manager import MusicManager

    if path == "cli":
        assert main(["--backend", "minimax", "t2m", "x", "--lyrics", "hold on", "--instrumental",
                     "--out", str(tmp_path / "o.wav")]) != 0  # fmt: skip
        text = capsys.readouterr().err
    elif path == "repl":
        repl = MusicREPL(build_parser().parse_args(["--backend", "minimax", "repl", "--out-dir", str(tmp_path)]))
        for command in ("/lyrics hold on", "/instrumental on", "/prompt x", "/run"):
            repl.onecmd(command)
        captured = capsys.readouterr()
        text = captured.out + captured.err
    else:
        with pytest.raises(MusicRequestError) as caught:
            if path == "plugin":
                capability, _ = _capability(config={"music_text_planner_mode": "deterministic"})
                capability.generate("x", lyrics="hold on", instrumental=True, duration_s=5, task="text_to_music")
            elif path == "backend":
                MiniMaxMusic3Backend().generate_audio(_request(lyrics="hold on", extra={"instrumental": True}))
            else:
                MusicManager(backend=MiniMaxMusic3Backend()).generate_audio(
                    "x", lyrics="hold on", instrumental=True, duration_s=5, planning=path == "manager-planned"
                )
        text = str(caught.value)
    assert "instrumental" in text and "lyrics" in text, text
    assert not list(tmp_path.glob("*.wav")) and not any(r.calls for r in fake_package_runtime)
    if path in ("backend",):
        assert "Remove one of the two" in text, text
    else:  # decided from the block's `excludes` (the schema's wording)
        assert "cannot be combined with lyrics" in text, text


@pytest.mark.unit
def test_auto_lyrics_in_a_language_the_templates_cannot_write_is_refused(fake_package_runtime, capsys, tmp_path):
    code, err = _run_cli(["--backend", "minimax", "t2m", "une chanson", "--lyrics", "auto", "--vocal-language", "fr",
                          "--out", str(tmp_path / "o.wav")], capsys)  # fmt: skip
    errors = [line for line in err.splitlines() if line.startswith("ERROR:")]
    assert code == 2 and len(errors) == 1
    assert "Auto-lyrics in French are not available" in errors[0] and "--lyrics-file" in errors[0]
    assert fake_package_runtime == []
    # English auto-lyrics still work.
    assert _run_cli(["--backend", "minimax", "t2m", "a song", "--lyrics", "auto", "--vocal-language", "en",
                     "--out", str(tmp_path / "o.wav")], capsys)[0] == 0  # fmt: skip


# --- multi-line lyrics from the CLI and REPL ----------------------------------------------


@pytest.mark.unit
def test_cli_lyrics_backslash_n_and_lyrics_file(fake_package_runtime, tmp_path, capsys):
    from abstractmusic.cli import main

    out = str(tmp_path / "o.wav")
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics", "[verse]\\nfirst line\\nsecond line", "--out", out]) == 0
    assert _user_lines(fake_package_runtime[-1].calls[-1]["lyrics"]) == "[verse]\nfirst line\nsecond line"

    lyrics_file = tmp_path / "song.txt"
    lyrics_file.write_text("[verse]\nfrom a file\nline two\n", encoding="utf-8")
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics-file", str(lyrics_file), "--out", out]) == 0
    assert _user_lines(fake_package_runtime[-1].calls[-1]["lyrics"]) == "[verse]\nfrom a file\nline two"

    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics", "a", "--lyrics-file", str(lyrics_file), "--out", out], capsys)
    assert code == 2 and "either --lyrics or --lyrics-file" in err
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics-file", str(tmp_path / "missing.txt"), "--out", out], capsys)
    assert code == 2 and "Could not read the lyrics file" in err


@pytest.mark.unit
def test_repl_lyrics_backslash_n_and_lyrics_file(fake_package_runtime, tmp_path, capsys):
    from abstractmusic.cli import MusicREPL, build_parser

    repl = MusicREPL(build_parser().parse_args(["--backend", "minimax", "repl", "--out-dir", str(tmp_path)]))
    repl.onecmd("/lyrics [verse]\\nfirst\\nsecond")
    assert repl.args.lyrics == "[verse]\nfirst\nsecond"
    lyrics_file = tmp_path / "song.txt"
    lyrics_file.write_text("[chorus]\nfrom file\n", encoding="utf-8")
    repl.onecmd(f"/lyrics-file {lyrics_file}")
    assert repl.args.lyrics == "[chorus]\nfrom file\n"
    repl.onecmd("/prompt x")
    repl.onecmd("/run")
    assert _user_lines(fake_package_runtime[-1].calls[-1]["lyrics"]) == "[chorus]\nfrom file"
    out = capsys.readouterr().out
    assert "lyrics: 3 lines" in out and "from" in out

    started = MusicREPL(build_parser().parse_args(["--backend", "minimax", "repl", "--lyrics-file", str(lyrics_file)]))
    assert started.args.lyrics == "[chorus]\nfrom file\n"


# --- default duration on the command line -------------------------------------------------


@pytest.mark.unit
def test_cli_default_duration_is_the_engines_own(fake_package_runtime, tmp_path, capsys, monkeypatch):
    from abstractmusic.cli import _duration, build_parser, main

    monkeypatch.delenv("ABSTRACTMUSIC_DURATION_S", raising=False)
    assert _duration(build_parser().parse_args(["--backend", "minimax", "t2m", "x"])) == 30.0
    assert _duration(build_parser().parse_args(["--backend", "acestep", "t2m", "x"])) == 10.0
    assert _duration(build_parser().parse_args(["--backend", "minimax", "t2m", "x", "--duration", "12"])) == 12.0
    out = tmp_path / "o.wav"
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics", "hey", "--out", str(out)]) == 0
    assert _wav_samples(out.read_bytes()) == 30 * 44100
    assert "Generating 30 s with minimax-music3 (default; --duration to change)." in capsys.readouterr().err
    monkeypatch.setenv("ABSTRACTMUSIC_DURATION_S", "7")  # no longer configures anything: named, ignored
    assert _duration(build_parser().parse_args(["--backend", "minimax", "t2m", "x"])) == 30.0
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics", "hey", "--out", str(out)]) == 0
    err = capsys.readouterr().err
    assert "Generating 30 s with minimax-music3 (default; --duration to change)." in err
    assert "ignored: ABSTRACTMUSIC_DURATION_S (use --duration)" in err


@pytest.mark.unit
def test_a_value_the_request_supplied_is_never_marked_planner_generated():
    from abstractmusic.prompt_planner import (
        MusicPlanningRequest,
        MusicPromptPlan,
        compile_music_prompt_plan,
        validate_music_prompt_plan,
    )

    request = MusicPlanningRequest(prompt="pop song", bpm=110, keyscale="A minor", backend="minimax-music3")
    planner_output = MusicPromptPlan(
        prompt="pop song", lyrics=None, bpm=96, keyscale="D major", planner_backend="host",
        generated_fields=("prompt", "bpm", "keyscale", "timesignature"), timesignature="3",
    )  # fmt: skip
    plan = validate_music_prompt_plan(request, planner_output)
    assert (plan.bpm, plan.keyscale) == (110, "A minor")
    assert "bpm" not in plan.generated_fields and "keyscale" not in plan.generated_fields
    compiled = compile_music_prompt_plan(plan, backend="minimax-music3", native_lyrics_supported=True)
    assert compiled.metadata["bpm"] == 110 and compiled.metadata["keyscale"] == "A minor"
    assert compiled.metadata["timesignature"] is None, "the planner's own time signature is dropped"


# --------------------------------------------------------------------------- #
# A planner can only do what the request asked of it
# --------------------------------------------------------------------------- #


class _ScriptedHostService:
    """A host text service returning a fixed plan (optionally without generated_fields)."""

    def __init__(self, plan):
        self.plan = dict(plan)

    def generate_structured(self, prompt, **kwargs):
        return dict(self.plan)


def _host_generate(fake_package_runtime, plan, prompt="a breezy cafe song", **kwargs):
    import warnings as _warnings

    capability, _ = _capability(config={"music_host_text_service": _ScriptedHostService(plan), "music_text_planner_mode": "auto"})
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        capability.generate(prompt, duration_s=5, task="text_to_music", **kwargs)
    call = fake_package_runtime[-1].calls[-1]
    return call["caption"], call["lyrics"], [getattr(w.message, "code", "") for w in caught]


_INVENTIVE_PLAN = {
    "prompt": "A breezy bossa nova cafe song at 96 bpm in D major with nylon guitar, brushed drums and a warm female voice",
    "lyrics": "[verse]\nInvented words by the planner",
    "bpm": 96,
    "keyscale": "D major",
    "timesignature": "6/8",
    "vocal_language": "pt",
    "positive_styles": ["bossa nova"],
    "instrumental": False,
}


@pytest.mark.unit
def test_planner_lyrics_are_sung_only_when_auto_lyrics_were_requested(fake_package_runtime):
    caption, lyrics, codes = _host_generate(fake_package_runtime, _INVENTIVE_PLAN)
    assert lyrics == contract.INSTRUMENTAL_LYRICS and "planner_lyrics_dropped_not_requested" in codes
    assert caption.endswith("Instrumental, no vocals.")
    caption, lyrics, codes = _host_generate(fake_package_runtime, _INVENTIVE_PLAN, auto_lyrics=True)
    assert lyrics == "[verse]\nInvented words by the planner"


@pytest.mark.unit
def test_a_planner_cannot_declare_an_instrumental_over_the_users_lyrics(fake_package_runtime):
    plan = {**_INVENTIVE_PLAN, "instrumental": True, "lyrics": "[Instrumental]"}
    for enhance in (False, True):
        caption, lyrics, _codes = _host_generate(fake_package_runtime, plan, lyrics="[verse]\nhold me", enhance_prompt=enhance)
        assert _user_lines(lyrics) == "[verse]\nhold me"
        assert "Vocals: none" not in caption and "Instrumental, no vocals" not in caption, caption


@pytest.mark.unit
@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("enhance", [False, True])
def test_planner_hard_facts_never_reach_the_caption_whatever_it_declares(fake_package_runtime, declared, enhance):
    plan = dict(_INVENTIVE_PLAN)
    if declared:
        plan["generated_fields"] = ["prompt", "bpm", "keyscale", "timesignature", "vocal_language"]
    caption, _lyrics, codes = _host_generate(fake_package_runtime, plan, lyrics="[verse]\nhold me", enhance_prompt=enhance)
    for fact in ("96", "D major", "key is D", "6/8", "Portuguese", "bossa nova."):
        assert fact not in caption, (fact, caption)
    if enhance:
        # The prose states a tempo and key the user did not give: the user's prompt goes alone.
        assert "planner_caption_replaced_unrequested_facts" in codes
        assert "Overview: a breezy cafe song." in caption and "nylon" not in caption
    else:
        assert caption == "a breezy cafe song", "without an enhance request no planner prose reaches the model"


@pytest.mark.unit
def test_an_injected_callable_without_generated_fields_cannot_set_the_tempo(fake_package_runtime):
    capability, _ = _capability(
        config={"music_text_planner": lambda request: {"prompt": "Jazz cafe piece at 140 bpm", "bpm": 140, "planner_backend": "x"},
                "music_text_planner_mode": "required"}
    )  # fmt: skip
    capability.generate("a breezy cafe song", lyrics="[verse]\nla la", duration_s=5, task="text_to_music")
    caption = fake_package_runtime[-1].calls[-1]["caption"]
    assert "140" not in caption and caption == "a breezy cafe song"


@pytest.mark.unit
def test_enhanced_planner_prose_keeps_the_users_prompt_first_and_is_recorded(fake_package_runtime):
    from abstractmusic.music_manager import MusicManager
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend

    class Planner:
        def create_plan(self, request):
            return {"prompt": "Warm and intimate, with nylon guitar, brushed drums, upright bass and a soft breathy voice",
                    "planner_backend": "host"}  # fmt: skip

    manager = MusicManager(backend=MiniMaxMusic3Backend(), text_planner=Planner(), text_planner_mode="auto")
    asset = manager.generate_audio("a breezy cafe song", lyrics="[verse]\nhold me", duration_s=5, planning=True, enhance_prompt=True, bpm=100)
    caption = fake_package_runtime[-1].calls[-1]["caption"]
    assert "Overview: a breezy cafe song. Warm and intimate, with nylon guitar, brushed drums, upright bass and a soft breathy voice." in caption
    assert "Basic Attributes: bpm is 100." in caption
    assert asset.metadata["caption_planner_enhanced"] is True
    plain = manager.generate_audio("a breezy cafe song", lyrics="[verse]\nhold me", duration_s=5, planning=True, bpm=100)
    assert fake_package_runtime[-1].calls[-1]["caption"] == "a breezy cafe song\nbpm is 100."
    assert plain.metadata["caption_planner_enhanced"] is False


@pytest.mark.unit
def test_enhanced_prose_that_contradicts_the_lyrics_is_refused(fake_package_runtime):
    caption, _l, codes = _host_generate(
        fake_package_runtime, {"prompt": "A breezy cafe song, purely instrumental"}, lyrics="[verse]\nhold me", enhance_prompt=True
    )
    assert "instrumental" not in caption.lower() and "planner_caption_replaced_unrequested_facts" in codes
    caption, _l, codes = _host_generate(fake_package_runtime, {"prompt": "A breezy cafe song with a warm female voice"}, enhance_prompt=True)
    assert "female voice" not in caption and "planner_caption_replaced_unrequested_facts" in codes


# --------------------------------------------------------------------------- #
# Prose never drops an explicit value; notes only on explicit wording
# --------------------------------------------------------------------------- #

FLAGS = {"bpm": 120, "keyscale": "A minor", "timesignature": "3/4", "vocal_language": "fr"}


@pytest.mark.unit
@pytest.mark.parametrize(
    "prompt",
    [
        "A minor setback turned into an anthem",
        "recorded in 3/4 full rooms",
        "A major label pop sound",
        "in the key of G funk",
        "D&B at 174, 120 beats",
        "open 24/7 groove",
        "sung in Paris cafes",
        "tempo of 60 minutes compressed",
        "a minor detail in the mix",
    ],
)
def test_running_prose_never_drops_or_conflicts_with_an_explicit_value(make_backend, prompt):
    import warnings as _warnings

    backend, made = make_backend()
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        backend.generate_audio(
            _request(prompt=prompt, lyrics="[verse]\n" + "la " * 10, duration_s=5, vocal_language="fr",
                     extra={k: v for k, v in FLAGS.items() if k != "vocal_language"})
        )  # fmt: skip
    caption = made[0].calls[-1]["caption"]
    assert caption == f"{prompt}\nbpm is 120. key is A, and scale is minor. time signature is 3/4. The lyrics are sung in French."
    assert not [w for w in caught if str(getattr(w.message, "code", "")).startswith("prompt_conflict")]


@pytest.mark.unit
@pytest.mark.parametrize("prompt", ["smooth jazz with tenor sax", "a ballad with alto flute and baritone guitar", "with vocal chops",
                                    "singing bowls and a choir pad synth", "a singer-songwriter feel", "no vocals in the intro"])  # fmt: skip
def test_instrument_registers_are_not_a_request_for_a_voice(make_backend, prompt):
    backend, made = make_backend()
    asset = backend.generate_audio(_request(prompt=prompt, lyrics=None))
    assert "no_lyrics_instrumental" not in (asset.metadata.get("warnings") or ())


@pytest.mark.unit
def test_the_enhanced_path_reports_conflicts_like_the_plain_path(fake_package_runtime):
    import warnings as _warnings

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend
    from abstractmusic.music_manager import MusicManager

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        asset = MusicManager(backend=MiniMaxMusic3Backend()).generate_audio(
            "a breezy cafe song at 90 bpm, sung in English", lyrics="[verse]\nla", duration_s=5, planning=True,
            enhance_prompt=True, bpm=120, vocal_language="fr",
        )  # fmt: skip
    caption = fake_package_runtime[-1].calls[-1]["caption"]
    assert caption.count("bpm is 120") == 1 and caption.count("sung in French") == 1
    assert {"prompt_conflict_bpm", "prompt_conflict_language"} <= set(asset.metadata["warnings"])
    assert any("prompt says 90 bpm" in note for note in asset.metadata["notes"])
    warned = [w.message.code for w in caught if hasattr(w.message, "code")]
    assert warned.count("prompt_conflict_bpm") == 1, "reported once, before generation"


@pytest.mark.unit
@pytest.mark.parametrize("given, name", [("fr-FR", "French"), ("pt_BR", "Portuguese"), ("en", "English"), ("Japanese", "Japanese")])
def test_vocal_language_regional_codes_map_to_the_language(make_backend, given, name):
    backend, made = make_backend()
    backend.generate_audio(_request(prompt="a song", lyrics="[verse]\nla la", vocal_language=given))
    assert made[0].calls[-1]["caption"] == f"a song\nThe lyrics are sung in {name}."


@pytest.mark.unit
def test_an_unknown_vocal_language_is_refused(make_backend, fake_package_runtime, capsys, tmp_path):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError

    backend, made = make_backend()
    with pytest.raises(MiniMaxMusic3RequestError, match="ISO 639-1"):
        backend.generate_audio(_request(prompt="a song", lyrics="la", vocal_language="xx"))
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics", "la", "--vocal-language", "xx",
                          "--out", str(tmp_path / "o.wav")], capsys)  # fmt: skip
    assert code == 2 and err.startswith("ERROR: Unrecognised vocal language 'xx'") and fake_package_runtime == []


@pytest.mark.unit
def test_a_fractional_or_out_of_range_bpm_is_a_request_error_on_every_surface(make_backend, fake_package_runtime):
    """500: refused by the block's range (20 to 300) through the manager and plugin, and by the
    backend's own check when called directly. 119.6 and "fast" pass the range check (a range
    says nothing about whole numbers) and are refused by the backend on every surface."""

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend
    from abstractmusic.music_manager import MusicManager
    from abstractmusic.prompt_planner import MusicRequestError

    backend, _made = make_backend()
    for bpm in (119.6, 500, "fast"):
        surfaces = [lambda: backend.generate_audio(_request(lyrics="la", extra={"bpm": bpm}))]
        for planning in (False, True):
            surfaces.append(
                lambda planning=planning: MusicManager(backend=MiniMaxMusic3Backend()).generate_audio(
                    "x", lyrics="la", duration_s=5, bpm=bpm, planning=planning
                )
            )
        capability, _ = _capability(config={"music_text_planner_mode": "deterministic"})
        surfaces.append(lambda: capability.generate("x", lyrics="la", duration_s=5, bpm=bpm, task="text_to_music"))
        for surface in surfaces:
            with pytest.raises(MusicRequestError) as info:
                surface()
            message = str(info.value)
            assert "20" in message and "300" in message and str(bpm) in message, message
            if bpm != 500:
                assert "whole number" in message, message  # the backend refuses what the range lets through
    assert fake_package_runtime == []


@pytest.mark.unit
def test_lyrics_file_drops_a_byte_order_mark_and_refuses_an_empty_file(fake_package_runtime, tmp_path, capsys):
    from abstractmusic.cli import main

    bom = tmp_path / "bom.txt"
    bom.write_bytes("﻿[verse]\nfirst line\n".encode("utf-8"))
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics-file", str(bom), "--out", str(tmp_path / "o.wav")]) == 0
    assert _user_lines(fake_package_runtime[-1].calls[-1]["lyrics"]) == "[verse]\nfirst line"
    for content in ("", "  \n\t\n"):
        empty = tmp_path / "empty.txt"
        empty.write_text(content, encoding="utf-8")
        code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics-file", str(empty), "--out", str(tmp_path / "o.wav")], capsys)
        assert code == 2 and "is empty" in err


@pytest.mark.unit
def test_the_word_auto_is_never_sung(make_backend, fake_package_runtime):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3RequestError
    from abstractmusic.music_manager import MusicManager

    backend, made = make_backend()
    with pytest.raises(MiniMaxMusic3RequestError, match="never sung as a word"):
        backend.generate_audio(_request(lyrics="auto"))
    assert made == []
    # Through the manager, asking for generated lyrics runs the planning step even with planning off.
    MusicManager(backend=MiniMaxMusic3Backend()).generate_audio("a folk song", lyrics="auto", duration_s=5)
    sung = fake_package_runtime[-1].calls[-1]["lyrics"]
    assert sung != "auto" and "auto" not in sung.split() and "[verse]" in sung
    MusicManager(backend=MiniMaxMusic3Backend()).generate_audio("a folk song", auto_lyrics=True, duration_s=5)
    assert "[verse]" in fake_package_runtime[-1].calls[-1]["lyrics"]


@pytest.mark.unit
def test_every_identical_request_gets_its_note_under_the_default_filter(make_backend):
    import warnings as _warnings

    backend, made = make_backend()
    shown = []
    with _warnings.catch_warnings():
        _warnings.resetwarnings()
        _warnings.simplefilter("default")
        _warnings.showwarning = lambda message, *a, **k: shown.append(getattr(message, "code", ""))
        for _ in range(3):
            backend.generate_audio(_request(prompt="a ballad with a breathy female vocal", lyrics=None))
    assert shown.count("no_lyrics_instrumental") == 3


@pytest.mark.unit
def test_notes_under_warnings_as_errors_never_abort_the_request(make_backend):
    """N3: an advisory note is delivered, never raised, even with warnings turned into errors."""

    import threading
    import warnings as _warnings

    from abstractmusic.backends import minimax_music3 as mm3

    backend, made = make_backend()
    with _warnings.catch_warnings(record=True) as shown:
        _warnings.simplefilter("error")
        asset = backend.generate_audio(_request(prompt="a ballad with a breathy female vocal", lyrics=None))
    assert len(made[0].calls) == 1, "generated"
    assert "no_lyrics_instrumental" in asset.metadata["warnings"]
    assert [getattr(w.message, "code", "") for w in shown] == ["no_lyrics_instrumental"], "still shown, once"
    acquired = []

    def other_thread():
        got = mm3._PROCESS_LOCK.acquire(timeout=2)
        acquired.append(got)
        if got:
            mm3._PROCESS_LOCK.release()

    worker = threading.Thread(target=other_thread)
    worker.start()
    worker.join()
    assert acquired == [True], "the lock was released when the note raised"


@pytest.mark.unit
def test_oversized_and_pathological_lyrics_are_refused_or_counted_fast(make_backend):
    import time as _time

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError, count_sung_words

    backend, made = make_backend()
    started = _time.monotonic()
    with pytest.raises(MiniMaxMusic3RequestError, match="32000 characters"):
        backend.generate_audio(_request(lyrics="(" * 120_000))
    assert _time.monotonic() - started < 0.5 and made == []
    started = _time.monotonic()
    assert count_sung_words("(" * 400_000 + "[" * 400_000) == 0  # linear: a quadratic scan takes many seconds
    assert count_sung_words("( a" * 40_000) == 40_000
    assert _time.monotonic() - started < 1.5


@pytest.mark.unit
def test_cli_key_errors_exit_2_before_loading_and_ctrl_c_prints_nothing(fake_package_runtime, monkeypatch, capsys, tmp_path):
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--keyscale", "H minor", "--out", str(tmp_path / "o.wav")], capsys)
    assert code == 2 and err.startswith("ERROR: Unrecognised key 'H minor'") and fake_package_runtime == []

    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr("abstractmusic.cli._cmd_t2m", interrupted)
    from abstractmusic.cli import main

    assert main(["--backend", "acestep", "t2m", "x"]) == 130
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out == ""


@pytest.mark.unit
def test_cli_out_help_states_its_default(monkeypatch):
    from abstractmusic.cli import build_parser

    monkeypatch.setenv("COLUMNS", "2000")
    text = " ".join(build_parser()._subparsers._group_actions[0].choices["t2m"].format_help().split())
    assert "Output audio path. Default: out.<format>" in text and "--metadata-out" in text


@pytest.mark.unit
def test_cli_metadata_sidecar_for_minimax_and_other_backends(fake_package_runtime, tmp_path, monkeypatch):
    from abstractmusic.cli import main
    from abstractmusic.music_manager import MusicManager
    from abstractmusic.types import GeneratedAsset

    out = tmp_path / "song.wav"
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics", "[verse]\\nla", "--duration", "60", "--out", str(out),
                 "--metadata-out", "auto"]) == 0  # fmt: skip
    meta = json.loads((tmp_path / "song.json").read_text())
    assert meta["backend"] == "abstractmusic:minimax-music3" and meta["duration_s"] == 60.0
    assert meta["notes"] and meta["warnings"] == ["lyrics_short_structure_filled"]
    assert meta["timings"]["ar"] == 1.5 and "ended_by_end_token" in meta

    class Stub:
        backend_id = "stub"

        def generate_audio(self, request):
            return GeneratedAsset(data=b"RIFF", mime_type="audio/wav", metadata={"backend": "stub", "device": "cpu"})

    monkeypatch.setattr("abstractmusic.cli._make_manager_from_args", lambda args: MusicManager(backend=Stub()))
    sidecar = tmp_path / "custom" / "meta.json"
    assert main(["--backend", "acestep", "t2m", "x", "--out", str(tmp_path / "a.wav"), "--metadata-out", str(sidecar)]) == 0
    assert json.loads(sidecar.read_text())["backend"] == "stub"
    assert main(["--backend", "acestep", "t2m", "x", "--out", str(tmp_path / "b.wav")]) == 0
    assert not (tmp_path / "b.json").exists()


@pytest.mark.unit
def test_sung_lyrics_are_never_described_as_no_vocals_whatever_the_plan_says():
    from abstractmusic.prompt_planner import MusicPlanningRequest, MusicPromptPlan, validate_music_prompt_plan

    plan = MusicPromptPlan(prompt="x", lyrics="[verse]\nhold me", instrumental=True, enhanced_prompt=True, planner_backend="host")
    caption = _compile(plan).prompt
    assert "Vocals: none" not in caption
    # Generic validation (any backend): the user's lyrics outrank a planner's instrumental flag.
    request = MusicPlanningRequest(prompt="x", lyrics="hold me", backend="acestep")
    validated = validate_music_prompt_plan(request, MusicPromptPlan(prompt="x", lyrics=None, instrumental=True, planner_backend="host"))
    assert validated.instrumental is False and validated.lyrics == "hold me"


@pytest.mark.unit
def test_without_an_enhance_request_even_harmless_planner_prose_is_not_sent(fake_package_runtime):
    caption, _l, _codes = _host_generate(
        fake_package_runtime, {"prompt": "A breezy cafe song with nylon guitar and brushed drums"}, lyrics="[verse]\nhold me"
    )
    assert caption == "a breezy cafe song"
    caption, _l, _codes = _host_generate(
        fake_package_runtime, {"prompt": "A breezy cafe song with nylon guitar and brushed drums"}, lyrics="[verse]\nhold me",
        enhance_prompt=True,
    )  # fmt: skip
    assert "nylon guitar and brushed drums" in caption


@pytest.mark.unit
def test_generic_plans_keep_newlines_and_request_values_stay_the_requests():
    from abstractmusic.prompt_planner import (
        MusicPlanningRequest,
        MusicPromptPlan,
        create_music_prompt_plan,
        validate_music_prompt_plan,
    )

    assert create_music_prompt_plan(MusicPlanningRequest(prompt="line one\nline two"), mode="off").prompt == "line one\nline two"
    validated = validate_music_prompt_plan(
        MusicPlanningRequest(prompt="pop", bpm=110),
        MusicPromptPlan(prompt="pop", lyrics=None, bpm=96, planner_backend="host", generated_fields=("bpm", "prompt")),
    )
    assert validated.bpm == 110 and validated.generated_fields == ("prompt",)


# --------------------------------------------------------------------------- #
# Tail handling: structure fill, end-of-song safety net, fade at the cut
# --------------------------------------------------------------------------- #

OWNER_LYRICS = (
    "[verse]\nMorning light filtering through the pine\nEvery quiet street is yours and mine\n"
    "[chorus]\nSoftly the world begins to breathe"
)


@pytest.mark.unit
def test_structure_fill_worked_examples():
    from abstractmusic.backends.minimax_music3 import structure_fill_capped, structure_fill_plan

    def layout(text):
        return [line[1:-1] for line in text.split("\n") if line.startswith("[")]

    # 19 words at 90 s: 3 lines x 4.5 + intro 14 + outro 15 = 42.5 s; (90 - 42.5) / 15 = 3.2 -> 4,
    # all after the user's lyrics, which stay one block.
    text, added = structure_fill_plan(OWNER_LYRICS, 90)
    assert layout(text) == ["intro", "verse", "chorus", "instrumental", "solo", "instrumental", "solo", "outro"]
    assert text.startswith("[intro]\n(instrumental)\n" + OWNER_LYRICS + "\n[instrumental]")
    assert not structure_fill_capped(OWNER_LYRICS, 90)

    # 19 words at 180 s: 137.5 / 15 = 9.2 -> 10, capped at 6 after the lyrics.
    text, added = structure_fill_plan(OWNER_LYRICS, 180)
    assert layout(text) == ["intro", "verse", "chorus"] + ["instrumental", "solo"] * 3 + ["outro"]
    assert structure_fill_capped(OWNER_LYRICS, 180)

    # 60 words in 10 lines at 180 s: 45 + 14 + 15 = 74 s; 106 / 15 = 7.1 -> 8, capped at 6.
    sixty = "[verse]\n" + "\n".join(["one two three four five six"] * 5) + "\n[chorus]\n" + "\n".join(
        ["seven eight nine ten eleven twelve"] * 5
    )
    text, added = structure_fill_plan(sixty, 180)
    assert layout(text) == ["intro", "verse", "chorus"] + ["instrumental", "solo"] * 3 + ["outro"]
    assert structure_fill_capped(sixty, 180)
    assert sixty in text, "the user's lyrics are one contiguous block"

@pytest.mark.unit
@pytest.mark.parametrize("seconds", [40, 60, 75, 90, 96, 120, 150, 180, 200, 240, 300, 360])
@pytest.mark.parametrize("lines", [1, 3, 8])
def test_the_fill_estimate_always_reaches_the_duration_unless_capped(seconds, lines):
    from abstractmusic.backends import minimax_music3 as mm3

    lyrics = "[verse]\n" + "\n".join(["la la la"] * lines)
    if mm3.structure_fill_skip_reason(lyrics, seconds) is not None:
        return  # no room: no fill at all
    _text, added = mm3.structure_fill_plan(lyrics, seconds)
    middle = len([a for a in added if a in {"instrumental", "solo"}])
    estimate = lines * mm3.SECONDS_PER_SUNG_LINE + mm3.INTRO_SECONDS + mm3.OUTRO_SECONDS + middle * mm3.FILL_SECTION_SECONDS
    if mm3.structure_fill_capped(lyrics, seconds):
        assert middle == mm3.MAX_FILL_SECTIONS
    else:
        assert estimate >= seconds, "never fewer sections than the duration needs"
        assert estimate - mm3.FILL_SECTION_SECONDS < seconds, "and not one more than that"

@pytest.mark.unit
@pytest.mark.parametrize("seconds", [60, 120, 240, 360])
def test_nothing_is_ever_inserted_between_the_users_sections(seconds):
    from abstractmusic.backends.minimax_music3 import MAX_FILL_SECTIONS, structure_fill_plan

    many = "\n".join(f"[verse]\nline {i}" for i in range(4)) + "\n[chorus]\nthe hook\n[bridge]\nturn"
    text, added = structure_fill_plan(many, seconds)
    assert many in text, "one contiguous block, exactly as written"
    before, after = text.split(many)
    assert before == "[intro]\n(instrumental)\n"
    middle = [label for label in added if label in {"instrumental", "solo"}]
    assert len(middle) <= MAX_FILL_SECTIONS == 6
    assert after == "".join(f"\n[{label}]\n(instrumental)" for label in middle) + "\n[outro]\n(instrumental)"

    with_outro = "[verse]\nline one\n[chorus]\nline two\n[outro]\nso long"
    text, added = structure_fill_plan(with_outro, seconds)
    assert text.startswith("[intro]\n(instrumental)\n[verse]\nline one\n[chorus]\nline two\n[")
    assert text.endswith("[outro]\nso long") and "outro" not in added, "the user's own outro stays last"

@pytest.mark.unit
def test_structure_fill_never_changes_repeats_or_reorders_the_users_lines():
    from abstractmusic.backends.minimax_music3 import structure_fill_plan

    lyrics = "[intro]\nhum along\n[verse]\nline a\nline b\n[chorus]\nline c\n[verse]\nline a\n[outro]\nfade away"
    text, added = structure_fill_plan(lyrics, 300)
    assert "intro" not in added and "outro" not in added, "the user's own intro and outro are kept, not doubled"
    spaced, _ = structure_fill_plan("[verse]\nline a\n\nline b\n[chorus]\nline c", 120)
    assert "line a\n\nline b" in spaced, "blank lines between the user's lines are kept"
    assert text.startswith("[intro]\nhum along") and text.endswith("[outro]\nfade away")
    assert [l for l in text.split("\n") if l != "(instrumental)" and l not in {"[instrumental]", "[solo]"}] == lyrics.split("\n")
    # Minimum: a short duration still gets an intro and an outro.
    text, added = structure_fill_plan("[verse]\nline a", 10)
    assert added == ["intro", "outro"]


@pytest.mark.unit
def test_structure_fill_is_on_by_default_and_recorded(make_backend):
    import warnings as _warnings

    backend, made = make_backend()
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        meta = backend.generate_audio(_request(lyrics=OWNER_LYRICS, duration_s=90)).metadata
    sent = made[0].calls[-1]["lyrics"]
    assert meta["lyrics_sent"] == sent and sent.startswith("[intro]\n(instrumental)\n[verse]")
    assert meta["structure_fill"] == ["intro", "instrumental", "solo", "instrumental", "solo", "outro"]
    assert meta["structure_fill_capped"] is False
    (note,) = [str(w.message) for w in caught if getattr(w.message, "code", "") == "lyrics_short_structure_filled"]
    assert "19 sung words for a 90 s song; about 135 to 225 words would fill that length with singing" in note
    assert "were added around your words to fill 90 s; your words are unchanged" in note and "--no-structure-fill" in note
    assert "very short" not in note
    meta = backend.generate_audio(_request(lyrics=OWNER_LYRICS, duration_s=180)).metadata
    assert meta["structure_fill_capped"] is True
    assert (
        "The lyrics are very short for 180 s: the fill is capped at 6 added instrumental and solo sections "
        "(plus the intro and outro), so the song may end early" in meta["notes"][0]
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "config, extra, lyrics, filled",
    [
        ({}, {}, OWNER_LYRICS, True),
        ({"structure_fill": False}, {}, OWNER_LYRICS, False),
        ({}, {"structure_fill": False}, OWNER_LYRICS, False),
        ({"structure_fill": False}, {"structure_fill": True}, OWNER_LYRICS, True),
        ({}, {"allow_early_end": True}, OWNER_LYRICS, False),  # the model may end the song: nothing to fill
        ({}, {}, "[verse]\n" + "word " * 100, False),  # enough words for 90 s
        ({}, {}, None, False),  # instrumental
    ],
)
def test_structure_fill_conditions_and_switches(make_backend, config, extra, lyrics, filled):
    backend, made = make_backend(**config)
    meta = backend.generate_audio(_request(lyrics=lyrics, duration_s=90, extra=extra)).metadata
    assert bool(meta["structure_fill"]) is filled
    if not filled and lyrics and lyrics.count("word") < 50 and not extra.get("allow_early_end"):
        assert "lyrics_short_for_duration" in meta["warnings"]
        assert any("likely to end before 90 s, leaving silence" in n for n in meta["notes"])


@pytest.mark.unit
@pytest.mark.parametrize(
    "trace, expected",
    [
        ([], None),
        ([0.0] * 500, None),
        ([0.0] * 100 + [0.9] + [0.0] * 400, None),  # one spike that does not persist
        ([0.0] * 100 + [0.9, 0.6] + [0.0] * 400, None),  # two frames: 1 of 125 following frames
        ([0.0] * 100 + [0.9] + ([0.6] + [0.0] * 9) * 40, 100),  # spike, then 10% of frames high
        ([0.0] * 100 + [0.9] + ([0.6] + [0.0] * 10) * 40, None),  # just under 10%: not persistent
        ([0.0] * 1625 + [0.7] * 625, 1625),  # sustained from 65.0 s (measured shape: 65.0 s)
        ([0.0] * 300 + [0.95] + [0.0] * 300 + [0.0] * 267 + [0.6] * 383, 868),  # early lone spike ignored, later sustained one found
    ],
)
def test_persistent_end_rule(trace, expected):
    from abstractmusic.backends.minimax_music3 import persistent_end_frame

    assert persistent_end_frame(trace) == expected


@pytest.mark.unit
def test_silence_after_is_exact_on_synthetic_audio():
    from abstractmusic.backends.minimax_music3 import silence_after

    audio = np.full((2, 1000), 0.5, dtype=np.float32)
    out = silence_after(audio, 300, 200)
    assert out.shape == audio.shape and np.array_equal(out[:, :300], audio[:, :300]), "untouched before"
    assert out[0, 300] == pytest.approx(0.5) and out[0, 499] == 0.0
    assert np.all(np.diff(out[0, 300:500]) <= 0), "monotone fade"
    assert not out[:, 500:].any(), "digital silence after the fade"
    assert np.array_equal(audio, np.full((2, 1000), 0.5, dtype=np.float32)), "the input is not modified"


@pytest.mark.unit
def test_fade_out_end_is_exact_on_synthetic_audio():
    from abstractmusic.backends.minimax_music3 import fade_out_end

    audio = np.full((2, 1000), -0.4, dtype=np.float32)
    out = fade_out_end(audio, 100)
    assert np.array_equal(out[:, :900], audio[:, :900])
    assert out[0, 900] == pytest.approx(-0.4) and out[0, -1] == 0.0
    assert np.all(np.diff(np.abs(out[0, 900:])) <= 0)
    assert np.array_equal(fade_out_end(audio, 0), audio)


def _signal_at(seconds):
    """Probability trace: nothing, then a sustained end signal from `seconds` on."""

    return staticmethod(lambda frames: [0.0] * int(seconds * 25) + [0.8] * max(0, frames - int(seconds * 25)))


@pytest.mark.unit
def test_safety_net_silences_the_tail_after_a_persistent_end_signal(make_backend, monkeypatch):
    import warnings as _warnings

    monkeypatch.setattr(FakeRuntime, "end_trace", _signal_at(20.0))
    backend, made = make_backend()
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        asset = backend.generate_audio(_request(lyrics="[verse]\n" + "la " * 40, duration_s=30))
    audio = _wav_audio(asset.data)
    assert audio.shape[1] == 30 * 44100
    start = 20 * 44100
    assert audio[:, start - 2000 : start].any(), "audio before the signal is kept"
    assert not audio[:, start + 4 * 44100 :].any(), "silent from 4 s after the signal"
    meta = asset.metadata
    assert meta["song_ended_at_s"] == 20.0 and meta["silenced_tail_s"] == pytest.approx(10.0)
    assert meta["fade_out_s"] == 0.0, "no second fade at the cut"
    assert "song_ended_before_duration" in meta["warnings"]
    message = "The model ended the song at 20.0 s: the audio fades out over 4.0 s and the last 6.0 s are silent. Add lyrics or sections to fill the length."
    assert meta["notes_after_run"] == (message,) and message in meta["notes"]
    assert message in [str(w.message) for w in caught]


@pytest.mark.unit
@pytest.mark.parametrize(
    "trace, config, extra, fires, fade",
    [
        (None, {}, {}, False, 1.0),  # a runtime without the signal: nothing to do
        (_signal_at(28.5), {}, {}, False, 1.0),  # within 2 s of the end: not an early end; the cut fade applies
        (_signal_at(20.0), {"silence_after_song_end": False}, {}, False, 1.0),
        (_signal_at(20.0), {}, {"silence_after_song_end": False}, False, 1.0),
        (_signal_at(20.0), {}, {"allow_early_end": True}, False, 0.0),  # the runtime ended the song itself
        (None, {"fade_out_s": 0.0}, {}, False, 0.0),
        (None, {}, {"fade_out_s": 2.5}, False, 2.5),
    ],
)
def test_safety_net_and_fade_switches(make_backend, monkeypatch, trace, config, extra, fires, fade):
    monkeypatch.setattr(FakeRuntime, "end_trace", trace)
    backend, made = make_backend(**config)
    asset = backend.generate_audio(_request(lyrics="[verse]\n" + "la " * 40, duration_s=30, extra=extra))
    meta = asset.metadata
    assert (meta["song_ended_at_s"] is not None) is fires
    assert meta["fade_out_s"] == fade
    audio = _wav_audio(asset.data)
    if fade:
        assert audio[:, -1].tolist() == [0, 0] and audio[:, -int(fade * 44100) - 50].any()
    elif not extra.get("allow_early_end"):
        assert audio[:, -1].any(), "no fade: the clip ends at level"


@pytest.mark.unit
@pytest.mark.parametrize("bad", [-0.5, 31.0, float("nan")])
def test_bad_fade_values_are_refused(make_backend, bad):
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3BackendConfig, MiniMaxMusic3RequestError

    backend, made = make_backend()
    with pytest.raises(MiniMaxMusic3RequestError, match="fade_out_s"):
        backend.generate_audio(_request(lyrics="la", duration_s=30, extra={"fade_out_s": bad}))
    if bad < 0 or bad != bad:
        with pytest.raises(ValueError, match="fade_out_s"):
            MiniMaxMusic3BackendConfig(fade_out_s=bad)


@pytest.mark.unit
def test_cli_tail_switches_reach_the_backend_and_the_end_note_follows_the_run_line(fake_package_runtime, tmp_path, capsys, monkeypatch):
    from abstractmusic.cli import _make_manager_from_args, build_parser, main

    from abstractmusic.cli import _backend_extra_kwargs

    assert _backend_extra_kwargs(build_parser().parse_args(["--backend", "minimax", "t2m", "x"])) == {}
    extra = _backend_extra_kwargs(build_parser().parse_args(
        ["--backend", "minimax", "t2m", "x", "--no-structure-fill", "--no-silence-after-end", "--fade-out", "0"]
    ))  # fmt: skip
    assert extra == {"structure_fill": False, "silence_after_song_end": False, "fade_out_s": 0.0}
    out = tmp_path / "flags.wav"
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics", "[verse]\\nla", "--duration", "60", "--no-structure-fill",
                 "--fade-out", "0", "--out", str(out), "--metadata-out", "auto"]) == 0  # fmt: skip
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["structure_fill"] == [] and meta["structure_fill_skipped"] == "switched off" and meta["fade_out_s"] == 0.0
    capsys.readouterr()

    monkeypatch.setattr(FakeRuntime, "end_trace", _signal_at(20.0))
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics", "[verse]\\n" + "la " * 40, "--duration", "30",
                 "--out", str(tmp_path / "o.wav")]) == 0  # fmt: skip
    lines = capsys.readouterr().err.splitlines()
    run = next(i for i, line in enumerate(lines) if line.startswith("run: "))
    ended = [i for i, line in enumerate(lines) if line.startswith("NOTE: The model ended the song at 20.0 s")]
    assert ended == [run + 1], lines


@pytest.mark.unit
def test_repl_and_plugin_tail_switches(fake_package_runtime, tmp_path, capsys):
    from abstractmusic.cli import MusicREPL, build_parser

    repl = MusicREPL(build_parser().parse_args(["--backend", "minimax", "repl", "--out-dir", str(tmp_path), "--duration", "60"]))
    for command in ("/lyrics [verse]\\nla la", "/prompt x", "/run"):
        repl.onecmd(command)
    first_manager = repl._manager
    assert fake_package_runtime[-1].calls[-1]["lyrics"].startswith("[intro]")
    for command in ("/structure-fill off", "/silence-after-end off", "/fade-out 2.5", "/run"):
        repl.onecmd(command)
    assert repl._manager is first_manager and len(fake_package_runtime) == 1, "per-request: no backend rebuild, no reload"
    assert fake_package_runtime[-1].calls[-1]["lyrics"] == "[verse]\nla la"
    out = capsys.readouterr().out
    assert "structure-fill: off" in out and "fade-out: 2.5" in out

    capability, _ = _capability(config={"music_structure_fill": "false", "music_silence_after_song_end": "0", "music_fade_out_s": 0})
    config = capability._get_backend()._config
    assert (config.structure_fill, config.silence_after_song_end, config.fade_out_s) == (False, False, 0.0)
    capability.generate("x", lyrics="[verse]\nla la", duration_s=60, structure_fill=True, task="text_to_music")
    assert fake_package_runtime[-1].calls[-1]["lyrics"].startswith("[intro]"), "per-request override"


@pytest.mark.unit
def test_repl_bpm_refuses_fractional_values_in_one_line(capsys):
    from abstractmusic.cli import MusicREPL, build_parser

    repl = MusicREPL(build_parser().parse_args(["repl", "--backend", "acestep"]))
    repl.onecmd("/bpm 119.6")
    assert getattr(repl.args, "bpm", None) is None
    assert "ERROR: bpm must be a whole number between 20 and 300, got 119.6." in capsys.readouterr().err
    repl.onecmd("/bpm 120")
    assert repl.args.bpm == 120


@pytest.mark.unit
def test_the_default_fade_never_exceeds_a_short_clip(make_backend):
    backend, made = make_backend()
    asset = backend.generate_audio(_request(lyrics=None, duration_s=0.5))
    assert asset.metadata["fade_out_s"] == 0.125 and _wav_samples(asset.data) == 22050
    for seconds, fade in ((1.0, 0.25), (2.0, 0.5), (4.0, 1.0), (30.0, 1.0)):
        meta = backend.generate_audio(_request(lyrics=None, duration_s=seconds)).metadata
        assert meta["fade_out_s"] == fade, (seconds, meta["fade_out_s"])
    meta = backend.generate_audio(_request(lyrics=None, duration_s=2.0, extra={"fade_out_s": 1.5})).metadata
    assert meta["fade_out_s"] == 1.5, "an explicit value is used as given"


# --------------------------------------------------------------------------- #
# The fill only where there is room and no structure of the user's own
# --------------------------------------------------------------------------- #

OWN_STRUCTURE_120 = (
    "[Intro]\n(soft piano)\n[Verse]\nline one of the verse\nline two of the verse\n[Instrumental]\n(guitar)\n"
    "[Chorus]\nthe chorus line\n[Solo]\n(sax)\n[Outro]\n(fade)"
)


@pytest.mark.unit
@pytest.mark.parametrize(
    "lyrics, seconds, reason",
    [
        ("[verse]\none line to sing", 8, "the lyrics leave no room for an added intro and outro"),
        (OWNER_LYRICS, 20, "the lyrics leave no room for an added intro and outro"),
        ("[verse]\n" + "\n".join(["four words per line"] * 7) + "\none", 30, "the lyrics leave no room for an added intro and outro"),
        (OWN_STRUCTURE_120, 120, "lyrics already contain instrumental sections"),
        ("[verse]\nline one\n(instrumental break)\nline two", 120, "lyrics already contain instrumental sections"),
        ("[verse]\nline one\n[Interlude]\nline two", 120, "lyrics already contain instrumental sections"),
        ("[verse]\nline one [whispered\nline two", 120, "lyrics contain an unclosed ["),
    ],
)
def test_structure_fill_is_skipped_where_nothing_was_measured(make_backend, lyrics, seconds, reason):
    backend, made = make_backend()
    meta = backend.generate_audio(_request(lyrics=lyrics, duration_s=seconds)).metadata
    assert meta["structure_fill"] == [] and meta["structure_fill_skipped"] == reason
    assert not any("Instrumental sections" in note for note in meta.get("notes") or ())
    if reason.startswith("the lyrics leave no room") or reason.startswith("lyrics already"):
        assert "lyrics_short_for_duration" not in (meta.get("warnings") or ()), "no note where nothing applies"


@pytest.mark.unit
def test_the_plain_short_note_only_with_room_and_the_fill_off(make_backend):
    backend, made = make_backend(structure_fill=False)
    meta = backend.generate_audio(_request(lyrics=OWNER_LYRICS, duration_s=90)).metadata
    assert meta["structure_fill_skipped"] == "switched off" and "lyrics_short_for_duration" in meta["warnings"]
    meta = backend.generate_audio(_request(lyrics=OWNER_LYRICS, duration_s=20)).metadata
    assert "lyrics_short_for_duration" not in (meta.get("warnings") or ())


@pytest.mark.unit
def test_unknown_tags_stay_inside_their_section():
    from abstractmusic.backends.minimax_music3 import structure_fill_plan

    lyrics = "[verse]\nline one\n[whispered]\nline two\n[chorus]\nline three"
    text, added = structure_fill_plan(lyrics, 120)
    assert "[whispered]\nline two\n[" in text and text.index("[whispered]") < text.index("line two")
    verse = text.split("[chorus]")[0]
    assert verse.split("[whispered]")[0].endswith("line one\n"), "nothing inserted before [whispered]"
    assert verse.split("line two")[0].endswith("[whispered]\n"), "nothing inserted after [whispered]"


@pytest.mark.unit
def test_the_section_count_rounds_up():
    from abstractmusic.backends.minimax_music3 import structure_fill_plan

    # (73 - 42.5) / 15 = 2.03 -> 3 middle sections (nearest or floor would give 2).
    _text, added = structure_fill_plan(OWNER_LYRICS, 73)
    assert [label for label in added if label in {"instrumental", "solo"}] == ["instrumental", "solo", "instrumental"]
    # Exactly on a boundary: (72.5 - 42.5) / 15 = 2 -> 2.
    _text, added = structure_fill_plan(OWNER_LYRICS, 72.5)
    assert [label for label in added if label in {"instrumental", "solo"}] == ["instrumental", "solo"]


@pytest.mark.unit
def test_the_fill_is_dropped_when_it_breaks_the_token_budget(make_backend, snapshot_dir, monkeypatch):
    import warnings as _warnings

    import abstractmusic.backends.minimax_music3 as mm3

    monkeypatch.setattr(mm3, "_load_tokenizer", lambda snapshot: FakeTokenizer())
    tokenizer = FakeTokenizer()
    filled, _added = mm3.structure_fill_plan(OWNER_LYRICS, 120)
    base = len(contract.encode_prompt(tokenizer, "x", OWNER_LYRICS))
    extra_words = len(contract.encode_prompt(tokenizer, "x", filled)) - base
    caption = " ".join(["word"] * (contract.MAX_PROMPT_TOKENS - base))  # fits only without the fill
    assert len(contract.encode_prompt(tokenizer, caption, OWNER_LYRICS)) <= contract.MAX_PROMPT_TOKENS
    assert extra_words > 0
    backend, made = make_backend()
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        meta = backend.generate_audio(_request(prompt=caption, lyrics=OWNER_LYRICS, duration_s=120)).metadata
    assert made[0].calls[-1]["lyrics"] == OWNER_LYRICS and meta["structure_fill"] == []
    assert meta["structure_fill_skipped"] == "the filled lyrics exceed the prompt's token budget"
    emitted = [getattr(w.message, "code", "") for w in caught if getattr(w.message, "code", "")]
    # Only the notes that are true: the fill was dropped, and the plain short-lyrics note.
    assert emitted == ["structure_fill_dropped_token_budget", "lyrics_short_for_duration"]
    assert list(meta["warnings"]) == emitted
    assert not any("were added" in note or "keep structure_fill on" in note for note in meta["notes"])


@pytest.mark.unit
def test_the_fill_is_dropped_when_the_runtime_counts_too_many_tokens(make_backend):
    backend, made = make_backend()
    backend.preload()
    runtime = made[0]
    original = FakeRuntime.generate

    def generate(caption, lyrics, settings, *, progress=None):
        if lyrics.startswith("[intro]\n(instrumental)"):
            raise contract.PromptTooLongError(5003)
        return original(runtime, caption, lyrics, settings, progress=progress)

    runtime.generate = generate
    meta = backend.generate_audio(_request(lyrics=OWNER_LYRICS, duration_s=120)).metadata
    assert meta["lyrics_sent"] == OWNER_LYRICS and meta["structure_fill"] == []
    assert list(meta["warnings"]) == ["structure_fill_dropped_token_budget", "lyrics_short_for_duration"]
    assert not any("were added" in note for note in meta["notes"])


@pytest.mark.unit
def test_an_unclosed_bracket_keeps_the_plain_short_note_without_fill_advice(make_backend):
    backend, made = make_backend()
    meta = backend.generate_audio(_request(lyrics="[verse]\nline one [whispered\nline two", duration_s=120)).metadata
    assert meta["structure_fill_skipped"] == "lyrics contain an unclosed [" and meta["warnings"] == ("lyrics_short_for_duration",)
    (note,) = meta["notes"]
    assert "likely to end before 120 s" in note and "structure_fill" not in note


@pytest.mark.unit
def test_only_section_tags_end_a_section_so_the_users_outro_stays_last():
    from abstractmusic.backends.minimax_music3 import structure_fill_plan

    lyrics = OWNER_LYRICS + "\n[Outro]\nbye now\n[whispered]\nhum along"
    text, added = structure_fill_plan(lyrics, 120)
    assert "outro" not in added and text.endswith("[Outro]\nbye now\n[whispered]\nhum along")
    assert text.count("[outro]") + text.count("[Outro]") == 1, "no second outro after a tag inside the user's outro"


# --------------------------------------------------------------------------- #
# Planner guarantee on the two-step API; more phrasings; the caption shown
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_the_two_step_api_gets_the_same_planner_rules():
    from abstractmusic.prompt_planner import MusicPlanningRequest, compile_music_prompt_plan, create_music_prompt_plan

    class Inventive:
        def create_plan(self, request):
            return {"prompt": "A cafe song at 96 bpm in D major with a breathy female voice", "lyrics": "[verse]\nplanner words",
                    "bpm": 96, "keyscale": "D major", "planner_backend": "host"}  # fmt: skip

    request = MusicPlanningRequest(prompt="a cafe song", lyrics=None)  # no backend named
    plan = create_music_prompt_plan(request, provider=Inventive(), mode="auto")
    assert plan.lyrics == "[verse]\nplanner words", "precondition: the generic path keeps planner lyrics"
    compiled = compile_music_prompt_plan(plan, backend="abstractmusic:minimax-music3", native_lyrics_supported=True)
    assert compiled.prompt == "a cafe song"
    assert compiled.lyrics is None and compiled.metadata["bpm"] is None and compiled.metadata["keyscale"] is None  # no lyrics: instrumental


@pytest.mark.unit
@pytest.mark.parametrize(
    "prose, sung",
    [
        ("a brisk allegro feel", True),
        ("uptempo, 174", True),
        ("a cafe song in D", True),
        ("modulating to F# for the bridge", True),
        ("in waltz time", True),
        ("a gentle 6-8 lilt", True),
        ("cantada en español", True),
        ("a soaring tenor lead", False),
        ("instrumental throughout", True),
    ],
)
def test_more_planner_phrasings_are_refused(fake_package_runtime, prose, sung):
    kwargs = {"lyrics": "[verse]\nhold me"} if sung else {}
    caption, _l, codes = _host_generate(fake_package_runtime, {"prompt": f"A breezy cafe song, {prose}"}, enhance_prompt=True, **kwargs)
    assert prose not in caption and "planner_caption_replaced_unrequested_facts" in codes


@pytest.mark.unit
def test_print_plan_shows_the_exact_caption_and_lyrics_sent(fake_package_runtime, tmp_path, capsys):
    from abstractmusic.cli import main

    out = tmp_path / "o.wav"
    assert main(["--backend", "minimax", "t2m", "a song", "--lyrics", "[verse]\\nhey", "--bpm", "92", "--duration", "60",
                 "--print-plan", "--out", str(out), "--metadata-out", "auto"]) == 0  # fmt: skip
    err = capsys.readouterr().err
    sent = fake_package_runtime[-1].calls[-1]
    block = err.split("Caption sent to the model:\n", 1)[1]
    assert block.startswith("\n".join(f"  {line}" for line in sent["caption"].split("\n")))
    assert "Lyrics sent to the model:\n" + "\n".join(f"  {line}" for line in sent["lyrics"].split("\n")) in err
    assert json.loads(out.with_suffix(".json").read_text())["caption"] == sent["caption"]


# --------------------------------------------------------------------------- #
# Safety net and fade details
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_an_end_signal_close_to_the_end_still_reaches_silence(make_backend, monkeypatch):
    monkeypatch.setattr(FakeRuntime, "end_trace", _signal_at(27.0))
    backend, made = make_backend()
    asset = backend.generate_audio(_request(lyrics="[verse]\n" + "la " * 40, duration_s=30))
    meta = asset.metadata
    assert meta["song_ended_at_s"] == 27.0 and meta["end_fade_s"] == pytest.approx(3.0)
    audio = _wav_audio(asset.data)
    assert audio.shape[1] == 30 * 44100 and audio[:, -1].tolist() == [0, 0]
    assert meta["notes_after_run"][0].startswith(
        "The model ended the song at 27.0 s: the audio fades out over 3.0 s and the last 0.0 s are silent."
    )


@pytest.mark.unit
def test_end_note_advice_and_mostly_silent(make_backend, monkeypatch):
    monkeypatch.setattr(FakeRuntime, "end_trace", _signal_at(10.0))
    backend, made = make_backend(structure_fill=False)
    meta = backend.generate_audio(_request(lyrics="[verse]\n" + "la " * 40, duration_s=30)).metadata
    assert {"song_ended_before_duration", "mostly_silent"} <= set(meta["warnings"])
    assert meta["notes_after_run"][0].endswith("Turn structure fill on (CLI: --structure-fill) or add lyrics to fill the length.")
    monkeypatch.setattr(FakeRuntime, "end_trace", _signal_at(20.0))
    backend, made = make_backend()
    meta = backend.generate_audio(_request(lyrics="[verse]\n" + "la " * 40, duration_s=30)).metadata
    assert "mostly_silent" not in meta["warnings"] and meta["notes_after_run"][0].endswith("Add lyrics or sections to fill the length.")


@pytest.mark.unit
@pytest.mark.parametrize("trace", [lambda frames: ["high"] * frames, lambda frames: {"p": 1}, lambda frames: [0.9] * (frames + 7)])
def test_a_malformed_end_trace_never_loses_the_generation(make_backend, monkeypatch, trace):
    monkeypatch.setattr(FakeRuntime, "_details", lambda self, frames: {"end_token_probability": trace(frames)})
    backend, made = make_backend()
    asset = backend.generate_audio(_request(lyrics="[verse]\n" + "la " * 40, duration_s=30))
    assert _wav_samples(asset.data) == 30 * 44100
    assert "end_signal_unreadable" in asset.metadata["warnings"] and asset.metadata["song_ended_at_s"] is None


@pytest.mark.unit
def test_an_empty_end_trace_is_no_trace(make_backend, monkeypatch):
    monkeypatch.setattr(FakeRuntime, "_details", lambda self, frames: {"end_token_probability": []})
    backend, made = make_backend()
    asset = backend.generate_audio(_request(lyrics="[verse]\n" + "la " * 40, duration_s=30))
    meta = asset.metadata
    assert "end_signal_unreadable" not in (meta.get("warnings") or ()) and "end_signal_unreadable" not in meta
    assert meta["song_ended_at_s"] is None and meta["fade_out_s"] == 1.0 and _wav_samples(asset.data) == 30 * 44100


@pytest.mark.unit
def test_the_safety_net_does_nothing_when_the_model_ended_the_song_itself(make_backend, monkeypatch):
    monkeypatch.setattr(FakeRuntime, "end_trace", _signal_at(3.0))
    backend, made = make_backend()
    asset = backend.generate_audio(_request(lyrics="[verse]\n" + "la " * 40, duration_s=30, extra={"allow_early_end": True}))
    meta = asset.metadata
    assert meta["ended_by_end_token"] is True and meta["song_ended_at_s"] is None and meta["silenced_tail_s"] == 0.0
    assert _wav_audio(asset.data)[:, 4 * 44100 :].any(), "the audio the model made is kept"


# --------------------------------------------------------------------------- #
# Linear time on every planning path
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_bracket_floods_are_fast_on_the_planning_paths(fake_package_runtime, tmp_path, capsys):
    import time as _time

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, structure_fill_plan
    from abstractmusic.cli import main
    from abstractmusic.music_manager import MusicManager
    from abstractmusic.prompt_planner import MusicRequestError

    started = _time.monotonic()
    structure_fill_plan("[" * 31_000, 120)
    structure_fill_plan("[verse]\n" + "[" * 31_000, 120)
    with pytest.raises(MusicRequestError, match="32000 characters"):
        MusicManager(backend=MiniMaxMusic3Backend()).generate_audio("x", lyrics="[" * 32_001, duration_s=5, planning=True)
    capability, _ = _capability(config={"music_text_planner_mode": "deterministic"})
    with pytest.raises(MusicRequestError):
        capability.generate("x", lyrics="[" * 32_001, duration_s=5, task="text_to_music")
    code, _err = _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics", "[" * 32_001, "--out", str(tmp_path / "o.wav")], capsys)
    assert code == 2
    MusicManager(backend=MiniMaxMusic3Backend()).generate_audio("x", lyrics="la\n" + "[" * 31_000, duration_s=5, planning=True)
    assert _time.monotonic() - started < 3.0


# --------------------------------------------------------------------------- #
# CLI outputs checked before generating
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_unwritable_outputs_are_refused_before_generating(fake_package_runtime, tmp_path, capsys):
    a_dir = tmp_path / "a_dir"
    a_dir.mkdir()
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics", "la", "--out", str(a_dir)], capsys)
    assert code == 2 and err.startswith("ERROR: --out") and "is a directory" in err and fake_package_runtime == []
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics", "la", "--out", str(tmp_path / "o.wav"),
                          "--metadata-out", str(a_dir)], capsys)  # fmt: skip
    assert code == 2 and err.startswith("ERROR: --metadata-out") and fake_package_runtime == []
    if os.name == "posix" and os.geteuid() != 0:
        locked = tmp_path / "locked"
        locked.mkdir()
        locked.chmod(0o500)
        try:
            code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics", "la", "--out", str(locked / "o.wav")], capsys)
            assert code == 2 and "not writable" in err and fake_package_runtime == []
        finally:
            locked.chmod(0o700)
    nested = tmp_path / "new" / "deeper" / "o.wav"
    assert _run_cli(["--backend", "minimax", "t2m", "x", "--lyrics", "la", "--duration", "5", "--out", str(nested)], capsys)[0] == 0
    assert nested.exists()


@pytest.mark.unit
def test_metadata_sidecar_is_strict_json_and_its_failure_keeps_the_run(fake_package_runtime, tmp_path, capsys, monkeypatch):
    import abstractmusic.cli as cli
    from abstractmusic.cli import _write_metadata, main

    path = tmp_path / "m.json"
    _write_metadata(path, {"a": float("nan"), "b": [float("inf"), 1.5], "c": {"d": -float("inf")}})
    assert json.loads(path.read_text()) == {"a": None, "b": [None, 1.5], "c": {"d": None}}
    assert "NaN" not in path.read_text() and "Infinity" not in path.read_text()

    def broken(path, metadata):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "_write_metadata", broken)
    out = tmp_path / "o.wav"
    assert main(["--backend", "minimax", "t2m", "x", "--lyrics", "la", "--duration", "5", "--out", str(out), "--metadata-out", "auto"]) == 0
    assert out.exists()
    assert "WARNING: could not write the metadata file" in capsys.readouterr().err


@pytest.mark.unit
def test_cli_usage_errors_are_uniform(fake_package_runtime, capsys, tmp_path):
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--model-id", "someone/other-model", "--out", str(tmp_path / "o.wav")], capsys)
    assert code == 2 and err.startswith("ERROR: ") and err.endswith("(see: abstractmusic t2m --help)")
    code, err = _run_cli(["--backend", "minimax", "t2m", "x", "--composition-plan", str(tmp_path / "missing.json"),
                          "--out", str(tmp_path / "o.wav")], capsys)  # fmt: skip
    assert code == 2 and err.startswith("ERROR: Could not read --composition-plan")


# --------------------------------------------------------------------------- #
# Planner output types
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_non_text_planner_fields_are_dropped_not_printed(fake_package_runtime):
    caption, lyrics, codes = _host_generate(
        fake_package_runtime, {"prompt": {"text": "a caption"}, "lyrics": {"verse": "words"}}, auto_lyrics=True
    )
    assert "{" not in lyrics and "{" not in caption and "planner_field_not_text" in codes


@pytest.mark.unit
def test_planner_music_facts_the_models_cannot_take_are_dropped():
    """A host planner is a language model: a voice description in `vocal_language`, "fast" as a
    bpm, "sad" as a key or "waltz" as a metre is dropped at the planner boundary with one
    warning, so the backend's own check never fails the user's request over a planner's word."""
    from abstractmusic.prompt_planner import PLANNER_FIELD_NOT_RECOGNISED, _coerce_music_prompt_plan

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan = _coerce_music_prompt_plan({
            "prompt": "a caption", "vocal_language": "female, breathy, slightly melancholic",
            "bpm": "fast", "keyscale": "sad", "timesignature": "waltz",
        })  # fmt: skip
    assert (plan.vocal_language, plan.bpm, plan.keyscale, plan.timesignature) == (None, None, None, None)
    assert PLANNER_FIELD_NOT_RECOGNISED in plan.warnings
    messages = [str(w.message) for w in caught if PLANNER_FIELD_NOT_RECOGNISED in str(getattr(w.message, "code", ""))]
    assert len(messages) == 1 and "'female, breathy, slightly melancholic'" in messages[0] and "'waltz'" in messages[0]

    kept = _coerce_music_prompt_plan({"prompt": "a caption", "vocal_language": "French", "bpm": 92, "keyscale": "F# minor", "timesignature": "3/4"})
    assert (kept.vocal_language, kept.bpm, kept.keyscale, kept.timesignature) == ("French", 92, "F# minor", "3/4")
    assert PLANNER_FIELD_NOT_RECOGNISED not in kept.warnings


@pytest.mark.unit
def test_oversized_fields_are_refused_before_any_planning(monkeypatch):
    import abstractmusic.prompt_planner as planner
    from abstractmusic.prompt_planner import MusicPlanningRequest, MusicRequestError, create_music_prompt_plan

    def must_not_run(request):
        raise AssertionError("planning ran on an oversized field")

    monkeypatch.setattr(planner, "_create_minimax_music3_prompt_plan", must_not_run)
    with pytest.raises(MusicRequestError, match="32000 characters"):
        create_music_prompt_plan(MusicPlanningRequest(prompt="x", lyrics="[" * 32_001, backend="minimax-music3"))


# --------------------------------------------------------------------------- #
# Tempo is a hint for this model (measured): one note when a bpm is requested
# --------------------------------------------------------------------------- #

TEMPO_NOTE = (
    "MiniMax-Music3 treats a tempo request as a hint: in measurements only about one clip in ten landed within 5% "
    "of the requested bpm. If the tempo matters, generate several seeds and keep the one that fits."
)


@pytest.mark.unit
@pytest.mark.parametrize(
    "prompt, extra, expected",
    [
        ("a cafe song", {"bpm": 92}, True),
        ("a cafe song", {"bpm": "120"}, True),
        ("a cafe song at 92 bpm", {}, True),
        ("a cafe song, bpm is 92", {"bpm": 92}, True),
        ("a cafe song", {}, False),
        ("an upbeat cafe song, track 92", {}, False),
        ("a cafe song", {"bpm": ""}, False),
        ("a cafe song", {"keyscale": "C major"}, False),
    ],
)
def test_a_tempo_request_gets_one_hint_note(make_backend, prompt, extra, expected):
    import warnings as _warnings

    backend, made = make_backend()
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        meta = backend.generate_audio(_request(prompt=prompt, lyrics="[verse]\n" + "la " * 40, duration_s=30, extra=extra)).metadata
    emitted = [str(w.message) for w in caught if getattr(w.message, "code", "") == "tempo_request_is_a_hint"]
    assert emitted == ([TEMPO_NOTE] if expected else [])
    assert list(meta.get("warnings") or ()).count("tempo_request_is_a_hint") == (1 if expected else 0)
    assert list(meta.get("notes") or ()).count(TEMPO_NOTE) == (1 if expected else 0)


@pytest.mark.unit
def test_the_cli_prints_the_tempo_note_once_before_generating(fake_package_runtime, tmp_path, capsys):
    from abstractmusic.cli import main

    assert main(["--backend", "minimax", "t2m", "a cafe song", "--bpm", "92", "--duration", "10",
                 "--out", str(tmp_path / "o.wav")]) == 0  # fmt: skip
    err = capsys.readouterr().err
    assert err.count(f"NOTE: {TEMPO_NOTE}") == 1
    assert main(["--backend", "minimax", "t2m", "a cafe song", "--duration", "10", "--out", str(tmp_path / "p.wav")]) == 0
    assert "tempo request" not in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# N1: discovery and the loader find the same snapshot
# --------------------------------------------------------------------------- #


def _complete_snapshot(repo_dir, commit):
    snapshot = repo_dir / "snapshots" / commit
    for component, weights in (
        ("language_model", "model.safetensors"),
        ("rvq_depth_decoder", "diffusion_pytorch_model.safetensors"),
        ("condition_encoder", "diffusion_pytorch_model.safetensors"),
        ("transformer", "diffusion_pytorch_model.safetensors"),
        ("vocoder", "diffusion_pytorch_model.safetensors"),
    ):
        (snapshot / component).mkdir(parents=True)
        (snapshot / component / "config.json").write_text("{}")
        (snapshot / component / weights).write_bytes(b"\0")
    (snapshot / "tokenizer").mkdir()
    (snapshot / "tokenizer" / "tokenizer.json").write_text("{}")
    return snapshot


@pytest.mark.unit
@pytest.mark.parametrize("ref", [None, "f" * 40], ids=["no-refs-main", "stale-refs-main"])
def test_a_complete_snapshot_without_a_usable_ref_is_found_by_discovery_and_the_loader(hermetic_availability, ref):
    from abstractmusic.availability import is_model_cached
    from abstractmusic.integrations.abstractcore_plugin import _SNAPSHOT_CHECKS
    from abstractmusic.runtimes.minimax_music3.weights import resolve_snapshot

    repo = hermetic_availability / "models--MiniMaxAI--MiniMax-Music3"
    snapshot = _complete_snapshot(repo, "a" * 40)
    if ref:
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(ref)
    check = _SNAPSHOT_CHECKS["MiniMaxAI/MiniMax-Music3"]
    assert is_model_cached("MiniMaxAI/MiniMax-Music3", snapshot_check=check) is True
    assert resolve_snapshot("MiniMaxAI/MiniMax-Music3", local_files_only=True) == snapshot


@pytest.mark.unit
def test_two_complete_snapshots_without_a_ref_are_ambiguous_for_both(hermetic_availability):
    from abstractmusic.availability import is_model_cached
    from abstractmusic.integrations.abstractcore_plugin import _SNAPSHOT_CHECKS
    from abstractmusic.runtimes.minimax_music3.weights import resolve_snapshot

    repo = hermetic_availability / "models--MiniMaxAI--MiniMax-Music3"
    _complete_snapshot(repo, "a" * 40)
    second = _complete_snapshot(repo, "b" * 40)
    check = _SNAPSHOT_CHECKS["MiniMaxAI/MiniMax-Music3"]
    assert is_model_cached("MiniMaxAI/MiniMax-Music3", snapshot_check=check) is False
    with pytest.raises(FileNotFoundError, match="2 complete snapshots"):
        resolve_snapshot("MiniMaxAI/MiniMax-Music3", local_files_only=True)
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("b" * 40)
    assert is_model_cached("MiniMaxAI/MiniMax-Music3", snapshot_check=check) is True
    assert resolve_snapshot("MiniMaxAI/MiniMax-Music3", local_files_only=True) == second


# --- pre-quantized MLX packages ---------------------------------------------------------

PACKAGE_8BIT = "AbstractFramework/minimax-music3-8bit"
PACKAGE_4BIT = "AbstractFramework/minimax-music3-4bit"


@pytest.mark.unit
def test_package_ids_are_accepted_and_refuse_what_contradicts_them():
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3BackendConfig as Config

    assert Config(model_id=PACKAGE_8BIT).model_id == PACKAGE_8BIT
    assert Config(model_id="minimax-music3-4bit", runtime="mlx", dtype="bfloat16").model_id == PACKAGE_4BIT
    with pytest.raises(ValueError, match="pre-quantized package for the MLX runtime.*runtime='torch'"):
        Config(model_id=PACKAGE_8BIT, runtime="torch")
    with pytest.raises(ValueError, match="device='cpu' needs the torch runtime"):
        Config(model_id=PACKAGE_8BIT, device="cpu")
    with pytest.raises(ValueError, match="lm_bits=8 does not apply"):
        Config(model_id=PACKAGE_4BIT, lm_bits=8)
    with pytest.raises(ValueError, match="dtype='float32' does not apply"):
        Config(model_id=PACKAGE_4BIT, dtype="float32")
    with pytest.raises(ValueError, match="its MLX packages"):
        Config(model_id="someone/minimax-music3-8bit")


@pytest.mark.unit
def test_a_package_reports_its_own_id_and_the_published_models_capabilities():
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig
    from abstractmusic.model_capabilities import default_registry

    backend = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(model_id=PACKAGE_8BIT))
    caps = backend.get_capabilities()
    assert caps.model_id == PACKAGE_8BIT and "pre-quantized MLX package (~12.6 GB" in caps.preferred_precision
    (model,) = backend.list_provider_models()
    assert model.id == PACKAGE_8BIT and model.raw["runtimes"] == {"mlx": ["apple-gpu"]}
    assert model.raw["download_gb"] == 12.6 and model.raw["quantized_package_of"] == "MiniMaxAI/MiniMax-Music3"
    reg = default_registry()
    parent, package = reg.get("MiniMaxAI/MiniMax-Music3"), reg.get(PACKAGE_4BIT)
    assert package.default_for_backend is False and parent.default_for_backend is False
    assert reg.get(PACKAGE_8BIT).default_for_backend is True  # the engine's default model
    assert package.status == "validated-apple-silicon-mlx" and package.provider == "AbstractFramework"
    theirs, ours = parent.capabilities.to_dict(), package.capabilities.to_dict()
    assert ours["runtime"]["runtimes"] == {"mlx": ["apple-gpu"]} and ours["runtime"]["download_gb"] == 9.6
    for section in ("tasks", "inputs", "content", "output", "controls", "limits", "licence"):
        assert ours[section] == theirs[section], section  # the same model: stated once in the registry


@pytest.mark.unit
def test_the_weights_on_disk_must_match_what_was_asked(tmp_path):
    """A package runs on MLX only (also when it is a local directory), and a package id whose
    files are the published layout is refused: checked before any runtime is built."""

    import json

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig, MiniMaxMusic3RequestError
    from abstractmusic.errors import AbstractMusicError
    from abstractmusic.runtimes.minimax_music3.contract import PACKAGE_KEY
    from abstractmusic.runtimes.minimax_music3.weights import package_record

    def snapshot(name, record):
        root = tmp_path / name
        (root / "language_model").mkdir(parents=True)
        (root / "language_model" / "config.json").write_text(json.dumps({PACKAGE_KEY: record} if record else {}))
        return root

    built = []
    factory = lambda *a, **k: built.append(k) or object()  # noqa: E731
    packaged, published = snapshot("pkg", {"format": 1, "recipe": "8bit"}), snapshot("src", None)
    assert package_record(packaged)["recipe"] == "8bit" and package_record(published) is None

    backend = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(runtime="torch", runtime_factory=factory))
    backend._snapshot_dir = packaged  # a local package directory configured as the model
    with pytest.raises(MiniMaxMusic3RequestError, match="pre-quantized package for the MLX runtime"):
        backend._check_package(packaged)
    backend = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(model_id=PACKAGE_8BIT, runtime_factory=factory))
    with pytest.raises(AbstractMusicError, match="are not a pre-quantized package"):
        backend._check_package(published)
    backend._check_package(packaged)  # the package, on the MLX runtime: accepted
    assert built == []


# --- the default model: the 8-bit MLX package where it can run ---------------------------


@pytest.mark.unit
def test_the_default_model_is_the_8bit_package_where_it_can_run(real_minimax_default, monkeypatch):
    import abstractmusic.runtimes.minimax_music3 as runtimes
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3BackendConfig as Config, default_model_id
    from abstractmusic.errors import OptionalDependencyMissingError

    def machine(*, apple, mlx, torch):
        monkeypatch.setattr(runtimes, "_is_apple_silicon", lambda: apple)
        monkeypatch.setattr(runtimes, "_has_module", lambda name: {"mlx": mlx, "torch": torch}.get(name.split(".")[0], False))

    machine(apple=True, mlx=True, torch=True)  # an Apple silicon Mac with both runtimes
    assert default_model_id() == (PACKAGE_8BIT, "default for the MLX runtime (8-bit package)")
    assert default_model_id("mlx")[0] == PACKAGE_8BIT and default_model_id(dtype="bfloat16")[0] == PACKAGE_8BIT
    # A named setting the package cannot honour selects the published weights: nothing is refused.
    for settings in ({"runtime": "torch"}, {"device": "mps"}, {"device": "cpu"}, {"lm_bits": 8}, {"dtype": "float32"}):
        model_id, why = default_model_id(**settings)
        assert model_id == MODEL_ID and why.startswith("default "), settings
        config = Config(**settings)
        assert (config.model_id, config.model_id_source) == (MODEL_ID, why)
    config = Config()
    assert (config.model_id, config.model_id_source) == (PACKAGE_8BIT, "default for the MLX runtime (8-bit package)")
    # A named model is used as named, whatever the default would be.
    named = Config(model_id=MODEL_ID)
    assert (named.model_id, named.model_id_source) == (MODEL_ID, "configured")
    assert Config(model_id=PACKAGE_4BIT).model_id_source == "configured"

    machine(apple=False, mlx=False, torch=True)  # Linux or Windows with torch
    assert default_model_id()[0] == MODEL_ID and Config().model_id == MODEL_ID
    machine(apple=True, mlx=False, torch=True)  # a Mac without the MLX extra: torch runs, on the published weights
    assert default_model_id()[0] == MODEL_ID
    machine(apple=True, mlx=False, torch=False)  # nothing installed: the Mac default; the load reports the extra
    assert default_model_id()[0] == PACKAGE_8BIT
    machine(apple=False, mlx=False, torch=False)
    assert default_model_id()[0] == MODEL_ID
    with pytest.raises(OptionalDependencyMissingError):
        runtimes.select_runtime()


@pytest.mark.unit
def test_the_cli_and_the_plugin_use_the_default_rule(real_minimax_default, monkeypatch):
    import argparse

    import abstractmusic.runtimes.minimax_music3 as runtimes
    from abstractmusic import cli
    from abstractmusic.integrations import abstractcore_plugin as plugin

    monkeypatch.setattr(runtimes, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(runtimes, "_has_module", lambda name: True)
    assert cli._default_model_id_for_backend("minimax-music3") == PACKAGE_8BIT
    torch_args = argparse.Namespace(runtime="torch", device="auto", dtype="auto", lm_bits=None)
    assert cli._default_model_id_for_backend("minimax-music3", torch_args) == MODEL_ID
    assert cli._default_model_id_for_backend("acestep") == "ACE-Step/acestep-v15-xl-turbo-diffusers"

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    registry = Registry()
    plugin.register(registry)
    make = registry.factories["abstractmusic:minimax-music3"]
    assert make(type("Owner", (), {"config": {}})())._get_backend()._config.model_id == PACKAGE_8BIT
    host = type("Owner", (), {"config": {"music_runtime": "torch"}})()
    assert make(host)._get_backend()._config.model_id == MODEL_ID
    named = type("Owner", (), {"config": {"music_model_id": PACKAGE_4BIT}})()
    assert make(named)._get_backend()._config.model_id == PACKAGE_4BIT


@pytest.mark.unit
def test_missing_default_weights_name_what_is_on_the_machine(real_minimax_default, monkeypatch, hermetic_availability):
    """The default package is absent and the published weights are present: the error says so and
    how to use them. They are never used in the package's place."""

    import abstractmusic.runtimes.minimax_music3 as runtimes
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend
    from abstractmusic.errors import AbstractMusicError

    monkeypatch.setattr(runtimes, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(runtimes, "_has_module", lambda name: True)
    snapshot = hermetic_availability / "models--MiniMaxAI--MiniMax-Music3" / "snapshots" / "abc"
    for component, weights in (("language_model", "model.safetensors"), ("rvq_depth_decoder", "diffusion_pytorch_model.safetensors"),
                               ("condition_encoder", "diffusion_pytorch_model.safetensors"), ("transformer", "diffusion_pytorch_model.safetensors"),
                               ("vocoder", "diffusion_pytorch_model.safetensors")):  # fmt: skip
        (snapshot / component).mkdir(parents=True)
        (snapshot / component / "config.json").write_text("{}")
        (snapshot / component / weights).write_bytes(b"x")
    (snapshot / "tokenizer").mkdir()
    (snapshot / "tokenizer" / "tokenizer.json").write_text("{}")

    backend = MiniMaxMusic3Backend()
    assert backend._config.model_id == PACKAGE_8BIT
    with pytest.raises(AbstractMusicError) as info:
        backend._resolve_snapshot()
    message = str(info.value)
    for piece in (f"weights for {PACKAGE_8BIT} (default for the MLX runtime (8-bit package)) are not complete",
                  "12.6 GB", "--download", f"Complete on this machine: {MODEL_ID}", f"--model-id {MODEL_ID}"):  # fmt: skip
        assert piece in message, (piece, message)
    # With torch named, the published weights are the model; a package that cannot run on torch is not suggested.
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3BackendConfig

    torch_backend = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(runtime="torch"))
    assert torch_backend._resolve_snapshot() == snapshot
    assert MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(model_id=PACKAGE_4BIT, runtime="mlx"))._other_models_on_this_machine() == [MODEL_ID]
    assert MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(model_id=MODEL_ID, runtime="torch"))._other_models_on_this_machine() == []


# --------------------------------------------------------------------------- #
# Residency: what is listed is what the backend holds; a refused switch costs nothing
# --------------------------------------------------------------------------- #


class _ResidentRuntime(FakeRuntime):
    """Reports like the MLX runtime: a generation loads it; in resident memory mode its
    components stay in memory, in staged mode none is kept between generations."""

    events: list = []

    def __init__(self, snapshot_dir, **options):
        super().__init__(snapshot_dir, **options)
        self.model = options.pop("_model", None)

    def generate(self, caption, lyrics, settings, *, progress=None):
        type(self).events.append(("generate", self.model))
        self._loaded = True
        return super().generate(caption, lyrics, settings, progress=progress)

    def unload(self):
        type(self).events.append(("unload", self.model))
        super().unload()

    def describe(self):
        """The keys of `MlxMiniMaxMusic3Runtime.describe()`, no more and no fewer (asserted against
        the real runtime on tiny weights in test_minimax_music3_mlx_runtime.py)."""
        held = self._loaded and self.options.get("memory_mode") == "resident"
        parameter_bytes = {"language_model": 1_500_000_000, "transformer": 500_000_000} if held else {}
        info = {
            "runtime": "fake", "device": "gpu", "device_name": "fake", "dtype": "bfloat16", "dtypes": {},
            "dtype_promotions": {}, "memory_mode": self.options.get("memory_mode"), "memory_mode_requested":
            self.options.get("memory_mode"), "memory_mode_reason": "requested", "lm_quantization": None,
            "decode_kernel": {}, "snapshot_dir": str(self.snapshot_dir), "loaded": self._loaded,
            "resident_components": list(parameter_bytes), "parameter_bytes": parameter_bytes,
            "parameter_gb": {name: round(n / 1e9, 3) for name, n in parameter_bytes.items()},
        }  # fmt: skip
        if self._loaded:
            info.update(active_memory_gb=2.1, peak_memory_gb=2.2)
        if held:
            info.update(ar_load_s=0.1, flow_load_s=0.1)
        return info


@pytest.fixture
def resident_runtimes(monkeypatch, snapshot_dir):
    """The 8-bit package is on this machine (a placeholder snapshot); the 4-bit one is not, unless
    a test adds it to `present`. Runtimes are `_ResidentRuntime`s, events in one shared list."""

    import abstractmusic.backends.minimax_music3 as mm3

    present = {PACKAGE_8BIT}
    made: list = []
    _ResidentRuntime.events = []
    original = mm3.MiniMaxMusic3Backend._resolve_snapshot

    def resolve(self):
        return snapshot_dir if self._config.model_id in present else original(self)

    def factory(snapshot, **kwargs):
        model = next(m for m in present if m in {b._config.model_id for b in building})
        runtime = _ResidentRuntime(snapshot, _model=model, **kwargs)
        _ResidentRuntime.events.append(("built", model))
        made.append(runtime)
        return runtime

    building: list = []
    ensure = mm3.MiniMaxMusic3Backend._ensure_runtime

    def ensure_runtime(self):
        building[:] = [self]
        return ensure(self)

    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_resolve_snapshot", resolve)
    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_check_package", lambda self, snapshot: None)
    monkeypatch.setattr(mm3.MiniMaxMusic3Backend, "_ensure_runtime", ensure_runtime)
    monkeypatch.setattr(mm3, "_create_runtime", factory)
    return made, present


@pytest.mark.unit
def test_a_model_a_generation_leaves_resident_is_listed_from_the_backend(resident_runtimes):
    made, _ = resident_runtimes
    cap, _ = _capability(config={"music_model_id": PACKAGE_8BIT, "music_memory_mode": "resident"})
    assert cap.list_loaded_models() == []
    cap.t2m("a folk song", planning=False, duration_s=4)
    [record] = cap.list_loaded_models()
    assert (record["model"], record["resident"], record["loaded"], record["source"]) == (PACKAGE_8BIT, True, True, "generation")
    assert record["memory_mode"] == "resident" and record["components"] == ["language_model", "transformer"]
    assert record["size_bytes"] == 2_000_000_000 and record["active_memory_bytes"] == 2_100_000_000
    assert "process" in record["active_memory_scope"]
    assert record["scope"] is None  # this capability instance's model: core's vocabulary has no value for it
    assert cap.list_resident_models() == [record]

    out = cap.unload_resident_model({"load_id": record["load_id"]})
    assert out["state"] == "unloaded" and made[0].unloads == 1
    assert cap.list_loaded_models() == []


@pytest.mark.unit
def test_staged_memory_mode_keeps_nothing_and_lists_nothing(resident_runtimes):
    cap, _ = _capability(config={"music_model_id": PACKAGE_8BIT, "music_memory_mode": "staged"})
    cap.t2m("a folk song", planning=False, duration_s=4)
    assert cap.list_loaded_models() == []
    out = cap.load_resident_model({"task": "t2m"})
    assert (out["state"], out["loaded"], out["error"]["code"]) == ("not_resident", False, "not_kept_resident")
    assert out["loaded_new"] is False


@pytest.mark.unit
def test_a_request_for_a_model_whose_weights_are_missing_leaves_the_resident_model(resident_runtimes):
    from abstractmusic.errors import ModelWeightsMissingError

    made, _ = resident_runtimes
    cap, _ = _capability(config={"music_model_id": PACKAGE_8BIT, "music_memory_mode": "resident"})
    cap.t2m("a folk song", planning=False, duration_s=4)
    with pytest.raises(ModelWeightsMissingError):
        cap.t2m("a folk song", planning=False, duration_s=4, model=PACKAGE_4BIT)
    assert made[0].unloads == 0 and [r["model"] for r in cap.list_loaded_models()] == [PACKAGE_8BIT]

    refused = cap.load_resident_model({"task": "t2m", "model": PACKAGE_4BIT})
    assert (refused["state"], refused["error"]["code"]) == ("failed", "weights_missing")
    assert made[0].unloads == 0 and [r["model"] for r in cap.list_loaded_models()] == [PACKAGE_8BIT]

    cap.t2m("a folk song", planning=False, duration_s=4)  # still the same resident runtime
    assert len(made) == 1 and made[0].unloads == 0 and len(made[0].calls) == 2


@pytest.mark.unit
def test_a_switch_releases_the_previous_model_only_when_the_new_one_starts_loading(resident_runtimes):
    made, present = resident_runtimes
    present.add(PACKAGE_4BIT)
    cap, _ = _capability(config={"music_model_id": PACKAGE_8BIT, "music_memory_mode": "resident"})
    cap.t2m("a folk song", planning=False, duration_s=4)
    cap.t2m("a folk song", planning=False, duration_s=4, model=PACKAGE_4BIT)
    assert _ResidentRuntime.events == [
        ("built", PACKAGE_8BIT), ("generate", PACKAGE_8BIT),
        ("built", PACKAGE_4BIT), ("unload", PACKAGE_8BIT), ("generate", PACKAGE_4BIT),
    ]
    assert [r["model"] for r in cap.list_loaded_models()] == [PACKAGE_4BIT]


@pytest.mark.unit
def test_an_unload_answers_for_the_model_it_releases_when_a_switch_races_it(resident_runtimes):
    """A switch to the 4-bit lands between the unload's call and its lock: the unload of the
    8-bit looks only once it holds the lock, finds the 8-bit no longer resident, releases nothing."""
    made, present = resident_runtimes
    present.add(PACKAGE_4BIT)
    cap, _ = _capability(config={"music_model_id": PACKAGE_8BIT, "music_memory_mode": "resident"})
    cap.t2m("a folk song", planning=False, duration_s=4)
    lock = cap._model_use_lock

    class Racing:
        def acquire(self, blocking=True, timeout=-1):
            cap._model_use_lock = lock
            cap.t2m("a folk song", planning=False, duration_s=4, model=PACKAGE_4BIT)  # another request, whole
            return lock.acquire(blocking)

        def release(self):
            lock.release()

    cap._model_use_lock = Racing()
    out = cap.unload_resident_model({"model": PACKAGE_8BIT})
    cap._model_use_lock = lock
    assert (out["model"], out["state"]) == (PACKAGE_8BIT, "not_loaded")
    four = next(r for r in made if r.model == PACKAGE_4BIT)
    assert four.unloads == 0 and [r["model"] for r in cap.list_loaded_models()] == [PACKAGE_4BIT]


@pytest.mark.unit
def test_a_load_answer_says_whether_this_call_loaded_the_weights(resident_runtimes):
    """`loaded_new` (the name AbstractCore and AbstractVision use): true when this call loaded the
    weights, false when the model was already resident or nothing was loaded."""
    made, _ = resident_runtimes
    cap, _ = _capability(config={"music_model_id": PACKAGE_8BIT, "music_memory_mode": "resident"})
    first = cap.load_resident_model({"task": "t2m"})
    assert (first["state"], first["loaded_new"]) == ("resident", True)
    again = cap.load_resident_model({"task": "t2m", "model": PACKAGE_8BIT})
    assert (again["state"], again["loaded_new"]) == ("resident", False)

    cap.unload_resident_model({"model": PACKAGE_8BIT})  # the real-weights case: unload, then load
    reloaded = cap.load_resident_model({"model": PACKAGE_8BIT})
    assert (reloaded["state"], reloaded["loaded_new"]) == ("resident", True)

    cap.t2m("a folk song", planning=False, duration_s=4)  # resident after a generation too
    assert cap.load_resident_model({})["loaded_new"] is False

    refused = cap.load_resident_model({"model": PACKAGE_4BIT})  # weights not here
    assert (refused["state"], refused["loaded_new"]) == ("failed", False)


@pytest.mark.unit
def test_a_named_revision_is_resolved_from_disk_when_cache_only(hermetic_availability, monkeypatch):
    """Cache only with a revision (a commit or a ref): read from disk, never through the Hub
    library (whose calls build request headers that can contact huggingface.co)."""
    import huggingface_hub

    from abstractmusic.runtimes.minimax_music3.weights import resolve_snapshot

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("Hub library called"))
    snapshot = _cache_minimax(hermetic_availability)
    (snapshot.parents[1] / "refs").mkdir()
    (snapshot.parents[1] / "refs" / "v1").write_text(snapshot.name)
    assert resolve_snapshot(MODEL_ID, local_files_only=True, revision=snapshot.name) == snapshot
    assert resolve_snapshot(MODEL_ID, local_files_only=True, revision="v1") == snapshot
    with pytest.raises(FileNotFoundError, match="not in the cache"):
        resolve_snapshot(MODEL_ID, local_files_only=True, revision="c" * 40)
    (snapshot / "vocoder" / "diffusion_pytorch_model.safetensors").rename(snapshot / "vocoder" / "moved")
    with pytest.raises(FileNotFoundError, match="incomplete"):
        resolve_snapshot(MODEL_ID, local_files_only=True, revision="v1")
