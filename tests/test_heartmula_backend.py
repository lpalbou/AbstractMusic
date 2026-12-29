"""HeartMuLa as a first-class AbstractMusic provider.

Every test here runs on a fake runtime (no weights, no torch): the backend's contract with a
runtime is `HeartMuLaRuntime` in `abstractmusic.runtimes.heartmula.contract`.
"""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from abstractmusic.errors import ModelWeightsMissingError  # noqa: E402
from abstractmusic.prompt_planner import MusicRequestError  # noqa: E402
from abstractmusic.runtimes.heartmula import contract  # noqa: E402
from abstractmusic.types import AudioGenerationRequest  # noqa: E402

MODEL_ID = "HeartMuLa/HeartMuLa-oss-3B-happy-new-year"


# --------------------------------------------------------------------------- fakes


class FakeRuntime:
    """Implements the runtime protocol; returns a quiet stereo tone of the requested frames."""

    runtime_name = "fake"

    def __init__(self, snapshots, **options):
        self.snapshots = snapshots
        self.options = dict(options)
        self.calls = []
        self.loads = 0
        self.unloads = 0
        self._loaded = False
        self.audio_override = None
        self.raise_on_generate = None
        self.details = {}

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
        return {"runtime": "fake", "device": "cpu", "dtype": "float32", "memory_mode": "resident", "loaded_components": ["model", "codec"], "parameter_bytes": {"model": 10, "codec": 5}}

    def generate(self, tags, lyrics, settings, progress=None):
        if self.raise_on_generate is not None:
            raise self.raise_on_generate
        self.calls.append({"tags": tags, "lyrics": lyrics, "settings": settings, "progress": progress})
        if progress is not None:
            progress("ar", 1, 1)
        ended = settings.allow_early_end
        frames = max(1, settings.max_frames // 2) if ended else settings.max_frames
        samples = frames * contract.SAMPLES_PER_FRAME
        if not ended:
            samples = min(samples, contract.target_samples(settings.duration_s))
        t = np.arange(samples, dtype=np.float32) / contract.SAMPLE_RATE_HZ
        tone = (0.1 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        audio = np.stack([tone, tone]) if self.audio_override is None else self.audio_override
        return contract.HeartMuLaResult(
            audio=audio,
            sample_rate=contract.SAMPLE_RATE_HZ,
            frames=frames,
            ended_by_end_token=ended,
            prompt_frames=12,
            runtime="fake",
            device="cpu",
            dtype="float32",
            timings={"ar": 1.0, "codec": 0.5, "total": 1.5},
            details=dict(self.details),
        )


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    """One token per whitespace-separated word, with the Llama BOS/EOS ids."""

    def encode(self, text):
        return FakeEncoding([contract.TEXT_BOS_ID] + [1] * max(1, len(str(text).split())) + [contract.TEXT_EOS_ID])

    def token_to_id(self, token):
        return {"<|begin_of_text|>": contract.TEXT_BOS_ID, "<|end_of_text|>": contract.TEXT_EOS_ID}.get(token)

    def get_vocab_size(self, with_added_tokens=True):
        return contract.TEXT_VOCAB_SIZE


@pytest.fixture(autouse=True)
def no_real_runtime_check(monkeypatch):
    import abstractmusic.backends.heartmula as hm

    monkeypatch.setattr(hm.HeartMuLaBackend, "_check_runtime_installed", lambda self: None)
    monkeypatch.setattr(hm, "_load_tokenizer", lambda snapshots: FakeTokenizer())


@pytest.fixture
def layout(tmp_path):
    """Three local directories laid out like the repositories (placeholder files)."""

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
    return root


def _backend(layout, **config):
    from abstractmusic.backends.heartmula import HeartMuLaBackend, HeartMuLaBackendConfig

    runtimes = []

    def factory(snapshots, **kw):
        runtimes.append(FakeRuntime(snapshots, **kw))
        return runtimes[-1]

    cfg = HeartMuLaBackendConfig(
        model_id=str(layout / "model"),
        codec_dir=str(layout / "codec"),
        tokenizer_dir=str(layout / "tokenizer"),
        runtime_factory=factory,
        **config,
    )
    backend = HeartMuLaBackend(config=cfg)
    return backend, runtimes


def _wav(data: bytes):
    with wave.open(io.BytesIO(data), "rb") as wf:
        return wf.getnchannels(), wf.getframerate(), wf.getnframes()


# --------------------------------------------------------------------------- config


@pytest.mark.unit
@pytest.mark.parametrize(
    "field, value, needle",
    [
        ("dtype", "float16", "refuses dtype float16"),
        ("dtype", "int8", "dtype must be one of"),
        ("runtime", "mlx", "runtime must be one of"),
        ("device", "tpu", "device must be one of"),
        ("model_id", "MiniMaxAI/MiniMax-Music3", "runs HeartMuLa/HeartMuLa-oss-3B-happy-new-year only"),
        ("memory_mode", "lazy", "memory_mode must be one of"),
        ("duration_s", 481, "duration_s must be in"),
        ("guidance_scale", 0.5, "cfg_scale must be >= 1"),
        ("top_k", 0, "top_k must be an integer >= 1"),
    ],
)
def test_config_refuses_what_it_cannot_run(field, value, needle):
    from abstractmusic.backends.heartmula import HeartMuLaBackendConfig

    with pytest.raises(ValueError, match=needle):
        HeartMuLaBackendConfig(**{field: value})


@pytest.mark.unit
def test_memory_mode_auto_is_the_backends_choice_resident():
    from abstractmusic.backends.heartmula import HeartMuLaBackendConfig

    assert HeartMuLaBackendConfig(memory_mode="auto").memory_mode == "resident"
    assert HeartMuLaBackendConfig().memory_mode == "resident"


@pytest.mark.unit
def test_config_defaults_and_canonical_model(tmp_path):
    from abstractmusic.backends.heartmula import HeartMuLaBackendConfig

    cfg = HeartMuLaBackendConfig()
    assert cfg.model_id == MODEL_ID and cfg.dtype == "auto" and cfg.memory_mode == "resident" and cfg.local_files_only is True
    assert cfg.duration_s == 30.0 and cfg.guidance_scale == 1.5 and cfg.codec_steps == 10
    assert HeartMuLaBackendConfig(model_id=MODEL_ID.lower(), dtype="bf16", device="mps:0").dtype == "bfloat16"
    assert HeartMuLaBackendConfig(model_id=str(tmp_path)).model_id == str(tmp_path)  # a local directory


@pytest.mark.unit
def test_capabilities_and_catalog_need_no_weights(tmp_path):
    from abstractmusic.backends.heartmula import HeartMuLaBackend, HeartMuLaBackendConfig

    backend = HeartMuLaBackend(config=HeartMuLaBackendConfig(cache_dir=str(tmp_path)))
    caps = backend.get_capabilities()
    assert caps.supported_tasks == ("text_to_music",) and caps.output_formats == ("wav",)
    assert caps.supports_lyrics is True and caps.supports_negative_prompt is False and caps.commercial_allowed is True
    assert caps.license == "Apache-2.0" and caps.sample_rates_hz == (48000,) and caps.max_duration_s == 480.0
    assert caps.model_capabilities is not None and caps.model_capabilities.output.sample_rates_hz == (48000,)
    (model,) = backend.list_provider_models()
    assert model.id == MODEL_ID and model.raw["requires"] == ["HeartMuLa/HeartCodec-oss-20260123", "HeartMuLa/HeartMuLaGen"]
    assert backend.list_provider_models(task="text_to_audio") == ()
    assert backend.loaded_state() is None


# --------------------------------------------------------------------------- generation


@pytest.mark.unit
def test_a_song_request_writes_wav_of_the_exact_length_with_metadata(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(
        AudioGenerationRequest(prompt="Pop, Female Vocals; upbeat", lyrics="[Verse]\nHello World\r\n[Chorus]\nLa la", duration_s=4.0, seed=7)
    )
    assert asset.mime_type == "audio/wav"
    channels, rate, frames = _wav(asset.data)
    assert (channels, rate, frames) == (2, 48000, 192_000)
    (runtime,) = runtimes
    (call,) = runtime.calls
    assert call["tags"] == "pop,female vocals,upbeat"
    assert call["lyrics"] == "[verse]\nhello world\n[chorus]\nla la"
    settings = call["settings"]
    assert settings.duration_s == 4.0 and settings.seed == 7 and settings.cfg_scale == 1.5 and settings.codec_steps == 10
    assert settings.allow_early_end is False and settings.max_frames == 50
    m = asset.metadata
    assert m["backend"] == "abstractmusic:heartmula" and m["model"] == str(layout / "model")
    assert m["codec_model"] == "HeartMuLa/HeartCodec-oss-20260123"
    assert m["seed"] == 7 and m["seed_was_random"] is False and m["duration_s"] == 4.0 and m["requested_duration_s"] == 4.0
    assert m["frames"] == 50 and m["prompt_frames"] == 12 and m["ended_by_end_token"] is False
    assert m["tags"] == "pop,female vocals,upbeat" and m["lyrics_sent"].startswith("[verse]") and m["instrumental"] is False
    assert m["license"] == "Apache-2.0" and m["channels"] == 2 and m["sampling_rate"] == 48000
    assert m["num_inference_steps"] == 10 and m["guidance_scale"] == 1.5 and m["timings"]["total"] == 1.5
    assert "warnings" not in m and "notes" not in m
    assert runtime.loads == 1 and "tokenizer" not in runtime.options  # an injected factory brings its own
    assert backend.loaded_state() == {"model": str(layout / "model"), "memory_mode": "resident", "runtime": "fake", "components": ["model", "codec"], "size_bytes": 15}


@pytest.mark.unit
def test_random_seed_is_drawn_and_reported(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(AudioGenerationRequest(prompt="jazz", duration_s=1.0))
    assert asset.metadata["seed_was_random"] is True
    assert asset.metadata["seed"] == runtimes[0].calls[0]["settings"].seed


@pytest.mark.unit
def test_instrumental_requests(layout):
    backend, runtimes = _backend(layout)
    for request in (
        AudioGenerationRequest(prompt="piano", duration_s=1.0),
        AudioGenerationRequest(prompt="piano", lyrics="[Instrumental]", duration_s=1.0),
        AudioGenerationRequest(prompt="piano", duration_s=1.0, extra={"instrumental": True}),
        AudioGenerationRequest(prompt="piano", duration_s=1.0, lyrics="   ", extra={"instrumental": "yes"}),
    ):
        asset = backend.generate_audio(request)
        assert asset.metadata["instrumental"] is True and asset.metadata["lyrics"] is False
        assert asset.metadata["lyrics_sent"] == "[instrumental]"
    assert all(call["lyrics"] == "[instrumental]" for call in runtimes[0].calls)
    with pytest.raises(MusicRequestError, match="instrumental=True and lyrics were both given"):
        backend.generate_audio(AudioGenerationRequest(prompt="piano", lyrics="words to sing", duration_s=1.0, extra={"instrumental": True}))
    with pytest.raises(MusicRequestError, match="asks for generated lyrics"):
        backend.generate_audio(AudioGenerationRequest(prompt="piano", lyrics="auto", duration_s=1.0))


@pytest.mark.unit
@pytest.mark.parametrize(
    "request_fields, needle",
    [
        ({"negative_prompt": "drums"}, "no negative prompt"),
        ({"format": "mp3"}, "writes WAV only"),
        ({"sample_rate": 44100}, "produces 48000 Hz"),
        ({"extra": {"bpm": 120}}, r"does not use the request field\(s\) bpm"),
        ({"extra": {"min_duration_s": 10}}, "has one duration"),
        ({"extra": {"seconds": 5}, "duration_s": 6}, "disagree"),
        ({"duration_s": 0}, "must be positive"),
        ({"duration_s": 481}, "at most 480"),
        ({"seed": -1}, "seed must be a whole number"),
        ({"seed": 2**40}, "seed must be a whole number"),
        ({"num_inference_steps": 0}, "codec_steps must be an integer >= 1"),
        ({"num_inference_steps": 2.5}, "must be a whole number"),
        ({"guidance_scale": 0.0}, "cfg_scale must be >= 1"),
        ({"extra": {"top_k": True}}, "must be a number"),
        ({"extra": {"temperature": 0}}, "temperature must be > 0"),
        ({"extra": {"allow_early_end": "maybe"}}, "allow_early_end"),
        ({"prompt": "   "}, "needs style tags"),
        ({"vocal_language": "klingon"}, "Unrecognised vocal language"),
    ],
)
def test_requests_the_model_cannot_honour_are_refused_before_the_runtime(layout, request_fields, needle):
    backend, runtimes = _backend(layout)
    fields = {"prompt": "pop", "duration_s": 1.0}
    fields.update(request_fields)
    with pytest.raises(MusicRequestError, match=needle):
        backend.generate_audio(AudioGenerationRequest(**fields))
    assert runtimes == []  # refused before any runtime existed


@pytest.mark.unit
def test_request_fields_map_onto_the_runtime_settings(layout):
    backend, runtimes = _backend(layout, guidance_scale=2.0, codec_steps=6, top_k=20)
    backend.generate_audio(
        AudioGenerationRequest(
            prompt="pop", duration_s=2.0, num_inference_steps=4, guidance_scale=3.0,
            extra={"top_k": 10, "temperature": 0.8, "codec_guidance_scale": 1.0, "seconds": 2},
        )
    )
    settings = runtimes[0].calls[0]["settings"]
    assert (settings.codec_steps, settings.cfg_scale, settings.top_k, settings.temperature, settings.codec_guidance_scale) == (4, 3.0, 10, 0.8, 1.0)
    backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=2.0))
    settings = runtimes[0].calls[1]["settings"]
    assert (settings.codec_steps, settings.cfg_scale, settings.top_k) == (6, 2.0, 20)  # the config's defaults


@pytest.mark.unit
def test_allow_early_end_can_shorten_the_result_and_is_said(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=4.0, extra={"allow_early_end": True}))
    assert runtimes[0].calls[0]["settings"].allow_early_end is True
    m = asset.metadata
    assert m["ended_by_end_token"] is True and m["duration_s"] == 2.0 and m["allow_early_end"] is True
    assert m["warnings"] == ("song_ended_before_duration",) and "ended the song at 2.0 s" in m["notes"][0]
    backend2, _ = _backend(layout, allow_early_end=True)
    asset = backend2.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=4.0))
    assert asset.metadata["ended_by_end_token"] is True
    asset = backend2.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=4.0, extra={"allow_early_end": False}))
    assert asset.metadata["ended_by_end_token"] is False and asset.metadata["duration_s"] == 4.0


@pytest.mark.unit
def test_styles_and_vocal_language_become_tags(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(
        AudioGenerationRequest(prompt="pop, synth", duration_s=1.0, vocal_language="fr", extra={"positive_styles": ["Dreamy", "pop", " "]})
    )
    assert runtimes[0].calls[0]["tags"] == "pop,synth,dreamy,french"
    assert asset.metadata["tag_additions"] == ("dreamy", "french") and asset.metadata["vocal_language"] == "fr"
    asset = backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=1.0, extra={"positive_styles": "lo-fi; chill"}))
    assert runtimes[0].calls[1]["tags"] == "pop,lo-fi,chill"
    with pytest.raises(MusicRequestError, match="positive_styles must be a list"):
        backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=1.0, extra={"positive_styles": 3}))


@pytest.mark.unit
def test_the_prompt_budget_is_checked_before_any_runtime_exists(layout):
    backend, runtimes = _backend(layout)
    with pytest.raises(MusicRequestError, match="above HeartMuLa's 8192 positions"):
        backend.generate_audio(AudioGenerationRequest(prompt="pop", lyrics=" ".join(["la"] * 8200), duration_s=1.0))
    assert runtimes == []
    # The budget is shared with the audio frames: long lyrics plus a long song do not fit either.
    with pytest.raises(MusicRequestError, match="Shorten the lyrics or the duration"):
        backend.generate_audio(AudioGenerationRequest(prompt="pop", lyrics=" ".join(["la"] * 3000), duration_s=480.0))
    asset = backend.generate_audio(AudioGenerationRequest(prompt="pop", lyrics=" ".join(["la"] * 3000), duration_s=1.0))
    assert asset.metadata["frames"] == 13


@pytest.mark.unit
def test_missing_weights_raise_the_one_error_and_say_how_to_download(tmp_path):
    from abstractmusic.backends.heartmula import HeartMuLaBackend, HeartMuLaBackendConfig

    backend = HeartMuLaBackend(config=HeartMuLaBackendConfig(cache_dir=str(tmp_path), runtime_factory=lambda s, **kw: FakeRuntime(s, **kw)))
    with pytest.raises(ModelWeightsMissingError) as caught:
        backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=1.0))
    message = str(caught.value)
    assert "22.4 GB" in message and "--download" in message and "abstractcore models download heartmula" in message
    assert "HeartCodec-oss-20260123" in message and caught.value.request_refused is True
    with pytest.raises(ModelWeightsMissingError):
        backend.preload()


@pytest.mark.unit
def test_runtime_failures_become_package_errors(layout):
    from abstractmusic.backends.heartmula import HeartMuLaRuntimeError

    backend, runtimes = _backend(layout)
    backend.preload()
    (runtime,) = runtimes
    request = AudioGenerationRequest(prompt="pop", duration_s=1.0)
    for error, kind, needle in (
        (contract.NumericalError("backbone", device="mps", dtype="bfloat16"), HeartMuLaRuntimeError, "--dtype float32"),
        (contract.NoAudioGeneratedError("ended at once"), HeartMuLaRuntimeError, "another seed"),
        (RuntimeError("MPS backend out of memory (MPS allocated: 60 GB)"), HeartMuLaRuntimeError, "memory_mode='staged'"),
        (contract.PromptTooLongError("too long"), MusicRequestError, "too long"),
        (FileNotFoundError("model-00002-of-00004.safetensors"), ModelWeightsMissingError, "missing or unreadable"),
    ):
        runtime.raise_on_generate = error
        with pytest.raises(kind, match=needle):
            backend.generate_audio(request)
    runtime.raise_on_generate = None
    runtime.audio_override = np.full((2, 48000), np.nan, dtype=np.float32)
    with pytest.raises(HeartMuLaRuntimeError, match="non-finite audio"):
        backend.generate_audio(request)
    runtime.audio_override = np.zeros((1, 48000), dtype=np.float32)
    with pytest.raises(HeartMuLaRuntimeError, match="expected \\(2, samples\\)"):
        backend.generate_audio(request)


@pytest.mark.unit
def test_peak_scaling_and_shortfall_are_reported(layout):
    backend, runtimes = _backend(layout)
    backend.preload()
    runtimes[0].details = {"peak_scaling": 0.8, "peak_before_scaling": 1.25}
    asset = backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=1.0))
    assert "scaled by 0.8" in asset.metadata["notes"][0] and asset.metadata["runtime_details"]["peak_scaling"] == 0.8
    runtimes[0].details = {}
    runtimes[0].audio_override = np.zeros((2, 24000), dtype=np.float32)  # half the requested second
    asset = backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=1.0))
    assert "shorter_than_requested" in asset.metadata["warnings"] and asset.metadata["duration_s"] == 0.5


@pytest.mark.unit
def test_preload_unload_and_before_load_hook(layout):
    backend, runtimes = _backend(layout, memory_mode="staged", runtime_options={"check_finite": False})
    events = []
    backend.set_before_load(lambda: events.append("before"))
    backend.preload()
    (runtime,) = runtimes
    assert events == ["before"] and runtime.loads == 1
    assert runtime.options == {"memory_mode": "staged", "check_finite": False, "runtime": "auto", "device": "auto", "dtype": "auto"}
    backend.preload()
    assert runtime.loads == 1  # already loaded
    backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=1.0))
    assert events == ["before"]  # once
    backend.unload()
    assert runtime.unloads == 1 and backend.loaded_state() is None
    backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=1.0))
    assert len(runtimes) == 2  # a fresh runtime after unload


@pytest.mark.unit
def test_before_generate_sees_exactly_what_the_model_receives(layout):
    seen = []
    backend, _ = _backend(layout, before_generate=seen.append)
    backend.generate_audio(AudioGenerationRequest(prompt="Folk, Guitar", lyrics="Sing ME", duration_s=1.0, seed=3))
    (sent,) = seen
    assert sent["tags"] == "folk,guitar" and sent["lyrics"] == "sing me" and sent["settings"]["seed"] == 3


@pytest.mark.unit
def test_progress_callback_is_forwarded(layout):
    ticks = []
    backend, runtimes = _backend(layout, progress=lambda stage, done, total: ticks.append((stage, done, total)))
    backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=1.0))
    assert ticks == [("ar", 1, 1)] and runtimes[0].calls[0]["progress"] is not None


# --------------------------------------------------------------------------- the manager and the CLI


@pytest.mark.unit
def test_music_manager_decides_from_the_registry_block(layout):
    from abstractmusic import MusicManager

    backend, runtimes = _backend(layout)
    manager = MusicManager(backend=backend)
    asset = manager.generate_audio("pop", lyrics="hello", duration_s=1.0, seed=1, planning=False)
    assert asset.metadata["frames"] == 13 and runtimes[0].calls[0]["lyrics"] == "hello"
    assert (asset.metadata["model_id"], asset.metadata["model_id_source"]) == ("HeartMuLa/HeartMuLa-oss-3B-happy-new-year", "backend_default")
    with pytest.raises(MusicRequestError):
        manager.generate_audio("pop", negative_prompt="drums", duration_s=1.0, planning=False)
    with pytest.raises(MusicRequestError):  # the block says no tempo channel: refused before the backend
        manager.generate_audio("pop", bpm=120, duration_s=1.0, planning=False)
    assert len(runtimes[0].calls) == 1


@pytest.mark.unit
def test_cli_builds_the_heartmula_backend_from_its_flags(layout, tmp_path, monkeypatch):
    import abstractmusic.backends.heartmula as hm
    from abstractmusic import cli

    built = []
    original_init = hm.HeartMuLaBackend.__init__

    def init(self, *, config=None):
        config = hm.HeartMuLaBackendConfig(
            **{**{f: getattr(config, f) for f in config.__dataclass_fields__ if f != "model_id_source"},
               "model_id": str(layout / "model"), "codec_dir": str(layout / "codec"), "tokenizer_dir": str(layout / "tokenizer"),
               "runtime_factory": lambda s, **kw: FakeRuntime(s, **kw)}
        )
        built.append(config)
        original_init(self, config=config)

    monkeypatch.setattr(hm.HeartMuLaBackend, "__init__", init)
    out = tmp_path / "song.wav"
    meta = tmp_path / "song.json"
    code = cli.main(
        ["--backend", "heart", "--no-download", "--device", "cpu", "--dtype", "float32", "--memory-mode", "staged", "--duration", "2",
         "--steps", "4", "--guidance-scale", "2", "--allow-early-end", "--seed", "5", "--style", "dreamy",
         "t2m", "Pop, synth", "--lyrics", "la la", "--out", str(out), "--metadata-out", str(meta)]
    )
    assert code == 0 and out.is_file()
    (cfg,) = built
    assert (cfg.device, cfg.dtype, cfg.memory_mode, cfg.duration_s, cfg.codec_steps, cfg.guidance_scale, cfg.local_files_only) == (
        "cpu", "float32", "staged", 2.0, 4, 2.0, True
    )
    metadata = json.loads(meta.read_text())
    assert metadata["tags"] == "pop,synth,dreamy" and metadata["allow_early_end"] is True and metadata["seed"] == 5


@pytest.mark.unit
def test_cli_refuses_minimax_only_flags_for_heartmula(capsys):
    from abstractmusic import cli

    code = cli.main(["--backend", "heartmula", "--lm-bits", "8", "t2m", "pop", "--out", "x.wav"])
    assert code == 2 and "--lm-bits (8) does not apply to engine heartmula" in capsys.readouterr().err


@pytest.mark.unit
def test_music_manager_renders_a_composition_plan_into_lyrics_and_tags(layout):
    from abstractmusic import MusicManager

    backend, runtimes = _backend(layout)
    plan = {
        "positive_styles": ["Dreamy"],
        "sections": [
            {"name": "verse", "duration_ms": 8000, "lines": ["first line"]},
            {"name": "chorus", "duration_ms": 8000, "lines": ["hook"]},
        ],
    }
    asset = MusicManager(backend=backend).generate_audio("synth pop", composition_plan=plan, seed=1, planning=False)
    call = runtimes[0].calls[0]
    assert call["lyrics"] == "[verse]\nfirst line\n\n[chorus]\nhook"
    assert "dreamy" in call["tags"].split(",")
    assert call["settings"].duration_s == 16.0
    assert asset.metadata["duration_source"] == "composition_plan"
