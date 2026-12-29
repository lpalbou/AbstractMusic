"""ACE-Step 1.5 (native layout) as a first-class AbstractMusic provider.

Every test here runs on a fake runtime (no weights, no torch): the backend's contract with a
runtime is `AceStep15Runtime` in `abstractmusic.runtimes.acestep15.contract`.
"""

from __future__ import annotations

import io
import json
import wave

import pytest

np = pytest.importorskip("numpy")

from abstractmusic.errors import ModelWeightsMissingError  # noqa: E402
from abstractmusic.prompt_planner import MusicRequestError  # noqa: E402
from abstractmusic.runtimes.acestep15 import contract  # noqa: E402
from abstractmusic.types import AudioGenerationRequest  # noqa: E402

MODEL_ID = "ACE-Step/Ace-Step1.5"


# --------------------------------------------------------------------------- fakes


class FakeRuntime:
    """Implements the runtime protocol; returns a quiet stereo tone of the requested length."""

    runtime_name = "fake"

    def __init__(self, snapshot, **options):
        self.snapshot = snapshot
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
        return {
            "runtime": "fake", "device": "cpu", "dtype": "float32",
            "loaded_components": ["text_encoder", "condition_encoder", "dit", "vae"],
            "parameter_bytes": {"text_encoder": 4, "condition_encoder": 3, "dit": 2, "vae": 1},
        }

    def generate(self, caption, lyrics, settings, progress=None):
        if self.raise_on_generate is not None:
            raise self.raise_on_generate
        self.calls.append({"caption": caption, "lyrics": lyrics, "settings": settings, "progress": progress})
        if progress is not None:
            progress("encode", 1, 1)
        samples = contract.target_samples(settings.duration_s)
        t = np.arange(samples, dtype=np.float32) / contract.SAMPLE_RATE_HZ
        tone = (0.1 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        audio = np.stack([tone, tone]) if self.audio_override is None else self.audio_override
        return contract.AceStep15Result(
            audio=audio,
            sample_rate=contract.SAMPLE_RATE_HZ,
            frames=settings.frames,
            runtime="fake",
            device="cpu",
            dtype="float32",
            timings={"encode": 0.2, "diffusion": 1.0, "vae": 0.3, "total": 1.5},
            details=dict(self.details),
        )


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    """One token per whitespace-separated word, then the end-of-text id."""

    def encode(self, text):
        return FakeEncoding([5] * len(str(text).split()) + [contract.END_OF_TEXT_ID])


@pytest.fixture(autouse=True)
def no_real_runtime_check(monkeypatch):
    import abstractmusic.backends.acestep15 as am

    monkeypatch.setattr(am.AceStep15Backend, "_check_runtime_installed", lambda self: None)
    monkeypatch.setattr(am, "_load_tokenizer", lambda snapshot: FakeTokenizer())


@pytest.fixture
def layout(tmp_path):
    """A local directory laid out like the repository (placeholder files)."""

    root = tmp_path / "acestep15"
    for rel in contract.REQUIRED_FILES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0")
    return root


def _backend(layout, **config):
    from abstractmusic.backends.acestep15 import AceStep15Backend, AceStep15BackendConfig

    runtimes = []

    def factory(snapshot, **kw):
        runtimes.append(FakeRuntime(snapshot, **kw))
        return runtimes[-1]

    cfg = AceStep15BackendConfig(model_id=str(layout), runtime_factory=factory, **config)
    return AceStep15Backend(config=cfg), runtimes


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
        ("model_id", "ACE-Step/acestep-v15-xl-turbo-diffusers", "runs ACE-Step/Ace-Step1.5 only"),
        ("duration_s", 601, "duration_s must be between 10 and 600"),
        ("duration_s", 5, "duration_s must be between 10 and 600"),
        ("steps", 0, "steps must be an integer from 1 to 20"),
        ("steps", 21, "steps must be an integer from 1 to 20"),
        ("shift", 2.5, "shift must be one of 1, 2, 3"),
        ("vocal_language", "klingon", "Unrecognised vocal language"),
    ],
)
def test_config_refuses_what_it_cannot_run(field, value, needle):
    from abstractmusic.backends.acestep15 import AceStep15BackendConfig

    with pytest.raises(ValueError, match=needle):
        AceStep15BackendConfig(**{field: value})


@pytest.mark.unit
def test_config_defaults_and_canonical_model(tmp_path):
    from abstractmusic.backends.acestep15 import AceStep15BackendConfig

    cfg = AceStep15BackendConfig()
    assert cfg.model_id == MODEL_ID and cfg.dtype == "auto" and cfg.local_files_only is True
    assert (cfg.duration_s, cfg.steps, cfg.shift, cfg.dcw, cfg.vocal_language) == (30.0, 8, 3.0, True, None)
    assert AceStep15BackendConfig(model_id=MODEL_ID.lower(), dtype="bf16", device="mps:0").dtype == "bfloat16"
    assert AceStep15BackendConfig(model_id="ACE-Music/Ace-Step1.5").model_id == MODEL_ID  # the redirected organisation
    assert AceStep15BackendConfig(model_id=str(tmp_path)).model_id == str(tmp_path)  # a local directory


@pytest.mark.unit
def test_capabilities_and_catalog_need_no_weights(tmp_path):
    from abstractmusic.backends.acestep15 import AceStep15Backend, AceStep15BackendConfig

    backend = AceStep15Backend(config=AceStep15BackendConfig(cache_dir=str(tmp_path)))
    caps = backend.get_capabilities()
    assert caps.supported_tasks == ("text_to_music",) and caps.output_formats == ("wav",)
    assert caps.supports_lyrics is True and caps.supports_negative_prompt is False and caps.supports_guidance_scale is False
    assert caps.license == "MIT" and caps.commercial_allowed is True and caps.sample_rates_hz == (48000,) and caps.max_duration_s == 600.0
    block = caps.model_capabilities
    assert block is not None and block.output.default_duration_s == 30 and block.controls.guidance_scale.support == "unsupported"
    assert block.controls.tempo.support == "native" and block.controls.key.support == "native"
    (model,) = backend.list_provider_models()
    assert model.id == MODEL_ID and model.raw["license"] == "MIT" and "fr" in model.raw["languages"] and model.raw["download_gb"] == 6.33
    assert backend.list_provider_models(task="text_to_audio") == ()
    assert backend.loaded_state() is None


# --------------------------------------------------------------------------- generation


@pytest.mark.unit
def test_a_song_request_writes_wav_of_the_exact_length_with_metadata(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(
        AudioGenerationRequest(prompt="Pop, Female Vocals; upbeat", lyrics="[Verse]\nHello World\r\n[Chorus]\nLa la", duration_s=10.0, seed=7)
    )
    assert asset.mime_type == "audio/wav"
    assert _wav(asset.data) == (2, 48000, 480_000)
    (runtime,) = runtimes
    (call,) = runtime.calls
    assert call["caption"] == "Pop, Female Vocals; upbeat"
    assert call["lyrics"] == "[Verse]\nHello World\n[Chorus]\nLa la"  # as written: the model reads the section tags
    settings = call["settings"]
    assert (settings.duration_s, settings.seed, settings.steps, settings.shift, settings.dcw) == (10.0, 7, 8, 3.0, True)
    assert settings.language == "en" and settings.frames == 250 and len(settings.timesteps) == 8
    m = asset.metadata
    assert m["backend"] == "abstractmusic:acestep15" and m["model"] == str(layout)
    assert m["seed"] == 7 and m["seed_was_random"] is False and m["duration_s"] == 10.0 and m["requested_duration_s"] == 10.0
    assert m["frames"] == 250 and m["num_inference_steps"] == 8 and m["guidance_scale"] == 1.0 and m["shift"] == 3.0 and m["dcw"] is True
    assert m["caption"] == "Pop, Female Vocals; upbeat" and m["lyrics_sent"].startswith("[Verse]") and m["instrumental"] is False
    assert m["license"] == "MIT" and m["channels"] == 2 and m["sampling_rate"] == 48000 and m["vocal_language"] == "en"
    assert m["text_tokens"] == {"caption_tokens": 35, "lyric_tokens": 12} and m["timings"]["total"] == 1.5
    assert "bpm" not in m and "warnings" not in m and "notes" not in m
    assert runtime.loads == 1 and "tokenizer" not in runtime.options  # an injected factory brings its own
    assert backend.loaded_state() == {
        "model": str(layout), "runtime": "fake", "components": ["text_encoder", "condition_encoder", "dit", "vae"], "size_bytes": 10,
    }


@pytest.mark.unit
def test_random_seed_is_drawn_and_reported(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(AudioGenerationRequest(prompt="jazz", duration_s=10.0))
    assert asset.metadata["seed_was_random"] is True
    assert asset.metadata["seed"] == runtimes[0].calls[0]["settings"].seed


@pytest.mark.unit
def test_instrumental_requests(layout):
    backend, runtimes = _backend(layout)
    for request in (
        AudioGenerationRequest(prompt="piano", duration_s=10.0),
        AudioGenerationRequest(prompt="piano", lyrics="[instrumental]", duration_s=10.0),
        AudioGenerationRequest(prompt="piano", duration_s=10.0, extra={"instrumental": True}),
        AudioGenerationRequest(prompt="piano", duration_s=10.0, lyrics="   ", extra={"instrumental": "yes"}),
    ):
        asset = backend.generate_audio(request)
        assert asset.metadata["instrumental"] is True and asset.metadata["lyrics"] is False
        assert asset.metadata["lyrics_sent"] == "[Instrumental]"
    assert all(call["lyrics"] == "[Instrumental]" for call in runtimes[0].calls)
    with pytest.raises(MusicRequestError, match="instrumental=True and lyrics were both given"):
        backend.generate_audio(AudioGenerationRequest(prompt="piano", lyrics="words to sing", duration_s=10.0, extra={"instrumental": True}))
    with pytest.raises(MusicRequestError, match="asks for generated lyrics"):
        backend.generate_audio(AudioGenerationRequest(prompt="piano", lyrics="auto", duration_s=10.0))


@pytest.mark.unit
@pytest.mark.parametrize(
    "request_fields, needle",
    [
        ({"negative_prompt": "drums"}, "no negative prompt"),
        ({"format": "mp3"}, "writes WAV only"),
        ({"sample_rate": 44100}, "produces 48000 Hz"),
        ({"guidance_scale": 3.0}, "guidance-distilled"),
        ({"extra": {"min_duration_s": 10}}, "has one duration"),
        ({"extra": {"seconds": 12}, "duration_s": 11}, "disagree"),
        ({"extra": {"fade_out_s": 1}}, r"does not use the request field\(s\) fade_out_s"),
        ({"duration_s": 5}, "generates 10 to 600 s"),
        ({"duration_s": 601}, "generates 10 to 600 s"),
        ({"seed": -1}, "seed must be a whole number"),
        ({"seed": 2**40}, "seed must be a whole number"),
        ({"num_inference_steps": 0}, "steps must be an integer from 1 to 20"),
        ({"num_inference_steps": 21}, "steps must be an integer from 1 to 20"),
        ({"num_inference_steps": 2.5}, "must be a whole number"),
        ({"extra": {"shift": 2.5}}, "shift must be one of 1, 2, 3"),
        ({"extra": {"dcw": "maybe"}}, "dcw"),
        ({"extra": {"bpm": 20}}, "bpm must be a whole number from 30 to 300"),
        ({"extra": {"keyscale": "H minor"}}, "Unrecognised key"),
        ({"extra": {"timesignature": 5}}, "Unrecognised time signature"),
        ({"prompt": "   "}, "needs a caption"),
        ({"vocal_language": "klingon"}, "Unrecognised vocal language"),
    ],
)
def test_requests_the_model_cannot_honour_are_refused_before_the_runtime(layout, request_fields, needle):
    backend, runtimes = _backend(layout)
    fields = {"prompt": "pop", "duration_s": 10.0}
    fields.update(request_fields)
    with pytest.raises(MusicRequestError, match=needle):
        backend.generate_audio(AudioGenerationRequest(**fields))
    assert runtimes == []  # refused before any runtime existed


@pytest.mark.unit
def test_request_fields_map_onto_the_runtime_settings(layout):
    backend, runtimes = _backend(layout, steps=6, shift=2.0, dcw=False, vocal_language="de")
    asset = backend.generate_audio(
        AudioGenerationRequest(
            prompt="pop", duration_s=12.0, num_inference_steps=4, guidance_scale=1.0, vocal_language="French",
            extra={"shift": 1, "dcw": True, "bpm": "120 bpm", "keyscale": "Am", "timesignature": "3/4", "seconds": 12},
        )
    )
    s = runtimes[0].calls[0]["settings"]
    assert (s.steps, s.shift, s.dcw, s.bpm, s.keyscale, s.timesignature, s.language) == (4, 1.0, True, 120, "A minor", 3, "fr")
    m = asset.metadata
    assert (m["bpm"], m["keyscale"], m["timesignature"], m["vocal_language"], m["shift"], m["dcw"]) == (120, "A minor", 3, "fr", 1.0, True)
    assert "# Metas\n- bpm: 120\n- timesignature: 3\n- keyscale: A minor\n- duration: 12 seconds\n" in contract.build_prompt(
        "pop", bpm=s.bpm, timesignature=s.timesignature, keyscale=s.keyscale, duration_s=s.duration_s
    )
    backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=12.0))
    s = runtimes[0].calls[1]["settings"]
    assert (s.steps, s.shift, s.dcw, s.bpm, s.language) == (6, 2.0, False, None, "de")  # the config's defaults


@pytest.mark.unit
def test_styles_are_appended_to_the_caption(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(
        AudioGenerationRequest(prompt="pop,  synth", duration_s=10.0, extra={"positive_styles": ["Dreamy", "Pop", " "]})
    )
    assert runtimes[0].calls[0]["caption"] == "pop, synth, Dreamy"
    assert asset.metadata["caption_additions"] == ("Dreamy",) and asset.metadata["caption"] == "pop, synth, Dreamy"
    backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=10.0, extra={"positive_styles": "lo-fi; chill"}))
    assert runtimes[0].calls[1]["caption"] == "pop, lo-fi, chill"
    with pytest.raises(MusicRequestError, match="positive_styles must be a list"):
        backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=10.0, extra={"positive_styles": 3}))


@pytest.mark.unit
def test_text_lengths_are_checked_before_any_runtime_exists(layout):
    backend, runtimes = _backend(layout)
    with pytest.raises(MusicRequestError, match="reads at most 2048"):
        backend.generate_audio(AudioGenerationRequest(prompt="pop", lyrics=" ".join(["la"] * 2100), duration_s=10.0))
    with pytest.raises(MusicRequestError, match="reads at most 256"):
        backend.generate_audio(AudioGenerationRequest(prompt=" ".join(["word"] * 300), duration_s=10.0))
    assert runtimes == []
    asset = backend.generate_audio(AudioGenerationRequest(prompt="pop", lyrics=" ".join(["la"] * 2000), duration_s=10.0))
    assert asset.metadata["text_tokens"]["lyric_tokens"] == 2006  # the header words, 2000 lyric words, the end-of-text id


@pytest.mark.unit
def test_missing_weights_raise_the_one_error_and_say_how_to_download(tmp_path):
    from abstractmusic.backends.acestep15 import AceStep15Backend, AceStep15BackendConfig

    backend = AceStep15Backend(config=AceStep15BackendConfig(cache_dir=str(tmp_path), runtime_factory=lambda s, **kw: FakeRuntime(s, **kw)))
    with pytest.raises(ModelWeightsMissingError) as caught:
        backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=10.0))
    message = str(caught.value)
    assert "6.33 GB" in message and "--download" in message and "abstractcore models download acestep15" in message
    assert caught.value.request_refused is True
    with pytest.raises(ModelWeightsMissingError):
        backend.preload()
    incomplete = tmp_path / "partial"
    (incomplete / "vae").mkdir(parents=True)
    (incomplete / "vae" / "config.json").write_text("{}")
    backend = AceStep15Backend(config=AceStep15BackendConfig(model_id=str(incomplete), runtime_factory=lambda s, **kw: FakeRuntime(s, **kw)))
    with pytest.raises(ModelWeightsMissingError, match="acestep-v15-turbo/model.safetensors"):
        backend.preload()


@pytest.mark.unit
def test_runtime_failures_become_package_errors(layout):
    from abstractmusic.backends.acestep15 import AceStep15RuntimeError

    backend, runtimes = _backend(layout)
    backend.preload()
    (runtime,) = runtimes
    request = AudioGenerationRequest(prompt="pop", duration_s=10.0)
    for error, kind, needle in (
        (contract.NumericalError("diffusion", device="mps", dtype="bfloat16"), AceStep15RuntimeError, "--dtype float32"),
        (RuntimeError("MPS backend out of memory (MPS allocated: 60 GB)"), AceStep15RuntimeError, "shorter duration"),
        (contract.PromptTooLongError("caption", 300, 256), MusicRequestError, "reads at most 256"),
        (contract.AceStep15ContractError("bad value"), MusicRequestError, "bad value"),
        (FileNotFoundError("vae/diffusion_pytorch_model.safetensors"), ModelWeightsMissingError, "missing or unreadable"),
    ):
        runtime.raise_on_generate = error
        with pytest.raises(kind, match=needle):
            backend.generate_audio(request)
    runtime.raise_on_generate = None
    runtime.audio_override = np.full((2, 480_000), np.nan, dtype=np.float32)
    with pytest.raises(AceStep15RuntimeError, match="non-finite audio"):
        backend.generate_audio(request)
    runtime.audio_override = np.zeros((1, 480_000), dtype=np.float32)
    with pytest.raises(AceStep15RuntimeError, match="expected \\(2, samples\\)"):
        backend.generate_audio(request)


@pytest.mark.unit
def test_normalisation_and_length_differences_are_reported(layout):
    backend, runtimes = _backend(layout)
    backend.preload()
    runtimes[0].details = {"peak_before_normalization": 1.25, "normalization_gain": 0.713}
    asset = backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=10.0))
    assert "peaked at 1.25 and was scaled by 0.713" in asset.metadata["notes"][0]
    assert asset.metadata["runtime_details"]["normalization_gain"] == 0.713 and "warnings" not in asset.metadata
    runtimes[0].details = {}
    runtimes[0].audio_override = np.zeros((2, 240_000), dtype=np.float32)  # half the requested ten seconds
    asset = backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=10.0))
    assert asset.metadata["warnings"] == ("duration_differs_from_request",) and asset.metadata["duration_s"] == 5.0


@pytest.mark.unit
def test_preload_unload_and_before_load_hook(layout):
    backend, runtimes = _backend(layout, runtime_options={"check_finite": False, "vae_chunk_frames": 128})
    events = []
    backend.set_before_load(lambda: events.append("before"))
    backend.preload()
    (runtime,) = runtimes
    assert events == ["before"] and runtime.loads == 1
    assert runtime.options == {"check_finite": False, "vae_chunk_frames": 128, "runtime": "auto", "device": "auto", "dtype": "auto"}
    backend.preload()
    assert runtime.loads == 1  # already loaded
    backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=10.0))
    assert events == ["before"]  # once
    backend.unload()
    assert runtime.unloads == 1 and backend.loaded_state() is None
    backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=10.0))
    assert len(runtimes) == 2  # a fresh runtime after unload


@pytest.mark.unit
def test_before_generate_sees_exactly_what_the_model_receives(layout):
    seen = []
    backend, _ = _backend(layout, before_generate=seen.append)
    backend.generate_audio(AudioGenerationRequest(prompt="Folk, Guitar", lyrics="Sing ME", duration_s=10.0, seed=3))
    (sent,) = seen
    assert sent["caption"] == "Folk, Guitar" and sent["lyrics"] == "Sing ME" and sent["settings"]["seed"] == 3


@pytest.mark.unit
def test_progress_callback_is_forwarded(layout):
    ticks = []
    backend, runtimes = _backend(layout, progress=lambda stage, done, total: ticks.append((stage, done, total)))
    backend.generate_audio(AudioGenerationRequest(prompt="pop", duration_s=10.0))
    assert ticks == [("encode", 1, 1)] and runtimes[0].calls[0]["progress"] is not None


# --------------------------------------------------------------------------- the manager and the CLI


@pytest.mark.unit
def test_music_manager_decides_from_the_registry_block(layout):
    from abstractmusic import MusicManager

    backend, runtimes = _backend(layout)
    manager = MusicManager(backend=backend)
    asset = manager.generate_audio("pop", lyrics="hello", duration_s=10.0, seed=1, bpm=120, keyscale="F# minor", timesignature="4/4", planning=False)
    assert asset.metadata["frames"] == 250 and runtimes[0].calls[0]["lyrics"] == "hello"
    assert (asset.metadata["model_id"], asset.metadata["model_id_source"]) == ("ACE-Step/Ace-Step1.5", "backend_default")
    settings = runtimes[0].calls[0]["settings"]
    assert (settings.bpm, settings.keyscale, settings.timesignature) == (120, "F# minor", 4)  # native controls reach the model
    with pytest.raises(MusicRequestError):
        manager.generate_audio("pop", negative_prompt="drums", duration_s=10.0, planning=False)
    with pytest.raises(MusicRequestError):  # the block says no guidance: refused before the backend
        manager.generate_audio("pop", guidance_scale=3.0, duration_s=10.0, planning=False)
    with pytest.raises(MusicRequestError):  # below the model's minimum
        manager.generate_audio("pop", duration_s=5.0, planning=False)
    assert len(runtimes[0].calls) == 1


@pytest.mark.unit
def test_cli_builds_the_acestep15_backend_from_its_flags(layout, tmp_path, monkeypatch, capsys):
    import abstractmusic.backends.acestep15 as am
    from abstractmusic import cli

    built = []
    original_init = am.AceStep15Backend.__init__

    def init(self, *, config=None):
        config = am.AceStep15BackendConfig(
            **{**{f: getattr(config, f) for f in config.__dataclass_fields__}, "model_id": str(layout),
               "runtime_factory": lambda s, **kw: FakeRuntime(s, **kw)}
        )
        built.append(config)
        original_init(self, config=config)

    monkeypatch.setattr(am.AceStep15Backend, "__init__", init)
    out = tmp_path / "song.wav"
    meta = tmp_path / "song.json"
    code = cli.main(
        ["--backend", "ace15", "--no-download", "--device", "cpu", "--dtype", "float32", "--duration", "12", "--steps", "4", "--shift", "2",
         "--seed", "5", "--style", "dreamy", "--bpm", "100", "--keyscale", "F# minor", "--timesignature", "3", "--vocal-language", "fr",
         "t2m", "Pop, synth", "--lyrics", "la la", "--out", str(out), "--metadata-out", str(meta)]
    )
    assert code == 0 and out.is_file()
    (cfg,) = built
    assert (cfg.device, cfg.dtype, cfg.duration_s, cfg.steps, cfg.shift, cfg.local_files_only) == ("cpu", "float32", 12.0, 4, 2.0, True)
    metadata = json.loads(meta.read_text())
    assert metadata["caption"] == "Pop, synth, dreamy" and metadata["lyrics_sent"] == "la la" and metadata["seed"] == 5
    assert (metadata["bpm"], metadata["keyscale"], metadata["timesignature"], metadata["vocal_language"], metadata["shift"]) == (100, "F# minor", 3, "fr", 2.0)
    assert metadata["duration_s"] == 12.0 and metadata["num_inference_steps"] == 4
    assert "Generating 12 s with acestep15 (--duration)." in capsys.readouterr().err


@pytest.mark.unit
def test_the_length_line_names_every_song_engine_and_no_other():
    from abstractmusic.cli import _duration_line, build_parser

    for engine in ("acestep15", "heartmula", "minimax-music3"):
        args = build_parser().parse_args(["--backend", engine, "t2m", "x"])
        assert _duration_line(args) == f"Generating 30 s with {engine} (default; --duration to change)."
    assert _duration_line(build_parser().parse_args(["--backend", "acestep", "t2m", "x"])) is None


@pytest.mark.unit
def test_cli_refuses_other_engines_flags_and_guidance_for_acestep15(capsys):
    from abstractmusic import cli

    code = cli.main(["--backend", "acestep15", "--lm-bits", "8", "t2m", "pop", "--out", "x.wav"])
    assert code == 2 and "--lm-bits (8) does not apply to engine acestep15" in capsys.readouterr().err
    code = cli.main(["--backend", "acestep15", "--memory-mode", "staged", "t2m", "pop", "--out", "x.wav"])
    assert code == 2 and "does not apply to engine acestep15" in capsys.readouterr().err


@pytest.mark.unit
def test_music_manager_renders_a_composition_plan_into_lyrics_caption_and_length(layout):
    from abstractmusic import MusicManager

    backend, runtimes = _backend(layout)
    plan = {
        "positive_styles": ["dreamy"],
        "sections": [
            {"name": "Verse", "duration_ms": 10000, "lines": ["first line"]},
            {"name": "Chorus", "duration_ms": 20000, "lines": ["hook"], "positive_styles": ["anthemic"]},
        ],
    }
    asset = MusicManager(backend=backend).generate_audio("synth pop", composition_plan=plan, seed=1, planning=False)
    call = runtimes[0].calls[0]
    assert call["lyrics"] == "[Verse]\nfirst line\n\n[Chorus]\nhook"
    assert call["caption"] == "synth pop, dreamy, anthemic"
    assert call["settings"].duration_s == 30.0
    assert asset.metadata["duration_source"] == "composition_plan"
    assert asset.metadata["composition_plan_rendered"]["positive_styles"] == ["dreamy", "anthemic"]
