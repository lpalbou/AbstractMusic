"""MOSS-SoundEffect v2.0 as a first-class AbstractMusic provider (sound effects).

Every test here runs on a fake runtime (no weights, no torch): the backend's contract with a
runtime is `MossSoundEffectRuntime` in `abstractmusic.runtimes.moss_soundeffect.contract`.
"""

from __future__ import annotations

import io
import json
import wave

import pytest

np = pytest.importorskip("numpy")

from abstractmusic.errors import ModelWeightsMissingError  # noqa: E402
from abstractmusic.prompt_planner import MusicRequestError  # noqa: E402
from abstractmusic.runtimes.moss_soundeffect import contract  # noqa: E402
from abstractmusic.types import AudioGenerationRequest  # noqa: E402

MODEL_ID = "OpenMOSS-Team/MOSS-SoundEffect-v2.0"


# --------------------------------------------------------------------------- fakes


class FakeRuntime:
    """Implements the runtime protocol; returns a quiet mono tone of the requested length."""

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
            "loaded_components": ["text_encoder", "dit", "vae"],
            "parameter_bytes": {"text_encoder": 3, "dit": 2, "vae": 1},
        }

    def generate(self, description, settings, progress=None):
        if self.raise_on_generate is not None:
            raise self.raise_on_generate
        self.calls.append({"description": description, "settings": settings, "progress": progress})
        if progress is not None:
            progress("encode", 1, 1)
            progress("diffusion", settings.steps, settings.steps)
            progress("vae", 1, 1)
        samples = settings.samples
        t = np.arange(samples, dtype=np.float32) / contract.SAMPLE_RATE_HZ
        tone = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        audio = tone[None, :] if self.audio_override is None else self.audio_override
        details = {"prompt": contract.build_prompt(description, settings.duration_s), "seed": settings.seed, "peak": 0.1}
        details.update(self.details)
        return contract.MossSoundEffectResult(
            audio=audio,
            sample_rate=contract.SAMPLE_RATE_HZ,
            frames=contract.FULL_FRAMES,
            runtime="fake",
            device="cpu",
            dtype="float32",
            timings={"encode": 0.2, "diffusion": 1.0, "vae": 0.3, "total": 1.5},
            details=details,
        )


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    """One token per whitespace-separated word."""

    def encode(self, text):
        return FakeEncoding([5] * len(str(text).split()))


@pytest.fixture(autouse=True)
def no_real_runtime_check(monkeypatch):
    import abstractmusic.backends.moss_soundeffect as mb

    monkeypatch.setattr(mb.MossSoundEffectBackend, "_check_runtime_installed", lambda self: None)
    monkeypatch.setattr(mb, "_load_tokenizer", lambda snapshot: FakeTokenizer())


@pytest.fixture
def layout(tmp_path):
    """A local directory laid out like the repository (placeholder files)."""

    root = tmp_path / "moss"
    for rel in contract.REQUIRED_FILES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0")
    return root


def _backend(layout, **config):
    from abstractmusic.backends.moss_soundeffect import MossSoundEffectBackend, MossSoundEffectBackendConfig

    runtimes = []

    def factory(snapshot, **kw):
        runtimes.append(FakeRuntime(snapshot, **kw))
        return runtimes[-1]

    cfg = MossSoundEffectBackendConfig(model_id=str(layout), runtime_factory=factory, **config)
    return MossSoundEffectBackend(config=cfg), runtimes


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
        ("model_id", "stabilityai/stable-audio-open-small", "runs OpenMOSS-Team/MOSS-SoundEffect-v2.0 only"),
        ("duration_s", 31, "duration_s must be between 0.1 and 30"),
        ("duration_s", 0.04, "duration_s must be between 0.1 and 30"),
        ("steps", 0, "steps must be an integer from 1 to 500"),
        ("steps", 501, "steps must be an integer from 1 to 500"),
        ("guidance_scale", 0.5, "guidance_scale must be between 1 and 20"),
        ("guidance_scale", 21, "guidance_scale must be between 1 and 20"),
        ("shift", 0.5, "shift must be between 1 and 20"),
        ("shift", 25, "shift must be between 1 and 20"),
    ],
)
def test_config_refuses_what_it_cannot_run(field, value, needle):
    from abstractmusic.backends.moss_soundeffect import MossSoundEffectBackendConfig

    with pytest.raises(ValueError, match=needle):
        MossSoundEffectBackendConfig(**{field: value})


@pytest.mark.unit
def test_config_defaults_and_canonical_model(tmp_path):
    from abstractmusic.backends.moss_soundeffect import MossSoundEffectBackendConfig

    cfg = MossSoundEffectBackendConfig()
    assert cfg.model_id == MODEL_ID and cfg.dtype == "auto" and cfg.local_files_only is True
    assert (cfg.duration_s, cfg.steps, cfg.guidance_scale, cfg.shift) == (10.0, 100, 4.0, 5.0)
    assert MossSoundEffectBackendConfig(model_id=MODEL_ID.lower(), dtype="bf16", device="mps:0").dtype == "bfloat16"
    assert MossSoundEffectBackendConfig(model_id=MODEL_ID.lower(), device="MPS").device == "mps"
    assert MossSoundEffectBackendConfig(device="cuda:1").device == "cuda:1"
    assert MossSoundEffectBackendConfig(model_id=str(tmp_path)).model_id == str(tmp_path)  # a local directory


@pytest.mark.unit
def test_capabilities_and_catalog_need_no_weights(tmp_path):
    from abstractmusic.backends.moss_soundeffect import MossSoundEffectBackend, MossSoundEffectBackendConfig

    backend = MossSoundEffectBackend(config=MossSoundEffectBackendConfig(cache_dir=str(tmp_path)))
    caps = backend.get_capabilities()
    assert caps.supported_tasks == ("text_to_audio",) and caps.output_formats == ("wav",)
    assert caps.supports_lyrics is False and caps.supports_negative_prompt is True and caps.supports_guidance_scale is True
    assert caps.license == "Apache-2.0" and caps.commercial_allowed is True and caps.sample_rates_hz == (48000,) and caps.max_duration_s == 30.0
    block = caps.model_capabilities
    assert block is not None and block.tasks == ("text_to_audio",) and block.output.default_duration_s == 10
    assert block.output.min_duration_s == 0.1 and block.output.max_duration_s == 30 and block.output.channels == 1
    assert block.controls.guidance_scale.support == "native" and block.controls.inference_steps.support == "native"
    assert block.inputs.negative_prompt.support == "native" and block.inputs.lyrics.support == "unsupported"
    assert block.controls.tempo.support == "unsupported" and block.controls.key.support == "unsupported"
    (model,) = backend.list_provider_models()
    assert model.id == MODEL_ID and model.raw["license"] == "Apache-2.0" and model.raw["languages"] == ["en", "zh"]
    assert model.raw["download_gb"] == 11.23 and model.raw["channels"] == 1 and model.capabilities == ("text_to_audio",)
    assert backend.list_provider_models(task="text_to_audio") == (model,)
    assert backend.list_provider_models(task="text_to_music") == ()
    assert backend.loaded_state() is None


# --------------------------------------------------------------------------- generation


@pytest.mark.unit
def test_a_sound_effect_request_writes_mono_wav_of_the_exact_length_with_metadata(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(AudioGenerationRequest(prompt="  A dog   barking loudly\nin a park. ", duration_s=4.0, seed=7))
    assert asset.mime_type == "audio/wav"
    assert _wav(asset.data) == (1, 48000, 192_000)
    (runtime,) = runtimes
    (call,) = runtime.calls
    assert call["description"] == "A dog barking loudly in a park."
    settings = call["settings"]
    assert (settings.duration_s, settings.seed, settings.steps, settings.guidance_scale, settings.shift, settings.negative_prompt) == (4.0, 7, 100, 4.0, 5.0, "")
    assert settings.samples == 192_000 and len(settings.sigmas) == 100 and settings.sigmas[0] == 1.0
    m = asset.metadata
    assert m["backend"] == "abstractmusic:moss-soundeffect" and m["model"] == str(layout)
    assert m["seed"] == 7 and m["seed_was_random"] is False and m["duration_s"] == 4.0 and m["requested_duration_s"] == 4.0
    assert m["rendered_duration_s"] == 30.0 and m["frames"] == 1500
    assert m["num_inference_steps"] == 100 and m["guidance_scale"] == 4.0 and m["shift"] == 5.0
    assert m["description"] == "A dog barking loudly in a park." and m["description_additions"] == ()
    assert m["prompt_sent"] == "A dog barking loudly in a park. duration: 4.0s" and m["negative_prompt"] == ""
    assert m["license"] == "Apache-2.0" and m["channels"] == 1 and m["sampling_rate"] == 48000
    assert m["text_tokens"] == {"prompt_tokens": 9, "negative_prompt_tokens": 0} and m["timings"]["total"] == 1.5
    assert m["runtime_details"]["peak"] == 0.1 and m["settings"]["duration_s"] == 4.0
    assert "warnings" not in m and "notes" not in m and "lyrics" not in m
    assert runtime.loads == 1 and "tokenizer" not in runtime.options  # an injected factory brings its own
    assert backend.loaded_state() == {"model": str(layout), "runtime": "fake", "components": ["text_encoder", "dit", "vae"], "size_bytes": 6}


@pytest.mark.unit
def test_random_seed_is_drawn_and_reported(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(AudioGenerationRequest(prompt="rain"))
    assert asset.metadata["seed_was_random"] is True
    assert asset.metadata["seed"] == runtimes[0].calls[0]["settings"].seed
    assert asset.metadata["duration_s"] == 10.0  # the config's default length


@pytest.mark.unit
def test_durations_are_rounded_to_a_tenth_of_a_second_and_said_so(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(AudioGenerationRequest(prompt="rain", duration_s=2.56))
    assert runtimes[0].calls[0]["settings"].duration_s == 2.56  # the runtime rounds when it writes the tag
    assert _wav(asset.data)[2] == 124_800  # 2.6 s
    assert asset.metadata["duration_s"] == 2.6 and asset.metadata["requested_duration_s"] == 2.56
    assert "2.56 s was rounded to 2.6 s" in asset.metadata["notes"][0] and "warnings" not in asset.metadata
    asset = backend.generate_audio(AudioGenerationRequest(prompt="rain", duration_s=10, extra={"seconds": 10}))
    assert asset.metadata["duration_s"] == 10.0  # seconds and duration_s agree: fine


@pytest.mark.unit
@pytest.mark.parametrize(
    "request_fields, needle",
    [
        ({"lyrics": "la la"}, "no lyrics input"),
        ({"composition_plan": {"sections": []}}, "no composition plan"),
        ({"format": "mp3"}, "writes WAV only"),
        ({"sample_rate": 44100}, "produces 48000 Hz"),
        ({"extra": {"min_duration_s": 1}}, "has one duration"),
        ({"extra": {"seconds": 12}, "duration_s": 11}, "disagree"),
        ({"extra": {"fade_out_s": 1}}, r"does not use the request field\(s\) fade_out_s"),
        ({"bpm": 120}, r"does not use the request field\(s\) bpm"),
        ({"vocal_language": "en"}, "no vocal-language input"),
        ({"negative_styles": ["drums"]}, r"does not use the request field\(s\) negative_styles"),
        ({"duration_s": 0.04}, "generates 0.1 to 30 s"),
        ({"duration_s": 31}, "generates 0.1 to 30 s"),
        ({"duration_s": "soon"}, "duration_s must be a number"),
        ({"seed": -1}, "seed must be a whole number"),
        ({"seed": 2**40}, "seed must be a whole number"),
        ({"seed": 1.5}, "seed must be a whole number"),
        ({"num_inference_steps": 0}, "steps must be an integer from 1 to 500"),
        ({"num_inference_steps": 501}, "steps must be an integer from 1 to 500"),
        ({"num_inference_steps": 2.5}, "must be a whole number"),
        ({"guidance_scale": 0.0}, "guidance_scale must be between 1 and 20"),
        ({"guidance_scale": float("nan")}, "guidance_scale must be finite"),
        ({"extra": {"shift": 0.5}}, "shift must be between 1 and 20"),
        ({"extra": {"shift": True}}, "shift must be a number"),
        ({"prompt": "   "}, "needs a description"),
        ({"positive_styles": 3}, "positive_styles must be a list"),
    ],
)
def test_requests_the_model_cannot_honour_are_refused_before_the_runtime(layout, request_fields, needle):
    backend, runtimes = _backend(layout)
    fields = {"prompt": "rain", "duration_s": 5.0}
    fields.update(request_fields)
    with pytest.raises(MusicRequestError, match=needle):
        backend.generate_audio(AudioGenerationRequest(**fields))
    assert runtimes == []  # refused before any runtime existed


@pytest.mark.unit
def test_request_fields_map_onto_the_runtime_settings(layout):
    backend, runtimes = _backend(layout, steps=50, guidance_scale=3.0, shift=3.0, duration_s=2.0)
    asset = backend.generate_audio(
        AudioGenerationRequest(
            prompt="glass shattering", num_inference_steps=8, guidance_scale=1.0, negative_prompt="  music,\u2019 speech ",
            extra={"shift": 7, "seconds": 3},
        )
    )
    s = runtimes[0].calls[0]["settings"]
    assert (s.duration_s, s.steps, s.guidance_scale, s.shift, s.negative_prompt) == (3.0, 8, 1.0, 7.0, "music,' speech")
    m = asset.metadata
    assert (m["num_inference_steps"], m["guidance_scale"], m["shift"], m["negative_prompt"]) == (8, 1.0, 7.0, "music,' speech")
    assert m["text_tokens"] == {"prompt_tokens": 4, "negative_prompt_tokens": 2}  # two words, "duration:", "3.0s"
    backend.generate_audio(AudioGenerationRequest(prompt="glass shattering"))
    s = runtimes[0].calls[1]["settings"]
    assert (s.duration_s, s.steps, s.guidance_scale, s.shift, s.negative_prompt) == (2.0, 50, 3.0, 3.0, "")  # the config's defaults


@pytest.mark.unit
def test_styles_are_appended_to_the_description(layout):
    backend, runtimes = _backend(layout)
    asset = backend.generate_audio(AudioGenerationRequest(prompt="footsteps on  gravel", duration_s=2.0, positive_styles=["Slow", "gravel", " "]))
    assert runtimes[0].calls[0]["description"] == "footsteps on gravel, Slow"
    assert asset.metadata["description_additions"] == ("Slow",) and asset.metadata["description"] == "footsteps on gravel, Slow"
    assert asset.metadata["prompt_sent"] == "footsteps on gravel, Slow duration: 2.0s"
    backend.generate_audio(AudioGenerationRequest(prompt="wind", duration_s=2.0, extra={"positive_styles": "howling; distant"}))
    assert runtimes[0].calls[1]["description"] == "wind, howling, distant"


@pytest.mark.unit
def test_text_lengths_are_checked_before_any_runtime_exists(layout):
    backend, runtimes = _backend(layout)
    with pytest.raises(MusicRequestError, match="reads at most 512"):
        backend.generate_audio(AudioGenerationRequest(prompt=" ".join(["word"] * 511), duration_s=2.0))  # + the duration tag's 3
    with pytest.raises(MusicRequestError, match="negative prompt is 600 tokens"):
        backend.generate_audio(AudioGenerationRequest(prompt="rain", negative_prompt=" ".join(["no"] * 600), duration_s=2.0))
    assert runtimes == []
    asset = backend.generate_audio(AudioGenerationRequest(prompt=" ".join(["word"] * 510), duration_s=2.0))
    assert asset.metadata["text_tokens"]["prompt_tokens"] == 512


@pytest.mark.unit
def test_missing_weights_raise_the_one_error_and_say_how_to_download(tmp_path):
    from abstractmusic.backends.moss_soundeffect import MossSoundEffectBackend, MossSoundEffectBackendConfig

    backend = MossSoundEffectBackend(config=MossSoundEffectBackendConfig(cache_dir=str(tmp_path), runtime_factory=lambda s, **kw: FakeRuntime(s, **kw)))
    with pytest.raises(ModelWeightsMissingError) as caught:
        backend.generate_audio(AudioGenerationRequest(prompt="rain", duration_s=2.0))
    message = str(caught.value)
    assert "11.23 GB" in message and "--download" in message and "abstractcore models download moss-soundeffect" in message
    assert caught.value.request_refused is True
    with pytest.raises(ModelWeightsMissingError):
        backend.preload()
    incomplete = tmp_path / "partial"
    (incomplete / "vae").mkdir(parents=True)
    (incomplete / "vae" / "config.json").write_text("{}")
    backend = MossSoundEffectBackend(config=MossSoundEffectBackendConfig(model_id=str(incomplete), runtime_factory=lambda s, **kw: FakeRuntime(s, **kw)))
    with pytest.raises(ModelWeightsMissingError, match="transformer/diffusion_pytorch_model.safetensors"):
        backend.preload()


@pytest.mark.unit
def test_runtime_failures_become_package_errors(layout):
    from abstractmusic.backends.moss_soundeffect import MossSoundEffectRuntimeError

    backend, runtimes = _backend(layout)
    backend.preload()
    (runtime,) = runtimes
    request = AudioGenerationRequest(prompt="rain", duration_s=2.0)
    for error, kind, needle in (
        (contract.NumericalError("diffusion", device="mps", dtype="bfloat16"), MossSoundEffectRuntimeError, "--dtype float32"),
        (RuntimeError("MPS backend out of memory (MPS allocated: 60 GB)"), MossSoundEffectRuntimeError, "ran out of memory"),
        (MemoryError(), MossSoundEffectRuntimeError, "ran out of memory"),
        (contract.PromptTooLongError(600, 512), MusicRequestError, "reads at most 512"),
        (contract.MossSoundEffectContractError("bad value"), MusicRequestError, "bad value"),
        (FileNotFoundError("vae/vae_128d_48k.pth"), ModelWeightsMissingError, "missing or unreadable"),
    ):
        runtime.raise_on_generate = error
        with pytest.raises(kind, match=needle):
            backend.generate_audio(request)
    runtime.raise_on_generate = None
    runtime.audio_override = np.full((1, 96_000), np.nan, dtype=np.float32)
    with pytest.raises(MossSoundEffectRuntimeError, match="non-finite audio"):
        backend.generate_audio(request)
    runtime.audio_override = np.zeros((2, 96_000), dtype=np.float32)
    with pytest.raises(MossSoundEffectRuntimeError, match=r"expected \(1, samples\)"):
        backend.generate_audio(request)


@pytest.mark.unit
def test_a_runtime_that_cannot_start_is_reported_with_its_device(layout):
    from abstractmusic.backends.moss_soundeffect import MossSoundEffectBackend, MossSoundEffectBackendConfig, MossSoundEffectRuntimeError

    def factory(snapshot, **kw):
        raise RuntimeError("MPS is not available")

    backend = MossSoundEffectBackend(config=MossSoundEffectBackendConfig(model_id=str(layout), device="mps", runtime_factory=factory))
    with pytest.raises(MossSoundEffectRuntimeError, match="Could not start the MOSS-SoundEffect runtime \\(device=mps"):
        backend.preload()


@pytest.mark.unit
def test_a_shorter_clip_than_requested_is_a_warning(layout):
    backend, runtimes = _backend(layout)
    backend.preload()
    runtimes[0].audio_override = np.zeros((1, 48_000), dtype=np.float32)  # one second for a two-second request
    asset = backend.generate_audio(AudioGenerationRequest(prompt="rain", duration_s=2.0))
    assert asset.metadata["warnings"] == ("duration_differs_from_request",) and asset.metadata["duration_s"] == 1.0
    assert "returned 1.000 s for a 2 s request" in asset.metadata["notes"][0]


@pytest.mark.unit
def test_preload_unload_and_before_load_hook(layout):
    backend, runtimes = _backend(layout, runtime_options={"check_finite": False})
    events = []
    backend.set_before_load(lambda: events.append("before"))
    backend.preload()
    (runtime,) = runtimes
    assert events == ["before"] and runtime.loads == 1
    assert runtime.options == {"check_finite": False, "runtime": "auto", "device": "auto", "dtype": "auto"}
    backend.preload()
    assert runtime.loads == 1  # already loaded
    backend.generate_audio(AudioGenerationRequest(prompt="rain", duration_s=2.0))
    assert events == ["before"]  # once
    backend.unload()
    assert runtime.unloads == 1 and backend.loaded_state() is None
    backend.generate_audio(AudioGenerationRequest(prompt="rain", duration_s=2.0))
    assert len(runtimes) == 2  # a fresh runtime after unload


@pytest.mark.unit
def test_before_generate_sees_exactly_what_the_model_receives(layout):
    seen = []
    backend, _ = _backend(layout, before_generate=seen.append)
    backend.generate_audio(AudioGenerationRequest(prompt="Car horn", duration_s=1.5, seed=3, negative_prompt="music"))
    (sent,) = seen
    assert sent["description"] == "Car horn" and sent["settings"]["seed"] == 3 and sent["settings"]["negative_prompt"] == "music"
    assert sent["settings"]["duration_s"] == 1.5


@pytest.mark.unit
def test_progress_callback_is_forwarded(layout):
    ticks = []
    backend, runtimes = _backend(layout, progress=lambda stage, done, total: ticks.append((stage, done, total)), steps=4)
    backend.generate_audio(AudioGenerationRequest(prompt="rain", duration_s=2.0))
    assert ticks == [("encode", 1, 1), ("diffusion", 4, 4), ("vae", 1, 1)] and runtimes[0].calls[0]["progress"] is not None


# --------------------------------------------------------------------------- the manager and the CLI


@pytest.mark.unit
def test_music_manager_decides_from_the_registry_block(layout):
    from abstractmusic import MusicManager

    backend, runtimes = _backend(layout)
    manager = MusicManager(backend=backend)
    asset = manager.generate_audio("a creaking wooden door", seed=1, negative_prompt="music", guidance_scale=6, planning=False)
    assert asset.metadata["task"] == "text_to_audio" and asset.metadata["task_source"] == "model_default"  # its only task
    assert (asset.metadata["model_id"], asset.metadata["model_id_source"]) == ("OpenMOSS-Team/MOSS-SoundEffect-v2.0", "backend_default")
    assert asset.metadata["duration_s"] == 10.0 and asset.metadata["duration_source"] == "model_default"
    settings = runtimes[0].calls[0]["settings"]
    assert (settings.negative_prompt, settings.guidance_scale, settings.seed) == ("music", 6.0, 1)
    asset = manager.generate_audio("a creaking wooden door", task="text_to_audio", duration_s=2, planning=False)
    assert asset.metadata["task_source"] == "request" and asset.metadata["duration_s"] == 2.0
    with pytest.raises(MusicRequestError):  # the block says no lyrics: refused before the backend
        manager.generate_audio("door", lyrics="hello", duration_s=2.0, planning=False)
    with pytest.raises(MusicRequestError):  # not a song model
        manager.generate_audio("door", task="text_to_music", duration_s=2.0, planning=False)
    with pytest.raises(MusicRequestError):  # above the model's maximum
        manager.generate_audio("door", duration_s=31.0, planning=False)
    with pytest.raises(MusicRequestError):  # no tempo control
        manager.generate_audio("door", bpm=120, duration_s=2.0, planning=False)
    assert len(runtimes[0].calls) == 2


@pytest.mark.unit
def test_cli_builds_the_moss_backend_from_its_flags(layout, tmp_path, monkeypatch, capsys):
    import abstractmusic.backends.moss_soundeffect as mb
    from abstractmusic import cli

    built = []
    original_init = mb.MossSoundEffectBackend.__init__

    def init(self, *, config=None):
        config = mb.MossSoundEffectBackendConfig(
            **{**{f: getattr(config, f) for f in config.__dataclass_fields__}, "model_id": str(layout),
               "runtime_factory": lambda s, **kw: FakeRuntime(s, **kw)}
        )
        built.append(config)
        original_init(self, config=config)

    monkeypatch.setattr(mb.MossSoundEffectBackend, "__init__", init)
    out = tmp_path / "sfx.wav"
    meta = tmp_path / "sfx.json"
    code = cli.main(
        ["--backend", "sfx", "--no-download", "--device", "cpu", "--dtype", "float32", "--duration", "3", "--steps", "8", "--shift", "4",
         "--guidance-scale", "2.5", "--seed", "5", "--style", "distant", "--negative", "music",
         "t2m", "Thunder rolling", "--out", str(out), "--metadata-out", str(meta)]
    )
    assert code == 0 and out.is_file() and _wav(out.read_bytes()) == (1, 48000, 144_000)
    (cfg,) = built
    assert (cfg.device, cfg.dtype, cfg.duration_s, cfg.steps, cfg.shift, cfg.local_files_only) == ("cpu", "float32", 3.0, 8, 4.0, True)
    metadata = json.loads(meta.read_text())
    assert metadata["description"] == "Thunder rolling, distant" and metadata["seed"] == 5 and metadata["negative_prompt"] == "music"
    assert metadata["duration_s"] == 3.0 and metadata["num_inference_steps"] == 8 and metadata["guidance_scale"] == 2.5 and metadata["shift"] == 4.0
    assert metadata["task"] == "text_to_audio" and metadata["backend"] == "abstractmusic:moss-soundeffect"
    assert "Generating" not in capsys.readouterr().err  # the length line is for the song engines


@pytest.mark.unit
def test_cli_refuses_other_engines_flags_and_songs_for_moss(capsys):
    from abstractmusic import cli

    code = cli.main(["--backend", "moss-soundeffect", "--lm-bits", "8", "t2m", "rain", "--out", "x.wav"])
    assert code == 2 and "--lm-bits (8) does not apply to engine moss-soundeffect" in capsys.readouterr().err
    code = cli.main(["--backend", "moss", "--vocal-language", "fr", "t2m", "rain", "--out", "x.wav"])
    assert code == 2 and "has no vocal-language input" in capsys.readouterr().err
    code = cli.main(["--backend", "moss", "--memory-mode", "staged", "t2m", "rain", "--out", "x.wav"])
    assert code == 2 and "does not apply to engine moss-soundeffect" in capsys.readouterr().err


@pytest.mark.unit
def test_the_engine_table_row_matches_the_backend():
    from abstractmusic.backends.moss_soundeffect import BACKEND_ID, MossSoundEffectBackend, MossSoundEffectBackendConfig
    from abstractmusic.engines import engine, load_backend, resolve_engine_name

    spec = engine("moss-soundeffect")
    assert spec.backend_id == BACKEND_ID and spec.in_plugin and spec.downloads == "explicit" and spec.default_model == "backend"
    assert resolve_engine_name("sfx") == (spec, None) and resolve_engine_name("moss") == (spec, None) and spec.config_prefix == "moss"
    assert set(spec.options) == {"device", "dtype", "download", "revision", "runtime", "shift"}
    assert spec.settings == {"steps": "steps", "guidance_scale": "guidance_scale"} and spec.request_extras == frozenset({"positive_styles", "shift"})
    assert spec.length_line is False and spec.native_lyrics is False and spec.sent_text == "caption"
    backend_cls, config_cls = load_backend(spec.name)
    assert backend_cls is MossSoundEffectBackend and config_cls is MossSoundEffectBackendConfig
