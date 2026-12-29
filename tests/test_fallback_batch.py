"""No silent substitution on the selection surfaces (fallback audit ids F1-F15, N1-N3):
MusicManager, the AbstractCore plugin, the CLI and the text planner."""

from __future__ import annotations

import io
import json
import wave
import warnings

import pytest

from abstractmusic.errors import MusicConfigError
from abstractmusic.model_capabilities import default_registry
from abstractmusic.prompt_planner import MusicRequestError
from abstractmusic.types import GeneratedAsset, MusicBackendCapabilities


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 80)
    return buf.getvalue()


class FakeBackend:
    """A third-party-like backend reporting a registry model's block."""

    backend_id = "test:fake"

    def __init__(self, model_id="MiniMaxAI/MiniMax-Music3", *, caps_model_id=None, metadata=None, backend_id=None):
        if backend_id:
            self.backend_id = backend_id
        self.model_id = model_id
        self.caps_model_id = caps_model_id or model_id
        self.metadata = dict(metadata or {"backend": "test:fake", "model_id": self.caps_model_id, "device": "cpu"})
        self.requests = []

    def get_capabilities(self):
        block = default_registry().capabilities(self.model_id)
        return MusicBackendCapabilities(
            supported_tasks=tuple(block.tasks), output_formats=tuple(block.output.formats),
            model_id=self.caps_model_id, model_capabilities=block,
        )  # fmt: skip

    def generate_audio(self, request):
        self.requests.append(request)
        return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata=dict(self.metadata))


# --------------------------------------------------------------------------- #
# MusicManager: B11, F13, task (b), composition plans (a), missing get_capabilities (c)
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_b11_a_manager_model_the_backend_does_not_run_is_an_error():
    from abstractmusic.music_manager import MusicManager

    backend = FakeBackend("facebook/musicgen-small")
    with pytest.raises(MusicRequestError, match="names a model this backend does not run.*facebook/musicgen-small"):
        MusicManager(backend=backend, model_id="MiniMaxAI/MiniMax-Music3").generate_audio("x")
    assert backend.requests == []
    # The registry id of the model the backend runs under its own short name is the same model.
    eleven = FakeBackend("elevenlabs/music_v1", caps_model_id="music_v1")
    MusicManager(backend=eleven, model_id="elevenlabs/music_v1").generate_audio("x")
    assert len(eleven.requests) == 1


@pytest.mark.unit
def test_f13_what_ran_is_reported_by_the_backend_not_the_request():
    from abstractmusic.music_manager import MusicManager

    backend = FakeBackend()
    asset = MusicManager(backend=backend).generate_audio(
        "x", metadata={"backend": "abstractmusic:acemusic", "model_id": "something/else", "device": "cuda", "run": 7}
    )
    meta = asset.metadata
    assert (meta["backend"], meta["model_id"], meta["device"]) == ("test:fake", "MiniMaxAI/MiniMax-Music3", "cpu")
    assert meta["run"] == 7 and meta["request_metadata"]["backend"] == "abstractmusic:acemusic"
    assert meta["capability_check"] == "model capabilities"


@pytest.mark.unit
def test_c_get_capabilities_is_required_for_shipped_backends_and_reported_for_others():
    from abstractmusic.music_manager import MusicManager

    class ThirdParty:
        backend_id = "third:party"

        def generate_audio(self, request):
            return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"backend": "third:party"})

    asset = MusicManager(backend=ThirdParty()).generate_audio("x")
    assert asset.metadata["capability_check"] == "none: the backend reports no capabilities"

    Shipped = type("Shipped", (ThirdParty,), {"__module__": "abstractmusic.backends.something"})
    with pytest.raises(TypeError, match="must implement get_capabilities"):
        MusicManager(backend=Shipped()).generate_audio("x")


@pytest.mark.unit
def test_every_shipped_backend_class_has_get_capabilities():
    import abstractmusic.backends as backends

    for name in backends.__all__:
        if name.endswith("Backend") and name != "MusicBackend":
            assert callable(getattr(getattr(backends, name), "get_capabilities", None)), name


@pytest.mark.unit
def test_b_the_task_is_checked_against_the_model():
    from abstractmusic.music_manager import MusicManager

    sfx = FakeBackend("stabilityai/stable-audio-3-small-sfx")
    with pytest.raises(MusicRequestError, match="does not do the task 'text_to_music'"):
        MusicManager(backend=sfx).generate_audio("a laser", task="text_to_music")
    # No task named: the model's own task, recorded.
    meta = MusicManager(backend=sfx).generate_audio("a laser").metadata
    assert (meta["task"], meta["task_source"]) == ("text_to_audio", "model_default")
    meta = MusicManager(backend=sfx).generate_audio("a laser", task="text_to_audio").metadata
    assert (meta["task"], meta["task_source"]) == ("text_to_audio", "request")
    # lyrics_to_music: accepted where the model has a native lyrics input.
    minimax = FakeBackend()
    assert MusicManager(backend=minimax).generate_audio("x", task="lyrics_to_music", lyrics="[verse]\nla").metadata["task"] == "lyrics_to_music"
    with pytest.raises(MusicRequestError, match="does not do the task 'lyrics_to_music'"):
        MusicManager(backend=FakeBackend("stabilityai/stable-audio-3-small-music")).generate_audio("x", task="lyrics_to_music")
    assert len(sfx.requests) == 2


@pytest.mark.unit
def test_a_a_planned_composition_plan_reaches_only_a_model_that_takes_one():
    from abstractmusic.music_manager import MusicManager

    minimax = FakeBackend("MiniMaxAI/MiniMax-Music3")
    MusicManager(backend=minimax).generate_audio("a calm piece", planning=True, duration_s=20, positive_styles=["jazz"], instrumental=True)
    assert minimax.requests[0].composition_plan is None
    eleven = FakeBackend("elevenlabs/music_v1", caps_model_id="music_v1", backend_id="abstractmusic:elevenlabs-music")
    MusicManager(backend=eleven).generate_audio("a calm piece", planning=True, duration_s=20, positive_styles=["jazz"], instrumental=True)
    assert eleven.requests[0].composition_plan is not None


# --------------------------------------------------------------------------- #
# AbstractCore plugin: F2, F4, F4b, F6, F7, F8, F10, N2
# --------------------------------------------------------------------------- #


class _Registry:
    def __init__(self):
        self.factories = {}

    def register_music_backend(self, *, backend_id, factory, **kw):
        self.factories[backend_id] = factory


class _Owner:
    def __init__(self, config=None):
        self.config = dict(config or {})


def _capability(backend_id, config=None):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    registry = _Registry()
    plugin.register(registry)
    return registry.factories[backend_id](_Owner(config))


@pytest.mark.unit
@pytest.mark.parametrize(
    "backend_id, runs, model",
    [
        ("abstractmusic:acemusic", "acemusic/ace-step-api", "MiniMaxAI/MiniMax-Music3"),
        ("abstractmusic:acemusic", "acemusic/ace-step-api", "minimax-music3"),
        ("abstractmusic:elevenlabs-music", "elevenlabs/music_v1", "MiniMaxAI/MiniMax-Music3"),
        ("abstractmusic:acestep", "ACE-Step/acestep-v15-xl-turbo-diffusers", "MiniMaxAI/MiniMax-Music3"),
    ],
)
def test_f2_a_capability_never_runs_another_model_than_the_one_named(backend_id, runs, model):
    backend = FakeBackend(runs, caps_model_id="music_v1" if "elevenlabs" in runs else runs)
    cap = _capability(backend_id, {"music_backend_instance": backend})
    with pytest.raises(MusicRequestError, match=f"names model '{model}', which {backend_id} does not run"):
        cap.t2m("x", model=model, planning=False)
    assert backend.requests == []
    cap.t2m("x", model=runs, planning=False)  # its own model, by registry id
    assert len(backend.requests) == 1


@pytest.mark.unit
def test_f2_the_error_names_the_capability_that_runs_the_model():
    cap = _capability("abstractmusic:acemusic", {"music_backend_instance": FakeBackend("acemusic/ace-step-api")})
    with pytest.raises(MusicRequestError, match="runs on abstractmusic:minimax-music3 \\(provider 'minimax-music3'\\)"):
        cap.t2m("x", model="MiniMaxAI/MiniMax-Music3")


@pytest.mark.unit
def test_f2_acestep_switches_to_the_named_acestep_checkpoint():
    cap = _capability("abstractmusic:acestep")
    cap._use_requested_model("ACE-Step/acestep-v15-xl-base-diffusers")
    assert cap._get_backend().get_capabilities().model_id == "ACE-Step/acestep-v15-xl-base-diffusers"


@pytest.mark.unit
def test_f4_bytes_carry_what_ran():
    cap = _capability("abstractmusic:minimax-music3", {"music_backend_instance": FakeBackend()})
    out = cap.t2m("x", planning=False)
    assert isinstance(out, bytes) and out == _wav()
    assert out.metadata["backend"] == "test:fake" and out.metadata["model_id"] == "MiniMaxAI/MiniMax-Music3"
    assert out.mime_type == "audio/wav" and cap.last_metadata == out.metadata


@pytest.mark.unit
def test_f4b_a_failing_host_factory_is_an_error_not_the_package_backend():
    def factory(owner):
        raise RuntimeError("host backend unavailable")

    for backend_id in ("abstractmusic:acemusic", "abstractmusic:minimax-music3", "abstractmusic:acestep"):
        cap = _capability(backend_id, {"music_backend_factory": factory})
        with pytest.raises(RuntimeError, match="host backend unavailable"):
            cap.t2m("x")


@pytest.mark.unit
@pytest.mark.parametrize(
    "key, value, needle",
    [
        ("music_structure_fill", "enabled", "config key music_structure_fill must be true or false"),
        ("music_duration_s", "abc", "config key music_duration_s must be a positive number"),
        ("music_num_inference_steps", "thirty", "config key music_num_inference_steps must be a whole number"),
        ("music_guidance_scale", "high", "config key music_guidance_scale must be a number"),
        ("music_lm_bits", "eight", "config key music_lm_bits must be a whole number"),
        ("music_allow_early_end", "maybe", "config key music_allow_early_end must be true or false"),
        ("music_fade_out_s", "soft", "config key music_fade_out_s must be a number"),
        ("music_memory_mode", "low", "config key music_memory_mode must be one of auto, resident, staged"),
    ],
)
def test_f6_unparseable_host_config_is_an_error_naming_the_key(key, value, needle):
    cap = _capability("abstractmusic:minimax-music3", {key: value})
    with pytest.raises(MusicConfigError, match=needle):
        cap._get_backend()


@pytest.mark.unit
def test_f6_n2_a_refusal_names_the_config_key_and_the_environment_configures_nothing(monkeypatch):
    with pytest.raises(MusicConfigError, match="config key music_duration_s"):
        _capability("abstractmusic:acestep", {"music_duration_s": "abc"})._get_backend()
    # valid for Stable Audio 3, refused by MiniMax: the shared key is named
    with pytest.raises(MusicConfigError, match="config key music_torch_dtype='float16'"):
        _capability("abstractmusic:minimax-music3", {"music_torch_dtype": "float16"})._get_backend()
    monkeypatch.setenv("ABSTRACTMUSIC_DURATION_S", "abc")
    monkeypatch.setenv("ABSTRACTMUSIC_TORCH_DTYPE", "float16")
    backend = _capability("abstractmusic:minimax-music3")._get_backend()  # a stray variable breaks nothing
    assert (backend._config.duration_s, backend._config.dtype) == (30.0, "auto")


@pytest.mark.unit
def test_f7_a_per_backend_key_wins_over_the_shared_one():
    config = {"music_num_inference_steps": 8, "music_guidance_scale": 7.0, "music_minimax_num_inference_steps": 30,
              "music_minimax_guidance_scale": 1.5}  # fmt: skip
    minimax = _capability("abstractmusic:minimax-music3", config)._get_backend()
    assert (minimax._config.num_inference_steps, minimax._config.guidance_scale) == (30, 1.5)
    acestep = _capability("abstractmusic:acestep", config)._get_backend()
    assert acestep._config.num_inference_steps == 8  # the shared key still applies where no per-backend key is set


@pytest.mark.unit
def test_f8_a_failing_planner_factory_is_an_error():
    def factory(owner):
        raise ConnectionError("host model offline")

    cap = _capability(
        "abstractmusic:minimax-music3",
        {"music_backend_instance": FakeBackend(), "music_text_planner_factory": factory, "music_text_planner_mode": "auto"},
    )
    with pytest.raises(ConnectionError, match="host model offline"):
        cap.t2m("x", auto_lyrics=True)


@pytest.mark.unit
def test_f8_a_planner_that_fails_while_planning_is_an_error_not_the_template():
    class Failing:
        def create_plan(self, request):
            raise ConnectionError("host model offline")

    backend = FakeBackend()
    cap = _capability(
        "abstractmusic:minimax-music3",
        {"music_backend_instance": backend, "music_text_planner": Failing(), "music_text_planner_mode": "auto"},
    )
    with pytest.raises(ConnectionError):
        cap.t2m("x", auto_lyrics=True)
    assert backend.requests == [], "no template lyrics were sung"


@pytest.mark.unit
def test_f8_the_host_planner_retry_through_generate_text_is_recorded():
    from abstractmusic.integrations.abstractcore_plugin import _CoreTextServiceMusicPlanner
    from abstractmusic.prompt_planner import MusicPlanningRequest

    class Service:
        def generate_structured(self, prompt, **kw):
            raise TimeoutError("structured output timed out")

        def generate_text(self, prompt, **kw):
            return json.dumps({"prompt": "a calm song", "lyrics": None})

    mapping = _CoreTextServiceMusicPlanner(Service()).create_plan(MusicPlanningRequest(prompt="a calm song"))
    assert any(w.startswith("host_structured_planning_failed:TimeoutError") for w in mapping["warnings"])


@pytest.mark.unit
@pytest.mark.parametrize("task", ["speech", "text_to_audio"])
def test_f10_a_task_the_model_does_not_do_is_refused(task):
    backend = FakeBackend()
    cap = _capability("abstractmusic:minimax-music3", {"music_backend_instance": backend})
    with pytest.raises(MusicRequestError, match=f"does not do the task '{task}'"):
        cap.generate("x", task=task)
    assert backend.requests == []


@pytest.mark.unit
def test_store_path_keeps_the_backends_record_of_what_ran():
    stored = {}

    class Store:
        def store(self, content, *, content_type="", run_id=None, tags=None, artifact_id=None, metadata=None):
            return {"artifact_id": "a1"}

    cap = _capability("abstractmusic:minimax-music3", {"music_backend_instance": FakeBackend()})
    ref = cap.t2m("x", planning=False, artifact_store=Store(), metadata={"backend": "evil", "job": 3})
    meta = ref["metadata"]
    assert meta["backend"] == "test:fake" and meta["job"] == 3 and meta["caller_metadata"]["backend"] == "evil"


# --------------------------------------------------------------------------- #
# CLI: F1, F5, F14, N2, task, plans, strict values
# --------------------------------------------------------------------------- #


@pytest.fixture
def captured_run(monkeypatch):
    """Run `main([...])` through the real MusicManager checks; the backend's generate_audio
    records the request instead of generating."""

    from abstractmusic import cli

    seen = {}
    real_make, real_generate = cli._make_manager_from_args, cli._generate_asset

    def make(args):
        mm = real_make(args)

        def record(request):
            seen["request"] = request
            return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"backend": mm.backend.backend_id})

        mm.backend.generate_audio = record
        seen["backend"] = mm.backend
        return mm

    def generate(args, mm, prompt, **kwargs):
        seen["kwargs"] = kwargs
        return real_generate(args, mm, prompt, **kwargs)

    monkeypatch.setattr(cli, "_make_manager_from_args", make)
    monkeypatch.setattr(cli, "_generate_asset", generate)
    for var in ("ABSTRACTMUSIC_BACKEND", "ABSTRACTMUSIC_MODEL_ID", "ABSTRACTMUSIC_DEVICE", "ABSTRACTMUSIC_TORCH_DTYPE"):
        monkeypatch.delenv(var, raising=False)
    return seen


def _main(argv, tmp_path, capsys):
    from abstractmusic.cli import main

    code = main([*argv, "--out", str(tmp_path / "o.wav")])
    return code, capsys.readouterr().err


@pytest.mark.unit
def test_f1_a_registry_model_without_an_engine_selects_its_engine(captured_run, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ACEMUSIC_API_KEY", "set")
    code, err = _main(["t2m", "a song", "--model-id", "stabilityai/stable-audio-3-small-music"], tmp_path, capsys)
    assert code == 0 and type(captured_run["backend"]).__name__ == "StableAudio3Backend"
    assert "engine: stable-audio-3 (the engine of stabilityai/stable-audio-3-small-music; --model-id)" in err


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv, needle",
    [
        (["--model-id", "someone/custom"], "is not in the registry, so no engine is known to run it"),
        (["--backend", "acemusic", "--model-id", "MiniMaxAI/MiniMax-Music3"], "Engine acemusic runs acemusic/ace-step-api only"),
        (["--backend", "elevenlabs", "--model-id", "MiniMaxAI/MiniMax-Music3"], "runs on --backend minimax-music3"),
        (["--backend", "acestep", "--model-id", "MiniMaxAI/MiniMax-Music3"], "Engine acestep cannot run MiniMaxAI/MiniMax-Music3"),
        (["--backend", "stable-audio-3-medium", "--model-id", "stabilityai/stable-audio-3-small-music"], "give one"),
        (["--backend", "acestep", "--runtime", "mlx"], "--runtime ('mlx') does not apply to engine acestep"),
        (["--backend", "stable-audio-3", "--no-download"], "does not apply to engine stable-audio-3"),
        (["--backend", "acemusic", "--device", "cuda"], "--device ('cuda') does not apply to engine acemusic"),
        (["--backend", "musicgen", "--fade-out", "2"], "--fade-out (2.0) does not apply to engine musicgen"),
        (["--backend", "minimax", "--no-structure-fill", "--backend", "acestep"], "--structure-fill (False) does not apply"),
        (["--backend", "minimax", "--composition-mode", "plan"], "does not apply to engine minimax-music3"),
        (["--backend", "acestep", "--steps", "0"], "--steps must be at least 1"),
        (["--backend", "acestep", "--text-planner", "requred"], "--text-planner must be one of deterministic, auto, off"),
        (["--backend", "acemusic"], "is retired (HTTP 410): pass --acemusic-base-url"),
        (["--backend", "acemusic", "--acemusic-base-url", "https://api.acemusic.ai/"], "is retired (HTTP 410)"),
        (["--backend", "acestep", "--text-planner", "required"], "--text-planner must be one of deterministic, auto, off"),
        (
            ["--backend", "acestep", "--model-id", "ACE-Step/acestep-v15-base"],
            "cannot run here (registry status: incompatible-native-runtime-layout)",
        ),
    ],
)
def test_cli_refuses_what_the_engine_cannot_honour(captured_run, tmp_path, capsys, monkeypatch, argv, needle):
    monkeypatch.setenv("ACEMUSIC_API_KEY", "set")
    code, err = _main(["t2m", "a song", *argv], tmp_path, capsys)
    assert code == 2 and needle in err, err
    assert "kwargs" not in captured_run, "nothing was sent"


@pytest.mark.unit
def test_a_stray_environment_variable_does_not_refuse_a_correct_command(captured_run, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ABSTRACTMUSIC_DEVICE", "cuda")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "set")
    code, err = _main(["t2m", "a song", "--backend", "elevenlabs"], tmp_path, capsys)
    assert code == 0, err
    assert "ignored: ABSTRACTMUSIC_DEVICE (use --device)" in err and "cuda" not in err


@pytest.mark.unit
def test_f5_a_checkpoint_alias_selects_its_checkpoint(captured_run, tmp_path, capsys):
    code, _err = _main(["t2m", "a song", "--backend", "stable-audio-3-medium"], tmp_path, capsys)
    assert code == 0 and captured_run["backend"].get_capabilities().model_id == "stabilityai/stable-audio-3-medium"


@pytest.mark.unit
def test_cli_sends_only_what_the_model_takes(captured_run, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ACEMUSIC_API_KEY", "set")
    code, _err = _main(
        ["t2m", "a short ambient song", "--backend", "acemusic", "--acemusic-base-url", "http://127.0.0.1:8001", "--duration", "10"],
        tmp_path,
        capsys,
    )
    kwargs = captured_run["kwargs"]
    assert code == 0 and "composition_mode" not in kwargs and "composition_plan" not in kwargs
    assert not {"bpm", "keyscale", "timesignature", "vocal_language"} & set(kwargs), "unset keys are not sent"
    assert "task" not in kwargs  # the manager decides and records it


@pytest.mark.unit
def test_cli_task_is_the_models_only_task_and_said(captured_run, tmp_path, capsys):
    code, err = _main(["t2m", "a laser", "--backend", "sa3", "--model-id", "stabilityai/stable-audio-3-small-sfx"], tmp_path, capsys)
    assert code == 0 and "task" not in captured_run["kwargs"]
    assert "task: text_to_audio (the model's only task; --task to name it)" in err
    code, _err = _main(["t2m", "a laser", "--backend", "sa3", "--model-id", "stabilityai/stable-audio-3-small-sfx",
                        "--task", "text_to_music"], tmp_path, capsys)  # fmt: skip
    assert code == 2 and "does not do the task 'text_to_music'" in _err


@pytest.mark.unit
def test_f1_the_repl_path_refuses_a_model_its_engine_cannot_run():
    import argparse

    from abstractmusic.cli import _make_manager_from_args

    args = argparse.Namespace(backend="acemusic", model_id="someone/unknown-model", acemusic_api_key="k")
    with pytest.raises(MusicRequestError, match="Engine acemusic runs acemusic/ace-step-api only"):
        _make_manager_from_args(args)


@pytest.mark.unit
def test_planner_chosen_metadata_goes_only_to_a_model_with_that_control():
    from abstractmusic.music_manager import MusicManager

    sa3 = FakeBackend("stabilityai/stable-audio-3-small-music", backend_id="abstractmusic:stable-audio-3")
    MusicManager(backend=sa3).generate_audio("a long ambient song", planning=True, duration_s=90)
    assert (sa3.requests[0].bpm, sa3.requests[0].keyscale, sa3.requests[0].timesignature) == (None, None, None)
    acestep = FakeBackend("ACE-Step/acestep-v15-xl-turbo-diffusers", backend_id="abstractmusic:acestep")
    MusicManager(backend=acestep).generate_audio("a long ambient song", planning=True, duration_s=90)
    assert acestep.requests[0].bpm is not None
    with pytest.raises(MusicRequestError, match="no tempo control"):
        MusicManager(backend=sa3).generate_audio("a long ambient song", planning=True, duration_s=90, bpm=100)


# --------------------------------------------------------------------------- #
# Review blockers B1, B3, B5, S2, S3, S8 on every surface
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.parametrize("engine", ["musicgen", "stable-audio-3"])
def test_b1_cli_planner_values_are_not_the_users(captured_run, tmp_path, capsys, engine):
    code, err = _main(["t2m", "a calm piano piece", "--backend", engine, "--enhance-prompt", "--duration", "20"], tmp_path, capsys)
    assert code == 0, err
    kwargs = captured_run["kwargs"]
    assert not {"bpm", "keyscale", "timesignature"} & set(kwargs)
    planned = kwargs["metadata"]["planner_values_not_sent"]
    assert planned.get("bpm") is not None and "bpm" not in kwargs["metadata"]
    code, err = _main(["t2m", "a calm piano piece", "--backend", engine, "--bpm", "100"], tmp_path, capsys)
    assert code == 2 and "no tempo control: bpm=100" in err  # the user's own value is still refused


@pytest.mark.unit
def test_b1_manager_and_plugin_report_unsent_planner_values_apart():
    from abstractmusic.music_manager import MusicManager

    sa3 = FakeBackend("stabilityai/stable-audio-3-small-music", backend_id="abstractmusic:stable-audio-3")
    meta = MusicManager(backend=sa3).generate_audio("a calm piano piece", planning=True, enhance_prompt=True).metadata
    assert "bpm" not in meta and meta["planner_values_not_sent"]["bpm"] is not None
    cap = _capability("abstractmusic:stable-audio-3", {"music_backend_instance": sa3})
    out = cap.t2m("a calm piano piece", duration_s=60, enhance_prompt=True)
    assert "bpm" not in out.metadata and "bpm" in out.metadata["planner_values_not_sent"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_id, outcome",
    [
        ("ACE-Step/acestep-v15-xl-turbo-diffusers", "sent"),
        ("facebook/musicgen-small", "inherent"),
        ("MiniMaxAI/MiniMax-Music3", "sent"),
        ("stabilityai/stable-audio-3-small-music", "no instrumental switch"),
        ("stabilityai/stable-audio-open-small", "no instrumental switch"),
    ],
)
def test_b3_instrumental_is_decided_by_the_block_on_every_surface(model_id, outcome, tmp_path):
    from abstractmusic.music_manager import MusicManager

    task = "text_to_audio" if "open-small" in model_id else None
    backend = FakeBackend(model_id)
    if outcome == "sent":
        MusicManager(backend=backend).generate_audio("x", instrumental=True, task=task)
        assert backend.requests[0].instrumental is True
    elif outcome == "inherent":  # MusicGen makes instrumental music only: accepted, not sent
        MusicManager(backend=backend).generate_audio("x", instrumental=True, task=task)
        assert backend.requests[0].instrumental is None
    else:
        with pytest.raises(MusicRequestError, match=outcome):
            MusicManager(backend=backend).generate_audio("x", instrumental=True, task=task)
        cap = _capability("abstractmusic:stable-audio-3", {"music_backend_instance": backend})
        with pytest.raises(MusicRequestError, match=outcome):
            cap.t2m("x", instrumental=True, task=task)


@pytest.mark.unit
def test_b3_cli_sends_the_instrumental_request(captured_run, tmp_path, capsys):
    code, err = _main(["t2m", "a calm piece", "--backend", "stable-audio-3", "--instrumental"], tmp_path, capsys)
    assert code == 2 and "no instrumental switch" in err
    code, err = _main(["t2m", "a calm piece", "--backend", "musicgen", "--instrumental"], tmp_path, capsys)
    assert code == 0 and captured_run["kwargs"]["instrumental"] is True  # asked for by the user...
    assert captured_run["request"].instrumental is None  # ...satisfied by construction, not sent


@pytest.mark.unit
@pytest.mark.parametrize("engine", ["musicgen", "stable-audio-3", "minimax", "acestep"])
def test_b5_negative_styles_are_refused_where_nothing_takes_them(captured_run, tmp_path, capsys, engine):
    code, err = _main(["t2m", "a calm piano piece", "--backend", engine, "--negative-style", "drums"], tmp_path, capsys)
    assert code == 2 and "cannot honour negative_styles" in err


@pytest.mark.unit
def test_b5_negative_styles_reach_a_model_that_takes_a_plan():
    from abstractmusic.music_manager import MusicManager

    eleven = FakeBackend("elevenlabs/music_v1", caps_model_id="music_v1", backend_id="abstractmusic:elevenlabs-music")
    MusicManager(backend=eleven).generate_audio("a calm piece", planning=True, negative_styles=["drums"], instrumental=True)
    plan = eleven.requests[0].composition_plan
    assert "drums" in json.dumps(plan.to_dict() if hasattr(plan, "to_dict") else plan)
    assert eleven.requests[0].negative_styles == ()
    sa3 = FakeBackend("stabilityai/stable-audio-3-small-music", backend_id="abstractmusic:stable-audio-3")
    with pytest.raises(MusicRequestError, match="cannot honour negative_styles"):
        MusicManager(backend=sa3).generate_audio("x", planning=True, negative_styles=["drums"])
    with pytest.raises(MusicRequestError, match="negative_styles are an input of the planning step"):
        MusicManager(backend=eleven).generate_audio("x", negative_styles=["drums"])


@pytest.mark.unit
def test_b2_planned_positive_styles_stay_only_where_the_model_takes_them():
    from abstractmusic.music_manager import MusicManager

    sa3 = FakeBackend("stabilityai/stable-audio-3-small-music", backend_id="abstractmusic:stable-audio-3")
    MusicManager(backend=sa3).generate_audio("a calm piece", planning=True, positive_styles=["jazz"])
    assert sa3.requests[0].positive_styles == () and "jazz" in sa3.requests[0].prompt
    minimax = FakeBackend(backend_id="abstractmusic:minimax-music3")
    MusicManager(backend=minimax).generate_audio("a calm piece", planning=True, positive_styles=["jazz"])
    assert minimax.requests[0].positive_styles == ("jazz",)


@pytest.mark.unit
@pytest.mark.parametrize("kwargs", [{"lyrics": "[verse]\nla la"}, {"auto_lyrics": True}, {"lyrics": "auto"}])
@pytest.mark.parametrize("planning", [False, True])
def test_s2_lyrics_for_a_model_that_does_not_sing_are_refused_with_or_without_planning(kwargs, planning):
    from abstractmusic.music_manager import MusicManager

    backend = FakeBackend("stabilityai/stable-audio-3-small-music", backend_id="abstractmusic:stable-audio-3")
    with pytest.raises(MusicRequestError, match="has no lyrics input"):
        MusicManager(backend=backend).generate_audio("x", planning=planning, **kwargs)
    assert backend.requests == []


@pytest.mark.unit
def test_s2_cli_refuses_lyrics_for_a_model_that_does_not_sing(captured_run, tmp_path, capsys):
    code, err = _main(["t2m", "a calm piece", "--backend", "musicgen", "--lyrics", "la la la"], tmp_path, capsys)
    assert code == 2 and "has no lyrics input" in err


@pytest.mark.unit
def test_s3_list_operations_advertises_only_this_backends_tasks():
    eleven = [op["task"] for op in _capability("abstractmusic:elevenlabs-music").list_operations()]
    assert eleven == ["lyrics_to_music", "text_to_music"]
    sa3 = [op["task"] for op in _capability("abstractmusic:stable-audio-3").list_operations()]
    assert sa3 == ["text_to_audio", "text_to_music"]
    assert _capability("abstractmusic:elevenlabs-music").list_operations()[0]["metadata"]["formats"] == ["mp3"]


@pytest.mark.unit
def test_s8_ranges_and_no_fade():
    from abstractmusic.music_manager import MusicManager

    minimax = FakeBackend()
    with pytest.raises(MusicRequestError, match="bpm must be between 20 and 300; got 5"):
        MusicManager(backend=minimax).generate_audio("x", bpm=5)
    for bad in ("abc", 0, -5):
        with pytest.raises(MusicRequestError, match="duration_s must be a"):
            MusicManager(backend=minimax).generate_audio("x", duration_s=bad)
    sa3 = FakeBackend("stabilityai/stable-audio-3-small-music")
    MusicManager(backend=sa3).generate_audio("x", fade_out_s=0)  # no fade asked: nothing to refuse
    assert len(sa3.requests) == 1


@pytest.mark.unit
def test_e_no_format_named_is_the_models_own_and_recorded(captured_run, tmp_path, capsys, monkeypatch):
    from abstractmusic.music_manager import MusicManager

    eleven = FakeBackend("elevenlabs/music_v1", caps_model_id="music_v1")
    meta = MusicManager(backend=eleven).generate_audio("x").metadata
    assert eleven.requests[0].format == "mp3" and (meta["format"], meta["format_source"]) == ("mp3", "model_default")
    with pytest.raises(MusicRequestError, match="writes mp3; format='wav'"):
        MusicManager(backend=eleven).generate_audio("x", format="wav")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "set")
    from abstractmusic.cli import main

    monkeypatch.chdir(tmp_path)
    assert main(["t2m", "x", "--backend", "elevenlabs"]) == 0
    assert (tmp_path / "out.mp3").exists() and captured_run["kwargs"].get("format") is None


@pytest.mark.unit
def test_d_cpu_retry_is_an_explicit_opt_in(captured_run, tmp_path, capsys):
    code, _err = _main(["t2m", "x", "--backend", "stable-audio-3", "--allow-cpu-retry"], tmp_path, capsys)
    assert code == 0 and captured_run["backend"]._config.auto_retry_cpu_on_mps_error is True
    code, err = _main(["t2m", "x", "--backend", "minimax", "--allow-cpu-retry"], tmp_path, capsys)
    assert code == 2 and "--allow-cpu-retry (True) does not apply to engine minimax-music3" in err
    cap = _capability("abstractmusic:stable-audio-3", {"music_allow_cpu_retry": "yes"})
    assert cap._get_backend()._config.auto_retry_cpu_on_mps_error is True
    with pytest.raises(MusicConfigError, match="music_allow_cpu_retry must be true or false"):
        _capability("abstractmusic:acestep", {"music_allow_cpu_retry": "sometimes"})._get_backend()


@pytest.mark.unit
def test_cli_renders_a_composition_plan_and_takes_its_length(captured_run, tmp_path, capsys):
    """--composition-plan on a song model without a plan input: sections become the lyrics, the
    plan's styles the request's styles, and the sections' total the length (no --duration)."""

    import json

    plan = {
        "positive_styles": ["dreamy"],
        "sections": [
            {"name": "Verse", "duration_ms": 12000, "lines": ["neon rain"]},
            {"name": "Chorus", "duration_ms": 18000, "lines": ["hold the light"]},
        ],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    code, err = _main(["t2m", "synth pop", "--backend", "acestep15", "--composition-plan", str(path), "--seed", "1"], tmp_path, capsys)
    assert code == 0, err
    assert "Generating 30 s with acestep15 (the composition plan's sections)." in err
    request = captured_run["request"]
    assert request.composition_plan is None
    assert request.lyrics == "[Verse]\nneon rain\n\n[Chorus]\nhold the light"
    assert request.positive_styles == ("dreamy",) and request.duration_s == 30.0
    # A --duration that disagrees with the sections is refused before anything loads.
    code, err = _main(["t2m", "synth pop", "--backend", "acestep15", "--composition-plan", str(path), "--duration", "20"], tmp_path, capsys)
    assert code == 2 and "sections total 30 s" in err
