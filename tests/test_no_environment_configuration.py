"""Owner rule: environment variables carry credentials only. Every retired configuration
variable, when still set, changes nothing, breaks nothing, and is named (CLI: one note line;
plugin: `ignored_environment` in results and provider records)."""

from __future__ import annotations

import io
import wave
from dataclasses import asdict

import pytest

from abstractmusic._retired_env import CREDENTIALS, RETIRED_ENV
from abstractmusic.types import GeneratedAsset

#: A value each variable would have acted on when it was still read.
VALUES = {
    "ABSTRACTMUSIC_BACKEND": "musicgen", "ABSTRACTMUSIC_MODEL_ID": "someone/other-model",
    "ABSTRACTMUSIC_DURATION_S": "7", "ABSTRACTMUSIC_TEXT_PLANNER": "off", "ABSTRACTMUSIC_VOCAL_LANGUAGE": "fr",
    "ABSTRACTMUSIC_ACESTEP_VOCAL_LANGUAGE": "fr", "ABSTRACTMUSIC_TORCH_DTYPE": "float32",
    "ABSTRACTMUSIC_TIMESIGNATURE": "3", "ABSTRACTMUSIC_STRUCTURE_PROMPT": "0", "ABSTRACTMUSIC_RUNTIME": "torch",
    "ABSTRACTMUSIC_REVISION": "abc123", "ABSTRACTMUSIC_PIPELINE_CLASS": "AudioLDMPipeline",
    "ABSTRACTMUSIC_MEMORY_MODE": "staged", "ABSTRACTMUSIC_KEYSCALE": "C major", "ABSTRACTMUSIC_INSTRUMENTAL": "1",
    "ABSTRACTMUSIC_FORMAT": "mp3", "ABSTRACTMUSIC_ENHANCE_PROMPT": "1", "ABSTRACTMUSIC_DEVICE": "cpu",
    "ABSTRACTMUSIC_COMPOSITION_MODE": "plan", "ABSTRACTMUSIC_BPM": "100", "ABSTRACTMUSIC_AUTO_LYRICS": "1",
    "ABSTRACTMUSIC_ACESTEP_SHIFT": "5", "ABSTRACTMUSIC_VERBOSE": "1", "ABSTRACTMUSIC_ACESTEP_VERBOSE": "1",
    "ABSTRACTMUSIC_PRINT_PLAN": "1", "ABSTRACTMUSIC_LOCAL_FILES_ONLY": "1", "ABSTRACTMUSIC_NUM_INFERENCE_STEPS": "3",
    "ABSTRACTMUSIC_GUIDANCE_SCALE": "9", "ABSTRACTMUSIC_LM_BITS": "8", "ABSTRACTMUSIC_ALLOW_EARLY_END": "1",
    "ABSTRACTMUSIC_STRUCTURE_FILL": "0", "ABSTRACTMUSIC_SILENCE_AFTER_SONG_END": "0", "ABSTRACTMUSIC_FADE_OUT_S": "3",
    "ABSTRACTMUSIC_ALLOW_CPU_RETRY": "1", "ACEMUSIC_BASE_URL": "http://localhost:9", "ELEVENLABS_BASE_URL": "http://localhost:9",
    "ELEVENLABS_MUSIC_MODEL": "other", "ELEVENLABS_MUSIC_OUTPUT_FORMAT": "mp3_22050_32", "ENABLE_TORCH_COMPILE": "1",
}  # fmt: skip


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))
    for name in [*RETIRED_ENV, *CREDENTIALS, "ABSTRACTMUSIC_MINIMAX_NUM_INFERENCE_STEPS"]:
        monkeypatch.delenv(name, raising=False)


def test_every_retired_variable_has_a_test_value():
    assert set(VALUES) == set(RETIRED_ENV)


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 80)
    return buf.getvalue()


def _cli_run(monkeypatch, tmp_path, capsys, engine: str):
    """What one CLI command builds and sends: (backend config, request fields, stderr)."""

    from abstractmusic import cli

    seen = {}
    real_make = cli._make_manager_from_args

    def make(args):
        mm = real_make(args)

        def record(request):
            seen["request"] = request
            return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"backend": mm.backend.backend_id})

        mm.backend.generate_audio = record
        seen["config"] = mm.backend._config
        return mm

    monkeypatch.setattr(cli, "_make_manager_from_args", make)
    code = cli.main(["--backend", engine, "t2m", "a calm piano piece", "--out", str(tmp_path / "o.wav")])
    err = capsys.readouterr().err
    request = seen.get("request")
    fields = None if request is None else (request.prompt, request.lyrics, request.vocal_language, request.duration_s,
                                           request.format, dict(request.extra))  # fmt: skip
    config = seen.get("config")
    config_view = None if config is None else {k: v for k, v in asdict(config).items() if not callable(v)}
    return code, config_view, fields, err


@pytest.mark.unit
@pytest.mark.parametrize("variable", sorted(RETIRED_ENV))
@pytest.mark.parametrize("engine", ["acestep", "minimax-music3"])
def test_cli_a_retired_variable_changes_nothing_and_is_named(monkeypatch, tmp_path, capsys, variable, engine):
    baseline = _cli_run(monkeypatch, tmp_path, capsys, engine)
    monkeypatch.setenv(variable, VALUES[variable])
    code, config, fields, err = _cli_run(monkeypatch, tmp_path, capsys, engine)
    assert (code, config, fields) == baseline[:3], f"{variable} changed the run"
    flag = RETIRED_ENV[variable][0]
    assert f"NOTE: ignored: {variable} (use {flag})" in err
    note = next(line for line in err.splitlines() if line.startswith("NOTE: ignored:"))
    assert VALUES[variable] not in note, "the value is never printed (it can carry a secret)"
    assert err.count("NOTE: ignored:") == 1


@pytest.mark.unit
@pytest.mark.parametrize("variable", sorted(RETIRED_ENV))
@pytest.mark.parametrize(
    "backend_id",
    ["abstractmusic:minimax-music3", "abstractmusic:acestep", "abstractmusic:elevenlabs-music", "abstractmusic:acemusic",
     "abstractmusic:stable-audio-3"],
)  # fmt: skip
def test_plugin_a_retired_variable_changes_nothing(monkeypatch, variable, backend_id):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    def build():
        registry = Registry()
        plugin.register(registry)
        cap = registry.factories[backend_id](type("Owner", (), {"config": {}})())
        return {k: v for k, v in asdict(cap._get_backend()._config).items() if not callable(v)}

    baseline = build()
    monkeypatch.setenv(variable, VALUES[variable])
    assert build() == baseline


@pytest.mark.unit
def test_plugin_names_ignored_variables_in_results_and_provider_records(monkeypatch):
    from abstractmusic import availability
    from abstractmusic.integrations import abstractcore_plugin as plugin
    from abstractmusic.model_capabilities import default_registry
    from abstractmusic.types import MusicBackendCapabilities

    class Backend:
        backend_id = "abstractmusic:minimax-music3"

        def get_capabilities(self):
            return MusicBackendCapabilities(
                model_id="MiniMaxAI/MiniMax-Music3", model_capabilities=default_registry().capabilities("MiniMaxAI/MiniMax-Music3")
            )

        def generate_audio(self, request):
            return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"backend": self.backend_id})

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    monkeypatch.setenv("ABSTRACTMUSIC_DEVICE", "cpu")
    registry = Registry()
    plugin.register(registry)
    cap = registry.factories["abstractmusic:minimax-music3"](type("Owner", (), {"config": {"music_backend_instance": Backend()}})())
    out = cap.t2m("x", planning=False)
    assert out.metadata["ignored_environment"] == [{"variable": "ABSTRACTMUSIC_DEVICE", "use": "music_device"}]
    availability.clear_probe_cache()
    details = cap.provider_details(task="text_to_music")
    assert all(d["metadata"]["ignored_environment"][0]["variable"] == "ABSTRACTMUSIC_DEVICE" for d in details)


@pytest.mark.unit
def test_credentials_still_come_from_the_environment(monkeypatch):
    from abstractmusic.cli import build_parser
    from abstractmusic.integrations import abstractcore_plugin as plugin

    monkeypatch.setenv("ACEMUSIC_API_KEY", "ace-key")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "eleven-key")
    args = build_parser().parse_args(["--backend", "acemusic", "t2m", "x"])
    assert (args.acemusic_api_key, args.elevenlabs_api_key) == ("ace-key", "eleven-key")

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    registry = Registry()
    plugin.register(registry)
    owner = type("Owner", (), {"config": {}})()
    assert registry.factories["abstractmusic:acemusic"](owner)._get_backend()._config.api_key == "ace-key"
    assert registry.factories["abstractmusic:elevenlabs-music"](owner)._get_backend()._config.api_key == "eleven-key"


@pytest.mark.unit
def test_no_configuration_is_read_from_the_environment_in_these_modules():
    """Only credentials and Hugging Face's own cache location may be read."""

    import re
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "abstractmusic"
    allowed = {"ACEMUSIC_API_KEY", "ELEVENLABS_API_KEY", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    for name in ("cli.py", "integrations/abstractcore_plugin.py", "music_manager.py", "prompt_planner.py",
                 "backends/minimax_music3.py"):  # fmt: skip
        text = (src / name).read_text()
        for call in re.findall(r"""_env\(\s*["']([A-Z0-9_]+)["']""", text) + re.findall(
            r"""_credential\(\s*["']([A-Z0-9_]+)["']""", text
        ):
            assert call in allowed, (name, call)
        assert "ABSTRACTMUSIC_" not in re.sub(r"#.*", "", text).replace("ignored: ABSTRACTMUSIC", ""), name


@pytest.mark.unit
def test_torch_compile_is_a_flag_and_a_host_key(monkeypatch, tmp_path, capsys):
    from abstractmusic import cli
    from abstractmusic.integrations import abstractcore_plugin as plugin

    args = cli.build_parser().parse_args(["--backend", "stable-audio-3", "t2m", "x", "--torch-compile"])
    assert cli._make_manager_from_args(args).backend._config.torch_compile is True
    assert cli.main(["--backend", "minimax", "t2m", "x", "--torch-compile", "--out", str(tmp_path / "o.wav")]) == 2
    assert "--torch-compile (True) does not apply to engine minimax-music3" in capsys.readouterr().err

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    registry = Registry()
    plugin.register(registry)
    owner = type("Owner", (), {"config": {"music_torch_compile": "yes"}})()
    assert registry.factories["abstractmusic:stable-audio-3"](owner)._get_backend()._config.torch_compile is True
    assert registry.factories["abstractmusic:stable-audio"](owner)._get_backend()._config.torch_compile is True
