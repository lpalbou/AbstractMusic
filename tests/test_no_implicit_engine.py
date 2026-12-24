"""The hosted ACE Music API is retired (HTTP 410): no implicit engine in the CLI, the
lowest plugin priority for `acemusic`, 410 never read as available, format defaults that
are the model's or the backend's own, and every generation setting's source recorded."""

from __future__ import annotations

import io
import urllib.error
import wave

import pytest

from abstractmusic import availability as _availability
from abstractmusic.types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities

#: The real probe (conftest replaces it with a no-network stub for every test).
_REAL_PROBE = _availability.probe_endpoint


@pytest.fixture(autouse=True)
def no_network_and_no_default(monkeypatch):
    import urllib.request

    def refuse(*args, **kwargs):
        raise AssertionError("no network request is allowed here")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    for var in ("ABSTRACTMUSIC_BACKEND", "ABSTRACTMUSIC_MODEL_ID", "ACEMUSIC_API_KEY", "ACEMUSIC_BASE_URL",
                "ELEVENLABS_API_KEY", "ELEVENLABS_BASE_URL", "ABSTRACTMUSIC_DEVICE", "ABSTRACTMUSIC_TORCH_DTYPE"):  # fmt: skip
        monkeypatch.delenv(var, raising=False)


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 80)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# 1. CLI: no implicit engine
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.parametrize("argv", [["t2m", "a calm piano piece"], ["repl"], ["cli"]])
def test_no_engine_named_is_a_usage_error_listing_the_engines(capsys, argv):
    from abstractmusic.cli import SUPPORTED_BACKENDS, main

    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "No engine selected" in err and "ABSTRACTMUSIC_BACKEND" not in err  # no variable selects an engine
    for engine in SUPPORTED_BACKENDS:
        assert f"{engine}: " in err
    assert "acemusic: not usable (the hosted API is retired" in err
    assert 'Example: abstractmusic t2m "a calm piano piece" --backend ' in err


@pytest.mark.unit
def test_engine_status_is_local_only_and_says_why(monkeypatch):
    import argparse

    from abstractmusic.cli import engine_status

    status = {engine: (ok, why) for engine, ok, why in engine_status()}
    assert status["elevenlabs"] == (False, "no ELEVENLABS_API_KEY")
    monkeypatch.setenv("ACEMUSIC_BASE_URL", "http://localhost:8001")  # configures nothing any more
    monkeypatch.setenv("ACEMUSIC_API_KEY", "k")
    assert dict((e, ok) for e, ok, _w in engine_status())["acemusic"] is False
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")  # a credential: still read
    args = argparse.Namespace(acemusic_base_url="http://localhost:8001", acemusic_api_key=None, elevenlabs_api_key=None)
    status = {engine: (ok, why) for engine, ok, why in engine_status(args)}
    assert status["elevenlabs"] == (True, "API key set (not probed)")
    assert status["acemusic"] == (True, "self-hosted at http://localhost:8001 (not probed)")


@pytest.mark.unit
def test_the_engine_is_never_read_from_the_environment(monkeypatch, capsys):
    from abstractmusic.cli import main

    monkeypatch.setenv("ABSTRACTMUSIC_BACKEND", "musicgen")
    assert main(["t2m", "a calm piano piece"]) == 2
    err = capsys.readouterr().err
    assert "ignored: ABSTRACTMUSIC_BACKEND (use --backend)" in err
    assert "No engine selected" in err and "$ABSTRACTMUSIC_BACKEND" not in err.split("No engine selected", 1)[1]


@pytest.mark.unit
def test_print_plan_names_the_engine_and_its_source(capsys):
    import argparse

    from abstractmusic.cli import _resolve_generation_text

    args = argparse.Namespace(backend="musicgen", print_plan=True, _explicit={"backend"}, duration=10)
    _resolve_generation_text(args, "a calm piano piece", None)
    assert "  engine: musicgen (from --backend)" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# 2. Plugin: lowest priority, 410 = retired, never usable
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.parametrize(
    "code, status, usable",
    [(200, "available", True), (410, "retired", False), (404, "unavailable", False), (405, "unavailable", False),
     (429, "unavailable", False), (401, "unauthorized", False), (503, "unavailable", False)],  # fmt: skip
)
def test_only_a_success_answer_means_available(monkeypatch, code, status, usable):
    import urllib.request

    from abstractmusic.availability import RemoteEndpoint

    probe_endpoint = _REAL_PROBE

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(request, timeout=0):
        if code == 200:
            return Response()
        raise urllib.error.HTTPError(request.full_url, code, "x", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    probe = probe_endpoint(RemoteEndpoint(url="https://api.example.test/v1/models"))
    assert (probe.status, probe.usable) == (status, usable)


@pytest.mark.unit
def test_a_retired_hosted_ace_music_is_reported_not_usable_with_the_reason(monkeypatch):
    from abstractmusic import availability
    from abstractmusic.integrations import abstractcore_plugin as plugin

    monkeypatch.setenv("ACEMUSIC_API_KEY", "k")
    monkeypatch.setattr(
        availability, "probe_endpoint",
        lambda endpoint, timeout_s=0.0: availability.RemoteProbe(status="retired", detail="HTTP 410: retired"),
    )  # fmt: skip
    availability.clear_probe_cache()

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    class Owner:
        config = {}

    registry = Registry()
    plugin.register(registry)
    cap = registry.factories["abstractmusic:acemusic"](Owner())
    assert [p["provider_id"] for p in cap.available_providers(task="text_to_music")] == []
    details = {d["provider_id"]: d for d in cap.provider_details(task="text_to_music")}
    ace = details["acemusic"]
    assert ace["usable"] is False and ace["status"] == "retired"
    assert "retired this API (HTTP 410)" in ace["metadata"]["note"]
    # A self-hosted server answering 410 (a server that dropped this API) is retired too.
    Owner.config = {"music_acemusic_base_url": "http://ace-step.local:8001"}
    cap = registry.factories["abstractmusic:acemusic"](Owner())
    availability.clear_probe_cache()
    ace = {d["provider_id"]: d for d in cap.provider_details(task="text_to_music")}["acemusic"]
    assert (ace["usable"], ace["status"]) == (False, "retired")


# --------------------------------------------------------------------------- #
# 3. Formats: the model's, else the backend's own; never a hard-coded wav
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_the_request_format_default_is_none():
    assert AudioGenerationRequest(prompt="x").format is None


@pytest.mark.unit
def test_a_backend_without_formats_chooses_and_records_its_own():
    from abstractmusic.music_manager import MusicManager

    class ThirdParty:
        backend_id = "third:party"

        def __init__(self):
            self.requests = []

        def get_capabilities(self):
            return MusicBackendCapabilities()

        def generate_audio(self, request):
            self.requests.append(request)
            return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"format": "wav", "format_source": "backend_default"})

    backend = ThirdParty()
    meta = MusicManager(backend=backend).generate_audio("x").metadata
    assert backend.requests[0].format is None
    assert (meta["format"], meta["format_source"]) == ("wav", "backend_default")


@pytest.mark.unit
def test_plugin_diffusers_formats_come_from_its_block(monkeypatch):
    from abstractmusic.integrations import abstractcore_plugin as plugin
    from abstractmusic.model_capabilities import default_registry

    record = plugin._configured_diffusers_model_record(
        type("Owner", (), {"config": {"music_model_id": "someone/audio"}})(), backend_id="abstractmusic:diffusers",
        task=None, installed=True, cached=True,
    )  # fmt: skip
    assert record["formats"] == list(default_registry().generic_capabilities("diffusers").output.formats)


# --------------------------------------------------------------------------- #
# 4. Where each generation setting came from
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_settings_sources_name_request_per_backend_shared_and_default(monkeypatch):
    from abstractmusic.integrations.abstractcore_plugin import _settings_sources

    owner = type("Owner", (), {"config": {"music_num_inference_steps": 8, "music_minimax_guidance_scale": 1.5,
                                          "music_device": "cpu"}})()  # fmt: skip
    monkeypatch.setenv("ABSTRACTMUSIC_RUNTIME", "mlx")  # ignored: still the backend default
    sources = _settings_sources(owner, "minimax-music3", ["duration_s"])
    assert sources["num_inference_steps"] == "shared config key music_num_inference_steps"
    assert sources["guidance_scale"] == "per-backend config key music_minimax_guidance_scale"
    assert sources["device"] == "shared config key music_device"
    assert sources["runtime"] == "backend default"
    assert sources["duration_s"] == "request"
    assert sources["memory_mode"] == "backend default"


@pytest.mark.unit
def test_every_plugin_result_carries_its_settings_sources():
    from abstractmusic.integrations import abstractcore_plugin as plugin
    from abstractmusic.model_capabilities import default_registry

    class Backend:
        backend_id = "abstractmusic:minimax-music3"

        def get_capabilities(self):
            return MusicBackendCapabilities(
                model_id="MiniMaxAI/MiniMax-Music3",
                model_capabilities=default_registry().capabilities("MiniMaxAI/MiniMax-Music3"),
            )

        def generate_audio(self, request):
            return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"backend": self.backend_id})

    class Registry:
        def __init__(self):
            self.factories = {}

        def register_music_backend(self, *, backend_id, factory, **kw):
            self.factories[backend_id] = factory

    registry = Registry()
    plugin.register(registry)
    cap = registry.factories["abstractmusic:minimax-music3"](type("Owner", (), {"config": {"music_backend_instance": Backend()}})())
    out = cap.t2m("x", planning=False)
    assert out.metadata["settings_sources"] == {
        "backend": "injected by the host: its settings are the host's",
        "duration_s": "model default (registry)",
    }


@pytest.mark.unit
def test_plugin_records_keep_unknown_as_none_and_abstractcore_reads_it_so():
    """Unknown is not false: a flag the registry cannot establish stays None in the record."""

    from abstractmusic.integrations import abstractcore_plugin as plugin
    from abstractmusic.model_capabilities import default_registry

    spec = default_registry().get("ACE-Step/acestep-v15-base")  # negative prompt: not established
    record = plugin._model_record_from_spec(spec, backend_id="abstractmusic:acestep", installed=True, cached=True)
    assert record["metadata"]["supports_negative_prompt"] is None
    assert record["recommended"] is spec.recommended
    assert plugin._model_status_is_runnable("retired-hosted-endpoint") is False
    assert plugin._model_status_is_runnable("validated-mps") is True
