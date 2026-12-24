"""A backend the AbstractCore plugin builds NEVER downloads (owner rule: weights are fetched only on
an explicit request). The machine is "online" here (no HF_HUB_OFFLINE), the cache is empty, every
Hugging Face download function records its call and raises, and sockets are refused: a generation
through the plugin on each local backend asks the Hub for nothing that could fetch a file and fails
with the typed `ModelWeightsMissingError` (a host refusal, never retried)."""

from __future__ import annotations

import pathlib
import socket
import traceback
import urllib.request

import pytest

from abstractmusic.errors import ModelWeightsMissingError
from abstractmusic.integrations.abstractcore_plugin import register


class _Registry:
    def __init__(self):
        self.factories = {}

    def register_music_backend(self, *, backend_id, factory, **_kwargs):
        self.factories[backend_id] = factory


class _Owner:
    config: dict = {}


def _hub_fetches_an_agent_registry() -> bool:
    """huggingface_hub 2.x fetches its agent-harness registry from huggingface.co (cached a day);
    1.x reads fixed variables and opens no connection."""
    try:
        from huggingface_hub.utils import _detect_agent
    except ImportError:
        return False
    return hasattr(_detect_agent, "_registry") and hasattr(_detect_agent, "_fetch_registry")


def _hub_library_reaches_for_the_network(monkeypatch):
    """Whatever the shell this runs in, any call into the Hub library that builds request headers
    reaches for the network here, as on a clean machine: its offline switch is off, the agent
    variables an agent harness sets are cleared (`AI_AGENT`, `AGENT`), and its agent-harness
    registry is neither in memory nor cached on disk, so `build_hf_headers` -> `detect_agent` fetches
    it from huggingface.co (refused below and recorded). Without this, a harness's cached registry or
    `HF_HUB_OFFLINE=1` in the developer's shell hid exactly that connection."""
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    for name in ("AI_AGENT", "AGENT"):
        monkeypatch.delenv(name, raising=False)
    if not _hub_fetches_an_agent_registry():
        return  # this Hub library detects agents from fixed variables only: no connection to force
    from huggingface_hub.utils import _detect_agent

    monkeypatch.setattr(_detect_agent, "_registry", None)
    monkeypatch.setattr(constants, "AGENT_HARNESSES_PATH", str(pathlib.Path(constants.HF_HOME) / "no-such-dir" / "registry.json"), raising=False)


@pytest.fixture()
def online_hub(monkeypatch):
    """No HF_HUB_OFFLINE; every Hub download function records and raises; no socket opens."""
    import huggingface_hub
    import huggingface_hub.file_download as file_download

    # Libraries that bind the Hub functions at import (Diffusers) are imported first, with the real
    # functions, so the recorders below never outlive this test; sockets stay refused for them.
    from abstractmusic.backends import acestep

    acestep._lazy_import_acestep_pipeline()
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    _hub_library_reaches_for_the_network(monkeypatch)
    asked = []

    def recorder(name):
        def call(*args, **kwargs):
            asked.append((name, args[:1], kwargs.get("local_files_only")))
            raise RuntimeError(f"{name} called by the test's backend")

        return call

    for module in (huggingface_hub, file_download):
        for name in ("hf_hub_download", "snapshot_download"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, recorder(name))
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", recorder("model_info"))

    def no_network(*args, **kwargs):
        # The callers are recorded so a failure names the code that reached for the network.
        callers = [
            f"{pathlib.Path(frame.filename).parent.name}/{pathlib.Path(frame.filename).name}:{frame.lineno} {frame.name}"
            for frame in traceback.extract_stack()[:-1]
            if "site-packages" in frame.filename or "abstractmusic" in frame.filename
        ]
        asked.append(("socket", args[:1], None, callers[-40:]))
        raise AssertionError("network")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", lambda self, *a, **k: no_network(*a))
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    return asked


@pytest.mark.unit
@pytest.mark.parametrize(
    "backend_id, model",
    [
        ("abstractmusic:minimax-music3", "AbstractFramework/minimax-music3-8bit"),
        ("abstractmusic:acestep", "ACE-Step/acestep-v15-xl-turbo-diffusers"),
        ("abstractmusic:stable-audio-3", "stabilityai/stable-audio-3-small-music"),
        ("abstractmusic:stable-audio", "stabilityai/stable-audio-open-small"),
        ("abstractmusic:diffusers", "cvssp/audioldm2"),  # any checkpoint a request names
    ],
)
def test_a_backend_built_by_the_plugin_never_downloads(online_hub, backend_id, model):
    reg = _Registry()
    register(reg)
    capability = reg.factories[backend_id](_Owner())
    with pytest.raises(ModelWeightsMissingError) as info:
        capability.t2m("a calm piano piece", model=model, duration_s=10, planning=False)
    # Nothing that could fetch a file was asked: no socket, and any Hub function only to read the cache.
    assert [call for call in online_hub if call[2] is not True] == [], online_hub
    assert info.value.request_refused is True and info.value.named_by == "host"
    assert info.value.named_by_source == "weights"
    assert "--download" in str(info.value) and "abstractcore models download" in str(info.value)


@pytest.mark.unit
def test_stable_audio_open_needs_its_t5_encoder_in_the_cache_too(online_hub, cache_model):
    """With its own weights cached but not the t5-base text encoder it loads, it is still refused,
    naming the encoder; the plugin's verdict (`cached_models`) agrees."""
    for name in ("model.safetensors", "model_config.json"):
        cache_model("stabilityai/stable-audio-open-small", weight_name=name)
    reg = _Registry()
    register(reg)
    capability = reg.factories["abstractmusic:stable-audio"](_Owner())
    with pytest.raises(ModelWeightsMissingError, match="t5-base text encoder"):
        capability.t2m("a calm piano piece", model="stabilityai/stable-audio-open-small", duration_s=10, planning=False)
    assert [call for call in online_hub if call[2] is not True] == []
    details = [d for d in capability.provider_details() if d["backend_id"] == "abstractmusic:stable-audio"][0]
    assert "stabilityai/stable-audio-open-small" not in (details["metadata"].get("cached_models") or [])
    cache_model("t5-base")  # its weights only: the encoder's declared files are not all here
    details = [d for d in capability.provider_details() if d["backend_id"] == "abstractmusic:stable-audio"][0]
    assert "stabilityai/stable-audio-open-small" not in (details["metadata"].get("cached_models") or [])
    for name in ("config.json", "spiece.model", "tokenizer.json"):
        cache_model("t5-base", weight_name=name)
    details = [d for d in capability.provider_details() if d["backend_id"] == "abstractmusic:stable-audio"][0]
    assert "stabilityai/stable-audio-open-small" in (details["metadata"].get("cached_models") or [])


@pytest.mark.unit
def test_the_cli_path_keeps_downloading_on_its_own_terms():
    """Constructed directly (the CLI's way), Stable Audio and Diffusers keep fetching missing files;
    only the plugin's builders switch them to the cache."""
    from abstractmusic.backends.diffusers_audio import DiffusersAudioBackendConfig
    from abstractmusic.backends.stable_audio import StableAudioBackendConfig
    from abstractmusic.backends.stable_audio_3 import StableAudio3BackendConfig

    assert StableAudioBackendConfig().local_files_only is False
    assert StableAudio3BackendConfig().local_files_only is False
    assert DiffusersAudioBackendConfig(model_id="cvssp/audioldm2").local_files_only is False


def _partial_repo(cache, repo_id, files):
    """A snapshot laid out as huggingface_hub writes it, holding only `files` (an interrupted download)."""
    repo = cache / ("models--" + repo_id.replace("/", "--"))
    snap = repo / "snapshots" / ("a" * 40)
    for rel, content in files.items():
        path = snap / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    (repo / "refs" / "main").write_text("a" * 40)


ACE_INDEX = '{"_class_name": "AceStepPipeline", "transformer": ["diffusers", "AceStepTransformer"], "vae": ["diffusers", "AutoencoderOobleck"], "tokenizer": ["transformers", "Qwen2TokenizerFast"], "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"]}'


@pytest.mark.unit
def test_an_interrupted_download_is_not_usable_and_a_generation_is_a_typed_refusal(online_hub, hermetic_availability, monkeypatch):
    """Reviewer pass 7: one ACE-Step component landed (or a Stable Audio 3 checkpoint without its
    encoder folder, or a Diffusers checkpoint with one component): the plugin's verdict is
    "not usable" (everything the model's own declared download states must be here), and a
    generation or a residency load is `ModelWeightsMissingError`, never an untyped error."""
    import abstractmusic.integrations.abstractcore_plugin as plugin

    monkeypatch.setattr(plugin, "_runtime_installed", lambda extra: True)
    ace, sa3 = "ACE-Step/acestep-v15-xl-turbo-diffusers", "stabilityai/stable-audio-3-small-music"
    _partial_repo(hermetic_availability, ace, {"model_index.json": ACE_INDEX, "vae/diffusion_pytorch_model.safetensors": b"\0" * 64})
    _partial_repo(hermetic_availability, sa3, {"model_config.json": "{}", "model.safetensors": b"\0" * 64})
    _partial_repo(hermetic_availability, "some-org/partial", {"model_index.json": ACE_INDEX, "vae/diffusion_pytorch_model.safetensors": b"\0" * 64})
    reg = _Registry()
    register(reg)
    details = {d["backend_id"]: d for d in reg.factories["abstractmusic:acestep"](_Owner()).provider_details()}
    for backend_id, model in (("abstractmusic:acestep", ace), ("abstractmusic:stable-audio-3", sa3)):
        assert model not in details[backend_id]["metadata"]["cached_models"], details[backend_id]["metadata"]
        assert "incomplete download" in details[backend_id]["metadata"]["detail"]
    for backend_id, model in (("abstractmusic:acestep", ace), ("abstractmusic:stable-audio-3", sa3), ("abstractmusic:diffusers", "some-org/partial")):
        capability = reg.factories[backend_id](_Owner())
        with pytest.raises(ModelWeightsMissingError):
            capability.t2m("a calm piano piece", model=model, duration_s=10, planning=False)
        loaded = capability.load_resident_model({"model": model})
        assert (loaded["state"], loaded["error"]["code"]) == ("failed", "weights_missing"), loaded
    # Complete (every component and its weights): usable.
    for component, weights in (("transformer", "diffusion_pytorch_model.safetensors"), ("tokenizer", "tokenizer.json"), ("scheduler", "scheduler_config.json")):
        _partial_repo(hermetic_availability, ace, {f"{component}/{weights}": b"\0" * 64})
    details = {d["backend_id"]: d for d in reg.factories["abstractmusic:acestep"](_Owner()).provider_details()}
    assert ace in details["abstractmusic:acestep"]["metadata"]["cached_models"]


@pytest.mark.unit
def test_a_pipeline_index_that_names_no_component_is_not_a_whole_pipeline(tmp_path):
    """Reviewer t01: `model_index.json` with only `_class_name` read as a whole pipeline."""
    from abstractmusic.availability import diffusers_pipeline_complete

    (tmp_path / "model_index.json").write_text('{"_class_name": "AceStepPipeline", "_diffusers_version": "0.38.0"}')
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"\0")
    assert diffusers_pipeline_complete(tmp_path) is False


@pytest.mark.unit
def test_a_declared_folder_holding_only_its_config_is_not_complete(online_hub, hermetic_availability, monkeypatch):
    """Reviewer e01: Stable Audio 3 with `t5gemma-b-b-ul2/` holding only `config.json` (a CLI
    download cut between files) read as usable and failed untyped at generation."""
    import abstractmusic.integrations.abstractcore_plugin as plugin

    monkeypatch.setattr(plugin, "_runtime_installed", lambda extra: True)
    sa3 = "stabilityai/stable-audio-3-small-music"
    _partial_repo(hermetic_availability, sa3, {"model_config.json": "{}", "model.safetensors": b"\\0" * 64, "t5gemma-b-b-ul2/config.json": "{}"})
    reg = _Registry()
    register(reg)
    capability = reg.factories["abstractmusic:stable-audio-3"](_Owner())
    details = [d for d in capability.provider_details() if d["backend_id"] == "abstractmusic:stable-audio-3"][0]
    assert sa3 not in details["metadata"]["cached_models"]
    listed = {r["model_id"]: r["metadata"] for r in capability.list_models(provider="stable-audio-3")}
    assert (listed[sa3]["usable"], listed[sa3]["cached"]) == (False, False)
    with pytest.raises(ModelWeightsMissingError):
        capability.t2m("a calm piano piece", model=sa3, duration_s=10, planning=False)
    _partial_repo(hermetic_availability, sa3, {"t5gemma-b-b-ul2/model.safetensors": b"\\0" * 64})
    details = [d for d in capability.provider_details() if d["backend_id"] == "abstractmusic:stable-audio-3"][0]
    assert sa3 in details["metadata"]["cached_models"]  # the folder now holds its weights too


@pytest.mark.unit
def test_the_fixture_makes_the_hub_library_reach_for_the_network(online_hub):
    """The check above cannot pass by accident: here, the Hub library's own HTTP session (what its
    every download and listing call goes through) is a recorded connection. Its agent detection
    fetches the agent-harness registry over that session; the fixture clears every cached copy."""
    from huggingface_hub.utils import _detect_agent

    if not _hub_fetches_an_agent_registry():
        pytest.skip("this Hub library fetches no agent registry: nothing opens a connection without a repo")
    _detect_agent.detect_agent()
    assert [call for call in online_hub if call[0] == "socket"], online_hub
