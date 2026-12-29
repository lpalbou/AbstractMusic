"""AbstractCore selection guards: no remote capability outranks a local one, a capability
never runs a model it does not run (whatever route names it), and a host preference that
AbstractCore did not resolve is refused instead of silently running another backend."""

from __future__ import annotations

import io
import sys
import types
import wave

import pytest

from abstractmusic.model_capabilities import default_registry
from abstractmusic.prompt_planner import MusicRequestError
from abstractmusic.types import GeneratedAsset, MusicBackendCapabilities

CAPABILITIES = {
    "abstractmusic:acemusic": "acemusic",
    "abstractmusic:elevenlabs-music": "elevenlabs",
    "abstractmusic:acestep": "acestep",
    "abstractmusic:stable-audio-3": "stable_audio_3",
    "abstractmusic:minimax-music3": "minimax",
    "abstractmusic:stable-audio": "stable_audio",
    "abstractmusic:diffusers": "diffusers",
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))
    for name in ("ACEMUSIC_API_KEY", "ELEVENLABS_API_KEY"):
        monkeypatch.setenv(name, "fake-key")


class _Registry:
    def __init__(self, preferred=None):
        self.factories = {}
        self._preferred_backends = {"music": preferred} if preferred else {}
        self._registrations = {"music": {}}

    def register_music_backend(self, *, backend_id, factory, **kw):
        self.factories[backend_id] = factory
        self._registrations["music"][backend_id] = object()


class _Owner:
    def __init__(self, config=None):
        self.config = dict(config or {})


def _capability(backend_id, config=None, preferred=None):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    registry = _Registry(preferred)
    plugin.register(registry)
    return registry.factories[backend_id](_Owner(config))


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 80)
    return buf.getvalue()


class _Fake:
    def __init__(self, backend_id, model_id):
        self.backend_id, self.model_id, self.requests = backend_id, model_id, []

    def get_capabilities(self):
        return MusicBackendCapabilities(model_id=self.model_id, model_capabilities=default_registry().capabilities(self.model_id))

    def generate_audio(self, request):
        self.requests.append(request)
        return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"backend": self.backend_id})


# --------------------------------------------------------------------------- (a)


@pytest.mark.unit
def test_no_remote_capability_outranks_a_local_one():
    from abstractmusic.integrations import abstractcore_plugin as plugin

    seen = {}

    class Reg:
        def register_music_backend(self, *, backend_id, priority, **kw):
            seen[backend_id] = priority

    plugin.register(Reg())
    remote = {"abstractmusic:acemusic", "abstractmusic:elevenlabs-music"}
    assert max(seen[b] for b in remote) < min(p for b, p in seen.items() if b not in remote)


# --------------------------------------------------------------------------- (b)


def _other_model(backend_id: str) -> str:
    return "ACE-Step/acestep-v15-xl-turbo-diffusers" if backend_id == "abstractmusic:minimax-music3" else "MiniMaxAI/MiniMax-Music3"


def _base_config(backend_id: str) -> dict:
    # Isolate the model check: ACE Music needs a self-hosted server, Diffusers a checkpoint.
    if backend_id == "abstractmusic:acemusic":
        return {"music_acemusic_base_url": "http://acemusic.self-hosted.local:8001"}
    if backend_id == "abstractmusic:diffusers":
        return {"music_model_id": "someone/audio-model"}
    return {}


@pytest.mark.unit
@pytest.mark.parametrize("backend_id", sorted(CAPABILITIES))
@pytest.mark.parametrize("route", ["shared key", "per-backend key", "model", "model_id", "music_model_id"])
def test_a_model_the_capability_does_not_run_is_refused_on_every_route(backend_id, route):
    other = _other_model(backend_id)
    runs_on = "abstractmusic:acestep" if backend_id == "abstractmusic:minimax-music3" else "abstractmusic:minimax-music3"
    config, kwargs = _base_config(backend_id), {}
    if route == "shared key":
        config["music_model_id"] = other
    elif route == "per-backend key":
        config[f"music_{CAPABILITIES[backend_id]}_model_id"] = other
    else:
        kwargs[route] = other
    cap = _capability(backend_id, config)
    with pytest.raises(MusicRequestError) as info:
        cap.t2m("a calm piano piece", planning=False, **kwargs)
    message = str(info.value)
    assert other in message and f"runs on {runs_on}" in message, message


class _SelectingRegistry(_Registry):
    """An AbstractCore whose registry resolves the backend itself (by name and by model)."""

    def resolve_backend_id(self, capability, selector):
        return f"abstractmusic:{selector}"


def _capability_under_a_selecting_registry(backend_id, config=None):
    from abstractmusic.integrations import abstractcore_plugin as plugin

    registry = _SelectingRegistry()
    plugin.register(registry)
    return registry.factories[backend_id](_Owner(config))


@pytest.mark.unit
@pytest.mark.parametrize("backend_id", ["abstractmusic:minimax-music3", "abstractmusic:acestep", "abstractmusic:stable-audio-3"])
def test_under_a_selecting_registry_a_shared_model_key_for_another_backend_is_not_this_backends(backend_id):
    """AbstractCore chose this backend from something that outranks the host's shared
    `music_model_id` (the request, or a backend preference): the key belongs to the backend
    that runs that model, and this backend runs its own. The per-backend key and a model the
    request names stay strict."""

    other = _other_model(backend_id)
    cap = _capability_under_a_selecting_registry(backend_id, {"music_model_id": other})
    assert cap._shared_model_for_another_backend() == other
    assert cap._configured_model(cap._residency_kind()) == ""
    cap._refuse_configured_model_elsewhere()  # no refusal
    own = cap._get_backend().get_capabilities().model_id
    assert own != other and cap._runs_model(own)

    strict = _capability_under_a_selecting_registry(backend_id, {f"music_{CAPABILITIES[backend_id]}_model_id": other})
    assert strict._shared_model_for_another_backend() is None
    with pytest.raises(MusicRequestError, match="does not run"):
        strict.t2m("a calm piano piece", planning=False)
    with pytest.raises(MusicRequestError, match="does not run"):
        cap.t2m("a calm piano piece", planning=False, model=other)

    # A shared key naming a model this backend DOES run is its setting, as before.
    mine = {"abstractmusic:minimax-music3": "AbstractFramework/minimax-music3-4bit",
            "abstractmusic:acestep": "ACE-Step/acestep-v15-xl-base-diffusers",
            "abstractmusic:stable-audio-3": "stabilityai/stable-audio-3-medium"}[backend_id]  # fmt: skip
    configured = _capability_under_a_selecting_registry(backend_id, {"music_model_id": mine})
    assert configured._shared_model_for_another_backend() is None
    assert configured._get_backend().get_capabilities().model_id == mine


@pytest.mark.unit
def test_a_config_error_says_the_host_named_it():
    from abstractmusic.errors import MusicConfigError

    assert MusicConfigError("x").named_by == "host" and MusicRequestError("x").named_by == "request"


# --------------------------------------------------------------------------- (c)


@pytest.fixture
def core_2_41(monkeypatch):
    """An AbstractCore whose selector table does not know minimax-music3 (2.41.0)."""

    known = {"abstractmusic:acemusic", "abstractmusic:elevenlabs-music", "abstractmusic:acestep",
             "abstractmusic:stable-audio", "abstractmusic:stable-audio-3", "abstractmusic:diffusers"}  # fmt: skip

    def resolve_music_backend_id(*values, allow_unknown=False):
        for value in values:
            text = str(value or "").strip().lower().replace("_", "-")
            if text in known:
                return text
            if f"abstractmusic:{text}" in known:
                return f"abstractmusic:{text}"
            if allow_unknown and text:
                return text
        return None

    pkg = types.ModuleType("abstractcore")
    caps = types.ModuleType("abstractcore.capabilities")
    selectors = types.ModuleType("abstractcore.capabilities.music_selectors")
    selectors.resolve_music_backend_id = resolve_music_backend_id
    for name, module in (("abstractcore", pkg), ("abstractcore.capabilities", caps),
                         ("abstractcore.capabilities.music_selectors", selectors)):  # fmt: skip
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.unit
@pytest.mark.parametrize("preference", ["minimax-music3", "minimax", "MiniMaxAI/MiniMax-Music3", " abstractmusic:minimax-music3 "])
@pytest.mark.parametrize("where", ["registry", "music_backend", "capabilities_preferred_backends"])
def test_an_unresolved_preference_for_another_backend_is_refused(core_2_41, preference, where):
    config = {"music_backend_instance": _Fake("abstractmusic:acestep", "ACE-Step/acestep-v15-xl-turbo-diffusers")}
    if where == "music_backend":
        config["music_backend"] = preference
    elif where == "capabilities_preferred_backends":
        config["capabilities_preferred_backends"] = {"music": preference}
    cap = _capability("abstractmusic:acestep", config, preferred=preference if where == "registry" else None)
    with pytest.raises(MusicRequestError) as info:
        cap.t2m("a calm piano piece", planning=False)
    message = str(info.value)
    assert "this capability is abstractmusic:acestep" in message and "use the full id 'abstractmusic:minimax-music3'" in message
    assert config["music_backend_instance"].requests == []


@pytest.mark.unit
def test_a_full_id_preference_is_accepted(core_2_41):
    fake = _Fake("abstractmusic:minimax-music3", "MiniMaxAI/MiniMax-Music3")
    # The real 2.41.0 table lacks minimax-music3, but the registry selects an exact registered id.
    cap = _capability("abstractmusic:minimax-music3", {"music_backend_instance": fake}, preferred="abstractmusic:minimax-music3")
    try:
        cap.t2m("a calm piano piece", planning=False)
    except MusicRequestError as error:
        pytest.fail(f"a full id preference was refused: {error}")
    assert len(fake.requests) == 1


@pytest.mark.unit
def test_a_per_request_provider_over_a_resolvable_preference_is_accepted(core_2_41):
    # The host prefers ACE-Step (resolvable); a request's provider= chose Stable Audio 3, which
    # AbstractCore removes before calling us: no refusal.
    fake = _Fake("abstractmusic:stable-audio-3", "stabilityai/stable-audio-3-small-music")
    cap = _capability("abstractmusic:stable-audio-3", {"music_backend_instance": fake}, preferred="abstractmusic:acestep")
    cap.t2m("a calm piano piece", planning=False)
    assert len(fake.requests) == 1


@pytest.mark.unit
def test_no_preference_is_accepted(core_2_41):
    fake = _Fake("abstractmusic:acestep", "ACE-Step/acestep-v15-xl-turbo-diffusers")
    cap = _capability("abstractmusic:acestep", {"music_backend_instance": fake})
    cap.t2m("a calm piano piece", planning=False)
    assert len(fake.requests) == 1


@pytest.mark.unit
def test_with_an_abstractcore_that_resolves_names_the_guard_stays_out(core_2_41):
    """An AbstractCore whose registry resolves a named backend itself (`resolve_backend_id`)
    owns selection: a short-name host preference for MiniMax plus a request that chose
    ACE-Step reaches ACE-Step here, and this capability does not second-guess it."""

    from abstractmusic.integrations import abstractcore_plugin as plugin

    class ResolvingRegistry(_Registry):
        def resolve_backend_id(self, capability, selector):
            return f"abstractmusic:{selector}"

    registry = ResolvingRegistry("minimax-music3")
    plugin.register(registry)
    fake = _Fake("abstractmusic:acestep", "ACE-Step/acestep-v15-xl-turbo-diffusers")
    cap = registry.factories["abstractmusic:acestep"](_Owner({"music_backend_instance": fake}))
    cap.t2m("a calm piano piece", planning=False)
    assert len(fake.requests) == 1


@pytest.mark.unit
def test_refusals_carry_the_marker_hosts_read():
    """`request_refused` is True on an error the caller must answer by changing the request or
    the settings (a host maps it to a client error and never retries), False on a failed run."""

    from abstractmusic import errors

    refused = (errors.CapabilityNotSupportedError, errors.MusicRequestError, errors.MusicConfigError,
               errors.UnknownModelError, errors.AceMusicEndpointRetiredError)  # fmt: skip
    failed = (errors.AbstractMusicError, errors.OptionalDependencyMissingError, errors.BackendNotConfiguredError,
              errors.DeviceRunError)  # fmt: skip
    assert all(cls.request_refused is True for cls in refused) and all(cls.request_refused is False for cls in failed)
    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3RequestError, MiniMaxMusic3RuntimeError

    assert MiniMaxMusic3RequestError("x").request_refused is True and MiniMaxMusic3RuntimeError("x").request_refused is False


@pytest.mark.unit
def test_without_abstractcore_the_guard_does_nothing(monkeypatch):
    monkeypatch.setitem(sys.modules, "abstractcore", None)
    fake = _Fake("abstractmusic:acestep", "ACE-Step/acestep-v15-xl-turbo-diffusers")
    cap = _capability("abstractmusic:acestep", {"music_backend_instance": fake}, preferred="minimax")
    cap.t2m("a calm piano piece", planning=False)
    assert len(fake.requests) == 1


@pytest.mark.unit
@pytest.mark.parametrize("route", ["model", "shared key"])
def test_a_backend_qualified_model_id_names_its_backend(route):
    """AbstractCore's provider/model form: "minimax-music3/MiniMaxAI/MiniMax-Music3"."""

    qualified = "minimax-music3/MiniMaxAI/MiniMax-Music3"
    config = {"music_model_id": qualified} if route == "shared key" else {}
    cap = _capability("abstractmusic:acestep", config)
    with pytest.raises(MusicRequestError, match="runs on abstractmusic:minimax-music3"):
        cap.t2m("a calm piano piece", planning=False, **({"model": qualified} if route == "model" else {}))


@pytest.mark.unit
def test_the_plugin_declares_which_backend_runs_which_model(monkeypatch):
    """An AbstractCore that routes a request by its model learns the models at registration:
    no backend is built, no network is used, and weights need not be on the machine."""

    import socket

    from abstractmusic.integrations import abstractcore_plugin as plugin

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))

    class DeclaringRegistry(_Registry):
        def __init__(self):
            super().__init__()
            self.declared = {}

        def declare_models(self, capability, backend_id, models, *, remote=None):
            assert capability == "music" and backend_id in self.factories, "declared after it is registered"
            self.declared[backend_id] = (set(models), remote)

    registry = DeclaringRegistry()
    plugin.register(registry)
    assert registry.declared == {
        "abstractmusic:acemusic": ({"acemusic/ace-step-api"}, True),
        "abstractmusic:elevenlabs-music": ({"elevenlabs/music_v1"}, True),
        "abstractmusic:acestep": (
            {"ACE-Step/acestep-v15-xl-turbo-diffusers", "ACE-Step/acestep-v15-xl-base-diffusers", "ACE-Step/acestep-v15-xl-sft-diffusers"},
            False,
        ),
        "abstractmusic:minimax-music3": (
            {"MiniMaxAI/MiniMax-Music3", "AbstractFramework/minimax-music3-8bit", "AbstractFramework/minimax-music3-4bit"},
            False,
        ),
        "abstractmusic:stable-audio-3": (
            {"stabilityai/stable-audio-3-small-music", "stabilityai/stable-audio-3-small-sfx", "stabilityai/stable-audio-3-medium"},
            False,
        ),
        "abstractmusic:stable-audio": ({"stabilityai/stable-audio-open-small"}, False),
        "abstractmusic:heartmula": ({"HeartMuLa/HeartMuLa-oss-3B-happy-new-year"}, False),
        "abstractmusic:acestep15": ({"ACE-Step/Ace-Step1.5"}, False),
        "abstractmusic:moss-soundeffect": ({"OpenMOSS-Team/MOSS-SoundEffect-v2.0"}, False),
        "abstractmusic:diffusers": (set(), False),  # declared, and empty: it runs any checkpoint
    }
    # Every model is declared by exactly one backend, so a model alone selects a backend.
    every = [model for models, _remote in registry.declared.values() for model in models]
    assert len(every) == len(set(every))
    plugin.register(_Registry())  # an AbstractCore without declare_models: registration is unchanged


@pytest.mark.unit
def test_the_plugin_states_what_an_explicit_download_of_each_local_model_fetches(monkeypatch):
    """One declaration per backend (`declare_models` with a mapping): each model, and for a local
    backend what an explicit download of it fetches: the published MiniMax-Music3 weights only in
    the component folders its runtimes read, a pre-quantized package or an ACE-Step checkpoint
    whole, Stable Audio the files its loaders read, Stable Audio Open with the separate t5-base
    text encoder it requires. AbstractCore 2.42.0 reads the mapping as its model ids."""

    import socket

    from abstractmusic.backends import stable_audio, stable_audio_3
    from abstractmusic.integrations import abstractcore_plugin as plugin
    from abstractmusic.runtimes.minimax_music3.contract import SNAPSHOT_ALLOW_PATTERNS

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))

    class MappingRegistry(_Registry):
        def __init__(self):
            super().__init__()
            self.declared = {}

        def declare_models(self, capability, backend_id, models, *, remote=None):
            assert capability == "music" and backend_id in self.factories
            self.declared[backend_id] = dict(models)

    registry = MappingRegistry()
    plugin.register(registry)
    downloads = {
        bid: {m: entry["download"] for m, entry in models.items() if entry is not None}
        for bid, models in registry.declared.items()
    }
    assert {b for b, d in downloads.items() if d} == {
        "abstractmusic:minimax-music3", "abstractmusic:acestep", "abstractmusic:stable-audio-3", "abstractmusic:stable-audio",
        "abstractmusic:heartmula", "abstractmusic:acestep15", "abstractmusic:moss-soundeffect",
    }
    from abstractmusic.backends import acestep15 as a15
    from abstractmusic.backends import heartmula as hm
    from abstractmusic.backends import moss_soundeffect as moss

    # One repository: the eleven files the runtime reads (11.23 GB).
    assert downloads["abstractmusic:moss-soundeffect"]["OpenMOSS-Team/MOSS-SoundEffect-v2.0"] == {
        "allow_patterns": list(moss.DOWNLOAD_ALLOW_PATTERNS),
        "size_bytes": 11_230_000_000,
    }

    # One repository: the three component folders the runtime reads (9 files, 6.33 GB).
    assert downloads["abstractmusic:acestep15"]["ACE-Step/Ace-Step1.5"] == {
        "allow_patterns": list(a15.DOWNLOAD_ALLOW_PATTERNS),
        "size_bytes": 6_330_000_000,
    }

    # The language model's files, and the codec and tokenizer repositories it reads at load.
    assert downloads["abstractmusic:heartmula"]["HeartMuLa/HeartMuLa-oss-3B-happy-new-year"] == {
        "allow_patterns": list(hm.DOWNLOAD_ALLOW_PATTERNS),
        "size_bytes": 22_400_000_000,
        "requires": [dict(r) for r in hm.REQUIRED_REPOSITORIES],
    }
    assert registry.declared["abstractmusic:elevenlabs-music"] == {"elevenlabs/music_v1": None}  # remote: no download
    minimax = downloads["abstractmusic:minimax-music3"]
    assert minimax["MiniMaxAI/MiniMax-Music3"] == {"allow_patterns": list(SNAPSHOT_ALLOW_PATTERNS), "size_bytes": 28_600_000_000}
    for package, size in (("AbstractFramework/minimax-music3-8bit", 12_600_000_000), ("AbstractFramework/minimax-music3-4bit", 9_600_000_000)):
        assert minimax[package] == {"allow_patterns": None, "size_bytes": size}  # the repository is the model id
    assert all(d["allow_patterns"] is None for d in downloads["abstractmusic:acestep"].values())
    assert all(d["allow_patterns"] == list(stable_audio_3.DOWNLOAD_ALLOW_PATTERNS) for d in downloads["abstractmusic:stable-audio-3"].values())
    sao = downloads["abstractmusic:stable-audio"]["stabilityai/stable-audio-open-small"]
    assert sao["allow_patterns"] == list(stable_audio.DOWNLOAD_ALLOW_PATTERNS)
    assert sao["requires"] == [
        {"repo_id": "t5-base", "allow_patterns": ["config.json", "model.safetensors", "spiece.model", "tokenizer.json"], "size_bytes": 893_828_607}
    ]
    plugin.register(_DeclaringOnly())  # AbstractCore 2.42.0 (ids only): registration is unchanged


class _DeclaringOnly(_Registry):
    def declare_models(self, capability, backend_id, models, *, remote=None):
        assert all(isinstance(m, str) for m in models)  # iterating the mapping gives the model ids
        return None


# --------------------------------------------------------------- a request's model is its own


def _record_generations(monkeypatch, module_name, class_name, *, gate=None):
    """Replace a backend class's generate_audio by a recorder of (model at start, model at end)."""

    import importlib

    cls = getattr(importlib.import_module(f"abstractmusic.backends.{module_name}"), class_name)
    seen = []

    def generate_audio(self, request):
        started = self.get_capabilities().model_id
        if gate is not None:
            gate["entered"].set()
            gate["release"].wait(timeout=5)
        seen.append((started, self.get_capabilities().model_id))
        return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"model_id": started})

    monkeypatch.setattr(cls, "generate_audio", generate_audio)
    return seen


@pytest.mark.unit
def test_a_requests_model_does_not_outlive_the_request(monkeypatch):
    """One capability serves many requests: a request that names no model runs the capability's
    own model (configured or default), never the one the previous request named."""

    seen = _record_generations(monkeypatch, "minimax_music3", "MiniMaxMusic3Backend")
    cap = _capability("abstractmusic:minimax-music3")
    own = cap._get_backend().get_capabilities().model_id
    other = "AbstractFramework/minimax-music3-4bit"
    assert own != other
    cap.t2m("a song", planning=False)
    cap.t2m("a song", planning=False, model=other)
    cap.t2m("a song", planning=False)  # names none: back to the capability's own model
    cap.t2m("a song", planning=False, model=other)
    cap.t2m("a song", planning=False, model=own)
    assert [started for started, _ended in seen] == [own, other, own, other, own]

    configured = _capability("abstractmusic:minimax-music3", {"music_minimax_model_id": other})
    configured.t2m("a song", planning=False, model="MiniMaxAI/MiniMax-Music3")
    configured.t2m("a song", planning=False)
    assert [started for started, _ended in seen[5:]] == ["MiniMaxAI/MiniMax-Music3", other]


@pytest.mark.unit
def test_a_second_request_cannot_replace_the_checkpoint_of_a_running_one(monkeypatch):
    """Replacing the resident checkpoint unloads it: that must wait for the generation running on it."""

    import threading

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend

    events, entered, release = [], threading.Event(), threading.Event()

    def generate_audio(self, request):
        model = self.get_capabilities().model_id
        events.append(("start", model))
        if not entered.is_set():
            entered.set()
            release.wait(timeout=5)  # the first generation takes a while
        events.append(("end", model))
        return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"model_id": model})

    monkeypatch.setattr(MiniMaxMusic3Backend, "generate_audio", generate_audio)
    monkeypatch.setattr(MiniMaxMusic3Backend, "unload", lambda self: events.append(("unload", self.get_capabilities().model_id)))
    cap = _capability("abstractmusic:minimax-music3")
    first_model, second_model = "AbstractFramework/minimax-music3-4bit", "AbstractFramework/minimax-music3-8bit"
    errors = []

    def run(model):
        try:
            cap.t2m("a song", planning=False, model=model)
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    first = threading.Thread(target=run, args=(first_model,))
    first.start()
    assert entered.wait(timeout=5)  # the first request is generating on its checkpoint
    second = threading.Thread(target=run, args=(second_model,))
    second.start()
    second.join(timeout=0.3)
    assert ("unload", first_model) not in events, "the running checkpoint was unloaded under its generation"
    release.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert errors == []
    runs = [event for event in events if event[0] != "unload"]
    assert runs == [("start", first_model), ("end", first_model), ("start", second_model), ("end", second_model)]
    # The previous checkpoint is released when the next one starts loading weights; this recorder
    # replaces generate_audio and loads nothing, so it is released when the second request ends.
    assert events.index(("unload", first_model)) > events.index(("end", first_model))


@pytest.mark.unit
def test_diffusers_runs_the_model_a_request_names_and_has_none_of_its_own(monkeypatch):
    from abstractmusic.errors import MusicConfigError

    seen = _record_generations(monkeypatch, "diffusers_audio", "DiffusersAudioBackend")
    cap = _capability("abstractmusic:diffusers")
    with pytest.raises(MusicConfigError, match="none is named") as info:
        cap.t2m("rain on a roof", planning=False)
    assert info.value.request_refused is True
    cap.t2m("rain on a roof", planning=False, model="someone/audio-model")
    cap.t2m("rain on a roof", planning=False, model="someone/another-audio-model")
    assert [started for started, _ended in seen] == ["someone/audio-model", "someone/another-audio-model"]
    with pytest.raises(MusicConfigError, match="none is named"):
        cap.t2m("rain on a roof", planning=False)  # the previous request's checkpoint is not this request's
    with pytest.raises(MusicRequestError, match="runs on abstractmusic:minimax-music3"):
        cap.t2m("a song", planning=False, model="MiniMaxAI/MiniMax-Music3")  # a registry model of another backend
    with pytest.raises(MusicRequestError, match="local filesystem path"):
        cap.t2m("a song", planning=False, model="./local-model")

    configured = _capability("abstractmusic:diffusers", {"music_model_id": "someone/audio-model"})
    configured.t2m("rain", planning=False, model="someone/another-audio-model")
    configured.t2m("rain", planning=False)
    assert [started for started, _ended in seen[2:]] == ["someone/another-audio-model", "someone/audio-model"]


@pytest.mark.unit
def test_a_remote_capability_serves_concurrent_requests(monkeypatch):
    """A remote service runs one model: its requests are not queued behind one another."""

    import threading

    from abstractmusic.backends.elevenlabs_music import ElevenLabsMusicBackend

    both_inside, inside, lock = threading.Event(), [], threading.Lock()

    def generate_audio(self, request):
        with lock:
            inside.append(1)
            if len(inside) == 2:
                both_inside.set()
        both_inside.wait(timeout=2)
        return GeneratedAsset(data=b"ID3", mime_type="audio/mpeg", metadata={})

    monkeypatch.setattr(ElevenLabsMusicBackend, "generate_audio", generate_audio)
    cap = _capability("abstractmusic:elevenlabs-music")
    threads = [threading.Thread(target=lambda: cap.t2m("a song", planning=False)) for _ in range(2)]
    for thread in threads:
        thread.start()
    assert both_inside.wait(timeout=5), "the second request waited for the first"
    for thread in threads:
        thread.join(timeout=5)


@pytest.mark.unit
def test_a_model_the_request_names_is_reported_as_named_by_the_request(monkeypatch):
    """Also when it is the model the backend would have chosen by default (MiniMax-Music3's
    own rule picks the 8-bit package or the published weights: `backend_default` either way)."""

    from abstractmusic.backends.minimax_music3 import MiniMaxMusic3Backend

    def generate_audio(self, request):
        return GeneratedAsset(data=_wav(), mime_type="audio/wav", metadata={"model_id": self._config.model_id})

    monkeypatch.setattr(MiniMaxMusic3Backend, "generate_audio", generate_audio)
    cap = _capability("abstractmusic:minimax-music3")
    own = cap._get_backend().get_capabilities().model_id
    default = cap.t2m("a song", planning=False)
    assert default.metadata["model_id"] == own and default.metadata["model_id_source"] == "backend_default"
    named = cap.t2m("a song", planning=False, model=own)
    assert named.metadata["model_id"] == own and named.metadata["model_id_source"] == "request"
    assert cap.t2m("a song", planning=False).metadata["model_id_source"] == "backend_default"
