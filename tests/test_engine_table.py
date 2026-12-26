"""The engine table (`abstractmusic.engines`) is the one declaration every surface reads."""

from __future__ import annotations

import dataclasses

import pytest

from abstractmusic import engines
from abstractmusic.engines import ENGINES, engine, load_backend, option_owners, resolve_engine_name


@pytest.mark.unit
def test_every_engine_loads_its_backend_and_config_classes():
    for spec in ENGINES:
        backend_cls, config_cls = load_backend(spec.name)
        assert backend_cls.__name__ == spec.backend_class and config_cls.__name__ == spec.config_class
        assert dataclasses.is_dataclass(config_cls)
        assert getattr(backend_cls, "backend_id", None) == spec.backend_id, spec.name


@pytest.mark.unit
def test_every_declared_option_and_setting_names_a_real_config_field():
    for spec in ENGINES:
        _, config_cls = load_backend(spec.name)
        fields = {f.name for f in dataclasses.fields(config_cls)}
        for dest, field_name in {**spec.options, **spec.settings}.items():
            if field_name is not None:
                assert field_name in fields, f"{spec.name}: --{dest} -> {config_cls.__name__}.{field_name}"
        if spec.downloads in {"optional", "explicit"}:
            assert "local_files_only" in fields, spec.name
        if spec.sent_text:
            assert "before_generate" in fields, spec.name
        if spec.remote:
            assert spec.credentials and spec.downloads == "none" and spec.default_model == "own", spec.name
            assert "api_key" in fields
        else:
            assert spec.extra and spec.runtime_imports, spec.name


@pytest.mark.unit
def test_names_and_aliases_resolve_and_checkpoint_aliases_select_a_model():
    assert resolve_engine_name("acestep15") == (engine("acestep15"), None)
    assert resolve_engine_name("ACE-15")[0].name == "acestep15"
    spec, checkpoint = resolve_engine_name("stable-audio-3-medium")
    assert spec.name == "stable-audio-3" and checkpoint == "stabilityai/stable-audio-3-medium"
    assert resolve_engine_name("no-such-engine") == (None, None)
    assert engine("minimax") is None  # an alias is not a name
    assert engines.engine_for_backend_id("abstractmusic:elevenlabs-music").name == "elevenlabs"


@pytest.mark.unit
def test_option_owners_is_the_inverse_of_the_declared_options():
    owners = option_owners()
    assert owners["download"] == frozenset({"acestep", "minimax-music3", "heartmula", "acestep15", "moss-soundeffect"})
    assert owners["shift"] == frozenset({"acestep", "acestep15", "moss-soundeffect"})
    assert owners["memory_mode"] == frozenset({"minimax-music3", "heartmula"})
    assert owners["torch_compile"] == frozenset({"stable-audio", "stable-audio-3"})
    assert "steps" not in owners  # a universal setting, not an engine-checked option


@pytest.mark.unit
def test_the_surfaces_read_the_table():
    from abstractmusic import cli
    from abstractmusic.integrations import abstractcore_plugin as plugin
    from abstractmusic.model_capabilities import GENERIC_BACKEND_KINDS, RUNNABLE_BACKEND_KINDS

    names = tuple(spec.name for spec in ENGINES)
    assert cli.SUPPORTED_BACKENDS == names == RUNNABLE_BACKEND_KINDS
    assert GENERIC_BACKEND_KINDS == tuple(s.name for s in ENGINES if s.generic) == ("diffusers",)
    assert cli.ENGINE_FLAGS == option_owners()
    assert cli.BACKEND_ALIASES["sa3"] == "stable-audio-3" and "acestep" not in cli.BACKEND_ALIASES
    assert set(plugin._BACKEND_ID_TO_KIND.values()) == {s.name for s in ENGINES if s.in_plugin}
    assert "musicgen" not in plugin._BACKEND_ID_TO_KIND.values()  # catalogue knowledge only
    assert plugin._REMOTE_BACKEND_KINDS == frozenset({"acemusic", "elevenlabs"})
    assert plugin._RUNTIME_IMPORTS_BY_EXTRA["minimax-music3-mlx"] == ("mlx", "numpy", "tokenizers", "huggingface_hub")


@pytest.mark.unit
def test_backends_package_exports_every_class_lazily():
    import abstractmusic.backends as backends

    for spec in ENGINES:
        assert getattr(backends, spec.backend_class).__name__ == spec.backend_class
        assert getattr(backends, spec.config_class).__name__ == spec.config_class
    with pytest.raises(AttributeError):
        backends.NoSuchBackend  # noqa: B018


@pytest.mark.unit
def test_web_ui_factory_builds_every_local_engine_without_downloading(monkeypatch):
    from abstractmusic.webui.engines import make_manager

    for spec in ENGINES:
        if spec.remote:
            continue
        model_id = "org/some-model" if spec.generic else {
            "acestep": "ACE-Step/acestep-v15-xl-turbo-diffusers",
            "musicgen": "facebook/musicgen-small",
            "stable-audio": "stabilityai/stable-audio-open-small",
            "stable-audio-3": "stabilityai/stable-audio-3-small-music",
            "minimax-music3": "MiniMaxAI/MiniMax-Music3",
            "heartmula": "HeartMuLa/HeartMuLa-oss-3B-happy-new-year",
            "acestep15": "ACE-Step/Ace-Step1.5",
            "moss-soundeffect": "OpenMOSS-Team/MOSS-SoundEffect-v2.0",
        }[spec.name]
        manager = make_manager(spec.name, model_id)
        cfg = manager.backend._config
        if "local_files_only" in {f.name for f in dataclasses.fields(type(cfg))}:
            assert cfg.local_files_only is True, spec.name
