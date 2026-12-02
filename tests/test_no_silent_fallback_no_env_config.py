"""Owner rule (2026-12-02): settings are never read from the environment; only credentials are.

For each formerly read variable: setting it changes nothing, and the explicit field does what the
variable did. No request is sent anywhere (urlopen, downloads and model loading are faked).
"""

import importlib
import io
import json
import os
import types
import wave

import pytest


@pytest.fixture(autouse=True)
def _forget_vendored_runtimes():
    """Importing the real vendored runtimes here must not leak into other test files (some replace
    `abstractmusic.vendor.stable_audio_open_min` in sys.modules with a fake, which only works while the
    real package was never imported)."""

    import sys

    import abstractmusic.vendor as vendor_pkg

    names = ("stable_audio_open_min", "stable_audio3_min")
    had_attr = {n: hasattr(vendor_pkg, n) for n in names}
    before = set(sys.modules)
    yield
    for key in set(sys.modules) - before:
        if key.startswith(tuple(f"abstractmusic.vendor.{n}" for n in names)):
            del sys.modules[key]
    for n in names:
        if not had_attr[n] and hasattr(vendor_pkg, n):
            delattr(vendor_pkg, n)


class _Response:
    def __init__(self, data: bytes, content_type: str):
        self._data = bytes(data)
        self.headers = {"content-type": content_type}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._data


def _wav(seconds=1.0, rate=48000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


@pytest.mark.unit
def test_acemusic_base_url_variable_is_ignored_and_the_field_is_used(monkeypatch):
    import base64

    from abstractmusic.backends.acemusic import AceMusicBackend, AceMusicBackendConfig
    from abstractmusic.types import AudioGenerationRequest

    monkeypatch.setenv("ACEMUSIC_BASE_URL", "http://from-env.invalid")
    monkeypatch.setenv("ACEMUSIC_API_KEY", "credential-from-env")
    assert AceMusicBackendConfig.from_env().base_url == "https://api.acemusic.ai"
    assert AceMusicBackendConfig.from_env().api_key == "credential-from-env"  # credentials still come from the env
    assert AceMusicBackend().config.base_url == "https://api.acemusic.ai"

    urls = []
    body = {"choices": [{"message": {"audio": [{"audio_url": {"url": "data:audio/wav;base64," + base64.b64encode(_wav()).decode()}}]}}]}

    def _urlopen(request, timeout):
        urls.append(request.full_url)
        return _Response(json.dumps(body).encode(), "application/json")

    monkeypatch.setattr("abstractmusic.backends.acemusic.urllib.request.urlopen", _urlopen)
    backend = AceMusicBackend(config=AceMusicBackendConfig(base_url="http://explicit.invalid:8001"))
    backend.generate_audio(AudioGenerationRequest(prompt="x", duration_s=1.0))
    assert urls == ["http://explicit.invalid:8001/v1/chat/completions"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "variable,value",
    [("ELEVENLABS_BASE_URL", "http://from-env.invalid"), ("ELEVENLABS_MUSIC_MODEL", "music_v2"),
     ("ELEVENLABS_MUSIC_OUTPUT_FORMAT", "pcm_44100")],
)
def test_elevenlabs_setting_variables_are_ignored_and_the_fields_are_used(monkeypatch, variable, value):
    from abstractmusic.backends.elevenlabs_music import ElevenLabsMusicBackend, ElevenLabsMusicBackendConfig
    from abstractmusic.types import AudioGenerationRequest

    monkeypatch.setenv(variable, value)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "credential-from-env")
    default = ElevenLabsMusicBackendConfig.from_env()
    assert (default.base_url, default.model, default.output_format) == ("https://api.elevenlabs.io", "music_v1", None)
    assert default.api_key == "credential-from-env"

    sent = []
    mp3 = bytes([0xFF, 0xFB, 0x90, 0x00]) + b"\x00" * 32

    def _urlopen(request, timeout):
        sent.append({"url": request.full_url, "payload": json.loads(request.data.decode())})
        return _Response(mp3, "audio/mpeg")

    monkeypatch.setattr("abstractmusic.backends.elevenlabs_music.urllib.request.urlopen", _urlopen)
    backend = ElevenLabsMusicBackend(
        config=ElevenLabsMusicBackendConfig(
            base_url="http://explicit.invalid", api_key="k", model="music_v2_5", output_format="mp3_22050_32"
        )
    )
    meta = backend.generate_audio(AudioGenerationRequest(prompt="x", duration_s=5.0, format="mp3")).metadata
    assert sent[0]["url"] == "http://explicit.invalid/v1/music?output_format=mp3_22050_32"
    assert sent[0]["payload"]["model_id"] == "music_v2_5" and meta["model_id"] == "music_v2_5"


def _vendor_utils(package):
    return importlib.import_module(f"abstractmusic.vendor.{package}.models.utils")


@pytest.mark.unit
@pytest.mark.parametrize("package", ["stable_audio_open_min", "stable_audio3_min"])
def test_enable_torch_compile_variable_is_ignored_and_the_compile_flag_is_explicit(monkeypatch, package):
    pytest.importorskip("torch")
    monkeypatch.setenv("ENABLE_TORCH_COMPILE", "1")
    utils = importlib.reload(_vendor_utils(package))
    try:
        assert utils.torch_compile_enabled() is False

        compiled = []
        monkeypatch.setattr(utils.torch, "compile", lambda fn, *a, **k: compiled.append(fn) or (lambda *x: ("compiled", x)))
        wrapped = utils.compile(lambda v: ("eager", v))  # decorated at import time, like the vendored modules
        assert wrapped(1) == ("eager", 1) and compiled == []
        utils.set_torch_compile(True)  # what the backend's torch_compile field does (below)
        assert wrapped(2) == ("compiled", (2,)) and len(compiled) == 1
    finally:
        utils.set_torch_compile(False)


@pytest.mark.unit
def test_backend_torch_compile_fields_drive_the_vendored_flags():
    pytest.importorskip("torch")
    from abstractmusic.backends import stable_audio as sa
    from abstractmusic.backends import stable_audio_3 as sa3

    try:
        sa._apply_runtime_flags(sa.StableAudioBackendConfig(torch_compile=True))
        assert _vendor_utils("stable_audio_open_min").torch_compile_enabled() is True
        sa._apply_runtime_flags(sa.StableAudioBackendConfig())
        assert _vendor_utils("stable_audio_open_min").torch_compile_enabled() is False
        sa3._apply_runtime_flags(sa3.StableAudio3BackendConfig(torch_compile=True))
        assert _vendor_utils("stable_audio3_min").torch_compile_enabled() is True
        sa3._apply_runtime_flags(sa3.StableAudio3BackendConfig())
        assert _vendor_utils("stable_audio3_min").torch_compile_enabled() is False
    finally:
        _vendor_utils("stable_audio_open_min").set_torch_compile(False)
        _vendor_utils("stable_audio3_min").set_torch_compile(False)


@pytest.mark.unit
def test_sat_verbose_variable_is_ignored(monkeypatch):
    monkeypatch.setenv("SAT_VERBOSE", "1")
    verbose = importlib.reload(importlib.import_module("abstractmusic.vendor.stable_audio3_min.verbose"))
    assert verbose.VERBOSE is False
    verbose.set_verbose(True)
    assert verbose.VERBOSE is True
    verbose.set_verbose(False)


@pytest.mark.unit
def test_sa3_token_is_passed_explicitly_and_never_written_to_the_environment(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    import abstractmusic.backends.stable_audio_3 as sa3
    import abstractmusic.vendor.stable_audio3_min.factory as factory

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "token-from-env")
    (tmp_path / "model_config.json").write_text(json.dumps({"model": {"conditioning": {"configs": []}}}))
    downloads, factory_tokens = [], []

    def _download(repo_id, filename, token=None):
        downloads.append((filename, token))
        return str(tmp_path / filename)

    class _Model:
        def state_dict(self):
            return {}

        def load_state_dict(self, state, strict=True):
            pass

        def to(self, *a):
            return self

        def eval(self):
            return self

        def requires_grad_(self, *a):
            return self

    monkeypatch.setattr(sa3, "_lazy_import_huggingface_hub", lambda: _download)
    monkeypatch.setattr(sa3, "_lazy_import_safetensors", lambda: (lambda path: {}))
    monkeypatch.setattr(
        factory, "create_diffusion_cond_from_config", lambda cfg, hf_token=None: factory_tokens.append(hf_token) or _Model()
    )

    runtime = sa3._StableAudio3Runtime(sa3.StableAudio3BackendConfig(device="cpu"))
    runtime.load()
    assert downloads == [("model_config.json", "token-from-env"), ("model.safetensors", "token-from-env")]
    assert factory_tokens == ["token-from-env"]
    assert "HF_TOKEN" not in os.environ

    downloads.clear(), factory_tokens.clear()
    runtime = sa3._StableAudio3Runtime(sa3.StableAudio3BackendConfig(device="cpu", hf_token="explicit-token"))
    runtime.load()
    assert {t for _f, t in downloads} == {"explicit-token"} and factory_tokens == ["explicit-token"]
    assert "explicit-token" not in repr(runtime.config)


@pytest.mark.unit
def test_sa3_text_encoder_load_uses_library_apis_not_the_environment(monkeypatch):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from huggingface_hub.utils import are_progress_bars_disabled
    from transformers.utils import logging as hf_logging

    from abstractmusic.vendor.stable_audio3_min.models.conditioners import T5GemmaConditioner

    seen = {}

    def _from_pretrained(cls, *args, **kwargs):
        seen.setdefault(cls.__name__, kwargs)
        seen["during"] = (are_progress_bars_disabled(), hf_logging.get_verbosity())
        if cls.__name__ == "AutoConfig":
            return types.SimpleNamespace()
        stub = types.SimpleNamespace()
        stub.train = lambda *a: stub
        stub.requires_grad_ = lambda *a: stub
        return stub

    for name in ("T5GemmaEncoderModel", "AutoTokenizer", "AutoConfig"):
        monkeypatch.setattr(getattr(transformers, name), "from_pretrained", classmethod(_from_pretrained))
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    monkeypatch.delenv("TRANSFORMERS_VERBOSITY", raising=False)
    before = (are_progress_bars_disabled(), hf_logging.get_verbosity())
    environ_before = dict(os.environ)

    T5GemmaConditioner(output_dim=768, repo_id="org/repo", subfolder="t5gemma-b-b-ul2", token="secret")

    assert seen["during"] == (True, hf_logging.ERROR)
    assert (are_progress_bars_disabled(), hf_logging.get_verbosity()) == before  # restored
    assert dict(os.environ) == environ_before  # nothing written to the process environment
    assert seen["AutoTokenizer"] == {"subfolder": "t5gemma-b-b-ul2", "token": "secret"}
