"""Stable Audio 3: strict weights, named dtype or error, no unrequested CPU retry, exact length."""

import glob
import io
import json
import types
import wave
from pathlib import Path

import numpy as np
import pytest

SR = 44100


class _Tensor:
    def __init__(self, *shape):
        self.shape = tuple(shape)


class _Module:
    def __init__(self, shapes):
        self._shapes = dict(shapes)
        self.loaded = None

    def state_dict(self):
        return {k: _Tensor(*v) for k, v in self._shapes.items()}

    def load_state_dict(self, state, strict=True):
        self.loaded = (sorted(state), strict)


@pytest.mark.unit
def test_b4_mismatched_checkpoint_raises_and_lists_the_tensors():
    from abstractmusic.backends.stable_audio_3 import _load_state_dict_strict
    from abstractmusic.errors import AbstractMusicError

    model = _Module({"a.weight": (2, 2), "b.weight": (3,), "c.bias": (4,)})
    ckpt = {"a.weight": _Tensor(2, 2), "b.weight": _Tensor(5,), "extra.weight": _Tensor(1,)}
    with pytest.raises(AbstractMusicError) as info:
        _load_state_dict_strict(model, ckpt)
    text = str(info.value)
    assert "1 missing from the checkpoint: c.bias" in text
    assert "1 unexpected in the checkpoint: extra.weight" in text
    assert "1 with a different shape: b.weight (model (3,), checkpoint (5,))" in text
    assert model.loaded is None  # nothing loaded


@pytest.mark.unit
def test_b4_matching_checkpoint_loads_strictly():
    from abstractmusic.backends.stable_audio_3 import _load_state_dict_strict

    model = _Module({"a.weight": (2, 2)})
    _load_state_dict_strict(model, {"a.weight": _Tensor(2, 2)})
    assert model.loaded == (["a.weight"], True)


_SNAPSHOTS = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--stabilityai--stable-audio-3-*/snapshots/*")))


@pytest.mark.unit
@pytest.mark.skipif(not _SNAPSHOTS, reason="no Stable Audio 3 checkpoint in the Hugging Face cache")
@pytest.mark.parametrize("snapshot", _SNAPSHOTS)
def test_b4_real_checkpoint_headers_match_the_module_exactly(monkeypatch, snapshot):
    """Header-only (no weights read): the module built on the meta device expects exactly the
    tensor names and shapes model.safetensors contains, so the strict load cannot drop any."""

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from abstractmusic.backends._request_checks import safetensors_header_shapes
    from abstractmusic.backends.stable_audio_3 import _normalize_config_for_selected_repo
    from abstractmusic.vendor.stable_audio3_min.factory import create_diffusion_cond_from_config

    stub = torch.nn.Module()
    for name in ("T5GemmaEncoderModel", "AutoTokenizer", "AutoConfig"):
        monkeypatch.setattr(getattr(transformers, name), "from_pretrained", classmethod(
            lambda cls, *a, **k: types.SimpleNamespace() if cls.__name__ == "AutoConfig" else stub))
    repo = "stabilityai/" + Path(snapshot).parents[1].name.split("--", 2)[2]
    config = _normalize_config_for_selected_repo(json.loads(Path(snapshot, "model_config.json").read_text()), repo)
    with torch.device("meta"):
        model = create_diffusion_cond_from_config(config)
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert safetensors_header_shapes(str(Path(snapshot, "model.safetensors"))) == expected


class _Runtime:
    def __init__(self, config, *, fail=None, seconds=None):
        self.config = config
        self.device = "mps" if config.device in {"auto", "mps"} else config.device
        self.model_half = False
        self.dtype_name = "float32"
        self.calls = []
        self._fail = fail
        self._seconds = seconds

    def load(self):
        pass

    def unload(self):
        pass

    def _sample_rate(self):
        return SR

    def generate(self, **kw):
        self.calls.append(kw)
        if self._fail and self.device == self._fail:
            raise RuntimeError("MPS kernel failure")
        n = int(round((self._seconds or kw["duration_s"] + 0.5) * SR))
        return [np.zeros((2, n), dtype=np.float32)]


def _backend(monkeypatch, *, fail=None, seconds=None, **cfg):
    import abstractmusic.backends.stable_audio_3 as sa3

    runtimes = []

    def _make(config):
        rt = _Runtime(config, fail=fail, seconds=seconds)
        runtimes.append(rt)
        return rt

    monkeypatch.setattr(sa3, "_StableAudio3Runtime", _make)
    monkeypatch.setattr(sa3, "_lazy_import_torch", lambda: types.SimpleNamespace())
    return sa3.StableAudio3Backend(config=sa3.StableAudio3BackendConfig(**cfg)), runtimes


def _req(**kw):
    from abstractmusic.types import AudioGenerationRequest

    kw.setdefault("prompt", "arcade synth")
    kw.setdefault("duration_s", 2.0)
    return AudioGenerationRequest(**kw)


@pytest.mark.unit
@pytest.mark.parametrize("dtype,device", [("float16", "cpu"), ("float16", "mps"), ("bfloat16", "cuda"), ("fp8", "cpu")])
def test_b3_explicit_dtype_that_cannot_run_is_an_error(dtype, device):
    from abstractmusic.backends.stable_audio_3 import _resolve_model_half
    from abstractmusic.prompt_planner import MusicRequestError

    with pytest.raises(MusicRequestError, match="torch_dtype"):
        _resolve_model_half(dtype, device=device)
    assert _resolve_model_half("auto", device="cpu") is False
    assert _resolve_model_half("float16", device="cuda") is True


@pytest.mark.unit
def test_b2_explicit_mps_runtime_error_is_not_retried(monkeypatch):
    from abstractmusic.backends._request_checks import DeviceRunError

    backend, runtimes = _backend(monkeypatch, fail="mps", device="mps")
    with pytest.raises(DeviceRunError, match="MPS kernel failure"):
        backend.generate_audio(_req())
    assert len(runtimes) == 1


@pytest.mark.unit
def test_b2_auto_with_opt_in_retries_and_records(monkeypatch):
    backend, runtimes = _backend(monkeypatch, fail="mps", device="auto", auto_retry_cpu_on_mps_error=True)
    meta = backend.generate_audio(_req()).metadata
    assert runtimes[-1].config.device == "cpu" and meta["device_fallback_from"] == "mps"
    assert backend._config.device == "auto"


@pytest.mark.unit
def test_b7_b10_exact_length_and_recorded_random_seed(monkeypatch):
    backend, runtimes = _backend(monkeypatch, device="cpu")
    asset = backend.generate_audio(_req(duration_s=2.0))
    with wave.open(io.BytesIO(asset.data), "rb") as w:
        assert w.getnframes() == 2 * SR
    assert asset.metadata["seed_source"] == "random"
    assert runtimes[-1].calls[-1]["seed"] == asset.metadata["seed"]
    assert asset.metadata["dtype"] == "float32"


@pytest.mark.unit
def test_b7_shorter_than_requested_is_an_error(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    backend, _ = _backend(monkeypatch, device="cpu", seconds=1.0)
    with pytest.raises(AbstractMusicError, match="shorter than requested"):
        backend.generate_audio(_req(duration_s=2.0))


@pytest.mark.unit
def test_b9_b12_strict_extra_values_and_unknown_keys(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend, _ = _backend(monkeypatch, device="cpu")
    with pytest.raises(MusicRequestError, match="chunked_decode must be true or false"):
        backend.generate_audio(_req(extra={"chunked_decode": "maybe"}))
    with pytest.raises(MusicRequestError, match="bpm"):
        backend.generate_audio(_req(extra={"bpm": 120}))
    with pytest.raises(MusicRequestError, match="produces 44100 Hz"):
        backend.generate_audio(_req(sample_rate=48000))
    with pytest.raises(MusicRequestError, match="format"):
        backend.generate_audio(_req(format="flac"))
