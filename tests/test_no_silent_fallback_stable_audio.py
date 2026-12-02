"""Stable Audio Open: the requested length is the returned length; no unrequested CPU retry."""

import io
import types
import wave

import numpy as np
import pytest

SR = 44100
WINDOW = 524288  # the checkpoint's fixed sample_size (11.889 s)


def _backend(monkeypatch, *, device="cpu", fail_on=None, opt_in=False):
    from abstractmusic.backends import stable_audio as sa

    backend = sa.StableAudioBackend(config=sa.StableAudioBackendConfig(device=device, auto_retry_cpu_on_mps_error=opt_in))
    state = {"calls": [], "loads": []}

    def _preload(device_override=None):
        if backend._model is not None:
            return
        dev = device_override or ("mps" if device == "auto" else device)
        state["loads"].append(dev)
        backend._model = types.SimpleNamespace()
        backend._model_config = {"sample_rate": SR, "sample_size": WINDOW}
        backend._device = dev

    def _generate(**kw):
        state["calls"].append({"device": backend._device, **kw})
        if fail_on and backend._device == fail_on:
            raise RuntimeError("MPS backend out of memory")
        return [np.zeros((2, WINDOW), dtype=np.float32) + 0.1]

    monkeypatch.setattr(backend, "preload", _preload)
    monkeypatch.setattr(backend, "_generate_with_current_device", _generate)
    return backend, state


def _req(**kw):
    from abstractmusic.types import AudioGenerationRequest

    kw.setdefault("prompt", "rain on a tin roof")
    kw.setdefault("duration_s", 3.0)
    return AudioGenerationRequest(**kw)


@pytest.mark.unit
def test_b7_three_seconds_asked_three_seconds_returned(monkeypatch):
    backend, _ = _backend(monkeypatch)
    asset = backend.generate_audio(_req(duration_s=3.0))
    with wave.open(io.BytesIO(asset.data), "rb") as w:
        assert w.getnframes() == 3 * SR  # formerly the whole 11.889 s window
    assert asset.metadata["duration_enforcement"]["trimmed_samples"] == WINDOW - 3 * SR


@pytest.mark.unit
def test_b2_explicit_mps_runtime_error_is_not_retried_on_cpu(monkeypatch):
    from abstractmusic.backends._request_checks import DeviceRunError

    backend, state = _backend(monkeypatch, device="mps", fail_on="mps")
    with pytest.raises(DeviceRunError, match="out of memory") as info:
        backend.generate_audio(_req())
    assert isinstance(info.value.__cause__, RuntimeError)
    assert state["loads"] == ["mps"]


@pytest.mark.unit
def test_b2_auto_with_opt_in_retries_and_records(monkeypatch):
    backend, state = _backend(monkeypatch, device="auto", fail_on="mps", opt_in=True)
    meta = backend.generate_audio(_req()).metadata
    assert state["loads"] == ["mps", "cpu"]
    assert meta["device"] == "cpu" and meta["device_fallback_from"] == "mps"
    assert backend._config.device == "auto"


@pytest.mark.unit
def test_b10_random_seed_is_drawn_here_passed_and_recorded(monkeypatch):
    backend, state = _backend(monkeypatch)
    meta = backend.generate_audio(_req()).metadata
    assert meta["seed_source"] == "random" and state["calls"][-1]["seed"] == meta["seed"] >= 0
    meta = backend.generate_audio(_req(seed="9")).metadata
    assert state["calls"][-1]["seed"] == 9 and meta["seed"] == 9


@pytest.mark.unit
def test_b5_b12_direct_call_refuses_what_it_would_ignore(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend, _ = _backend(monkeypatch)
    for kw, pattern in (
        ({"format": "mp3"}, "format"),
        ({"lyrics": "la la"}, "lyrics"),
        ({"sample_rate": 48000}, "produces 44100 Hz"),
        ({"extra": {"bpm": 120}}, "bpm"),
        ({"extra": {"instrumental": "maybe"}}, "instrumental"),
    ):
        with pytest.raises(MusicRequestError, match=pattern):
            backend.generate_audio(_req(**kw))
