"""Shared strict request parsing (backends/_request_checks.py)."""

import io
import wave

import pytest


def _wav(frames: int, rate: int = 48000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * channels * frames)
    return buf.getvalue()


@pytest.mark.unit
@pytest.mark.parametrize("text,expected", [("false", False), ("0", False), ("off", False), ("No", False), ("true", True), ("on", True), (1, True), (None, None)])
def test_parse_bool_reads_words_strictly(text, expected):
    from abstractmusic.backends._request_checks import parse_bool

    assert parse_bool(text, field="instrumental", backend="B") is expected


@pytest.mark.unit
@pytest.mark.parametrize("text", ["maybe", "enabled", 2, 0.5, ""])
def test_parse_bool_refuses_anything_else(text):
    from abstractmusic.backends._request_checks import parse_bool
    from abstractmusic.prompt_planner import MusicRequestError

    with pytest.raises(MusicRequestError, match="instrumental must be true or false"):
        parse_bool(text, field="instrumental", backend="B")


@pytest.mark.unit
def test_parse_seed_accepts_int_and_integer_text_only():
    from abstractmusic.backends._request_checks import parse_seed, resolve_seed
    from abstractmusic.prompt_planner import MusicRequestError

    assert parse_seed("42", backend="B") == 42
    assert parse_seed(42, backend="B") == 42
    for bad in (42.0, "4.2", -1, True, "x"):
        with pytest.raises(MusicRequestError, match="seed"):
            parse_seed(bad, backend="B")
    seed, source = resolve_seed(None, backend="B")
    assert isinstance(seed, int) and source == "random"
    assert resolve_seed("7", backend="B") == (7, "request")


@pytest.mark.unit
def test_refuse_unknown_extra_lists_unknown_and_accepted_keys():
    from abstractmusic.backends._request_checks import refuse_unknown_extra
    from abstractmusic.prompt_planner import MusicRequestError

    assert refuse_unknown_extra({"bpm": 120, "keyscale": None}, {"bpm"}, backend="B") == {"bpm": 120}
    assert refuse_unknown_extra({"composition_mode": "auto"}, set(), backend="B", neutral={"composition_mode": ("auto",)}) == {}
    with pytest.raises(MusicRequestError, match=r"voice.*accepts in extra: bpm"):
        refuse_unknown_extra({"voice": "x", "bpm": 1}, {"bpm"}, backend="B")


@pytest.mark.unit
def test_sample_rate_must_match_or_be_omitted():
    from abstractmusic.backends._request_checks import check_sample_rate
    from abstractmusic.prompt_planner import MusicRequestError

    check_sample_rate(None, 48000, backend="B")
    check_sample_rate(48000, 48000, backend="B")
    with pytest.raises(MusicRequestError, match="produces 48000 Hz"):
        check_sample_rate(44100, 48000, backend="B")
    with pytest.raises(MusicRequestError, match="cannot be guaranteed"):
        check_sample_rate(44100, None, backend="B")


@pytest.mark.unit
def test_fit_wav_trims_to_exact_length_and_refuses_short_audio():
    from abstractmusic.backends._request_checks import fit_wav_to_duration, wav_frames
    from abstractmusic.errors import AbstractMusicError

    out, report = fit_wav_to_duration(_wav(50000), duration_s=1.0, backend="B")
    assert wav_frames(out) == (48000, 48000)
    assert report["trimmed_samples"] == 2000
    with pytest.raises(AbstractMusicError, match="shorter than requested"):
        fit_wav_to_duration(_wav(47999), duration_s=1.0, backend="B")


@pytest.mark.unit
def test_sniff_audio_names_container_and_rate():
    from abstractmusic.backends._request_checks import sniff_audio

    assert sniff_audio(_wav(10, rate=44100)) == ("wav", 44100)
    assert sniff_audio(b"ID3\x03\x00\x00\x00\x00\x00\x00" + bytes([0xFF, 0xFB, 0x90, 0x00]))[0] == "mp3"
    assert sniff_audio(bytes([0xFF, 0xFB, 0x90, 0x00]) + b"\x00" * 8) == ("mp3", 44100)
    assert sniff_audio(b'{"detail": "error"}') == (None, None)
