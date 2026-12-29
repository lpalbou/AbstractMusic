"""ElevenLabs Music: no clamped length, no cut prompt, no invented styles, no relabelled bytes."""

import io
import json
import wave

import pytest

MP3 = b"ID3\x03\x00\x00\x00\x00\x00\x00" + bytes([0xFF, 0xFB, 0x90, 0x00]) + b"\x00" * 32


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\x00\x00" * 10)
    return buf.getvalue()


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


def _backend(monkeypatch, *, data=MP3, content_type="audio/mpeg", sent=None, **config):
    from abstractmusic.backends.elevenlabs_music import ElevenLabsMusicBackend, ElevenLabsMusicBackendConfig

    def _urlopen(request, timeout):
        if sent is not None:
            sent.append({"url": request.full_url, "payload": json.loads(request.data.decode())})
        return _Response(data, content_type)

    monkeypatch.setattr("abstractmusic.backends.elevenlabs_music.urllib.request.urlopen", _urlopen)
    return ElevenLabsMusicBackend(config=ElevenLabsMusicBackendConfig(base_url="https://api.example.test", api_key="k", **config))


def _req(**kw):
    from abstractmusic.types import AudioGenerationRequest

    kw.setdefault("prompt", "upbeat synth pop")
    kw.setdefault("format", "mp3")
    kw.setdefault("duration_s", 12.0)
    return AudioGenerationRequest(**kw)


@pytest.mark.unit
@pytest.mark.parametrize("seconds", [1.0, 900.0])
def test_b6_out_of_range_duration_is_an_error_not_clamped(monkeypatch, seconds):
    from abstractmusic.prompt_planner import MusicRequestError

    sent = []
    backend = _backend(monkeypatch, sent=sent)
    with pytest.raises(MusicRequestError, match="3 to 600 s"):
        backend.generate_audio(_req(duration_s=seconds))
    assert sent == []


@pytest.mark.unit
def test_b6_over_long_prompt_is_an_error_not_cut(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    sent = []
    backend = _backend(monkeypatch, sent=sent)
    with pytest.raises(MusicRequestError, match=r'at most 4100 \("maxLength": 4100 in the provider\'s API spec'):
        backend.generate_audio(_req(prompt="x" * 4101))
    assert sent == []


@pytest.mark.unit
def test_b6_backend_plan_adds_no_style_the_caller_did_not_state(monkeypatch):
    sent = []
    backend = _backend(monkeypatch, sent=sent)
    meta = backend.generate_audio(_req(negative_prompt="drums", duration_s=40.0)).metadata
    plan = sent[0]["payload"]["composition_plan"]
    styles = [s for sec in plan["sections"] for s in sec["positive_local_styles"] + sec["negative_local_styles"]]
    assert styles == []  # formerly "stronger drums", "highest energy", ... were invented
    assert plan["positive_global_styles"] == ["upbeat synth pop"]
    assert plan["negative_global_styles"] == ["drums"]
    assert sum(sec["duration_ms"] for sec in plan["sections"]) == 40000
    assert meta["composition_plan_source"] == "backend_translation_of_request"
    assert meta["composition_plan_sent"] == plan


@pytest.mark.unit
def test_b6_lyric_sections_too_short_for_the_length_are_an_error_not_a_longer_song(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend = _backend(monkeypatch)
    lyrics = "\n".join(f"[S{i}]\nline {i}" for i in range(5))
    with pytest.raises(MusicRequestError, match="per section"):
        backend.generate_audio(_req(lyrics=lyrics, duration_s=12.0))


@pytest.mark.unit
def test_b6_caller_plan_conflicting_fields_are_errors_not_dropped(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    plan = {"positive_global_styles": ["pop"], "negative_global_styles": [], "sections": [
        {"section_name": "A", "positive_local_styles": [], "negative_local_styles": [], "duration_ms": 12000, "lines": []}]}
    backend = _backend(monkeypatch)
    with pytest.raises(MusicRequestError, match="prompt"):
        backend.generate_audio(_req(composition_plan=plan))
    sent = []
    backend = _backend(monkeypatch, sent=sent)
    meta = backend.generate_audio(_req(prompt="", composition_plan=plan)).metadata
    assert sent[0]["payload"]["composition_plan"]["sections"][0]["duration_ms"] == 12000
    assert meta["composition_plan_source"] == "request"


@pytest.mark.unit
def test_b6_caller_plan_section_without_duration_is_an_error_not_10s(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    plan = {"positive_global_styles": ["pop"], "negative_global_styles": [], "sections": [{"section_name": "A", "lines": []}]}
    backend = _backend(monkeypatch)
    with pytest.raises(MusicRequestError, match="no duration_ms"):
        backend.generate_audio(_req(prompt="", duration_s=None, composition_plan=plan))


@pytest.mark.unit
def test_b5_wav_is_refused_before_any_request(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    sent = []
    backend = _backend(monkeypatch, data=MP3, content_type="audio/mpeg", sent=sent)
    with pytest.raises(MusicRequestError, match="no WAV output format"):
        backend.generate_audio(_req(format="wav"))
    assert sent == []


@pytest.mark.unit
def test_b5_returned_bytes_of_another_container_are_an_error_not_relabelled(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    backend = _backend(monkeypatch, data=_wav(), content_type="audio/wav")
    with pytest.raises(AbstractMusicError, match="format='mp3' was requested"):
        backend.generate_audio(_req(format="mp3"))


@pytest.mark.unit
def test_b5_configured_output_format_cannot_override_the_requested_format(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    sent = []
    backend = _backend(monkeypatch, output_format="pcm_44100", sent=sent)
    with pytest.raises(MusicRequestError, match="pcm_44100"):
        backend.generate_audio(_req(format="mp3"))
    with pytest.raises(MusicRequestError, match="pcm_44100"):
        backend.generate_audio(_req(format=None))
    assert sent == []


@pytest.mark.unit
def test_no_format_means_the_configured_mp3_recorded_as_backend_default(monkeypatch):
    sent = []
    backend = _backend(monkeypatch, sent=sent)
    meta = backend.generate_audio(_req(format=None)).metadata
    assert meta["format"] == "mp3" and meta["format_source"] == "backend_default"
    assert sent[0]["url"].endswith("output_format=mp3_44100_128")


@pytest.mark.unit
def test_b10_seed_in_prompt_mode_is_an_error_not_a_warning(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend = _backend(monkeypatch)
    with pytest.raises(MusicRequestError, match="seed"):
        backend.generate_audio(_req(seed=5))


@pytest.mark.unit
def test_prompt_mode_carries_bpm_key_metre_in_the_prompt_and_records_it(monkeypatch):
    sent = []
    backend = _backend(monkeypatch, sent=sent)
    meta = backend.generate_audio(_req(extra={"bpm": "124", "keyscale": "A minor", "timesignature": "4/4"})).metadata
    assert sent[0]["payload"]["prompt"] == "upbeat synth pop, 124 BPM, A minor, 4/4 time signature"
    assert meta["prompt_additions"] == ("124 BPM", "A minor", "4/4 time signature")


@pytest.mark.unit
def test_unknown_composition_mode_unknown_extra_and_instrumental_with_lyrics_are_errors(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend = _backend(monkeypatch)
    with pytest.raises(MusicRequestError, match="composition_mode"):
        backend.generate_audio(_req(extra={"composition_mode": "freestyle"}))
    with pytest.raises(MusicRequestError, match="voice"):
        backend.generate_audio(_req(extra={"voice": "x"}))
    with pytest.raises(MusicRequestError, match="lyrics would not be sung"):
        backend.generate_audio(_req(lyrics="[Verse]\nhi", extra={"instrumental": "yes"}))


@pytest.mark.unit
def test_b1_the_requested_model_is_the_one_reported(monkeypatch):
    """The API confirms no model: the id reported is the requested one; who named it is
    MusicManager's report (one vocabulary), not this backend's."""

    backend = _backend(monkeypatch)
    meta = backend.generate_audio(_req()).metadata
    assert meta["model_id"] == "music_v1"
    assert meta["requested_model_id"] == "music_v1"
    assert "model_id_source" not in meta


@pytest.mark.unit
def test_seed_outside_the_documented_range_is_refused_in_plan_mode(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    sent = []
    backend = _backend(monkeypatch, sent=sent)
    backend.generate_audio(_req(lyrics="[Verse]\nhi", seed=2147483647))
    assert sent[-1]["payload"]["seed"] == 2147483647
    with pytest.raises(MusicRequestError, match="2147483647"):
        backend.generate_audio(_req(lyrics="[Verse]\nhi", seed=2147483648))


@pytest.mark.unit
def test_documented_plan_limits_sections_and_styles_are_refused_before_the_request(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    def section(i):
        return {"section_name": f"S{i}", "positive_local_styles": [], "negative_local_styles": [], "duration_ms": 3000, "lines": []}

    sent = []
    backend = _backend(monkeypatch, sent=sent)
    too_many = {"positive_global_styles": [], "negative_global_styles": [], "sections": [section(i) for i in range(31)]}
    with pytest.raises(MusicRequestError, match="31 sections; the API accepts at most 30"):
        backend.generate_audio(_req(prompt="", duration_s=None, composition_plan=too_many))
    styles = {"positive_global_styles": [f"s{i}" for i in range(51)], "negative_global_styles": [], "sections": [section(0)]}
    with pytest.raises(MusicRequestError, match="51 styles; the API accepts at most 50"):
        backend.generate_audio(_req(prompt="", duration_s=None, composition_plan=styles))
    assert sent == []


@pytest.mark.unit
def test_music_v1_results_carry_the_documented_deprecation(monkeypatch, capsys):
    backend = _backend(monkeypatch)
    meta = backend.generate_audio(_req()).metadata
    assert meta["deprecation"] == {
        "model": "music_v1", "removal_date": "2027-01-31", "replacement": "music_v2_5",
        "source": "https://elevenlabs.io/docs/overview/models",
    }
    assert capsys.readouterr().err == ""


@pytest.mark.unit
def test_undocumented_instrumental_spelling_is_lyrics_not_force_instrumental(monkeypatch):
    sent = []
    backend = _backend(monkeypatch, sent=sent)
    backend.generate_audio(_req(lyrics="inst"))
    payload = sent[0]["payload"]
    assert "force_instrumental" not in payload and payload["composition_plan"]["sections"][0]["lines"] == ["inst"]


@pytest.mark.unit
def test_sample_rate_follows_the_configured_output_format(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    mp3_22050 = bytes([0xFF, 0xF3, 0x90, 0x00]) + b"\x00" * 32  # MPEG-2 layer III, 22050 Hz
    sent = []
    backend = _backend(monkeypatch, data=mp3_22050, output_format="mp3_22050_32", sent=sent)
    assert backend.get_capabilities().sample_rates_hz == (22050,)
    with pytest.raises(MusicRequestError, match="produces 22050 Hz"):
        backend.generate_audio(_req(sample_rate=44100))
    assert sent == []
    meta = backend.generate_audio(_req(sample_rate=22050)).metadata
    assert meta["sampling_rate"] == 22050 and meta["sampling_rate_source"] == "response"
    assert _backend(monkeypatch).get_capabilities().sample_rates_hz == (44100,)
