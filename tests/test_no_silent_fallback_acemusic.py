"""ACE Music: what was asked is sent, or the call fails; what answered is recorded."""

import base64
import io
import json
import wave

import pytest


def _wav(seconds: float, rate: int = 48000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * 2 * int(round(seconds * rate)))
    return buf.getvalue()


class _Response:
    def __init__(self, data: bytes):
        self._data = bytes(data)
        self.headers = {"content-type": "application/json"}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._data


def _backend(monkeypatch, *, audio: bytes, mime: str = "audio/wav", served_model="__same__", model=None, sent=None):
    from abstractmusic.backends.acemusic import AceMusicBackend, AceMusicBackendConfig

    body = {"choices": [{"message": {"content": "ok", "audio": [{"audio_url": {"url": f"data:{mime};base64," + base64.b64encode(audio).decode()}}]}}]}
    if served_model == "__same__":
        served_model = model
    if served_model is not None:
        body["model"] = served_model

    def _urlopen(request, timeout):
        if sent is not None:
            sent.append(json.loads(request.data.decode()))
        return _Response(json.dumps(body).encode())

    monkeypatch.setattr("abstractmusic.backends.acemusic.urllib.request.urlopen", _urlopen)
    return AceMusicBackend(config=AceMusicBackendConfig(base_url="https://api.example.test", api_key="k", model=model))


def _req(**kw):
    from abstractmusic.types import AudioGenerationRequest

    kw.setdefault("prompt", "calm piano")
    kw.setdefault("duration_s", 1.0)
    return AudioGenerationRequest(**kw)


@pytest.mark.unit
def test_b1_a_different_served_model_is_an_error(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    backend = _backend(monkeypatch, audio=_wav(1.0), model="caller-model", served_model="SERVER-PICKED-MODEL")
    with pytest.raises(AbstractMusicError, match="SERVER-PICKED-MODEL"):
        backend.generate_audio(_req())


@pytest.mark.unit
def test_b1_the_served_model_is_recorded_when_none_was_asked(monkeypatch):
    """`model_id` is the id this backend runs by (its capabilities': the API's registry record
    when no model is configured); what the server says it ran is `served_model_id`."""

    backend = _backend(monkeypatch, audio=_wav(1.0), model=None, served_model="acemusic/acestep-v15-turbo")
    meta = backend.generate_audio(_req()).metadata
    assert meta["model_id"] == backend.get_capabilities().model_id == "acemusic/ace-step-api"
    assert meta["served_model_id"] == "acemusic/acestep-v15-turbo"
    assert meta["requested_model_id"] is None
    assert "model_id_source" not in meta  # who named the model is MusicManager's report, one vocabulary


@pytest.mark.unit
def test_b1_a_response_without_a_model_records_no_served_model(monkeypatch):
    backend = _backend(monkeypatch, audio=_wav(1.0), model="caller-model", served_model=None)
    meta = backend.generate_audio(_req()).metadata
    assert meta["model_id"] == "caller-model" and meta["requested_model_id"] == "caller-model"
    assert meta["served_model_id"] is None


@pytest.mark.unit
def test_b5_returned_bytes_of_another_format_are_an_error(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    backend = _backend(monkeypatch, audio=_wav(1.0), mime="audio/mpeg")
    with pytest.raises(AbstractMusicError, match="format='mp3' was requested"):
        backend.generate_audio(_req(format="mp3"))


@pytest.mark.unit
def test_b6_shorter_wav_is_an_error_not_silence_padding(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    backend = _backend(monkeypatch, audio=_wav(0.5))
    with pytest.raises(AbstractMusicError, match="shorter than requested"):
        backend.generate_audio(_req(duration_s=1.0))


@pytest.mark.unit
def test_b9_instrumental_false_text_is_false(monkeypatch):
    sent = []
    backend = _backend(monkeypatch, audio=_wav(1.0), sent=sent)
    backend.generate_audio(_req(lyrics="[Verse]\nhello", extra={"instrumental": "false"}))
    assert "instrumental" not in sent[0]["audio_config"]
    assert sent[0]["lyrics"] == "[Verse]\nhello"


@pytest.mark.unit
def test_b9_unreadable_instrumental_and_lyrics_plus_instrumental_are_errors(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend = _backend(monkeypatch, audio=_wav(1.0))
    with pytest.raises(MusicRequestError, match="instrumental must be true or false"):
        backend.generate_audio(_req(extra={"instrumental": "maybe"}))
    with pytest.raises(MusicRequestError, match="lyrics would not be sung"):
        backend.generate_audio(_req(lyrics="[Verse]\nhello", extra={"instrumental": True}))


@pytest.mark.unit
def test_b10_seed_text_is_applied_and_recorded_float_is_refused(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    sent = []
    backend = _backend(monkeypatch, audio=_wav(1.0), sent=sent)
    meta = backend.generate_audio(_req(seed="42")).metadata
    assert sent[0]["seed"] == 42 and meta["seed"] == 42
    with pytest.raises(MusicRequestError, match="seed"):
        backend.generate_audio(_req(seed=4.2))


@pytest.mark.unit
def test_b12_unknown_extra_and_wrong_sample_rate_are_errors(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend = _backend(monkeypatch, audio=_wav(1.0, rate=48000))
    with pytest.raises(MusicRequestError, match="voice"):
        backend.generate_audio(_req(extra={"voice": "alto"}))
    with pytest.raises(MusicRequestError, match="produces 48000 Hz"):
        backend.generate_audio(_req(sample_rate=44100))
    # The CLI's neutral composition_mode='auto' is not a request for anything.
    backend.generate_audio(_req(extra={"composition_mode": "auto", "bpm": None}))


@pytest.mark.unit
def test_steps_are_refused_rather_than_dropped(monkeypatch):
    from abstractmusic.prompt_planner import MusicRequestError

    backend = _backend(monkeypatch, audio=_wav(1.0))
    with pytest.raises(MusicRequestError, match="num_inference_steps"):
        backend.generate_audio(_req(num_inference_steps=8))


@pytest.mark.unit
def test_b1_comparison_is_exact_and_auto_names_no_model(monkeypatch):
    from abstractmusic.errors import AbstractMusicError

    # The documented default value "auto" lets the server choose: no comparison, served model recorded.
    backend = _backend(monkeypatch, audio=_wav(1.0), model="auto", served_model="acemusic/acestep-v15-turbo")
    meta = backend.generate_audio(_req()).metadata
    assert meta["model_id"] == "acemusic/ace-step-api" and meta["served_model_id"] == "acemusic/acestep-v15-turbo"
    assert meta["requested_model_id"] == "auto"
    # The documented id is compared exactly: another spelling is not assumed to be the same model.
    backend = _backend(monkeypatch, audio=_wav(1.0), model="acemusic/acestep-v1.5-turbo", served_model="acemusic/acestep-v15-turbo")
    with pytest.raises(AbstractMusicError, match="acestep-v15-turbo"):
        backend.generate_audio(_req())


RETIRED_BODY = {"error": {"code": 410, "message": "This ACE-Step API endpoint has been retired and is no longer available.", "type": "service_offline"}}


@pytest.mark.unit
def test_http_410_names_the_retired_api_and_what_this_backend_speaks(monkeypatch):
    import urllib.error

    from abstractmusic.backends.acemusic import AceMusicBackend, AceMusicBackendConfig, AceMusicEndpointRetiredError

    class _Body:
        def read(self):
            return json.dumps(RETIRED_BODY).encode()

    def _urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 410, "Gone", {}, _Body())

    monkeypatch.setattr("abstractmusic.backends.acemusic.urllib.request.urlopen", _urlopen)
    backend = AceMusicBackend(config=AceMusicBackendConfig(base_url="https://api.example.test", api_key="k"))
    with pytest.raises(AceMusicEndpointRetiredError) as info:
        backend.generate_audio(_req())
    text = str(info.value)
    assert "https://api.example.test has retired this API" in text
    assert "ACE-Step chat-completions protocol" in text and "task API (/v1/tasks) is not implemented" in text


@pytest.mark.unit
def test_retired_body_without_a_410_status_is_the_same_error(monkeypatch):
    from abstractmusic.backends.acemusic import AceMusicBackend, AceMusicBackendConfig, AceMusicEndpointRetiredError

    monkeypatch.setattr(
        "abstractmusic.backends.acemusic.urllib.request.urlopen",
        lambda request, timeout: _Response(json.dumps(RETIRED_BODY).encode()),
    )
    backend = AceMusicBackend(config=AceMusicBackendConfig(base_url="https://api.example.test", api_key="k"))
    with pytest.raises(AceMusicEndpointRetiredError, match="retired this API"):
        backend.generate_audio(_req())


@pytest.mark.unit
def test_missing_key_message_has_no_dead_link(monkeypatch):
    from abstractmusic.backends.acemusic import AceMusicBackend, AceMusicBackendConfig
    from abstractmusic.errors import AbstractMusicError

    monkeypatch.delenv("ACEMUSIC_API_KEY", raising=False)
    backend = AceMusicBackend(config=AceMusicBackendConfig(base_url="https://api.example.test", api_key=None))
    with pytest.raises(AbstractMusicError) as info:
        backend.generate_audio(_req())
    assert "playground/api-key" not in str(info.value) and "https://api.example.test" in str(info.value)


@pytest.mark.unit
def test_no_format_sends_none_and_reports_the_returned_container(monkeypatch):
    sent = []
    backend = _backend(monkeypatch, audio=_wav(1.0), sent=sent)
    meta = backend.generate_audio(_req(format=None)).metadata
    assert "format" not in sent[0]["audio_config"]
    assert meta["format"] == "wav" and meta["format_source"] == "backend_default"


@pytest.mark.unit
def test_undocumented_instrumental_spelling_is_sent_as_lyrics(monkeypatch):
    sent = []
    backend = _backend(monkeypatch, audio=_wav(1.0), sent=sent)
    backend.generate_audio(_req(lyrics="[inst]"))
    assert sent[0]["lyrics"] == "[inst]" and "instrumental" not in sent[0]["audio_config"]


@pytest.mark.unit
def test_no_request_leaves_for_the_retired_hosted_api(monkeypatch):
    """The default base URL is the retired hosted service: refused before any request, on every path."""

    import urllib.request

    from abstractmusic.backends.acemusic import AceMusicBackend, AceMusicBackendConfig
    from abstractmusic.errors import AceMusicEndpointRetiredError
    from abstractmusic.types import AudioGenerationRequest

    def no_network(*args, **kwargs):
        raise AssertionError("a request was sent to the retired host")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    backend = AceMusicBackend(config=AceMusicBackendConfig(api_key="test-key"))
    with pytest.raises(AceMusicEndpointRetiredError, match="no request was sent"):
        backend.generate_audio(AudioGenerationRequest(prompt="a song", duration_s=10.0))
    assert tuple(backend.list_provider_models()) == ()
