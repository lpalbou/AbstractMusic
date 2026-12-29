"""ACE Music remote backend.

This backend intentionally uses only the Python standard library so the base
`abstractmusic` package can remain lightweight and remote-capable.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

from ..availability import RemoteEndpoint
from ..errors import AbstractMusicError, AceMusicEndpointRetiredError, CapabilityNotSupportedError
from .base_backend import registry_block as _registry_block
from . import _request_checks as _checks
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities, ProviderModelInfo


_DEFAULT_BASE_URL = "https://api.acemusic.ai"
_BACKEND_NAME = "ACE Music (abstractmusic:acemusic)"
_FORMATS = ("wav", "mp3", "flac")
#: The registry's id for this API (one record: the server chooses the checkpoint unless `model` names one).
_REGISTRY_MODEL_ID = "acemusic/ace-step-api"
#: Request `extra` keys this backend sends (anything else set by the caller is refused).
_ACCEPTED_EXTRA = frozenset({
    "sample_mode", "thinking", "use_format",
    "use_cot_caption", "use_cot_language", "task_type", "batch_size", "temperature", "top_p",
})
#: The typed request fields this backend sends; any other (styles) is refused by name.
_SUPPORTED_FIELDS = frozenset({"instrumental", "bpm", "keyscale", "timesignature"})
#: Keys the CLI forwards to every engine with a value meaning "no choice".
_NEUTRAL_EXTRA = {"composition_mode": ("auto",)}
_FORMAT_OF_MIME = {
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/vnd.wave": "wav",
    "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/flac": "flac", "audio/x-flac": "flac",
    "audio/ogg": "ogg", "audio/opus": "ogg",
}


def _env(*names: str) -> Optional[str]:
    for name in names:
        value = os.environ.get(str(name), "")
        text = str(value).strip()
        if text:
            return text
    return None


def _join_url(base_url: str, path: str) -> str:
    return f"{str(base_url).rstrip('/')}/{str(path).lstrip('/')}"




def _retired_error(url: str) -> AceMusicEndpointRetiredError:
    base = url.split("/v1/", 1)[0] if "/v1/" in url else url
    return AceMusicEndpointRetiredError(
        f"The ACE Music endpoint at {base} has retired this API ({url} answered that it is retired). This backend "
        "speaks the ACE-Step chat-completions protocol (/v1/chat/completions, /v1/models) served by self-hosted "
        "ACE-Step API servers; the hosted ACE Music service's task API (/v1/tasks) is not implemented in this "
        "version. Set base_url to an ACE-Step API server, or use another engine."
    )


def _refuse_retired_host(url: str) -> None:
    """No request leaves for the hosted service: it is known to have retired this API."""

    hosted = _DEFAULT_BASE_URL.rstrip("/")
    if str(url).rstrip("/") == hosted or str(url).startswith(hosted + "/"):
        raise AceMusicEndpointRetiredError(
            f"The hosted ACE Music API ({_DEFAULT_BASE_URL}) is retired (HTTP 410); no request was sent. Set "
            "base_url (CLI: --acemusic-base-url; AbstractCore: music_acemusic_base_url) to a self-hosted ACE-Step "
            "API server, or use another engine."
        )


def _says_retired(parsed: Any) -> bool:
    """The body the hosted service returns for a retired endpoint (recorded 2026-12-02):
    {"error": {"code": 410, "message": "This ACE-Step API endpoint has been retired and is no longer
    available.", "type": "service_offline"}}"""

    err = parsed.get("error") if isinstance(parsed, dict) else None
    if not isinstance(err, dict):
        return False
    return str(err.get("code")) == "410" or "has been retired" in str(err.get("message") or "")


def _json_request(
    url: str,
    *,
    api_key: Optional[str],
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    _refuse_retired_host(url)
    body = None if payload is None else json.dumps(payload, ensure_ascii=True).encode("utf-8")
    headers = {
        "Accept": "application/json",
        "User-Agent": "abstractmusic/remote",
    }
    if body is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(str(url), data=body, headers=headers, method=str(method).upper())
    try:
        with urllib.request.urlopen(request, timeout=float(timeout_s)) as response:  # nosec B310 - user-selected remote API.
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = str(exc)
        try:
            retired = int(exc.code) == 410 or _says_retired(json.loads(detail))
        except Exception:
            retired = int(exc.code) == 410
        if retired:
            raise _retired_error(str(url)) from exc
        raise AbstractMusicError(f"ACE Music API request failed with HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise AbstractMusicError(f"ACE Music API request failed: {exc}") from exc

    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise AbstractMusicError("ACE Music API returned non-JSON response.") from exc
    if not isinstance(parsed, dict):
        raise AbstractMusicError("ACE Music API returned an unexpected JSON payload.")
    if _says_retired(parsed):
        raise _retired_error(str(url))
    return parsed


def _decode_data_url(value: str) -> Tuple[bytes, str]:
    text = str(value or "").strip()
    if not text.startswith("data:") or "," not in text:
        raise ValueError("not a data URL")
    header, encoded = text.split(",", 1)
    mime = header[5:].split(";", 1)[0].strip() or "application/octet-stream"
    return base64.b64decode(encoded), mime


def _download_audio_url(url: str, *, timeout_s: float) -> Tuple[bytes, str]:
    request = urllib.request.Request(str(url), headers={"User-Agent": "abstractmusic/remote"}, method="GET")
    with urllib.request.urlopen(request, timeout=float(timeout_s)) as response:  # nosec B310 - URL is API-provided audio output.
        data = response.read()
        mime = response.headers.get("content-type") or "application/octet-stream"
    return bytes(data), str(mime).split(";", 1)[0]


def _mime_for_format(fmt: str) -> str:
    value = str(fmt or "").strip().lower()
    if value == "wav":
        return "audio/wav"
    if value == "mp3":
        return "audio/mpeg"
    if value == "flac":
        return "audio/flac"
    if value == "ogg":
        return "audio/ogg"
    return "application/octet-stream"


def _wrap_prompt_tag(text: str) -> str:
    value = str(text or "")
    if "<prompt>" in value and "</prompt>" in value:
        return value
    return f"<prompt>{value}</prompt>"


def _enforce_wav_duration(data: bytes, *, duration_s: float) -> Tuple[bytes, Dict[str, Any]]:
    target_duration = float(duration_s)
    if target_duration <= 0:
        raise ValueError("duration_s must be positive")

    buf = io.BytesIO(bytes(data))
    with wave.open(buf, "rb") as reader:
        sample_rate = int(reader.getframerate())
        channels = int(reader.getnchannels())
        sample_width = int(reader.getsampwidth())
        frames = int(reader.getnframes())
        if sample_rate <= 0:
            raise ValueError("WAV sample rate is invalid")
        target_frames = int(round(target_duration * float(sample_rate)))
        reader.rewind()
        raw_frames = reader.readframes(frames)

        frame_bytes = max(1, channels) * max(1, sample_width)
        current_frames = int(frames)
        if target_frames < 0:
            target_frames = 0

        if current_frames > target_frames:
            raw_frames = raw_frames[: max(0, target_frames) * frame_bytes]
        elif current_frames < target_frames:
            pad_frames = int(target_frames - current_frames)
            silence_byte = b"\x80" if sample_width == 1 else b"\x00"
            raw_frames = raw_frames + (silence_byte * (pad_frames * frame_bytes))

    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(sample_width)
        writer.setframerate(sample_rate)
        writer.writeframes(raw_frames)
    enforced_frames = int(target_frames)
    return out.getvalue(), {
        "requested_duration_s": target_duration,
        "actual_duration_s": float(enforced_frames) / float(sample_rate) if sample_rate else None,
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "frames": frames,
        "enforced_frames": enforced_frames,
        "trimmed": bool(current_frames > target_frames),
        "padded": bool(current_frames < target_frames),
    }


@dataclass(frozen=True)
class AceMusicBackendConfig:
    """Configuration for ACE Music's OpenAI-compatible remote music API."""

    base_url: str = _DEFAULT_BASE_URL
    api_key: Optional[str] = field(default=None, repr=False)
    model: Optional[str] = None
    timeout_s: float = 600.0
    temperature: float = 0.85
    top_p: float = 0.9
    sample_mode: bool = False
    use_format: bool = False
    use_cot_caption: bool = True
    use_cot_language: bool = True
    thinking: bool = False
    batch_size: int = 1

    @classmethod
    def from_env(cls) -> "AceMusicBackendConfig":
        """Defaults plus the credential: only ACEMUSIC_API_KEY is read from the environment.
        Every other setting (base_url, model, ...) is an explicit field."""

        return cls(api_key=_env("ACEMUSIC_API_KEY"))

    def health_endpoint(self) -> Optional[RemoteEndpoint]:
        """Return a cheap read-only endpoint proving this API answers, if configured."""

        if not self.api_key:
            return None
        return RemoteEndpoint(
            url=_join_url(self.base_url, "/v1/models"),
            headers={"Authorization": f"Bearer {self.api_key}"},
        )


class AceMusicBackend:
    """Remote text-to-music backend for ACE Music's hosted ACE-Step API."""

    backend_id = "abstractmusic:acemusic"

    def __init__(self, *, config: Optional[AceMusicBackendConfig] = None) -> None:
        self._config = config or AceMusicBackendConfig.from_env()

    @property
    def config(self) -> AceMusicBackendConfig:
        return self._config

    def _api_key(self) -> str:
        key = self._config.api_key or _env("ACEMUSIC_API_KEY")
        if not key:
            raise AbstractMusicError(
                "Missing ACE Music API key. Set ACEMUSIC_API_KEY to a key for the ACE-Step API server at "
                f"{self._config.base_url}."
            )
        return str(key)

    def _model_id(self) -> str:
        """The model this backend runs by, as its capabilities and results name it: the
        configured `model`, or the registry's id of the API when none (or "auto", the API's
        own "the server chooses") is configured."""

        model = str(self._config.model or "").strip()
        return model if model and model != "auto" else _REGISTRY_MODEL_ID

    def get_capabilities(self) -> MusicBackendCapabilities:
        model_id = self._model_id()
        return _checks.flat_capabilities(
            _registry_block(model_id),
            model_id=model_id,
            # A model the registry does not list: what this backend's code states.
            unknown_model=dict(
                supported_tasks=("text_to_music",),
                output_formats=_FORMATS,
                supports_lyrics=True,
                supports_negative_prompt=False,
                supports_guidance_scale=True,
                supports_reference_audio=False,
                supports_video=False,
            ),
            official_8bit_available=False,
            preferred_precision="remote API",
        )

    def list_provider_models(self, *, task: Optional[str] = None) -> Sequence[ProviderModelInfo]:
        if task is not None and str(task) not in {"text_to_music", "music", "t2m"}:
            return ()
        try:
            payload = _json_request(
                _join_url(self._config.base_url, "/v1/models"),
                api_key=self._api_key(),
                timeout_s=min(float(self._config.timeout_s), 30.0),
            )
        except Exception:
            return ()
        models = payload.get("data")
        if not isinstance(models, list):
            return ()
        out = []
        for item in models:
            if not isinstance(item, dict):
                continue
            model_id = str(item.get("id") or "").strip()
            if not model_id:
                continue
            out.append(
                ProviderModelInfo(
                    id=model_id,
                    object=str(item.get("object")) if item.get("object") is not None else None,
                    created=int(item["created"]) if isinstance(item.get("created"), int) else None,
                    owned_by=str(item.get("owned_by")) if item.get("owned_by") is not None else "ACE Music",
                    capabilities=("text_to_music",),
                    raw=dict(item),
                )
            )
        return tuple(out)

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        name = _BACKEND_NAME
        # No format named: none is sent and the result's own container is reported.
        fmt, format_source = _checks.resolve_format(request.format, _FORMATS, backend=name, default=None)
        if request.negative_prompt:
            raise CapabilityNotSupportedError("ACE Music remote backend does not support negative_prompt.")
        if request.num_inference_steps is not None:
            raise _checks.MusicRequestError(
                f"{name}: num_inference_steps={request.num_inference_steps!r} cannot be sent: the hosted API runs "
                "its own step count (not configurable in completion mode). Omit it."
            )
        if request.composition_plan is not None:
            raise _checks.MusicRequestError(f"{name} takes no composition_plan: it would not be sent. Omit it.")

        extra = _checks.refuse_unknown_extra(
            request.extra, _ACCEPTED_EXTRA, backend=name, neutral=_NEUTRAL_EXTRA
        )
        _checks.refuse_unsupported_fields(request, _SUPPORTED_FIELDS, backend=name)
        audio_config: Dict[str, Any] = {"format": fmt} if fmt else {}
        if request.duration_s is not None:
            audio_config["duration"] = float(request.duration_s)
        if request.vocal_language:
            audio_config["vocal_language"] = str(request.vocal_language)
        bpm = _checks.parse_int(request.bpm, field="bpm", backend=name, minimum=1)
        if bpm is not None:
            audio_config["bpm"] = bpm
        if request.keyscale is not None:
            audio_config["key_scale"] = str(request.keyscale)
        if request.timesignature is not None:
            audio_config["time_signature"] = str(request.timesignature)
        lyrics_text = str(request.lyrics or "").strip()
        lyrics_say_instrumental = _checks.is_instrumental_marker(lyrics_text)
        instrumental_flag = _checks.parse_bool(request.instrumental, field="instrumental", backend=name)
        if instrumental_flag and lyrics_text and not lyrics_say_instrumental:
            raise _checks.MusicRequestError(
                f"{name}: instrumental=True and lyrics were both given; the lyrics would not be sung. "
                "Remove the lyrics or set instrumental=False."
            )
        if instrumental_flag is False and lyrics_say_instrumental:
            raise _checks.MusicRequestError(
                f"{name}: instrumental=False contradicts lyrics={request.lyrics!r} (the instrumental marker)."
            )
        instrumental = bool(instrumental_flag) or lyrics_say_instrumental
        if instrumental:
            audio_config["instrumental"] = True

        sample_mode = _checks.parse_bool(extra.get("sample_mode", self._config.sample_mode), field="sample_mode", backend=name)
        task_type = str(extra.get("task_type") or "text2music").strip()
        if task_type != "text2music":
            raise _checks.MusicRequestError(
                f"{name}: task_type={task_type!r} needs an input audio, which this backend does not send; "
                "only 'text2music' is accepted."
            )
        batch_size = _checks.parse_int(extra.get("batch_size", self._config.batch_size), field="batch_size", backend=name)
        if batch_size != 1:
            raise _checks.MusicRequestError(
                f"{name}: batch_size={batch_size!r}: this backend returns one audio per call; only 1 is accepted."
            )
        settings: Dict[str, Any] = {
            "temperature": _checks.parse_float(extra.get("temperature", self._config.temperature), field="temperature", backend=name),
            "top_p": _checks.parse_float(extra.get("top_p", self._config.top_p), field="top_p", backend=name),
            "sample_mode": bool(sample_mode),
            "thinking": bool(_checks.parse_bool(extra.get("thinking", self._config.thinking), field="thinking", backend=name)),
            "use_format": bool(_checks.parse_bool(extra.get("use_format", self._config.use_format), field="use_format", backend=name)),
            "use_cot_caption": bool(
                _checks.parse_bool(extra.get("use_cot_caption", self._config.use_cot_caption), field="use_cot_caption", backend=name)
            ),
            "use_cot_language": bool(
                _checks.parse_bool(extra.get("use_cot_language", self._config.use_cot_language), field="use_cot_language", backend=name)
            ),
            "task_type": task_type,
            "batch_size": 1,
        }
        prompt_raw = str(request.prompt or "")
        prompt_text = prompt_raw if sample_mode else _wrap_prompt_tag(prompt_raw)
        payload: Dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt_text}],
            "stream": False,
            "audio_config": audio_config,
            **settings,
        }
        requested_model = str(self._config.model).strip() if self._config.model else None
        if requested_model:
            payload["model"] = requested_model
        if lyrics_text and not instrumental:
            payload["lyrics"] = str(request.lyrics)
        seed = _checks.parse_seed(request.seed, backend=name)
        if seed is not None:
            payload["seed"] = int(seed)
        if request.guidance_scale is not None:
            payload["guidance_scale"] = float(request.guidance_scale)

        response = _json_request(
            _join_url(self._config.base_url, "/v1/chat/completions"),
            api_key=self._api_key(),
            method="POST",
            payload=payload,
            timeout_s=float(self._config.timeout_s),
        )
        served_model = response.get("model")
        served_model = str(served_model).strip() if isinstance(served_model, str) and served_model.strip() else None
        # Exact, case-sensitive comparison: the API doc tells callers to send an id from /v1/models
        # and its example response writes that same id ("acemusic/acestep-v15-turbo"); it documents no
        # alias or alternative spelling. "auto" is the doc's own default value for `model` ("the
        # server chooses"), so it names no model and is not compared.
        names_a_model = bool(requested_model) and requested_model != "auto"
        if names_a_model and served_model and served_model != requested_model:
            raise AbstractMusicError(
                f"{name}: asked for model {requested_model!r}, the response says it was made by {served_model!r}. "
                "The audio is not returned."
            )
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AbstractMusicError(f"ACE Music API returned no choices: {response!r}")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise AbstractMusicError(f"ACE Music API returned no message: {response!r}")
        audios_raw = message.get("audio")
        if isinstance(audios_raw, dict):
            audios = [audios_raw]
        else:
            audios = audios_raw
        if not isinstance(audios, list) or not audios:
            raise AbstractMusicError(f"ACE Music API returned no audio payload: {response!r}")
        if len(audios) != 1:
            raise AbstractMusicError(f"{name}: asked for one audio, the API returned {len(audios)}.")
        first = audios[0]
        if not isinstance(first, dict):
            raise AbstractMusicError("ACE Music API returned malformed audio payload.")
        audio_url = first.get("audio_url")
        if isinstance(audio_url, dict):
            url = str(audio_url.get("url") or "")
        else:
            url = str(first.get("url") or "")
        if not url:
            raise AbstractMusicError("ACE Music API returned audio without a URL.")

        if url.startswith("data:"):
            data, mime = _decode_data_url(url)
        elif url.startswith(("https://", "http://")):
            data, mime = _download_audio_url(url, timeout_s=float(self._config.timeout_s))
        else:
            raise AbstractMusicError("ACE Music API returned unsupported audio URL format.")

        container, rate = _checks.sniff_audio(bytes(data))
        if fmt is None:
            if container not in _FORMATS:
                raise AbstractMusicError(
                    f"{name}: the API returned {container or 'bytes of no known audio format'} (declared {mime!r}); "
                    f"this backend returns {', '.join(_FORMATS)}."
                )
            fmt = container
        if container != fmt:
            raise AbstractMusicError(
                f"{name}: format={fmt!r} was requested; the API returned "
                f"{container or 'bytes of no known audio format'} (declared {mime!r}). Nothing is relabelled."
            )
        declared = _FORMAT_OF_MIME.get(str(mime or "").strip().lower())
        if declared is not None and declared != fmt:
            raise AbstractMusicError(
                f"{name}: format={fmt!r} was requested; the API declared {mime!r} for the audio."
            )
        _checks.check_sample_rate(request.sample_rate, rate, backend=name)

        duration_report: Optional[Dict[str, Any]] = None
        if request.duration_s is not None:
            if fmt == "wav":
                data, duration_report = _checks.fit_wav_to_duration(
                    bytes(data), duration_s=float(request.duration_s), backend=name
                )
            else:
                duration_report = {
                    "requested_duration_s": float(request.duration_s),
                    "checked": False,
                    "reason": f"{fmt} output is not decoded here; the length is the service's",
                }

        model_id = self._model_id()
        metadata = {
            "backend": self.backend_id,
            "provider": self.backend_id,
            "remote": True,
            "model_id": model_id,
            "model": model_id,
            "requested_model_id": requested_model,
            # The model the response says made the audio (None: the response named none). Equal
            # to the requested one when one was named (checked above); the server's choice otherwise.
            "served_model_id": served_model,
            "base_url": self._config.base_url,
            "format": fmt,
            "format_source": format_source,
            "mime_type": _mime_for_format(fmt),
            "sampling_rate": rate,
            "audio_count": len(audios),
            "api_content": message.get("content"),
            "request_settings": settings,
            # What was SENT; the server applies it (or its own default when none is sent).
            "guidance_scale": payload.get("guidance_scale"),
            "guidance_scale_source": "request" if "guidance_scale" in payload else "server_default_not_stated",
            "instrumental": instrumental,
        }
        if seed is not None:
            metadata["seed"] = int(seed)
        if request.duration_s is not None:
            metadata["duration_s"] = float(request.duration_s)
        if duration_report:
            metadata["duration_enforcement"] = duration_report
        return GeneratedAsset(
            data=bytes(data),
            mime_type=_mime_for_format(fmt),
            media_type="audio",
            metadata=metadata,
        )
