"""ElevenLabs Music remote backend.

This backend intentionally uses only the Python standard library so the base
`abstractmusic` package remains lightweight. It only calls ElevenLabs Music
endpoints; text-to-speech and voice APIs belong in AbstractVoice.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..availability import RemoteEndpoint
from ..errors import AbstractMusicError, CapabilityNotSupportedError
from .base_backend import registry_block as _registry_block
from . import _request_checks as _checks
from ..types import (
    AudioGenerationRequest,
    GeneratedAsset,
    MusicBackendCapabilities,
    MusicCompositionPlan,
    MusicSectionPlan,
    ProviderModelInfo,
)


_DEFAULT_BASE_URL = "https://api.elevenlabs.io"
_DEFAULT_MODEL = "music_v1"
_DEFAULT_MP3_OUTPUT_FORMAT = "mp3_44100_128"
#: The provider's machine-readable API spec (read 2026-12-02): `prompt` "maxLength": 4100 on
#: /v1/music and /v1/music/plan; `seed` minimum 0, maximum 2147483647; plan `sections` and every
#: styles list "maxItems" 30 and 50. The rendered reference pages state none of these.
_SPEC_URL = "https://api.elevenlabs.io/openapi.json"
_MAX_PROMPT_CHARS = 4100
_MAX_SEED = 2147483647
_MAX_SECTIONS = 30
_MAX_STYLES = 50
#: https://elevenlabs.io/docs/overview/models: "The `music_v1` model is deprecated and will be
#: removed on January 31, 2027." (replacement `music_v2_5`; read 2026-12-02)
_DEPRECATIONS = {
    "music_v1": {
        "model": "music_v1",
        "removal_date": "2027-01-31",
        "replacement": "music_v2_5",
        "source": "https://elevenlabs.io/docs/overview/models",
    }
}
_MIN_SONG_MS = 3000
_MAX_SONG_MS = 600000
_MIN_SECTION_MS = 3000
_MAX_SECTION_MS = 120000
_BACKEND_NAME = "ElevenLabs Music (abstractmusic:elevenlabs-music)"
#: Request `extra` keys this backend uses (anything else set by the caller is refused).
_ACCEPTED_EXTRA = frozenset({
    "composition_mode", "composition_plan",
    "respect_sections_durations", "store_for_inpainting", "sign_with_c2pa",
})
#: The typed request fields this backend writes into its request; style words are an input of
#: the planning step (they become global styles of the plan the planner writes), not a field here.
_SUPPORTED_FIELDS = frozenset({"instrumental", "bpm", "keyscale", "timesignature"})
_COMPOSITION_MODES = {"auto": "auto", "prompt": "prompt", "plan": "plan", "composition": "plan", "composition_plan": "plan"}
#: Model ids whose plan form is the MusicPrompt this backend writes (API reference).
_MUSICPROMPT_MODELS = frozenset({"music_v1"})
#: Seconds used for a backend-written plan when the request gives no duration (recorded).
_PLAN_DEFAULT_MS = 30000


def _env(*names: str) -> Optional[str]:
    for name in names:
        value = os.environ.get(str(name), "")
        text = str(value).strip()
        if text:
            return text
    return None


def _join_url(base_url: str, path: str) -> str:
    return f"{str(base_url).rstrip('/')}/{str(path).lstrip('/')}"


def _mime_for_format(fmt: str) -> str:
    value = str(fmt or "").strip().lower()
    if value == "wav":
        return "audio/wav"
    if value == "mp3":
        return "audio/mpeg"
    return "application/octet-stream"


def _sniff_mime(data: bytes, fallback: str) -> str:
    raw = bytes(data[:16])
    if raw.startswith(b"RIFF") and raw[8:12] == b"WAVE":
        return "audio/wav"
    if raw.startswith(b"ID3") or (len(raw) >= 2 and raw[0] == 0xFF and raw[1] & 0xE0 == 0xE0):
        return "audio/mpeg"
    return str(fallback or "application/octet-stream")


def _coerce_audio_bytes(raw: bytes) -> bytes:
    """Accept raw audio bytes or the base64 string shape used in API examples."""

    data = bytes(raw or b"")
    stripped = data.strip()
    if not stripped:
        return data
    if (stripped.startswith(b'"') and stripped.endswith(b'"')) or (
        stripped.startswith(b"'") and stripped.endswith(b"'")
    ):
        try:
            decoded = json.loads(stripped.decode("utf-8"))
            if isinstance(decoded, str):
                stripped = decoded.encode("ascii")
        except Exception:
            pass
    if re.fullmatch(rb"[A-Za-z0-9+/=\s]+", stripped) and len(stripped) > 24:
        try:
            maybe = base64.b64decode(stripped, validate=False)
            if maybe.startswith(b"RIFF") or maybe.startswith(b"ID3"):
                return maybe
        except Exception:
            pass
    return data


def _json_payload(raw: bytes) -> Any:
    return json.loads(bytes(raw).decode("utf-8"))


def _extract_error_detail(raw: bytes) -> str:
    text = bytes(raw or b"").decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except Exception:
        return text
    detail = parsed.get("detail") if isinstance(parsed, dict) else None
    if isinstance(detail, dict):
        status = detail.get("status")
        message = detail.get("message") or detail.get("detail")
        data = detail.get("data")
        pieces = [str(v) for v in (status, message) if v]
        if isinstance(data, dict):
            suggestion = data.get("prompt_suggestion") or data.get("composition_plan_suggestion")
            if suggestion:
                pieces.append(f"suggestion={suggestion!r}")
        return "; ".join(pieces) or json.dumps(detail, ensure_ascii=True)
    if isinstance(detail, str):
        return detail
    return text


def _request(
    url: str,
    *,
    api_key: Optional[str],
    method: str = "POST",
    payload: Optional[Dict[str, Any]] = None,
    accept: str = "*/*",
    timeout_s: float = 600.0,
) -> Tuple[bytes, Dict[str, str]]:
    body = None if payload is None else json.dumps(payload, ensure_ascii=True).encode("utf-8")
    headers = {
        "Accept": accept,
        "User-Agent": "abstractmusic/elevenlabs-music",
    }
    if body is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["xi-api-key"] = str(api_key)
    request = urllib.request.Request(str(url), data=body, headers=headers, method=str(method).upper())
    try:
        with urllib.request.urlopen(request, timeout=float(timeout_s)) as response:  # nosec B310 - user-selected API.
            raw = response.read()
            response_headers = {str(k).lower(): str(v) for k, v in response.headers.items()}
    except urllib.error.HTTPError as exc:
        raw = b""
        try:
            raw = exc.read()
        except Exception:
            pass
        detail = _extract_error_detail(raw) or str(exc)
        if int(exc.code) == 402 and "limited_access" in detail:
            detail = (
                f"{detail.rstrip('.')}. ElevenLabs Music API access is not available on this account tier; "
                "use a Music-enabled paid plan, or a local engine (abstractmusic models lists them)."
            )
        raise AbstractMusicError(f"ElevenLabs Music API request failed with HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise AbstractMusicError(f"ElevenLabs Music API request failed: {exc}") from exc
    return bytes(raw), response_headers


def _duration_ms(duration_s: Optional[float]) -> Optional[int]:
    """Milliseconds for the API; a length outside the documented 3-600 s raises (never clamped)."""

    if duration_s is None:
        return None
    seconds = _checks.parse_float(duration_s, field="duration_s", backend=_BACKEND_NAME)
    ms = int(round(float(seconds) * 1000.0))
    if ms < _MIN_SONG_MS or ms > _MAX_SONG_MS:
        raise _checks.MusicRequestError(
            f"{_BACKEND_NAME} makes songs of {_MIN_SONG_MS // 1000} to {_MAX_SONG_MS // 1000} s; "
            f"duration_s={duration_s!r} is outside that range."
        )
    return ms


def _check_prompt_length(prompt: str) -> str:
    text = str(prompt or "")
    if len(text) > _MAX_PROMPT_CHARS:
        raise _checks.MusicRequestError(
            f"{_BACKEND_NAME}: the prompt has {len(text)} characters; ElevenLabs accepts at most "
            f"{_MAX_PROMPT_CHARS} (\"maxLength\": {_MAX_PROMPT_CHARS} in the provider's API spec, {_SPEC_URL}). "
            "Shorten the prompt (nothing is cut)."
        )
    return text


def _dedupe(values: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in out:
            out.append(text)
    return out


def _list_str(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, Sequence):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _split_negative_prompt(value: Optional[str]) -> List[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    return _dedupe(re.split(r"[,;\n]+", value))


def _split_lyrics_sections(lyrics: Optional[str]) -> List[Tuple[str, List[str]]]:
    if not isinstance(lyrics, str) or not lyrics.strip() or _checks.is_instrumental_marker(lyrics):
        return []
    sections: List[Tuple[str, List[str]]] = []
    current_name = "Verse"
    current_lines: List[str] = []
    for raw_line in lyrics.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        label = re.fullmatch(r"\[([^\]]+)\]", line)
        if label:
            if current_lines:
                sections.append((current_name, current_lines))
                current_lines = []
            current_name = label.group(1).strip() or "Section"
            continue
        current_lines.append(line)
    if current_lines:
        sections.append((current_name, current_lines))
    return sections


def _section_durations(total_ms: int, count: int) -> List[int]:
    """Split `total_ms` evenly over `count` sections; a split the API cannot take raises."""

    count = max(1, int(count))
    base = int(total_ms) // count
    durations = [base for _ in range(count)]
    durations[-1] += int(total_ms) - sum(durations)
    if min(durations) < _MIN_SECTION_MS or max(durations) > _MAX_SECTION_MS:
        raise _checks.MusicRequestError(
            f"{_BACKEND_NAME}: {int(total_ms) / 1000:g} s over {count} lyric section(s) gives sections of "
            f"{min(durations) / 1000:g}-{max(durations) / 1000:g} s; the API takes {_MIN_SECTION_MS // 1000} to "
            f"{_MAX_SECTION_MS // 1000} s per section. Change the duration or the number of [sections], or pass "
            "your own composition_plan."
        )
    return durations


def _translate_request_to_plan(
    request: AudioGenerationRequest,
    *,
    total_ms: int,
    instrumental: bool,
    tempo_words: Sequence[str],
    extra_positive: Sequence[str] = (),
    extra_negative: Sequence[str] = (),
) -> Dict[str, Any]:
    """The request written in the API's documented plan form (MusicPrompt, music_v1).

    Only request content goes in: the prompt and tempo/key/metre words as global styles; the
    negative prompt as negative global styles; "instrumental" / "vocals, lyrics" for an
    instrumental request (the plan form has no force_instrumental); one section per [label]
    of the lyrics with its lines, or untitled parts when there are no lyrics. Durations are
    split evenly. No style the caller did not state is added.
    """

    positive_global = [str(request.prompt or "").strip(), *tempo_words, *extra_positive]
    if instrumental:
        positive_global.append("instrumental")
    negative_global = [*_split_negative_prompt(request.negative_prompt), *extra_negative]
    if instrumental:
        negative_global.extend(["vocals", "lyrics"])

    lyric_sections = _split_lyrics_sections(request.lyrics)
    if lyric_sections:
        specs = lyric_sections
    else:
        parts = max(1, -(-int(total_ms) // _MAX_SECTION_MS))
        specs = [("Main" if parts == 1 else f"Part {i + 1}", []) for i in range(parts)]
    durations = _section_durations(total_ms, len(specs))
    sections = []
    for idx, (name, lines) in enumerate(specs):
        sections.append(
            {
                "section_name": str(name),
                "positive_local_styles": [],
                "negative_local_styles": [],
                "duration_ms": int(durations[idx]),
                "lines": list(lines),
            }
        )
    plan = {
        "positive_global_styles": _dedupe(positive_global),
        "negative_global_styles": _dedupe(negative_global),
        "sections": sections,
    }
    _check_plan_limits(plan)
    return plan


def _check_plan_limits(plan: Mapping[str, Any]) -> None:
    """The documented MusicPrompt limits, checked before anything is sent."""

    sections = list(plan.get("sections") or [])
    if not sections:
        raise _checks.MusicRequestError(f"{_BACKEND_NAME}: a composition plan needs at least one section.")
    if len(sections) > _MAX_SECTIONS:
        raise _checks.MusicRequestError(
            f"{_BACKEND_NAME}: the plan has {len(sections)} sections; the API accepts at most {_MAX_SECTIONS} "
            f"(\"maxItems\": {_MAX_SECTIONS}, {_SPEC_URL})."
        )
    style_lists = [("positive_global_styles", plan.get("positive_global_styles")),
                   ("negative_global_styles", plan.get("negative_global_styles"))]
    for section in sections:
        label = str(section.get("section_name") or "")
        style_lists.append((f"section {label!r} positive_local_styles", section.get("positive_local_styles")))
        style_lists.append((f"section {label!r} negative_local_styles", section.get("negative_local_styles")))
    for label, styles in style_lists:
        if styles is not None and len(list(styles)) > _MAX_STYLES:
            raise _checks.MusicRequestError(
                f"{_BACKEND_NAME}: {label} has {len(list(styles))} styles; the API accepts at most {_MAX_STYLES} "
                f"(\"maxItems\": {_MAX_STYLES}, {_SPEC_URL})."
            )
    for idx, section in enumerate(sections):
        name = str(section.get("section_name") or "")
        if not 1 <= len(name) <= 100:
            raise _checks.MusicRequestError(f"{_BACKEND_NAME}: section {idx + 1} name must have 1 to 100 characters.")
        ms = section.get("duration_ms")
        if not isinstance(ms, int) or not _MIN_SECTION_MS <= ms <= _MAX_SECTION_MS:
            raise _checks.MusicRequestError(
                f"{_BACKEND_NAME}: section {name!r} duration_ms={ms!r}; the API takes {_MIN_SECTION_MS} to "
                f"{_MAX_SECTION_MS} ms per section."
            )
        lines = list(section.get("lines") or [])
        if len(lines) > 30 or any(len(str(line)) > 200 for line in lines):
            raise _checks.MusicRequestError(
                f"{_BACKEND_NAME}: section {name!r} has {len(lines)} lines; the API takes at most 30 lines of at "
                "most 200 characters per section."
            )


def _normalize_section(section: Any) -> Dict[str, Any]:
    if isinstance(section, MusicSectionPlan):
        raw = section.to_dict()
    elif isinstance(section, Mapping):
        raw = dict(section)
    else:
        raw = dict(section)

    name = raw.get("section_name") or raw.get("name") or "Section"
    positive = raw.get("positive_local_styles")
    if positive is None:
        positive = raw.get("positive_styles")
    if positive is None:
        positive = raw.get("styles")
    negative = raw.get("negative_local_styles")
    if negative is None:
        negative = raw.get("negative_styles")
    if raw.get("duration_ms") is None:
        raise _checks.MusicRequestError(
            f"{_BACKEND_NAME}: composition_plan section {str(name)!r} has no duration_ms; the API needs one per "
            "section (nothing is assumed)."
        )
    duration_ms = _checks.parse_int(raw.get("duration_ms"), field=f"section {name!r} duration_ms", backend=_BACKEND_NAME)
    return {
        "section_name": str(name).strip() or "Section",
        "positive_local_styles": _dedupe(positive if isinstance(positive, Sequence) and not isinstance(positive, str) else [positive]),
        "negative_local_styles": _dedupe(negative if isinstance(negative, Sequence) and not isinstance(negative, str) else [negative]),
        "duration_ms": int(duration_ms),
        "lines": _list_str(raw.get("lines")),
    }


def _normalize_composition_plan(plan: Any) -> Dict[str, Any]:
    if isinstance(plan, MusicCompositionPlan):
        raw = plan.to_dict()
    elif isinstance(plan, Mapping):
        raw = dict(plan)
    else:
        raw = dict(plan)

    # Already in ElevenLabs-native shape.
    if "positive_global_styles" in raw or "negative_global_styles" in raw:
        positive = raw.get("positive_global_styles") or []
        negative = raw.get("negative_global_styles") or []
    else:
        positive = raw.get("positive_styles") or raw.get("styles") or []
        negative = raw.get("negative_styles") or []

    sections = raw.get("sections") or []
    if not isinstance(sections, Sequence) or isinstance(sections, (str, bytes)):
        raise ValueError("composition_plan.sections must be a sequence")
    return {
        "positive_global_styles": _dedupe(positive if isinstance(positive, Sequence) and not isinstance(positive, str) else [positive]),
        "negative_global_styles": _dedupe(negative if isinstance(negative, Sequence) and not isinstance(negative, str) else [negative]),
        "sections": [_normalize_section(section) for section in sections],
    }


@dataclass(frozen=True)
class ElevenLabsMusicBackendConfig:
    """Configuration for ElevenLabs Music API generation."""

    base_url: str = _DEFAULT_BASE_URL
    api_key: Optional[str] = field(default=None, repr=False)
    model: str = _DEFAULT_MODEL
    timeout_s: float = 600.0
    output_format: Optional[str] = None
    mp3_output_format: str = _DEFAULT_MP3_OUTPUT_FORMAT
    composition_mode: str = "auto"
    respect_sections_durations: bool = True
    store_for_inpainting: bool = False
    sign_with_c2pa: bool = False

    @classmethod
    def from_env(cls) -> "ElevenLabsMusicBackendConfig":
        """Defaults plus the credential: only ELEVENLABS_API_KEY is read from the environment.
        Every other setting (base_url, model, output_format, ...) is an explicit field."""

        return cls(api_key=_env("ELEVENLABS_API_KEY"))

    def health_endpoint(self) -> Optional[RemoteEndpoint]:
        """Return a cheap read-only endpoint proving this API answers, if configured."""

        if not self.api_key:
            return None
        return RemoteEndpoint(
            url=_join_url(self.base_url, "/v1/models"),
            headers={"xi-api-key": str(self.api_key)},
        )


class ElevenLabsMusicBackend:
    """Remote text-to-music backend for ElevenLabs Music only."""

    backend_id = "abstractmusic:elevenlabs-music"

    def __init__(self, *, config: Optional[ElevenLabsMusicBackendConfig] = None) -> None:
        self._config = config or ElevenLabsMusicBackendConfig.from_env()

    @property
    def config(self) -> ElevenLabsMusicBackendConfig:
        return self._config

    def _api_key(self) -> str:
        key = self._config.api_key or _env("ELEVENLABS_API_KEY")
        if not key:
            raise AbstractMusicError("Missing ElevenLabs API key. Set ELEVENLABS_API_KEY.")
        return str(key)

    def _configured_rate(self) -> Optional[int]:
        """The sample rate of the configured mp3 output_format (mp3_<rate>_<bitrate>)."""

        text = str(self._config.output_format or self._config.mp3_output_format or _DEFAULT_MP3_OUTPUT_FORMAT)
        m = re.match(r"^mp3_(\d+)_", text.strip().lower())
        return int(m.group(1)) if m else None

    def get_capabilities(self) -> MusicBackendCapabilities:
        caps = self._flat_capabilities()
        # The rate this backend produces follows the configured output_format, not a constant.
        rate = self._configured_rate()
        return replace(caps, sample_rates_hz=(rate,) if rate else None)

    def _flat_capabilities(self) -> MusicBackendCapabilities:
        model = self._config.model or _DEFAULT_MODEL
        return _checks.flat_capabilities(
            _registry_block(f"elevenlabs/{model}"),
            model_id=model,
            unknown_model=dict(
                supported_tasks=("text_to_music",),
                output_formats=("mp3",),
                supports_lyrics=True,
                supports_negative_prompt=True,
                supports_guidance_scale=False,
                supports_reference_audio=False,
                supports_video=False,
                max_duration_s=_MAX_SONG_MS / 1000.0,
            ),
            official_8bit_available=False,
            preferred_precision="remote hosted API",
        )

    def list_provider_models(self, *, task: Optional[str] = None) -> Sequence[ProviderModelInfo]:
        if task is not None and str(task) not in {"text_to_music", "music", "t2m"}:
            return ()
        return (
            ProviderModelInfo(
                id=_DEFAULT_MODEL,
                object="model",
                owned_by="ElevenLabs",
                capabilities=("text_to_music", "composition_plan"),
                raw={"provider": self.backend_id, "music_only": True},
            ),
        )

    def create_composition_plan(
        self,
        prompt: str,
        *,
        duration_s: Optional[float] = None,
        source_composition_plan: Optional[Any] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "prompt": _check_prompt_length(str(prompt or "")),
            "model_id": self._config.model or _DEFAULT_MODEL,
        }
        ms = _duration_ms(duration_s)
        if ms is not None:
            payload["music_length_ms"] = ms
        if source_composition_plan is not None:
            payload["source_composition_plan"] = _normalize_composition_plan(source_composition_plan)
        raw, _headers = _request(
            _join_url(self._config.base_url, "/v1/music/plan"),
            api_key=self._api_key(),
            payload=payload,
            accept="application/json",
            timeout_s=min(float(self._config.timeout_s), 120.0),
        )
        parsed = _json_payload(raw)
        if not isinstance(parsed, dict):
            raise AbstractMusicError("ElevenLabs Music plan endpoint returned an unexpected payload.")
        return _normalize_composition_plan(parsed)

    def _resolve_format(self, value: Any) -> Tuple[str, str]:
        """(format, source), refused BEFORE any request when the API cannot return it. The Music API
        returns mp3, pcm (raw samples), ulaw, alaw or opus, never a WAV container
        (https://elevenlabs.io/docs/api-reference/music/compose); this backend returns mp3. No format
        named: the format the configured output_format yields (mp3_* -> mp3; the API's own default for
        music_v1 is mp3_44100_128)."""

        text = "" if value is None else str(value).strip().lower()
        if text:
            if text == "wav":
                raise _checks.MusicRequestError(
                    f"{_BACKEND_NAME}: format='wav' cannot be produced: the ElevenLabs Music API has no WAV output "
                    "format (it returns mp3, pcm, ulaw, alaw or opus; "
                    "https://elevenlabs.io/docs/api-reference/music/compose). Request format='mp3'."
                )
            return _checks.resolve_format(text, ("mp3",), backend=_BACKEND_NAME)
        configured = str(self._config.output_format or "").strip().lower()
        if configured and not configured.startswith("mp3_"):
            raise _checks.MusicRequestError(
                f"{_BACKEND_NAME}: output_format={configured!r} is configured; this backend returns mp3 only "
                "(an mp3_* output_format)."
            )
        return "mp3", "backend_default"

    def _output_format_param(self, fmt: str) -> Optional[str]:
        """The `output_format` query value for `fmt`. The Music API has no WAV output format
        (mp3/pcm/ulaw/alaw/opus); a WAV request sends none and the response must BE a WAV."""

        configured = str(self._config.output_format or "").strip() or None
        if fmt == "mp3":
            value = configured or str(self._config.mp3_output_format or _DEFAULT_MP3_OUTPUT_FORMAT)
            if not value.lower().startswith("mp3_"):
                raise _checks.MusicRequestError(
                    f"{_BACKEND_NAME}: format='mp3' was requested but output_format={value!r} is configured."
                )
            return value
        if configured:
            raise _checks.MusicRequestError(
                f"{_BACKEND_NAME}: format={fmt!r} was requested but output_format={configured!r} is configured; "
                "they disagree."
            )
        return None

    def _request_payload(self, request: AudioGenerationRequest, fmt: str = "mp3") -> Tuple[Dict[str, Any], Dict[str, Any]]:
        name = _BACKEND_NAME
        extra = _checks.refuse_unknown_extra(request.extra, _ACCEPTED_EXTRA, backend=name)
        _checks.refuse_unsupported_fields(request, _SUPPORTED_FIELDS, backend=name)
        mode_raw = str(extra.get("composition_mode") or self._config.composition_mode or "auto").strip().lower()
        if mode_raw not in _COMPOSITION_MODES:
            raise _checks.MusicRequestError(
                f"{name}: composition_mode={mode_raw!r} is not one of {', '.join(sorted(set(_COMPOSITION_MODES)))}."
            )
        mode = _COMPOSITION_MODES[mode_raw]
        if request.composition_plan is not None and extra.get("composition_plan") is not None:
            raise _checks.MusicRequestError(f"{name}: composition_plan was given twice (request and extra).")
        composition_plan = request.composition_plan if request.composition_plan is not None else extra.get("composition_plan")
        instrumental_flag = _checks.parse_bool(request.instrumental, field="instrumental", backend=name)
        lyrics_say_instrumental = _checks.is_instrumental_marker(request.lyrics)
        real_lyrics = bool(str(request.lyrics or "").strip()) and not lyrics_say_instrumental
        if instrumental_flag and real_lyrics:
            raise _checks.MusicRequestError(
                f"{name}: instrumental=True and lyrics were both given; the lyrics would not be sung. "
                "Remove the lyrics or set instrumental=False."
            )
        instrumental = bool(instrumental_flag) or lyrics_say_instrumental
        bpm = _checks.parse_int(request.bpm, field="bpm", backend=name, minimum=1)
        tempo_words: List[str] = []
        if bpm is not None:
            tempo_words.append(f"{bpm} BPM")
        if request.keyscale is not None:
            tempo_words.append(str(request.keyscale))
        if request.timesignature is not None:
            tempo_words.append(f"{request.timesignature} time signature")
        seed = _checks.parse_seed(request.seed, backend=name, maximum=_MAX_SEED)
        model_id = str(self._config.model or _DEFAULT_MODEL)
        meta: Dict[str, Any] = {"warnings": ()}

        caller_plan = _normalize_composition_plan(composition_plan) if composition_plan is not None else None
        full_caller_plan = caller_plan is not None and bool(caller_plan["sections"])
        if mode == "prompt" and caller_plan is not None:
            raise _checks.MusicRequestError(f"{name}: composition_mode='prompt' and a composition_plan were both given.")
        use_plan = caller_plan is not None or mode == "plan"
        if mode == "auto" and (request.negative_prompt or real_lyrics):
            use_plan = True

        payload: Dict[str, Any] = {"model_id": model_id}
        if use_plan:
            if model_id not in _MUSICPROMPT_MODELS:
                raise _checks.MusicRequestError(
                    f"{name}: model {model_id!r} takes a different plan form (chunks); this backend writes the "
                    f"music_v1 plan form. Use model 'music_v1' or composition_mode='prompt'."
                )
            if full_caller_plan:
                conflicts = []
                if str(request.prompt or "").strip():
                    conflicts.append("prompt")
                if real_lyrics:
                    conflicts.append("lyrics")
                if request.negative_prompt:
                    conflicts.append("negative_prompt")
                if instrumental:
                    conflicts.append("instrumental")
                if tempo_words:
                    conflicts.append("bpm/keyscale/timesignature")
                total_ms = sum(int(s["duration_ms"]) for s in caller_plan["sections"])
                if request.duration_s is not None and _duration_ms(request.duration_s) != total_ms:
                    conflicts.append(f"duration_s={float(request.duration_s):g} (the plan's sections total {total_ms / 1000:g} s)")
                if conflicts:
                    raise _checks.MusicRequestError(
                        f"{name}: with a composition_plan the API takes no prompt, lyrics, negative prompt, "
                        f"instrumental flag or length outside the plan; {', '.join(conflicts)} would not be sent. "
                        "Put them in the plan (styles, section lines, durations) or omit the plan."
                    )
                plan = caller_plan
                _check_plan_limits(plan)
                meta["composition_plan_source"] = "request"
            else:
                total_ms = _duration_ms(request.duration_s)
                meta["duration_source"] = "request"
                if total_ms is None:
                    total_ms = _PLAN_DEFAULT_MS
                    meta["duration_source"] = "backend_default_for_plan"
                _check_prompt_length(str(request.prompt or ""))
                plan = _translate_request_to_plan(
                    request,
                    total_ms=total_ms,
                    instrumental=instrumental,
                    tempo_words=tempo_words,
                    extra_positive=caller_plan["positive_global_styles"] if caller_plan else (),
                    extra_negative=caller_plan["negative_global_styles"] if caller_plan else (),
                )
                meta["composition_plan_source"] = (
                    "backend_translation_of_request_and_plan_styles" if caller_plan else "backend_translation_of_request"
                )
            payload["composition_plan"] = plan
            meta["composition_plan_sent"] = plan
            respect = _checks.parse_bool(
                extra.get("respect_sections_durations", self._config.respect_sections_durations),
                field="respect_sections_durations",
                backend=name,
            )
            payload["respect_sections_durations"] = bool(respect)
            if seed is not None:
                payload["seed"] = int(seed)
        else:
            if request.negative_prompt:
                raise CapabilityNotSupportedError(
                    "ElevenLabs Music negative_prompt requires composition_mode='auto' or 'plan'."
                )
            if real_lyrics:
                raise CapabilityNotSupportedError(
                    "ElevenLabs Music explicit lyrics require composition_mode='auto' or 'plan'."
                )
            if seed is not None:
                raise _checks.MusicRequestError(
                    f"{name}: seed={seed} cannot be sent in prompt mode (the API takes a seed only with a "
                    "composition plan). Omit the seed or use composition_mode='plan'."
                )
            if "respect_sections_durations" in extra:
                raise _checks.MusicRequestError(
                    f"{name}: respect_sections_durations applies only to a composition plan; prompt mode was selected."
                )
            prompt = str(request.prompt or "").strip()
            if tempo_words:
                # The prompt is this mode's only input: tempo/key/metre are written into it.
                prompt = ", ".join([p for p in (prompt,) if p] + tempo_words)
                meta["prompt_additions"] = tuple(tempo_words)
            payload["prompt"] = _check_prompt_length(prompt)
            ms = _duration_ms(request.duration_s)
            if ms is not None:
                payload["music_length_ms"] = int(ms)
                meta["duration_source"] = "request"
            else:
                meta["duration_source"] = "model"
            if instrumental:
                payload["force_instrumental"] = True

        if _checks.parse_bool(
            extra.get("store_for_inpainting", self._config.store_for_inpainting), field="store_for_inpainting", backend=name
        ):
            payload["store_for_inpainting"] = True
        if _checks.parse_bool(extra.get("sign_with_c2pa", self._config.sign_with_c2pa), field="sign_with_c2pa", backend=name):
            if fmt != "mp3":
                raise _checks.MusicRequestError(f"{name}: sign_with_c2pa applies only to mp3 output.")
            payload["sign_with_c2pa"] = True
        meta["composition_mode"] = "plan" if use_plan else "prompt"
        meta["instrumental"] = instrumental
        if seed is not None:
            meta["seed"] = int(seed)
        return payload, meta

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        name = _BACKEND_NAME
        fmt, format_source = self._resolve_format(request.format)
        if request.guidance_scale is not None:
            raise CapabilityNotSupportedError("ElevenLabs Music backend does not support guidance_scale.")
        if request.num_inference_steps is not None:
            raise _checks.MusicRequestError(f"{name} has no num_inference_steps setting; omit it.")
        if request.vocal_language:
            raise _checks.MusicRequestError(
                f"{name}: vocal_language={request.vocal_language!r} has no field in the API; it would be ignored. "
                "Write the lyrics in the language you want, or omit it."
            )

        payload, payload_meta = self._request_payload(request, fmt)
        output_format = self._output_format_param(fmt)
        expected_rate = self._configured_rate()
        _checks.check_sample_rate(request.sample_rate, expected_rate, backend=name)
        url = _join_url(self._config.base_url, "/v1/music")
        if output_format:
            url = f"{url}?{urllib.parse.urlencode({'output_format': output_format})}"

        raw, headers = _request(
            url,
            api_key=self._api_key(),
            payload=payload,
            accept="audio/*,application/octet-stream,*/*",
            timeout_s=float(self._config.timeout_s),
        )
        data = _coerce_audio_bytes(raw)
        container, rate = _checks.sniff_audio(data)
        header_mime = str(headers.get("content-type") or "").split(";", 1)[0].strip()
        if container != fmt:
            hint = (
                " The ElevenLabs Music API lists no WAV output format (its default is MP3); request format='mp3'."
                if fmt == "wav" and container == "mp3"
                else ""
            )
            raise AbstractMusicError(
                f"{name}: format={fmt!r} was requested; the API returned "
                f"{container or 'bytes of no known audio format'} (content-type {header_mime or 'none'!r}). "
                f"Nothing is relabelled.{hint}"
            )
        _checks.check_sample_rate(request.sample_rate, rate, backend=name)
        requested_model = str(self._config.model or _DEFAULT_MODEL)
        metadata = {
            "backend": self.backend_id,
            "provider": self.backend_id,
            "remote": True,
            "music_only": True,
            # The API reference documents no response field or header naming the model that ran:
            # the id reported is the one requested.
            "model_id": requested_model,
            "model": requested_model,
            "requested_model_id": requested_model,
            "base_url": self._config.base_url,
            "format": fmt,
            "format_source": format_source,
            "mime_type": _mime_for_format(fmt),
            "sampling_rate": rate or expected_rate,
            "sampling_rate_source": "response" if rate else "output_format",
            "elevenlabs_output_format": output_format,
            "song_id": headers.get("song-id"),
            **payload_meta,
        }
        if request.duration_s is not None:
            metadata["duration_s"] = float(request.duration_s)
        if requested_model in _DEPRECATIONS:
            metadata["deprecation"] = dict(_DEPRECATIONS[requested_model])
        return GeneratedAsset(data=bytes(data), mime_type=_mime_for_format(fmt), media_type="audio", metadata=metadata)
