"""Shared request checks for the backends: honour a value the caller named, or refuse it.

The owner's rule: nothing the caller named explicitly (device, dtype, model, format, sample
rate, seed, duration, a request field, an ``extra`` key) is replaced or dropped silently. A
value is honoured exactly, or the call raises an error naming the value, the backend, and
what is accepted. ``auto`` may choose; the choice is recorded in the result metadata.

Standard library only: backends import this at module level, and discovery must never
pull in a model runtime.
"""

from __future__ import annotations

import io
import re
import secrets
import struct
import wave
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from ..errors import AbstractMusicError, DeviceRunError, MusicRequestError

__all__ = [
    "MusicRequestError",
    "DeviceRunError",
    "TRUE_WORDS",
    "FALSE_WORDS",
    "parse_bool",
    "parse_int",
    "parse_float",
    "parse_seed",
    "resolve_seed",
    "require_format",
    "check_sample_rate",
    "refuse_unknown_extra",
    "given_extra",
    "sniff_audio",
    "required_samples",
    "fit_wav_to_duration",
    "check_cpu_retry_switch",
    "cpu_retry_allowed",
    "device_failure",
    "CPU_RETRY_SWITCH",
]

TRUE_WORDS = frozenset({"true", "1", "yes", "on"})
FALSE_WORDS = frozenset({"false", "0", "no", "off"})

#: Config field (all four local torch backends) that authorises ONE retry on the CPU after
#: a failure on MPS. Off by default; applies only when the configured device is "auto".
CPU_RETRY_SWITCH = "auto_retry_cpu_on_mps_error"

#: The largest seed torch generators accept (unsigned 64-bit).
_MAX_SEED = 2**64 - 1




def _refuse(message: str, field: Optional[str] = None) -> None:
    """Refuse a request value; `field` is the request field it is about (the refusal contract's
    `named_by_source`), None when no single field can be named."""

    raise MusicRequestError(message, named_by_source=field)


def parse_bool(value: Any, *, field: str, backend: str) -> Optional[bool]:
    """Strict boolean: a bool, 0/1, or one of true/false/1/0/yes/no/on/off. None stays None.
    Anything else raises (``bool("false")`` is True; never read text that way)."""

    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        word = value.strip().lower()
        if word in TRUE_WORDS:
            return True
        if word in FALSE_WORDS:
            return False
    _refuse(
        f"{backend}: {field} must be true or false (true/false, 1/0, yes/no, on/off); got {value!r}.", field
    )
    return None  # pragma: no cover


def parse_int(value: Any, *, field: str, backend: str, minimum: Optional[int] = None, maximum: Optional[int] = None) -> Optional[int]:
    """An int or an integer-valued string. None stays None; bools, floats and other text raise."""

    if value is None:
        return None
    out: Optional[int] = None
    if isinstance(value, bool):
        out = None
    elif isinstance(value, int):
        out = int(value)
    elif isinstance(value, str):
        text = value.strip()
        try:
            out = int(text, 10)
        except ValueError:
            out = None
    if out is None:
        _refuse(f"{backend}: {field} must be an integer (or a string of one); got {value!r}.", field)
    assert out is not None
    if minimum is not None and out < minimum:
        _refuse(f"{backend}: {field} must be >= {minimum}; got {out}.", field)
    if maximum is not None and out > maximum:
        _refuse(f"{backend}: {field} must be <= {maximum}; got {out}.", field)
    return out


def parse_float(value: Any, *, field: str, backend: str) -> Optional[float]:
    """A number or a numeric string. None stays None; bools and other text raise."""

    if value is None:
        return None
    if isinstance(value, bool):
        _refuse(f"{backend}: {field} must be a number; got {value!r}.", field)
    try:
        out = float(value)
    except (TypeError, ValueError):
        _refuse(f"{backend}: {field} must be a number; got {value!r}.", field)
        raise  # pragma: no cover
    if out != out or out in (float("inf"), float("-inf")):
        _refuse(f"{backend}: {field} must be a finite number; got {value!r}.", field)
    return out


def parse_seed(value: Any, *, backend: str, maximum: int = _MAX_SEED) -> Optional[int]:
    """The caller's seed: an int or an integer-valued string, 0 <= seed <= `maximum` (by default
    2**64 - 1, what torch generators take; a provider may document less). None means "random"
    (see `resolve_seed`). A float, a negative value or other text raises: a seed that cannot be
    applied is never reported as applied."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        _refuse(
            f"{backend}: seed must be an integer (or a string of one) between 0 and {maximum}; got {value!r}. "
            "Omit it for a random seed.",
            "seed",
        )
    return parse_int(value, field="seed", backend=backend, minimum=0, maximum=maximum)


def resolve_seed(value: Any, *, backend: str, upper: int = 2**31 - 1) -> Tuple[int, str]:
    """(seed actually used, source): the caller's seed ("request"), or a random one drawn here
    ("random") so the seed that produced the audio is always recorded."""

    seed = parse_seed(value, backend=backend)
    if seed is None:
        return int(secrets.randbelow(int(upper) + 1)), "random"
    return int(seed), "request"


def require_format(value: Any, supported: Iterable[str], *, backend: str, default: str = "wav") -> str:
    """The requested output format, lower-cased; one the backend cannot produce raises.
    None (or empty) means the backend's own default."""

    return resolve_format(value, supported, backend=backend, default=default)[0]


def resolve_format(
    value: Any, supported: Iterable[str], *, backend: str, default: Optional[str] = "wav"
) -> Tuple[Optional[str], str]:
    """(format, source). `value` None or empty: (`default`, "backend_default"); `default` may be
    None when the backend only learns its format from the result. An explicit value the backend
    cannot produce raises; otherwise (value, "request")."""

    text = "" if value is None else str(value).strip().lower()
    allowed = tuple(str(f).lower() for f in supported)
    if not text:
        return default, "backend_default"
    if text not in allowed:
        _refuse(f"{backend} writes {', '.join(allowed)}; format={value!r} is not one of them.", "format")
    return text, "request"


def check_sample_rate(requested: Any, produced: Optional[int], *, backend: str, resamples: bool = False) -> None:
    """A requested sample rate must be the rate the backend produces (no backend here resamples).
    `produced=None`: the backend cannot tell before or after generation, so a requested rate
    cannot be guaranteed and is refused."""

    if requested is None or resamples:
        return
    rate = parse_int(requested, field="sample_rate", backend=backend, minimum=1)
    if produced is None:
        _refuse(
            f"{backend}: sample_rate={requested!r} cannot be guaranteed: this backend does not resample and cannot "
            "establish the rate of its output for this request. Omit sample_rate.",
            "sample_rate",
        )
    if int(rate) != int(produced):
        _refuse(
            f"{backend} produces {int(produced)} Hz audio and does not resample; sample_rate={requested!r} was "
            f"requested. Omit sample_rate or request {int(produced)}.",
            "sample_rate",
        )


#: The instrumental lyrics marker: documented by ACE-Step ("Use "[Instrumental]" for instrumental
#: tracks", docs/en/INFERENCE.md) and written by this package's planner. Any other text is lyrics.
INSTRUMENTAL_MARKER = "[Instrumental]"


def is_instrumental_marker(lyrics: Any) -> bool:
    """True only for the exact marker (surrounding whitespace ignored); "[inst]", "instrumental"
    and other spellings are sung-lyrics text and are never reinterpreted."""

    return isinstance(lyrics, str) and lyrics.strip() == INSTRUMENTAL_MARKER


def given_extra(extra: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The `extra` keys the caller actually set: a None value means "not set"."""

    return {str(k): v for k, v in dict(extra or {}).items() if v is not None and str(k).strip()}


#: The typed request fields a backend must either use or refuse (see `refuse_unsupported_fields`).
PROMOTED_FIELDS: Tuple[str, ...] = ("instrumental", "positive_styles", "negative_styles", "bpm", "keyscale", "timesignature")


def field_given(request: Any, name: str) -> bool:
    """A typed request field counts as given when it is not None and not an empty collection
    (`instrumental=False` is a stated choice and counts)."""

    value = getattr(request, name, None)
    if value is None:
        return False
    if isinstance(value, (list, tuple, set)):
        return len(value) > 0
    if isinstance(value, str):
        return bool(value.strip())
    return True


def refuse_unsupported_fields(request: Any, supported: Iterable[str], *, backend: str) -> None:
    """Refuse a typed request field (`PROMOTED_FIELDS`) the backend's model has no input for.

    The capability block refuses these before MusicManager calls a backend; this check gives
    a backend called directly the same answer, by field name, instead of ignoring the value.
    """

    allowed = {str(name) for name in supported}
    unused = sorted(name for name in PROMOTED_FIELDS if name not in allowed and field_given(request, name))
    if unused:
        _refuse(
            f"{backend} does not use the request field(s) {', '.join(unused)}: they would be ignored. "
            "Remove them, or choose a model that takes them (abstractmusic models --needs ...).",
            unused[0] if len(unused) == 1 else None,
        )


def style_words(value: Any, *, field: str, backend: str) -> Tuple[str, ...]:
    """Style words from a request field: a sequence of words, or one string split on commas,
    semicolons and line breaks; blanks dropped, order kept, case-insensitive duplicates dropped."""

    if value is None:
        return ()
    if isinstance(value, str):
        parts = re.split(r"[,;\n]+", value)
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        _refuse(f"{backend}: {field} must be a list of style words (or one comma-separated string), got {value!r}.", field)
    out: List[str] = []
    seen = set()
    for part in parts:
        if not isinstance(part, str):
            _refuse(f"{backend}: {field} must contain words (strings), got {part!r}.", field)
        word = " ".join(part.split())
        if word and word.lower() not in seen:
            seen.add(word.lower())
            out.append(word)
    return tuple(out)


def refuse_unknown_extra(
    extra: Optional[Mapping[str, Any]],
    accepted: Iterable[str],
    *,
    backend: str,
    neutral: Optional[Mapping[str, Iterable[Any]]] = None,
) -> Dict[str, Any]:
    """Return the set `extra` keys; raise when one is outside the backend's declared set.

    `neutral`: key -> values that mean "no choice" (for example composition_mode="auto"
    forwarded to every engine by the CLI); such a key is ignored, not refused.
    """

    given = given_extra(extra)
    allowed = set(str(k) for k in accepted)
    neutral_map = {str(k): tuple(v) for k, v in dict(neutral or {}).items()}
    unknown = []
    for key, value in given.items():
        if key in allowed:
            continue
        if key in neutral_map and _neutral_match(value, neutral_map[key]):
            continue
        unknown.append(key)
    if unknown:
        _refuse(
            f"{backend} does not use the request field(s) {', '.join(sorted(unknown))}: they would be ignored. "
            f"Fields it accepts in extra: {', '.join(sorted(allowed)) or '(none)'}.",
            unknown[0] if len(unknown) == 1 else None,
        )
    return {k: v for k, v in given.items() if k in allowed}


def _neutral_match(value: Any, values: Tuple[Any, ...]) -> bool:
    for candidate in values:
        if isinstance(candidate, str) and isinstance(value, str):
            if value.strip().lower() == candidate.lower():
                return True
        elif value is candidate or (type(value) is type(candidate) and value == candidate):
            return True
    return False


# --------------------------------------------------------------------------- #
# Audio containers (sniffing; WAV trimming)
# --------------------------------------------------------------------------- #

_MP3_RATES = {
    3: (44100, 48000, 32000),  # MPEG-1
    2: (22050, 24000, 16000),  # MPEG-2
    0: (11025, 12000, 8000),  # MPEG-2.5
}


def _mp3_rate(data: bytes) -> Optional[int]:
    pos = 0
    if data[:3] == b"ID3" and len(data) >= 10:
        size = (data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 | (data[8] & 0x7F) << 7 | (data[9] & 0x7F)
        pos = 10 + size
    while pos + 4 <= len(data) and pos < 1 << 20:
        if data[pos] == 0xFF and (data[pos + 1] & 0xE0) == 0xE0:
            version = (data[pos + 1] >> 3) & 0x3
            index = (data[pos + 2] >> 2) & 0x3
            if version in _MP3_RATES and index < 3:
                return _MP3_RATES[version][index]
        pos += 1
    return None


def sniff_audio(data: bytes) -> Tuple[Optional[str], Optional[int]]:
    """(container, sample rate) read from the bytes themselves: "wav", "flac", "mp3", "ogg",
    or (None, None) when the bytes are none of these."""

    raw = bytes(data or b"")
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw), "rb") as reader:
                return "wav", int(reader.getframerate())
        except Exception:
            return "wav", None
    if raw[:4] == b"fLaC":
        # STREAMINFO is the first metadata block: 20-bit sample rate at block offset 10.
        if len(raw) >= 4 + 4 + 13:
            block = raw[8:]
            rate = (block[10] << 12) | (block[11] << 4) | (block[12] >> 4)
            return "flac", int(rate) or None
        return "flac", None
    if raw[:4] == b"OggS":
        return "ogg", None
    if raw[:3] == b"ID3" or (len(raw) >= 2 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return "mp3", _mp3_rate(raw)
    return None, None


def required_samples(duration_s: float, sample_rate: int) -> int:
    """The number of samples a result of `duration_s` seconds has at `sample_rate`."""

    return int(round(float(duration_s) * float(sample_rate)))


def fit_wav_to_duration(data: bytes, *, duration_s: float, backend: str) -> Tuple[bytes, Dict[str, Any]]:
    """Trim a WAV to exactly ``round(duration_s * rate)`` frames. Audio SHORTER than that is
    an error (nothing is padded or stretched). Returns (wav bytes, report)."""

    try:
        with wave.open(io.BytesIO(bytes(data)), "rb") as reader:
            params = reader.getparams()
            frames = reader.readframes(params.nframes)
    except Exception as exc:
        raise AbstractMusicError(f"{backend}: the generated audio is not a readable WAV ({exc}).") from exc
    rate = int(params.framerate)
    target = required_samples(duration_s, rate)
    produced = int(params.nframes)
    if produced < target:
        raise AbstractMusicError(
            f"{backend} produced {produced} samples ({produced / rate:.3f} s at {rate} Hz) for a "
            f"{float(duration_s):g} s request ({target} samples): the result is shorter than requested. "
            "Nothing was padded."
        )
    report = {
        "requested_duration_s": float(duration_s),
        "generated_samples": produced,
        "returned_samples": target,
        "trimmed_samples": produced - target,
        "trimmed": produced > target,
        "padded": False,
        "actual_duration_s": target / float(rate),
        "sample_rate_hz": rate,
    }
    if produced == target:
        return bytes(data), report
    frame_bytes = int(params.nchannels) * int(params.sampwidth)
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(int(params.nchannels))
        writer.setsampwidth(int(params.sampwidth))
        writer.setframerate(rate)
        writer.writeframes(frames[: target * frame_bytes])
    return out.getvalue(), report


def wav_frames(data: bytes) -> Tuple[int, int]:
    """(frames, sample rate) of a WAV."""

    with wave.open(io.BytesIO(bytes(data)), "rb") as reader:
        return int(reader.getnframes()), int(reader.getframerate())


# --------------------------------------------------------------------------- #
# Device: no retry on another device unless the caller opted in
# --------------------------------------------------------------------------- #

def _norm_device(value: Any) -> str:
    return str(value or "").strip().lower() or "auto"


def check_cpu_retry_switch(device: Any, opt_in: Any, *, backend: str) -> None:
    """The CPU retry is for ``device="auto"`` only: a device named explicitly is that device
    or an error, so the switch together with an explicit device is a contradiction."""

    if not isinstance(opt_in, bool):
        _refuse(f"{backend}: {CPU_RETRY_SWITCH} must be True or False; got {opt_in!r}.")
    if opt_in and _norm_device(device) != "auto":
        _refuse(
            f"{backend}: {CPU_RETRY_SWITCH}=True applies only to device='auto'; device={device!r} was named "
            "explicitly and is used or the call fails. Use device='auto' to allow a CPU retry."
        )


def cpu_retry_allowed(configured_device: Any, failed_device: Any, opt_in: Any) -> bool:
    return bool(opt_in) and _norm_device(configured_device) == "auto" and _norm_device(failed_device) == "mps"


def device_failure(backend: str, device: Any, configured_device: Any, exc: BaseException, *, what: str = "generation") -> DeviceRunError:
    """The error raised instead of a CPU retry: names the device, how it was chosen, the
    original error (also chained as __cause__), and the opt-in."""

    chosen = "named explicitly" if _norm_device(configured_device) != "auto" else "chosen by device='auto'"
    hint = (
        f"The CPU was not tried: set {CPU_RETRY_SWITCH}=True (with device='auto') to allow one CPU retry, or ask for "
        "device='cpu'."
    )
    return DeviceRunError(
        f"{backend}: {what} failed on device {str(device)!r} ({chosen}): {type(exc).__name__}: {exc}. {hint}"
    )


def safetensors_header_shapes(path: str) -> Dict[str, Tuple[int, ...]]:
    """Tensor name -> shape from a .safetensors header (reads the header only)."""

    import json

    with open(path, "rb") as fh:
        (length,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(length))
    header.pop("__metadata__", None)
    return {str(k): tuple(int(d) for d in v.get("shape", ())) for k, v in header.items()}


# --------------------------------------------------------------------------- #
# Flat capability fields: from the model's block, never typed twice
# --------------------------------------------------------------------------- #

def flat_capabilities(block: Any, *, model_id: Optional[str], unknown_model: Mapping[str, Any], **backend_own: Any) -> Any:
    """`MusicBackendCapabilities` whose flat fields come FROM the registry block of the model the
    backend runs (`block.legacy_fields()` and the block's output section). For a model the registry
    does not list (block None), the flat fields are `unknown_model`: only what the backend's own
    code can state. `backend_own` carries fields the block has no say in (preferred_precision,
    official_8bit_available, own_request_notes)."""

    from ..types import MusicBackendCapabilities

    if block is None:
        fields = dict(unknown_model)
    else:
        legacy = block.legacy_fields()
        fields = {
            "supported_tasks": tuple(block.tasks),
            "output_formats": tuple(block.output.formats),
            "supports_lyrics": legacy["supports_lyrics"],
            "supports_negative_prompt": legacy["supports_negative_prompt"],
            "supports_guidance_scale": legacy["supports_guidance_scale"],
            "supports_reference_audio": legacy["supports_reference_audio"],
            "supports_video": legacy["supports_video"],
            "max_duration_s": block.output.max_duration_s,
            "sample_rates_hz": tuple(block.output.sample_rates_hz) if block.output.sample_rates_hz is not None else None,
            "license": legacy["license"],
            "commercial_allowed": legacy["commercial_allowed"],
        }
    return MusicBackendCapabilities(model_id=model_id, model_capabilities=block, **fields, **backend_own)


# --------------------------------------------------------------------------- #
# Text length: refuse what a tokenizer would cut
# --------------------------------------------------------------------------- #

def count_tokens(tokenizer: Any, text: str) -> int:
    """Tokens `tokenizer` produces for `text` with its default special tokens and no truncation:
    what the encoder would receive before any cut."""

    encoded = tokenizer(text, truncation=False)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return len(ids)


def refuse_over_long(
    text: str, tokenizer: Any, limit: int, *, field: str, backend: str, where: str
) -> Dict[str, Any]:
    """Refuse `text` when it has more tokens than `limit` (the length at which the model's own
    tokenization would cut it). Returns the record for the result metadata."""

    tokens = count_tokens(tokenizer, text)
    if tokens > int(limit):
        _refuse(
            f"{backend}: the {field} is {tokens} tokens (special tokens included); the model reads at most "
            f"{int(limit)} tokens ({where}). Nothing is cut: shorten the {field}."
        )
    return {"tokens": tokens, "limit": int(limit), "unit": "tokens", "source": where}
