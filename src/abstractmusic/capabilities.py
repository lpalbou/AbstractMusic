"""Typed, provider-neutral capability description of one music/audio model.

One `MusicModelCapabilities` per model, the same shape for every provider (remote APIs,
local checkpoints, planned research entries), so a caller can ask "which models sing
lyrics in French for three minutes and let me set the key" without reading prose.

Unknown is a first-class value: ``None`` (JSON ``null``) means "not established by this
repository's code, registry, docs or recorded measurements", never "no". Every key of
the schema is present in every serialized block (``null`` allowed, omission not), so
adding a provider forces an answer for each capability.

The parser is strict: a block whose values contradict each other (a range on an
unsupported control, a measured group without a measurement, a remote model without an
API key variable, ...) is refused with the path of the offending value.

`decide_request` answers, for one model and one request, what MusicManager does with it
(accept / refuse and why / pass a value whose effect is not established); `find_models`
uses the same function, so the query and the manager cannot drift apart.

This module is dependency-light (standard library only): discovery imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from .errors import MusicRequestError

SCHEMA_VERSION = 1

# --------------------------------------------------------------------------- vocabularies

#: How a request feature reaches the model. ``None`` = not established.
#: native: a real model/API input. prompt: written into a text the model reads (the
#: caption, or a lyrics marker). post: applied to the audio afterwards. inherent: the model
#: always does this, so the request is satisfied without being sent (MusicGen makes
#: instrumentals only). unsupported: the request is refused.
SUPPORT_VALUES: Tuple[str, ...] = ("native", "prompt", "post", "inherent", "unsupported")
SUPPORTED: frozenset = frozenset({"native", "prompt", "post", "inherent"})

#: Content modes (vocals, instrumental). ``None`` = not established.
CONTENT_VALUES: Tuple[str, ...] = ("supported", "unsupported")

#: What the requested duration means for the result. ``None`` = not established.
#: exact: the result has round(duration_s x rate) samples, or the call fails.
#: upper_bound: at most the requested length. fixed_set: one of `duration_set_s`.
#: model_decides: the model chooses the length. approximate: about the requested length
#: (e.g. a token budget), not trimmed.
DURATION_SEMANTICS: Tuple[str, ...] = ("exact", "upper_bound", "fixed_set", "model_decides", "approximate")

#: What a group of values rests on. measured: a recorded measurement in this repository
#: (the group must carry it: an adherence record, a measured_on text, validated devices).
#: documented: a document (this repository's docs, or a provider document; the licence
#: needs its URL). code: this repository's code does it. not_established: nothing in the
#: group is established (every value of the group is null).
EVIDENCE_VALUES: Tuple[str, ...] = ("measured", "documented", "code", "not_established")
EVIDENCE_GROUPS: Tuple[str, ...] = ("tasks", "inputs", "content", "output", "controls", "limits", "runtime", "licence")

#: The task vocabulary (closed: a misspelt task is an error).
TASK_NAMES: Tuple[str, ...] = (
    "text_to_music",
    "text_to_audio",
    "lyrics_to_music",
    "unconditional_midi",
    "video_to_audio",
    "video_text_to_audio",
    "audio_to_audio",
    "continuation",
    "inpainting",
)
FORMAT_NAMES: Tuple[str, ...] = ("wav", "mp3", "flac", "ogg", "opus", "mid")
RUNTIME_NAMES: Tuple[str, ...] = ("torch", "mlx")
DEVICE_NAMES: Tuple[str, ...] = ("cuda", "mps", "xpu", "cpu", "apple-gpu")
LOCATIONS: Tuple[str, ...] = ("local", "remote")

#: Adherence metrics. share_of_clips: `rate` = clips that followed the request / `n`
#: clips. median_word_recall: `rate` = the median, over `n` clips, of the share of
#: requested lyric words recognized in the audio.
ADHERENCE_METRICS: Tuple[str, ...] = ("share_of_clips", "median_word_recall")

#: Units and overflow behaviour of a text limit.
LIMIT_UNITS: Tuple[str, ...] = ("characters", "tokens")
#: refused: a longer text raises before generation. truncated: the model's encoder cuts it.
LIMIT_OVERFLOW: Tuple[str, ...] = ("refused", "truncated")

#: Commercial use under the model's licence or terms. allowed: any user may (conditions are
#: notices, attribution or use restrictions). conditional: allowed only under conditions
#: that exclude some users or uses (a revenue threshold, a plan, a field of use).
#: not_allowed: non-commercial only. ``None``: not established.
COMMERCIAL_USE_VALUES: Tuple[str, ...] = ("allowed", "conditional", "not_allowed")

#: What a seed reproduces. same_runtime_device_precision: the same seed and request give
#: the same audio on the same runtime, device and precision. same_runtime: also across
#: devices of one runtime. everywhere: across runtimes too. none: a seed does not
#: reproduce a result. ``None``: not established.
SEED_SCOPES: Tuple[str, ...] = ("same_runtime_device_precision", "same_runtime", "everywhere", "none")

INPUT_NAMES: Tuple[str, ...] = (
    "prompt",
    "lyrics",
    "section_tags",
    "vocal_language",
    "negative_prompt",
    #: a style or timbre example the result should resemble
    "reference_audio",
    #: an audio the result transforms or continues (audio-to-audio, continuation, inpainting)
    "source_audio",
    "video",
    "composition_plan",
)
CONTENT_NAMES: Tuple[str, ...] = ("vocals", "instrumental")
#: The same control list for every model.
CONTROL_NAMES: Tuple[str, ...] = (
    "seed",
    "inference_steps",
    "guidance_scale",
    "tempo",
    "key",
    "time_signature",
    "style_tags",
    "negative_styles",
    "structure",
    "instrumental_switch",
    "early_end",
    "fade",
)
LIMIT_NAMES: Tuple[str, ...] = ("prompt", "lyrics")


class CapabilitySchemaError(ValueError):
    """A capability block does not match the schema (missing/unknown key, bad or contradictory value)."""


# --------------------------------------------------------------------------- immutable helpers


class FrozenMap(Mapping):
    """A read-only, hashable mapping (blocks handed out by the registry are deeply immutable)."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any] = ()) -> None:  # type: ignore[assignment]
        object.__setattr__(self, "_data", dict(data))

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        return hash(tuple(self._data.items()))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return dict(self._data) == dict(other)
        return NotImplemented

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenMap is read-only")

    def __repr__(self) -> str:
        return f"FrozenMap({self._data!r})"


# --------------------------------------------------------------------------- parse helpers


def _expect_keys(where: str, raw: Any, keys: Iterable[str]) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise CapabilitySchemaError(f"{where} must be an object, got {type(raw).__name__}")
    wanted = list(keys)
    missing = [k for k in wanted if k not in raw]
    unknown = sorted(str(k) for k in raw if k not in wanted)
    if missing:
        raise CapabilitySchemaError(f"{where} is missing {', '.join(missing)} (null is allowed, omission is not)")
    if unknown:
        raise CapabilitySchemaError(f"{where} has unknown keys: {', '.join(unknown)}")
    return raw


def _opt_enum(where: str, value: Any, allowed: Sequence[str]) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or value not in allowed:
        raise CapabilitySchemaError(f"{where} must be one of {', '.join(allowed)} or null, got {value!r}")
    return value


def _opt_text(where: str, value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise CapabilitySchemaError(f"{where} must be a non-empty string or null, got {value!r}")
    return value.strip()


def _opt_bool(where: str, value: Any) -> Optional[bool]:
    if value is None or isinstance(value, bool):
        return value
    raise CapabilitySchemaError(f"{where} must be true, false or null, got {value!r}")


def _opt_number(where: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise CapabilitySchemaError(f"{where} must be a number or null, got {value!r}")
    return float(value)


def _number(where: str, value: Any) -> float:
    out = _opt_number(where, value)
    if out is None:
        raise CapabilitySchemaError(f"{where} must be a number, got null")
    return out


def _opt_positive(where: str, value: Any, *, allow_zero: bool = False) -> Optional[float]:
    out = _opt_number(where, value)
    if out is not None and (out < 0 or (out == 0 and not allow_zero)):
        bound = "zero or more" if allow_zero else "greater than zero"
        raise CapabilitySchemaError(f"{where} must be {bound} or null, got {value!r}")
    return out


def _opt_positive_int(where: str, value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CapabilitySchemaError(f"{where} must be a positive integer or null, got {value!r}")
    return int(value)


def _number_out(value: Optional[float]) -> Optional[Union[int, float]]:
    if value is None:
        return None
    return int(value) if float(value).is_integer() else float(value)


def _opt_str_list(where: str, value: Any, *, allowed: Optional[Sequence[str]] = None, unique: bool = True) -> Optional[Tuple[str, ...]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) and v.strip() for v in value):
        raise CapabilitySchemaError(f"{where} must be a list of strings or null, got {value!r}")
    items = tuple(v.strip() for v in value)
    if allowed is not None:
        bad = [v for v in items if v not in allowed]
        if bad:
            raise CapabilitySchemaError(f"{where}: {', '.join(bad)} not in {', '.join(allowed)}")
    if unique and len({v.lower() for v in items}) != len(items):
        raise CapabilitySchemaError(f"{where} lists a value twice: {list(items)!r}")
    return items


def _str_list(where: str, value: Any, *, allowed: Optional[Sequence[str]] = None, non_empty: bool = False) -> Tuple[str, ...]:
    out = _opt_str_list(where, value, allowed=allowed)
    if out is None:
        raise CapabilitySchemaError(f"{where} must be a list of strings (empty allowed), got null")
    if non_empty and not out:
        raise CapabilitySchemaError(f"{where} must not be empty")
    return out


def _opt_pair(where: str, value: Any) -> Optional[Tuple[float, float]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CapabilitySchemaError(f"{where} must be [min, max] or null, got {value!r}")
    low, high = _number(where, value[0]), _number(where, value[1])
    if low > high:
        raise CapabilitySchemaError(f"{where} must be [min, max] with min <= max, got {value!r}")
    return (low, high)


#: Languages without an ISO 639-1 code that models sing, by their ISO 639-3 code.
LANGUAGE_CODES_WITHOUT_ISO_639_1: Dict[str, str] = {"yue": "Cantonese"}


def _is_language_code(value: str) -> bool:
    """An ISO 639-1 code (two lower-case letters), or one of LANGUAGE_CODES_WITHOUT_ISO_639_1."""
    return (len(value) == 2 and value.isalpha() and value.islower()) or value in LANGUAGE_CODES_WITHOUT_ISO_639_1


# --------------------------------------------------------------------------- parts


@dataclass(frozen=True)
class Adherence:
    """How often a request was followed under one `condition` (how it was asked), as
    measured: `rate` over `n` clips, read as `metric`."""

    condition: str
    rate: float
    n: int
    metric: str
    note: Optional[str]

    KEYS = ("condition", "rate", "n", "metric", "note")

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Adherence":
        raw = _expect_keys(where, raw, cls.KEYS)
        condition = _opt_text(f"{where}.condition", raw["condition"])
        if condition is None:
            raise CapabilitySchemaError(f"{where}.condition is required: how the request was made when it was measured")
        rate = _number(f"{where}.rate", raw["rate"])
        if not 0.0 <= rate <= 1.0:
            raise CapabilitySchemaError(f"{where}.rate must be between 0 and 1, got {rate}")
        n = raw["n"]
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise CapabilitySchemaError(f"{where}.n must be a positive integer, got {n!r}")
        metric = _opt_enum(f"{where}.metric", raw["metric"], ADHERENCE_METRICS)
        if metric is None:
            raise CapabilitySchemaError(f"{where}.metric must be one of {', '.join(ADHERENCE_METRICS)}")
        return cls(condition=condition, rate=rate, n=int(n), metric=metric, note=_opt_text(f"{where}.note", raw["note"]))

    def to_dict(self) -> Dict[str, Any]:
        return {"condition": self.condition, "rate": _number_out(self.rate), "n": self.n, "metric": self.metric, "note": self.note}


@dataclass(frozen=True)
class Feature:
    """One input or control. Every input and control has this same cell shape.

    support: SUPPORT_VALUES or None. range: [min, max] of accepted values. default: the
    value used when the request has none. values: the established values (a list, or
    "any"). adherence: how well it was followed when measured, one record per condition
    (the first is the default request; `primary_adherence`). requires: the feature is
    honoured only when the request also uses one of these capabilities. excludes: the
    request is refused when it also uses one of these. model_supports: whether the
    provider documents that the model itself can do it (true with support "unsupported"
    = "the model can, this package does not implement it"; the source is in the note).
    note: free text.
    """

    support: Optional[str]
    range: Optional[Tuple[float, float]] = None
    default: Any = None
    values: Optional[Union[Tuple[str, ...], str]] = None
    adherence: Optional[Tuple[Adherence, ...]] = None
    requires: Optional[Tuple[str, ...]] = None
    excludes: Optional[Tuple[str, ...]] = None
    model_supports: Optional[bool] = None
    note: Optional[str] = None

    KEYS = ("support", "range", "default", "values", "adherence", "requires", "excludes", "model_supports", "note")

    @property
    def supported(self) -> Optional[bool]:
        """True/False when established, None when not."""

        if self.support is None:
            return None
        return self.support in SUPPORTED

    @property
    def primary_adherence(self) -> Optional[Adherence]:
        """The measurement of the default request (the first record), or None."""

        return self.adherence[0] if self.adherence else None

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Feature":
        raw = _expect_keys(where, raw, cls.KEYS)
        support = _opt_enum(f"{where}.support", raw["support"], SUPPORT_VALUES)
        rng = _opt_pair(f"{where}.range", raw["range"])
        default = raw["default"]
        if default is not None and (not isinstance(default, (str, int, float, bool)) or default != default):
            raise CapabilitySchemaError(f"{where}.default must be a scalar or null, got {default!r}")
        values = raw["values"]
        if values is not None and values != "any":
            values = _opt_str_list(f"{where}.values", values)
            if not values:
                raise CapabilitySchemaError(f"{where}.values must not be empty (null when not established)")
        adherence_raw = raw["adherence"]
        adherence = None
        if adherence_raw is not None:
            if not isinstance(adherence_raw, (list, tuple)) or not adherence_raw:
                raise CapabilitySchemaError(f"{where}.adherence must be a non-empty list of records (one per condition) or null")
            adherence = tuple(Adherence.from_dict(item, f"{where}.adherence[{i}]") for i, item in enumerate(adherence_raw))
            conditions = [a.condition for a in adherence]
            if len(set(conditions)) != len(conditions):
                raise CapabilitySchemaError(f"{where}.adherence lists a condition twice")
        names = capability_names()
        requires = _opt_str_list(f"{where}.requires", raw["requires"], allowed=names)
        excludes = _opt_str_list(f"{where}.excludes", raw["excludes"], allowed=names)
        for label, items in (("requires", requires), ("excludes", excludes)):
            if items is not None and not items:
                raise CapabilitySchemaError(f"{where}.{label} must not be empty (null when there is none)")
        note = _opt_text(f"{where}.note", raw["note"])
        model_supports = _opt_bool(f"{where}.model_supports", raw["model_supports"])
        if model_supports is not None and note is None:
            raise CapabilitySchemaError(f"{where}.model_supports is given without a note naming its source")
        if model_supports is False and support == "native":
            raise CapabilitySchemaError(f"{where} is native but model_supports is false")
        # Consistency: an unsupported feature has nothing to describe; an unknown one has no
        # measurement and no relation to other features.
        if support == "unsupported":
            filled = [k for k, v in (("range", rng), ("default", default), ("values", values), ("adherence", adherence),
                                     ("requires", requires), ("excludes", excludes)) if v is not None]
            if filled:
                raise CapabilitySchemaError(f"{where} is unsupported but gives {', '.join(filled)}")
        if support is None:
            filled = [k for k, v in (("adherence", adherence), ("requires", requires), ("excludes", excludes)) if v is not None]
            if filled:
                raise CapabilitySchemaError(f"{where} support is not established but gives {', '.join(filled)}")
        if rng is not None and isinstance(default, bool):
            raise CapabilitySchemaError(f"{where} has a range but a boolean default")
        if rng is not None and default is not None:
            if isinstance(default, str) or not rng[0] <= float(default) <= rng[1]:
                raise CapabilitySchemaError(f"{where}.default {default!r} is outside its range {list(rng)!r}")
        if isinstance(values, tuple) and isinstance(default, str) and default not in values:
            raise CapabilitySchemaError(f"{where}.default {default!r} is not one of its values")
        return cls(
            support=support,
            range=rng,
            default=default,
            values=values,
            adherence=adherence,
            requires=requires,
            excludes=excludes,
            model_supports=model_supports,
            note=note,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "support": self.support,
            "range": [_number_out(v) for v in self.range] if self.range is not None else None,
            "default": self.default,
            "values": list(self.values) if isinstance(self.values, tuple) else self.values,
            "adherence": [a.to_dict() for a in self.adherence] if self.adherence is not None else None,
            "requires": list(self.requires) if self.requires is not None else None,
            "excludes": list(self.excludes) if self.excludes is not None else None,
            "model_supports": self.model_supports,
            "note": self.note,
        }


@dataclass(frozen=True)
class ContentMode:
    """Vocals or instrumental: whether the model produces it, how it is asked for, and (for
    vocals) the languages it is established to sing (ISO 639-1 codes, or "any")."""

    support: Optional[str]
    how: Optional[str] = None
    values: Optional[Union[Tuple[str, ...], str]] = None
    note: Optional[str] = None

    KEYS = ("support", "how", "values", "note")

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "ContentMode":
        raw = _expect_keys(where, raw, cls.KEYS)
        support = _opt_enum(f"{where}.support", raw["support"], CONTENT_VALUES)
        how = _opt_text(f"{where}.how", raw["how"])
        if how is not None and support != "supported":
            raise CapabilitySchemaError(f"{where}.how is given but support is {support!r}")
        values = raw["values"]
        if values is not None:
            if support != "supported":
                raise CapabilitySchemaError(f"{where}.values is given but support is {support!r}")
            if values != "any":
                values = _opt_str_list(f"{where}.values", values)
                if not values or not all(_is_language_code(v) for v in values):
                    raise CapabilitySchemaError(f"{where}.values must be ISO 639-1 codes (two lower-case letters, or yue) or 'any'")
        return cls(support=support, how=how, values=values, note=_opt_text(f"{where}.note", raw["note"]))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "support": self.support,
            "how": self.how,
            "values": list(self.values) if isinstance(self.values, tuple) else self.values,
            "note": self.note,
        }


def _named_group(cls_name: str, names: Tuple[str, ...], item: type) -> type:
    """A frozen dataclass with one field per name, each an `item` (the same list for every model)."""

    def from_dict(cls, raw: Any, where: str):  # noqa: ANN001
        raw = _expect_keys(where, raw, names)
        return cls(**{name: item.from_dict(raw[name], f"{where}.{name}") for name in names})

    def to_dict(self) -> Dict[str, Any]:  # noqa: ANN001
        return {name: getattr(self, name).to_dict() for name in names}

    def items(self):  # noqa: ANN001
        return tuple((name, getattr(self, name)) for name in names)

    namespace: Dict[str, Any] = {
        "__annotations__": {name: item for name in names},
        "from_dict": classmethod(from_dict),
        "to_dict": to_dict,
        "items": items,
        "NAMES": names,
        "__doc__": f"One {item.__name__} per name: {', '.join(names)}.",
    }
    return dataclass(frozen=True)(type(cls_name, (), namespace))


Inputs = _named_group("Inputs", INPUT_NAMES, Feature)
Content = _named_group("Content", CONTENT_NAMES, ContentMode)
Controls = _named_group("Controls", CONTROL_NAMES, Feature)


@dataclass(frozen=True)
class Output:
    formats: Tuple[str, ...]
    sample_rates_hz: Optional[Tuple[int, ...]]
    channels: Optional[int]
    max_duration_s: Optional[float]
    #: 0 = any positive length (the code sets no minimum); None = not established.
    min_duration_s: Optional[float]
    #: The length the backend makes when the request names none; None = not established
    #: or the model's own choice (see the note).
    default_duration_s: Optional[float]
    #: For every format not listed in `duration_semantics_by_format`.
    duration_semantics: Optional[str]
    #: format -> semantics (None = not established) where a format differs.
    duration_semantics_by_format: Optional[Mapping[str, Optional[str]]]
    duration_set_s: Optional[Tuple[float, ...]]
    note: Optional[str]

    KEYS = (
        "formats",
        "sample_rates_hz",
        "channels",
        "max_duration_s",
        "min_duration_s",
        "default_duration_s",
        "duration_semantics",
        "duration_semantics_by_format",
        "duration_set_s",
        "note",
    )

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Output":
        raw = _expect_keys(where, raw, cls.KEYS)
        formats = _str_list(f"{where}.formats", raw["formats"], allowed=FORMAT_NAMES, non_empty=True)
        rates = raw["sample_rates_hz"]
        if rates is not None:
            if (
                not isinstance(rates, (list, tuple))
                or not rates
                or not all(isinstance(r, int) and not isinstance(r, bool) and r > 0 for r in rates)
                or len(set(rates)) != len(rates)
            ):
                raise CapabilitySchemaError(
                    f"{where}.sample_rates_hz must be a non-empty list of distinct positive integers or null, got {rates!r}"
                )
            rates = tuple(rates)
        channels = _opt_positive_int(f"{where}.channels", raw["channels"])
        max_s = _opt_positive(f"{where}.max_duration_s", raw["max_duration_s"])
        min_s = _opt_positive(f"{where}.min_duration_s", raw["min_duration_s"], allow_zero=True)
        if max_s is not None and min_s is not None and min_s > max_s:
            raise CapabilitySchemaError(f"{where}.min_duration_s is above max_duration_s")
        default_s = _opt_positive(f"{where}.default_duration_s", raw["default_duration_s"])
        if default_s is not None and ((max_s is not None and default_s > max_s) or (min_s is not None and default_s < min_s)):
            raise CapabilitySchemaError(f"{where}.default_duration_s {default_s:g} is outside [min_duration_s, max_duration_s]")
        semantics = _opt_enum(f"{where}.duration_semantics", raw["duration_semantics"], DURATION_SEMANTICS)
        by_format_raw = raw["duration_semantics_by_format"]
        by_format: Optional[FrozenMap] = None
        if by_format_raw is not None:
            if not isinstance(by_format_raw, Mapping) or not by_format_raw:
                raise CapabilitySchemaError(f"{where}.duration_semantics_by_format must be a non-empty object or null")
            parsed: Dict[str, Optional[str]] = {}
            for fmt, value in by_format_raw.items():
                if fmt not in formats:
                    raise CapabilitySchemaError(f"{where}.duration_semantics_by_format names {fmt!r}, which is not in formats")
                item = _opt_enum(f"{where}.duration_semantics_by_format.{fmt}", value, DURATION_SEMANTICS)
                if item == "fixed_set":
                    raise CapabilitySchemaError(f"{where}.duration_semantics_by_format.{fmt}: fixed_set applies to every format")
                if item == semantics:
                    raise CapabilitySchemaError(
                        f"{where}.duration_semantics_by_format.{fmt} repeats duration_semantics; list only formats that differ"
                    )
                parsed[str(fmt)] = item
            if len(parsed) == len(formats):
                raise CapabilitySchemaError(
                    f"{where}.duration_semantics_by_format lists every format; put the common value in duration_semantics"
                )
            by_format = FrozenMap(parsed)
        duration_set = raw["duration_set_s"]
        if duration_set is not None:
            if not isinstance(duration_set, (list, tuple)) or not duration_set:
                raise CapabilitySchemaError(f"{where}.duration_set_s must be a non-empty list or null")
            duration_set = tuple(_number(f"{where}.duration_set_s", v) for v in duration_set)
            if any(v <= 0 for v in duration_set) or (max_s is not None and max(duration_set) > max_s) or (
                min_s is not None and min(duration_set) < min_s
            ):
                raise CapabilitySchemaError(f"{where}.duration_set_s must be positive and within [min, max]")
        if (semantics == "fixed_set") != (duration_set is not None):
            raise CapabilitySchemaError(f"{where}.duration_set_s is given exactly when duration_semantics is fixed_set")
        return cls(
            formats=formats,
            sample_rates_hz=rates,
            channels=channels,
            max_duration_s=max_s,
            min_duration_s=min_s,
            default_duration_s=default_s,
            duration_semantics=semantics,
            duration_semantics_by_format=by_format,
            duration_set_s=duration_set,
            note=_opt_text(f"{where}.note", raw["note"]),
        )

    def semantics_for(self, fmt: Optional[str]) -> Optional[str]:
        """The duration semantics of a result in `fmt` (None: the model's first format)."""

        key = str(fmt or self.formats[0]).strip().lower()
        if self.duration_semantics_by_format is not None and key in self.duration_semantics_by_format:
            return self.duration_semantics_by_format[key]
        return self.duration_semantics

    def to_dict(self) -> Dict[str, Any]:
        return {
            "formats": list(self.formats),
            "sample_rates_hz": list(self.sample_rates_hz) if self.sample_rates_hz is not None else None,
            "channels": self.channels,
            "max_duration_s": _number_out(self.max_duration_s),
            "min_duration_s": _number_out(self.min_duration_s),
            "default_duration_s": _number_out(self.default_duration_s),
            "duration_semantics": self.duration_semantics,
            "duration_semantics_by_format": (
                dict(self.duration_semantics_by_format) if self.duration_semantics_by_format is not None else None
            ),
            "duration_set_s": [_number_out(v) for v in self.duration_set_s] if self.duration_set_s else None,
            "note": self.note,
        }


@dataclass(frozen=True)
class TextLimit:
    """The longest prompt (or lyrics) the model takes, in `unit`, and what happens above it."""

    max: Optional[int]
    unit: Optional[str]
    overflow: Optional[str]
    note: Optional[str]

    KEYS = ("max", "unit", "overflow", "note")

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "TextLimit":
        raw = _expect_keys(where, raw, cls.KEYS)
        limit = _opt_positive_int(f"{where}.max", raw["max"])
        unit = _opt_enum(f"{where}.unit", raw["unit"], LIMIT_UNITS)
        overflow = _opt_enum(f"{where}.overflow", raw["overflow"], LIMIT_OVERFLOW)
        if (limit is None) != (unit is None):
            raise CapabilitySchemaError(f"{where}: max and unit are given together (a limit needs its unit)")
        return cls(max=limit, unit=unit, overflow=overflow, note=_opt_text(f"{where}.note", raw["note"]))

    def to_dict(self) -> Dict[str, Any]:
        return {"max": self.max, "unit": self.unit, "overflow": self.overflow, "note": self.note}


@dataclass(frozen=True)
class WordsPerSecond:
    """Lyrics sizing guidance: sung words per second of song (`range`), and the density
    above which the song ends before the lyrics do (`max`)."""

    range: Optional[Tuple[float, float]]
    max: Optional[float]
    note: Optional[str]

    KEYS = ("range", "max", "note")

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "WordsPerSecond":
        raw = _expect_keys(where, raw, cls.KEYS)
        rng = _opt_pair(f"{where}.range", raw["range"])
        if rng is not None and rng[0] <= 0:
            raise CapabilitySchemaError(f"{where}.range must be positive")
        top = _opt_positive(f"{where}.max", raw["max"])
        if rng is not None and top is not None and top < rng[1]:
            raise CapabilitySchemaError(f"{where}.max is below the top of its range")
        return cls(range=rng, max=top, note=_opt_text(f"{where}.note", raw["note"]))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "range": [_number_out(v) for v in self.range] if self.range is not None else None,
            "max": _number_out(self.max),
            "note": self.note,
        }


@dataclass(frozen=True)
class Limits:
    prompt: TextLimit
    lyrics: TextLimit
    lyrics_words_per_second: WordsPerSecond

    KEYS = ("prompt", "lyrics", "lyrics_words_per_second")

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Limits":
        raw = _expect_keys(where, raw, cls.KEYS)
        return cls(
            prompt=TextLimit.from_dict(raw["prompt"], f"{where}.prompt"),
            lyrics=TextLimit.from_dict(raw["lyrics"], f"{where}.lyrics"),
            lyrics_words_per_second=WordsPerSecond.from_dict(raw["lyrics_words_per_second"], f"{where}.lyrics_words_per_second"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt.to_dict(),
            "lyrics": self.lyrics.to_dict(),
            "lyrics_words_per_second": self.lyrics_words_per_second.to_dict(),
        }

    def is_empty(self) -> bool:
        return (
            all(t.max is None and t.overflow is None and t.note is None for t in (self.prompt, self.lyrics))
            and self.lyrics_words_per_second.range is None
            and self.lyrics_words_per_second.max is None
        )


@dataclass(frozen=True)
class SeedReproducibility:
    """What the same seed and request reproduce (`scope`, SEED_SCOPES or None), and whether a
    longer request with the same seed starts with the shorter one's audio."""

    scope: Optional[str]
    prefix_across_durations: Optional[bool]
    note: Optional[str]

    KEYS = ("scope", "prefix_across_durations", "note")

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "SeedReproducibility":
        raw = _expect_keys(where, raw, cls.KEYS)
        return cls(
            scope=_opt_enum(f"{where}.scope", raw["scope"], SEED_SCOPES),
            prefix_across_durations=_opt_bool(f"{where}.prefix_across_durations", raw["prefix_across_durations"]),
            note=_opt_text(f"{where}.note", raw["note"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"scope": self.scope, "prefix_across_durations": self.prefix_across_durations, "note": self.note}


@dataclass(frozen=True)
class Runtime:
    location: str
    #: runtime name -> devices its code path runs on (e.g. {"mlx": ["apple-gpu"], "torch": ["cuda", "mps", "cpu"]}).
    runtimes: Optional[Mapping[str, Tuple[str, ...]]]
    #: devices on which a real generation was run and checked (docs/registry record).
    validated_devices: Optional[Tuple[str, ...]]
    download_gb: Optional[float]
    #: label -> peak memory in GB (e.g. {"mlx_resident": 29}); see memory_measured_on.
    memory_gb: Optional[Mapping[str, float]]
    memory_measured_on: Optional[str]
    #: label -> [low, high] seconds of compute per second of audio; see speed_measured_on.
    compute_s_per_audio_s: Optional[Mapping[str, Tuple[float, float]]]
    speed_measured_on: Optional[str]
    seed_reproducibility: SeedReproducibility
    api_key_required: Optional[bool]
    api_key_env: Optional[Tuple[str, ...]]
    note: Optional[str]

    KEYS = (
        "location",
        "runtimes",
        "validated_devices",
        "download_gb",
        "memory_gb",
        "memory_measured_on",
        "compute_s_per_audio_s",
        "speed_measured_on",
        "seed_reproducibility",
        "api_key_required",
        "api_key_env",
        "note",
    )

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Runtime":
        raw = _expect_keys(where, raw, cls.KEYS)
        location = _opt_enum(f"{where}.location", raw["location"], LOCATIONS)
        if location is None:
            raise CapabilitySchemaError(f"{where}.location must be local or remote")
        runtimes_raw = raw["runtimes"]
        runtimes: Optional[FrozenMap] = None
        if runtimes_raw is not None:
            if not isinstance(runtimes_raw, Mapping) or not runtimes_raw:
                raise CapabilitySchemaError(f"{where}.runtimes must be a non-empty object or null")
            parsed_rt: Dict[str, Tuple[str, ...]] = {}
            for name, devices in runtimes_raw.items():
                if name not in RUNTIME_NAMES:
                    raise CapabilitySchemaError(f"{where}.runtimes: {name!r} is not one of {', '.join(RUNTIME_NAMES)}")
                parsed_rt[str(name)] = _str_list(f"{where}.runtimes.{name}", devices, allowed=DEVICE_NAMES, non_empty=True)
            runtimes = FrozenMap(parsed_rt)
        validated = _opt_str_list(f"{where}.validated_devices", raw["validated_devices"], allowed=DEVICE_NAMES)
        if validated is not None:
            if not validated:
                raise CapabilitySchemaError(f"{where}.validated_devices must not be empty (null when none)")
            known = {d for devices in (runtimes or {}).values() for d in devices}
            stray = [d for d in validated if d not in known]
            if stray:
                raise CapabilitySchemaError(f"{where}.validated_devices {', '.join(stray)} is in no runtime's devices")
        memory_raw = raw["memory_gb"]
        memory: Optional[FrozenMap] = None
        if memory_raw is not None:
            if not isinstance(memory_raw, Mapping) or not memory_raw:
                raise CapabilitySchemaError(f"{where}.memory_gb must be a non-empty object or null")
            memory = FrozenMap(
                {str(k): _positive_value(f"{where}.memory_gb.{k}", v) for k, v in memory_raw.items()}
            )
        memory_on = _opt_text(f"{where}.memory_measured_on", raw["memory_measured_on"])
        if (memory is None) != (memory_on is None):
            raise CapabilitySchemaError(f"{where}.memory_gb and memory_measured_on are given together")
        speed_raw = raw["compute_s_per_audio_s"]
        speed: Optional[FrozenMap] = None
        if speed_raw is not None:
            if not isinstance(speed_raw, Mapping) or not speed_raw:
                raise CapabilitySchemaError(f"{where}.compute_s_per_audio_s must be a non-empty object or null")
            parsed_speed: Dict[str, Tuple[float, float]] = {}
            for label, pair in speed_raw.items():
                value = _opt_pair(f"{where}.compute_s_per_audio_s.{label}", pair)
                if value is None or value[0] <= 0:
                    raise CapabilitySchemaError(f"{where}.compute_s_per_audio_s.{label} must be [low, high] > 0")
                parsed_speed[str(label)] = value
            speed = FrozenMap(parsed_speed)
        speed_on = _opt_text(f"{where}.speed_measured_on", raw["speed_measured_on"])
        if (speed is None) != (speed_on is None):
            raise CapabilitySchemaError(f"{where}.compute_s_per_audio_s and speed_measured_on are given together")
        download = _opt_positive(f"{where}.download_gb", raw["download_gb"])
        key_required = _opt_bool(f"{where}.api_key_required", raw["api_key_required"])
        key_env = _opt_str_list(f"{where}.api_key_env", raw["api_key_env"])
        reproducibility = SeedReproducibility.from_dict(raw["seed_reproducibility"], f"{where}.seed_reproducibility")
        if location == "remote":
            local_only = [k for k, v in (("runtimes", runtimes), ("validated_devices", validated), ("download_gb", download),
                                         ("memory_gb", memory)) if v is not None]
            if local_only:
                raise CapabilitySchemaError(f"{where} is remote but gives {', '.join(local_only)}")
            if key_required is None:
                raise CapabilitySchemaError(f"{where}: a remote model states api_key_required")
            if key_required and not key_env:
                raise CapabilitySchemaError(f"{where}: a remote model that needs a key names its api_key_env")
        else:
            if key_env is not None:
                raise CapabilitySchemaError(f"{where}: a local model has no api_key_env")
            if key_required:
                raise CapabilitySchemaError(f"{where}: a local model needs no API key (api_key_required false or null)")
        return cls(
            location=location,
            runtimes=runtimes,
            validated_devices=validated,
            download_gb=download,
            memory_gb=memory,
            memory_measured_on=memory_on,
            compute_s_per_audio_s=speed,
            speed_measured_on=speed_on,
            seed_reproducibility=reproducibility,
            api_key_required=key_required,
            api_key_env=key_env,
            note=_opt_text(f"{where}.note", raw["note"]),
        )

    @property
    def devices(self) -> Optional[Tuple[str, ...]]:
        if self.runtimes is None:
            return None
        out: List[str] = []
        for devices in self.runtimes.values():
            out.extend(d for d in devices if d not in out)
        return tuple(out)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "location": self.location,
            "runtimes": {k: list(v) for k, v in self.runtimes.items()} if self.runtimes is not None else None,
            "validated_devices": list(self.validated_devices) if self.validated_devices is not None else None,
            "download_gb": _number_out(self.download_gb),
            "memory_gb": {k: _number_out(v) for k, v in self.memory_gb.items()} if self.memory_gb is not None else None,
            "memory_measured_on": self.memory_measured_on,
            "compute_s_per_audio_s": (
                {k: [_number_out(v[0]), _number_out(v[1])] for k, v in self.compute_s_per_audio_s.items()}
                if self.compute_s_per_audio_s is not None
                else None
            ),
            "speed_measured_on": self.speed_measured_on,
            "seed_reproducibility": self.seed_reproducibility.to_dict(),
            "api_key_required": self.api_key_required,
            "api_key_env": list(self.api_key_env) if self.api_key_env is not None else None,
            "note": self.note,
        }


def _positive_value(where: str, value: Any) -> float:
    out = _opt_positive(where, value)
    if out is None:
        raise CapabilitySchemaError(f"{where} must be a number greater than zero, got null")
    return out


@dataclass(frozen=True)
class LicenceComponent:
    """A part of the model with its own terms (code, a bundled text encoder ...)."""

    part: str
    name: str
    url: Optional[str]

    KEYS = ("part", "name", "url")

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "LicenceComponent":
        raw = _expect_keys(where, raw, cls.KEYS)
        part, name = _opt_text(f"{where}.part", raw["part"]), _opt_text(f"{where}.name", raw["name"])
        if part is None or name is None:
            raise CapabilitySchemaError(f"{where}: part and name are required")
        url = _opt_text(f"{where}.url", raw["url"])
        if url is not None and not url.startswith("https://"):
            raise CapabilitySchemaError(f"{where}.url must be an https URL, got {url!r}")
        return cls(part=part, name=name, url=url)

    def to_dict(self) -> Dict[str, Any]:
        return {"part": self.part, "name": self.name, "url": self.url}


@dataclass(frozen=True)
class Licence:
    """The terms that govern using the model (its weights, or the service), the commercial
    answer (COMMERCIAL_USE_VALUES or None), the conditions as text, and other parts with
    their own terms."""

    name: Optional[str]
    url: Optional[str]
    commercial_use: Optional[str]
    conditions: Tuple[str, ...]
    components: Optional[Tuple[LicenceComponent, ...]]

    KEYS = ("name", "url", "commercial_use", "conditions", "components")

    @property
    def commercial_allowed(self) -> Optional[bool]:
        """The 0.1.18 boolean, the restrictive projection of `commercial_use`: True only for
        "allowed"; False for "not_allowed" AND "conditional" (not unconditionally allowed);
        None only when `commercial_use` is not established. The nuance is in
        `commercial_use` and `conditions`."""

        if self.commercial_use is None:
            return None
        return self.commercial_use == "allowed"

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Licence":
        raw = _expect_keys(where, raw, cls.KEYS)
        name = _opt_text(f"{where}.name", raw["name"])
        url = _opt_text(f"{where}.url", raw["url"])
        if url is not None and not url.startswith("https://"):
            raise CapabilitySchemaError(f"{where}.url must be an https URL, got {url!r}")
        commercial = _opt_enum(f"{where}.commercial_use", raw["commercial_use"], COMMERCIAL_USE_VALUES)
        conditions = _str_list(f"{where}.conditions", raw["conditions"])
        components_raw = raw["components"]
        components = None
        if components_raw is not None:
            if not isinstance(components_raw, (list, tuple)) or not components_raw:
                raise CapabilitySchemaError(f"{where}.components must be a non-empty list or null")
            components = tuple(
                LicenceComponent.from_dict(item, f"{where}.components[{i}]") for i, item in enumerate(components_raw)
            )
        if name is None and (commercial is not None or conditions or components):
            raise CapabilitySchemaError(f"{where}: commercial_use, conditions and components need a licence name")
        if commercial == "conditional" and not conditions:
            raise CapabilitySchemaError(f"{where}: commercial_use is conditional but no condition is listed")
        return cls(name=name, url=url, commercial_use=commercial, conditions=conditions, components=components)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "url": self.url,
            "commercial_use": self.commercial_use,
            "conditions": list(self.conditions),
            "components": [c.to_dict() for c in self.components] if self.components is not None else None,
        }


@dataclass(frozen=True)
class Evidence:
    """Per group, what its values rest on (one or more of EVIDENCE_VALUES)."""

    tasks: Tuple[str, ...]
    inputs: Tuple[str, ...]
    content: Tuple[str, ...]
    output: Tuple[str, ...]
    controls: Tuple[str, ...]
    limits: Tuple[str, ...]
    runtime: Tuple[str, ...]
    licence: Tuple[str, ...]

    @classmethod
    def from_dict(cls, raw: Any, where: str) -> "Evidence":
        raw = _expect_keys(where, raw, EVIDENCE_GROUPS)
        out: Dict[str, Tuple[str, ...]] = {}
        for group in EVIDENCE_GROUPS:
            value = raw[group]
            items = _str_list(f"{where}.{group}", value)
            if not items or any(item not in EVIDENCE_VALUES for item in items):
                raise CapabilitySchemaError(
                    f"{where}.{group} must name one or more of {', '.join(EVIDENCE_VALUES)}, got {value!r}"
                )
            if "not_established" in items and len(items) > 1:
                raise CapabilitySchemaError(f"{where}.{group}: not_established cannot be combined")
            out[group] = tuple(items)
        return cls(**out)

    def to_dict(self) -> Dict[str, Any]:
        return {group: list(getattr(self, group)) for group in EVIDENCE_GROUPS}


TOP_KEYS = (
    "schema_version",
    "tasks",
    "inputs",
    "content",
    "output",
    "controls",
    "limits",
    "runtime",
    "licence",
    "evidence",
)


def _check_block(caps: "MusicModelCapabilities", where: str) -> None:
    """Cross-group consistency and honest evidence (raises CapabilitySchemaError)."""

    inputs, content, controls, output = caps.inputs, caps.content, caps.controls, caps.output
    if inputs.lyrics.support == "unsupported" and content.vocals.how == "lyrics":
        raise CapabilitySchemaError(f"{where}: content.vocals.how is 'lyrics' but inputs.lyrics is unsupported")
    if content.vocals.support == "unsupported":
        for name in ("lyrics", "vocal_language"):
            if getattr(inputs, name).supported:
                raise CapabilitySchemaError(f"{where}: inputs.{name} is supported but content.vocals is unsupported")
    if content.instrumental.support == "unsupported" and controls.instrumental_switch.supported:
        raise CapabilitySchemaError(f"{where}: controls.instrumental_switch is supported but content.instrumental is unsupported")
    values = inputs.vocal_language.values
    if isinstance(values, tuple) and not all(_is_language_code(v) for v in values):
        raise CapabilitySchemaError(f"{where}.inputs.vocal_language.values must be ISO 639-1 codes (two lower-case letters, or yue)")
    if content.instrumental.values is not None:
        raise CapabilitySchemaError(f"{where}.content.instrumental.values: only vocals carry languages")
    for group_name, group in (("inputs", inputs), ("controls", controls)):
        if any(f.model_supports is not None for _, f in group.items()) and "documented" not in getattr(caps.evidence, group_name):
            raise CapabilitySchemaError(f"{where}.evidence.{group_name} must include documented: a cell states model_supports")
    for task, needed in (("lyrics_to_music", "lyrics"), ("video_to_audio", "video"), ("video_text_to_audio", "video"),
                         ("audio_to_audio", "source_audio"), ("continuation", "source_audio"), ("inpainting", "source_audio")):
        if task in caps.tasks and getattr(inputs, needed).support == "unsupported":
            raise CapabilitySchemaError(f"{where}: task {task} needs inputs.{needed}, which is unsupported")
    for group_name, group in (("inputs", inputs), ("controls", controls)):
        for name, feature in group.items():
            for other in (feature.requires or ()) + (feature.excludes or ()):
                if other == name:
                    raise CapabilitySchemaError(f"{where}.{group_name}.{name} names itself in requires/excludes")
    # Evidence: "measured" needs a measurement in the group; "not_established" needs an
    # empty group; an empty group cannot claim anything else.
    ev = caps.evidence
    measured_in = {
        "inputs": any(f.adherence is not None for _, f in inputs.items()),
        "controls": any(f.adherence is not None for _, f in controls.items()),
        "runtime": bool(caps.runtime.memory_measured_on or caps.runtime.speed_measured_on or caps.runtime.validated_devices),
        "limits": caps.limits.lyrics_words_per_second.range is not None,
    }
    for group in EVIDENCE_GROUPS:
        words = getattr(ev, group)
        if "measured" in words and not measured_in.get(group, False):
            slot = {
                "inputs": "an adherence record on one of its inputs",
                "controls": "an adherence record on one of its controls",
                "runtime": "memory_measured_on, speed_measured_on or validated_devices",
                "limits": "a measured lyrics_words_per_second range",
            }.get(group)
            raise CapabilitySchemaError(
                f"{where}.evidence.{group} says measured, but the group carries no measurement"
                + (f" ({slot})" if slot else f" (the {group} group has no measurement slot)")
            )
    empty = {
        "tasks": False,
        "output": False,
        "inputs": all(f.support is None for _, f in inputs.items()),
        "controls": all(f.support is None for _, f in controls.items()),
        "content": all(m.support is None for _, m in content.items()),
        "limits": caps.limits.is_empty(),
        "runtime": caps.runtime.runtimes is None
        and caps.runtime.validated_devices is None
        and caps.runtime.download_gb is None
        and caps.runtime.memory_gb is None
        and caps.runtime.compute_s_per_audio_s is None
        and caps.runtime.seed_reproducibility.scope is None
        and caps.runtime.api_key_required is None,
        "licence": caps.licence.name is None,
    }
    for group in EVIDENCE_GROUPS:
        words = getattr(ev, group)
        if words == ("not_established",) and not empty[group]:
            raise CapabilitySchemaError(f"{where}.evidence.{group} is not_established but the group has values")
        if words != ("not_established",) and empty[group]:
            raise CapabilitySchemaError(f"{where}.evidence.{group} is {'+'.join(words)} but every value of the group is null")
    if "documented" in ev.licence and caps.licence.url is None:
        raise CapabilitySchemaError(f"{where}.evidence.licence is documented but licence.url is null (name the document)")


@dataclass(frozen=True)
class MusicModelCapabilities:
    """The typed capability description of one model (see the module docstring)."""

    tasks: Tuple[str, ...]
    inputs: Any  # Inputs
    content: Any  # Content
    output: Output
    controls: Any  # Controls
    limits: Limits
    runtime: Runtime
    licence: Licence
    evidence: Evidence
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, raw: Any, *, where: str = "capabilities") -> "MusicModelCapabilities":
        raw = _expect_keys(where, raw, TOP_KEYS)
        if isinstance(raw["schema_version"], bool) or raw["schema_version"] != SCHEMA_VERSION:
            raise CapabilitySchemaError(
                f"{where}.schema_version {raw['schema_version']!r} is not supported (this package reads {SCHEMA_VERSION})"
            )
        caps = cls(
            schema_version=SCHEMA_VERSION,
            tasks=_str_list(f"{where}.tasks", raw["tasks"], allowed=TASK_NAMES, non_empty=True),
            inputs=Inputs.from_dict(raw["inputs"], f"{where}.inputs"),
            content=Content.from_dict(raw["content"], f"{where}.content"),
            output=Output.from_dict(raw["output"], f"{where}.output"),
            controls=Controls.from_dict(raw["controls"], f"{where}.controls"),
            limits=Limits.from_dict(raw["limits"], f"{where}.limits"),
            runtime=Runtime.from_dict(raw["runtime"], f"{where}.runtime"),
            licence=Licence.from_dict(raw["licence"], f"{where}.licence"),
            evidence=Evidence.from_dict(raw["evidence"], f"{where}.evidence"),
        )
        _check_block(caps, where)
        return caps

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tasks": list(self.tasks),
            "inputs": self.inputs.to_dict(),
            "content": self.content.to_dict(),
            "output": self.output.to_dict(),
            "controls": self.controls.to_dict(),
            "limits": self.limits.to_dict(),
            "runtime": self.runtime.to_dict(),
            "licence": self.licence.to_dict(),
            "evidence": self.evidence.to_dict(),
        }

    # ------------------------------------------------------------------ legacy view

    def legacy_fields(self) -> Dict[str, Any]:
        """The registry's older flat keys, derived from this block (one source of truth).
        A value the block does not establish stays None (never False)."""

        inputs, controls, output = self.inputs, self.controls, self.output
        modalities: List[str] = []
        if inputs.prompt.supported:
            modalities.append("text")
        if inputs.lyrics.supported:
            modalities.append("lyrics")
        if controls.style_tags.support == "native":
            modalities.append("tags")
        if inputs.composition_plan.supported:
            modalities.append("composition_plan")
        if inputs.video.supported:
            modalities.append("video")
        rates = output.sample_rates_hz
        out: Dict[str, Any] = {
            "tasks": list(self.tasks),
            "input_modalities": modalities,
            "output_formats": list(output.formats),
            "supports_lyrics": inputs.lyrics.supported,
            "supports_negative_prompt": inputs.negative_prompt.supported,
            "supports_guidance_scale": controls.guidance_scale.supported,
            "supports_reference_audio": inputs.reference_audio.supported,
            "supports_video": inputs.video.supported,
            "supports_vocals": None if self.content.vocals.support is None else self.content.vocals.support == "supported",
            "supports_instrumental": (
                None if self.content.instrumental.support is None else self.content.instrumental.support == "supported"
            ),
            "max_duration_s": _number_out(output.max_duration_s),
            "sample_rate_hz": rates[0] if rates is not None and len(rates) == 1 else None,
            "license": self.licence.name,
            "license_url": self.licence.url,
            "commercial_allowed": self.licence.commercial_allowed,
            "license_conditions": list(self.licence.conditions),
            "local": self.runtime.location == "local",
            "remote": self.runtime.location == "remote",
        }
        return out

    # ------------------------------------------------------------------ queries

    def feature(self, name: str) -> Union[Feature, ContentMode]:
        for group in (self.inputs, self.controls, self.content):
            if name in group.NAMES:
                return getattr(group, name)
        raise KeyError(f"unknown capability {name!r}; known: {', '.join(capability_names())}")

    def has(self, name: str) -> Optional[bool]:
        """True/False when established, None when not (inputs, controls, content modes)."""

        item = self.feature(name)
        if isinstance(item, ContentMode):
            return None if item.support is None else item.support == "supported"
        return item.supported

    def sings_language(self, language: str) -> Optional[bool]:
        """True when the model is established to sing `language` (ISO 639-1 code or name):
        content.vocals.values lists it or says "any". False when it sings nothing. None
        when not established (a language a list does not name is not established either)."""

        vocals = self.content.vocals
        if vocals.support == "unsupported":
            return False
        if vocals.values == "any":
            return True
        if not isinstance(vocals.values, tuple):
            return None
        code = language_code(language)
        if code in vocals.values:
            return True
        # Listed languages are the established ones; others are not established.
        return None

    def fits_memory_gb(self, limit_gb: float) -> Optional[bool]:
        """True when a measured mode needs at most `limit_gb` (a remote model needs no local
        memory), False when every measured mode needs more, None when not measured."""

        if self.runtime.location == "remote":
            return True
        memory = self.runtime.memory_gb
        if memory is None:
            return None
        return min(memory.values()) <= float(limit_gb)


def capability_names() -> Tuple[str, ...]:
    return (*INPUT_NAMES, *CONTENT_NAMES, *CONTROL_NAMES)


def language_code(language: object) -> Optional[str]:
    """ISO 639-1 code for a language code or English name ("fr", "fr-FR", "French",
    "Mandarin" -> "fr", "fr", "fr", "zh"; "Cantonese" -> "yue"); None when not recognised."""

    from .prompt_planner import _LANGUAGE_NAMES, minimax_music3_language_name

    try:
        name = minimax_music3_language_name(language)
    except ValueError:
        return None
    by_name = {v: k for k, v in _LANGUAGE_NAMES.items()}
    return by_name.get(name)


# --------------------------------------------------------------------------- one request


#: Request values per control: (request key, control name), in the order the manager checks them.
CONTROL_REQUEST_KEYS: Tuple[Tuple[str, str], ...] = (
    ("seed", "seed"),
    ("num_inference_steps", "inference_steps"),
    ("guidance_scale", "guidance_scale"),
    ("bpm", "tempo"),
    ("keyscale", "key"),
    ("timesignature", "time_signature"),
    ("positive_styles", "style_tags"),
    ("allow_early_end", "early_end"),
    ("fade_out_s", "fade"),
)
#: Request key -> input name for the inputs a request carries.
INPUT_REQUEST_KEYS: Tuple[Tuple[str, str], ...] = (
    ("lyrics", "lyrics"),
    ("negative_prompt", "negative_prompt"),
    ("composition_plan", "composition_plan"),
    ("reference_audio", "reference_audio"),
    ("source_audio", "source_audio"),
    ("video", "video"),
    ("vocal_language", "vocal_language"),
)
#: The request keys `decide_request` reads (AudioGenerationRequest fields and `extra` keys).
#: Feature name -> the request key that uses it (for a refusal about a feature relation).
_REQUEST_KEY_OF_FEATURE: Dict[str, str] = {name: key for key, name in (*INPUT_REQUEST_KEYS, *CONTROL_REQUEST_KEYS)}
REQUEST_KEYS: Tuple[str, ...] = (
    "task",
    "prompt",
    *(k for k, _ in INPUT_REQUEST_KEYS),
    "instrumental",
    "auto_lyrics",
    "negative_styles",
    "format",
    "sample_rate",
    "duration_s",
    "composition_mode",
    *(k for k, _ in CONTROL_REQUEST_KEYS),
)

#: Below this measured rate a "prompt" control is a hint: a note says so before generation.
LOW_ADHERENCE_RATE = 0.5


def given(value: Any) -> bool:
    """A request value counts as given: not None/False/empty text/empty collection."""

    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _num_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _flag(value: Any) -> Optional[bool]:
    """A request switch as the manager reads it: True/False, 1/0, yes/no, on/off; else None (invalid)."""

    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off", "none", ""}:
            return False
    return None


class Refusal(str):
    """One refusal message (a `str`) that also names the request field it is about
    (`field`: `task`, `lyrics`, `duration_s`, ...; None when no single field is)."""

    field: Optional[str]

    def __new__(cls, message: str, field: Optional[str] = None) -> "Refusal":
        out = super().__new__(cls, message)
        out.field = field
        return out


@dataclass(frozen=True)
class RequestDecision:
    """What MusicManager does with one request on one model.

    verdict: "refuse" (raised before generation: `refusals[0]` is the manager's message, a
    `Refusal` naming the request field; `refusal_error()` is the error to raise),
    "unknown" (passed to the backend, but its effect is not established: `unknowns`),
    or "accept" (every feature the request uses is established to be honoured).
    notes: (code, message) pairs the manager emits as warnings (a loosely followed control).
    """

    verdict: str
    refusals: Tuple[Refusal, ...]
    unknowns: Tuple[str, ...]
    notes: Tuple[Tuple[str, str], ...]

    @property
    def refused(self) -> bool:
        return self.verdict == "refuse"

    def refusal_error(self) -> MusicRequestError:
        """The refusal as the error MusicManager raises: the first message, with the refusal
        contract hosts read (`request_refused`, `named_by = "request"`, `named_by_source` =
        the request field the refusal is about)."""

        if not self.refused:
            raise ValueError("refusal_error() on a decision that refuses nothing.")
        first = self.refusals[0]
        return MusicRequestError(str(first), named_by_source=getattr(first, "field", None))


def request_features(request: Any) -> Dict[str, Any]:
    """The `decide_request` mapping of an AudioGenerationRequest-like object: its fields
    plus its `extra` keys (extra values do not override a field)."""

    out: Dict[str, Any] = {}
    for key in REQUEST_KEYS:
        if hasattr(request, key):
            out[key] = getattr(request, key)
    for key, value in dict(getattr(request, "extra", None) or {}).items():
        out.setdefault(str(key), value)
    return out


def request_parameter_schema(
    blocks: Iterable["MusicModelCapabilities"], *, formats: Sequence[str] = ()
) -> Dict[str, Any]:
    """A JSON Schema of the `generate_audio` keyword arguments the models described by
    `blocks` take, as one object: a property appears when at least one block supports the
    input or control behind it, with the widest range, the union of listed values and the
    registry's note as its description. Always present: `prompt`, the length (`duration_s`,
    its alias `seconds`), `format` (when `formats` is given) and the planner flags
    (`planning`, `enhance_prompt`, `structure_prompt`, `auto_lyrics`, `text_planner_mode`),
    which `MusicManager` reads for every model. A field the selected model has no channel
    for is refused by name at generation; this schema is what a host can show before it.
    """

    blocks = list(blocks)
    props: Dict[str, Dict[str, Any]] = {"prompt": {"type": "string"}}

    def _cells(group: str, name: str) -> List[Feature]:
        return [getattr(getattr(block, group), name) for block in blocks]

    def _merge(cells: Sequence[Feature], schema: Dict[str, Any], *, exact_values: bool = True) -> Optional[Dict[str, Any]]:
        live = [cell for cell in cells if cell.supported]
        if not live:
            return None
        out = dict(schema)
        ranges = [cell.range for cell in live if cell.range is not None]
        if ranges and out.get("type") in ("integer", "number", ["integer", "null"], ["number", "null"]):
            out["minimum"], out["maximum"] = min(r[0] for r in ranges), max(r[1] for r in ranges)
            if "integer" in (out["type"] if isinstance(out["type"], list) else [out["type"]]):
                out["minimum"], out["maximum"] = int(out["minimum"]), int(out["maximum"])
        values: List[str] = []
        for cell in live:
            if isinstance(cell.values, tuple):
                values.extend(v for v in cell.values if v not in values)
        notes = [cell.note for cell in live if cell.note]
        if notes:
            out["description"] = notes[0]
        if values and all(isinstance(cell.values, tuple) for cell in live):
            if exact_values:
                out["enum"] = values
            else:
                # Listed values a backend also reads in other spellings ("4/4" for "4"):
                # named, not enforced.
                out["description"] = (out.get("description", "") + f" Known values: {', '.join(values)}.").strip()
        return out

    # Inputs a request carries (audio and video inputs are not reachable through text requests).
    for key, name, schema in (
        ("lyrics", "lyrics", {"type": ["string", "null"]}),
        ("vocal_language", "vocal_language", {"type": ["string", "null"]}),
        ("negative_prompt", "negative_prompt", {"type": ["string", "null"]}),
        ("composition_plan", "composition_plan", {"type": ["object", "null"], "additionalProperties": True}),
    ):
        # A language is also taken as an English name ("French"): the codes are named, not enforced.
        merged = _merge(_cells("inputs", name), schema, exact_values=key != "vocal_language")
        if merged is not None:
            props[key] = merged
    switches = [block.controls.instrumental_switch for block in blocks]
    if any(cell.supported and cell.support != "inherent" for cell in switches):
        props["instrumental"] = {"type": "boolean"}
    for key, name, schema in (
        ("positive_styles", "style_tags", {"type": ["array", "string", "null"], "items": {"type": "string"}}),
        ("negative_styles", "negative_styles", {"type": ["array", "string", "null"], "items": {"type": "string"}}),
        ("bpm", "tempo", {"type": ["integer", "null"]}),
        ("keyscale", "key", {"type": ["string", "null"]}),
        ("timesignature", "time_signature", {"type": ["string", "null"]}),
        ("num_inference_steps", "inference_steps", {"type": ["integer", "null"], "minimum": 1}),
        ("guidance_scale", "guidance_scale", {"type": ["number", "null"]}),
        ("allow_early_end", "early_end", {"type": "boolean"}),
        ("fade_out_s", "fade", {"type": ["number", "null"], "minimum": 0}),
    ):
        merged = _merge(_cells("controls", name), schema, exact_values=key != "timesignature")
        if merged is not None:
            props[key] = merged

    length: Dict[str, Any] = {"type": ["number", "null"], "exclusiveMinimum": 0}
    sets = [block.output.duration_set_s for block in blocks if block.output.duration_set_s]
    if blocks and len(sets) == len(blocks):
        length["enum"] = sorted({v for values in sets for v in values})
    else:
        maxima = [block.output.max_duration_s for block in blocks if block.output.max_duration_s is not None]
        minima = [block.output.min_duration_s for block in blocks if block.output.min_duration_s]
        if maxima:
            length["maximum"] = max(maxima)
        if minima and len(minima) == len(blocks):
            length["minimum"] = min(minima)
    defaults = {block.output.default_duration_s for block in blocks if block.output.default_duration_s is not None}
    if len(defaults) == 1:
        length["default"] = next(iter(defaults))
    props["duration_s"] = length
    props["seconds"] = {**length, "description": "Alias of duration_s."}
    seed = _merge(_cells("controls", "seed"), {"type": ["integer", "null"]})
    if seed is not None:
        props["seed"] = seed
    if formats:
        props["format"] = {"type": "string", "enum": list(formats)}
    props.update(
        planning={"type": "boolean"},
        enhance_prompt={"type": "boolean"},
        structure_prompt={"type": "boolean"},
        auto_lyrics={"type": "boolean"},
        text_planner_mode={"type": "string"},
    )
    return {"type": "object", "additionalProperties": True, "properties": props, "required": ["prompt"]}


def decide_request(
    caps: MusicModelCapabilities,
    request: Mapping[str, Any],
    *,
    planned: bool = False,
    own_notes: Iterable[str] = (),
    model_id: Optional[str] = None,
) -> RequestDecision:
    """Accept / refuse / unknown for one request on the model `caps` describes.

    `request`: request keys (REQUEST_KEYS; `request_features(req)` builds it from an
    AudioGenerationRequest). `planned`: a planning step ran (style tags it wrote into the
    prompt are carried; negative styles are an input of that step). `own_notes`: note
    codes the backend emits itself (not repeated). `model_id`: named in the messages.

    The rules, in the order MusicManager applies them: the task; an instrumental request
    (content and switch); every input the request uses (unsupported: refused; not
    established: unknown; a `requires`/`excludes` relation broken: refused); the format;
    the sample rate; the duration (positive, within [min, max]; a limit not established:
    unknown); every control value (out of range or unsupported: refused); negative styles
    (only through planning). A value that is not established is never refused.
    """

    model = str(model_id) if model_id else "This model"
    refusals: List[Refusal] = []
    unknowns: List[str] = []
    notes: List[Tuple[str, str]] = []
    req = dict(request)

    def refuse(message: str, field: Optional[str]) -> None:
        """`field`: the request field the refusal is about (None: no single field)."""

        refusals.append(Refusal(message, field))

    def unknown(what: str) -> None:
        if what not in unknowns:
            unknowns.append(what)

    from .backends._request_checks import is_instrumental_marker as is_instrumental_lyrics
    from .prompt_planner import is_auto_lyrics_value

    # Task.
    task = str(req.get("task") or "").strip()
    if task and task not in caps.tasks:
        if not (task == "lyrics_to_music" and "text_to_music" in caps.tasks and caps.inputs.lyrics.support == "native"):
            refuse(f"{model} does not do the task {task!r}; its tasks: {', '.join(caps.tasks)}.", "task")
    elif not task and "text_to_music" not in caps.tasks and len(caps.tasks) > 1:
        refuse(f"This model does several tasks ({', '.join(caps.tasks)}); name one with task=.", "task")

    lyrics = req.get("lyrics")
    auto_lyrics = _flag(req.get("auto_lyrics")) or is_auto_lyrics_value(lyrics)
    real_lyrics = given(lyrics) and not is_instrumental_lyrics(lyrics) and not is_auto_lyrics_value(lyrics)

    # What planning would fold away unsung.
    if (auto_lyrics or real_lyrics) and caps.inputs.lyrics.support == "unsupported":
        what = "generated lyrics (auto_lyrics)" if auto_lyrics else "lyrics"
        refuse(f"{model} has no lyrics input: {what} would not be sung. Remove them, or choose a model that "
               "sings lyrics (abstractmusic models --needs lyrics).", "auto_lyrics" if auto_lyrics else "lyrics")

    # Instrumental.
    instrumental = _flag(req.get("instrumental"))
    if instrumental is None:
        refuse(f"instrumental must be true or false (yes/no, on/off, 1/0); got {req.get('instrumental')!r}.", "instrumental")
        instrumental = False
    used: Dict[str, bool] = {}
    if instrumental:
        used["instrumental_switch"] = True
        if caps.content.instrumental.support == "unsupported":
            refuse(f"{model} cannot make an instrumental piece.", "instrumental")
        elif caps.content.instrumental.support is None:
            unknown("instrumental")
        switch = caps.controls.instrumental_switch
        if switch.support == "unsupported":
            refuse(f"{model} has no instrumental switch: instrumental=True would not reach the model. Remove it"
                   + (" (this model has no lyrics input, so it sings none)."
                      if caps.inputs.lyrics.support == "unsupported" else "."), "instrumental")
        elif switch.support is None:
            unknown("instrumental_switch")
        elif isinstance(switch.values, tuple) and "true" not in switch.values:
            refuse(f"{model} cannot honour instrumental=True.", "instrumental")

    # Inputs.
    for key, name in INPUT_REQUEST_KEYS:
        value = req.get(key)
        if key == "composition_plan":
            present = value is not None
        elif key == "lyrics":
            present = real_lyrics
        else:
            present = given(value)
        if not present:
            continue
        used[name] = True
        feature = getattr(caps.inputs, name)
        if feature.support == "unsupported":
            if name == "lyrics":
                continue  # refused above, with the planning message
            refuse({
                "negative_prompt": f"{model} does not support negative_prompt: describe what you want in the prompt instead.",
                "composition_plan": f"{model} takes no composition plan: composition_plan would be ignored. Remove it "
                                    "(its sections and styles can go into the prompt and lyrics).",
                "reference_audio": f"{model} takes no reference audio input: reference_audio would be ignored. Remove it.",
                "source_audio": f"{model} takes no source audio input: source_audio would be ignored. Remove it.",
                "video": f"{model} takes no video input: video would be ignored. Remove it.",
                "vocal_language": f"{model} has no vocal-language input: vocal_language={value!r} would be ignored. "
                                  "Remove it, or choose a model that takes one (abstractmusic models --needs vocal_language).",
            }[name], key)
        elif feature.support is None:
            unknown(name)
        elif name == "vocal_language":
            code = language_code(value)
            if isinstance(feature.values, tuple) and code not in feature.values:
                refuse(f"{model} takes vocal_language in {', '.join(feature.values)}; got {value!r}.", key)
            elif code is None and feature.values == "any":
                refuse(f"{model}: vocal_language={value!r} is not a language code or language name.", key)
            elif caps.sings_language(str(value)) is not True:
                unknown(f"vocal_language {value!r}")
    if given(req.get("prompt")):
        used["prompt"] = True
        if caps.inputs.prompt.support == "unsupported":
            refuse(f"{model} takes no prompt: the prompt would be ignored. Remove it.", "prompt")
    if str(req.get("composition_mode") or "").strip().lower() in {"plan", "composition", "composition_plan"}:
        used.setdefault("composition_plan", True)

    # Output.
    output = caps.output
    fmt = str(req.get("format") or output.formats[0]).strip().lower()
    if fmt not in {f.lower() for f in output.formats}:
        refuse(f"{model} writes {', '.join(output.formats)}; format={req.get('format')!r} is not one of them.", "format")
    rate = req.get("sample_rate")
    if rate is not None:
        if output.sample_rates_hz is None:
            unknown("sample_rate")
        elif not _is_number(rate) or int(float(rate)) not in output.sample_rates_hz:
            refuse(f"{model} produces {', '.join(str(r) for r in output.sample_rates_hz)} Hz; "
                   f"sample_rate={rate!r} is not one of them (resample downstream).", "sample_rate")
    duration = req.get("duration_s")
    if duration is not None:
        if not _is_number(duration):
            refuse(f"duration_s must be a number of seconds; got {duration!r}.", "duration_s")
        else:
            seconds = float(duration)
            if not seconds > 0 or seconds == float("inf"):
                refuse(f"duration_s must be a positive number of seconds; got {duration!r}.", "duration_s")
            elif output.max_duration_s is not None and seconds > output.max_duration_s:
                refuse(f"{model} makes at most {output.max_duration_s:g} s; requested {seconds:g} s.", "duration_s")
            elif output.min_duration_s is not None and seconds < output.min_duration_s:
                refuse(f"{model} makes at least {output.min_duration_s:g} s; requested {seconds:g} s.", "duration_s")
            elif output.duration_set_s is not None and seconds not in output.duration_set_s:
                refuse(f"{model} makes {', '.join(f'{v:g}' for v in output.duration_set_s)} s; requested {seconds:g} s.", "duration_s")
            elif output.max_duration_s is None or output.min_duration_s is None:
                unknown("duration_s")

    # Controls.
    own = {str(code) for code in own_notes}
    for key, name in CONTROL_REQUEST_KEYS:
        value = req.get(key)
        if not given(value):
            continue
        if name == "fade" and _is_number(value) and float(value) == 0.0:
            continue  # fade_out_s=0 asks for no fade: nothing to honour
        feature = getattr(caps.controls, name)
        if feature.support == "unsupported":
            if name == "style_tags" and planned:
                continue  # the planning step wrote the styles into the prompt
            refuse(f"{model} has no {name.replace('_', ' ')} control: {key}={value!r} would be ignored. Remove it, "
                   f"or choose a model that has one (abstractmusic models --needs {name}).", key)
            continue
        used[name] = True
        if feature.support is None:
            unknown(name)
            continue
        if feature.range is not None and _is_number(value):
            low, high = feature.range
            if not low <= float(value) <= high:
                refuse(f"{model}: {key} must be between {_num_text(low)} and {_num_text(high)}; got {value!r}.", key)
        adherence = feature.primary_adherence
        code = f"{name}_request_is_a_hint"
        if (
            feature.support == "prompt"
            and adherence is not None
            and adherence.metric == "share_of_clips"
            and adherence.rate < LOW_ADHERENCE_RATE
            and code not in own
        ):
            notes.append((code, f"{model} treats a {name.replace('_', ' ')} request as a hint: in measurements it was "
                                f"followed on {adherence.rate:.0%} of {adherence.n} clips. If it matters, generate several "
                                "seeds and keep the one that fits."))

    # Negative styles: an input of the planning step.
    if given(req.get("negative_styles")):
        feature = caps.controls.negative_styles
        if not planned:
            refuse(f"{model}: negative_styles are an input of the planning step (planning=True); no model takes them "
                   "directly. Use planning, or negative_prompt where the model has one.", "negative_styles")
        elif feature.support == "unsupported":
            refuse(f"{model} cannot honour negative_styles: the planner writes them only into a composition plan, and "
                   "this model takes none. Remove them, or use negative_prompt where the model has one.", "negative_styles")
        elif feature.support is None:
            unknown("negative_styles")
        else:
            used["negative_styles"] = True

    # Relations between the features the request uses.
    for group in (caps.inputs, caps.controls):
        for name, feature in group.items():
            if not used.get(name) or not feature.supported:
                continue
            if feature.requires and not any(used.get(other) for other in feature.requires):
                refuse(f"{model}: {name} is honoured only together with {' or '.join(feature.requires)}"
                       + (f" ({feature.note})" if feature.note else "") + ".", _REQUEST_KEY_OF_FEATURE.get(name))
            clash = [other for other in (feature.excludes or ()) if used.get(other)]
            if clash:
                refuse(f"{model}: {name} cannot be combined with {', '.join(clash)}"
                       + (f" ({feature.note})" if feature.note else "") + ".", _REQUEST_KEY_OF_FEATURE.get(name))

    verdict = "refuse" if refusals else ("unknown" if unknowns else "accept")
    return RequestDecision(verdict=verdict, refusals=tuple(refusals), unknowns=tuple(unknowns), notes=tuple(notes))


# --------------------------------------------------------------------------- query

#: A representative request value per capability, used when a query needs a capability
#: without naming a value (`needs=("tempo",)`); a ranged control uses its default or the
#: middle of its range instead.
_REPRESENTATIVE: Dict[str, Tuple[str, Any]] = {
    "lyrics": ("lyrics", "[verse]\nla la la"),
    "negative_prompt": ("negative_prompt", "drums"),
    "composition_plan": ("composition_plan", {"sections": [{"section_name": "Verse", "duration_ms": 10000, "lines": ["la"]}]}),
    "reference_audio": ("reference_audio", "reference.wav"),
    "source_audio": ("source_audio", "source.wav"),
    "video": ("video", "clip.mp4"),
    "seed": ("seed", 1),
    "inference_steps": ("num_inference_steps", 10),
    "guidance_scale": ("guidance_scale", 1.0),
    "tempo": ("bpm", 120),
    "key": ("keyscale", "C major"),
    "time_signature": ("timesignature", "4/4"),
    "style_tags": ("positive_styles", ["jazz"]),
    "negative_styles": ("negative_styles", ["drums"]),
    "instrumental_switch": ("instrumental", True),
    "early_end": ("allow_early_end", True),
    "fade": ("fade_out_s", 1.0),
}


def _parse_need(item: Any) -> Tuple[str, Any]:
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return str(item[0]).strip(), item[1]
    text = str(item).strip()
    if "=" in text:
        name, raw = text.split("=", 1)
        raw = raw.strip()
        try:
            value: Any = float(raw)
            if value.is_integer():
                value = int(value)
        except ValueError:
            value = raw
        return name.strip(), value
    return text, None


@dataclass(frozen=True)
class CapabilityQuery:
    """Requirements a model must meet. Unknown (None) never satisfies a requirement.

    needs: capability names, or "name=value" (``"tempo=140"``, ``"key=A minor"``,
    ``"vocal_language=fr"``): the model has the capability and a request with that value
    (or a representative one) is accepted by `decide_request`. language: established to
    sing it. duration_s (alias min_duration_s): a request of that many seconds is accepted
    (within the model's minimum and maximum). exact_duration: the result has the requested
    length in the requested (or default) format. fits_memory_gb: a measured memory mode
    needs at most that much (remote models need none).
    """

    needs: Tuple[Any, ...] = ()
    language: Optional[str] = None
    min_duration_s: Optional[float] = None
    duration_s: Optional[float] = None
    task: Optional[str] = None
    format: Optional[str] = None
    location: Optional[str] = None
    device: Optional[str] = None
    commercial: Optional[Union[bool, str]] = None
    exact_duration: bool = False
    fits_memory_gb: Optional[float] = None

    def __post_init__(self) -> None:
        known = set(capability_names())
        parsed = [_parse_need(n) for n in self.needs]
        unknown = [name for name, _ in parsed if name not in known]
        if unknown:
            raise ValueError(f"unknown capability {', '.join(unknown)}; known: {', '.join(capability_names())}")
        if self.location is not None and self.location not in LOCATIONS:
            raise ValueError(f"location must be local or remote, got {self.location!r}")
        if self.language is not None and language_code(self.language) is None:
            raise ValueError(f"unrecognised language {self.language!r}")
        if self.task is not None and self.task not in TASK_NAMES:
            raise ValueError(f"unknown task {self.task!r}; known: {', '.join(TASK_NAMES)}")
        if self.commercial is not None and not isinstance(self.commercial, bool) and self.commercial not in COMMERCIAL_USE_VALUES:
            raise ValueError(f"commercial must be true, false or one of {', '.join(COMMERCIAL_USE_VALUES)}, got {self.commercial!r}")
        if self.device is not None and self.device not in DEVICE_NAMES:
            raise ValueError(f"unknown device {self.device!r}; known: {', '.join(DEVICE_NAMES)}")
        for label in ("min_duration_s", "duration_s", "fits_memory_gb"):
            value = getattr(self, label)
            if value is not None and (not _is_number(value) or not float(value) > 0):
                raise ValueError(f"{label} must be a positive number, got {value!r}")
        if self.min_duration_s is not None and self.duration_s is not None and float(self.min_duration_s) != float(self.duration_s):
            raise ValueError("give duration_s or min_duration_s (the same check), not two different values")

    def request(self, caps: MusicModelCapabilities) -> Dict[str, Any]:
        """The request this query stands for on `caps` (what `decide_request` is asked)."""

        out: Dict[str, Any] = {}
        for name, value in (_parse_need(n) for n in self.needs):
            if name == "vocal_language":
                out["vocal_language"] = value if value is not None else (self.language or None)
                if out["vocal_language"] is None:
                    out.pop("vocal_language")
                continue
            if name not in _REPRESENTATIVE:
                continue  # prompt, section_tags, structure, content modes: checked with has()
            key, sample = _REPRESENTATIVE[name]
            if value is None:
                feature = caps.feature(name)
                if isinstance(feature, Feature) and feature.range is not None:
                    low, high = feature.range
                    default = feature.default
                    sample = default if _is_number(default) and low <= float(default) <= high else (low + high) / 2.0
                value = sample
            out[key] = value
        if self.language is not None and "vocal_language" not in out:
            out["vocal_language"] = self.language
        seconds = self.duration_s if self.duration_s is not None else self.min_duration_s
        if seconds is not None:
            out["duration_s"] = float(seconds)
        if self.task is not None:
            out["task"] = self.task
        elif "text_to_music" not in caps.tasks:
            out["task"] = caps.tasks[0]
        if self.format is not None:
            out["format"] = self.format.lower()
        return out

    def failures(self, caps: MusicModelCapabilities) -> List[str]:
        """Why `caps` does not meet the query (empty list: it does)."""

        out: List[str] = []
        for name, _value in (_parse_need(n) for n in self.needs):
            value = caps.has(name)
            if value is not True:
                out.append(f"{name}: {'not established' if value is None else 'no'}")
        if self.language is not None:
            sings = caps.sings_language(self.language)
            if sings is not True:
                out.append(f"language {self.language}: {'not established' if sings is None else 'no'}")
        decision = decide_request(caps, self.request(caps), planned="negative_styles" in {_parse_need(n)[0] for n in self.needs})
        out.extend(f"refused: {message}" for message in decision.refusals)
        reported = f"vocal_language {self.language!r}" if self.language is not None else None
        out.extend(f"not established: {what}" for what in decision.unknowns if what != reported)
        if self.exact_duration:
            semantics = caps.output.semantics_for(self.format)
            if semantics != "exact":
                out.append(f"duration in {self.format or caps.output.formats[0]} is {semantics or 'not established'}, not exact")
        if self.location is not None and caps.runtime.location != self.location:
            out.append(f"runs {caps.runtime.location}")
        if self.device is not None:
            devices = caps.runtime.devices
            if devices is None:
                out.append(f"device {self.device}: not established")
            elif self.device not in devices:
                out.append(f"device {self.device}: no")
        if self.commercial is not None:
            wanted = {True: "allowed", False: "not_allowed"}.get(self.commercial, self.commercial)  # type: ignore[arg-type]
            if caps.licence.commercial_use != wanted:
                out.append(f"commercial_use is {caps.licence.commercial_use or 'not established'}")
        if self.fits_memory_gb is not None:
            fits = caps.fits_memory_gb(float(self.fits_memory_gb))
            if fits is not True:
                out.append(f"memory within {float(self.fits_memory_gb):g} GB: {'not established' if fits is None else 'no'}")
        return out

    def matches(self, caps: Optional[MusicModelCapabilities]) -> bool:
        return caps is not None and not self.failures(caps)


# --------------------------------------------------------------------------- matrix

_SUPPORT_CELL = {"native": "native", "prompt": "prompt", "post": "post", "inherent": "inherent", "unsupported": "no", None: "?"}
_CONTENT_CELL = {"supported": "yes", "unsupported": "no", None: "?"}

MATRIX_COLUMNS: Tuple[str, ...] = (
    "model",
    "where",
    "tasks",
    "lyrics",
    "vocals",
    "instrumental",
    "languages",
    "max_s",
    "duration",
    "rate_hz",
    "formats",
    *(c for c in CONTROL_NAMES),
    "negative_prompt",
    "reference_audio",
    "source_audio",
    "memory_gb",
    "licence",
    "commercial",
    "evidence",
)


def _feature_cell(feature: Feature) -> str:
    cell = _SUPPORT_CELL[feature.support]
    if feature.support == "unsupported" and feature.model_supports:
        cell = "not implemented here"
    adherence = feature.primary_adherence
    if adherence is not None:
        what = "median recall" if adherence.metric == "median_word_recall" else "of"
        cell += f" ({adherence.rate:.0%} {what} {adherence.n})" if what == "of" else f" ({what} {adherence.rate:.0%}, n={adherence.n})"
    return cell


def _duration_cell(output: Output) -> str:
    cell = output.duration_semantics or "?"
    if output.duration_semantics_by_format:
        cell += " (" + ", ".join(f"{fmt}: {sem or '?'}" for fmt, sem in output.duration_semantics_by_format.items()) + ")"
    return cell


def matrix_row(model_id: str, caps: MusicModelCapabilities) -> Dict[str, str]:
    """One row of the capability matrix: every cell derived from the block."""

    languages = caps.content.vocals.values
    if caps.content.vocals.support == "unsupported":
        lang_cell = "no"
    elif languages == "any":
        lang_cell = "any"
    elif isinstance(languages, tuple):
        lang_cell = ",".join(languages)
    else:
        lang_cell = "?"
    commercial = caps.licence.commercial_use
    memory = caps.runtime.memory_gb
    if caps.runtime.location == "remote":
        memory_cell = "-"
    elif memory:
        memory_cell = f"{min(memory.values()):g}-{max(memory.values()):g}" if len(memory) > 1 else f"{min(memory.values()):g}"
    else:
        memory_cell = "?"
    row = {
        "model": model_id,
        "where": caps.runtime.location,
        "tasks": ",".join(caps.tasks),
        "lyrics": _feature_cell(caps.inputs.lyrics),
        "vocals": _CONTENT_CELL[caps.content.vocals.support],
        "instrumental": _CONTENT_CELL[caps.content.instrumental.support],
        "languages": lang_cell,
        "max_s": f"{caps.output.max_duration_s:g}" if caps.output.max_duration_s is not None else "?",
        "duration": _duration_cell(caps.output),
        "rate_hz": ",".join(str(r) for r in caps.output.sample_rates_hz) if caps.output.sample_rates_hz else "?",
        "formats": ",".join(caps.output.formats),
        **{name: _feature_cell(getattr(caps.controls, name)) for name in CONTROL_NAMES},
        "negative_prompt": _feature_cell(caps.inputs.negative_prompt),
        "reference_audio": _feature_cell(caps.inputs.reference_audio),
        "source_audio": _feature_cell(caps.inputs.source_audio),
        "memory_gb": memory_cell,
        "licence": caps.licence.name or "?",
        "commercial": {"allowed": "yes", "conditional": "conditional", "not_allowed": "no"}.get(commercial or "", "?"),
        "evidence": "; ".join(f"{g}={'+'.join(getattr(caps.evidence, g))}" for g in EVIDENCE_GROUPS),
    }
    return row


def render_capability_matrix(
    entries: Sequence[Tuple[str, MusicModelCapabilities]], *, fmt: str = "markdown"
) -> str:
    """The capability matrix for (model_id, block) pairs, as a Markdown table ("markdown")
    or aligned plain text ("text"). Cells: native / prompt / post / inherent / no / ? (not
    established); a measured adherence follows as "(rate of n)" or "(median recall r, n=k)"."""

    rows = [matrix_row(model_id, caps) for model_id, caps in entries]
    columns = list(MATRIX_COLUMNS)
    if fmt == "markdown":
        lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(" --- " for _ in columns) + "|"]
        for row in rows:
            lines.append("| " + " | ".join(row[c].replace("|", "/") for c in columns) + " |")
        return "\n".join(lines) + "\n"
    if fmt == "text":
        widths = {c: max([len(c), *(len(r[c]) for r in rows)]) for c in columns}
        lines = ["  ".join(c.ljust(widths[c]) for c in columns).rstrip()]
        for row in rows:
            lines.append("  ".join(row[c].ljust(widths[c]) for c in columns).rstrip())
        return "\n".join(lines) + "\n"
    raise ValueError(f"fmt must be 'markdown' or 'text', got {fmt!r}")


__all__ = [
    "request_parameter_schema",
    "SCHEMA_VERSION",
    "SUPPORT_VALUES",
    "SUPPORTED",
    "CONTENT_VALUES",
    "DURATION_SEMANTICS",
    "EVIDENCE_VALUES",
    "EVIDENCE_GROUPS",
    "TASK_NAMES",
    "FORMAT_NAMES",
    "RUNTIME_NAMES",
    "DEVICE_NAMES",
    "ADHERENCE_METRICS",
    "LIMIT_UNITS",
    "LIMIT_OVERFLOW",
    "SEED_SCOPES",
    "INPUT_NAMES",
    "CONTENT_NAMES",
    "CONTROL_NAMES",
    "LIMIT_NAMES",
    "TOP_KEYS",
    "CapabilitySchemaError",
    "FrozenMap",
    "Adherence",
    "Feature",
    "ContentMode",
    "Inputs",
    "Content",
    "Controls",
    "Output",
    "TextLimit",
    "WordsPerSecond",
    "Limits",
    "SeedReproducibility",
    "Runtime",
    "LicenceComponent",
    "Licence",
    "Evidence",
    "COMMERCIAL_USE_VALUES",
    "MusicModelCapabilities",
    "RequestDecision",
    "REQUEST_KEYS",
    "CONTROL_REQUEST_KEYS",
    "INPUT_REQUEST_KEYS",
    "LOW_ADHERENCE_RATE",
    "given",
    "request_features",
    "decide_request",
    "CapabilityQuery",
    "capability_names",
    "language_code",
    "matrix_row",
    "render_capability_matrix",
    "MATRIX_COLUMNS",
]
