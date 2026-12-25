"""Packaged model capability registry for AbstractMusic.

The asset `assets/music_model_capabilities.json` is the source of truth, edited by hand.
Every record carries a typed `capabilities` block (see `capabilities.py`); the
older flat keys (`supports_lyrics`, `max_duration_s`, ...) are derived from it.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .engines import ENGINES as _ENGINES
from .capabilities import (
    CapabilityQuery,
    CapabilitySchemaError,
    FrozenMap,
    MusicModelCapabilities,
    RequestDecision,
    decide_request,
    render_capability_matrix,
)
from .errors import CapabilityNotSupportedError, UnknownModelError

#: Flat keys derived from the `capabilities` block. A record that carries the block must
#: not also carry these (one source of truth).
LEGACY_KEYS: Tuple[str, ...] = (
    "tasks",
    "input_modalities",
    "output_formats",
    "supports_lyrics",
    "supports_vocals",
    "supports_instrumental",
    "supports_negative_prompt",
    "supports_guidance_scale",
    "supports_reference_audio",
    "supports_video",
    "max_duration_s",
    "sample_rate_hz",
    "license",
    "license_url",
    "commercial_allowed",
    "license_conditions",
    "local",
    "remote",
)

#: Keys a registry record may carry (closed: a misspelt key is an error).
RECORD_KEYS: Tuple[str, ...] = (
    "id",
    "provider",
    "backend_kinds",
    "recommended",
    "default_for_backend",
    "status",
    "caption_sensitive",
    "official_8bit_available",
    "preferred_precision",
    "dependency_extra",
    "dependency_extras",
    "source_url",
    "notes",
    "deprecation",
    "capabilities",
)
#: Keys every record must carry (the rest default as documented in `_parse_model`).
REQUIRED_RECORD_KEYS: Tuple[str, ...] = ("id", "provider", "backend_kinds", "status", "deprecation", "capabilities")

#: Backend kinds this package ships a backend for (the engine table, `abstractmusic.engines`).
RUNNABLE_BACKEND_KINDS: Tuple[str, ...] = tuple(spec.name for spec in _ENGINES)
#: Backend kinds named by catalogue entries that have no backend in this package.
CATALOGUE_BACKEND_KINDS: Tuple[str, ...] = ("yue", "midi", "omni2sound-external")
KNOWN_BACKEND_KINDS: Tuple[str, ...] = RUNNABLE_BACKEND_KINDS + CATALOGUE_BACKEND_KINDS
#: Backends that run arbitrary checkpoints and therefore carry a generic block.
GENERIC_BACKEND_KINDS: Tuple[str, ...] = tuple(spec.name for spec in _ENGINES if spec.generic)

#: Status prefixes of entries this package can run.
RUNNABLE_STATUS_PREFIXES: Tuple[str, ...] = (
    "remote-api-configured",
    "implemented",
    "configured",
    "validated",
    "smoke-validated",
)
#: Status prefixes of catalogue entries that are knowledge, not something to run:
#: planned / research entries, checkpoints the backend cannot load, and a remote service
#: that retired the API the backend speaks.
NON_RUNNABLE_STATUS_PREFIXES: Tuple[str, ...] = ("planned", "research", "incompatible", "retired")


@dataclass(frozen=True)
class MusicModelSpec:
    """Static metadata for a known music/audio model."""

    id: str
    provider: str
    backend_kinds: Sequence[str]
    license: Optional[str]
    #: The 0.1.18 boolean, the restrictive projection of the block's
    #: `licence.commercial_use`: True only for "allowed"; False for "not_allowed" and for
    #: "conditional" (not unconditionally allowed: a revenue threshold, a plan, a field of
    #: use); None only when not established. The three-valued answer is
    #: `capabilities.licence.commercial_use`, the conditions are in `license_conditions`.
    commercial_allowed: Optional[bool]
    recommended: bool
    default_for_backend: bool
    status: str
    tasks: Sequence[str]
    input_modalities: Sequence[str]
    output_formats: Sequence[str]
    #: The flat support flags: True/False when the block establishes it, None when not.
    supports_lyrics: Optional[bool]
    supports_negative_prompt: Optional[bool]
    supports_guidance_scale: Optional[bool]
    supports_reference_audio: Optional[bool]
    supports_video: Optional[bool]
    #: True when long template captions are known to degrade this checkpoint's
    #: output; planners should keep enhancement compact unless explicitly asked.
    caption_sensitive: bool
    max_duration_s: Optional[float]
    sample_rate_hz: Optional[int]
    official_8bit_available: bool
    preferred_precision: str
    dependency_extra: Optional[str]
    source_url: Optional[str]
    notes: str = ""
    #: Conditions the licence attaches to use (e.g. attribution, revenue thresholds).
    license_conditions: Sequence[str] = ()
    raw: Dict[str, Any] = field(default_factory=dict)
    #: The typed capability block (every registry record has one).
    capabilities: Optional[MusicModelCapabilities] = None
    #: {"date": "YYYY-MM-DD", "replacement": id or None, "url": source} when the provider
    #: has announced the model's removal; None otherwise.
    deprecation: Optional[Mapping[str, Any]] = None

    def supports_task(self, task: str) -> bool:
        return str(task) in self.effective_tasks

    @property
    def effective_tasks(self) -> Tuple[str, ...]:
        """The declared tasks, plus `lyrics_to_music` for a text-to-music model whose lyrics
        input is native (the rule `MusicManager.resolve_task` applies), so listings, task
        filters and operations agree on who sings lyrics."""

        tasks = [str(t) for t in self.tasks]
        block = self.capabilities
        if (
            "text_to_music" in tasks
            and "lyrics_to_music" not in tasks
            and block is not None
            and block.inputs.lyrics.support == "native"
        ):
            tasks.append("lyrics_to_music")
        return tuple(tasks)


def _as_str_sequence(value: Any, *, field_name: str) -> Sequence[str]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list")
    out: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} contains an invalid item: {item!r}")
        out.append(item.strip())
    return tuple(out)


def _status_kind(status: str) -> Optional[str]:
    text = str(status or "").strip().lower()
    if any(text.startswith(prefix) for prefix in NON_RUNNABLE_STATUS_PREFIXES):
        return "catalogue"
    if any(text.startswith(prefix) for prefix in RUNNABLE_STATUS_PREFIXES):
        return "runnable"
    return None


def _parse_deprecation(model_id: str, value: Any) -> Optional[FrozenMap]:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"date", "replacement", "url"}:
        raise ValueError(f"model {model_id!r}: deprecation must be null or {{date, replacement, url}}")
    date, replacement, url = value["date"], value["replacement"], value["url"]
    if not isinstance(date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError(f"model {model_id!r}: deprecation.date must be YYYY-MM-DD, got {date!r}")
    if replacement is not None and (not isinstance(replacement, str) or not replacement.strip()):
        raise ValueError(f"model {model_id!r}: deprecation.replacement must be a model id or null")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError(f"model {model_id!r}: deprecation.url must be the https source of the announcement")
    return FrozenMap({"date": date, "replacement": replacement, "url": url})


def _parse_model(raw: Dict[str, Any]) -> MusicModelSpec:
    if not isinstance(raw, dict):
        raise ValueError("model entry must be an object")
    model_id = str(raw.get("id") or "").strip()
    if not model_id:
        raise ValueError("model entry missing id")
    flat = sorted(key for key in LEGACY_KEYS if key in raw)
    if raw.get("capabilities") is None:
        detail = f" It carries the flat keys {', '.join(flat)} (the 0.1.18 shape)." if flat else ""
        raise ValueError(
            f"model {model_id!r} has no capabilities block: every record must carry one "
            f"(schema_version 1; see abstractmusic.capabilities).{detail}"
        )
    if flat:
        raise ValueError(
            f"model {model_id!r} carries a capabilities block and the flat keys {', '.join(flat)}: "
            "the flat keys are derived from the block; remove them"
        )
    unknown = sorted(str(k) for k in raw if k not in RECORD_KEYS)
    if unknown:
        raise ValueError(f"model {model_id!r} has unknown keys: {', '.join(unknown)}. Known: {', '.join(RECORD_KEYS)}.")
    missing = [k for k in REQUIRED_RECORD_KEYS if k not in raw]
    if missing:
        raise ValueError(f"model {model_id!r} is missing {', '.join(missing)} (null is allowed where documented)")
    provider = str(raw.get("provider") or "").strip()
    if not provider:
        raise ValueError(f"model {model_id!r} missing provider")
    status = str(raw.get("status") or "").strip()
    kind = _status_kind(status)
    if kind is None:
        raise ValueError(
            f"model {model_id!r} has status {status!r}, which starts with none of "
            f"{', '.join(RUNNABLE_STATUS_PREFIXES + NON_RUNNABLE_STATUS_PREFIXES)}"
        )
    backend_kinds = _as_str_sequence(raw.get("backend_kinds"), field_name=f"{model_id}.backend_kinds")
    if not backend_kinds:
        raise ValueError(f"model {model_id!r} names no backend kind")
    stray = [k for k in backend_kinds if k not in KNOWN_BACKEND_KINDS]
    if stray:
        raise ValueError(f"model {model_id!r}: unknown backend kind {', '.join(stray)}. Known: {', '.join(KNOWN_BACKEND_KINDS)}.")
    if kind == "catalogue" and raw.get("recommended") is True:
        raise ValueError(f"model {model_id!r} has status {status!r} (not runnable) and cannot be recommended")
    if kind == "runnable" and not any(k in RUNNABLE_BACKEND_KINDS for k in backend_kinds):
        raise ValueError(f"model {model_id!r} has a runnable status but no backend of this package runs it")
    for key in ("recommended", "default_for_backend", "caption_sensitive", "official_8bit_available"):
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"model {model_id!r}: {key} must be true or false")
    capabilities = MusicModelCapabilities.from_dict(raw["capabilities"], where=f"{model_id}.capabilities")
    deprecation = _parse_deprecation(model_id, raw.get("deprecation"))
    legacy = capabilities.legacy_fields()
    raw = {**raw, **legacy}
    return MusicModelSpec(
        id=model_id,
        provider=provider,
        backend_kinds=backend_kinds,
        license=legacy["license"],
        commercial_allowed=legacy["commercial_allowed"],
        recommended=bool(raw.get("recommended", False)),
        default_for_backend=bool(raw.get("default_for_backend", False)),
        status=status,
        tasks=tuple(legacy["tasks"]),
        input_modalities=tuple(legacy["input_modalities"]),
        output_formats=tuple(legacy["output_formats"]),
        supports_lyrics=legacy["supports_lyrics"],
        supports_negative_prompt=legacy["supports_negative_prompt"],
        supports_guidance_scale=legacy["supports_guidance_scale"],
        supports_reference_audio=legacy["supports_reference_audio"],
        supports_video=legacy["supports_video"],
        caption_sensitive=bool(raw.get("caption_sensitive", False)),
        max_duration_s=legacy["max_duration_s"],
        sample_rate_hz=legacy["sample_rate_hz"],
        official_8bit_available=bool(raw.get("official_8bit_available", False)),
        preferred_precision=str(raw.get("preferred_precision") or "").strip(),
        dependency_extra=str(raw["dependency_extra"]).strip() if raw.get("dependency_extra") else None,
        source_url=str(raw["source_url"]).strip() if raw.get("source_url") else None,
        notes=str(raw.get("notes") or "").strip(),
        license_conditions=tuple(legacy["license_conditions"]),
        raw=dict(raw),
        capabilities=capabilities,
        deprecation=deprecation,
    )


class MusicModelCapabilitiesRegistry:
    """Load and query packaged model capability metadata."""

    def __init__(self, *, data: Optional[Dict[str, Any]] = None) -> None:
        self._models: Dict[str, MusicModelSpec] = {}
        self._generic: Dict[str, MusicModelCapabilities] = {}
        self._version = 1
        self._load(data if data is not None else self._load_default_data())

    @property
    def version(self) -> int:
        return int(self._version)

    def _load_default_data(self) -> Dict[str, Any]:
        with resources.files("abstractmusic").joinpath("assets/music_model_capabilities.json").open(
            "r", encoding="utf-8"
        ) as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("music model capabilities asset must contain a JSON object")
        return data

    def _load(self, data: Dict[str, Any]) -> None:
        unknown = sorted(str(k) for k in data if k not in ("version", "models", "generic_backends"))
        if unknown:
            raise ValueError(f"registry has unknown top-level keys: {', '.join(unknown)}")
        version = data.get("version", 1)
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError("registry version must be an integer")
        self._version = int(version)
        raw_models = data.get("models")
        if not isinstance(raw_models, list):
            raise ValueError("registry models must be a list")
        generic = data.get("generic_backends") or {}
        if not isinstance(generic, dict):
            raise ValueError("registry generic_backends must be an object")
        stray = sorted(str(k) for k in generic if k not in GENERIC_BACKEND_KINDS)
        if stray:
            raise ValueError(
                f"registry generic_backends: {', '.join(stray)} is not a backend that runs arbitrary checkpoints "
                f"(known: {', '.join(GENERIC_BACKEND_KINDS)})"
            )
        self._generic = {
            str(kind): MusicModelCapabilities.from_dict(block, where=f"generic_backends.{kind}")
            for kind, block in generic.items()
        }
        parsed: Dict[str, MusicModelSpec] = {}
        for raw in _with_packages(raw_models):
            spec = _parse_model(raw)
            if spec.id in parsed:
                raise ValueError(f"duplicate model id in registry: {spec.id}")
            parsed[spec.id] = spec
        self._models = parsed

    def list_models(self, *, task: Optional[str] = None, recommended: Optional[bool] = None) -> Sequence[MusicModelSpec]:
        models: Iterable[MusicModelSpec] = self._models.values()
        if task is not None:
            models = [m for m in models if m.supports_task(str(task))]
        if recommended is not None:
            models = [m for m in models if bool(m.recommended) is bool(recommended)]
        return tuple(sorted(models, key=lambda m: (not m.recommended, m.provider.lower(), m.id.lower())))

    def get(self, model_id: str) -> MusicModelSpec:
        key = str(model_id or "").strip()
        try:
            return self._models[key]
        except KeyError as e:
            raise UnknownModelError(
                f"Unknown music model id: {model_id!r}. Known: {', '.join(sorted(self._models, key=str.lower))}."
            ) from e

    def require_support(self, model_id: str, task: str) -> MusicModelSpec:
        spec = self.get(model_id)
        if not spec.supports_task(task):
            raise CapabilityNotSupportedError(f"Model {model_id!r} does not support task {task!r}.")
        return spec

    # ------------------------------------------------------------------ capabilities

    def capabilities(self, model_id: str) -> MusicModelCapabilities:
        """The typed capability block of a registry model (UnknownModelError for an unknown id)."""

        spec = self.get(model_id)
        assert spec.capabilities is not None  # every record has one (enforced at load)
        return spec.capabilities

    def generic_capabilities(self, backend_kind: str) -> MusicModelCapabilities:
        """The block of a backend that runs arbitrary checkpoints (e.g. "diffusers"):
        what its code does with a request, for a checkpoint the registry does not list."""

        key = str(backend_kind or "").strip()
        try:
            return self._generic[key]
        except KeyError as e:
            raise UnknownModelError(
                f"No generic capabilities for backend {backend_kind!r}. Known: {', '.join(sorted(self._generic))}."
            ) from e

    def backend_kinds(self) -> Tuple[str, ...]:
        kinds = {str(k) for spec in self._models.values() for k in spec.backend_kinds} | set(self._generic)
        return tuple(sorted(kinds))

    def decide_request(
        self,
        model_id: str,
        request: Mapping[str, Any],
        *,
        planned: bool = False,
        own_notes: Iterable[str] = (),
    ) -> RequestDecision:
        """`capabilities.decide_request` for a registry model (named in the messages)."""

        return decide_request(self.capabilities(model_id), request, planned=planned, own_notes=own_notes, model_id=model_id)

    def find_models(
        self,
        query: Optional[CapabilityQuery] = None,
        *,
        backend: Optional[str] = None,
        runnable: Optional[bool] = None,
        include_unrunnable: bool = False,
        **requirements: Any,
    ) -> Sequence[MusicModelSpec]:
        """Registry models that meet every requirement, in `list_models` order.

        Requirements are a `CapabilityQuery` or its keywords (``needs=("lyrics", "key")``,
        ``needs=("tempo=140",)``, ``language="fr"``, ``duration_s=180``, ``task``,
        ``format``, ``location``, ``device``, ``commercial``, ``exact_duration``,
        ``fits_memory_gb``). A model matches when `decide_request` accepts the request the
        query stands for and every other requirement is established; a value that is not
        established (null) never matches.

        Which models are searched: by default only those this package can run (status
        not planned / research / incompatible / retired). ``include_unrunnable=True``
        searches the whole catalogue; ``runnable=False`` only the entries it cannot run.
        `backend` keeps one backend kind (an unknown kind is an error listing the known ones).
        """

        if query is not None and requirements:
            raise TypeError("pass a CapabilityQuery or keyword requirements, not both")
        if query is None:
            needs = requirements.pop("needs", ())
            query = CapabilityQuery(needs=tuple([needs] if isinstance(needs, str) else needs), **requirements)
        kind = None
        if backend is not None:
            kind = str(backend).strip()
            if kind not in self.backend_kinds():
                raise ValueError(f"Unknown backend {backend!r}. Known: {', '.join(self.backend_kinds())}.")
        out = []
        for spec in self.list_models():
            if kind is not None and kind not in spec.backend_kinds:
                continue
            can_run = is_runnable_status(spec.status)
            if runnable is not None:
                if can_run is not runnable:
                    continue
            elif not include_unrunnable and not can_run:
                continue
            if query.matches(spec.capabilities):
                out.append(spec)
        return tuple(out)

    def capability_matrix(
        self,
        *,
        fmt: str = "markdown",
        models: Optional[Sequence[MusicModelSpec]] = None,
        include_unrunnable: bool = False,
    ) -> str:
        """The capability matrix of `models` (default: the models this package can run, or
        every registry model with ``include_unrunnable=True``), generated from the blocks."""

        if models is None:
            specs = [s for s in self.list_models() if include_unrunnable or is_runnable_status(s.status)]
        else:
            specs = list(models)
        return render_capability_matrix([(spec.id, spec.capabilities) for spec in specs], fmt=fmt)


def is_runnable_status(status: Any) -> bool:
    """True for a status this package can run (an allow-list of prefixes; an unknown status
    is refused when the registry loads, so it never reaches here as runnable)."""

    return _status_kind(str(status or "")) == "runnable"


def _with_packages(raw_models: Sequence[Any]) -> List[Any]:
    """Expand each record's `packages` into records of their own.

    A package is the same model in another weight format (for example a pre-quantized
    build): it has the parent's capabilities, so the registry states them once. A package
    entry gives an `id`, any record keys that differ, and `runtime`: keys that replace the
    parent's `capabilities.runtime` keys (download size, memory, runtimes).
    """

    import copy

    expanded: List[Any] = []
    for raw in raw_models:
        if not isinstance(raw, dict) or "packages" not in raw:
            expanded.append(raw)
            continue
        parent = {key: value for key, value in raw.items() if key != "packages"}
        expanded.append(parent)
        packages = raw["packages"]
        if not isinstance(packages, list) or not all(isinstance(entry, dict) and entry.get("id") for entry in packages):
            raise ValueError(f"model {raw.get('id')!r}: packages must be a list of objects with an id")
        for entry in packages:
            record = copy.deepcopy(parent)
            runtime = entry.get("runtime") or {}
            if not isinstance(runtime, dict):
                raise ValueError(f"package {entry['id']!r}: runtime must be an object")
            record.update({key: value for key, value in entry.items() if key != "runtime"})
            record["default_for_backend"] = bool(entry.get("default_for_backend", False))
            record["capabilities"]["runtime"].update(copy.deepcopy(runtime))
            expanded.append(record)
    return expanded


@functools.lru_cache(maxsize=1)
def default_registry() -> "MusicModelCapabilitiesRegistry":
    """The packaged registry, loaded once per process (it is read-only data)."""

    return MusicModelCapabilitiesRegistry()


def model_capabilities_for(model_id: Optional[str]) -> Optional[MusicModelCapabilities]:
    """The registry block for `model_id`, or None when the registry does not list it
    (a checkpoint nobody reviewed: its capabilities are not established)."""

    if not model_id:
        return None
    registry = default_registry()
    try:
        spec = registry.get(str(model_id))
    except UnknownModelError:
        return None
    return spec.capabilities


__all__ = [
    "LEGACY_KEYS",
    "RECORD_KEYS",
    "REQUIRED_RECORD_KEYS",
    "RUNNABLE_BACKEND_KINDS",
    "CATALOGUE_BACKEND_KINDS",
    "KNOWN_BACKEND_KINDS",
    "GENERIC_BACKEND_KINDS",
    "RUNNABLE_STATUS_PREFIXES",
    "NON_RUNNABLE_STATUS_PREFIXES",
    "CapabilitySchemaError",
    "MusicModelSpec",
    "MusicModelCapabilitiesRegistry",
    "is_runnable_status",
    "default_registry",
    "model_capabilities_for",
]
