"""
AbstractCore capability plugin for AbstractMusic.

This registers a `music` capability backend discovered by AbstractCore via the
`abstractcore.capabilities_plugins` entry point group.

Built-in backends:
- Remote ACE Music API backend (default light/base install path).
- Remote ElevenLabs Music API backend (music endpoints only).
- Local ACE-Step pipeline (in-process, optional extra).
- Local Stable Audio 3 internal runtime (gated weights; optional extra).
- Local MiniMax-Music3 runtime (package-owned; MLX on Apple silicon, torch on CUDA/MPS/CPU).
- Local Diffusers audio pipeline (alternative; in-process).
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import sys
import contextlib
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from ..engines import ENGINES as _ENGINES
from ..artifacts import RuntimeArtifactStoreAdapter
from ..availability import RemoteEndpoint, SnapshotCheck, cached_model_ids, is_model_cached, probe_endpoints, snapshot_dirs
from ..capabilities import request_parameter_schema
from ..errors import AbstractMusicError, CapabilityNotSupportedError, ModelWeightsMissingError, MusicConfigError, MusicRequestError
from ..huggingface import require_hf_repo_id
from ..model_capabilities import MusicModelSpec, default_registry
from ..music_manager import MusicManager, resolve_task

_TASK_ALIASES = {
    "t2m": "text_to_music",
    "text2music": "text_to_music",
    "text-to-music": "text_to_music",
    "music": "text_to_music",
    "l2m": "lyrics_to_music",
    "lyrics-to-music": "lyrics_to_music",
    "t2a": "text_to_audio",
    "text-to-audio": "text_to_audio",
    "music_generation": "text_to_music",
    "sound": "text_to_audio",
    "sfx": "text_to_audio",
    "sound_effect": "text_to_audio",
    "sound_generation": "text_to_audio",
}

#: The engines this plugin exposes as backends (the engine table, `abstractmusic.engines`; an
#: engine without a host config prefix, MusicGen, is catalogue knowledge only).
_BACKEND_ID_TO_KIND = {spec.backend_id: spec.name for spec in _ENGINES if spec.in_plugin}

_BACKEND_KIND_TO_ID = {kind: backend_id for backend_id, kind in _BACKEND_ID_TO_KIND.items()}

# "incompatible" marks catalog entries whose repository layout the registered
# backend cannot load (e.g. native-runtime ACE-Step checkpoints without a
# Diffusers model_index.json). They stay in the registry as provider knowledge
# but must never be offered as runnable.

_REMOTE_BACKEND_KINDS = frozenset(spec.name for spec in _ENGINES if spec.remote)

#: The hosted ACE Music service retired the API the `acemusic` backend speaks (HTTP 410 on
#: /v1/chat/completions and /v1/models, 2026-12-02); the protocol lives on in self-hosted
#: ACE-Step API servers. Its priority is below every other music backend.
ACEMUSIC_PRIORITY = -10
#: Remote capabilities rank below every local one: a request that names no backend never
#: leaves the machine (AbstractCore picks the highest priority when the host states none).
ELEVENLABS_PRIORITY = -5
from ..backends.acemusic import _DEFAULT_BASE_URL as ACEMUSIC_HOSTED_BASE_URL  # the one source  # noqa: E402

ACEMUSIC_NOTE = (
    f"The hosted ACE Music endpoint ({ACEMUSIC_HOSTED_BASE_URL}) has retired this API (HTTP 410); usable only with a "
    "self-hosted ACE-Step API server configured as music_acemusic_base_url (CLI: --acemusic-base-url)."
)

# Where `diffusers` keeps `AceStepPipeline`, relative to the package root.
_ACESTEP_PIPELINE_MODULE = ("pipelines", "ace_step")

# Extra to report for a provider that is discoverable without a registry entry.
_DEFAULT_DEPENDENCY_EXTRA = {"diffusers": "diffusers"}


# Owner-config prefix per remote backend kind (its API key may also come from the
# credential environment variable; nothing else does).
_REMOTE_CONFIG_PREFIX = {"acemusic": "music_acemusic", "elevenlabs": "music_elevenlabs"}


@dataclass(frozen=True)
class _ProviderState:
    """What one provider can do on this machine, right now.

    `installed` is about the Python runtime, `configured` is about what the
    provider needs in order to answer — credentials for a remote API, cached
    weights for a local one — and `usable` is what discovery filters on.
    """

    backend_kind: str
    provider_id: str
    backend_id: str
    remote: bool
    installed: Optional[bool]
    configured: bool
    usable: bool
    status: str
    detail: str = ""
    models: Tuple[MusicModelSpec, ...] = ()
    #: Everything this provider knows about, runnable or not, for `provider_details`.
    known_models: Tuple[MusicModelSpec, ...] = ()
    cached_model_ids: FrozenSet[str] = frozenset()
    configured_model_id: Optional[str] = None
    latency_ms: Optional[int] = None

#: Top-level modules each install extra brings, from the engine table (`remote`: none).
_RUNTIME_IMPORTS_BY_EXTRA: Dict[str, Tuple[str, ...]] = {"remote": ()}
for _spec in _ENGINES:
    _RUNTIME_IMPORTS_BY_EXTRA.update({extra: tuple(names) for extra, names in _spec.runtime_imports.items()})

_MINIMAX_MUSIC3_MODEL_ID = "MiniMaxAI/MiniMax-Music3"


def _minimax_music3_snapshot_complete(snapshot_dir: Path) -> bool:
    """The repo is downloaded partially by design (only the component folders the
    runtimes read), so "some weights present" proves nothing: every component must be."""

    from ..runtimes.minimax_music3.weights import missing_components

    return not missing_components(snapshot_dir)


def _minimax_music3_snapshot_problem(snapshot_dir: Path) -> str:
    """Why a cached MiniMax-Music3 snapshot cannot run ("" when it can). Never raises."""

    try:
        from ..runtimes.minimax_music3.weights import missing_components

        missing = missing_components(snapshot_dir)
    except Exception as exc:  # a malformed shard index, an unreadable file
        return f"unreadable snapshot {snapshot_dir.name[:12]} ({type(exc).__name__}: {exc})"
    if missing:
        return f"incomplete download (missing: {', '.join(missing)})"
    return ""


# Models whose completeness only their own loader can judge (see availability.SnapshotCheck).
_MINIMAX_MUSIC3_PACKAGE_IDS = ("AbstractFramework/minimax-music3-8bit", "AbstractFramework/minimax-music3-4bit")
_MINIMAX_MUSIC3_IDS = (_MINIMAX_MUSIC3_MODEL_ID, *_MINIMAX_MUSIC3_PACKAGE_IDS)
def _declared_download_check(kind: str, model_id: str) -> Optional[SnapshotCheck]:
    """When a model's snapshot is usable: everything its OWN declared download states is
    present (`_model_download`: the patterns, or the whole repository, and every repository it
    `requires`), the same statement AbstractCore downloads from; MiniMax-Music3's loader checks
    its component folders itself. None: no download is declared (the generic weights check)."""

    if model_id in _MINIMAX_MUSIC3_IDS:
        return _minimax_music3_snapshot_complete
    download = _model_download(kind, model_id) if kind not in _REMOTE_KINDS else None
    if download is None:
        return None
    from ..availability import repo_snapshot_passes, snapshot_matches_patterns, whole_repository_complete

    def part(patterns: Any) -> SnapshotCheck:
        return (lambda snap: snapshot_matches_patterns(snap, patterns)) if patterns else whole_repository_complete

    own = part(download.get("allow_patterns"))
    requires = [(r["repo_id"], part(r.get("allow_patterns"))) for r in download.get("requires") or []]
    return lambda snap: own(snap) and all(repo_snapshot_passes(repo, check) for repo, check in requires)


def _declared_download_problem(kind: str, model_id: str, snapshot: Path) -> str:
    """Why a present snapshot of a declared model is not usable ("" when it is)."""

    if model_id in _MINIMAX_MUSIC3_IDS:
        return _minimax_music3_snapshot_problem(snapshot)
    check = _declared_download_check(kind, model_id)
    if check is None or check(snapshot):
        return ""
    download = _model_download(kind, model_id) or {}
    from ..availability import repo_snapshot_passes, snapshot_matches_patterns

    missing = [p for p in download.get("allow_patterns") or [] if not snapshot_matches_patterns(snapshot, [p])]
    if not download.get("allow_patterns") and (snapshot / "model_index.json").exists():
        missing.append("pipeline components named by model_index.json")
    missing += [
        f"{r['repo_id']} (required)"
        for r in download.get("requires") or []
        if not repo_snapshot_passes(r["repo_id"], lambda snap, r=r: snapshot_matches_patterns(snap, r.get("allow_patterns") or ["*"]))
    ]
    return f"incomplete download (missing: {', '.join(missing) or 'weights'})"


class _DeclaredChecks(Mapping):
    """`{model_id: SnapshotCheck}` for every declared model with a declared download, built on
    first use from the declarations (one source with what AbstractCore is told to download)."""

    def __init__(self, build: Callable[[str, str], Any]) -> None:
        self._build = build
        self._table: Optional[Dict[str, Any]] = None

    def _all(self) -> Dict[str, Any]:
        if self._table is None:
            table: Dict[str, Any] = {}
            for backend_id, models in declared_models().items():
                kind = str(_selected_backend_kind(backend_id) or "")
                for model_id in models:
                    value = self._build(kind, model_id)
                    if value is not None:
                        table[model_id] = value
            self._table = table
        return self._table

    def __getitem__(self, key: str) -> Any:
        return self._all()[key]

    def __iter__(self):
        return iter(self._all())

    def __len__(self) -> int:
        return len(self._all())


_SNAPSHOT_CHECKS = _DeclaredChecks(_declared_download_check)
# And the explanation for provider_details when such a model is present but not runnable.
_SNAPSHOT_PROBLEMS = _DeclaredChecks(lambda kind, model_id: (lambda snap: _declared_download_problem(kind, model_id, snap)))


def _snapshot_problems(model_ids: Any, present: FrozenSet[str]) -> List[str]:
    problems: List[str] = []
    for model_id in model_ids:
        explain = _SNAPSHOT_PROBLEMS.get(model_id)
        if explain is None or model_id in present:
            continue
        try:
            dirs = snapshot_dirs(model_id)
        except Exception:
            continue
        for snapshot in dirs:
            problem = explain(snapshot)
            if problem:
                problems.append(f"{model_id}: {problem}")
    return problems


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(str(key), None)
    if v is None:
        return default
    s = str(v).strip()
    return s if s else default


def _owner_cfg(owner: Any, key: str) -> Optional[str]:
    try:
        cfg = getattr(owner, "config", None)
        if isinstance(cfg, dict):
            v = cfg.get(key)
            if v is None:
                return None
            s = str(v).strip()
            return s if s else None
    except Exception:
        return None
    return None


def _owner_cfg_any(owner: Any, key: str) -> Any:
    try:
        cfg = getattr(owner, "config", None)
        if isinstance(cfg, dict):
            return cfg.get(key)
    except Exception:
        return None
    return None


def _require_model_id(owner: Any, kind: Optional[str] = None) -> str:
    if kind is None:
        model_id, source = _owner_cfg(owner, "music_model_id"), "config key music_model_id"
    else:
        model_id, source = _setting(owner, kind, "model_id")
    if not model_id:
        return ""
    try:
        return require_hf_repo_id(str(model_id), field_name=str(source))
    except ValueError as e:
        raise MusicConfigError(str(e), named_by_source=_config_key(str(source))) from e


# --------------------------------------------------------------------------- #
# Host configuration: strict parsing, per-backend keys (F6, F7, N2)
# --------------------------------------------------------------------------- #

#: Per-backend key prefix: `music_<prefix>_<name>` applies to that backend only and wins over
#: the shared `music_<name>`. Host config only: environment variables configure nothing
#: (credentials excepted; see abstractmusic._retired_env).
_BACKEND_PREFIX = {spec.name: spec.config_prefix for spec in _ENGINES if spec.in_plugin}


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _setting(owner: Any, kind: str, name: str, *, generic: bool = True) -> Tuple[Any, Optional[str]]:
    """(value, where it came from) for one setting of one backend; (None, None) when unset."""

    prefix = _BACKEND_PREFIX[kind]
    keys = [f"music_{prefix}_{name}"] + ([f"music_{name}"] if generic else [])
    for key in keys:
        value = _owner_cfg_any(owner, key)
        if not _blank(value):
            return value, f"config key {key}"
    return None, None


def _config_error(source: str, value: Any, expected: str) -> MusicConfigError:
    return MusicConfigError(f"{source} must be {expected}; got {value!r}.", named_by_source=_config_key(source))


def _int_setting(owner: Any, kind: str, name: str, default: Optional[int], *, minimum: int = 1, **kw: Any) -> Optional[int]:
    value, source = _setting(owner, kind, name, **kw)
    if value is None:
        return default
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise _config_error(source, value, f"a whole number of at least {minimum}")
    try:
        number = int(str(value).strip()) if not isinstance(value, (int, float)) else int(value)
    except ValueError:
        raise _config_error(source, value, f"a whole number of at least {minimum}") from None
    if number < minimum:
        raise _config_error(source, value, f"a whole number of at least {minimum}")
    return number


def _float_setting(
    owner: Any, kind: str, name: str, default: Optional[float], *, minimum: Optional[float] = None, **kw: Any
) -> Optional[float]:
    value, source = _setting(owner, kind, name, **kw)
    if value is None:
        return default
    expected = "a positive number" if minimum is None else f"a number of at least {minimum:g}"
    if isinstance(value, bool):
        raise _config_error(source, value, expected)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise _config_error(source, value, expected) from None
    if not math.isfinite(number) or (number <= 0 if minimum is None else number < minimum):
        raise _config_error(source, value, expected)
    return number


def _bool_setting(owner: Any, kind: str, name: str, default: bool, **kw: Any) -> bool:
    value, source = _setting(owner, kind, name, **kw)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise _config_error(source, value, "true or false (yes/no, on/off, 1/0)")


def _text_setting(owner: Any, kind: str, name: str, default: Optional[str], **kw: Any) -> Optional[str]:
    value, _source = _setting(owner, kind, name, **kw)
    return default if value is None else str(value).strip()


def _choice_setting(owner: Any, kind: str, name: str, default: str, choices: Tuple[str, ...], **kw: Any) -> str:
    value, source = _setting(owner, kind, name, **kw)
    if value is None:
        return default
    text = str(value).strip().lower()
    if text not in choices:
        raise _config_error(source, value, "one of " + ", ".join(choices))
    return text


_SHARED_SETTINGS = (
    "model_id", "device", "torch_dtype", "num_inference_steps", "guidance_scale", "duration_s", "runtime",
    "memory_mode", "lm_bits", "allow_early_end", "structure_fill", "silence_after_song_end", "fade_out_s",
)


def _settings_used(owner: Any, kind: str) -> List[Tuple[str, Any]]:
    """The host keys set for `kind` among the shared settings, as (key, value) pairs."""

    found = []
    for name in _SHARED_SETTINGS:
        value, source = _setting(owner, kind, name)
        if source is not None:
            found.append((_config_key(str(source)), value))
    return found


def _settings_hint(owner: Any, kind: str) -> str:
    """N2: name the configuration keys a refused value may come from."""

    found = [f"config key {key}={value!r}" for key, value in _settings_used(owner, kind)]
    return f" [settings used: {', '.join(found)}]" if found else ""


def _config_refusal(owner: Any, kind: str, error: ValueError) -> MusicConfigError:
    """A backend configuration the backend itself refused (`ValueError` from its config), as
    the host's refusal: the message names the keys in play; `named_by_source` is the one host
    key set when it is the only one (then it is the value refused), None otherwise."""

    used = _settings_used(owner, kind)
    return MusicConfigError(f"{error}{_settings_hint(owner, kind)}", named_by_source=used[0][0] if len(used) == 1 else None)


_LOCAL_COMMON = ("model_id", "device", "torch_dtype", "num_inference_steps", "guidance_scale", "duration_s")
#: The settings each backend's builder reads: (name, shared key honoured, environment honoured).
_BACKEND_SETTINGS: Dict[str, Tuple[Tuple[str, bool], ...]] = {
    "acemusic": (("base_url", False), ("model", False), ("timeout_s", False)),
    "elevenlabs": (("base_url", False), ("model", False), ("output_format", False), ("timeout_s", False),
                   ("composition_mode", True)),
    "diffusers": tuple((n, True) for n in (*_LOCAL_COMMON, "pipeline_class", "allow_cpu_retry")),
    "acestep": tuple((n, True) for n in (*_LOCAL_COMMON, "revision", "shift", "allow_cpu_retry")),
    "stable-audio-3": tuple((n, True) for n in (*_LOCAL_COMMON, "allow_cpu_retry", "torch_compile")),
    "stable-audio": tuple((n, True) for n in (*_LOCAL_COMMON, "allow_cpu_retry", "torch_compile") if n != "torch_dtype"),
    "minimax-music3": tuple(
        (n, True)
        for n in (*_LOCAL_COMMON, "revision", "runtime", "memory_mode", "lm_bits", "allow_early_end", "structure_fill",
                  "silence_after_song_end", "fade_out_s")
    ),
    "heartmula": tuple((n, True) for n in (*_LOCAL_COMMON, "revision", "runtime", "memory_mode", "allow_early_end")),
    "acestep15": tuple((n, True) for n in (*_LOCAL_COMMON, "revision", "runtime", "shift", "dcw", "vocal_language") if n != "guidance_scale"),
    "moss-soundeffect": tuple((n, True) for n in (*_LOCAL_COMMON, "revision", "runtime", "shift")),
}
#: Request keywords that name the model for one generation (`music_model_id` is read as the
#: request's model too, for a caller that writes the host key's name).
_MODEL_REQUEST_KEYS = ("model", "model_id", "music_model_id")
#: Request keywords that set one of those settings for one generation.
_REQUEST_SETTING = {**{k: "model_id" for k in _MODEL_REQUEST_KEYS}, "seconds": "duration_s"}
#: The setting that names the model a backend runs: `model_id`, or `model` for the remote
#: services (`music_acemusic_model`, `music_elevenlabs_model`).
_MODEL_SETTING = {"acemusic": "model", "elevenlabs": "model"}


def _request_key_sent(field: Optional[str], request_keys: Any) -> Optional[str]:
    """The key the request actually sent for the field a refusal names, when `_REQUEST_SETTING`
    maps both to one setting: `seconds` for a refusal about `duration_s`, `model_id` for one
    about `model`. The field itself when the request sent it, or sent no alias of it."""

    if field is None:
        return None
    sent = [str(k) for k in request_keys]
    if field in sent:
        return field
    setting = _REQUEST_SETTING.get(field, field)
    for key in sent:
        if _REQUEST_SETTING.get(key, key) == setting:
            return key
    return field


def _ignored_environment_field() -> Dict[str, Any]:
    from .._retired_env import ignored_environment

    ignored = ignored_environment("plugin")
    return {"ignored_environment": ignored} if ignored else {}


def _setting_origin(owner: Any, kind: str, name: str, *, generic: bool, requested: FrozenSet[str]) -> Tuple[str, str]:
    """(who, detail) for one generation setting of one backend. `who` is a word of
    `MODEL_ID_SOURCES` ("request", "host_config", "backend_default"); `detail` is the
    `settings_sources` text: "request", "per-backend config key <key>", "shared config key
    <key>" (a key that applies to every backend) or "backend default"."""

    if name in requested or (name == "model" and "model_id" in requested):
        return "request", "request"
    _value, source = _setting(owner, kind, name, generic=generic)
    if source is None:
        return "backend_default", "backend default"
    scoped = f"music_{_BACKEND_PREFIX[kind]}_" in source
    return "host_config", f"{'per-backend' if scoped else 'shared'} {source}"


def _settings_origins(owner: Any, kind: str, request_keys: Any) -> Dict[str, Tuple[str, str]]:
    """F7: where each generation setting came from, as `_setting_origin` pairs. An injected
    backend (`music_backend_instance` / `music_backend_factory`) has one entry, `backend`: its
    settings are the host's."""

    cfg = getattr(owner, "config", None)
    if isinstance(cfg, dict) and (cfg.get("music_backend_instance") is not None or callable(cfg.get("music_backend_factory"))):
        return {"backend": ("host_config", "injected by the host: its settings are the host's")}
    requested = frozenset(_REQUEST_SETTING.get(str(k), str(k)) for k in request_keys)
    return {
        name: _setting_origin(owner, kind, name, generic=generic, requested=requested)
        for name, generic in _BACKEND_SETTINGS.get(kind, ())
    }


def _settings_sources(owner: Any, kind: str, request_keys: Any) -> Dict[str, str]:
    """F7: the `settings_sources` text of each setting (the detail of `_settings_origins`)."""

    return {name: detail for name, (_who, detail) in _settings_origins(owner, kind, request_keys).items()}


def _config_key(source: str) -> str:
    """The host key behind a `_setting` source text ("config key music_x" -> "music_x"), for
    the refusal contract's `named_by_source`."""

    prefix = "config key "
    if not str(source).startswith(prefix):
        raise ValueError(f"not a config-key source: {source!r}")
    return str(source)[len(prefix):]


def _registry_spec_or_none(model_id: str) -> Optional[MusicModelSpec]:
    from ..errors import UnknownModelError

    try:
        return default_registry().get(str(model_id))
    except UnknownModelError:
        return None


def _model_elsewhere_error(backend_id: str, model_id: str, spec: Optional[MusicModelSpec], running: Any = None) -> Exception:
    """F2: a capability asked to run a model it does not run names the capability that does."""

    from ..prompt_planner import MusicRequestError

    where = ""
    if spec is not None:
        owner_backend = _backend_id_for_spec(spec)
        if owner_backend:
            where = f" {spec.id} runs on {owner_backend} (provider {owner_backend.split(':', 1)[-1]!r})."
    runs = f" (it runs {running})" if running else ""
    return MusicRequestError(
        f"This request names model {model_id!r}, which {backend_id} does not run{runs}.{where}", named_by_source="model"
    )


def _lookup_key_or_attr(value: Any, *names: str) -> Any:
    if isinstance(value, dict):
        for name in names:
            item = value.get(name)
            if item is not None:
                return item
    for name in names:
        try:
            item = getattr(value, name, None)
        except Exception:
            item = None
        if item is not None:
            return item
    return None


def _service_from_context(value: Any) -> Any:
    service = _lookup_key_or_attr(
        value,
        "text",
        "text_generation",
        "text_generation_service",
        "core_text_generation_service",
        "core_text_service",
        "host_text_service",
        "host_text_generation_service",
    )
    if _is_host_text_generation_service(service):
        return service

    get_service = getattr(value, "service", None)
    if callable(get_service):
        for name in ("text", "text_generation", "core_text", "abstractcore.text"):
            try:
                service = get_service(name)
            except Exception:
                continue
            if _is_host_text_generation_service(service):
                return service
    return None


def _is_host_text_generation_service(value: Any) -> bool:
    return callable(getattr(value, "generate_structured", None)) or callable(getattr(value, "generate_text", None))


def _call_host_text_method(method: Any, prompt: str, kwargs: Dict[str, Any]) -> Any:
    try:
        sig = inspect.signature(method)
    except (TypeError, ValueError):
        return method(prompt, **kwargs)

    params = sig.parameters.values()
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params):
        return method(prompt, **kwargs)

    accepted = {
        name
        for name, param in sig.parameters.items()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    filtered = {key: value for key, value in kwargs.items() if key in accepted}
    return method(prompt, **filtered)


def _get_host_text_generation_service(owner: Any) -> Any:
    cfg_service = _lookup_key_or_attr(
        getattr(owner, "config", None),
        "music_host_text_service",
        "music_host_text_generation_service",
        "music_text_generation_service",
        "core_text_generation_service",
        "core_text_service",
        "host_text_service",
        "host_text_generation_service",
        "text_generation_service",
    )
    if _is_host_text_generation_service(cfg_service):
        return cfg_service

    for ctx_name in ("capability_host_context", "host_context", "capability_context"):
        ctx = getattr(owner, ctx_name, None)
        service = _service_from_context(ctx)
        if service is not None:
            return service

    owner_service = _lookup_key_or_attr(
        owner,
        "text_generation_service",
        "core_text_generation_service",
        "core_text_service",
        "host_text_service",
        "host_text_generation_service",
    )
    return owner_service if _is_host_text_generation_service(owner_service) else None


def _normalize_task(value: Any) -> Optional[str]:
    text = str(value or "").strip().lower().replace(" ", "_")
    if not text:
        return None
    return _TASK_ALIASES.get(text, text.replace("-", "_"))


def _canonical_provider_id(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text


def _display_name(provider_id: str) -> str:
    return str(provider_id or "").strip()


def _selector_text(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def _dedupe_strings(values: List[Any]) -> List[str]:
    out: List[str] = []
    seen = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _registered_backend_kind_for_spec(spec: MusicModelSpec) -> Optional[str]:
    for kind in spec.backend_kinds:
        normalized = str(kind or "").strip()
        if normalized in _BACKEND_KIND_TO_ID:
            return normalized
    return None


def _provider_id_for_backend_kind(kind: Any) -> str:
    backend_id = _BACKEND_KIND_TO_ID.get(str(kind or "").strip())
    if not backend_id:
        return ""
    return str(backend_id).split(":", 1)[-1].strip()


def _provider_filter_backend_kind(value: Any) -> Optional[str]:
    text = _selector_text(value)
    if not text:
        return None
    for backend_kind, backend_id in _BACKEND_KIND_TO_ID.items():
        provider_id = _provider_id_for_backend_kind(backend_kind)
        if text in {_selector_text(provider_id), _selector_text(backend_id)}:
            return backend_kind
    return None


def _model_status_is_runnable(value: Any) -> bool:
    """The registry's own rule (planned / research / incompatible / retired are not runnable)."""

    from ..model_capabilities import is_runnable_status

    return is_runnable_status(value)


def _package_ships_module(package: str, *relative_parts: str) -> bool:
    """Answer "does this installed package contain this submodule" without importing it.

    ``find_spec`` on a *dotted* name imports every parent package first, which
    for ``diffusers`` means importing ``torch`` — the cost this whole path
    exists to avoid. Locating the top-level package and looking at the
    filesystem does not, and unlike a version comparison it survives
    pre-releases, editable installs, and source checkouts with no metadata.
    """

    try:
        spec = importlib.util.find_spec(str(package))
    except (ImportError, ValueError):
        return False
    for location in getattr(spec, "submodule_search_locations", None) or ():
        candidate = Path(location).joinpath(*relative_parts)
        if candidate.is_dir() or candidate.with_suffix(".py").is_file():
            return True
    return False


def _modules_present(names: Tuple[str, ...]) -> bool:
    # Top-level names only: find_spec on a dotted name imports the parent package.
    return all(importlib.util.find_spec(name) is not None for name in names)


def _runtime_installed(extra: Optional[str]) -> Optional[bool]:
    extra_name = str(extra or "").strip()
    imports = _RUNTIME_IMPORTS_BY_EXTRA.get(extra_name)
    if not imports:
        return None
    if extra_name == "minimax-music3":
        # One model, two runtimes: torch anywhere, or MLX on Apple silicon.
        return _modules_present(imports) or (
            _is_apple_silicon() and _modules_present(_RUNTIME_IMPORTS_BY_EXTRA["minimax-music3-mlx"])
        )
    if not _modules_present(imports):
        return False

    if extra_name == "acestep":
        return _package_ships_module("diffusers", *_ACESTEP_PIPELINE_MODULE)

    return True


def _selected_backend_kind(backend_id: str) -> Optional[str]:
    return _BACKEND_ID_TO_KIND.get(str(backend_id or ""))


def _backend_id_for_spec(spec: MusicModelSpec) -> Optional[str]:
    for kind in spec.backend_kinds:
        backend_id = _BACKEND_KIND_TO_ID.get(str(kind))
        if backend_id:
            return backend_id
    return None


def _model_record_from_spec(
    spec: MusicModelSpec,
    *,
    backend_id: str,
    installed: Optional[bool],
    cached: Optional[bool],
) -> Dict[str, Any]:
    backend_kind = _registered_backend_kind_for_spec(spec)
    provider_id = _provider_id_for_backend_kind(backend_kind)
    remote = bool(spec.raw.get("remote", False))
    local = bool(spec.raw.get("local", not remote))
    routed_backend_id = _backend_id_for_spec(spec)
    capabilities = _capabilities_dict(spec)
    return {
        "model_id": spec.id,
        "provider_id": provider_id,
        "capability": "music",
        "tasks": _spec_tasks(spec),
        "modalities": [*list(spec.input_modalities), "audio"],
        "local": local,
        "remote": remote,
        "status": spec.status,
        "backend_id": routed_backend_id,
        "routed_model": spec.id,
        "formats": list(spec.output_formats),
        "source": spec.source_url,
        "recommended": spec.recommended,
        "license": spec.license,
        "commercial_allowed": spec.commercial_allowed,
        "license_conditions": list(spec.license_conditions),
        # The typed capability block (abstractmusic.capabilities.MusicModelCapabilities.to_dict()).
        "capabilities": capabilities,
        "metadata": {
            # Repeated here: AbstractCore keeps only `metadata` (as raw_metadata) of a model record.
            "capabilities": capabilities,
            "provider": spec.provider,
            "backend_kind": backend_kind,
            "backend_kinds": list(spec.backend_kinds),
            "dependency_extra": spec.dependency_extra,
            "installed": installed,
            "cached": cached,
            # Unknown stays None (null), never False: from the registry's derived view of the block.
            "supports_lyrics": spec.raw.get("supports_lyrics"),
            "supports_negative_prompt": spec.raw.get("supports_negative_prompt"),
            "supports_guidance_scale": spec.raw.get("supports_guidance_scale"),
            "max_duration_s": spec.max_duration_s,
            "sample_rate_hz": spec.sample_rate_hz,
            "official_8bit_available": bool(spec.official_8bit_available),
            "preferred_precision": spec.preferred_precision,
        },
    }


def _spec_tasks(spec: MusicModelSpec) -> List[str]:
    return list(spec.effective_tasks)


def _capabilities_dict(spec: MusicModelSpec) -> Optional[Dict[str, Any]]:
    return spec.capabilities.to_dict() if spec.capabilities is not None else None


def _configured_diffusers_model_record(
    owner: Any,
    *,
    backend_id: str,
    task: Optional[str],
    installed: Optional[bool],
    cached: Optional[bool],
) -> Optional[Dict[str, Any]]:
    model_id = _owner_cfg(owner, "music_model_id")
    if not model_id:
        return None
    task_s = _normalize_task(task) or "text_to_audio"
    # The generic Diffusers backend's own block: what its code does with any checkpoint.
    capabilities = default_registry().generic_capabilities("diffusers").to_dict()
    return {
        "model_id": str(model_id),
        "provider_id": "diffusers",
        "capability": "music",
        "tasks": [task_s],
        "modalities": ["text", "audio"],
        "local": True,
        "remote": False,
        "status": "configured",
        "backend_id": backend_id,
        "routed_model": str(model_id),
        "formats": list(capabilities["output"]["formats"]),
        "source": f"https://huggingface.co/{model_id}" if "/" in str(model_id) else None,
        "recommended": False,
        "capabilities": capabilities,
        "metadata": {
            "capabilities": capabilities,
            "provider": "diffusers",
            "backend_kind": "diffusers",
            "backend_kinds": ["diffusers"],
            "dependency_extra": "diffusers",
            "installed": installed,
            "cached": cached,
        },
    }


def _music_plan_json_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "prompt": {"type": "string"},
            "lyrics": {"type": ["string", "null"]},
            "vocal_language": {"type": ["string", "null"]},
            "bpm": {"type": ["integer", "null"], "minimum": 20, "maximum": 300},
            "keyscale": {"type": ["string", "null"]},
            "timesignature": {"type": ["string", "null"]},
            "positive_styles": {"type": "array", "items": {"type": "string"}},
            "negative_styles": {"type": "array", "items": {"type": "string"}},
            "instrumental": {"type": "boolean"},
            "enhanced_prompt": {"type": "boolean"},
            "structured_prompt": {"type": "boolean"},
            "generated_lyrics": {"type": "boolean"},
            "generated_fields": {"type": "array", "items": {"type": "string"}},
            "warnings": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": ["number", "null"], "minimum": 0.0, "maximum": 1.0},
            "composition_plan": {"type": ["object", "null"], "additionalProperties": True},
        },
        "required": ["prompt"],
    }


def _targets_minimax_music3(request_dict: Dict[str, Any]) -> bool:
    backend = str(request_dict.get("backend") or "").strip().lower()
    model_id = str(request_dict.get("model_id") or "").strip().lower()
    return backend.endswith("minimax-music3") or model_id in {known.lower() for known in _MINIMAX_MUSIC3_IDS}


_MINIMAX_PLANNER_RULES = (
    "This request targets MiniMax-Music3, which follows its caption literally: do NOT infer or add a BPM, key, "
    "scale, time signature, genre, vocalist gender or timbre, or instruments the user did not state. Keep the "
    "user's description as the prompt (you may tidy wording), leave bpm, keyscale and timesignature null unless "
    "the request gives them, and write lyrics only when lyrics are 'auto' or auto_lyrics is true, in the "
    "requested vocal_language."
)


def _planner_system_prompt(request_dict: Optional[Dict[str, Any]] = None) -> str:
    if request_dict is not None and _targets_minimax_music3(request_dict):
        return (
            "You are a music planning service for a local text-to-music backend. Return only structured fields "
            "for the audio model. " + _MINIMAX_PLANNER_RULES
        )
    return (
        "You are a music planning service for a local text-to-music backend. "
        "Return only structured fields for the audio model. Create an original, highly specific music caption "
        "from the user's request; infer useful BPM, key/scale, time signature, instrumental intent, "
        "and optional lyrics only when requested. When the user specifies instruments, vocalist traits, "
        "or production style, include concise tag-style hints in positive_styles / negative_styles. "
        "For references to named games, films, artists, or songs, "
        "translate the reference into generic musical traits instead of claiming exact imitation. "
        "Favor clear rhythmic structure, instrumentation, section movement, and continuity constraints."
    )


def _planner_user_prompt(request_dict: Dict[str, Any]) -> str:
    if _targets_minimax_music3(request_dict):
        return (
            "Create an AbstractMusic prompt plan as JSON for this request.\n"
            "Preserve explicit lyrics unless they are 'auto'. If instrumental is true, set lyrics to "
            "'[Instrumental]'. " + _MINIMAX_PLANNER_RULES + "\n\n"
            f"Request JSON:\n{json.dumps(request_dict, ensure_ascii=True, sort_keys=True)}"
        )
    return (
        "Create an AbstractMusic prompt plan as JSON for this request.\n"
        "Preserve explicit lyrics unless they are 'auto'. If instrumental is true or the request is clearly "
        "game/action background music, set lyrics to '[Instrumental]'. For long durations, include a concise "
        "section plan in the prompt and avoid empty gaps or long fade-outs. "
        "Use positive_styles / negative_styles for short comma-style tags (instruments, vocalist traits, mixing notes).\n\n"
        f"Request JSON:\n{json.dumps(request_dict, ensure_ascii=True, sort_keys=True)}"
    )


def _object_to_mapping(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return dict(dumped)
    as_dict = getattr(value, "dict", None)
    if callable(as_dict):
        dumped = as_dict()
        if isinstance(dumped, dict):
            return dict(dumped)
    return None


def _extract_text_result_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    for name in ("text", "content", "output_text", "response", "message"):
        item = getattr(value, name, None)
        if isinstance(item, str) and item.strip():
            return item
    if isinstance(value, dict):
        for name in ("text", "content", "output_text", "response", "message"):
            item = value.get(name)
            if isinstance(item, str) and item.strip():
                return item
    return str(value or "")


def _parse_json_object_text(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        parsed = json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise TypeError("host text planner JSON output must be an object")
    return dict(parsed)


class _CoreTextServiceMusicPlanner:
    """Adapter from AbstractCore's narrow host text service to MusicPromptPlan mappings."""

    def __init__(self, service: Any) -> None:
        self._service = service

    def create_plan(self, request: Any) -> Dict[str, Any]:
        request_dict = request.to_dict() if hasattr(request, "to_dict") else dict(request)
        prompt = _planner_user_prompt(dict(request_dict))
        system_prompt = _planner_system_prompt(dict(request_dict))
        metadata = {
            "capability": "music",
            "task": "text_planning",
            "backend": str(request_dict.get("backend") or ""),
            "model_id": str(request_dict.get("model_id") or ""),
        }

        generate_structured = getattr(self._service, "generate_structured", None)
        structured_error: Optional[Exception] = None
        if callable(generate_structured):
            try:
                value = _call_host_text_method(
                    generate_structured,
                    prompt,
                    {
                        "json_schema": _music_plan_json_schema(),
                        "system_prompt": system_prompt,
                        "purpose": "abstractmusic.text_planning",
                        "metadata": metadata,
                    },
                )
                mapping = _object_to_mapping(value)
                if mapping is not None:
                    return self._finalize_mapping(mapping, value)
                mapping = _parse_json_object_text(_extract_text_result_text(value))
                return self._finalize_mapping(mapping, value)
            except Exception as exc:
                structured_error = exc

        generate_text = getattr(self._service, "generate_text", None)
        retry_note = (
            [f"host_structured_planning_failed:{type(structured_error).__name__}; planned with generate_text"]
            if structured_error is not None
            else []
        )
        if not callable(generate_text):
            if structured_error is not None:
                raise structured_error
            raise TypeError("host text generation service must expose generate_structured(...) or generate_text(...)")
        value = _call_host_text_method(
            generate_text,
            prompt,
            {
                "system_prompt": system_prompt,
                "max_output_tokens": 900,
                "temperature": 0.2,
                "purpose": "abstractmusic.text_planning",
                "metadata": metadata,
            },
        )
        mapping = _parse_json_object_text(_extract_text_result_text(value))
        out = self._finalize_mapping(mapping, value)
        if retry_note:
            # The same host planner through its other method: recorded, never silent.
            out["warnings"] = [*list(out.get("warnings") or ()), *retry_note]
        return out

    @staticmethod
    def _finalize_mapping(mapping: Dict[str, Any], raw_value: Any) -> Dict[str, Any]:
        out = dict(mapping)
        out.setdefault("planner_backend", "abstractcore-host-text-service")
        model = _lookup_key_or_attr(raw_value, "model", "model_id", "provider_model")
        if isinstance(model, str) and model.strip():
            out.setdefault("planner_model", model.strip())
        if not out.get("generated_fields"):
            out["generated_fields"] = [
                key
                for key in (
                    "prompt",
                    "lyrics",
                    "bpm",
                    "keyscale",
                    "timesignature",
                    "vocal_language",
                    "positive_styles",
                    "negative_styles",
                )
                if out.get(key) not in (None, "", [])
            ]
        return out


def _requested_seconds(duration_s: Any, seconds: Any) -> Optional[float]:
    """The requested length: `seconds` (agent/tool vocabulary) or `duration_s` (engine).
    A value that is not a positive number, or two that disagree, is a refused request
    (`MusicRequestError`, which AbstractCore answers 400), never a failed generation."""

    values = []
    for name, raw in (("duration_s", duration_s), ("seconds", seconds)):
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if isinstance(raw, bool):
            raise MusicRequestError(f"{name} must be a number of seconds, got {raw!r}.", named_by_source=name)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise MusicRequestError(f"{name} must be a number of seconds, got {raw!r}.", named_by_source=name) from None
        if not math.isfinite(value) or value <= 0:
            raise MusicRequestError(f"{name} must be a positive number of seconds, got {raw!r}.", named_by_source=name)
        values.append(value)
    if len(values) == 2 and values[0] != values[1]:
        raise MusicRequestError(f"seconds ({values[1]:g}) and duration_s ({values[0]:g}) disagree; send one.")
    return values[0] if values else None


class GeneratedAudioBytes(bytes):
    """The audio as `bytes` (what AbstractCore's MusicCapability.t2m returns without an
    artifact store) that also says what ran: `.metadata` (backend, model_id, device,
    notes, ...) and `.mime_type`."""

    def __new__(cls, data: bytes, *, metadata: Optional[Dict[str, Any]] = None, mime_type: str = "audio/wav"):
        obj = super().__new__(cls, bytes(data))
        obj.metadata = dict(metadata or {})
        obj.mime_type = str(mime_type or "")
        return obj


def _backend_named_by(name: str) -> Optional[str]:
    """The AbstractMusic backend id a preference names: a backend id or kind (any case,
    `_`/`-`, spaces, with or without `abstractmusic:`), a CLI alias (minimax, music3, ...),
    or a registry model id (its backend). None when it names none of ours."""

    text = str(name or "").strip()
    if not text:
        return None
    spec = None
    for candidate in default_registry().list_models():
        if candidate.id.lower() == text.lower():
            spec = candidate
            break
    if spec is not None:
        return _backend_id_for_spec(spec)
    key = text.lower().replace("_", "-")
    if key.startswith("abstractmusic:"):
        key = key.split(":", 1)[1].strip()
    if f"abstractmusic:{key}" in _BACKEND_ID_TO_KIND:
        return f"abstractmusic:{key}"
    from ..cli import BACKEND_ALIASES

    kind = BACKEND_ALIASES.get(key, key)
    return _BACKEND_KIND_TO_ID.get(kind)


def _split_qualified_model(text: str) -> Optional[Tuple[str, str]]:
    """("abstractmusic:<backend>", "<org>/<model>") for a backend-qualified model id such as
    "minimax-music3/MiniMaxAI/MiniMax-Music3"; None for a plain Hugging Face id (one slash)."""

    parts = str(text or "").strip().split("/")
    if len(parts) < 3:
        return None
    backend_id = _backend_named_by(parts[0])
    if backend_id is None:
        return None
    return backend_id, "/".join(parts[1:])


def _same_model(requested: str, running: Optional[str], kind: str) -> bool:
    """The request names the model this capability runs (its id, or the registry id of it)."""

    if not running:
        return False
    if requested == running:
        return True
    spec = _registry_spec_or_none(requested)
    if spec is None or kind not in {str(k) for k in spec.backend_kinds}:
        return False
    # Remote APIs report their own short name ("music_v1" for elevenlabs/music_v1).
    return spec.id.split("/", 1)[-1] == running


_NO_SWITCH_YET = object()

# `scope` of a local residency record. AbstractCore's residency records know "process" (a model
# shared by the whole process) and "remote"; a local model here belongs to ONE capability
# instance (two instances of a backend in one process hold two copies: backlog 0098), a scope that
# vocabulary has no value for, so the field is null rather than a claim that is not true.
_LOCAL_RESIDENCY_SCOPE = None


class _AbstractMusicCapabilityBase:
    """Shared capability wrapper (handles ArtifactStore persistence)."""

    #: Metadata of the last generation (backend, model, device, notes): see F4.
    last_metadata: Optional[Dict[str, Any]] = None
    #: True for a backend that loads whatever checkpoint it is given (Diffusers).
    _runs_any_checkpoint = False

    def __init__(self, owner: Any, *, registry: Any = None) -> None:
        self._owner = owner
        # The AbstractCore registry that built this capability (None when built directly):
        # read only for the host's stated music preference (see _refuse_unresolved_preference).
        self._core_registry = registry
        self._backend = None
        self._text_planner = None
        self._state_lock = threading.RLock()
        # Held from the choice of a request's model to the end of its generation, so that a
        # second request can never replace the checkpoint the first one is about to run.
        self._model_use_lock = threading.RLock()
        # The model this capability runs when a request names none: _NO_SWITCH_YET until a
        # request has named another one; then the model that was resident before (None when
        # the capability has no model of its own, as Diffusers without a configured one).
        self._own_model: Any = _NO_SWITCH_YET
        # During a switch, until the new checkpoint starts loading: (the backend that holds the
        # previous checkpoint, `_own_model` before the switch). See `_begin_switch`.
        self._switch_from: Optional[Tuple[Any, Any]] = None
        # What the backend cannot say about what it holds (how it was loaded, when, last used),
        # by load id. Annotation only: whether a model is loaded is always the backend's answer.
        self._load_notes: Dict[str, Dict[str, Any]] = {}

    def _residency_kind(self) -> str:
        return str(_selected_backend_kind(str(getattr(self, "backend_id", ""))) or "").strip()

    def _configured_duration(self) -> Optional[float]:
        """The length the host configured for this backend (`music_<backend>_duration_s`, else
        the shared `music_duration_s`); None when it set none."""

        kind = self._residency_kind()
        if kind not in _BACKEND_PREFIX:
            return None
        return _float_setting(self._owner, kind, "duration_s", None)

    def _refuse_configured_duration_the_model_cannot_make(self, value: float) -> None:
        """A host-configured length outside what the selected model makes is the HOST's
        refusal (`MusicConfigError`, named by the config key), not a request the caller never
        made; the model's own check would otherwise blame "requested"."""

        caps = self._get_backend().get_capabilities()
        block = getattr(caps, "model_capabilities", None)
        if block is None:
            return
        output = block.output
        problem = None
        if output.duration_set_s is not None and value not in output.duration_set_s:
            problem = f"makes {', '.join(f'{v:g}' for v in output.duration_set_s)} s"
        elif output.max_duration_s is not None and value > output.max_duration_s:
            problem = f"makes at most {output.max_duration_s:g} s"
        elif output.min_duration_s is not None and value < output.min_duration_s:
            problem = f"makes at least {output.min_duration_s:g} s"
        if problem is None:
            return
        _value, source = _setting(self._owner, self._residency_kind(), "duration_s")
        raise MusicConfigError(
            f"{source}={value:g}: {getattr(caps, 'model_id', 'the selected model')} {problem}. "
            "Change the key, or give the request its own length (seconds).",
            named_by_source=_config_key(str(source)),
        )

    def _residency_is_remote(self) -> bool:
        return self._residency_kind() in {"acemusic", "elevenlabs"}

    def _residency_model_id(self) -> Optional[str]:
        backend = self._get_backend()
        caps = None
        get_caps = getattr(backend, "get_capabilities", None)
        if callable(get_caps):
            caps = get_caps()  # a failure is an error, never "no model"
        model_id = getattr(caps, "model_id", None) if caps is not None else None
        if isinstance(model_id, str) and model_id.strip():
            return model_id.strip()
        configured = _owner_cfg(self._owner, "music_model_id")
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
        return None

    def _load_id(self, *, provider: str, model: Optional[str]) -> str:
        model_s = str(model or "").strip()
        provider_s = str(provider or "").strip()
        if not provider_s:
            return model_s
        return f"{provider_s}/{model_s}" if model_s else provider_s

    def _backend_loaded_state(self, backend: Any) -> Optional[Dict[str, Any]]:
        """What `backend` holds in memory now, in its own words (`loaded_state()`): None when it
        holds nothing (also in a memory mode that keeps nothing between generations)."""

        report = getattr(backend, "loaded_state", None)
        if not callable(report):
            raise AbstractMusicError(
                f"{type(backend).__name__} does not report what it holds in memory (it has no loaded_state()): "
                "what this capability has loaded cannot be listed."
            )
        state = report()
        return dict(state) if isinstance(state, dict) else None

    def _own_task(self, model: Optional[str] = None) -> Optional[str]:
        """The task `model` runs when a request names none, by the one rule
        (`MusicManager.resolved_task`): for this capability's own model (None, or the one it
        runs) through its manager; for another registry model from its block. None when the
        model is unknown here or does several tasks and none is `text_to_music`: a residency
        record then carries no task, never a constant."""

        model_s = str(model or "").strip()
        kind = self._residency_kind()
        if not model_s or (self._backend is not None and _same_model(model_s, self._residency_model_id(), kind)):
            task = self._make_manager().resolved_task(None)[0]
        else:
            spec = _registry_spec_or_none(_split_qualified_model(model_s)[1] if _split_qualified_model(model_s) else model_s)
            if spec is None or spec.capabilities is None:
                return None
            task = resolve_task(None, spec.capabilities, None)[0]
        return str(task) or None

    def _loaded_record(self, state: Dict[str, Any]) -> Dict[str, Any]:
        kind = self._residency_kind()
        model_id = str(state.get("model") or "").strip() or None
        load_id = self._load_id(provider=kind, model=model_id)
        with self._state_lock:
            note = dict(self._load_notes.get(load_id, {}))
        record: Dict[str, Any] = {
            "task": note.get("task") or None,
            "provider": kind or None,
            "model": model_id,
            "load_id": load_id,
            "backend_kind": kind or None,
            "scope": _LOCAL_RESIDENCY_SCOPE,
            "state": "resident",
            "resident": True,
            "loaded": True,
            "unloadable": True,
            # explicit_preload: a residency load; generation: kept in memory after a generation.
            "source": str(note.get("source") or "generation"),
            "loaded_at": note.get("loaded_at"),
            "last_used_at": note.get("last_used_at"),
            "error": None,
        }
        for key in ("size_bytes", "active_memory_bytes", "active_memory_scope", "memory_mode", "runtime", "device", "components"):
            if state.get(key) is not None:
                record[key] = state[key]
        return record

    def _resident_backends(self) -> List[Tuple[Any, Dict[str, Any]]]:
        """(backend, record) for each checkpoint this capability's backends hold in memory now,
        as the backends report it (during a switch, also the previous one until it is released)."""

        if self._residency_is_remote():
            return []
        with self._state_lock:
            backends = [self._backend] + ([self._switch_from[0]] if self._switch_from is not None else [])
        out = []
        for backend in backends:
            if backend is None:
                continue  # nothing built: nothing loaded
            state = self._backend_loaded_state(backend)
            if state is not None:
                out.append((backend, self._loaded_record(state)))
        return out

    def _resident_records(self) -> List[Dict[str, Any]]:
        return [record for _backend, record in self._resident_backends()]

    def _note_load(self, *, task: Optional[str], source: str) -> None:
        """Annotate the current model's load id (how it was loaded, when, last used)."""

        if self._residency_is_remote():
            return
        load_id = self._load_id(provider=self._residency_kind(), model=self._residency_model_id())
        now = time.time()
        with self._state_lock:
            note = self._load_notes.setdefault(load_id, {"loaded_at": now, "source": source, "task": str(task or "") or None})
            if source == "explicit_preload":
                note["source"] = source
            note["last_used_at"] = now

    def _failed_load_record(self, task: Optional[str], error: Dict[str, Any]) -> Dict[str, Any]:
        kind = self._residency_kind()
        model_id = self._residency_model_id()
        return {
            "task": str(task or "") or None,
            "provider": kind or None,
            "model": model_id,
            "load_id": self._load_id(provider=kind, model=model_id),
            "backend_kind": kind or None,
            "scope": _LOCAL_RESIDENCY_SCOPE,
            "state": "failed",
            "resident": False,
            "loaded": False,
            "unloadable": False,
            "source": "explicit_preload",
            "loaded_at": None,
            "last_used_at": None,
            "error": error,
        }

    def load_resident_model(self, request: Any) -> Dict[str, Any]:
        payload = dict(request) if isinstance(request, dict) else {}
        # The task as named; none named: the model's own (`_own_task`), resolved once the model
        # is settled (`_preload_own`); None where it has no single one.
        task = _normalize_task(payload.get("task")) or None
        kind = self._residency_kind()
        if self._residency_is_remote():
            return {
                "task": task or self._own_task(),
                "provider": kind or None,
                "model": self._residency_model_id(),
                "load_id": self._load_id(provider=kind, model=self._residency_model_id()),
                "backend_kind": kind or None,
                "scope": "remote",
                "state": "stateless",
                "resident": False,
                "loaded": False,
                "unloadable": False,
                "source": "remote_stateless",
                "loaded_at": None,
                "last_used_at": None,
                "error": None,
                "loaded_new": False,
            }

        model = str(payload.get("model") or "").strip()
        # A load that names its model loads THAT model (or is refused, naming the backend that
        # runs it), never this capability's current one in its place. A load waits for no
        # running generation: one in progress is `in_use`. Holding the lock, the load decides
        # `loaded_new` (this call loaded the weights) against the same state it loads into.
        if not self._model_use_lock.acquire(blocking=False):
            model = model or self._residency_model_id() or ""
            return {
                "task": task or self._own_task(model),
                "provider": kind or None,
                "model": model,
                "load_id": self._load_id(provider=kind, model=model),
                "backend_kind": kind or None,
                "scope": _LOCAL_RESIDENCY_SCOPE,
                "state": "failed",
                "resident": False,
                "loaded": False,
                "unloadable": True,
                "source": "explicit_preload",
                "loaded_at": None,
                "last_used_at": None,
                "error": {"code": "in_use", "message": "A generation is running on this backend; load the model when it ends."},
                "loaded_new": False,
            }
        ok = False
        try:
            if model:
                # A refused load (another backend's model, weights not here) leaves the resident model.
                self._use_requested_model(model)
            record = self._preload_own(task)
            ok = record.get("state") == "resident"
            return record
        finally:
            try:
                self._settle_switch(ok)
            finally:
                self._model_use_lock.release()

    def _preload_own(self, task: Optional[str]) -> Dict[str, Any]:
        """Load this capability's current model (the caller holds `_model_use_lock`). The answer's
        `loaded_new` says whether THIS call loaded the weights (false: already resident)."""

        backend = self._get_backend()
        if not task:
            task = self._own_task()  # the model's own task
        already_resident = self._backend_loaded_state(backend) is not None
        preload = getattr(backend, "preload", None)
        try:
            if callable(preload):
                preload()
        except Exception as exc:
            # Nothing was loaded: the answer says so (state `failed`, not loaded), with the
            # error's own refusal contract (`request_refused`, `named_by`) so a host tells
            # "the weights are not on this machine" from a failed load.
            refused = getattr(exc, "request_refused", False) is True
            error: Dict[str, Any] = {
                "code": "weights_missing" if isinstance(exc, ModelWeightsMissingError) else "load_failed",
                "message": str(exc),
                "type": type(exc).__name__,
                "request_refused": refused,
            }
            if refused and getattr(exc, "named_by", None):
                error["named_by"] = exc.named_by
                error["named_by_source"] = getattr(exc, "named_by_source", None)
            return {**self._failed_load_record(task, error), "loaded_new": False}
        state = self._backend_loaded_state(backend)
        if state is None:
            # The backend loaded and kept nothing (MiniMax-Music3 in staged memory mode reloads
            # its components on every generation): nothing is resident, and the answer says so.
            record = self._failed_load_record(task, {
                "code": "not_kept_resident",
                "message": f"{type(backend).__name__} keeps no weights in memory between generations "
                "(its memory mode); nothing is resident.",
            })
            record["state"] = "not_resident"
            record["loaded_new"] = False
            return record
        self._note_load(task=task, source="explicit_preload")
        return {**self._loaded_record(state), "loaded_new": not already_resident}

    def list_loaded_models(self, filters: Any | None = None) -> List[Dict[str, Any]]:
        """What this capability's backend holds in memory NOW, asked of the backend itself
        (`loaded_state()`): after a generation that kept its model resident it is listed;
        after an unload, or in a memory mode that keeps nothing between generations, it is not."""

        filter_map = dict(filters) if isinstance(filters, dict) else {}
        wanted_load_id = str(filter_map.get("load_id") or filter_map.get("id") or "").strip() or None
        wanted_provider = str(filter_map.get("provider") or filter_map.get("backend_kind") or "").strip() or None
        wanted_model = str(filter_map.get("model") or "").strip() or None
        wanted_resident = filter_map.get("resident")

        out: List[Dict[str, Any]] = []
        for record in self._resident_records():
            if wanted_load_id and str(record.get("load_id") or "") != wanted_load_id:
                continue
            if wanted_provider and str(record.get("provider") or "") != wanted_provider:
                continue
            if wanted_model and str(record.get("model") or "") != wanted_model:
                continue
            if wanted_resident is not None and bool(record.get("resident")) is not bool(wanted_resident):
                continue
            out.append(record)

        out.sort(key=lambda item: (str(item.get("provider") or ""), str(item.get("model") or "")))
        return out

    def list_resident_models(self, filters: Any | None = None) -> List[Dict[str, Any]]:
        filter_map = dict(filters) if isinstance(filters, dict) else {}
        filter_map["resident"] = True
        return self.list_loaded_models(filter_map)

    def unload_resident_model(self, request: Any) -> Dict[str, Any]:
        payload = dict(request) if isinstance(request, dict) else {}
        load_id = str(payload.get("load_id") or payload.get("id") or "").strip()
        provider = str(payload.get("provider") or payload.get("backend_kind") or "").strip()
        model = str(payload.get("model") or "").strip()

        # The lock first, then the look, then the act: a switch cannot land between seeing which
        # model is resident and releasing it, so the answer is for the model actually released.
        locked = self._model_use_lock.acquire(blocking=False)
        try:
            if not load_id:
                kind = self._residency_kind()
                model_id = self._residency_model_id()
                if provider or model:
                    load_id = self._load_id(provider=(provider or kind), model=(model or model_id))
                else:
                    load_id = self._load_id(provider=kind, model=model_id)

            found = next(((b, r) for b, r in self._resident_backends() if r.get("load_id") == load_id), None)
            if found is None:
                # The named model is not resident (another may be): nothing is released.
                return {
                    "task": _normalize_task(payload.get("task")) or self._own_task(model or None),
                    "provider": provider or self._residency_kind() or None,
                    "model": model or self._residency_model_id(),
                    "load_id": load_id or None,
                    "backend_kind": provider or self._residency_kind() or None,
                    "scope": "remote" if self._residency_is_remote() else _LOCAL_RESIDENCY_SCOPE,
                    "state": "not_loaded",
                    "resident": False,
                    "loaded": False,
                    "unloadable": not self._residency_is_remote(),
                    "source": None,
                    "loaded_at": None,
                    "last_used_at": None,
                    "error": None,
                }
            backend, existing = found
            if not locked:
                # A generation is running on this checkpoint: it is not dropped under it.
                existing["state"] = "failed"
                existing["error"] = {"code": "in_use", "message": "A generation is running on this model; unload it when it ends."}
                return dict(existing)

            unload = getattr(backend, "unload", None)
            try:
                if callable(unload):
                    unload()
                still = self._backend_loaded_state(backend)
            except Exception as exc:
                existing["state"] = "failed"
                existing["error"] = {"code": "unload_failed", "message": str(exc)}
                return dict(existing)
            if still is not None:
                existing["state"] = "failed"
                existing["error"] = {"code": "unload_failed", "message": f"{type(backend).__name__} still holds the model after unload()."}
                return dict(existing)

            with self._state_lock:
                self._load_notes.pop(load_id, None)
                if backend is self._backend:
                    # Drop cached backend instance so the next call is forced to reload: the next
                    # request that names no model runs this capability's own model again.
                    self._backend = None
                    self._own_model = _NO_SWITCH_YET
        finally:
            if locked:
                self._model_use_lock.release()
        return {
            "task": existing.get("task"),
            "provider": existing.get("provider"),
            "model": existing.get("model"),
            "load_id": existing.get("load_id"),
            "backend_kind": existing.get("backend_kind"),
            "scope": _LOCAL_RESIDENCY_SCOPE,
            "state": "unloaded",
            "resident": False,
            "loaded": False,
            "unloadable": True,
            "source": existing.get("source"),
            "loaded_at": None,
            "last_used_at": existing.get("last_used_at"),
            "error": None,
        }

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        # Injection hook (tests / advanced embedding). A host factory that fails is an
        # error: the package's own backend (a remote one for ACE Music) never stands in.
        cfg = getattr(self._owner, "config", None)
        if isinstance(cfg, dict):
            inst = cfg.get("music_backend_instance")
            if inst is not None:
                self._backend = inst
                return self._backend
            factory = cfg.get("music_backend_factory")
            if callable(factory):
                self._backend = factory(self._owner)
                return self._backend

        raise NotImplementedError

    def _get_text_planner(self):
        if self._text_planner is not None:
            return self._text_planner
        mode = self._get_text_planner_mode().strip().lower()
        if mode in {"0", "false", "no", "none", "off", "raw"}:
            return None
        # F8: a configured planner that cannot be built is an error in every mode; only
        # "no planner configured" lets `auto` choose the deterministic one.
        cfg = getattr(self._owner, "config", None)
        if isinstance(cfg, dict):
            inst = cfg.get("music_text_planner")
            if inst is None:
                inst = cfg.get("music_text_planner_instance")
            if inst is not None:
                self._text_planner = inst
                return self._text_planner
            factory = cfg.get("music_text_planner_factory")
            if callable(factory):
                self._text_planner = factory(self._owner)
                return self._text_planner
        service = _get_host_text_generation_service(self._owner)
        if service is not None:
            self._text_planner = _CoreTextServiceMusicPlanner(service)
            return self._text_planner
        return None

    def _get_text_planner_mode(self) -> str:
        return (
            _owner_cfg(self._owner, "music_text_planner_mode")
            or "auto"
        )

    def _make_manager(self) -> MusicManager:
        # Keep capability execution predictable: always generate locally in-process
        # and let the capability layer handle ArtifactStore persistence (run_id/tags/metadata).
        return MusicManager(
            backend=self._get_backend(),
            store=None,
            text_planner=self._get_text_planner(),
            text_planner_mode=self._get_text_planner_mode(),
        )

    def _remote_self_hosted(self, backend_kind: str) -> bool:
        """The host configured its own server for a remote API (not the retired hosted URL)."""

        prefix = _REMOTE_CONFIG_PREFIX.get(str(backend_kind or "").strip())
        base_url = _owner_cfg(self._owner, f"{prefix}_base_url") if prefix else None
        if not base_url:
            return False
        hosted = ACEMUSIC_HOSTED_BASE_URL if backend_kind == "acemusic" else None
        return hosted is None or base_url.rstrip("/") != hosted.rstrip("/")

    def _remote_health_endpoint(self, backend_kind: str) -> Optional[RemoteEndpoint]:
        """Return the probe endpoint for a remote provider, or None when unconfigured.

        Discovery reads configuration, never a backend instance: it answers for
        every provider, not just the selected one. Host config gives the base URL;
        the API key is host config or the credential environment variable.
        """

        kind = str(backend_kind or "").strip()
        prefix = _REMOTE_CONFIG_PREFIX.get(kind)
        if prefix is None:
            return None
        if kind == "acemusic":
            from ..backends.acemusic import AceMusicBackendConfig as ConfigClass

            credential = "ACEMUSIC_API_KEY"
        else:
            from ..backends.elevenlabs_music import ElevenLabsMusicBackendConfig as ConfigClass

            credential = "ELEVENLABS_API_KEY"
        settings: Dict[str, Any] = {"api_key": _owner_cfg(self._owner, f"{prefix}_api_key") or _env(credential)}
        base_url = _owner_cfg(self._owner, f"{prefix}_base_url")
        if base_url:
            settings["base_url"] = base_url
        return ConfigClass(**settings).health_endpoint()

    def _provider_states(self, *, task: Optional[str] = None) -> Dict[str, _ProviderState]:
        """Resolve what every provider can do on this machine, right now.

        Local providers are answered from the filesystem (are the weights here?)
        and remote providers from one parallel round of short HTTP probes. No
        model runtime is imported and no weights are read.
        """

        specs_by_kind: Dict[str, List[MusicModelSpec]] = {}
        unrunnable_by_kind: Dict[str, List[MusicModelSpec]] = {}
        for spec in self._registry_models(task=task):
            backend_kind = _registered_backend_kind_for_spec(spec)
            if not backend_kind:
                continue
            if _model_status_is_runnable(spec.status):
                specs_by_kind.setdefault(backend_kind, []).append(spec)
            else:
                # Kept for provider_details: catalog knowledge with a reason,
                # never offered as runnable.
                unrunnable_by_kind.setdefault(backend_kind, []).append(spec)

        retired: Dict[str, List[MusicModelSpec]] = {}
        for kind in [k for k in unrunnable_by_kind if k in _REMOTE_BACKEND_KINDS and k not in specs_by_kind]:
            # A remote API whose hosted endpoint is retired (ACE Music): the record still
            # describes the protocol, so a self-hosted server the host configured is probed
            # like any provider; the hosted URL is reported retired, never probed or usable.
            if self._remote_self_hosted(kind):
                specs_by_kind[kind] = list(unrunnable_by_kind.pop(kind))
            else:
                retired[kind] = list(unrunnable_by_kind.pop(kind))

        endpoints: Dict[str, RemoteEndpoint] = {}
        for kind in specs_by_kind:
            if kind not in _REMOTE_BACKEND_KINDS:
                continue
            endpoint = self._remote_health_endpoint(kind)
            if endpoint is not None:
                endpoints[kind] = endpoint
        probes = probe_endpoints(endpoints) if endpoints else {}

        states: Dict[str, _ProviderState] = {}
        for kind, specs in specs_by_kind.items():
            if kind in _REMOTE_BACKEND_KINDS:
                states[kind] = self._remote_provider_state(kind, specs, probes.get(kind))
            else:
                states[kind] = self._local_provider_state(
                    kind, specs, unrunnable=unrunnable_by_kind.get(kind, [])
                )

        for kind, specs in retired.items():
            states[kind] = _ProviderState(
                backend_kind=kind,
                provider_id=_provider_id_for_backend_kind(kind),
                backend_id=str(_BACKEND_KIND_TO_ID.get(kind) or ""),
                remote=True,
                installed=True,
                configured=False,
                usable=False,
                status="retired",
                detail=ACEMUSIC_NOTE if kind == "acemusic" else "the hosted endpoint is retired",
                models=(),
                known_models=tuple(specs),
            )

        if "diffusers" not in states:
            # A user-configured checkpoint has no registry entry; a registry-derived
            # diffusers provider, if one ever exists, is the more informative answer.
            diffusers_state = self._configured_diffusers_state()
            if diffusers_state is not None:
                states["diffusers"] = diffusers_state
        return states

    def _remote_provider_state(
        self,
        backend_kind: str,
        specs: List[MusicModelSpec],
        probe: Optional[Any],
    ) -> _ProviderState:
        configured = probe is not None
        if probe is None:
            status, detail, usable = "not-configured", "no API key configured", False
        else:
            status, detail, usable = probe.status, probe.detail, probe.usable
        return _ProviderState(
            backend_kind=backend_kind,
            provider_id=_provider_id_for_backend_kind(backend_kind),
            backend_id=str(_BACKEND_KIND_TO_ID.get(backend_kind) or ""),
            remote=True,
            installed=True,
            configured=configured,
            usable=usable,
            status=status,
            detail=detail,
            models=tuple(specs) if usable else (),
            known_models=tuple(specs),
            latency_ms=getattr(probe, "latency_ms", None),
        )

    def _local_provider_state(
        self,
        backend_kind: str,
        specs: List[MusicModelSpec],
        *,
        unrunnable: Optional[List[MusicModelSpec]] = None,
    ) -> _ProviderState:
        installed_by_extra: Dict[str, Optional[bool]] = {}
        runnable: List[MusicModelSpec] = []
        for spec in specs:
            extra = str(spec.dependency_extra or "")
            if extra not in installed_by_extra:
                installed_by_extra[extra] = _runtime_installed(spec.dependency_extra)
            if installed_by_extra[extra] is True:
                runnable.append(spec)

        installed_values = [value for value in installed_by_extra.values() if value is not None]
        installed = any(installed_values) if installed_values else None
        # Presence is checked for the whole catalog — including checkpoints the
        # backend cannot load — so the "why is nothing usable" answer can point
        # at an incompatible cached checkpoint instead of denying its existence.
        known = tuple([*specs, *(unrunnable or [])])
        present = (
            cached_model_ids((spec.id for spec in known), snapshot_checks=_SNAPSHOT_CHECKS) if known else frozenset()
        )
        models = tuple(spec for spec in runnable if spec.id in present)

        if installed is not True:
            status, detail = "not-installed", "runtime dependencies are not installed"
        elif not models:
            cached_unrunnable = sorted(
                spec.id for spec in (unrunnable or []) if spec.id in present
            )
            if cached_unrunnable:
                status = "no-loadable-weights"
                detail = (
                    "the only cached checkpoints use a repository layout this backend cannot "
                    f"load ({', '.join(cached_unrunnable)}); download a Diffusers-layout variant"
                )
            else:
                status, detail = "no-local-weights", "no model weights found in the Hugging Face cache"
                problems = _snapshot_problems([spec.id for spec in specs], present)
                if problems:
                    detail = "cached weights are not runnable: " + "; ".join(problems)
        else:
            status, detail = "available", ""

        return _ProviderState(
            backend_kind=backend_kind,
            provider_id=_provider_id_for_backend_kind(backend_kind),
            backend_id=str(_BACKEND_KIND_TO_ID.get(backend_kind) or ""),
            remote=False,
            installed=installed,
            configured=bool(models),
            usable=bool(models),
            status=status,
            detail=detail,
            models=models,
            known_models=known,
            cached_model_ids=frozenset(present),
        )

    def _configured_diffusers_state(self) -> Optional[_ProviderState]:
        """State for a user-configured Diffusers checkpoint, which has no registry entry."""

        model_id = _owner_cfg(self._owner, "music_model_id")
        if not model_id:
            return None
        # A configured id the registry knows to be non-runnable (e.g. a
        # native-runtime-layout checkpoint) must not resurface as runnable
        # through the generic diffusers route: no Diffusers pipeline can load it.
        known = self._registry_spec(str(model_id))
        if known is not None and not _model_status_is_runnable(known.status):
            return _ProviderState(
                backend_kind="diffusers",
                provider_id=_provider_id_for_backend_kind("diffusers"),
                backend_id=str(_BACKEND_KIND_TO_ID["diffusers"]),
                remote=False,
                installed=_runtime_installed("diffusers"),
                configured=True,
                usable=False,
                status="incompatible-model",
                detail=(
                    f"{model_id} is published in a repository layout no Diffusers pipeline can "
                    f"load (registry status: {known.status})"
                ),
                configured_model_id=str(model_id),
            )
        installed = _runtime_installed("diffusers")
        from ..availability import whole_repository_complete

        cached = bool(installed) and is_model_cached(str(model_id), snapshot_check=whole_repository_complete)
        if installed is not True:
            status, detail = "not-installed", "runtime dependencies are not installed"
        elif not cached:
            status, detail = "no-local-weights", f"{model_id} is not in the Hugging Face cache"
        else:
            status, detail = "available", ""
        return _ProviderState(
            backend_kind="diffusers",
            provider_id=_provider_id_for_backend_kind("diffusers"),
            backend_id=str(_BACKEND_KIND_TO_ID["diffusers"]),
            remote=False,
            installed=installed,
            configured=True,
            usable=bool(cached),
            status=status,
            detail=detail,
            models=(),
            configured_model_id=str(model_id),
            cached_model_ids=frozenset({str(model_id)}) if cached else frozenset(),
        )

    def _registry_models(self, *, task: Optional[str] = None) -> List[MusicModelSpec]:
        return list(default_registry().list_models(task=_normalize_task(task)))

    def _registry_spec(self, model_id: str) -> Optional[MusicModelSpec]:
        # Only "not in the registry" means None; an unreadable registry is an error.
        return _registry_spec_or_none(model_id)

    def available_providers(
        self,
        *,
        task: Optional[str] = None,
        _states: Optional[Dict[str, "_ProviderState"]] = None,
    ) -> List[Dict[str, Any]]:
        """Return the music providers that are usable on this machine right now.

        Local providers are usable when their weights are already cached; remote
        providers when their API answers. Nothing here loads a model runtime.
        Use `provider_details(...)` to see the providers that were left out and
        why.
        """

        task_s = _normalize_task(task)
        states = self._provider_states(task=task_s) if _states is None else _states
        providers = [
            self._provider_record(state, task=task_s)
            for state in states.values()
            if state.usable
        ]
        return sorted(providers, key=lambda item: (not bool(item.get("selected")), str(item["provider_id"])))

    def list_available_providers(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.available_providers(task=task)

    def provider_details(
        self,
        *,
        task: Optional[str] = None,
        _states: Optional[Dict[str, "_ProviderState"]] = None,
    ) -> List[Dict[str, Any]]:
        """Return every known provider with why it is or is not usable.

        `available_providers` answers "what can I run"; this answers "what else
        is there, and what is missing" — a rejected API key, an uninstalled
        extra, or weights that have not been downloaded — so an empty provider
        list is never a dead end. Costs nothing extra: the same probe round
        backs both.
        """

        task_s = _normalize_task(task)
        states = self._provider_states(task=task_s) if _states is None else _states
        details = []
        for state in states.values():
            record = self._provider_record(state, task=task_s, include_all_models=True)
            record["usable"] = state.usable
            record["metadata"]["reason"] = state.detail
            record["metadata"]["cached_models"] = sorted(state.cached_model_ids)
            if state.latency_ms is not None:
                record["metadata"]["latency_ms"] = state.latency_ms
            details.append(record)
        return sorted(details, key=lambda item: (not bool(item["usable"]), str(item["provider_id"])))

    def _provider_record(
        self,
        state: "_ProviderState",
        *,
        task: Optional[str],
        include_all_models: bool = False,
    ) -> Dict[str, Any]:
        specs = state.known_models if include_all_models else state.models
        tasks: List[str] = []
        models: List[str] = []
        for spec in specs:
            for value in spec.tasks:
                if value not in tasks:
                    tasks.append(value)
            if spec.id not in models:
                models.append(spec.id)
        if state.configured_model_id and state.configured_model_id not in models:
            models.append(state.configured_model_id)
        if not tasks and task:
            tasks = [task]

        capabilities: Dict[str, Any] = {spec.id: _capabilities_dict(spec) for spec in specs}
        if state.configured_model_id and state.configured_model_id not in capabilities:
            capabilities[state.configured_model_id] = (
                default_registry().generic_capabilities("diffusers").to_dict()
            )

        extras = _dedupe_strings([spec.dependency_extra for spec in specs])
        if not extras:
            default_extra = _DEFAULT_DEPENDENCY_EXTRA.get(state.backend_kind)
            extras = [default_extra] if default_extra else []

        return {
            "provider_id": state.provider_id,
            "display_name": _display_name(state.provider_id),
            "capability": "music",
            "tasks": tasks,
            "local": not state.remote,
            "remote": state.remote,
            "status": state.status,
            "backend_id": state.backend_id,
            "installed": state.installed,
            "configured": state.configured,
            "selected": _selected_backend_kind(str(getattr(self, "backend_id", ""))) == state.backend_kind,
            "metadata": {
                "models": models,
                "backend_kind": state.backend_kind,
                "backend_kinds": [state.backend_kind],
                "dependency_extras": extras,
                "detail": state.detail,
                # model id -> typed capability block, for every model listed above.
                "capabilities": capabilities,
                **({"note": ACEMUSIC_NOTE} if state.backend_kind == "acemusic" else {}),
                **_ignored_environment_field(),
            },
        }

    def list_models(
        self,
        *,
        task: Optional[str] = None,
        provider: Optional[str] = None,
        provider_id: Optional[str] = None,
        _states: Optional[Dict[str, "_ProviderState"]] = None,
    ) -> List[Dict[str, Any]]:
        """Every model each provider runs (the models its backend declares), whether it can run
        now or not: each record's `metadata` says `usable` (it can run on this machine right
        now: runtime installed and weights here, or the remote API answering), `cached` (its
        weights are on this machine; None for a remote service) and `cached_models` (the
        provider's verdict for all its models, as in `provider_details`). A host that wants the
        models that can run now keeps the records whose `metadata.usable` is true."""

        task_s = _normalize_task(task)
        provider_s = provider_id or provider
        wanted_backend_kind = _provider_filter_backend_kind(provider_s)
        if provider_s is not None and wanted_backend_kind is None:
            return []

        states = self._provider_states(task=task_s) if _states is None else _states
        records: List[Dict[str, Any]] = []
        for state in states.values():
            if wanted_backend_kind is not None and state.backend_kind != wanted_backend_kind:
                continue
            verdict = None if state.remote else sorted(state.cached_model_ids)
            if state.configured_model_id:
                configured = _configured_diffusers_model_record(
                    self._owner,
                    backend_id=state.backend_id,
                    task=task_s,
                    installed=state.installed,
                    cached=bool(state.usable),
                )
                if configured is not None:
                    configured.setdefault("metadata", {}).update(usable=bool(state.usable), cached_models=verdict)
                    records.append(configured)
            runnable_now = {spec.id for spec in state.models} if state.usable else set()
            for spec in state.known_models:
                if not (_model_status_is_runnable(spec.status) or spec.default_for_backend) and spec.id not in runnable_now:
                    continue  # catalog knowledge only (provider_details explains it): not a model it declares
                record = _model_record_from_spec(
                    spec,
                    backend_id=state.backend_id,
                    installed=state.installed,
                    cached=None if state.remote else spec.id in state.cached_model_ids,
                )
                record["metadata"].update(usable=spec.id in runnable_now, cached_models=verdict)
                records.append(record)
        return records

    def list_provider_models(
        self,
        *,
        task: Optional[str] = None,
        provider: Optional[str] = None,
        provider_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self.list_models(task=task, provider=provider, provider_id=provider_id)

    def list_operations(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        task_s = _normalize_task(task)
        # S3: only the tasks a runnable model of THIS backend does (lyrics_to_music where a
        # model has a native lyrics input), not every task in the registry.
        specs = self._own_runnable_specs()
        blocks_by_task: Dict[str, List[Any]] = {}
        for spec in specs:
            for current_task in _spec_tasks(spec):
                blocks_by_task.setdefault(current_task, []).append(spec.capabilities)
        if _selected_backend_kind(str(getattr(self, "backend_id", ""))) == "diffusers":
            # Any configured checkpoint: the generic backend's own block.
            generic = default_registry().generic_capabilities("diffusers")
            blocks_by_task = {current_task: [generic] for current_task in generic.tasks}
        tasks = sorted(blocks_by_task)
        if task_s is not None:
            if task_s not in tasks:
                return []
            tasks = [task_s]
        formats = self._supported_output_formats()
        return [
            {
                "operation_id": current_task,
                "capability": "music",
                "task": current_task,
                "input_modalities": ["text", "lyrics"] if current_task == "lyrics_to_music" else ["text"],
                "output_modalities": ["audio"],
                # The fields the models that do this task take (one schema from their capability
                # blocks: ranges, listed values, notes); a field a selected model lacks is refused.
                "parameter_schema": request_parameter_schema(blocks_by_task[current_task], formats=formats),
                "required_parameters": ["prompt"],
                "artifact_output": True,
                "metadata": {
                    "typed_method": "t2m",
                    "backend_id": str(getattr(self, "backend_id", "")),
                    "formats": formats,
                },
            }
            for current_task in tasks
        ]

    def _own_runnable_specs(self) -> List[MusicModelSpec]:
        kind = _selected_backend_kind(str(getattr(self, "backend_id", "")))
        # A remote API's record describes its protocol: a retired hosted endpoint does not
        # change what a (self-hosted) server of that API takes.
        remote = kind in _REMOTE_BACKEND_KINDS
        return [
            spec
            for spec in self._registry_models()
            if kind in {str(k) for k in spec.backend_kinds}
            and (remote or _model_status_is_runnable(spec.status))
            and spec.capabilities is not None
        ]

    def _supported_output_formats(self) -> List[str]:
        """The formats the runnable models of this backend write (from their blocks)."""

        formats: List[str] = []
        for spec in self._own_runnable_specs():
            for fmt in spec.capabilities.output.formats:
                if fmt not in formats:
                    formats.append(fmt)
        if not formats and _selected_backend_kind(str(getattr(self, "backend_id", ""))) == "diffusers":
            # The generic Diffusers backend: its own block's formats.
            formats = list(default_registry().generic_capabilities("diffusers").output.formats)
        return formats

    def capability_catalog(self, *, task: Optional[str] = None) -> Dict[str, Any]:
        # Resolve availability once: probing remote providers per sub-call would
        # multiply the wall-clock cost of an unresponsive provider.
        states = self._provider_states(task=_normalize_task(task))
        return {
            "capability": "music",
            "backend_id": str(getattr(self, "backend_id", "")),
            "task": _normalize_task(task),
            "providers": self.available_providers(task=task, _states=states),
            "provider_details": self.provider_details(task=task, _states=states),
            "models": self.list_models(task=task, _states=states),
            "operations": self.list_operations(task=task),
        }

    def generate(self, prompt: str, *, task: Optional[str] = None, **kwargs: Any):
        """AbstractCore's `music.generate(prompt, task=...)` entry: the task decides the
        defaults (`text_to_audio` = a sound effect: the prompt as written, no text planning;
        the length is the model's own default unless asked)."""

        return self.t2m(prompt, task=task, **kwargs)

    def _runs_model(self, model_id: str) -> bool:
        """This capability can run `model_id`: a registry model of its own backend, or (local
        engines that load any checkpoint they are given) an id the registry does not list."""

        kind = self._residency_kind()
        qualified = _split_qualified_model(str(model_id))
        if qualified is not None:
            return qualified[0] == self.backend_id and self._runs_model(qualified[1])
        spec = _registry_spec_or_none(str(model_id).strip())
        if spec is not None:
            return kind in {str(k) for k in spec.backend_kinds}
        if kind in _REMOTE_BACKEND_KINDS:
            return False  # a remote API runs its own model only
        if self._runs_any_checkpoint:
            return True  # a malformed id is reported by the builder, with its own message
        canonical = getattr(self, "_canonical_model", None)
        if callable(canonical):
            try:
                canonical(str(model_id))
            except (ValueError, AbstractMusicError):
                return False
        return True

    def _registry_selects(self) -> bool:
        """The AbstractCore registry that built this capability resolves the backend itself
        (by name and by model): which backend serves a request is then its decision."""

        return callable(getattr(self._core_registry, "resolve_backend_id", None))

    def _shared_model_for_another_backend(self) -> Optional[str]:
        """The shared `music_model_id` when it names a model this backend does not run and the
        registry selects backends itself. That key then belongs to the backend that runs the
        model: AbstractCore chose this backend from something that outranks it (the request, or
        the host's backend preference), so this backend runs its own model. A per-backend key
        (`music_<backend>_model_id`) is this backend's and is never set aside."""

        if not self._registry_selects():
            return None
        value, source = _setting(self._owner, self._residency_kind(), "model_id")
        if value is None or source != "config key music_model_id" or self._runs_model(str(value)):
            return None
        return str(value)

    def _configured_model(self, kind: str) -> str:
        """The model the host configured for this backend ("" when none applies)."""

        if self._shared_model_for_another_backend() is not None:
            return ""
        return _require_model_id(self._owner, kind)

    def _refuse_configured_model_elsewhere(self) -> None:
        """(b) A model id in the host config (music_<backend>_model_id or the shared
        music_model_id) that this capability does not run is refused at generation time,
        naming the capability that runs it, exactly as t2m(model=...). Under a registry that
        selects backends itself, a shared key that names another backend's model is not this
        backend's setting (see `_shared_model_for_another_backend`)."""

        if self._shared_model_for_another_backend() is not None:
            return

        cfg = getattr(self._owner, "config", None)
        if isinstance(cfg, dict) and (cfg.get("music_backend_instance") is not None or callable(cfg.get("music_backend_factory"))):
            return  # an injected backend runs the host's own model
        kind = self._residency_kind()
        value, source = _setting(self._owner, kind, "model_id")
        if value is None or _same_model(str(value), self._residency_model_id_quiet(), kind) or self._runs_model(str(value)):
            return
        qualified = _split_qualified_model(str(value))
        spec = _registry_spec_or_none(qualified[1] if qualified else str(value))
        error = _model_elsewhere_error(self.backend_id, str(value), spec)
        raise type(error)(f"{source} = {value!r}: {error}", named_by="host", named_by_source=_config_key(str(source)))

    def _residency_model_id_quiet(self) -> Optional[str]:
        """The model this capability runs by default, without building a backend."""

        kind = self._residency_kind()
        if kind == "acemusic":
            return _owner_cfg(self._owner, "music_acemusic_model") or "acemusic/ace-step-api"
        if kind == "elevenlabs":
            return _owner_cfg(self._owner, "music_elevenlabs_model") or "music_v1"
        return None

    def _stated_music_preference(self) -> Tuple[Optional[str], str, str]:
        """(preference, where, key): the host's stated music backend, where this capability can
        see it: owner.config `music_backend`, owner.config `capabilities_preferred_backends["music"]`,
        or the AbstractCore registry that built this capability (its constructor's
        `preferred_backends`; a private attribute, read defensively). `key` is the host setting
        for the refusal contract's `named_by_source`."""

        cfg = getattr(self._owner, "config", None)
        if isinstance(cfg, dict):
            value = cfg.get("music_backend")
            if isinstance(value, str) and value.strip():
                return value, "config key music_backend", "music_backend"
            prefs = cfg.get("capabilities_preferred_backends")
            if isinstance(prefs, dict) and isinstance(prefs.get("music"), str) and prefs["music"].strip():
                return prefs["music"], "config key capabilities_preferred_backends['music']", "capabilities_preferred_backends"
        prefs = getattr(self._core_registry, "_preferred_backends", None)
        if isinstance(prefs, dict) and isinstance(prefs.get("music"), str) and prefs["music"].strip():
            return prefs["music"], "the registry's preferred_backends['music']", "preferred_backends"
        return None, "", ""

    def _refuse_unresolved_preference(self) -> None:
        """(c) Defence against an AbstractCore that falls back to the highest priority when a
        stated preference names no registered backend exactly (2.41.0 does: "minimax-music3",
        "minimax", "MiniMaxAI/MiniMax-Music3" or a name with stray spaces select nothing).

        Covers: a preference this capability can see (owner.config `music_backend`,
        `capabilities_preferred_backends["music"]`, or the building registry's
        `preferred_backends`) that AbstractCore did NOT resolve, and that names another
        backend than this one: refused, naming the full id to use.
        Cannot cover: a preference held somewhere this capability cannot see (a host that
        resolves backends itself and calls a capability directly). A per-request
        `provider=` is removed by AbstractCore before the call, so it is invisible too: the
        guard therefore stays out of the way whenever AbstractCore resolves the stated
        preference exactly (then a different capability here can only mean `provider=`
        chose it). Without AbstractCore's selector module, the guard does nothing.
        """

        if self._registry_selects():
            # This AbstractCore resolves a named backend against the registered ones and
            # refuses a name that selects nothing: selection is its job, not this guard's.
            return
        preference, where, key = self._stated_music_preference()
        if not preference:
            return
        try:
            from abstractcore.capabilities.music_selectors import resolve_music_backend_id  # type: ignore
        except Exception:
            return  # an AbstractCore without the selector module: nothing to ask
        resolved = resolve_music_backend_id(preference)
        registered = self._core_registry is None or preference in (
            (getattr(self._core_registry, "_registrations", None) or {}).get("music") or {}
        )
        # AbstractCore selects a preference only when it is exactly a registered id.
        if resolved is not None and resolved == preference and registered:
            return
        wanted = _backend_named_by(preference)
        if wanted is None or wanted == self.backend_id:
            return
        from ..prompt_planner import MusicRequestError

        raise MusicRequestError(
            f"The host asked for music backend {preference!r} ({where}); this capability is {self.backend_id}. "
            f"This AbstractCore version did not resolve that name and fell back to another backend: use the "
            f"full id {wanted!r}.",
            named_by="host",
            named_by_source=key,
        )

    def _use_requested_model(self, model: Any) -> None:
        """Run THIS request on the checkpoint it names, and a request that names none on this
        capability's own model (configured or default), never on the one a previous request
        named. One checkpoint stays resident: a different one replaces it (the previous one
        is released just before the new one starts loading, after every check that can refuse
        the request: see `_begin_switch`). The caller holds `_model_use_lock` until its generation
        ends and then calls `_settle_switch`."""

        model_s = str(model or "").strip()
        if not model_s:
            if self._own_model is _NO_SWITCH_YET:
                return  # no request has named another model: the resident one is this capability's own
            if self._own_model is None:
                # The previous request's checkpoint is not this request's, and this capability
                # has no model of its own: refused, the previous checkpoint left as it is.
                held, self._backend = self._backend, None
                try:
                    candidate = self._get_backend()  # raises: no model of its own
                finally:
                    self._backend = held
                self._begin_switch(held, candidate, own_before=None)
                return
            model_s = str(self._own_model)
        qualified = _split_qualified_model(model_s)
        if qualified is not None:
            # "<backend>/<org>/<model>" (AbstractCore's provider/model form): this capability
            # runs it only when the backend part names this capability.
            backend_id, model_s = qualified
            if backend_id != self.backend_id:
                raise _model_elsewhere_error(
                    self.backend_id, f"{model}", _registry_spec_or_none(model_s), self._residency_model_id_quiet()
                )
        build = getattr(self, "_build_backend_for_model", None)
        with self._state_lock:
            try:
                current = self._get_backend()
            except MusicConfigError:
                if not callable(build) or self._backend is not None:
                    raise
                current = None  # no model of its own (Diffusers without a configured one)
            running = self._residency_model_id() if current is not None else None
            if current is not None and _same_model(model_s, running, self._residency_kind()):
                return
            canonical = getattr(self, "_canonical_model", None)
            spec = _registry_spec_or_none(model_s)
            if spec is not None and self._residency_kind() not in {str(k) for k in spec.backend_kinds}:
                # A registry model of another backend: name the capability that runs it.
                raise _model_elsewhere_error(self.backend_id, model_s, spec, running)
            if not callable(build) or not callable(canonical):
                # F2: this capability runs one configured model; another name is an error.
                raise _model_elsewhere_error(self.backend_id, model_s, _registry_spec_or_none(model_s), running)
            wanted_id = canonical(model_s)  # refuses ids this capability cannot run
            if current is not None and wanted_id == running:
                return
            candidate = build(wanted_id)  # loads nothing; weights load on first use
            if current is not None and type(current) is not type(candidate):
                # An injected backend (music_backend_instance/factory) runs its own model.
                raise _model_elsewhere_error(self.backend_id, model_s, _registry_spec_or_none(model_s), running)
            own_before = self._own_model
            if self._own_model is _NO_SWITCH_YET:
                self._own_model = running  # what a later request that names no model runs
            self._begin_switch(current, candidate, own_before=own_before)

    def _begin_switch(self, current: Any, candidate: Any, *, own_before: Any) -> None:
        """Make `candidate` this capability's backend WITHOUT releasing `current` yet. A backend
        that takes a before-load callback (`set_before_load`: the five local backends) calls it
        right before it loads weights, after every check that can refuse the request (request
        fields, weights on disk, package); `current` is unloaded there. A request refused before
        that point leaves `current` resident and puts it back (`_settle_switch(False)`)."""

        with self._state_lock:
            self._switch_from = (current, own_before) if current is not None else None
            hook = getattr(candidate, "set_before_load", None)
            if current is not None and callable(hook):
                hook(self._release_switched_from)
            self._backend = candidate

    def _release_switched_from(self) -> None:
        with self._state_lock:
            pending = self._switch_from
        if pending is None:
            return
        unload = getattr(pending[0], "unload", None)
        if callable(unload):
            unload()  # a failed unload is an error: two checkpoints would stay resident
        with self._state_lock:
            self._switch_from = None
            self._load_notes.clear()  # notes of the released checkpoint; the new one's come after its load

    def _settle_switch(self, ok: bool) -> None:
        """End a switch begun by `_begin_switch` once its request is over. Succeeded: the
        previous checkpoint is released if the new backend has not done it (a backend without
        a before-load callback). Failed before the new one started loading: the previous backend,
        still holding its checkpoint, is this capability's backend again."""

        with self._state_lock:
            pending = self._switch_from
            if pending is None:
                return
            hook = getattr(self._backend, "set_before_load", None)
            if callable(hook):
                hook(None)
            if not ok:
                self._switch_from = None
                self._backend, self._own_model = pending
                return
        self._release_switched_from()

    def t2m(
        self,
        prompt: str,
        *,
        lyrics: Optional[str] = None,
        format: Optional[str] = None,
        artifact_store: Any = None,
        run_id: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        task: Optional[str] = None,
        **kwargs: Any,
    ):
        # (e) No format named: the model's own (MusicManager picks it and records format_source).
        fmt = str(format or "").strip().lower() or None
        if fmt is not None and fmt not in set(self._supported_output_formats()):
            raise CapabilityNotSupportedError(
                f"format={fmt!r} is not supported by this backend; supported formats: {self._supported_output_formats()}",
                named_by_source="format",
            )
        task_s = _normalize_task(task)
        sound_effect = task_s == "text_to_audio"
        self._refuse_unresolved_preference()
        request_keys = [k for k, v in kwargs.items() if v is not None]  # before any default is filled in
        kwargs["duration_s"] = _requested_seconds(kwargs.pop("duration_s", None), kwargs.pop("seconds", None))
        if kwargs["duration_s"] is None:
            # No length in the request: the host's configured length (music_duration_s or the
            # per-backend key) is the request's, before the model's own default fills the gap.
            kwargs["duration_s"] = self._configured_duration()
            if kwargs["duration_s"] is not None:
                kwargs["_duration_from_host_config"] = True
        requested_model = kwargs.pop("model", None) or kwargs.pop("model_id", None) or kwargs.pop("music_model_id", None)
        kwargs.pop("model_id", None)
        kwargs.pop("music_model_id", None)
        if not requested_model:
            request_keys = [k for k in request_keys if k not in _MODEL_REQUEST_KEYS]  # a blank model names none
            self._refuse_configured_model_elsewhere()
        # Only a capability that can replace its checkpoint needs the two to be one step; a
        # remote service runs one model and serves concurrent requests.
        can_switch = callable(getattr(self, "_build_backend_for_model", None))
        with self._model_use_lock if can_switch else contextlib.nullcontext():
            ok = False
            try:
                out = self._generate_on(
                    requested_model, prompt, lyrics, fmt, task_s, sound_effect, request_keys, kwargs,
                    artifact_store=artifact_store, run_id=run_id, tags=tags, metadata=metadata,
                )  # fmt: skip
                ok = True
            except CapabilityNotSupportedError as exc:
                # A refusal names the field as the manager knows it; the request may have sent
                # its alias (`seconds`, `model_id`): the answer names the key the request used.
                exc.named_by_source = _request_key_sent(exc.named_by_source, request_keys)
                raise
            finally:
                self._settle_switch(ok)
            if can_switch:
                # The task that ran (the manager's report), not a default of this plugin's.
                self._note_load(task=self.last_metadata.get("task") or task_s, source="generation")
            return out

    def _generate_on(
        self, requested_model, prompt, lyrics, fmt, task_s, sound_effect, request_keys, kwargs,
        *, artifact_store, run_id, tags, metadata,
    ):  # fmt: skip
        """One request, from the choice of its model to its result (under `_model_use_lock`)."""

        for key in kwargs:
            if isinstance(key, str) and key.startswith("music_"):
                raise MusicRequestError(
                    f"`{key}` is a host configuration key, not a request field: set it on the host "
                    f"(create_llm(..., {key}=...)) or send the request field `{key[len('music_'):]}`.",
                    named_by_source=key,
                )
        self._use_requested_model(requested_model)

        mm = self._make_manager()
        if task_s is None:
            # No task named: the model's own task runs (`MusicManager.resolved_task`, the rule
            # the manager applies and records as `task_source`), known before the call so a
            # sound-effect model's prompt is not sent through the music text planner.
            sound_effect = mm.resolved_task(None)[0] == "text_to_audio"
        planner_mode = self._get_text_planner_mode()
        if sound_effect and "planning" not in kwargs and "plan_text" not in kwargs:
            # The text planner writes MUSIC captions (style, structure, lyrics);
            # a sound effect prompt goes to the model as written.
            kwargs["planning"] = False
        if "planning" not in kwargs and "plan_text" not in kwargs:
            kwargs["planning"] = str(planner_mode or "").strip().lower() not in {"0", "false", "no", "none", "off"}
        if "text_planner_mode" not in kwargs:
            kwargs["text_planner_mode"] = planner_mode
        duration_from_host_config = bool(kwargs.pop("_duration_from_host_config", False))
        if duration_from_host_config:
            self._refuse_configured_duration_the_model_cannot_make(float(kwargs["duration_s"]))
        out = mm.generate_audio(str(prompt or ""), lyrics=lyrics, format=fmt, task=task_s, **kwargs)
        fmt = str((out.metadata or {}).get("format") or fmt or "") if not isinstance(out, dict) else fmt

        if isinstance(out, dict):
            # MusicManager should not return artifact refs here (store=None). Defensive check.
            raise TypeError("Unexpected artifact-ref output; AbstractMusic capability expects bytes output before storage.")

        self.last_metadata = dict(out.metadata or {})
        kind = self._residency_kind()
        origins = _settings_origins(self._owner, kind, request_keys)
        model_setting = _MODEL_SETTING.get(kind, "model_id")
        if model_setting in origins:
            if origins[model_setting][0] != "request" and self._shared_model_for_another_backend() is not None:
                origins[model_setting] = (
                    "backend_default", "backend default (the shared key music_model_id names another backend's model)"
                )
            model_origin = origins[model_setting]
        else:
            # An injected backend: the host's model, unless this request named it (and the
            # backend runs it: `_use_requested_model` refused any other).
            model_origin = ("request", "request") if requested_model else origins["backend"]
        # Who named the model that ran (`MODEL_ID_SOURCES`), the same origin `settings_sources`
        # details: the request field, the host key, or the backend's own default.
        self.last_metadata["model_id_source"] = model_origin[0]
        sources = {name: detail for name, (_who, detail) in origins.items()}
        if "duration_s" not in request_keys and self.last_metadata.get("duration_source") == "model_default":
            sources["duration_s"] = "model default (registry)"
        if duration_from_host_config:
            self.last_metadata["duration_source"] = "host_config"
        self.last_metadata["settings_sources"] = sources
        from .._retired_env import ignored_environment

        ignored = ignored_environment("plugin")
        if ignored:
            # A stray variable changes nothing and fails nothing: recorded, never printed.
            self.last_metadata["ignored_environment"] = ignored
        out = replace(out, metadata=self.last_metadata)
        if artifact_store is None:
            # F4: still `bytes` (AbstractCore's contract), carrying what ran.
            return GeneratedAudioBytes(out.data, metadata=self.last_metadata, mime_type=out.mime_type)
        audio_bytes = bytes(out.data)

        # Store with AbstractCore-style tags for durability.
        store = RuntimeArtifactStoreAdapter(artifact_store)
        # The task that ran, as MusicManager tags its own stored assets (never a constant).
        merged_tags: Dict[str, str] = {"kind": "generated_media", "modality": "audio", "task": str(self.last_metadata.get("task") or "")}
        if isinstance(tags, dict):
            merged_tags.update({str(k): str(v) for k, v in tags.items()})

        merged_metadata: Dict[str, Any] = {}
        if isinstance(metadata, dict) and metadata:
            # The caller's values fill gaps and stay under their own key; what the backend
            # reports about the run (backend, model, device ...) is never overwritten.
            merged_metadata.update(metadata)
            merged_metadata["caller_metadata"] = dict(metadata)
        if isinstance(out.metadata, dict):
            merged_metadata.update(out.metadata)

        return store.store_bytes(
            audio_bytes,
            content_type=str(out.mime_type or "application/octet-stream"),
            filename=f"music.{fmt}" if fmt else "music",
            run_id=str(run_id) if run_id else None,
            tags=merged_tags,
            metadata=merged_metadata or None,
        )


class _AbstractMusicAceMusicCapability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using the lightweight ACE Music remote API."""

    backend_id = "abstractmusic:acemusic"

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        base_url = (
            _owner_cfg(self._owner, "music_acemusic_base_url")
            or ACEMUSIC_HOSTED_BASE_URL
        )
        api_key = (
            _owner_cfg(self._owner, "music_acemusic_api_key")
            or _env("ACEMUSIC_API_KEY")
        )
        model = (
            _owner_cfg(self._owner, "music_acemusic_model")
        )

        from ..backends.acemusic import AceMusicBackend, AceMusicBackendConfig

        cfg = AceMusicBackendConfig(
            base_url=str(base_url or ACEMUSIC_HOSTED_BASE_URL),
            api_key=str(api_key) if api_key is not None else None,
            model=str(model).strip() if isinstance(model, str) and model.strip() else None,
            timeout_s=_float_setting(self._owner, "acemusic", "timeout_s", 600.0, generic=False),
        )
        self._backend = AceMusicBackend(config=cfg)
        return self._backend


class _AbstractMusicElevenLabsMusicCapability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using ElevenLabs Music endpoints only."""

    backend_id = "abstractmusic:elevenlabs-music"

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        base_url = (
            _owner_cfg(self._owner, "music_elevenlabs_base_url")
            or "https://api.elevenlabs.io"
        )
        api_key = (
            _owner_cfg(self._owner, "music_elevenlabs_api_key")
            or _env("ELEVENLABS_API_KEY")
        )
        model = _owner_cfg(self._owner, "music_elevenlabs_model") or "music_v1"
        output_format = _owner_cfg(self._owner, "music_elevenlabs_output_format")
        composition_mode = _choice_setting(
            self._owner, "elevenlabs", "composition_mode", "auto", ("auto", "prompt", "plan")
        )

        from ..backends.elevenlabs_music import ElevenLabsMusicBackend, ElevenLabsMusicBackendConfig

        cfg = ElevenLabsMusicBackendConfig(
            base_url=str(base_url or "https://api.elevenlabs.io"),
            api_key=str(api_key) if api_key is not None else None,
            model=str(model or "music_v1"),
            timeout_s=_float_setting(self._owner, "elevenlabs", "timeout_s", 600.0, generic=False),
            output_format=str(output_format).strip() if isinstance(output_format, str) and output_format.strip() else None,
            composition_mode=composition_mode,
        )
        self._backend = ElevenLabsMusicBackend(config=cfg)
        return self._backend


class _AbstractMusicDiffusersCapability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using Diffusers local pipelines."""

    backend_id = "abstractmusic:diffusers"
    _runs_any_checkpoint = True

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        # Respect test injection first.
        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        model_id = self._configured_model("diffusers")
        if not model_id:
            raise MusicConfigError(
                "The Diffusers music backend runs the checkpoint it is given and none is named: name one in the "
                "request (model=<Diffusers audio model id>), or set music_diffusers_model_id / music_model_id "
                "(checkpoint license varies)."
            )
        self._backend = self._build_backend_for_model(model_id)
        return self._backend

    def _canonical_model(self, model_id: str) -> str:
        try:
            return require_hf_repo_id(str(model_id), field_name="model")
        except ValueError as e:
            raise MusicRequestError(str(e), named_by_source="model") from e

    def _build_backend_for_model(self, model_id: str):
        """A Diffusers backend for one checkpoint (cheap: the pipeline loads on first use)."""

        from ..backends.diffusers_audio import DiffusersAudioBackend, DiffusersAudioBackendConfig

        owner, kind = self._owner, "diffusers"
        cfg = DiffusersAudioBackendConfig(
            # Built by the AbstractCore plugin: the cache only, never a download (ModelWeightsMissingError).
            local_files_only=True,
            model_id=str(model_id),
            device=_text_setting(owner, kind, "device", "auto"),
            torch_dtype=_text_setting(owner, kind, "torch_dtype", "auto"),
            pipeline_class=_text_setting(owner, kind, "pipeline_class", None),
            num_inference_steps=_int_setting(owner, kind, "num_inference_steps", 50),
            duration_s=_float_setting(owner, kind, "duration_s", 10.0),
            guidance_scale=_float_setting(owner, kind, "guidance_scale", None, minimum=0.0),
            # Opt-in only (key music_allow_cpu_retry, parsed strictly): one CPU retry after an MPS
            # failure with device auto; recorded by the backend as device_fallback_from.
            auto_retry_cpu_on_mps_error=_bool_setting(owner, kind, "allow_cpu_retry", False),
        )
        return DiffusersAudioBackend(config=cfg)

class _AbstractMusicAceStepCapability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using the supported ACE-Step path."""

    backend_id = "abstractmusic:acestep"

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        self._backend = self._build_backend_for_model(
            self._configured_model("acestep") or "ACE-Step/acestep-v15-xl-turbo-diffusers"
        )
        return self._backend

    def _canonical_model(self, model_id: str) -> str:
        """An AceStepPipeline checkpoint: a registry ACE-Step id, or another Hugging Face id
        (loaded as named); a registry model of another backend is refused."""

        model = require_hf_repo_id(str(model_id), field_name="model")
        spec = _registry_spec_or_none(model)
        if spec is not None and "acestep" not in {str(k) for k in spec.backend_kinds}:
            raise _model_elsewhere_error(self.backend_id, model, spec)
        return model

    def _build_backend_for_model(self, model_id: str):
        owner, kind = self._owner, "acestep"
        steps = _int_setting(owner, kind, "num_inference_steps", None)

        from ..backends.acestep import AceStepBackend, AceStepBackendConfig

        shift = _float_setting(owner, kind, "shift", None)
        extra_cfg: Dict[str, Any] = {} if shift is None else {"shift": shift}
        cfg = AceStepBackendConfig(
            # Built by the AbstractCore plugin: the cache only, never a download (ModelWeightsMissingError).
            local_files_only=True,
            **extra_cfg,
            revision=_text_setting(owner, kind, "revision", None),
            model_id=str(model_id),
            device=_text_setting(owner, kind, "device", "auto"),
            torch_dtype=_text_setting(owner, kind, "torch_dtype", "auto"),
            num_inference_steps=steps,
            duration_s=_float_setting(owner, kind, "duration_s", 10.0),
            # None = the checkpoint's own default; the turbo checkpoint refuses a value above 1.
            guidance_scale=_float_setting(owner, kind, "guidance_scale", None, minimum=0.0),
            # Opt-in only (key music_allow_cpu_retry, parsed strictly): one CPU retry after an MPS
            # failure with device auto; recorded by the backend as device_fallback_from.
            auto_retry_cpu_on_mps_error=_bool_setting(owner, kind, "allow_cpu_retry", False),
        )
        return AceStepBackend(config=cfg)


class _AbstractMusicStableAudio3Capability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using AbstractMusic's internal Stable Audio 3 runtime."""

    backend_id = "abstractmusic:stable-audio-3"

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        self._backend = self._build_backend_for_model(
            self._configured_model("stable-audio-3") or "stabilityai/stable-audio-3-small-music"
        )
        return self._backend

    def _canonical_model(self, model_id: str) -> str:
        from ..backends.stable_audio_3 import _canonical_model_id

        return _canonical_model_id(model_id)

    def _build_backend_for_model(self, model_id: str):
        """A backend for one SA3 checkpoint (cheap: weights load on first use)."""

        from ..backends.stable_audio_3 import StableAudio3Backend, StableAudio3BackendConfig

        owner, kind = self._owner, "stable-audio-3"
        cfg = StableAudio3BackendConfig(
            # Built by the AbstractCore plugin: the cache only, never a download (ModelWeightsMissingError).
            local_files_only=True,
            torch_compile=_bool_setting(owner, kind, "torch_compile", False),
            model_id=str(model_id),
            device=_text_setting(owner, kind, "device", "auto"),
            torch_dtype=_text_setting(owner, kind, "torch_dtype", "auto"),
            # Unset = the checkpoint's own default (5 s SFX, 30 s music).
            duration_s=_float_setting(owner, kind, "duration_s", None),
            # Model cards: 8 steps, cfg 1.0 (adversarially post-trained checkpoints).
            num_inference_steps=_int_setting(owner, kind, "num_inference_steps", 8),
            guidance_scale=_float_setting(owner, kind, "guidance_scale", 1.0, minimum=0.0),
            # Opt-in only (key music_allow_cpu_retry, parsed strictly): one CPU retry after an MPS
            # failure with device auto; recorded by the backend as device_fallback_from.
            auto_retry_cpu_on_mps_error=_bool_setting(owner, kind, "allow_cpu_retry", False),
        )
        return StableAudio3Backend(config=cfg)


class _AbstractMusicMiniMaxMusic3Capability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using AbstractMusic's own MiniMax-Music3 runtimes."""

    backend_id = "abstractmusic:minimax-music3"

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        # No model configured: the backend's default rule decides (the 8-bit MLX package where
        # it can run with the host's settings, else the published weights).
        self._backend = self._build_backend_for_model(self._configured_model("minimax-music3") or None)
        return self._backend

    def _canonical_model(self, model_id: str) -> str:
        from ..backends.minimax_music3 import _canonical_model_id

        return _canonical_model_id(model_id)

    def _build_backend_for_model(self, model_id: Optional[str]):
        """A MiniMax-Music3 backend (cheap: no runtime import, weights load on first use)."""

        from ..backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

        owner, kind = self._owner, "minimax-music3"
        defaults = MiniMaxMusic3BackendConfig.__dataclass_fields__
        lm_bits = _int_setting(owner, kind, "lm_bits", None)
        settings = dict(
            model_id=str(model_id) if model_id else None,
            runtime=_choice_setting(owner, kind, "runtime", "auto", ("auto", "mlx", "torch")),
            device=_text_setting(owner, kind, "device", "auto"),
            dtype=_text_setting(owner, kind, "torch_dtype", "auto"),
            memory_mode=_choice_setting(owner, kind, "memory_mode", "auto", ("auto", "resident", "staged")),
            duration_s=_float_setting(owner, kind, "duration_s", defaults["duration_s"].default),
            num_inference_steps=_int_setting(owner, kind, "num_inference_steps", defaults["num_inference_steps"].default),
            guidance_scale=_float_setting(owner, kind, "guidance_scale", defaults["guidance_scale"].default, minimum=0.0),
            lm_bits=lm_bits,
            revision=_text_setting(owner, kind, "revision", None),
            allow_early_end=_bool_setting(owner, kind, "allow_early_end", False),
            structure_fill=_bool_setting(owner, kind, "structure_fill", True),
            silence_after_song_end=_bool_setting(owner, kind, "silence_after_song_end", True),
            fade_out_s=_float_setting(owner, kind, "fade_out_s", None, minimum=0.0),
            # Discovery only offers this model once its weights are cached; a download of
            # many GB never starts from inside a capability call.
            local_files_only=True,
        )
        try:
            cfg = MiniMaxMusic3BackendConfig(**settings)
        except ValueError as e:
            raise _config_refusal(owner, kind, e) from e
        return MiniMaxMusic3Backend(config=cfg)


class _AbstractMusicHeartMuLaCapability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using AbstractMusic's own HeartMuLa runtime (Apache-2.0 songs)."""

    backend_id = "abstractmusic:heartmula"

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        self._backend = self._build_backend_for_model(self._configured_model("heartmula") or None)
        return self._backend

    def _canonical_model(self, model_id: str) -> str:
        from ..backends.heartmula import _canonical_model_id

        return _canonical_model_id(model_id)

    def _build_backend_for_model(self, model_id: Optional[str]):
        """A HeartMuLa backend (cheap: no runtime import, weights load on first use)."""

        from ..backends.heartmula import HeartMuLaBackend, HeartMuLaBackendConfig

        owner, kind = self._owner, "heartmula"
        defaults = HeartMuLaBackendConfig.__dataclass_fields__
        settings = dict(
            model_id=str(model_id) if model_id else None,
            runtime=_choice_setting(owner, kind, "runtime", "auto", ("auto", "torch")),
            device=_text_setting(owner, kind, "device", "auto"),
            dtype=_text_setting(owner, kind, "torch_dtype", "auto"),
            memory_mode=_choice_setting(owner, kind, "memory_mode", "resident", ("resident", "staged")),
            duration_s=_float_setting(owner, kind, "duration_s", defaults["duration_s"].default),
            codec_steps=_int_setting(owner, kind, "num_inference_steps", defaults["codec_steps"].default),
            guidance_scale=_float_setting(owner, kind, "guidance_scale", defaults["guidance_scale"].default, minimum=1.0),
            revision=_text_setting(owner, kind, "revision", None),
            allow_early_end=_bool_setting(owner, kind, "allow_early_end", False),
            # Discovery only offers this model once its weights are cached; a download of
            # 22 GB never starts from inside a capability call.
            local_files_only=True,
        )
        try:
            cfg = HeartMuLaBackendConfig(**settings)
        except ValueError as e:
            raise _config_refusal(owner, kind, e) from e
        return HeartMuLaBackend(config=cfg)


class _AbstractMusicAceStep15Capability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using AbstractMusic's own ACE-Step 1.5 runtime (MIT songs)."""

    backend_id = "abstractmusic:acestep15"

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        self._backend = self._build_backend_for_model(self._configured_model("acestep15") or None)
        return self._backend

    def _canonical_model(self, model_id: str) -> str:
        from ..backends.acestep15 import _canonical_model_id

        return _canonical_model_id(model_id)

    def _build_backend_for_model(self, model_id: Optional[str]):
        """An ACE-Step 1.5 backend (cheap: no runtime import, weights load on first use)."""

        from ..backends.acestep15 import AceStep15Backend, AceStep15BackendConfig

        owner, kind = self._owner, "acestep15"
        defaults = AceStep15BackendConfig.__dataclass_fields__
        settings = dict(
            model_id=str(model_id) if model_id else None,
            runtime=_choice_setting(owner, kind, "runtime", "auto", ("auto", "torch")),
            device=_text_setting(owner, kind, "device", "auto"),
            dtype=_text_setting(owner, kind, "torch_dtype", "auto"),
            duration_s=_float_setting(owner, kind, "duration_s", defaults["duration_s"].default),
            steps=_int_setting(owner, kind, "num_inference_steps", defaults["steps"].default),
            shift=_float_setting(owner, kind, "shift", defaults["shift"].default),
            dcw=_bool_setting(owner, kind, "dcw", defaults["dcw"].default),
            vocal_language=_text_setting(owner, kind, "vocal_language", None),
            revision=_text_setting(owner, kind, "revision", None),
            # Discovery only offers this model once its weights are cached; a download of
            # 6.3 GB never starts from inside a capability call.
            local_files_only=True,
        )
        try:
            cfg = AceStep15BackendConfig(**settings)
        except ValueError as e:
            raise _config_refusal(owner, kind, e) from e
        return AceStep15Backend(config=cfg)


class _AbstractMusicMossSoundEffectCapability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using AbstractMusic's own MOSS-SoundEffect v2.0 runtime (Apache-2.0 sound effects)."""

    backend_id = "abstractmusic:moss-soundeffect"

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        self._backend = self._build_backend_for_model(self._configured_model("moss-soundeffect") or None)
        return self._backend

    def _canonical_model(self, model_id: str) -> str:
        from ..backends.moss_soundeffect import _canonical_model_id

        return _canonical_model_id(model_id)

    def _build_backend_for_model(self, model_id: Optional[str]):
        """A MOSS-SoundEffect backend (cheap: no runtime import, weights load on first use)."""

        from ..backends.moss_soundeffect import MossSoundEffectBackend, MossSoundEffectBackendConfig

        owner, kind = self._owner, "moss-soundeffect"
        defaults = MossSoundEffectBackendConfig.__dataclass_fields__
        settings = dict(
            model_id=str(model_id) if model_id else None,
            runtime=_choice_setting(owner, kind, "runtime", "auto", ("auto", "torch")),
            device=_text_setting(owner, kind, "device", "auto"),
            dtype=_text_setting(owner, kind, "torch_dtype", "auto"),
            duration_s=_float_setting(owner, kind, "duration_s", defaults["duration_s"].default),
            steps=_int_setting(owner, kind, "num_inference_steps", defaults["steps"].default),
            guidance_scale=_float_setting(owner, kind, "guidance_scale", defaults["guidance_scale"].default, minimum=1.0),
            shift=_float_setting(owner, kind, "shift", defaults["shift"].default),
            revision=_text_setting(owner, kind, "revision", None),
            # Discovery only offers this model once its weights are cached; a download of
            # 11 GB never starts from inside a capability call.
            local_files_only=True,
        )
        try:
            cfg = MossSoundEffectBackendConfig(**settings)
        except ValueError as e:
            raise _config_refusal(owner, kind, e) from e
        return MossSoundEffectBackend(config=cfg)


class _AbstractMusicStableAudioCapability(_AbstractMusicCapabilityBase):
    """AbstractCore MusicCapability using Stable Audio Open Small (model code bundled in this package)."""

    backend_id = "abstractmusic:stable-audio"

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        try:
            return super()._get_backend()
        except NotImplementedError:
            pass

        model_id = self._configured_model("stable-audio") or "stabilityai/stable-audio-open-small"

        from ..backends.stable_audio import StableAudioBackend, StableAudioBackendConfig

        owner, kind = self._owner, "stable-audio"
        cfg = StableAudioBackendConfig(
            # Built by the AbstractCore plugin: the cache only, never a download (ModelWeightsMissingError).
            local_files_only=True,
            torch_compile=_bool_setting(owner, kind, "torch_compile", False),
            model_id=str(model_id),
            device=_text_setting(owner, kind, "device", "auto"),
            duration_s=_float_setting(owner, kind, "duration_s", 11.0),
            num_inference_steps=_int_setting(owner, kind, "num_inference_steps", 8),
            guidance_scale=_float_setting(owner, kind, "guidance_scale", 1.0, minimum=0.0),
            # Opt-in only (key music_allow_cpu_retry, parsed strictly): one CPU retry after an MPS
            # failure with device auto; recorded by the backend as device_fallback_from.
            auto_retry_cpu_on_mps_error=_bool_setting(owner, kind, "allow_cpu_retry", False),
        )
        self._backend = StableAudioBackend(config=cfg)
        return self._backend


def register(registry: Any) -> None:
    """Register AbstractMusic as an AbstractCore capability plugin."""

    registry.register_music_backend(
        backend_id=_AbstractMusicAceMusicCapability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicAceMusicCapability: _cls(owner, registry=registry),
        # Lowest: never what AbstractCore picks when the host states no preference.
        priority=ACEMUSIC_PRIORITY,
        description="AbstractMusic ACE-Step API client for a self-hosted ACE-Step server (music_acemusic_base_url; no local model runtime). "
        + ACEMUSIC_NOTE,
        config_hint="Set music_acemusic_api_key or ACEMUSIC_API_KEY. "
        f"Set music_acemusic_base_url to a self-hosted ACE-Step API server (the hosted "
        f"{ACEMUSIC_HOSTED_BASE_URL} retired this API), "
        "and music_text_planner / music_text_planner_factory or a narrow host text service for text planning.",
    )

    registry.register_music_backend(
        backend_id=_AbstractMusicElevenLabsMusicCapability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicElevenLabsMusicCapability: _cls(owner, registry=registry),
        priority=ELEVENLABS_PRIORITY,
        description="AbstractMusic ElevenLabs Music remote API path (music generation endpoints only).",
        config_hint="Set music_elevenlabs_api_key or ELEVENLABS_API_KEY. "
        "Optional: set music_elevenlabs_base_url "
        "(default: https://api.elevenlabs.io), music_elevenlabs_model='music_v1', "
        "music_composition_mode='auto'/'prompt'/'plan', and a host text planner for richer composition plans. "
        "Voice/TTS endpoints are intentionally not exposed here; use AbstractVoice for voice.",
    )

    registry.register_music_backend(
        backend_id=_AbstractMusicAceStepCapability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicAceStepCapability: _cls(owner, registry=registry),
        priority=30,
        description="AbstractMusic ACE-Step path (in-process, package-owned AceStepPipeline adapter).",
        config_hint="Optional: set music_model_id to a HF repo id "
        "(default: 'ACE-Step/acestep-v15-xl-turbo-diffusers'). Local filesystem paths are rejected. "
        "Optionally set music_device='auto'/'cuda'/'mps'/'cpu', music_torch_dtype='auto'/'float32'/'bfloat16', "
        "music_num_inference_steps to override the checkpoint recipe (turbo defaults to 8; base/sft checkpoints should usually use 50), "
        "and music_text_planner / music_text_planner_factory or a narrow host text service for text planning.",
    )

    registry.register_music_backend(
        backend_id=_AbstractMusicStableAudio3Capability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicStableAudio3Capability: _cls(owner, registry=registry),
        priority=10,
        description="AbstractMusic Stable Audio 3 path (internal package-owned runtime; gated Hugging Face weights).",
        config_hint="Optional: set music_model_id to 'stabilityai/stable-audio-3-small-music' "
        "(default) or 'stabilityai/stable-audio-3-medium'. Local filesystem paths are rejected. "
        "Requires accepted Hugging Face model terms and the stable-audio-3 extra. "
        "Optionally set music_device='auto'/'cuda'/'mps'/'cpu' and music_torch_dtype='auto'/'float32'/'float16'.",
    )

    registry.register_music_backend(
        backend_id=_AbstractMusicMiniMaxMusic3Capability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicMiniMaxMusic3Capability: _cls(owner, registry=registry),
        priority=20,
        description="AbstractMusic MiniMax-Music3 path (package-owned runtimes: MLX on Apple silicon, "
        "torch on CUDA/MPS/CPU): lyrics + description to full songs with vocals, up to 6 minutes, 44.1 kHz stereo.",
        config_hint="Optional: music_model_id='MiniMaxAI/MiniMax-Music3' (default; local paths are rejected), "
        "music_runtime='auto'/'mlx'/'torch', music_device='auto'/'cuda'/'mps'/'cpu', "
        "music_torch_dtype='auto'/'bfloat16'/'float32' (float16 refused), music_memory_mode='auto' (default)/'resident'/'staged', "
        "music_duration_s (the generated length, default 30, max 360), music_allow_early_end (default false: "
        "true lets the model end the song before that length), music_structure_fill (default true: instrumental "
        "sections around short lyrics), music_silence_after_song_end (default true), music_fade_out_s (default 1, "
        "0 = none), music_num_inference_steps (flow-matching steps, default 30), "
        "music_guidance_scale (autoregressive guidance, default 1.5), music_lm_bits (MLX runtime: 8). Needs the minimax-music3 (torch) or "
        "minimax-music3-mlx extra and the weights already in the Hugging Face cache (~28.6 GB). "
        "License: MiniMax-Music3 Community License (commercial_allowed=false: MiniMax's authorization is required "
        "above USD 20M yearly revenue; below it commercial use is allowed under conditions such as displaying "
        "\"MiniMax-Music3\" in the product; see license_conditions and the LICENSE file in the model repository).",
    )

    registry.register_music_backend(
        backend_id=_AbstractMusicAceStep15Capability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicAceStep15Capability: _cls(owner, registry=registry),
        priority=25,
        description="AbstractMusic ACE-Step 1.5 path (package-owned PyTorch runtime on CUDA/MPS/CPU, no diffusers): "
        "caption + lyrics to songs with vocals or instrumentals, 10 to 600 s, 48 kHz stereo, MIT weights.",
        config_hint="Optional: music_model_id='ACE-Step/Ace-Step1.5' (the only model; local paths are rejected), "
        "music_device='auto'/'cuda'/'mps'/'cpu', music_torch_dtype='auto'/'bfloat16'/'float32' (float16 refused), "
        "music_duration_s (default 30, 10 to 600), music_num_inference_steps (Euler steps, 1 to 20, default 8), "
        "music_acestep15_shift (1, 2 or 3; default 3), music_acestep15_dcw (default true), music_acestep15_vocal_language "
        "(default en). No guidance scale: the turbo checkpoint is guidance-distilled. Needs the acestep15 extra and the "
        "repository in the Hugging Face cache (6.3 GB). License: MIT (commercial use allowed).",
    )

    registry.register_music_backend(
        backend_id=_AbstractMusicMossSoundEffectCapability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicMossSoundEffectCapability: _cls(owner, registry=registry),
        priority=12,
        description="AbstractMusic MOSS-SoundEffect v2.0 path (package-owned PyTorch runtime on CUDA/MPS/CPU, no diffusers): "
        "a description to a sound effect, 0.1 to 30 s, 48 kHz mono, Apache-2.0 weights (text_to_audio only).",
        config_hint="Optional: music_model_id='OpenMOSS-Team/MOSS-SoundEffect-v2.0' (the only model; local paths are rejected), "
        "music_device='auto'/'cuda'/'mps'/'cpu', music_torch_dtype='auto'/'bfloat16'/'float32' (float16 refused), "
        "music_duration_s (default 10, 0.1 to 30), music_num_inference_steps (Euler steps, default 100), "
        "music_guidance_scale (classifier-free guidance, default 4), music_moss_shift (schedule shift, default 5). "
        "Needs the moss-soundeffect extra and the repository in the Hugging Face cache (11.2 GB). "
        "License: Apache-2.0 (commercial use allowed).",
    )

    registry.register_music_backend(
        backend_id=_AbstractMusicHeartMuLaCapability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicHeartMuLaCapability: _cls(owner, registry=registry),
        priority=15,
        description="AbstractMusic HeartMuLa path (package-owned PyTorch runtime on CUDA/MPS/CPU): style tags + "
        "lyrics to songs with vocals or instrumentals, 48 kHz stereo, Apache-2.0 weights.",
        config_hint="Optional: music_model_id='HeartMuLa/HeartMuLa-oss-3B-happy-new-year' (the only model; local "
        "paths are rejected), music_device='auto'/'cuda'/'mps'/'cpu', music_torch_dtype='auto'/'bfloat16'/'float32' "
        "(float16 refused), music_memory_mode='resident' (default)/'staged', music_duration_s (default 30, max 480), "
        "music_allow_early_end (default false), music_num_inference_steps (codec flow-matching steps, default 10), "
        "music_guidance_scale (language-model guidance, default 1.5). Needs the heartmula extra and three "
        "repositories in the Hugging Face cache (HeartMuLa-oss-3B-happy-new-year, HeartCodec-oss-20260123, "
        "HeartMuLaGen; 22.4 GB). License: Apache-2.0 (commercial use allowed).",
    )

    registry.register_music_backend(
        backend_id=_AbstractMusicStableAudioCapability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicStableAudioCapability: _cls(owner, registry=registry),
        priority=8,
        description="AbstractMusic Stable Audio Open Small path (model code bundled in this package; gated Hugging Face weights).",
        config_hint="Optional: set music_model_id to 'stabilityai/stable-audio-open-small'. "
        "Local filesystem paths are rejected. Requires accepted Hugging Face model terms "
        "and the stable-audio extra. "
        "Optionally set music_device='auto'/'cuda'/'mps'/'cpu'.",
    )

    registry.register_music_backend(
        backend_id=_AbstractMusicDiffusersCapability.backend_id,
        factory=lambda owner, _cls=_AbstractMusicDiffusersCapability: _cls(owner, registry=registry),
        priority=0,
        description="AbstractMusic local generation via Diffusers audio pipeline.",
        config_hint="Set music_model_id to a Diffusers audio model id "
        "(checkpoint license varies). Local filesystem paths are rejected. "
        "Optionally set music_device='auto'/'cuda'/'mps'/'cpu' and "
        "music_text_planner / music_text_planner_factory or a narrow host text service for text planning.",
    )
    _declare_models(registry)


def declared_models() -> Dict[str, Tuple[str, ...]]:
    """`{backend id: model ids}`: the registry models each backend runs, read from the
    packaged registry (no model runtime, no network, no cache lookup).

    A model whose weights are not on the machine is declared too: a request that names it
    reaches its own backend, which then says the weights are missing. The Diffusers backend
    declares an empty list: it runs any checkpoint, so a model alone never selects it.
    """

    from ..model_capabilities import default_registry, is_runnable_status

    specs = default_registry().list_models()
    out: Dict[str, Tuple[str, ...]] = {}
    for backend_id in sorted(_BACKEND_ID_TO_KIND):
        kind = str(_selected_backend_kind(backend_id) or "")
        if not kind:
            continue
        if kind == "diffusers":
            out[backend_id] = ()
            continue
        out[backend_id] = tuple(
            spec.id
            for spec in specs
            if kind in {str(k) for k in spec.backend_kinds} and (is_runnable_status(spec.status) or spec.default_for_backend)
        )
    return out


#: Backend kinds that are remote services: nothing to download, `remote=True` in their declaration.
_REMOTE_KINDS = _REMOTE_BACKEND_KINDS


def _model_download(kind: str, model_id: str) -> Optional[Dict[str, Any]]:
    """What an explicit download of `model_id` fetches for a local backend kind, read from the
    backend module that loads the files: `{"allow_patterns": [...] | None (the whole repository),
    "requires": [{repo_id, allow_patterns, size_bytes}]}` (the repository is the model's own);
    None for a kind with no download rule (no download is stated)."""

    if kind == "minimax-music3":
        from ..runtimes.minimax_music3.contract import MODEL_ID, SNAPSHOT_ALLOW_PATTERNS

        # The published weights: only the component folders the runtimes read
        # (`weights.resolve_snapshot`), never the legacy duplicates. A pre-quantized package
        # holds those folders only: its whole repository.
        return {"allow_patterns": list(SNAPSHOT_ALLOW_PATTERNS) if model_id == MODEL_ID else None}
    if kind == "heartmula":
        from ..backends import heartmula as hm

        # The language model's files, plus the codec and the tokenizer repositories it reads at load.
        return {"allow_patterns": list(hm.DOWNLOAD_ALLOW_PATTERNS), "requires": [dict(r) for r in hm.REQUIRED_REPOSITORIES]}
    if kind == "acestep":
        from ..backends.acestep import DOWNLOAD_ALLOW_PATTERNS as patterns

        return {"allow_patterns": list(patterns) if patterns else None}
    if kind == "acestep15":
        from ..backends.acestep15 import DOWNLOAD_ALLOW_PATTERNS as patterns

        # One repository: the turbo transformer folder, the VAE folder and the text encoder folder.
        return {"allow_patterns": list(patterns)}
    if kind == "moss-soundeffect":
        from ..backends.moss_soundeffect import DOWNLOAD_ALLOW_PATTERNS as patterns

        # One repository: the transformer, the VAE, the text encoder shards and the tokenizer.
        return {"allow_patterns": list(patterns)}
    if kind == "stable-audio-3":
        from ..backends.stable_audio_3 import DOWNLOAD_ALLOW_PATTERNS as patterns

        return {"allow_patterns": list(patterns)}
    if kind == "stable-audio":
        from ..backends import stable_audio as sao

        return {
            "allow_patterns": list(sao.DOWNLOAD_ALLOW_PATTERNS),
            # Its text encoder, another repository, read at load from the cache only.
            "requires": [
                {"repo_id": sao.T5_ENCODER_REPO, "allow_patterns": list(sao.T5_ENCODER_ALLOW_PATTERNS), "size_bytes": sao.T5_ENCODER_BYTES}
            ],
        }
    return None


def declared_model_downloads() -> Dict[str, Dict[str, Optional[Dict[str, Any]]]]:
    """`{backend id: {model id: None | {"download": {...}}}}`: every declared model
    (`declared_models()`), each with what an EXPLICIT download of it fetches when the backend
    is local (`download`: `allow_patterns` (None: the whole repository), `size_bytes` (the
    registry's download size, approximate), `requires` (other repositories it needs at load);
    the repository is the model id). Read from the packaged registry and the backends' own
    file lists: no model runtime, no network, no cache lookup. Remote backends and the Diffusers
    backend (it runs any checkpoint and declares none) state no download. Whether downloaded
    files are usable stays the backend's own verdict (`provider_details`: `metadata.cached_models`)."""

    from ..backends._weights import registry_download_gb

    out: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {}
    for backend_id, models in declared_models().items():
        kind = str(_selected_backend_kind(backend_id) or "")
        entries: Dict[str, Optional[Dict[str, Any]]] = {}
        for model_id in models:
            download = None if kind in _REMOTE_KINDS else _model_download(kind, model_id)
            if download is not None:
                gb = registry_download_gb(model_id)
                download["size_bytes"] = int(round(gb * 1e9)) if gb else None
                entries[model_id] = {"download": download}
            else:
                entries[model_id] = None
        out[backend_id] = entries
    return out


def _declare_models(registry: Any) -> None:
    """Tell an AbstractCore that routes a request by its model which backend runs which model,
    and what an explicit download of each fetches (`CapabilityRegistry.declare_models`), in one
    call. AbstractCore 2.42.0 reads the mapping as its model ids (it states no downloads and
    refuses those downloads); an older AbstractCore has no such method."""

    declare = getattr(registry, "declare_models", None)
    if not callable(declare):
        return
    for backend_id, models in declared_model_downloads().items():
        declare("music", backend_id, models, remote=_selected_backend_kind(backend_id) in _REMOTE_KINDS)
