"""
AbstractMusic CLI.

Goals:
- Provide a minimal, practical interface similar to AbstractVision's CLI.
- Support a simple REPL loop for iterative prompt→audio generation.
- Keep module import light; heavy ML imports happen only when generating.
"""

from __future__ import annotations

import argparse
import cmd
import contextlib
import math
import io
import json
import os
import re
import shlex
import sys
import time
import wave
from pathlib import Path
from typing import Any, Optional, Sequence

from .errors import AbstractMusicError
from .huggingface import require_hf_repo_id
from .prompt_planner import MusicPlanningRequest, MusicRequestError, compile_music_prompt_plan, create_music_prompt_plan



SUPPORTED_BACKENDS = (
    "acemusic",
    "elevenlabs",
    "acestep",
    "diffusers",
    "musicgen",
    "stable-audio",
    "stable-audio-3",
    "minimax-music3",
    "heartmula",
    "acestep15",
)
#: No implicit engine: the hosted ACE Music API, the former default, is retired (HTTP 410).
#: The engine comes from --backend or from a registry --model-id (no environment variable).
DEFAULT_BACKEND = None

_DEFAULT_MODEL_ID_CACHE: dict[str, str | None] | None = None


def _default_model_id_for_backend(backend_kind: str, args: Any = None) -> str | None:
    """Return the default model id for a backend kind.

    MiniMax-Music3: the backend's own rule (`default_model_id`): the 8-bit MLX package where it
    can run with the given runtime settings, else the published weights.
    """

    if str(backend_kind) == "minimax-music3":
        from .backends.minimax_music3 import default_model_id

        return default_model_id(
            getattr(args, "runtime", "auto"),
            getattr(args, "device", "auto"),
            getattr(args, "dtype", "auto"),
            getattr(args, "lm_bits", None),
        )[0]
    global _DEFAULT_MODEL_ID_CACHE
    if _DEFAULT_MODEL_ID_CACHE is None:
        mapping: dict[str, str | None] = {kind: None for kind in SUPPORTED_BACKENDS}
        from .model_capabilities import MusicModelCapabilitiesRegistry

        models = list(MusicModelCapabilitiesRegistry().list_models())
        for kind in SUPPORTED_BACKENDS:
            if kind == "diffusers":
                continue  # runs whatever checkpoint is named; it has no default
            # Only an explicit registry default: never "the recommended one" or "the first one".
            chosen = [m for m in models if kind in {str(k) for k in m.backend_kinds} and m.default_for_backend]
            mapping[kind] = str(chosen[0].id) if len(chosen) == 1 else None

        _DEFAULT_MODEL_ID_CACHE = mapping

    return (_DEFAULT_MODEL_ID_CACHE or {}).get(str(backend_kind), None)
BACKEND_ALIASES = {
    "remote": "acemusic",
    "api": "acemusic",
    "ace-music": "acemusic",
    "ace_music": "acemusic",
    "acemusic-api": "acemusic",
    "aceapi": "acemusic",
    "eleven": "elevenlabs",
    "11labs": "elevenlabs",
    "elevenlabs-music": "elevenlabs",
    "eleven-music": "elevenlabs",
    "eleven_labs": "elevenlabs",
    "11labs-music": "elevenlabs",
    "acestep": "acestep",
    "ace": "acestep",
    "ace-step": "acestep",
    "xl": "acestep",
    "ace-xl": "acestep",
    "acestep-xl": "acestep",
    "musicgen-small": "musicgen",
    "facebook-musicgen-small": "musicgen",
    "stable": "stable-audio",
    "stableaudio": "stable-audio",
    "stable-audio-open-small": "stable-audio",
    "sa3": "stable-audio-3",
    "stableaudio3": "stable-audio-3",
    "stable-audio3": "stable-audio-3",
    "stable-audio-3-small": "stable-audio-3",
    "stable-audio-3-small-music": "stable-audio-3",
    "stable-audio-3-medium": "stable-audio-3",
    "minimax": "minimax-music3",
    "music3": "minimax-music3",
    "minimax-music-3": "minimax-music3",
    "minimax_music3": "minimax-music3",
    "heart": "heartmula",
    "heart-mula": "heartmula",
    "heartmula-oss": "heartmula",
    "heartmula_oss": "heartmula",
    "ace15": "acestep15",
    "ace-15": "acestep15",
    "acestep-1.5": "acestep15",
    "acestep1.5": "acestep15",
    "ace-step-1.5": "acestep15",
    "ace-step-15": "acestep15",
    "hf": "diffusers",
    "generic": "diffusers",
}


#: Engine aliases that name a checkpoint select that checkpoint too (F5).
CHECKPOINT_ALIASES = {
    "musicgen-small": "facebook/musicgen-small",
    "facebook-musicgen-small": "facebook/musicgen-small",
    "stable-audio-open-small": "stabilityai/stable-audio-open-small",
    "stable-audio-3-small": "stabilityai/stable-audio-3-small-music",
    "stable-audio-3-small-music": "stabilityai/stable-audio-3-small-music",
    "stable-audio-3-medium": "stabilityai/stable-audio-3-medium",
}


class EngineName(str):
    """An engine kind; `checkpoint` is set when the name given was a checkpoint alias."""

    checkpoint: Optional[str] = None
    checkpoint_alias: Optional[str] = None


_LOCAL_ENGINES = frozenset({"acestep", "diffusers", "musicgen", "stable-audio", "stable-audio-3", "minimax-music3", "heartmula", "acestep15"})
_MINIMAX = frozenset({"minimax-music3"})
#: The two engines with a package-owned autoregressive runtime: they share the runtime switches.
_SONG_ENGINES = frozenset({"minimax-music3", "heartmula"})

#: Which engines honour each option (F14). An option given for another engine is an error.
ENGINE_FLAGS: dict[str, frozenset] = {
    "runtime": _SONG_ENGINES | frozenset({"acestep15"}),
    "lm_bits": _MINIMAX,
    "torch_compile": frozenset({"stable-audio", "stable-audio-3"}),
    "memory_mode": _SONG_ENGINES,
    "allow_early_end": _SONG_ENGINES,
    "structure_fill": _MINIMAX,
    "silence_after_song_end": _MINIMAX,
    "fade_out_s": _MINIMAX,
    "download": frozenset({"acestep", "minimax-music3", "heartmula", "acestep15"}),
    "revision": frozenset({"acestep", "minimax-music3", "heartmula", "acestep15"}),
    "device": _LOCAL_ENGINES,
    "dtype": frozenset({"acestep", "diffusers", "musicgen", "stable-audio-3", "minimax-music3", "heartmula", "acestep15"}),
    "pipeline_class": frozenset({"diffusers"}),
    "allow_cpu_retry": frozenset({"acestep", "stable-audio", "stable-audio-3", "diffusers"}),
    "shift": frozenset({"acestep", "acestep15"}),
    "composition_mode": frozenset({"elevenlabs"}),
    "acemusic_base_url": frozenset({"acemusic"}),
    "acemusic_api_key": frozenset({"acemusic"}),
    "elevenlabs_base_url": frozenset({"elevenlabs"}),
    "elevenlabs_api_key": frozenset({"elevenlabs"}),
    "elevenlabs_model": frozenset({"elevenlabs"}),
    "elevenlabs_output_format": frozenset({"elevenlabs"}),
}
#: Options whose default is not "unset" (a credential from the environment, a fixed default):
#: only an explicit command-line value is checked against the engine.
_FLAG_ONLY_EXPLICIT = frozenset(
    {"acemusic_base_url", "acemusic_api_key", "elevenlabs_base_url", "elevenlabs_api_key", "elevenlabs_model", "shift"}
)


def _option_dests(parser: argparse.ArgumentParser) -> dict[str, str]:
    out: dict[str, str] = {}
    for action in parser._actions:  # noqa: SLF001 - argparse has no public accessor
        for option in action.option_strings:
            out[option] = action.dest
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            for sub in action.choices.values():
                out.update(_option_dests(sub))
    return out


def _explicit_dests(parser: argparse.ArgumentParser, argv: Sequence[str]) -> set[str]:
    """The options given on the command line (as opposed to defaults and the environment)."""

    options = _option_dests(parser)
    given: set[str] = set()
    for token in argv:
        if token == "--":
            break
        if token.startswith("--"):
            dest = options.get(token.split("=", 1)[0])
            if dest:
                given.add(dest)
    return given


def _engine_name(args: argparse.Namespace) -> str:
    """The selected engine ("" before one is resolved; `_resolve_engine` refuses none)."""

    return str(getattr(args, "backend", None) or "")


def engine_status(args: Optional[argparse.Namespace] = None) -> list[tuple[str, bool, str]]:
    """(engine, usable now, why) for every engine, from this machine alone (no network):
    runtime installed and weights in the Hugging Face cache for the local engines, an API
    key for the remote ones. The same answer `abstractmusic models --usable` filters on."""

    from .availability import cached_model_ids
    from .integrations import abstractcore_plugin as plugin
    from .model_capabilities import default_registry, is_runnable_status

    specs = [s for s in default_registry().list_models() if is_runnable_status(s.status)]
    out: list[tuple[str, bool, str]] = []
    for engine in SUPPORTED_BACKENDS:
        if engine == "acemusic":
            base = str(getattr(args, "acemusic_base_url", None) or "") if args is not None else ""
            if not base or base.rstrip("/") == _acemusic_hosted_base_url().rstrip("/"):
                out.append((engine, False, "the hosted API is retired; needs --acemusic-base-url of a self-hosted server"))
            else:
                key = (getattr(args, "acemusic_api_key", None) if args is not None else None) or _credential("ACEMUSIC_API_KEY")
                out.append((engine, bool(key), f"self-hosted at {base} (not probed)"))
            continue
        if engine == "elevenlabs":
            key = bool((getattr(args, "elevenlabs_api_key", None) if args is not None else None) or _credential("ELEVENLABS_API_KEY"))
            out.append((engine, key, "API key set (not probed)" if key else "no ELEVENLABS_API_KEY"))
            continue
        if engine == "diffusers":
            installed = plugin._runtime_installed("diffusers")
            out.append((engine, bool(installed), "needs --model-id" if installed else "runtime not installed"))
            continue
        mine = [s for s in specs if engine in {str(k) for k in s.backend_kinds}]
        installed = any(plugin._runtime_installed(s.dependency_extra) for s in mine)
        if not installed:
            out.append((engine, False, "runtime not installed"))
            continue
        cached = sorted(cached_model_ids((s.id for s in mine), snapshot_checks=plugin._SNAPSHOT_CHECKS))
        out.append((engine, bool(cached), f"weights cached: {', '.join(cached)}" if cached else "no weights cached"))
    return out


def _model_usable(spec: Any) -> bool:
    """This registry model can run on this machine now (the engine_status rule, per model)."""

    from .availability import cached_model_ids
    from .integrations import abstractcore_plugin as plugin
    from .model_capabilities import is_runnable_status

    if not is_runnable_status(spec.status):
        return False
    engines = {engine: ok for engine, ok, _why in engine_status()}
    kinds = [str(k) for k in spec.backend_kinds if str(k) in engines]
    if not kinds or not engines[kinds[0]]:
        return False
    if kinds[0] in {"acemusic", "elevenlabs"}:
        return True
    return spec.id in cached_model_ids([spec.id], snapshot_checks=plugin._SNAPSHOT_CHECKS)


def _no_engine_message(args: Optional[argparse.Namespace] = None) -> str:
    status = engine_status(args)
    usable = [engine for engine, ok, _why in status if ok]
    listing = "; ".join(f"{engine}: {'usable' if ok else 'not usable'} ({why})" for engine, ok, why in status)
    example = (usable or ["minimax-music3"])[0]
    return (
        "No engine selected: name one with --backend, or give the --model-id of a registry model (its engine is "
        f"used). Engines on this machine: {listing}. "
        f'Example: abstractmusic t2m "a calm piano piece" --backend {example}'
    )


def _value_source(args: argparse.Namespace, dest: str) -> Optional[str]:
    """The flag an option's value came from ("--flag"), or None (its default)."""

    if dest in set(getattr(args, "_explicit", ()) or ()):
        if dest == "download" and getattr(args, "download", None) is False:
            return "--no-download"
        return (getattr(args, "_option_names", None) or {}).get(dest) or "--" + dest.replace("_", "-")
    return None


def _check_engine_flags(args: argparse.Namespace) -> None:
    """F14: an option the selected engine cannot honour is an error, not a no-op."""

    engine = _engine_name(args)
    for dest, engines in ENGINE_FLAGS.items():
        if engine in engines:
            continue
        source = _value_source(args, dest)
        if source is None:
            continue
        value = getattr(args, dest, None)
        if value is None:
            continue
        raise MusicRequestError(
            f"{source} ({value!r}) does not apply to engine {engine}: only {', '.join(sorted(engines))} "
            f"{'reads' if len(engines) == 1 else 'read'} it. Remove it, or choose that engine."
        )


def _registry_spec(model_id: str):
    from .errors import UnknownModelError
    from .model_capabilities import default_registry

    try:
        return default_registry().get(str(model_id))
    except UnknownModelError:
        return None


def _resolve_engine(args: argparse.Namespace) -> None:
    """F1/F5: the engine runs the model the command line names, or the command fails.

    A checkpoint alias (``--backend stable-audio-3-medium``) selects that checkpoint; a
    registry model given without an engine selects its own engine (said on stderr); a
    model the selected engine cannot run is an error, remote engines included.
    """

    engine = getattr(args, "backend", None)
    model_id = str(getattr(args, "model_id", "") or "").strip() or None
    model_source = _value_source(args, "model_id") or "--model-id"
    checkpoint = getattr(engine, "checkpoint", None)
    if checkpoint:
        if model_id and model_id != checkpoint:
            raise MusicRequestError(
                f"--backend {engine.checkpoint_alias} names {checkpoint}, but {model_source} names {model_id}: give one."
            )
        args.model_id = model_id = checkpoint
    engine_named = engine is not None
    if not engine_named and not model_id:
        raise MusicRequestError(_no_engine_message(args))
    if model_id and not engine_named:
        spec = _registry_spec(model_id)
        if spec is None:
            raise MusicRequestError(
                f"{model_source} {model_id} is not in the registry, so no engine is known to run it: name the engine "
                "(--backend diffusers, acestep, musicgen ...)."
            )
        kinds = [str(k) for k in spec.backend_kinds if str(k) in SUPPORTED_BACKENDS]
        if len(kinds) != 1:
            raise MusicRequestError(f"{model_source} {model_id} has no single CLI engine ({kinds or 'none'}); name one.")
        args.backend = EngineName(kinds[0])
        args._engine_note = f"engine: {kinds[0]} (the engine of {model_id}; {model_source})"
    _check_model_for_engine(str(args.backend), model_id, model_source)


def _check_model_for_engine(engine: str, model_id: Optional[str], source: str = "--model-id") -> None:
    """A model the engine cannot run is an error (remote engines run only their own model)."""

    if not model_id:
        return
    spec = _registry_spec(model_id)
    if engine in {"acemusic", "elevenlabs"}:
        if spec is None or engine not in {str(k) for k in spec.backend_kinds}:
            own = _default_model_id_for_backend(engine)
            raise MusicRequestError(
                f"Engine {engine} runs {own} only; {source} names {model_id}."
                + (f" {model_id} runs on --backend {_engine_of(spec)}." if spec is not None and _engine_of(spec) else "")
            )
        return
    if engine == "diffusers" or spec is None:
        return  # the named checkpoint is what loads (or the load fails with its own error)
    from .model_capabilities import default_registry, is_runnable_status

    if engine in {str(k) for k in spec.backend_kinds} and not is_runnable_status(spec.status):
        runnable = [s.id for s in default_registry().find_models(backend=engine)]
        raise MusicRequestError(
            f"{model_id} ({source}) cannot run here (registry status: {spec.status}). "
            + (f"Checkpoints that run on --backend {engine}: {', '.join(runnable)}." if runnable else "")
        )
    if engine not in {str(k) for k in spec.backend_kinds}:
        raise MusicRequestError(
            f"Engine {engine} cannot run {model_id} ({source}); it runs on --backend {_engine_of(spec) or 'none'}."
        )


def _engine_of(spec: Any) -> Optional[str]:
    kinds = [str(k) for k in spec.backend_kinds if str(k) in SUPPORTED_BACKENDS]
    return kinds[0] if kinds else None


def _credential(key: str) -> Optional[str]:
    """A credential from the environment: the only thing AbstractMusic reads there."""

    from ._retired_env import CREDENTIALS

    assert key in CREDENTIALS, key
    return _env(key)


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(str(key), None)
    if v is None:
        return default
    s = str(v).strip()
    return s if s else default


def _downloads_enabled_default() -> bool:
    """Local HF-backed engines may download weights unless --no-download (MiniMax-Music3
    only with --download). Hugging Face's own HF_HUB_OFFLINE is honoured by its library."""

    return True


#: The length for a model the registry gives no default to (a Diffusers checkpoint): the
#: generic Diffusers backend's own default.
CLI_DEFAULT_DURATION_S = 10.0


def _duration_given(args: argparse.Namespace) -> bool:
    return getattr(args, "duration", None) is not None


def _duration(args: argparse.Namespace) -> float:
    """The length to generate: --duration, else the model's own default (the registry
    block's output.default_duration_s, the same on every surface)."""

    return _duration_and_source(args)[0]


def _duration_and_source(args: argparse.Namespace) -> tuple[float, str]:
    value = getattr(args, "duration", None)
    if value is not None:
        return float(value), "request"
    plan_total = _composition_plan_total_s(args)
    if plan_total is not None:
        return plan_total, "composition_plan"
    spec = _args_model_spec(args)
    default = spec.capabilities.output.default_duration_s if spec is not None and spec.capabilities else None
    if default is not None:
        return float(default), "model_default"
    return CLI_DEFAULT_DURATION_S, "cli_default"


def _composition_plan_total_s(args: argparse.Namespace) -> Optional[float]:
    """The sections' total of a --composition-plan whose every section states duration_ms
    (that total is the length to generate), else None."""

    plan = _load_composition_plan(getattr(args, "composition_plan", None))
    sections = (plan or {}).get("sections") or ()
    if not sections or not all(isinstance(s, dict) and s.get("duration_ms") for s in sections):
        return None
    return sum(float(s["duration_ms"]) for s in sections) / 1000.0


def _args_model_spec(args: argparse.Namespace) -> Any:
    """The registry record of the model this command runs (None when the registry does not list it)."""

    model_id = getattr(args, "model_id", None) or (
        _default_model_id_for_backend(_engine_name(args), args) if _engine_name(args) else None
    )
    return _registry_spec(str(model_id)) if model_id else None


def _downloads_allowed(args: argparse.Namespace) -> bool:
    """Effective download permission: an explicit --download/--no-download, else allowed."""

    value = getattr(args, "download", None)
    return _downloads_enabled_default() if value is None else bool(value)


def _download_explicitly_allowed(args: argparse.Namespace) -> bool:
    """True only when the user said --download (or /download on): engines whose weights are
    too large to fetch unasked (MiniMax-Music3: 12.6 GB for the default 8-bit package, 28.6 GB for the published weights) download only then."""

    return getattr(args, "download", None) is True


def _timestamp_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _split_style_values(values: object) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        candidates: Sequence[object] = [values]
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        candidates = values
    else:
        candidates = [values]

    out: list[str] = []
    for item in candidates:
        for part in re.split(r"[,\n]+", str(item or "")):
            text = str(part).strip()
            if text and text not in out:
                out.append(text)
    return tuple(out)


def _write_bytes(path: Path, content: bytes) -> None:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(content))


def _normalize_backend(value: str) -> str:
    raw = str(value or "").strip().lower()
    backend = BACKEND_ALIASES.get(raw, raw)
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unknown engine {value!r}; expected one of: {', '.join(SUPPORTED_BACKENDS)}")
    out = EngineName(backend)
    if raw in CHECKPOINT_ALIASES:
        out.checkpoint = CHECKPOINT_ALIASES[raw]
        out.checkpoint_alias = raw
    return out


def _parse_backend_arg(value: str) -> str:
    try:
        return _normalize_backend(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def _parse_model_id_arg(value: str) -> str:
    try:
        return require_hf_repo_id(value, field_name="--model-id")
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def _copy_namespace(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(**vars(args))


def _acemusic_default_base_url() -> str:
    return _acemusic_hosted_base_url()


def _acemusic_hosted_base_url() -> str:
    """The hosted ACE Music URL (retired API); one source: the backend module."""

    from .backends.acemusic import _DEFAULT_BASE_URL

    return _DEFAULT_BASE_URL


def _acemusic_default_api_key() -> Optional[str]:
    return _credential("ACEMUSIC_API_KEY")


def _elevenlabs_default_base_url() -> str:
    return "https://api.elevenlabs.io"


def _elevenlabs_default_api_key() -> Optional[str]:
    return _credential("ELEVENLABS_API_KEY")


def build_parser() -> argparse.ArgumentParser:
    # Options are matched by their full name: an abbreviation is never guessed (and before Python 3.12 a
    # subcommand option such as `models --all` was refused as an ambiguous prefix of top-level options).
    p = argparse.ArgumentParser(
        prog="abstractmusic", description="AbstractMusic — text-to-audio/music generation", allow_abbrev=False
    )

    def _add_common_args(parser: argparse.ArgumentParser, *, use_defaults: bool) -> None:
        """
        Add common args to a parser.

        Why:
        - `argparse` subparsers do not accept top-level options placed AFTER the subcommand.
        - We want both of these to work:
          - abstractmusic --backend acestep t2m "..." --duration 10
          - abstractmusic t2m "..." --backend acestep --duration 10
        """

        default_suppress = argparse.SUPPRESS if not use_defaults else None
        verbose_default = False

        parser.add_argument(
            "--backend",
            "--engine",
            dest="backend",
            type=_parse_backend_arg,
            default=None if use_defaults else default_suppress,
            help=(
                "Generation engine/backend (acemusic|acestep|elevenlabs|diffusers|musicgen|"
                "stable-audio|stable-audio-3|minimax-music3|heartmula|acestep15; aliases: remote, ace-music, eleven, 11labs, "
                "ace, xl, sa3, minimax, music3, heart, ace15, hf). "
                "No default: name an engine, or give the --model-id of a registry model (its engine is used). "
                "acemusic needs a self-hosted ACE-Step API server (--acemusic-base-url): the hosted API is retired."
            ),
        )
        parser.add_argument(
            "--model-id",
            type=_parse_model_id_arg,
            default=None if use_defaults else default_suppress,
            help="Hugging Face model repo id. "
            "Local checkpoint paths are rejected; weights must come from the default Hugging Face cache. "
            "Diffusers: any Diffusers audio checkpoint id (license varies). "
            "ACE-Step: default reviewed model is ACE-Step/acestep-v15-xl-turbo-diffusers. "
            "Other trained official or compatible AceStepPipeline checkpoints can be selected explicitly. "
            "MusicGen: facebook/musicgen-small. Stable Audio Open: stabilityai/stable-audio-open-small. "
            "Stable Audio 3: stabilityai/stable-audio-3-small-music. "
            "MiniMax-Music3: default AbstractFramework/minimax-music3-8bit on the MLX runtime (Apple silicon), "
            "MiniMaxAI/MiniMax-Music3 (the published weights) with the torch runtime, --lm-bits or --dtype float32; "
            "AbstractFramework/minimax-music3-4bit is the smaller MLX package; "
            "the CLI reads the weights from the Hugging Face cache "
            "(a local snapshot directory works only through the Python API: "
            "MiniMaxMusic3BackendConfig(model_id='/path/to/snapshot')). "
            "HeartMuLa: HeartMuLa/HeartMuLa-oss-3B-happy-new-year (the only model; it needs HeartMuLa/HeartCodec-oss-20260123 "
            "and HeartMuLa/HeartMuLaGen in the cache too). "
            "ACE-Step 1.5 (acestep15): ACE-Step/Ace-Step1.5 (the only model: the native-layout turbo checkpoint, "
            "its VAE and Qwen3-Embedding-0.6B from one repository).",
        )
        parser.add_argument(
            "--acemusic-base-url",
            dest="acemusic_base_url",
            default=_acemusic_default_base_url() if use_defaults else default_suppress,
            help="ACE Music API base URL: a self-hosted ACE-Step API server (the hosted "
            "api.acemusic.ai has retired this API).",
        )
        parser.add_argument(
            "--acemusic-api-key",
            dest="acemusic_api_key",
            default=_acemusic_default_api_key() if use_defaults else default_suppress,
            help="ACE Music API key, or set $ACEMUSIC_API_KEY.",
        )
        parser.add_argument(
            "--elevenlabs-base-url",
            dest="elevenlabs_base_url",
            default=_elevenlabs_default_base_url() if use_defaults else default_suppress,
            help="ElevenLabs API base URL. Default: https://api.elevenlabs.io.",
        )
        parser.add_argument(
            "--elevenlabs-api-key",
            dest="elevenlabs_api_key",
            default=_elevenlabs_default_api_key() if use_defaults else default_suppress,
            help="ElevenLabs API key, or set $ELEVENLABS_API_KEY.",
        )
        parser.add_argument(
            "--elevenlabs-model",
            dest="elevenlabs_model",
            default="music_v1" if use_defaults else default_suppress,
            help="ElevenLabs Music model id. Default: music_v1.",
        )
        parser.add_argument(
            "--elevenlabs-output-format",
            dest="elevenlabs_output_format",
            default=None if use_defaults else default_suppress,
            help="Optional ElevenLabs native output_format override, e.g. mp3_44100_128.",
        )
        parser.add_argument(
            "--composition-plan",
            dest="composition_plan",
            default=None if use_defaults else default_suppress,
            help="Optional JSON composition plan path for backends that support structured music plans.",
        )
        parser.add_argument(
            "--composition-mode",
            dest="composition_mode",
            choices=("auto", "prompt", "plan"),
            default="auto" if use_defaults else default_suppress,
            help="Structured composition routing for capable remote backends. Default: auto.",
        )
        parser.add_argument(
            "--revision",
            default=None if use_defaults else default_suppress,
            help="Optional Hugging Face revision (commit/tag).",
        )
        parser.add_argument(
            "--download",
            action=argparse.BooleanOptionalAction,
            # None = not said: each engine applies its own default (`_downloads_allowed`).
            default=None if use_defaults else default_suppress,
            help="Allow downloading Hugging Face model files when missing. "
            "MiniMax-Music3 (12.6 GB for the default 8-bit package, 28.6 GB for the published weights), HeartMuLa "
            "(22.4 GB: language model, codec and tokenizer) and ACE-Step 1.5 (6.3 GB) download only with an explicit --download. "
            "Default: enabled for the other engines; --no-download requires the Hugging Face cache only.",
        )
        parser.add_argument(
            "--runtime",
            choices=("auto", "mlx", "torch"),
            default="auto" if use_defaults else default_suppress,
            help="MiniMax-Music3 runtime: auto (MLX on Apple silicon when installed, else torch), mlx, or torch; "
            "HeartMuLa and ACE-Step 1.5: auto or torch. Default: auto.",
        )
        parser.add_argument(
            "--device",
            default="auto" if use_defaults else default_suppress,
            help="auto|cuda|cuda:N|mps|cpu (MiniMax-Music3: a torch device; MLX always uses the Apple GPU)",
        )
        parser.add_argument(
            "--dtype",
            default="auto" if use_defaults else default_suppress,
            help="auto|float16|bfloat16|float32 (MiniMax-Music3, HeartMuLa and ACE-Step 1.5: auto|bfloat16|float32; float16 is refused).",
        )
        parser.add_argument(
            "--torch-compile",
            dest="torch_compile",
            action="store_true",
            default=False if use_defaults else default_suppress,
            help="stable-audio, stable-audio-3: compile the model with torch.compile. "
            "Default: off.",
        )
        parser.add_argument(
            "--lm-bits",
            dest="lm_bits",
            type=int,
            choices=(8,),
            default=None if use_defaults else default_suppress,
            help="MiniMax-Music3 with the MLX runtime: load the language model with 8-bit weights. Default: off.",
        )
        parser.add_argument(
            "--memory-mode",
            dest="memory_mode",
            choices=("auto", "resident", "staged"),
            default="auto" if use_defaults else default_suppress,
            help="MiniMax-Music3 memory mode: auto picks resident when the device has room and staged otherwise "
            "(the run line says which); resident keeps every component loaded (measured peak 22 to 29 GB); "
            "staged loads each stage's components only while it runs (same audio, about 17 GB peak). "
            "HeartMuLa: auto means resident (about 14 GB); staged releases the language model before the codec loads. "
            "Default: auto.",
        )
        parser.add_argument(
            "--allow-cpu-retry",
            dest="allow_cpu_retry",
            action="store_true",
            default=False if use_defaults else default_suppress,
            help="acestep, stable-audio, stable-audio-3, diffusers with --device auto: after a failure on Apple MPS, "
            "retry once on the CPU (the run line and metadata say so). Off by default: a failure is an error.",
        )
        parser.add_argument(
            "--pipeline-class",
            default=None if use_defaults else default_suppress,
            help="Optional diffusers pipeline class name (e.g. AudioLDMPipeline). Usually not needed.",
        )
        parser.add_argument(
            "--steps",
            type=int,
            default=None if use_defaults else default_suppress,
            help="Inference steps. Diffusers generic backend defaults to 50; ACE-Step follows checkpoint defaults (turbo 8, base/sft 50); "
            "MiniMax-Music3: flow-matching steps (default 30); ACE-Step 1.5: 1 to 20 Euler steps (default 8).",
        )
        parser.add_argument(
            "--duration",
            type=float,
            # None = not given: `_duration` applies the engine default.
            default=None if use_defaults else default_suppress,
            help="Length of the generated audio in seconds. Default: "
            "10 for every engine except MiniMax-Music3, HeartMuLa and ACE-Step 1.5, whose default is 30 (the same as their "
            "Python and AbstractCore default). MiniMax-Music3: the result is exactly this long (max 360) unless "
            "--allow-early-end. ACE-Step 1.5: exactly this long, 10 to 600.",
        )
        parser.add_argument(
            "--allow-early-end",
            dest="allow_early_end",
            action="store_true",
            default=False if use_defaults else default_suppress,
            help="MiniMax-Music3, HeartMuLa: let the model end the song where it decides the song is over, so the result "
            "can be shorter than --duration. Without this flag the result is --duration seconds long.",
        )
        parser.add_argument(
            "--structure-fill",
            dest="structure_fill",
            action=argparse.BooleanOptionalAction,
            default=None if use_defaults else default_suppress,
            help="MiniMax-Music3: when the lyrics are short for --duration, wrap your unchanged lines in "
            "instrumental sections ([intro], [instrumental], [solo], [outro]) sized to fill the length. Default: on.",
        )
        parser.add_argument(
            "--silence-after-end",
            dest="silence_after_song_end",
            action=argparse.BooleanOptionalAction,
            default=None if use_defaults else default_suppress,
            help="MiniMax-Music3: when the model signals the end of the song well before --duration, fade to "
            "silence over 4 s from there instead of keeping unrelated material (the length does not change). "
            "Default: on.",
        )
        parser.add_argument(
            "--fade-out",
            dest="fade_out_s",
            type=float,
            default=None if use_defaults else default_suppress,
            help="MiniMax-Music3: fade-out in seconds at the end of a clip cut at --duration (0 = none). Default: 1.",
        )
        parser.add_argument(
            "--format",
            choices=("wav", "mp3", "flac"),
            default=None if use_defaults else default_suppress,
            help="Output audio format. Default: the model's own first format (WAV for the local engines, MP3 for "
            "ElevenLabs); a format the model cannot write is an error.",
        )
        parser.add_argument(
            "--bpm",
            # Checked by `_validate_music_args` for a one-line message (119.6 or 500 is refused there).
            type=str,
            default=None if use_defaults else default_suppress,
            help="Optional target BPM (20 to 300) for engines that support music metadata "
            "(MiniMax-Music3: written into the caption as 'bpm is N.').",
        )
        parser.add_argument(
            "--keyscale",
            default=None if use_defaults else default_suppress,
            help="Optional musical key/scale, e.g. C major or A minor "
            "(MiniMax-Music3: written into the caption as 'key is A, and scale is minor.').",
        )
        parser.add_argument(
            "--timesignature",
            default=None if use_defaults else default_suppress,
            help="Optional time signature metadata: beats per bar or N/M, e.g. 4, 3 or 6/8.",
        )
        parser.add_argument(
            "--vocal-language",
            default=None if use_defaults else default_suppress,
            help="Optional vocal language, e.g. en. ACE-Step: its vocal_language input; MiniMax-Music3: written into "
            "the caption as 'The lyrics are sung in English.' (sung lyrics only). Default leaves language as unknown.",
        )
        parser.add_argument(
            "--enhance-prompt",
            action=argparse.BooleanOptionalAction,
            default=False if use_defaults else default_suppress,
            help="Locally expand short prompts into richer music captions before generation.",
        )
        parser.add_argument(
            "--structure-prompt",
            action=argparse.BooleanOptionalAction,
            default=True if use_defaults else default_suppress,
            help="Automatically add a compact section plan for long generations (>=45s). Default: on.",
        )
        parser.add_argument(
            "--text-planner",
            default="deterministic" if use_defaults else default_suppress,
            help="Text planning provider mode: deterministic|auto|off. Default: deterministic.",
        )
        parser.add_argument(
            "--auto-lyrics",
            action=argparse.BooleanOptionalAction,
            default=False if use_defaults else default_suppress,
            help="Generate simple structured lyrics locally from the prompt.",
        )
        parser.add_argument(
            "--instrumental",
            action=argparse.BooleanOptionalAction,
            default=False if use_defaults else default_suppress,
            help="Ask for an instrumental piece (no sung lyrics); each backend sends its own instrumental request.",
        )
        parser.add_argument(
            "--print-plan",
            action=argparse.BooleanOptionalAction,
            default=False if use_defaults else default_suppress,
            help="Print the effective caption, lyrics, and music metadata before generation.",
        )
        parser.add_argument(
            "--guidance-scale",
            type=float,
            default=None if use_defaults else default_suppress,
            help="Guidance scale (MiniMax-Music3: autoregressive prompt-adherence guidance, default 1.5).",
        )
        parser.add_argument(
            "--shift",
            type=float,
            default=3.0 if use_defaults else default_suppress,
            help="ACE-Step timestep shift. Default: 3.0 for turbo checkpoints (ACE-Step 1.5: 1, 2 or 3).",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=None if use_defaults else default_suppress,
        )
        parser.add_argument(
            "--negative",
            default=None if use_defaults else default_suppress,
            help="Negative prompt (backend-supported)",
        )
        parser.add_argument(
            "--style",
            dest="positive_styles",
            action="append",
            default=[] if use_defaults else default_suppress,
            help="Positive style/instrument tags (repeatable or comma-separated). "
            "Used to enrich prompts and composition plans when supported.",
        )
        parser.add_argument(
            "--negative-style",
            dest="negative_styles",
            action="append",
            default=[] if use_defaults else default_suppress,
            help="Negative style tags to avoid (repeatable or comma-separated). "
            "Mainly used by composition-plan backends like ElevenLabs Music.",
        )
        parser.add_argument(
            "--verbose",
            action="store_true",
            default=verbose_default if use_defaults else default_suppress,
            help="Show backend logs/progress. Default keeps the REPL output quiet.",
        )

    _add_common_args(p, use_defaults=True)

    sub = p.add_subparsers(dest="cmd", required=True)

    t2m = sub.add_parser("t2m", help="Generate an audio file from a single prompt", allow_abbrev=False)
    _add_common_args(t2m, use_defaults=False)
    t2m.add_argument("prompt", help="Text prompt")
    t2m.add_argument(
        "--lyrics",
        default=None,
        help="Optional lyrics (ACE-Step and MiniMax-Music3 sing them natively). Type \\n for a line break "
        "(the two characters backslash and n). Use 'auto' to generate local lyrics.",
    )
    t2m.add_argument(
        "--lyrics-file",
        dest="lyrics_file",
        default=None,
        help="Read the lyrics from a UTF-8 text file (one sung line per line); replaces --lyrics.",
    )
    t2m.add_argument(
        "--task",
        choices=("text_to_music", "text_to_audio"),
        default=None,
        help="text_to_music (default) or text_to_audio (a sound effect). A model that does only one of them "
        "gets that one when --task is not given (said on stderr); a task the model does not do is an error.",
    )
    t2m.add_argument(
        "--out", default=None, help="Output audio path. Default: out.<format> (out.wav for the local engines)"
    )
    t2m.add_argument(
        "--metadata-out",
        dest="metadata_out",
        default=None,
        help="Also write the run's metadata as JSON (backend, model, device, dtype, seed, settings, timings, notes, "
        "warnings and, for MiniMax-Music3, the end-of-song signal): a path, or 'auto' for the --out path with a "
        ".json suffix.",
    )

    models = sub.add_parser(
        "models",
        help="List the registry's models with their capabilities (filters: --needs, --language, --min-duration ...)",
        description="List every registry model with its typed capabilities. A value that is not established "
        "(shown as ?) never meets a filter.",
        allow_abbrev=False,
    )
    from .capabilities import capability_names

    models.add_argument(
        "--needs",
        action="append",
        default=[],
        metavar="CAPABILITY[=VALUE]",
        help="Keep models that take this (repeatable), optionally with a value the model must accept "
        "(tempo=140, key='A minor', vocal_language=fr): " + ", ".join(capability_names()) + ".",
    )
    models.add_argument("--language", default=None, help="Keep models established to sing this language (fr, French).")
    models.add_argument(
        "--min-duration", dest="min_duration", type=float, default=None, help="Keep models that make at least this many seconds."
    )
    models.add_argument(
        "--duration", dest="models_duration", type=float, default=None,
        help="Keep models that accept a request of exactly this many seconds (within their minimum and maximum).",
    )
    models.add_argument(
        "--fits-memory", dest="fits_memory", type=float, default=None, metavar="GB",
        help="Keep models with a measured memory mode needing at most this many GB (remote models need none).",
    )
    models.add_argument("--exact-duration", dest="exact_duration", action="store_true", help="Keep models whose result has the requested length.")
    models.add_argument("--task", default=None, help="Keep models with this task (text_to_music, text_to_audio ...).")
    models.add_argument("--format", dest="models_format", default=None, help="Keep models that write this format.")
    models.add_argument("--where", choices=["local", "remote"], default=None, help="Keep local or remote models.")
    models.add_argument("--device", dest="models_device", default=None, help="Keep models whose runtime runs on this device (cuda, mps, cpu, apple-gpu).")
    models.add_argument(
        "--commercial",
        choices=("allowed", "conditional", "not-allowed"),
        default=None,
        help="Keep models whose licence allows commercial use for anyone (allowed), under conditions such as a revenue "
        "threshold (conditional), or not at all (not-allowed).",
    )
    models.add_argument("--engine", dest="models_engine", default=None, help="Keep one backend (acestep, minimax-music3 ...).")
    shown = models.add_mutually_exclusive_group()
    shown.add_argument(
        "--all", dest="models_all", action="store_true",
        help="Search the whole catalogue, including planned, research, incompatible and retired entries.",
    )
    shown.add_argument(
        "--runnable", action="store_true",
        help="Only models this package can run: the default (kept so scripts that pass it keep working).",
    )
    models.add_argument(
        "--usable",
        action="store_true",
        help="Keep models usable on this machine now: runtime installed and weights cached (local), an API key set "
        "(remote; not probed). No network request.",
    )
    models.add_argument("--json", dest="models_json", action="store_true", help="Print the typed capability blocks as JSON.")
    models.add_argument("--markdown", dest="models_markdown", action="store_true", help="Print the matrix as a Markdown table.")

    webui = sub.add_parser(
        "webui",
        help="Open a local web page to try the models (list, download, generate)",
        description="Serve a local web page: the models this package can run with their state on this machine, "
        "a form per model built from its capability record, downloads on request, and generation through MusicManager.",
        allow_abbrev=False,
    )
    webui.add_argument("--host", default="127.0.0.1", help="Address to bind. Default: 127.0.0.1 (this machine only).")
    webui.add_argument("--port", type=int, default=8765, help="Port to bind. Default: 8765.")
    webui.add_argument("--no-open", dest="open_browser", action="store_false", help="Do not open the browser.")

    repl = sub.add_parser("repl", help="Interactive modular prompt→audio loop", aliases=["cli"], allow_abbrev=False)
    _add_common_args(repl, use_defaults=False)
    repl.add_argument("--out-dir", default=".", help="Directory to write the generated audio files into")
    repl.add_argument("--prefix", default="music", help="Filename prefix for outputs")
    repl.add_argument("--prompt", default=None, help="Initial prompt for /run.")
    repl.add_argument(
        "--lyrics",
        default=None,
        help="Optional lyrics applied to every prompt in this REPL session. Type \\n for a line break. "
        "Use 'auto' to generate local lyrics.",
    )
    repl.add_argument(
        "--lyrics-file",
        dest="lyrics_file",
        default=None,
        help="Read the session lyrics from a UTF-8 text file; replaces --lyrics.",
    )
    repl.add_argument("--open", action="store_true", help="Open output file after each generation (best-effort)")

    return p


def _open_file(path: Path) -> None:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        return
    if sys.platform == "darwin":
        os.system(f"open {str(p)!r}")  # nosec - best-effort UX
        return
    if sys.platform.startswith("win"):
        os.system(f'start "" {str(p)!r}')  # nosec - best-effort UX
        return
    os.system(f"xdg-open {str(p)!r}")  # nosec - best-effort UX


def _make_manager_from_args(args: argparse.Namespace):
    # Import lazily to avoid pulling torch/diffusers during `abstractmusic --help`.
    from .music_manager import MusicManager

    backend_kind = _engine_name(args).strip().lower()
    model_id = str(getattr(args, "model_id", "") or "").strip()
    if model_id:
        try:
            model_id = require_hf_repo_id(model_id, field_name="--model-id")
        except ValueError as e:
            raise MusicRequestError(str(e)) from e
    _check_model_for_engine(backend_kind, model_id or None, _value_source(args, "model_id") or "--model-id")

    if backend_kind == "acemusic":
        from .backends.acemusic import AceMusicBackend, AceMusicBackendConfig

        base_url = str(getattr(args, "acemusic_base_url", None) or "").strip()
        if not base_url or base_url.rstrip("/") == _acemusic_hosted_base_url().rstrip("/"):
            # No request ever leaves for a host known to have retired this API.
            raise MusicRequestError(
                f"The hosted ACE Music API ({_acemusic_hosted_base_url()}) is retired (HTTP 410): pass "
                "--acemusic-base-url with the URL of a self-hosted ACE-Step API server."
            )

        cfg = AceMusicBackendConfig(
            base_url=str(getattr(args, "acemusic_base_url", None) or _acemusic_default_base_url()),
            api_key=getattr(args, "acemusic_api_key", None) or _acemusic_default_api_key(),
        )
        backend = AceMusicBackend(config=cfg)
        return MusicManager(backend=backend)

    if backend_kind == "elevenlabs":
        from .backends.elevenlabs_music import ElevenLabsMusicBackend, ElevenLabsMusicBackendConfig

        cfg = ElevenLabsMusicBackendConfig(
            base_url=str(getattr(args, "elevenlabs_base_url", None) or _elevenlabs_default_base_url()),
            api_key=getattr(args, "elevenlabs_api_key", None) or _elevenlabs_default_api_key(),
            model=str(getattr(args, "elevenlabs_model", None) or "music_v1"),
            # (a --model-id was checked above: it can only name elevenlabs/music_v1)
            output_format=str(getattr(args, "elevenlabs_output_format", "") or "").strip() or None,
            composition_mode=str(getattr(args, "composition_mode", "auto") or "auto"),
        )
        backend = ElevenLabsMusicBackend(config=cfg)
        return MusicManager(backend=backend)

    if backend_kind == "acestep":
        from .backends.acestep import AceStepBackend, AceStepBackendConfig

        if not model_id:
            model_id = _default_model_id_for_backend("acestep") or ""
        if not model_id:
            raise MusicRequestError("No default model is configured for engine=acestep; pass --model-id explicitly.")
        allow_download = _downloads_allowed(args)
        cfg = AceStepBackendConfig(
            auto_retry_cpu_on_mps_error=bool(getattr(args, "allow_cpu_retry", False)),
            model_id=model_id,
            device=str(getattr(args, "device", "auto") or "auto"),
            torch_dtype=str(getattr(args, "dtype", "auto") or "auto"),
            num_inference_steps=int(getattr(args, "steps")) if getattr(args, "steps", None) is not None else None,
            duration_s=_duration(args),
            guidance_scale=float(getattr(args, "guidance_scale")) if getattr(args, "guidance_scale", None) is not None else None,
            shift=float(getattr(args, "shift")) if getattr(args, "shift", None) is not None else 3.0,
            revision=str(getattr(args, "revision", "") or "").strip() or None,
            local_files_only=not allow_download,
        )
        backend = AceStepBackend(config=cfg)
        return MusicManager(backend=backend)

    if backend_kind == "diffusers":
        from .backends.diffusers_audio import DiffusersAudioBackend, DiffusersAudioBackendConfig

        if not model_id:
            raise MusicRequestError("Missing --model-id for backend=diffusers.")
        cfg = DiffusersAudioBackendConfig(
            auto_retry_cpu_on_mps_error=bool(getattr(args, "allow_cpu_retry", False)),
            model_id=model_id,
            device=str(getattr(args, "device", "auto") or "auto"),
            torch_dtype=str(getattr(args, "dtype", "auto") or "auto"),
            pipeline_class=str(getattr(args, "pipeline_class") or "").strip() or None,
            num_inference_steps=int(getattr(args, "steps", None) or 50),
            duration_s=_duration(args),
            guidance_scale=float(getattr(args, "guidance_scale")) if getattr(args, "guidance_scale", None) is not None else None,
        )
        backend = DiffusersAudioBackend(config=cfg)
        return MusicManager(backend=backend)

    if backend_kind == "musicgen":
        from .backends.musicgen import MusicGenBackend, MusicGenBackendConfig

        if not model_id:
            model_id = _default_model_id_for_backend("musicgen") or ""
        if not model_id:
            raise MusicRequestError("No default model is configured for engine=musicgen; pass --model-id explicitly.")
        cfg = MusicGenBackendConfig(
            model_id=model_id,
            device=str(getattr(args, "device", "auto") or "auto"),
            torch_dtype=str(getattr(args, "dtype", "auto") or "auto"),
            duration_s=_duration(args),
            guidance_scale=float(getattr(args, "guidance_scale")) if getattr(args, "guidance_scale", None) is not None else 3.0,
        )
        backend = MusicGenBackend(config=cfg)
        return MusicManager(backend=backend)

    if backend_kind == "stable-audio":
        from .backends.stable_audio import StableAudioBackend, StableAudioBackendConfig

        if not model_id:
            model_id = _default_model_id_for_backend("stable-audio") or ""
        if not model_id:
            raise MusicRequestError("No default model is configured for engine=stable-audio; pass --model-id explicitly.")
        cfg = StableAudioBackendConfig(
            torch_compile=bool(getattr(args, "torch_compile", False)),
            auto_retry_cpu_on_mps_error=bool(getattr(args, "allow_cpu_retry", False)),
            model_id=model_id,
            device=str(getattr(args, "device", "auto") or "auto"),
            duration_s=_duration(args),
            num_inference_steps=int(getattr(args, "steps", None) or 8),
            guidance_scale=float(getattr(args, "guidance_scale")) if getattr(args, "guidance_scale", None) is not None else 1.0,
        )
        backend = StableAudioBackend(config=cfg)
        return MusicManager(backend=backend)

    if backend_kind == "stable-audio-3":
        from .backends.stable_audio_3 import StableAudio3Backend, StableAudio3BackendConfig

        if not model_id:
            model_id = _default_model_id_for_backend("stable-audio-3") or ""
        if not model_id:
            raise MusicRequestError("No default model is configured for engine=stable-audio-3; pass --model-id explicitly.")
        cfg = StableAudio3BackendConfig(
            torch_compile=bool(getattr(args, "torch_compile", False)),
            auto_retry_cpu_on_mps_error=bool(getattr(args, "allow_cpu_retry", False)),
            model_id=model_id,
            device=str(getattr(args, "device", "auto") or "auto"),
            torch_dtype=str(getattr(args, "dtype", "auto") or "auto"),
            duration_s=_duration(args),
            num_inference_steps=int(getattr(args, "steps", None) or 8),
            guidance_scale=float(getattr(args, "guidance_scale")) if getattr(args, "guidance_scale", None) is not None else 1.0,
        )
        backend = StableAudio3Backend(config=cfg)
        return MusicManager(backend=backend)

    if backend_kind == "minimax-music3":
        from .backends.minimax_music3 import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

        # No --model-id: the backend's default rule decides (the 8-bit MLX package where it can run
        # with these settings, else the published weights) and records which.
        # Never start a download of many GB unasked: only an explicit --download allows it.
        allow_download = _download_explicitly_allowed(args)
        overrides: dict[str, Any] = {}
        if getattr(args, "steps", None) is not None:
            overrides["num_inference_steps"] = int(getattr(args, "steps"))
        if getattr(args, "guidance_scale", None) is not None:
            overrides["guidance_scale"] = float(getattr(args, "guidance_scale"))
        if getattr(args, "lm_bits", None) is not None:
            overrides["lm_bits"] = int(getattr(args, "lm_bits"))
        try:
            cfg = MiniMaxMusic3BackendConfig(
                model_id=model_id or None,
                runtime=str(getattr(args, "runtime", "auto") or "auto"),
                device=str(getattr(args, "device", "auto") or "auto"),
                dtype=str(getattr(args, "dtype", "auto") or "auto"),
                memory_mode=str(getattr(args, "memory_mode", "auto") or "auto"),
                duration_s=_duration(args),
                before_generate=_print_sent_caption(args),
                revision=str(getattr(args, "revision", "") or "").strip() or None,
                local_files_only=not allow_download,
                progress=_stderr_progress("minimax-music3") if bool(getattr(args, "verbose", False)) else None,
                **overrides,
            )
        except ValueError as e:
            raise MusicRequestError(str(e)) from e
        backend = MiniMaxMusic3Backend(config=cfg)
        return MusicManager(backend=backend)

    if backend_kind == "heartmula":
        from .backends.heartmula import HeartMuLaBackend, HeartMuLaBackendConfig

        # 22.4 GB over three repositories: only an explicit --download fetches them.
        allow_download = _download_explicitly_allowed(args)
        overrides: dict[str, Any] = {}
        if getattr(args, "steps", None) is not None:
            overrides["codec_steps"] = int(getattr(args, "steps"))
        if getattr(args, "guidance_scale", None) is not None:
            overrides["guidance_scale"] = float(getattr(args, "guidance_scale"))
        memory_mode = str(getattr(args, "memory_mode", "auto") or "auto")
        try:
            cfg = HeartMuLaBackendConfig(
                model_id=model_id or None,
                runtime=str(getattr(args, "runtime", "auto") or "auto"),
                device=str(getattr(args, "device", "auto") or "auto"),
                dtype=str(getattr(args, "dtype", "auto") or "auto"),
                memory_mode="resident" if memory_mode == "auto" else memory_mode,
                duration_s=_duration(args),
                before_generate=_print_sent_tags(args),
                revision=str(getattr(args, "revision", "") or "").strip() or None,
                local_files_only=not allow_download,
                progress=_stderr_progress("heartmula") if bool(getattr(args, "verbose", False)) else None,
                **overrides,
            )
        except ValueError as e:
            raise MusicRequestError(str(e)) from e
        backend = HeartMuLaBackend(config=cfg)
        return MusicManager(backend=backend)

    if backend_kind == "acestep15":
        from .backends.acestep15 import AceStep15Backend, AceStep15BackendConfig

        # 6.3 GB in one repository: only an explicit --download fetches it.
        allow_download = _download_explicitly_allowed(args)
        overrides: dict[str, Any] = {}
        if getattr(args, "steps", None) is not None:
            overrides["steps"] = int(getattr(args, "steps"))
        if getattr(args, "shift", None) is not None:
            overrides["shift"] = float(getattr(args, "shift"))
        try:
            cfg = AceStep15BackendConfig(
                model_id=model_id or None,
                runtime=str(getattr(args, "runtime", "auto") or "auto"),
                device=str(getattr(args, "device", "auto") or "auto"),
                dtype=str(getattr(args, "dtype", "auto") or "auto"),
                duration_s=_duration(args),
                before_generate=_print_sent_tags(args),
                revision=str(getattr(args, "revision", "") or "").strip() or None,
                local_files_only=not allow_download,
                progress=_stderr_progress("acestep15") if bool(getattr(args, "verbose", False)) else None,
                **overrides,
            )
        except ValueError as e:
            raise MusicRequestError(str(e)) from e
        backend = AceStep15Backend(config=cfg)
        return MusicManager(backend=backend)

    raise MusicRequestError(f"Unknown --backend: {backend_kind!r}")


def _stderr_progress(label: str):
    """progress(stage, done, total) printer: one line per stage per ~10%, plus the last step."""

    last: dict[str, int] = {}

    def _progress(stage: str, done: int, total: int) -> None:
        total = max(1, int(total))
        bucket = int(10 * int(done) / total)
        if int(done) < total and last.get(stage) == bucket:
            return
        last[stage] = bucket
        print(f"{label}: {stage} {int(done)}/{total}", file=sys.stderr, flush=True)

    return _progress


def _wav_facts(data: bytes) -> tuple[Optional[float], Optional[int], Optional[int]]:
    """(seconds, sample rate, channels) measured from WAV bytes; Nones for other formats."""

    try:
        with wave.open(io.BytesIO(bytes(data)), "rb") as wf:
            rate = int(wf.getframerate())
            return (wf.getnframes() / float(rate) if rate else None), rate, int(wf.getnchannels())
    except Exception:
        return None, None, None


def _format_run_summary(metadata: Any, data: bytes, *, wall_s: float) -> str:
    """One line saying what ran, where, in which precision, how long, and what came out.

    Device and dtype are always named ("unreported" when a backend does not say), so
    a user can tell a GPU run from a processor run without reading metadata.
    """

    meta = dict(metadata or {}) if isinstance(metadata, dict) else {}
    parts = [f"backend={meta.get('backend') or 'unreported'}"]
    model = meta.get("model_id") or meta.get("model")
    if model:
        parts.append(f"model={model}")
    if meta.get("runtime"):
        parts.append(f"runtime={meta['runtime']}")
    parts.append(f"device={meta.get('device') or 'unreported'}")
    if meta.get("device_fallback_from"):
        parts.append(f"device_fallback_from={meta['device_fallback_from']} (--allow-cpu-retry)")
    dtype = meta.get("dtype")
    if dtype is None and isinstance(meta.get("model_half"), bool):
        dtype = "float16" if meta["model_half"] else "float32"
    parts.append(f"dtype={str(dtype).replace('torch.', '') if dtype else 'unreported'}")
    seconds, rate, channels = _wav_facts(data)
    if seconds is not None:
        parts.append(f"audio={seconds:.2f}s@{rate}Hz/{channels}ch")
    parts.append(f"wall={float(wall_s):.1f}s")
    if meta.get("memory_mode"):
        parts.append(f"memory_mode={meta['memory_mode']}")
    if isinstance(meta.get("ended_by_end_token"), bool):
        parts.append(f"ended_by_end_token={'yes' if meta['ended_by_end_token'] else 'no'}")
    if meta.get("seed") is not None:
        parts.append(f"seed={meta['seed']}")
    timings = meta.get("timings")
    if isinstance(timings, dict) and timings:
        stages = ", ".join(
            f"{name}={float(value):.1f}s" for name, value in timings.items() if isinstance(value, (int, float))
        )
        if stages:
            parts.append(f"timings[{stages}]")
    if meta.get("fallback_events"):
        parts.append(f"fallbacks={','.join(str(e) for e in meta['fallback_events'])}")
    return "run: " + " ".join(parts)


def decode_lyrics_text(text: Optional[str]) -> Optional[str]:
    """`--lyrics` / `/lyrics`: the two characters backslash-n are a line break (a shell
    or a one-line REPL command cannot carry a real one)."""

    if text is None:
        return None
    return str(text).replace("\\n", "\n")


def read_lyrics_file(path_value: str) -> str:
    """UTF-8 text (a leading byte-order mark is dropped); an empty file is an error, not a
    silent instrumental."""

    path = Path(str(path_value)).expanduser()
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read the lyrics file {path}: {exc}") from exc
    if not text.strip():
        raise ValueError(f"The lyrics file {path} is empty: write the lyrics in it, or ask for an instrumental.")
    return text


def _metadata_path(args: argparse.Namespace, out_path: Path) -> Optional[Path]:
    value = getattr(args, "metadata_out", None)
    if not value:
        return None
    if str(value).strip().lower() == "auto":
        return out_path.with_suffix(".json")
    return Path(str(value)).expanduser()


def _write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    def _plain(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): _plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [_plain(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None  # strict JSON: no NaN or Infinity
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        tolist = getattr(value, "tolist", None)
        return _plain(tolist()) if callable(tolist) else str(value)

    text = json.dumps(_plain(dict(metadata or {})), indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
    _write_bytes(path, (text + "\n").encode("utf-8"))


def _lyrics_from_args(args: argparse.Namespace) -> Optional[str]:
    lyrics = getattr(args, "lyrics", None)
    lyrics_file = getattr(args, "lyrics_file", None)
    if lyrics_file:
        if lyrics:
            raise ValueError("Pass either --lyrics or --lyrics-file, not both.")
        return read_lyrics_file(lyrics_file)
    return decode_lyrics_text(lyrics)


def _print_sent_caption(args: argparse.Namespace):
    """With --print-plan (or REPL /print-plan on): print the exact caption and lyrics the
    model receives, right before it generates (after every planning and hint step)."""

    def _hook(sent: dict[str, Any]) -> None:
        if not bool(getattr(args, "print_plan", False)):
            return
        print("Caption sent to the model:", file=sys.stderr)
        for line in str(sent.get("caption") or "").split("\n"):
            print(f"  {line}", file=sys.stderr)
        print("Lyrics sent to the model:", file=sys.stderr)
        for line in str(sent.get("lyrics") or "").split("\n"):
            print(f"  {line}", file=sys.stderr)
        sys.stderr.flush()

    return _hook


def _print_sent_tags(args: argparse.Namespace):
    """With --print-plan: the exact tags (HeartMuLa) or caption (ACE-Step 1.5) and lyrics the model
    receives, right before it generates."""

    def _hook(sent: dict[str, Any]) -> None:
        if not bool(getattr(args, "print_plan", False)):
            return
        if "caption" in sent:
            print(f"Caption sent to the model: {sent.get('caption') or ''}", file=sys.stderr)
        else:
            print(f"Tags sent to the model: {sent.get('tags') or ''}", file=sys.stderr)
        print("Lyrics sent to the model:", file=sys.stderr)
        for line in str(sent.get("lyrics") or "").split("\n"):
            print(f"  {line}", file=sys.stderr)
        sys.stderr.flush()

    return _hook


def _tail_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """MiniMax-Music3 tail-handling switches the user set (unset ones keep the defaults)."""

    out: dict[str, Any] = {}
    for name in ("structure_fill", "silence_after_song_end", "fade_out_s"):
        value = getattr(args, name, None)
        if value is not None:
            out[name] = value
    return out


#: Notes about the finished audio: printed after the run line, not when raised.
AFTER_RUN_NOTE_CODES = frozenset({"song_ended_before_duration"})


def _print_after_run_notes(metadata: Any, stream: Any) -> None:
    for note in (metadata or {}).get("notes_after_run") or ():
        print(f"NOTE: {' '.join(str(note).split())}", file=stream, flush=True)


@contextlib.contextmanager
def _request_notes(stream: Any):
    """Print each request warning (MusicRequestWarning, raised before a generation
    starts) once, as a ``NOTE:`` line on `stream`. Notes about the finished audio
    (`AFTER_RUN_NOTE_CODES`) are left to `_print_after_run_notes`, after the run line."""

    import warnings

    from .prompt_planner import MusicRequestWarning

    seen: set[str] = set()
    with warnings.catch_warnings():
        warnings.simplefilter("always", MusicRequestWarning)
        original = warnings.showwarning

        def _show(message, category, filename, lineno, file=None, line=None):  # noqa: ANN001
            if isinstance(category, type) and issubclass(category, MusicRequestWarning):
                if getattr(message, "code", "") in AFTER_RUN_NOTE_CODES:
                    return
                text = " ".join(str(message).split())
                if text not in seen:
                    seen.add(text)
                    print(f"NOTE: {text}", file=stream, flush=True)
                return
            original(message, category, filename, lineno, file, line)

        warnings.showwarning = _show
        yield


#: The engines whose songs default to 30 s and take real compute: the CLI states the length first.
_LENGTH_LINE_ENGINES = _SONG_ENGINES | frozenset({"acestep15"})


def _duration_line(args: argparse.Namespace) -> Optional[str]:
    """For the song engines (seconds to minutes of compute): the length about to be generated, and why."""

    engine = str(getattr(args, "backend", "") or "").strip().lower()
    if engine not in _LENGTH_LINE_ENGINES:
        return None
    length, origin = _duration_and_source(args)
    source = {"request": "--duration", "composition_plan": "the composition plan's sections"}.get(origin, "default; --duration to change")
    early = "; the model may end it earlier (--allow-early-end)" if getattr(args, "allow_early_end", False) else ""
    return f"Generating {length:g} s with {engine} ({source}){early}."


def _generate_asset(mm: Any, prompt: str, **kwargs: Any) -> tuple[bytes, dict[str, Any], float]:
    """Generate through the manager and keep the backend metadata for the run summary."""

    started = time.monotonic()
    out = mm.generate_audio(prompt, **kwargs)
    wall_s = time.monotonic() - started
    if isinstance(out, dict):
        raise TypeError("MusicManager returned an artifact reference; the CLI expects audio bytes.")
    return bytes(out.data), dict(out.metadata or {}), wall_s


def _backend_extra_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Request keywords only some backends understand, sent only to them (`positive_styles` is a
    typed request field the manager fills; it is sent to the engines whose model has a style
    input, other engines get the styles through the planner's prompt)."""

    backend_kind = _engine_name(args).strip().lower()
    extra: dict[str, Any] = {}
    if backend_kind == "minimax-music3":
        if getattr(args, "allow_early_end", False):
            extra["allow_early_end"] = True
        # The caption is this model's only input for style: the backend writes explicit
        # --style tags into it (other engines get them through the plan/prompt).
        styles = _split_style_values(getattr(args, "positive_styles", None))
        if styles:
            extra["positive_styles"] = list(styles)
        # Per-request settings: the REPL changes them without reloading the model.
        extra.update(_tail_overrides(args))
    if backend_kind == "heartmula":
        if getattr(args, "allow_early_end", False):
            extra["allow_early_end"] = True
        # Explicit --style words become tags next to the prompt's.
        styles = _split_style_values(getattr(args, "positive_styles", None))
        if styles:
            extra["positive_styles"] = list(styles)
    if backend_kind == "acestep15":
        # Explicit --style words are appended to the caption; --shift is a per-request setting.
        styles = _split_style_values(getattr(args, "positive_styles", None))
        if styles:
            extra["positive_styles"] = list(styles)
        if getattr(args, "shift", None) is not None:
            extra["shift"] = float(getattr(args, "shift"))
    return extra


def _native_lyrics_supported(backend_kind: str) -> bool:
    return str(backend_kind or "").strip().lower() in {"acemusic", "elevenlabs", "acestep", "minimax-music3", "heartmula", "acestep15"}


def _load_composition_plan(path_value: Optional[str]) -> Optional[dict[str, Any]]:
    text = str(path_value or "").strip()
    if not text:
        return None
    path = Path(text).expanduser()
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise MusicRequestError(f"Could not read --composition-plan JSON from {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MusicRequestError("--composition-plan must point to a JSON object.")
    return dict(parsed)


def _resolve_generation_text(
    args: argparse.Namespace, prompt: str, lyrics: Optional[str]
) -> tuple[str, Optional[str], dict[str, Any], Optional[Any]]:
    """Resolve local prompt expansion, lyrics, and music metadata for one request."""

    backend_kind = _engine_name(args).strip().lower()
    duration = _duration(args)
    positive_styles = _split_style_values(getattr(args, "positive_styles", None))
    negative_styles = _split_style_values(getattr(args, "negative_styles", None))
    plan_request = MusicPlanningRequest(
        prompt=str(prompt or ""),
        lyrics=lyrics,
        vocal_language=getattr(args, "vocal_language", None),
        duration_s=duration,
        bpm=getattr(args, "bpm", None),
        keyscale=getattr(args, "keyscale", None),
        timesignature=getattr(args, "timesignature", None),
        positive_styles=positive_styles,
        negative_styles=negative_styles,
        instrumental=bool(getattr(args, "instrumental", False)),
        enhance_prompt=bool(getattr(args, "enhance_prompt", False)),
        structure_prompt=bool(getattr(args, "structure_prompt", True)),
        auto_lyrics=bool(getattr(args, "auto_lyrics", False)),
        backend=backend_kind,
        # Resolve the backend's default model when none was given, so
        # checkpoint-aware planning (caption sensitivity) sees the real target.
        model_id=getattr(args, "model_id", None) or _default_model_id_for_backend(backend_kind, args),
    )
    plan = create_music_prompt_plan(
        plan_request,
        mode=str(getattr(args, "text_planner", "deterministic") or "deterministic"),
    )
    compiled = compile_music_prompt_plan(
        plan,
        backend=backend_kind,
        native_lyrics_supported=_native_lyrics_supported(backend_kind),
    )

    if bool(getattr(args, "print_plan", False)):
        print("Effective music plan:", file=sys.stderr)
        engine_source = _value_source(args, "backend") or ("--model-id" if getattr(args, "_engine_note", None) else "")
        print(f"  engine: {_engine_name(args)}" + (f" (from {engine_source})" if engine_source else ""), file=sys.stderr)
        print(f"  prompt: {plan.prompt}", file=sys.stderr)
        print(f"  lyrics: {plan.lyrics or 'none'}", file=sys.stderr)
        print(f"  bpm: {plan.bpm if plan.bpm is not None else 'auto'}", file=sys.stderr)
        print(f"  keyscale: {plan.keyscale or 'auto'}", file=sys.stderr)
        print(f"  timesignature: {plan.timesignature or 'auto'}", file=sys.stderr)
        if positive_styles:
            print(f"  positive_styles: {', '.join(positive_styles)}", file=sys.stderr)
        if negative_styles:
            print(f"  negative_styles: {', '.join(negative_styles)}", file=sys.stderr)
        print(f"  structured_prompt: {'yes' if plan.structured_prompt else 'no'}", file=sys.stderr)
        print(f"  planner_backend: {plan.planner_backend}", file=sys.stderr)
        print(f"  generated_fields: {', '.join(plan.generated_fields) if plan.generated_fields else 'none'}", file=sys.stderr)
        print(f"  warnings: {', '.join(compiled.metadata.get('planner_warnings') or ()) or 'none'}", file=sys.stderr)
    else:
        # Caption-policy warnings must be visible without --print-plan: they tell
        # the user their caption was compacted or that they overrode a known risk.
        caption_warnings = [
            w for w in (compiled.metadata.get("planner_warnings") or ()) if "caption" in str(w)
        ]
        if caption_warnings:
            print(f"NOTE planner: {', '.join(caption_warnings)}", file=sys.stderr)

    return compiled.prompt, compiled.lyrics, dict(compiled.metadata), compiled.composition_plan


def _model_block(mm: Any) -> Any:
    getter = getattr(getattr(mm, "backend", None), "get_capabilities", None)
    caps = getter() if callable(getter) else None
    return getattr(caps, "model_capabilities", None) if caps is not None else None


def _task_for(args: argparse.Namespace, mm: Any) -> Optional[str]:
    """--task, else None: MusicManager uses the model's own task and records it
    (task_source); a model that does not make music says so here on stderr."""

    task = getattr(args, "task", None)
    if task:
        return str(task)
    block = _model_block(mm)
    if block is not None and "text_to_music" not in block.tasks and len(block.tasks) == 1:
        print(f"task: {block.tasks[0]} (the model's only task; --task to name it)", file=sys.stderr, flush=True)
    return None


def _check_writable(path: Path, flag: str) -> None:
    """Fail before generating, not after, when an output cannot be written."""

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise MusicRequestError(f"{flag} {path}: cannot create its directory ({exc.strerror or exc}).") from exc
    if path.is_dir():
        raise MusicRequestError(f"{flag} {path} is a directory; give a file path.")
    target = path if path.exists() else path.parent
    if not os.access(target, os.W_OK):
        raise MusicRequestError(f"{flag} {path}: not writable.")


def _output_format(args: argparse.Namespace, mm: Any) -> str:
    """--format, else the model's own first format (what MusicManager picks)."""

    from .music_manager import _backend_capabilities, default_output_format

    named = str(getattr(args, "format", None) or "").strip().lower()
    if named:
        return named
    caps = _backend_capabilities(mm.backend)
    fmt = default_output_format(caps, getattr(caps, "model_capabilities", None) if caps is not None else None)
    if not fmt:
        raise MusicRequestError("The selected engine does not say which format it writes: pass --format.")
    return fmt


def _cmd_t2m(args: argparse.Namespace) -> int:
    mm = _make_manager_from_args(args)
    if not getattr(args, "out", None):
        args.out = f"out.{_output_format(args, mm)}"
    out_path = Path(str(args.out)).expanduser()
    _check_writable(out_path, "--out")
    metadata_path = _metadata_path(args, out_path)
    if metadata_path is not None:
        _check_writable(metadata_path, "--metadata-out")
    with _request_notes(sys.stderr):
        return _cmd_t2m_with_notes(args, mm)


def _planning_preflight(args: argparse.Namespace, mm: Any, lyrics: Optional[str]) -> None:
    """S2/B5: the CLI plans the text itself, so what that planning would fold away unsung
    (lyrics) or drop (negative styles) is decided first, by the shared `decide_request`;
    the manager decides the rest on the compiled request."""

    from .capabilities import decide_request

    block = _model_block(mm)
    if block is None:
        return
    # The whole request as the user gave it, decided as MusicManager decides a direct call:
    # every refusal the manager gives for a caller value is a refusal here too.
    features = {
        "prompt": str(getattr(args, "prompt", "") or "x"),
        "lyrics": lyrics,
        "auto_lyrics": bool(getattr(args, "auto_lyrics", False)),
        "instrumental": bool(getattr(args, "instrumental", False)),
        "negative_styles": list(_split_style_values(getattr(args, "negative_styles", None))) or None,
        "positive_styles": list(_split_style_values(getattr(args, "positive_styles", None))) or None,
        "vocal_language": getattr(args, "vocal_language", None),
        "negative_prompt": getattr(args, "negative", None),
        "duration_s": _duration(args),
        "num_inference_steps": getattr(args, "steps", None),
        "guidance_scale": getattr(args, "guidance_scale", None),
        "seed": getattr(args, "seed", None),
        "format": getattr(args, "format", None),
        "bpm": getattr(args, "bpm", None),
        "keyscale": getattr(args, "keyscale", None),
        "timesignature": getattr(args, "timesignature", None),
        "composition_plan": _load_composition_plan(getattr(args, "composition_plan", None)),
        "allow_early_end": bool(getattr(args, "allow_early_end", False)) or None,
        "fade_out_s": getattr(args, "fade_out_s", None),
    }
    if getattr(args, "task", None):
        features["task"] = args.task
    model_id = getattr(getattr(mm.backend, "get_capabilities", lambda: None)(), "model_id", None)
    decision = decide_request(block, features, planned=True, model_id=model_id)
    if decision.refused:
        raise MusicRequestError(decision.refusals[0])


def _request_fields(args: argparse.Namespace, mm: Any, plan_meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """B1: (request fields, metadata). The user's --bpm/--keyscale/--timesignature/
    --vocal-language are sent as theirs; a value the planner chose is sent only to a model
    that takes it, and otherwise recorded under planner_values_not_sent."""

    from .music_manager import route_planned_values

    explicit = {key: getattr(args, key, None) for key in ("vocal_language", "bpm", "keyscale", "timesignature")}
    send, not_sent = route_planned_values(_model_block(mm), explicit, plan_meta)
    metadata = {k: v for k, v in plan_meta.items() if k not in not_sent}
    if not_sent:
        metadata["planner_values_not_sent"] = dict(not_sent)
    fields = {k: v for k, v in send.items() if v is not None}
    metadata["duration_s"], metadata["duration_source"] = _duration_and_source(args)
    if bool(getattr(args, "instrumental", False)):
        fields["instrumental"] = True  # B3: the manager decides from the model's capabilities
    return fields, metadata


def _drop_unset(kwargs: dict[str, Any]) -> dict[str, Any]:
    """(c) Keys the user did not set are not sent at all."""

    return {k: v for k, v in kwargs.items() if v is not None}


def _cmd_t2m_with_notes(args: argparse.Namespace, mm: Any) -> int:
    user_lyrics = _lyrics_from_args(args)
    _planning_preflight(args, mm, user_lyrics)
    prompt, lyrics, plan_meta, planned_composition_plan = _resolve_generation_text(args, str(args.prompt), user_lyrics)
    fields, request_metadata = _request_fields(args, mm, plan_meta)
    # The user's --composition-plan is theirs (checked as a request value); the planner's
    # plan is handed over as planned: the manager attaches it only to a model that takes one.
    composition_plan = _load_composition_plan(getattr(args, "composition_plan", None))

    note = getattr(args, "_engine_note", None)
    if note:
        print(note, file=sys.stderr, flush=True)
    task = _task_for(args, mm)
    line = _duration_line(args)
    if line:
        print(line, file=sys.stderr, flush=True)
    wav, run_metadata, wall_s = _generate_asset(
        mm,
        prompt,
        **_drop_unset(
            dict(
                task=task,
                duration_s=_duration(args),
                format=getattr(args, "format", None) or None,
                num_inference_steps=int(args.steps) if args.steps is not None else None,
                guidance_scale=args.guidance_scale,
                seed=args.seed,
                negative_prompt=args.negative,
                lyrics=lyrics,
                composition_plan=composition_plan,
                planned_composition_plan=None if composition_plan is not None else planned_composition_plan,
                metadata=request_metadata,
                **fields,
                **_backend_extra_kwargs(args),
            )
        ),
    )
    out_path = Path(str(args.out)).expanduser()
    _write_bytes(out_path, wav)
    print(str(out_path))
    metadata_path = _metadata_path(args, out_path)
    if metadata_path is not None:
        try:
            _write_metadata(metadata_path, run_metadata)
            print(f"metadata: {metadata_path}", file=sys.stderr)
        except (OSError, TypeError, ValueError) as exc:
            # The audio is written: a metadata failure is reported, not a failed run.
            print(f"WARNING: could not write the metadata file {metadata_path}: {exc}", file=sys.stderr)
    print(_format_run_summary(run_metadata, wav, wall_s=wall_s), file=sys.stderr)
    _print_after_run_notes(run_metadata, sys.stderr)
    return 0


class MusicREPL(cmd.Cmd):
    """Interactive music generation shell with switchable engines."""

    prompt = "music> "
    ruler = ""

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.args = _copy_namespace(args)
        if not _engine_name(self.args):
            raise MusicRequestError(_no_engine_message())  # no implicit engine (main resolves one first)
        self.args.backend = _normalize_backend(_engine_name(self.args))
        self.out_dir = Path(str(getattr(self.args, "out_dir", ".") or ".")).expanduser()
        self.prefix = str(getattr(self.args, "prefix", "music") or "music").strip() or "music"
        self.open_outputs = bool(getattr(self.args, "open", False))
        self.current_prompt = str(getattr(self.args, "prompt", "") or "").strip()
        if getattr(self.args, "lyrics_file", None):
            if getattr(self.args, "lyrics", None):
                raise ValueError("Pass either --lyrics or --lyrics-file, not both.")
            self.args.lyrics = read_lyrics_file(self.args.lyrics_file)
        self._manager = None
        self._manager_dirty = True
        self._registry = None
        self._render_count = 0
        self._init_readline()
        self.intro = (
            "AbstractMusic REPL\n"
            "Type a prompt to generate music, or use /prompt then /run. Commands: /help, /status, /engines, /models, /exit"
        )

    def _get_registry(self):
        if self._registry is None:
            from .model_capabilities import MusicModelCapabilitiesRegistry

            self._registry = MusicModelCapabilitiesRegistry()
        return self._registry

    def _spec_for_model_id(self, model_id: str):
        reg = self._get_registry()
        try:
            return reg.get(str(model_id))
        except Exception:
            return None

    def _engine_for_model_id(self, model_id: str) -> str | None:
        spec = self._spec_for_model_id(model_id)
        if spec is None:
            return None
        for kind in spec.backend_kinds:
            if str(kind) in set(SUPPORTED_BACKENDS):
                return str(kind)
        return None

    def _effective_engine(self) -> str:
        return _engine_name(self.args).strip().lower()

    def _default_model_for_engine(self, engine: str) -> str | None:
        return _default_model_id_for_backend(str(engine), self.args)

    def _effective_model_id(self) -> str | None:
        explicit = getattr(self.args, "model_id", None)
        if explicit:
            return str(explicit)
        return self._default_model_for_engine(self._effective_engine())

    def _ensure_engine_model_consistency(self, *, reason: str) -> None:
        model_id = getattr(self.args, "model_id", None)
        if not model_id:
            return
        expected_engine = self._engine_for_model_id(str(model_id))
        current_engine = self._effective_engine()
        if expected_engine and expected_engine != current_engine:
            setattr(self.args, "model_id", None)
            self._mark_dirty()
            print(
                f"model: default (cleared; {model_id} belongs to engine {expected_engine}, current engine {current_engine}; {reason})"
            )

    def _init_readline(self) -> None:
        try:
            import atexit
            import readline  # type: ignore
        except Exception:
            return
        hist_dir = Path.home() / ".abstractmusic"
        hist_dir.mkdir(parents=True, exist_ok=True)
        hist_path = hist_dir / "repl_history"
        try:
            readline.read_history_file(str(hist_path))
        except FileNotFoundError:
            pass
        except Exception:
            pass
        try:
            readline.set_history_length(2000)
        except Exception:
            pass

        def _save_history() -> None:
            try:
                readline.write_history_file(str(hist_path))
            except Exception:
                pass

        atexit.register(_save_history)

    def parseline(self, line: str):  # type: ignore[override]
        line = str(line or "").strip()
        if line.startswith("/"):
            line = line[1:].lstrip()
            if not line:
                return None, None, line
            pieces = line.split(None, 1)
            cmd_name = pieces[0].replace("-", "_")
            arg = pieces[1] if len(pieces) > 1 else ""
            parsed_line = f"{cmd_name} {arg}".strip()
            return cmd_name, arg, parsed_line
        return super().parseline(line)

    def emptyline(self) -> bool:
        return False

    def _mark_dirty(self) -> None:
        self._manager_dirty = True

    def _get_manager(self):
        if self._manager is None or self._manager_dirty:
            try:
                self._manager = _make_manager_from_args(self.args)
            except (SystemExit, MusicRequestError) as e:
                raise ValueError(str(e)) from e
            self._manager_dirty = False
        return self._manager

    def _next_output_path(self) -> Path:
        self._render_count += 1
        stamp = _timestamp_id()
        fmt = _output_format(self.args, self._get_manager())
        return self.out_dir / f"{self.prefix}-{stamp}-{self._render_count:03d}.{fmt}"

    @staticmethod
    def _tokens(arg: str) -> list[str]:
        try:
            return shlex.split(str(arg or ""))
        except ValueError as e:
            raise ValueError(f"Could not parse command: {e}") from e

    def _set_optional_text(self, name: str, arg: str, label: str) -> None:
        value = str(arg or "").strip()
        if value.lower() in {"", "clear", "none", "null", "off"}:
            setattr(self.args, name, None)
            print(f"{label} cleared")
        else:
            setattr(self.args, name, value)
            print(f"{label}: {value}")

    def _set_optional_int(self, name: str, arg: str, label: str) -> None:
        value = str(arg or "").strip()
        if value.lower() in {"", "clear", "none", "null", "auto", "off"}:
            setattr(self.args, name, None)
            print(f"{label}: auto")
            return
        parsed = int(value)
        setattr(self.args, name, parsed)
        print(f"{label}: {parsed}")

    def _set_optional_float(self, name: str, arg: str, label: str, *, clear_to_none: bool = True) -> None:
        value = str(arg or "").strip()
        if not value and not clear_to_none:
            print(f"{label}: {getattr(self.args, name, None)}")
            return
        if clear_to_none and value.lower() in {"", "clear", "none", "null", "auto", "off"}:
            setattr(self.args, name, None)
            print(f"{label}: auto")
            return
        parsed = float(value)
        setattr(self.args, name, parsed)
        print(f"{label}: {parsed:g}")

    def _set_bool_flag(self, name: str, arg: str, label: str) -> None:
        value = str(arg or "").strip().lower()
        if not value:
            print(f"{label}: {'on' if bool(getattr(self.args, name, False)) else 'off'}")
            return
        if value in {"1", "on", "true", "yes"}:
            setattr(self.args, name, True)
            print(f"{label}: on")
            return
        if value in {"0", "off", "false", "no", "clear", "none"}:
            setattr(self.args, name, False)
            print(f"{label}: off")
            return
        print(f"Usage: /{label} [on|off]")

    def _generate(self, prompt: str | None = None) -> None:
        prompt = str(prompt or "").strip()
        if prompt:
            self.current_prompt = prompt
        else:
            prompt = self.current_prompt
        if not prompt:
            print("Usage: /prompt <text>, then /run; or /generate <prompt>")
            return
        mm = self._get_manager()
        backend_kind = self._effective_engine()
        effective_model = self._effective_model_id()
        if backend_kind == "diffusers" and not effective_model:
            print("ERROR: engine=diffusers requires /model <huggingface_repo_id>", file=sys.stderr)
            return
        with _request_notes(sys.stdout):
            self._generate_with_notes(mm, prompt, backend_kind, effective_model)

    def _generate_with_notes(self, mm: Any, prompt: str, backend_kind: str, effective_model: Optional[str]) -> None:
        user_lyrics = decode_lyrics_text(getattr(self.args, "lyrics", None))
        _planning_preflight(self.args, mm, user_lyrics)
        request_prompt, request_lyrics, plan_meta, planned_composition_plan = _resolve_generation_text(
            self.args, prompt, user_lyrics
        )
        fields, request_metadata = _request_fields(self.args, mm, plan_meta)
        composition_plan = _load_composition_plan(getattr(self.args, "composition_plan", None))
        duration = _duration(self.args)
        model_suffix = ""
        if getattr(self.args, "model_id", None) is None and self._default_model_for_engine(backend_kind):
            model_suffix = " [default]"
        source = "" if _duration_given(self.args) else ", engine default; /duration to change"
        print(f"Generating with {backend_kind} (model={effective_model or 'unset'}{model_suffix}, {duration:g}s{source})...")
        wav, run_metadata, wall_s = _generate_asset(
            mm,
            request_prompt,
            **_drop_unset(
                dict(
                    task=_task_for(self.args, mm),
                    duration_s=duration,
                    format=getattr(self.args, "format", None) or None,
                    num_inference_steps=int(getattr(self.args, "steps")) if getattr(self.args, "steps", None) is not None else None,
                    guidance_scale=getattr(self.args, "guidance_scale", None),
                    seed=getattr(self.args, "seed", None),
                    negative_prompt=getattr(self.args, "negative", None),
                    lyrics=request_lyrics,
                    composition_plan=composition_plan,
                    planned_composition_plan=None if composition_plan is not None else planned_composition_plan,
                    metadata=request_metadata,
                    **fields,
                    **_backend_extra_kwargs(self.args),
                )
            ),
        )
        out_path = self._next_output_path()
        _write_bytes(out_path, wav)
        print(f"Saved: {out_path}")
        print(_format_run_summary(run_metadata, wav, wall_s=wall_s))
        _print_after_run_notes(run_metadata, sys.stdout)
        if self.open_outputs:
            _open_file(out_path)

    def default(self, line: str) -> None:
        line = str(line or "").strip()
        if not line:
            return
        if line.startswith("!"):
            print("Shell escapes are not supported in this REPL.")
            return
        try:
            self.current_prompt = line
            self._generate(line)
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)

    def do_help(self, arg: str = "") -> None:  # noqa: D401
        """Show REPL commands."""
        _ = arg
        print("Core commands:")
        print("  /status                  Show current engine + effective model + key params")
        print("  /engines                 List engines and their default models")
        print(
            "  /engine <name>           Select engine (acemusic, elevenlabs, acestep, acestep15, diffusers, musicgen, "
            "stable-audio, stable-audio-3, minimax-music3, heartmula)"
        )
        print("  /models                  List known models (grouped by engine)")
        print("  /model <id|default>      Select model id (auto-switches engine when known)")
        print("")
        print("Generation:")
        print("  /prompt <text|clear>     Set or clear the session prompt")
        print("  /run                     Generate from current prompt")
        print("  /generate <prompt>       Generate from a prompt (bare prompt also works)")
        print("")
        print("Common params:")
        print("  /download <on|off>       Allow/disallow downloading missing HF model files")
        print("  /duration <seconds|default>  Duration in seconds (default: the engine's; MiniMax-Music3 30)")
        print("  /style <tags|clear>      Set positive style/instrument tags (comma-separated)")
        print("  /negative-style <tags|clear> Set negative style tags to avoid (comma-separated)")
        print("  /steps <n|auto>          Inference steps")
        print("  /seed <n|auto>           Seed")
        print("  /format <wav|mp3|flac>   Output format (remote backends may support more)")
        print("  /device <auto|mps|cuda|cpu>")
        print("  /dtype <auto|float16|bfloat16|float32>")
        print("  /runtime <auto|mlx|torch>        MiniMax-Music3 runtime")
        print("  /memory-mode <auto|resident|staged>  MiniMax-Music3 memory mode")
        print("  /early-end <on|off>              MiniMax-Music3: let the model end the song before the duration")
        print("  /structure-fill <on|off>         MiniMax-Music3: instrumental sections around short lyrics")
        print("  /silence-after-end <on|off>      MiniMax-Music3: silence after the model's end of song")
        print("  /fade-out <seconds|default>      MiniMax-Music3: fade at the cut (0 = none)")
        print("  /lyrics <text|clear>     Session lyrics; type \\n for a line break")
        print("  /lyrics-file <path>      Session lyrics from a UTF-8 text file (multi-line lyrics)")
        print("  /verbose <on|off>        Show/hide backend logs")
        print("")
        print("Session:")
        print("  /params                  Show all settings")
        print("  /out <dir>               Output directory")
        print("  /prefix <name>           Output filename prefix")
        print("  /exit                    Quit")

    def do_exit(self, arg: str = "") -> bool:
        _ = arg
        return True

    def do_quit(self, arg: str = "") -> bool:
        return self.do_exit(arg)

    def do_q(self, arg: str = "") -> bool:
        return self.do_exit(arg)

    def do_EOF(self, arg: str = "") -> bool:  # noqa: N802
        print("")
        return self.do_exit(arg)

    def do_generate(self, arg: str) -> None:
        try:
            self._generate(arg)
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)

    def do_run(self, arg: str = "") -> None:
        _ = arg
        self.do_generate("")

    def do_prompt(self, arg: str = "") -> None:
        value = str(arg or "").strip()
        if not value:
            print(self.current_prompt or "none")
            return
        if value.lower() in {"clear", "none", "null", "off"}:
            self.current_prompt = ""
            print("prompt cleared")
            return
        self.current_prompt = value
        print(f"prompt: {self.current_prompt}")

    def do_status(self, arg: str = "") -> None:
        _ = arg
        engine = self._effective_engine()
        explicit_model = getattr(self.args, "model_id", None)
        effective_model = self._effective_model_id()
        if explicit_model:
            print(f"engine: {engine}")
            print(f"model: {explicit_model}")
        else:
            print(f"engine: {engine}")
            print(f"model: default ({effective_model or 'unset'})")

        spec = self._spec_for_model_id(str(effective_model)) if effective_model else None
        if spec is not None:
            rec = "recommended" if spec.recommended else "candidate"
            max_dur = f"{spec.max_duration_s:g}s" if spec.max_duration_s is not None else "n/a"
            locality = "remote" if bool(spec.raw.get("remote", False)) else "local"
            print(f"provider: {spec.provider} ({rec}, {locality}, status={spec.status}, max_duration={max_dur})")

        print(f"duration: {_duration(self.args):g}s")
        print(f"steps: {getattr(self.args, 'steps', None) or 'auto'}")
        print(f"seed: {getattr(self.args, 'seed', None) if getattr(self.args, 'seed', None) is not None else 'auto'}")
        print(f"format: {str(getattr(self.args, 'format', 'wav') or 'wav')}")
        print(f"style: {', '.join(_split_style_values(getattr(self.args, 'positive_styles', None))) or 'none'}")
        print(f"negative_style: {', '.join(_split_style_values(getattr(self.args, 'negative_styles', None))) or 'none'}")
        print(f"download: {self._download_label()}")

    def do_engines(self, arg: str = "") -> None:
        _ = arg
        rows: list[dict[str, str]] = []
        current_engine = self._effective_engine()
        for engine in SUPPORTED_BACKENDS:
            default_model = self._default_model_for_engine(engine) or ""
            spec = self._spec_for_model_id(default_model) if default_model else None
            provider = spec.provider if spec is not None else ("Hugging Face" if engine == "diffusers" else "")
            max_dur = f"{spec.max_duration_s:g}s" if (spec is not None and spec.max_duration_s is not None) else ""
            locality = "remote" if (spec is not None and bool(spec.raw.get("remote", False))) else ("local" if spec is not None else "")
            marker = "*" if engine == current_engine else " "
            rows.append(
                {
                    "sel": marker,
                    "engine": engine,
                    "default_model": default_model or ("(requires /model)" if engine == "diffusers" else ""),
                    "provider": provider,
                    "locality": locality,
                    "max_dur": max_dur,
                }
            )

        w_engine = max(len(r["engine"]) for r in rows) if rows else 6
        w_model = max(len(r["default_model"]) for r in rows) if rows else 12
        w_provider = max(len(r["provider"]) for r in rows) if rows else 8
        w_locality = max(len(r["locality"]) for r in rows) if rows else 6
        w_max = max(len(r["max_dur"]) for r in rows) if rows else 3

        print(
            f"  {'ENGINE'.ljust(w_engine)}  {'DEFAULT MODEL'.ljust(w_model)}  {'PROVIDER'.ljust(w_provider)}  {'WHERE'.ljust(w_locality)}  {'MAX'.ljust(w_max)}"
        )
        for r in rows:
            print(
                f"{r['sel']} {r['engine'].ljust(w_engine)}  {r['default_model'].ljust(w_model)}  {r['provider'].ljust(w_provider)}  {r['locality'].ljust(w_locality)}  {r['max_dur'].ljust(w_max)}"
            )

    def do_engine(self, arg: str) -> None:
        value = str(arg or "").strip()
        if not value:
            engine = self._effective_engine()
            explicit_model = getattr(self.args, "model_id", None)
            effective_model = self._effective_model_id() or "unset"
            suffix = f" (model={effective_model})"
            if explicit_model is None and self._default_model_for_engine(engine):
                suffix += " [default]"
            print(f"{engine}{suffix}")
            return
        backend = _normalize_backend(value)
        setattr(self.args, "backend", backend)
        self._mark_dirty()
        self._ensure_engine_model_consistency(reason="engine explicitly changed")
        if backend == "diffusers" and not getattr(self.args, "model_id", None):
            print("engine: diffusers (requires /model <huggingface_repo_id>)")
            return
        print(f"engine: {backend}")

    def do_backend(self, arg: str) -> None:
        self.do_engine(arg)

    def complete_engine(self, text: str, line: str, begidx: int, endidx: int) -> list[str]:
        _ = line, begidx, endidx
        options = list(SUPPORTED_BACKENDS) + sorted(BACKEND_ALIASES)
        return [item for item in options if item.startswith(text)]

    complete_backend = complete_engine

    def do_model(self, arg: str) -> None:
        value = str(arg or "").strip()
        if not value:
            engine = self._effective_engine()
            explicit = getattr(self.args, "model_id", None)
            default_model = self._default_model_for_engine(engine)
            if explicit:
                print(str(explicit))
                return
            if default_model:
                print(f"default ({default_model})")
                return
            print("unset (engine requires /model)")
            return
        if value.lower() in {"clear", "none", "default"}:
            setattr(self.args, "model_id", None)
            effective = self._effective_model_id()
            if effective:
                print(f"model: default ({effective})")
            else:
                print("model: default")
        else:
            try:
                value = require_hf_repo_id(value, field_name="model")
            except ValueError as e:
                print(f"ERROR: {e}", file=sys.stderr)
                return
            setattr(self.args, "model_id", value)
            selected_engine = self._engine_for_model_id(value)
            if selected_engine and selected_engine != self._effective_engine():
                setattr(self.args, "backend", selected_engine)
                print(f"engine: {selected_engine} (auto)")

            spec = self._spec_for_model_id(value)
            if spec is not None and spec.max_duration_s is not None:
                try:
                    current_duration = _duration(self.args)
                except Exception:
                    current_duration = 10.0
                max_duration = float(spec.max_duration_s)
                if current_duration > max_duration > 0:
                    setattr(self.args, "duration", max_duration)
                    print(f"duration: {max_duration:g} (auto; max for {spec.id})")

            print(f"model: {value}")
        self._mark_dirty()

    def complete_model(self, text: str, line: str, begidx: int, endidx: int) -> list[str]:
        _ = line, begidx, endidx
        prefix = str(text or "")
        out: list[str] = []
        for sentinel in ["default", "clear"]:
            if sentinel.startswith(prefix):
                out.append(sentinel)
        try:
            reg = self._get_registry()
            wanted = prefix.lower()
            for spec in reg.list_models():
                model_id = str(spec.id)
                if not wanted or model_id.lower().startswith(wanted):
                    out.append(model_id)
        except Exception:
            return out
        return sorted(set(out))

    def _engine_formats(self) -> list[str]:
        """The formats the selected engine's model writes (from its capabilities)."""

        from .model_capabilities import default_registry

        engine = self._effective_engine()
        model_id = self._effective_model_id()
        spec = self._spec_for_model_id(str(model_id)) if model_id else None
        if spec is not None and spec.capabilities is not None:
            formats = spec.capabilities.output.formats
        elif engine == "diffusers":
            formats = default_registry().generic_capabilities("diffusers").output.formats
        else:
            formats = ()
        return [str(f).lower() for f in formats]

    def do_format(self, arg: str) -> None:
        value = str(arg or "").strip().lower()
        if not value:
            print(str(getattr(self.args, "format", None) or "model default"))
            return
        choices = self._engine_formats()
        if value not in choices:
            print(f"Usage: /format [{'|'.join(choices)}] (the formats engine {self._effective_engine()} writes)")
            return
        setattr(self.args, "format", value)
        print(f"format: {value}")

    def do_composition_mode(self, arg: str) -> None:
        value = str(arg or "").strip().lower()
        if not value:
            print(str(getattr(self.args, "composition_mode", "auto") or "auto"))
            return
        if value not in {"auto", "prompt", "plan"}:
            print("Usage: /composition-mode [auto|prompt|plan]")
            return
        setattr(self.args, "composition_mode", value)
        print(f"composition-mode: {value}")

    def do_device(self, arg: str) -> None:
        value = str(arg or "").strip()
        if not value:
            print(str(getattr(self.args, "device", "auto") or "auto"))
            return
        setattr(self.args, "device", value)
        self._mark_dirty()
        print(f"device: {value}")

    def do_dtype(self, arg: str) -> None:
        value = str(arg or "").strip()
        if not value:
            print(str(getattr(self.args, "dtype", "auto") or "auto"))
            return
        setattr(self.args, "dtype", value)
        self._mark_dirty()
        print(f"dtype: {value}")

    def do_runtime(self, arg: str) -> None:
        value = str(arg or "").strip().lower()
        if not value:
            print(str(getattr(self.args, "runtime", "auto") or "auto"))
            return
        if value not in {"auto", "mlx", "torch"}:
            print("Usage: /runtime [auto|mlx|torch]")
            return
        setattr(self.args, "runtime", value)
        self._mark_dirty()
        print(f"runtime: {value}")

    def do_memory_mode(self, arg: str) -> None:
        value = str(arg or "").strip().lower()
        if not value:
            print(str(getattr(self.args, "memory_mode", "auto") or "auto"))
            return
        if value not in {"auto", "resident", "staged"}:
            print("Usage: /memory-mode [auto|resident|staged]")
            return
        setattr(self.args, "memory_mode", value)
        self._mark_dirty()
        print(f"memory-mode: {value}")

    def do_early_end(self, arg: str = "") -> None:
        value = str(arg or "").strip().lower()
        if not value:
            print(f"early-end: {'on' if getattr(self.args, 'allow_early_end', False) else 'off'}")
            return
        if value in {"1", "on", "true", "yes"}:
            setattr(self.args, "allow_early_end", True)
        elif value in {"0", "off", "false", "no"}:
            setattr(self.args, "allow_early_end", False)
        else:
            print("Usage: /early-end [on|off]")
            return
        self._mark_dirty()
        print(f"early-end: {'on' if self.args.allow_early_end else 'off'}")

    def _download_label(self) -> str:
        engine = self._effective_engine()
        if engine in _LENGTH_LINE_ENGINES:
            return "on" if _download_explicitly_allowed(self.args) else f"off ({engine} needs /download on)"
        return "on" if _downloads_allowed(self.args) else "off"

    def do_download(self, arg: str = "") -> None:
        value = str(arg or "").strip().lower()
        if not value:
            print(f"download: {self._download_label()}")
            return
        if value in {"1", "on", "true", "yes"}:
            setattr(self.args, "download", True)
            self._mark_dirty()
            print("download: on")
            return
        if value in {"0", "off", "false", "no"}:
            setattr(self.args, "download", False)
            self._mark_dirty()
            print("download: off")
            return
        print("Usage: /download [on|off]")

    def do_duration(self, arg: str) -> None:
        value = str(arg or "").strip().lower()
        if value in {"default", "auto"}:
            setattr(self.args, "duration", None)
            print(f"duration: {_duration(self.args):g} (engine default)")
            return
        if not value:
            suffix = "" if _duration_given(self.args) else " (engine default)"
            print(f"duration: {_duration(self.args):g}{suffix}")
            return
        self._set_optional_float("duration", arg, "duration", clear_to_none=False)

    def do_bpm(self, arg: str) -> None:
        value = str(arg or "").strip()
        if value.lower() in {"", "clear", "none", "null", "auto", "off"}:
            self._set_optional_int("bpm", arg, "bpm")
            return
        from .prompt_planner import _checked_bpm

        try:
            self.args.bpm = _checked_bpm(value)
        except MusicRequestError:
            print(f"ERROR: bpm must be a whole number between 20 and 300, got {value}.", file=sys.stderr)
            return
        print(f"bpm: {self.args.bpm}")

    def do_structure_fill(self, arg: str) -> None:
        self._set_tail_bool("structure_fill", arg, "structure-fill")

    def do_silence_after_end(self, arg: str) -> None:
        self._set_tail_bool("silence_after_song_end", arg, "silence-after-end")

    def do_fade_out(self, arg: str) -> None:
        value = str(arg or "").strip().lower()
        if not value:
            current = getattr(self.args, "fade_out_s", None)
            print(f"fade-out: {current if current is not None else 'default (1 s)'}")
            return
        if value in {"default", "auto"}:
            self.args.fade_out_s = None
        else:
            try:
                seconds = float(value)
            except ValueError:
                print("Usage: /fade-out <seconds|default>   (0 = no fade)")
                return
            if seconds < 0:
                print("ERROR: the fade-out cannot be negative.", file=sys.stderr)
                return
            self.args.fade_out_s = seconds
        # A per-request setting: no backend rebuild (that would reload 20 to 30 GB of weights).
        print(f"fade-out: {self.args.fade_out_s if self.args.fade_out_s is not None else 'default (1 s)'}")

    def _set_tail_bool(self, name: str, arg: str, label: str) -> None:
        value = str(arg or "").strip().lower()
        if not value:
            current = getattr(self.args, name, None)
            print(f"{label}: {'default (on)' if current is None else ('on' if current else 'off')}")
            return
        if value in {"1", "on", "true", "yes"}:
            setattr(self.args, name, True)
        elif value in {"0", "off", "false", "no"}:
            setattr(self.args, name, False)
        else:
            print(f"Usage: /{label} [on|off]")
            return
        # A per-request setting: no backend rebuild (that would reload 20 to 30 GB of weights).
        print(f"{label}: {'on' if getattr(self.args, name) else 'off'}")

    def do_keyscale(self, arg: str) -> None:
        self._set_optional_text("keyscale", arg, "keyscale")

    def do_timesignature(self, arg: str) -> None:
        self._set_optional_text("timesignature", arg, "timesignature")

    def do_vocal_language(self, arg: str) -> None:
        self._set_optional_text("vocal_language", arg, "vocal-language")

    def do_enhance_prompt(self, arg: str) -> None:
        self._set_bool_flag("enhance_prompt", arg, "enhance-prompt")

    def do_structure_prompt(self, arg: str) -> None:
        self._set_bool_flag("structure_prompt", arg, "structure-prompt")

    def do_text_planner(self, arg: str) -> None:
        value = str(arg or "").strip().lower()
        if not value:
            print(str(getattr(self.args, "text_planner", "deterministic") or "deterministic"))
            return
        if value not in CLI_TEXT_PLANNER_MODES:
            print(f"Usage: /text-planner [{'|'.join(CLI_TEXT_PLANNER_MODES)}]")
            return
        setattr(self.args, "text_planner", value)
        print(f"text-planner: {value}")

    def do_auto_lyrics(self, arg: str) -> None:
        self._set_bool_flag("auto_lyrics", arg, "auto-lyrics")

    def do_instrumental(self, arg: str) -> None:
        self._set_bool_flag("instrumental", arg, "instrumental")

    def do_print_plan(self, arg: str) -> None:
        self._set_bool_flag("print_plan", arg, "print-plan")

    def do_steps(self, arg: str) -> None:
        self._set_optional_int("steps", arg, "steps")

    def do_seed(self, arg: str) -> None:
        self._set_optional_int("seed", arg, "seed")

    def do_guidance(self, arg: str) -> None:
        self._set_optional_float("guidance_scale", arg, "guidance")

    def do_guidance_scale(self, arg: str) -> None:
        self.do_guidance(arg)

    def do_shift(self, arg: str) -> None:
        self._set_optional_float("shift", arg, "shift", clear_to_none=False)

    def do_verbose(self, arg: str = "") -> None:
        value = str(arg or "").strip().lower()
        if not value:
            print("on" if bool(getattr(self.args, "verbose", False)) else "off")
            return
        if value in {"1", "on", "true", "yes"}:
            setattr(self.args, "verbose", True)
            self._mark_dirty()
            print("verbose: on")
            return
        if value in {"0", "off", "false", "no"}:
            setattr(self.args, "verbose", False)
            self._mark_dirty()
            print("verbose: off")
            return
        print("Usage: /verbose [on|off]")

    def do_negative(self, arg: str) -> None:
        self._set_optional_text("negative", arg, "negative")

    def _set_style_list(self, name: str, arg: str, label: str) -> None:
        value = str(arg or "").strip()
        current = _split_style_values(getattr(self.args, name, None))
        if not value:
            print(", ".join(current) if current else "none")
            return
        if value.lower() in {"clear", "none", "null", "off"}:
            setattr(self.args, name, [])
            print(f"{label}: cleared")
            return
        parsed = _split_style_values([value])
        setattr(self.args, name, list(parsed))
        print(f"{label}: {', '.join(parsed) if parsed else 'none'}")

    def do_style(self, arg: str = "") -> None:
        self._set_style_list("positive_styles", arg, "style")

    def do_negative_style(self, arg: str = "") -> None:
        self._set_style_list("negative_styles", arg, "negative-style")

    def do_lyrics(self, arg: str) -> None:
        value = str(arg or "").strip()
        if value.lower() in {"", "clear", "none", "null", "off"}:
            self._set_optional_text("lyrics", arg, "lyrics")
            return
        # One command line cannot carry a line break: \n (backslash, n) is one.
        setattr(self.args, "lyrics", decode_lyrics_text(value))
        lines = self.args.lyrics.count("\n") + 1
        print(f"lyrics: {value}" if lines == 1 else f"lyrics: {lines} lines")

    def do_lyrics_file(self, arg: str) -> None:
        value = str(arg or "").strip()
        if not value:
            print("Usage: /lyrics-file <path>   (UTF-8 text, one sung line per line)")
            return
        try:
            text = read_lyrics_file(value)
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return
        setattr(self.args, "lyrics", text)
        print(f"lyrics: {text.count(chr(10)) + 1} line(s) from {value}")

    def do_out(self, arg: str) -> None:
        value = str(arg or "").strip()
        if not value:
            print(str(self.out_dir))
            return
        self.out_dir = Path(value).expanduser()
        print(f"out: {self.out_dir}")

    def do_out_dir(self, arg: str) -> None:
        self.do_out(arg)

    def do_prefix(self, arg: str) -> None:
        value = str(arg or "").strip()
        if not value:
            print(self.prefix)
            return
        self.prefix = value
        print(f"prefix: {self.prefix}")

    def do_params(self, arg: str = "") -> None:
        _ = arg
        fields: list[tuple[str, Any]] = [
            ("engine", getattr(self.args, "backend", None)),
            ("model", getattr(self.args, "model_id", None) or "default"),
            ("prompt", self.current_prompt or "none"),
            ("format", getattr(self.args, "format", None) or "model default"),
            ("device", getattr(self.args, "device", "auto")),
            ("dtype", getattr(self.args, "dtype", "auto")),
            ("runtime", getattr(self.args, "runtime", "auto")),
            ("memory_mode", getattr(self.args, "memory_mode", "auto")),
            ("early_end", "on" if getattr(self.args, "allow_early_end", False) else "off"),
            ("structure_fill", {None: "default (on)", True: "on", False: "off"}[getattr(self.args, "structure_fill", None)]),
            ("silence_after_end", {None: "default (on)", True: "on", False: "off"}[getattr(self.args, "silence_after_song_end", None)]),
            ("fade_out", getattr(self.args, "fade_out_s", None) if getattr(self.args, "fade_out_s", None) is not None else "default (1 s)"),
            ("download", self._download_label()),
            ("duration", f"{_duration(self.args):g}" + ("" if _duration_given(self.args) else " (engine default)")),
            ("bpm", getattr(self.args, "bpm", None) if getattr(self.args, "bpm", None) is not None else "auto"),
            ("keyscale", getattr(self.args, "keyscale", None) or "auto"),
            ("timesignature", getattr(self.args, "timesignature", None) or "auto"),
            ("style", ", ".join(_split_style_values(getattr(self.args, "positive_styles", None))) or "none"),
            ("negative_style", ", ".join(_split_style_values(getattr(self.args, "negative_styles", None))) or "none"),
            ("vocal_language", getattr(self.args, "vocal_language", None) or "unknown"),
            ("enhance_prompt", "on" if bool(getattr(self.args, "enhance_prompt", False)) else "off"),
            ("structure_prompt", "on" if bool(getattr(self.args, "structure_prompt", True)) else "off"),
            ("text_planner", getattr(self.args, "text_planner", "deterministic") or "deterministic"),
            ("auto_lyrics", "on" if bool(getattr(self.args, "auto_lyrics", False)) else "off"),
            ("instrumental", "on" if bool(getattr(self.args, "instrumental", False)) else "off"),
            ("print_plan", "on" if bool(getattr(self.args, "print_plan", False)) else "off"),
            ("steps", getattr(self.args, "steps", None) or "auto"),
            ("seed", getattr(self.args, "seed", None) if getattr(self.args, "seed", None) is not None else "auto"),
            ("guidance", getattr(self.args, "guidance_scale", None) if getattr(self.args, "guidance_scale", None) is not None else "auto"),
            ("shift", getattr(self.args, "shift", 3.0)),
            ("verbose", "on" if bool(getattr(self.args, "verbose", False)) else "off"),
            ("lyrics", getattr(self.args, "lyrics", None) or "none"),
            ("negative", getattr(self.args, "negative", None) or "none"),
            ("out", self.out_dir),
            ("prefix", self.prefix),
        ]
        width = max(len(k) for k, _v in fields)
        for key, value in fields:
            print(f"{key.rjust(width)}: {value}")

    def do_models(self, arg: str = "") -> None:
        tokens = self._tokens(arg)
        task = tokens[0] if tokens else None
        reg = self._get_registry()
        current_engine = self._effective_engine()
        current_model = self._effective_model_id()

        rows: list[dict[str, str]] = []
        for spec in reg.list_models(task=task):
            engine = self._engine_for_model_id(spec.id) or ",".join(spec.backend_kinds) or "unknown"
            rec = "yes" if spec.recommended else "no"
            max_dur = f"{spec.max_duration_s:g}s" if spec.max_duration_s is not None else ""
            locality = "remote" if bool(spec.raw.get("remote", False)) else "local"
            marker = "*" if (str(spec.id) == str(current_model) and str(engine) == str(current_engine)) else " "
            rows.append(
                {
                    "sel": marker,
                    "engine": str(engine),
                    "model_id": str(spec.id),
                    "provider": str(spec.provider),
                    "rec": rec,
                    "status": str(spec.status),
                    "where": locality,
                    "max": max_dur,
                }
            )

        if not rows:
            print("No models found.")
            return

        rows.sort(key=lambda r: (r["engine"], r["rec"] != "yes", r["provider"].lower(), r["model_id"].lower()))
        w_engine = max(len(r["engine"]) for r in rows)
        w_model = max(len(r["model_id"]) for r in rows)
        w_provider = max(len(r["provider"]) for r in rows)
        w_status = max(len(r["status"]) for r in rows)
        w_where = max(len(r["where"]) for r in rows)
        w_max = max(len(r["max"]) for r in rows)

        print(
            f"  {'ENGINE'.ljust(w_engine)}  {'MODEL'.ljust(w_model)}  {'PROVIDER'.ljust(w_provider)}  REC  {'WHERE'.ljust(w_where)}  {'MAX'.ljust(w_max)}  {'STATUS'.ljust(w_status)}"
        )
        last_engine = None
        for r in rows:
            if last_engine is not None and r["engine"] != last_engine:
                print("")
            last_engine = r["engine"]
            print(
                f"{r['sel']} {r['engine'].ljust(w_engine)}  {r['model_id'].ljust(w_model)}  {r['provider'].ljust(w_provider)}  {r['rec'].rjust(3)}  {r['where'].ljust(w_where)}  {r['max'].ljust(w_max)}  {r['status'].ljust(w_status)}"
            )


def _cmd_repl(args: argparse.Namespace) -> int:
    MusicREPL(args).cmdloop()
    return 0


def _safe_stdio() -> None:
    """Replace, never crash on, a character the console's code page lacks: on Windows a
    piped or redirected stream uses the ANSI code page (often cp1252, no arrows or emoji)."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        encoding = str(getattr(stream, "encoding", "") or "").lower().replace("_", "-")
        if reconfigure is None or encoding in {"utf-8", "utf8", "utf-8-sig"}:
            continue
        try:
            reconfigure(errors="replace")
        except Exception:
            pass


def _cmd_models(args: argparse.Namespace) -> int:
    """`abstractmusic models`: the registry's models and their typed capabilities."""

    from .capabilities import CapabilityQuery
    from .model_capabilities import MusicModelCapabilitiesRegistry

    registry = MusicModelCapabilitiesRegistry()
    query = CapabilityQuery(
        needs=tuple(args.needs or ()),
        language=args.language,
        min_duration_s=args.min_duration,
        duration_s=args.models_duration,
        task=args.task,
        format=args.models_format,
        location=args.where,
        device=args.models_device,
        commercial=args.commercial.replace("-", "_") if args.commercial else None,
        exact_duration=bool(args.exact_duration),
        fits_memory_gb=args.fits_memory,
    )
    specs = registry.find_models(query, backend=args.models_engine, include_unrunnable=bool(args.models_all))
    shown = "the whole catalogue (--all)" if args.models_all else "models this package can run (--all for the whole catalogue)"
    print(f"showing: {shown}", file=sys.stderr)
    if args.usable:
        specs = tuple(spec for spec in specs if _model_usable(spec))
    if args.models_json:
        payload = [
            {
                "model_id": spec.id,
                "provider": spec.provider,
                "backend_kinds": list(spec.backend_kinds),
                "status": spec.status,
                "capabilities": spec.capabilities.to_dict() if spec.capabilities is not None else None,
            }
            for spec in specs
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if not specs:
        print("No registry model meets every requirement (a value that is not established never does).", file=sys.stderr)
        return 1
    print(registry.capability_matrix(fmt="markdown" if args.models_markdown else "text", models=specs), end="")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    _safe_stdio()
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    args._explicit = _explicit_dests(parser, raw_argv)
    args._option_names = {}
    for option, dest in _option_dests(parser).items():
        if option.startswith("--") and not option.startswith("--no-"):
            args._option_names.setdefault(dest, option)

    from ._retired_env import ignored_environment_note

    note = ignored_environment_note("cli")
    if note:
        # A stray variable never changes the run and never breaks it: it is named, once.
        print(f"NOTE: {note}", file=sys.stderr, flush=True)
    if args.cmd == "models":
        try:
            return _cmd_models(args)
        except ValueError as exc:
            print(f"ERROR: {_one_line(exc)} (see: abstractmusic models --help)", file=sys.stderr)
            return 2
    if args.cmd == "webui":
        from .webui import serve

        try:
            return serve(args.host, args.port, open_browser=bool(args.open_browser))
        except OSError as exc:
            print(f"ERROR: cannot serve on {args.host}:{args.port}: {_one_line(exc)}", file=sys.stderr)
            return 1
    try:
        _resolve_engine(args)
        _check_engine_flags(args)
        _validate_music_args(args)
        if args.cmd == "t2m":
            return _cmd_t2m(args)
        if args.cmd in {"repl", "cli"}:
            return _cmd_repl(args)
    except KeyboardInterrupt:
        # Ctrl-C: stop silently with the conventional status (128 + SIGINT).
        return 130
    except MusicRequestError as exc:
        # A value the request cannot carry (range, form): a usage error.
        print(f"ERROR: {_one_line(exc)} (see: abstractmusic {args.cmd} --help)", file=sys.stderr)
        return 2
    except AbstractMusicError as exc:
        print(f"ERROR: {_one_line(exc)}", file=sys.stderr)
        return 1
    except MemoryError as exc:
        print(f"ERROR: out of memory ({_one_line(exc) or 'MemoryError'}). {_MEMORY_HINT}", file=sys.stderr)
        return 1
    except ValueError as exc:
        if bool(getattr(args, "verbose", False)):
            raise
        print(f"ERROR: {_one_line(exc)} (see: abstractmusic {args.cmd} --help)", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the CLI's last line of defence
        if bool(getattr(args, "verbose", False)):
            raise
        if isinstance(exc, RuntimeError) and _OUT_OF_MEMORY.search(str(exc)):
            print(f"ERROR: out of memory ({_one_line(exc)[:200]}). {_MEMORY_HINT}", file=sys.stderr)
        else:
            print(
                f"ERROR: {type(exc).__name__}: {_one_line(exc)[:300]} (rerun with --verbose for the traceback)",
                file=sys.stderr,
            )
        return 1
    raise SystemExit(f"Unknown command: {args.cmd}")


_OUT_OF_MEMORY = re.compile(
    r"out of memory|unable to allocate|insufficient memory|metal::malloc|cannot allocate memory|failed to allocate",
    re.IGNORECASE,
)
_MEMORY_HINT = (
    "Next: a smaller model or shorter --duration, --memory-mode staged (MiniMax-Music3), or close other programs "
    "using the GPU."
)


def _one_line(exc: BaseException) -> str:
    return " ".join(str(exc).split())


#: The CLI has only the deterministic planner: `auto` chooses it, `off` skips planning.
CLI_TEXT_PLANNER_MODES = ("deterministic", "auto", "off")


def _validate_music_args(args: argparse.Namespace) -> None:
    """Refuse out-of-range music metadata before anything loads, with the accepted range."""

    bpm = getattr(args, "bpm", None)
    if bpm is not None:
        from .prompt_planner import _checked_bpm

        try:
            args.bpm = _checked_bpm(bpm)
        except MusicRequestError:
            raise MusicRequestError(f"--bpm must be a whole number between 20 and 300, got {bpm}.") from None
    fade = getattr(args, "fade_out_s", None)
    if fade is not None and not 0 <= float(fade) <= _duration(args):
        raise MusicRequestError(
            f"--fade-out must be between 0 (no fade) and the duration ({_duration(args):g} s), got {float(fade):g}."
        )
    ts = getattr(args, "timesignature", None)
    if ts is not None and str(ts).strip() and not re.fullmatch(r"\d+(?:/\d+)?", str(ts).strip()):
        raise ValueError(f"--timesignature must look like 4, 3 or 6/8, got {ts!r}.")
    duration = _duration(args)
    if not float(duration) > 0:
        raise ValueError(f"--duration must be a positive number of seconds, got {duration:g}.")
    steps = getattr(args, "steps", None)
    if steps is not None and int(steps) < 1:
        raise MusicRequestError(f"--steps must be at least 1, got {steps}.")
    planner = str(getattr(args, "text_planner", "deterministic") or "deterministic").strip().lower()
    if planner not in CLI_TEXT_PLANNER_MODES:
        raise MusicRequestError(
            f"--text-planner must be one of {', '.join(CLI_TEXT_PLANNER_MODES)}, got {planner!r}"
            + (" (the CLI has no LLM planner: use the Python API or AbstractCore for one)." if planner == "required" else ".")
        )
    if str(getattr(args, "backend", "") or "").strip().lower() == "minimax-music3":
        # The caption takes these as text: refuse forms it cannot state, before anything loads.
        from .prompt_planner import minimax_music3_language_name, minimax_time_signature, parse_keyscale

        if getattr(args, "keyscale", None):
            parse_keyscale(args.keyscale)
        if getattr(args, "timesignature", None):
            minimax_time_signature(args.timesignature)
        if getattr(args, "vocal_language", None):
            minimax_music3_language_name(args.vocal_language)


if __name__ == "__main__":
    raise SystemExit(main())
