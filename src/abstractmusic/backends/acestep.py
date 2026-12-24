"""
ACE-Step backend.

This adapter is intentionally ACE-Step-specific. The generic Diffusers audio
backend cannot safely infer ACE-Step's `audio_duration`, `lyrics`, and
`vocal_language` parameters.
"""

from __future__ import annotations

import gc
import inspect
import io
import sys
import wave
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

from ..audio_analysis import (
    inspect_energy_continuity_bytes,
    inspect_harmonic_diversity_bytes,
    inspect_spectrotemporal_modulation_bytes,
    inspect_wav_bytes,
    is_probably_noise_texture,
)
from ..errors import (
    CapabilityNotSupportedError,
    ModelWeightsMissingError,
    OptionalDependencyMissingError,
    UnknownModelError,
)
from ._weights import weights_missing_error
from ..huggingface import require_hf_repo_id
from .base_backend import module_weights_bytes, run_before_load
from .base_backend import registry_block as _registry_block
from . import _request_checks as _checks
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities


def _acestep_variant(model_id: str) -> str:
    text = str(model_id or "").strip().lower()
    if text.endswith("/ace-step1.5") or "ace-step1.5" in text:
        return "turbo"
    if "turbo" in text:
        return "turbo"
    if "sft" in text:
        return "sft"
    if "base" in text:
        return "base"
    return "unknown"


def _default_num_inference_steps(model_id: str) -> int:
    variant = _acestep_variant(model_id)
    if variant == "turbo":
        return 8
    if variant in {"base", "sft"}:
        return 50
    return 8


def _default_guidance_scale(model_id: str) -> Optional[float]:
    variant = _acestep_variant(model_id)
    if variant == "turbo":
        return 1.0
    if variant in {"base", "sft"}:
        return 7.0
    return None


#: The turbo model card (https://huggingface.co/ACE-Step/acestep-v15-xl-turbo-diffusers):
#: "`guidance_scale > 1.0` is ignored with a warning"; AceStepPipeline (diffusers 0.38) replaces such a
#: value with 1.0 and never runs classifier-free guidance on a turbo transformer.
_TURBO_GUIDANCE = 1.0
_TURBO_CARD = "https://huggingface.co/ACE-Step/acestep-v15-xl-turbo-diffusers"
_GUIDED_CHECKPOINTS = ("ACE-Step/acestep-v15-xl-sft-diffusers", "ACE-Step/acestep-v15-xl-base-diffusers")


def _used_value(call_sig: Any, sent: Dict[str, Any], name: str, value: Any, source: str) -> Tuple[Any, str]:
    """(value the pipeline used, its source): the sent value, else the pipeline's own default."""

    if name in sent:
        return sent[name], source
    param = call_sig.parameters.get(name) if call_sig is not None else None
    if param is not None and param.default is not inspect.Parameter.empty:
        return param.default, "pipeline_default"
    return None, "not_sent"


def _turbo_from_transformer_config(config: Any) -> bool:
    """AceStepPipeline's own rule: transformer config `is_turbo`, or `model_version == "turbo"`."""

    get = config.get if isinstance(config, dict) else (lambda key, default=None: getattr(config, key, default))
    return bool(get("is_turbo", False) or get("model_version", None) == "turbo")


def _cached_is_turbo(model_id: str, revision: Optional[str]) -> Optional[bool]:
    """The checkpoint's turbo flag from its cached transformer/config.json (read from the local
    Hugging Face cache only, before any weight is loaded); None when that file is not cached."""

    try:
        from huggingface_hub import try_to_load_from_cache  # type: ignore
    except Exception:  # pragma: no cover
        return None
    try:
        from ..availability import hf_cache_root

        # The cache root resolved now, with huggingface_hub's precedence (as discovery does).
        path = try_to_load_from_cache(
            str(model_id), "transformer/config.json", revision=revision, cache_dir=str(hf_cache_root())
        )
    except Exception:
        return None
    if not isinstance(path, str):
        return None
    import json

    with open(path, "r", encoding="utf-8") as fh:
        return _turbo_from_transformer_config(json.load(fh))


def _refuse_guidance_on_turbo(model_id: str, request_value: Any, config_value: Any, *, backend: str) -> None:
    named = []
    if request_value is not None:
        named.append(f"guidance_scale={request_value!r} (request)")
    if config_value is not None and float(config_value) != _TURBO_GUIDANCE:
        named.append(f"guidance_scale={config_value!r} (backend config)")
    if named:
        raise _checks.MusicRequestError(
            f"{backend}: {model_id} is a turbo (guidance-distilled) checkpoint and does not use guidance: its model "
            f"card says \"guidance_scale > 1.0 is ignored with a warning\" ({_TURBO_CARD}) and the pipeline never "
            f"runs guidance on it. {', '.join(named)} would not be applied. Remove it, or use a checkpoint that "
            f"uses guidance: {', '.join(_GUIDED_CHECKPOINTS)}."
        )


def _require_pipeline_compatible_model(model_id: str) -> None:
    """Fail fast, with a usable message, on checkpoints this backend cannot load.

    Some official ACE-Step checkpoints ship in the native transformers layout
    (no Diffusers ``model_index.json``). Left alone, ``from_pretrained`` fails
    on them with a misleading network error; the registry knows better.
    """

    try:
        from ..model_capabilities import MusicModelCapabilitiesRegistry

        spec = MusicModelCapabilitiesRegistry().get(str(model_id))
    except UnknownModelError:
        return  # an id the registry does not list: the pipeline loads it or fails on it
    # Any other failure (an unreadable registry) is raised: the layout check is never skipped silently.
    kinds = {str(k) for k in spec.backend_kinds}
    if "acestep" not in kinds and kinds:
        other = sorted(kinds)[0]
        raise CapabilityNotSupportedError(
            f"{model_id} runs on the {other} backend (CLI: --backend {other}), not on acestep: AceStepPipeline "
            "cannot load it. Name that backend, or a Diffusers-layout ACE-Step checkpoint for this one."
        )
    if str(spec.status).startswith("incompatible"):
        alternatives = [
            m.id
            for m in MusicModelCapabilitiesRegistry().list_models()
            if "acestep" in {str(k) for k in m.backend_kinds}
            and not str(m.status).startswith("incompatible")
        ]
        raise CapabilityNotSupportedError(
            f"{model_id} is published in the native ACE-Step repository layout, which "
            "AceStepPipeline cannot load (registry status: "
            f"{spec.status}). Choose a Diffusers-layout checkpoint instead: "
            f"{', '.join(alternatives)}."
        )


def _lazy_import_torch():
    try:
        import torch  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): torch. Install with the appropriate "
            "local generation extra, for example: pip install 'abstractmusic[acestep]'."
        ) from e
    return torch


def _lazy_import_numpy():
    try:
        import numpy as np  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): numpy. Install with the appropriate "
            "local generation extra, for example: pip install 'abstractmusic[acestep]'."
        ) from e
    return np


def _lazy_import_acestep_pipeline():
    try:
        import diffusers  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): diffusers. Install with the appropriate "
            "local generation extra, for example: pip install 'abstractmusic[acestep]'."
        ) from e
    pipe_cls = getattr(diffusers, "AceStepPipeline", None)
    if pipe_cls is None:
        raise OptionalDependencyMissingError(
            "Installed diffusers does not expose AceStepPipeline. Install a Diffusers release that includes "
            "AceStepPipeline, or the official Diffusers main branch until that release is available."
        )
    return pipe_cls


def _resolve_device(torch_mod: Any, device: str) -> str:
    d = str(device or "").strip().lower() or "auto"
    if d != "auto":
        return d
    try:
        if bool(getattr(torch_mod.cuda, "is_available", lambda: False)()):
            return "cuda"
    except Exception:
        pass
    try:
        mps = getattr(torch_mod.backends, "mps", None)
        if mps is not None and bool(getattr(mps, "is_available", lambda: False)()):
            return "mps"
    except Exception:
        pass
    try:
        xpu = getattr(torch_mod, "xpu", None)
        if xpu is not None and bool(getattr(xpu, "is_available", lambda: False)()):
            return "xpu"
    except Exception:
        pass
    return "cpu"


def _mps_supports_bfloat16(torch_mod: Any) -> bool:
    """Return whether this local PyTorch/MPS stack can execute bf16 tensor ops."""

    try:
        mps = getattr(torch_mod.backends, "mps", None)
        if mps is None or not bool(getattr(mps, "is_available", lambda: False)()):
            return False
        x = torch_mod.ones((1, 1), device="mps", dtype=torch_mod.bfloat16)
        y = x + x
        return str(getattr(y, "dtype", "")) == str(torch_mod.bfloat16)
    except Exception:
        return False


def _preferred_mps_dtype(torch_mod: Any) -> Any:
    # ACE-Step XL Turbo's transformer residual stream can exceed fp16 range on
    # MPS. Prefer bf16 when available because it keeps fp32-like dynamic range;
    # otherwise use fp32 rather than a known-bad fp16 default.
    return torch_mod.bfloat16 if _mps_supports_bfloat16(torch_mod) else torch_mod.float32


_BACKEND_NAME = "ACE-Step (abstractmusic:acestep)"
#: What an explicit download of a declared checkpoint fetches: the whole repository (None). The
#: backend loads it with Diffusers' `AceStepPipeline.from_pretrained`, which picks the files of the
#: pipeline's components from the repository's model_index.json when it downloads, a choice no
#: static list can state; a whole-repository fetch is what AbstractCore made of these checkpoints
#: before plugins stated their downloads.
DOWNLOAD_ALLOW_PATTERNS = None
_DTYPE_NAMES = {"auto": "auto", "bfloat16": "bfloat16", "bf16": "bfloat16", "float16": "float16", "fp16": "float16",
                "half": "float16", "float32": "float32", "fp32": "float32", "float": "float32"}
#: Request `extra` keys this backend sends to AceStepPipeline (anything else set is refused).
_ACCEPTED_EXTRA = frozenset({"shift"})
#: The typed request fields this backend sends to AceStepPipeline; styles are refused by name.
_SUPPORTED_FIELDS = frozenset({"instrumental", "bpm", "keyscale", "timesignature"})
#: Keys the CLI forwards to every engine with a value meaning "no choice".
_NEUTRAL_EXTRA = {"composition_mode": ("auto",)}
#: The lyrics this package sends for an instrumental request (the planner writes the same marker).
_INSTRUMENTAL_LYRICS = _checks.INSTRUMENTAL_MARKER
#: Documented ranges (ACE-Step docs/en/INFERENCE.md: "Target audio length in seconds (10-600)",
#: "Beats per minute (30-300)"). AceStepPipeline itself neither checks nor clamps either value.
_DOCS_URL = "https://github.com/ace-step/ACE-Step-1.5/blob/main/docs/en/INFERENCE.md"
_MIN_DURATION_S, _MAX_DURATION_S = 10.0, 600.0
_MIN_BPM, _MAX_BPM = 30, 300


def _dtype_name(torch_mod: Any, dtype: Any) -> str:
    for name in ("bfloat16", "float16", "float32"):
        if dtype is getattr(torch_mod, name, object()) or str(dtype) == str(getattr(torch_mod, name, object())):
            return name
    return str(dtype).replace("torch.", "")


def _resolve_dtype(torch_mod: Any, dtype: str, *, device: str) -> Any:
    """`auto` chooses by device (recorded by the caller); an explicit dtype is used as named,
    or refused when this backend knows the device cannot run it. Never substituted."""

    raw = str(dtype or "").strip().lower() or "auto"
    d = _DTYPE_NAMES.get(raw)
    dev = str(device or "").strip().lower() or "cpu"
    if d is None:
        raise _checks.MusicRequestError(
            f"{_BACKEND_NAME}: torch_dtype={dtype!r} is not one of auto, bfloat16, float16, float32."
        )
    if d == "auto":
        if dev in {"cuda", "xpu"}:
            return torch_mod.bfloat16
        if dev == "mps":
            return _preferred_mps_dtype(torch_mod)
        return torch_mod.float32
    if d == "bfloat16":
        if dev in {"cuda", "xpu"}:
            return torch_mod.bfloat16
        if dev == "mps":
            if _mps_supports_bfloat16(torch_mod):
                return torch_mod.bfloat16
            raise _checks.MusicRequestError(
                f"{_BACKEND_NAME}: torch_dtype='bfloat16' was requested but this PyTorch MPS stack cannot run "
                "bfloat16. Use torch_dtype='float32' (or 'auto')."
            )
        raise _checks.MusicRequestError(
            f"{_BACKEND_NAME}: torch_dtype='bfloat16' is not supported by this backend on device {dev!r} "
            "(cuda, xpu or mps only). Use torch_dtype='float32' (or 'auto')."
        )
    if d == "float16":
        if dev == "cpu":
            raise _checks.MusicRequestError(
                f"{_BACKEND_NAME}: torch_dtype='float16' on the CPU is not supported (unreliable for ACE-Step). "
                "Use torch_dtype='float32' (or 'auto')."
            )
        if dev == "mps":
            print(
                "WARNING : ACE-Step float16 on MPS can overflow during transformer denoising; non-finite output "
                "is an error (no retry in another dtype). torch_dtype='auto' picks bfloat16 or float32 on MPS.",
                file=sys.stderr,
            )
        return torch_mod.float16
    return torch_mod.float32


def _text_lengths(pipe: Any, kwargs: Dict[str, Any], *, backend: str) -> Dict[str, Any]:
    """Refuse a prompt or lyrics the pipeline would cut. AceStepPipeline (diffusers 0.38) formats the
    prompt with its SFT template (instruction, caption, metadata) and the lyrics with a language
    header, then tokenizes each with truncation=True at max_text_length (256) / max_lyric_length
    (2048) tokens. Counted here with the pipeline's own `_format_prompt` and tokenizer, limits read
    from its `__call__` defaults (this backend never passes them)."""

    try:
        params = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        params = {}
    limits = {
        field: int(params[name].default)
        for field, name in (("prompt", "max_text_length"), ("lyrics", "max_lyric_length"))
        if name in params and isinstance(params[name].default, int)
    }
    if not limits:
        return {"checked": False, "reason": f"{type(pipe).__name__} takes no max_text_length / max_lyric_length"}
    tokenizer = getattr(pipe, "tokenizer", None)
    format_prompt = getattr(pipe, "_format_prompt", None)
    if tokenizer is None or not callable(format_prompt):
        raise _checks.MusicRequestError(
            f"{backend}: {type(pipe).__name__} truncates the prompt/lyrics at {limits} tokens, but its tokenizer or "
            "prompt formatter is not available to count them; nothing is sent rather than cut unseen."
        )
    text, lyrics = format_prompt(
        prompt=kwargs.get("prompt", ""),
        lyrics=kwargs.get("lyrics", ""),
        vocal_language=kwargs.get("vocal_language", "en"),
        audio_duration=kwargs.get("audio_duration", 60.0),
        instruction=None,
        bpm=kwargs.get("bpm"),
        keyscale=kwargs.get("keyscale"),
        timesignature=kwargs.get("timesignature"),
    )
    out: Dict[str, Any] = {}
    for field, formatted, name in (("prompt", text, "max_text_length"), ("lyrics", lyrics, "max_lyric_length")):
        if field in limits:
            out[field] = _checks.refuse_over_long(
                formatted, tokenizer, limits[field], field=field, backend=backend,
                where=f"{type(pipe).__name__} {name}={limits[field]}, counted on the text as the pipeline formats it",
            )
    return out


def _coerce_waveform_to_np(audio: Any) -> Tuple[Any, int]:
    np = _lazy_import_numpy()
    if hasattr(audio, "detach") and callable(getattr(audio, "detach", None)):
        audio = audio.detach().cpu().float().numpy()
    else:
        audio = np.asarray(audio)
    if audio.ndim == 1:
        return audio, 1
    if audio.ndim == 2:
        if int(audio.shape[0]) <= 8 and int(audio.shape[1]) > int(audio.shape[0]):
            return audio.T, int(audio.shape[0])
        return audio, int(audio.shape[1])
    if audio.ndim == 3:
        # Diffusers AceStepPipeline may return a batched tensor shaped
        # [batch, channels, samples] or [batch, samples, channels]. The CLI
        # writes one file, so select the first batch item and reuse 2D handling.
        if int(audio.shape[0]) >= 1:
            return _coerce_waveform_to_np(audio[0])
        if int(audio.shape[1]) >= 1:
            return _coerce_waveform_to_np(audio[:, 0, :])
    raise ValueError("Unsupported ACE-Step audio array shape; expected 1D, 2D, or batched 3D waveform")


def _encode_wav_bytes(audio: Any, *, sample_rate: int) -> bytes:
    np = _lazy_import_numpy()
    x, _ = _coerce_waveform_to_np(audio)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    elif x.ndim != 2:
        raise ValueError("Unsupported audio array shape after coercion")
    if not bool(np.isfinite(x).all()):
        raise ValueError("AceStepPipeline returned non-finite audio")
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2", copy=False)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(int(pcm.shape[1]))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes(order="C"))
    return buf.getvalue()


def _weights_missing_error(model_id: str, *, local_files_only: bool) -> Optional[ModelWeightsMissingError]:
    """The error for a load that failed because the checkpoint is not in the Hugging Face cache
    and downloads are off (the default); None when the weights are there or downloads were
    allowed (the load's own error is then the answer)."""

    from ..availability import is_model_cached, whole_repository_complete

    # Complete means every pipeline component its declared (whole-repository) download states.
    if not local_files_only or is_model_cached(model_id, snapshot_check=whole_repository_complete):
        return None
    return weights_missing_error("acestep", "ACE-Step", model_id)


@dataclass(frozen=True)
class AceStepBackendConfig:
    model_id: str = "ACE-Step/acestep-v15-xl-turbo-diffusers"
    device: str = "auto"
    torch_dtype: str = "auto"
    num_inference_steps: Optional[int] = None
    duration_s: float = 10.0
    vocal_language: str = "en"
    guidance_scale: Optional[float] = None
    shift: Optional[float] = 3.0
    revision: Optional[str] = None
    enable_vae_tiling: bool = True
    # One CPU float32 retry after an MPS failure, only with device='auto' (off by default).
    auto_retry_cpu_on_mps_error: bool = False
    local_files_only: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", require_hf_repo_id(self.model_id, field_name="model_id"))
        _checks.check_cpu_retry_switch(self.device, self.auto_retry_cpu_on_mps_error, backend=_BACKEND_NAME)


class AceStepBackend:
    """Local ACE-Step backend powered by Diffusers AceStepPipeline."""

    backend_id = "abstractmusic:acestep"

    def __init__(self, *, config: AceStepBackendConfig) -> None:
        self._config = config
        self._pipe = None
        self._pipe_device = None
        self._pipe_dtype = None
        self._device_fallback: Optional[Dict[str, Any]] = None

    def preload(self) -> None:
        """Best-effort: load the Diffusers pipeline weights into memory."""
        self._load_pipe()

    def set_before_load(self, callback: Any) -> None:
        """Called once just before this backend starts loading weights (see `run_before_load`)."""
        self._before_load = callback

    def loaded_state(self) -> Optional[Dict[str, Any]]:
        """The checkpoint this backend holds in memory now (None: nothing loaded)."""
        if self._pipe is None:
            return None
        return {"model": str(self._config.model_id), "device": str(self._pipe_device) if self._pipe_device else None,
                "size_bytes": module_weights_bytes(self._pipe)}

    def unload(self) -> None:
        """Best-effort: release the Diffusers pipeline and free accelerator memory."""
        self._pipe = None
        self._pipe_device = None
        self._pipe_dtype = None
        self._device_fallback = None
        try:
            torch = _lazy_import_torch()
            if hasattr(torch, "cuda") and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            mps = getattr(torch, "mps", None)
            if mps is not None and hasattr(mps, "empty_cache"):
                try:
                    mps.empty_cache()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            gc.collect()
        except Exception:
            pass

    def get_capabilities(self) -> MusicBackendCapabilities:
        return _checks.flat_capabilities(
            _registry_block(str(self._config.model_id)),
            model_id=str(self._config.model_id),
            # A checkpoint the registry has not reviewed: what this backend's code states.
            unknown_model=dict(
                supported_tasks=("text_to_music",),
                output_formats=("wav",),
                supports_lyrics=True,
                supports_negative_prompt=False,
                supports_guidance_scale=True,
                supports_reference_audio=False,
                supports_video=False,
                max_duration_s=_MAX_DURATION_S,
            ),
            official_8bit_available=False,
            preferred_precision="official AceStepPipeline-compatible checkpoint; no official 8-bit artifact reviewed",
        )

    def _load_pipe(self, *, device_override: Optional[str] = None, dtype_override: Optional[str] = None):
        if self._pipe is not None:
            return self._pipe

        _require_pipeline_compatible_model(str(self._config.model_id))
        # Cache only: the weights are verified complete (the model's declared download: its whole
        # repository) before Diffusers, Transformers or the Hub library is called; the loader is never
        # the missing-weights detector (it asks the Hub library for each file, which builds request
        # headers and may contact huggingface.co even to read the cache). A resident checkpoint this
        # load would replace is kept.
        missing = _weights_missing_error(str(self._config.model_id), local_files_only=bool(self._config.local_files_only))
        if missing is not None:
            raise missing
        torch = _lazy_import_torch()
        pipe_cls = _lazy_import_acestep_pipeline()
        device = device_override or _resolve_device(torch, self._config.device)
        dtype = _resolve_dtype(torch, dtype_override or self._config.torch_dtype, device=device)

        load_kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "local_files_only": bool(self._config.local_files_only),
        }
        if isinstance(self._config.revision, str) and self._config.revision.strip():
            load_kwargs["revision"] = str(self._config.revision).strip()
        run_before_load(self)  # nothing can refuse the load now: release a previously resident checkpoint
        try:
            pipe = pipe_cls.from_pretrained(str(self._config.model_id), **load_kwargs)
        except Exception as e:
            missing = _weights_missing_error(str(self._config.model_id), local_files_only=bool(self._config.local_files_only))
            if missing is not None:
                raise missing from e
            raise
        to_fn = getattr(pipe, "to", None)
        if callable(to_fn):
            pipe = to_fn(device)

        if bool(self._config.enable_vae_tiling):
            vae = getattr(pipe, "vae", None)
            enable_tiling = getattr(vae, "enable_tiling", None) if vae is not None else None
            if callable(enable_tiling):
                enable_tiling()

        self._pipe = pipe
        self._pipe_device = device
        self._pipe_dtype = dtype
        return self._pipe

    def _run_pipe(self, pipe: Any, kwargs: Dict[str, Any]) -> Any:
        return pipe(**kwargs)

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        name = _BACKEND_NAME
        if request.negative_prompt:
            raise ValueError("ACE-Step does not support negative_prompt.")
        fmt, format_source = _checks.resolve_format(request.format, ("wav",), backend=name, default="wav")
        if request.composition_plan is not None:
            # AceStepPipeline reads [verse]/[chorus] tags in the lyrics and a free-text prompt: the
            # plan becomes those (and the length); it has no style input of its own.
            from ..composition import apply_composition_plan

            request = apply_composition_plan(request, backend=name, styles_supported=False)
        extra = _checks.refuse_unknown_extra(request.extra, _ACCEPTED_EXTRA, backend=name, neutral=_NEUTRAL_EXTRA)
        _checks.refuse_unsupported_fields(request, _SUPPORTED_FIELDS, backend=name)
        seed = _checks.parse_seed(request.seed, backend=name)
        instrumental = _checks.parse_bool(request.instrumental, field="instrumental", backend=name)
        lyrics = str(request.lyrics or "")
        lyrics_say_instrumental = _checks.is_instrumental_marker(lyrics)
        if instrumental and lyrics.strip() and not lyrics_say_instrumental:
            raise _checks.MusicRequestError(
                f"{name}: instrumental=True and lyrics were both given; the lyrics would be sung. "
                "Remove the lyrics or set instrumental=False."
            )
        if instrumental is False and lyrics_say_instrumental:
            raise _checks.MusicRequestError(f"{name}: instrumental=False contradicts lyrics={request.lyrics!r}.")
        if instrumental and not lyrics.strip():
            # ACE-Step has no instrumental switch: the request is expressed the way this package's
            # planner expresses it for this model, as the instrumental lyrics marker.
            lyrics = _INSTRUMENTAL_LYRICS
        bpm = _checks.parse_int(request.bpm, field="bpm", backend=name)
        if bpm is not None and not _MIN_BPM <= bpm <= _MAX_BPM:
            raise _checks.MusicRequestError(
                f"{name}: bpm={bpm} is outside the documented range {_MIN_BPM}-{_MAX_BPM} ({_DOCS_URL})."
            )
        requested_duration = (
            _checks.parse_float(request.duration_s, field="duration_s", backend=name)
            if request.duration_s is not None
            else float(self._config.duration_s)
        )
        if not _MIN_DURATION_S <= requested_duration <= _MAX_DURATION_S:
            raise _checks.MusicRequestError(
                f"{name}: duration_s={requested_duration:g} is outside the documented range "
                f"{_MIN_DURATION_S:g}-{_MAX_DURATION_S:g} s ({_DOCS_URL})."
            )

        # Turbo checkpoints: refused before loading when the cached config says turbo, and again from
        # the loaded pipeline's own is_turbo (the same rule) when the config was not cached.
        # The registry record (a reviewed checkpoint whose block says guidance is unsupported) and the
        # cached transformer config (the pipeline's own rule) are both read before loading.
        block = _registry_block(str(self._config.model_id))
        registry_turbo = block is not None and block.controls.guidance_scale.support == "unsupported"
        turbo = registry_turbo or _cached_is_turbo(str(self._config.model_id), self._config.revision)
        if turbo:
            _refuse_guidance_on_turbo(str(self._config.model_id), request.guidance_scale, self._config.guidance_scale, backend=name)

        shift = extra.get("shift", self._config.shift)
        shift_value = None if shift is None else _checks.parse_float(shift, field="shift", backend=name)

        torch = _lazy_import_torch()
        pipe = self._load_pipe()
        if isinstance(getattr(pipe, "is_turbo", None), bool):
            turbo = bool(pipe.is_turbo)
        if turbo:
            _refuse_guidance_on_turbo(str(self._config.model_id), request.guidance_scale, self._config.guidance_scale, backend=name)

        try:
            call_sig = inspect.signature(pipe.__call__)
            params = set(call_sig.parameters.keys())
            accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in call_sig.parameters.values())
        except Exception:
            call_sig = None
            params = set()
            accepts_any = False

        sr = getattr(pipe, "sample_rate", None)
        sample_rate = int(sr) if isinstance(sr, int) and sr > 0 else None
        _checks.check_sample_rate(request.sample_rate, sample_rate, backend=name)

        duration_s = float(requested_duration)
        if request.num_inference_steps is not None:
            steps, steps_source = int(request.num_inference_steps), "request"
        elif self._config.num_inference_steps is not None:
            steps, steps_source = int(self._config.num_inference_steps), "config"
        else:
            steps = 8 if turbo else _default_num_inference_steps(self._config.model_id)
            steps_source = "variant_default"
        vocal_language = str(request.vocal_language or self._config.vocal_language or "en")

        # (value, set by the caller?) per pipeline argument.
        wanted: Dict[str, Tuple[Any, bool]] = {
            "prompt": (str(request.prompt or ""), True),
            "lyrics": (lyrics, bool(lyrics.strip())),
            "audio_duration": (float(duration_s), True),
            "vocal_language": (vocal_language, request.vocal_language is not None),
            "num_inference_steps": (int(steps), request.num_inference_steps is not None),
        }
        if request.guidance_scale is not None:
            guidance_scale, guidance_source = float(request.guidance_scale), "request"
        elif self._config.guidance_scale is not None:
            guidance_scale, guidance_source = float(self._config.guidance_scale), "config"
        else:
            guidance_scale = _TURBO_GUIDANCE if turbo else _default_guidance_scale(self._config.model_id)
            guidance_source = "variant_default"
        if guidance_scale is not None:
            wanted["guidance_scale"] = (float(guidance_scale), request.guidance_scale is not None)
        if shift_value is not None:
            wanted["shift"] = (shift_value, "shift" in extra)
        if bpm is not None:
            wanted["bpm"] = (bpm, True)
        for key in ("keyscale", "timesignature"):
            value = getattr(request, key)
            if value is not None:
                wanted[key] = (str(value), True)

        pipe_name = type(pipe).__name__
        if params and not accepts_any:
            refused = sorted(k for k, (_v, explicit) in wanted.items() if explicit and k not in params)
            if seed is not None and "generator" not in params:
                refused.append("seed")
            if refused:
                raise _checks.MusicRequestError(
                    f"{name}: the loaded pipeline {pipe_name} takes no {', '.join(refused)}: the value(s) would be "
                    "dropped. Remove them."
                )
        not_sent = sorted(k for k in wanted if params and not accepts_any and k not in params)
        kwargs: Dict[str, Any] = {k: v for k, (v, _e) in wanted.items() if k not in not_sent}
        text_lengths = _text_lengths(pipe, kwargs, backend=name)
        seed_used, seed_source = _checks.resolve_seed(seed, backend=name)

        def _generator_for(device_name: str) -> Any:
            return torch.Generator(device=str(device_name)).manual_seed(int(seed_used))

        if not params or accepts_any or "generator" in params:
            kwargs["generator"] = _generator_for(str(self._pipe_device or "cpu"))

        configured_device = self._config.device

        def _retry_on_cpu(reason: str) -> Any:
            failed_device = self._pipe_device
            self._pipe = None
            self._pipe_device = None
            self._pipe_dtype = None
            new_pipe = self._load_pipe(device_override="cpu", dtype_override="float32")
            self._device_fallback = {"from": str(failed_device), "reason": reason}
            print(f"WARNING #FALLBACK (opted in) : {reason}; retrying on CPU float32.", file=sys.stderr)
            if "generator" in kwargs:
                kwargs["generator"] = _generator_for("cpu")
            return new_pipe

        try:
            out = self._run_pipe(pipe, kwargs)
        except NotImplementedError as e:
            msg = str(e)
            is_mps = str(self._pipe_device or "").strip().lower() == "mps"
            is_known_mps_limit = "Output channels > 65536 not supported at the MPS device" in msg
            if not (is_mps and is_known_mps_limit):
                raise
            if not _checks.cpu_retry_allowed(configured_device, self._pipe_device, self._config.auto_retry_cpu_on_mps_error):
                raise _checks.device_failure(name, self._pipe_device, configured_device, e) from e
            pipe = _retry_on_cpu(f"PyTorch MPS limitation in ACE-Step decode ({msg})")
            out = self._run_pipe(pipe, kwargs)

        sr = getattr(pipe, "sample_rate", None)
        sample_rate = int(sr) if isinstance(sr, int) and sr > 0 else 48000
        sample_rate_source = "pipeline" if isinstance(sr, int) and sr > 0 else "assumed_48000"

        def _first_audio(output: Any) -> Any:
            audios = getattr(output, "audios", None)
            if audios is None and isinstance(output, dict):
                audios = output.get("audios") or output.get("audio")
            if audios is None:
                raise ValueError("AceStepPipeline did not return .audios")
            return audios[0] if isinstance(audios, (list, tuple)) else audios

        try:
            wav_bytes = _encode_wav_bytes(_first_audio(out), sample_rate=sample_rate)
        except ValueError as e:
            is_mps = str(self._pipe_device or "").strip().lower() == "mps"
            if not (is_mps and "non-finite audio" in str(e)):
                raise
            if not _checks.cpu_retry_allowed(configured_device, self._pipe_device, self._config.auto_retry_cpu_on_mps_error):
                raise _checks.device_failure(
                    name, self._pipe_device, configured_device, e,
                    what=f"generation in {_dtype_name(torch, self._pipe_dtype)}",
                ) from e
            pipe = _retry_on_cpu(f"ACE-Step produced non-finite audio on MPS {_dtype_name(torch, self._pipe_dtype)}")
            out = self._run_pipe(pipe, kwargs)
            sr = getattr(pipe, "sample_rate", None)
            sample_rate = int(sr) if isinstance(sr, int) and sr > 0 else 48000
            wav_bytes = _encode_wav_bytes(_first_audio(out), sample_rate=sample_rate)
        wav_bytes, duration_report = _checks.fit_wav_to_duration(wav_bytes, duration_s=duration_s, backend=name)
        fallback_events = []
        if self._device_fallback is not None:
            fallback_events.append("mps_cpu_retry_opted_in")
        stats = inspect_wav_bytes(wav_bytes)
        continuity_stats = inspect_energy_continuity_bytes(wav_bytes)
        # Warning-grade texture screen: guided checkpoints can emit wind/whoosh
        # sweeps that pass the basic validity checks. Flag it so callers can
        # retry a different seed or prompt; policy stays with the caller.
        try:
            noise_texture_flag = bool(
                is_probably_noise_texture(
                    inspect_harmonic_diversity_bytes(wav_bytes),
                    inspect_spectrotemporal_modulation_bytes(wav_bytes),
                )
            )
        except Exception:
            noise_texture_flag = False

        metadata: Dict[str, Any] = {
            "backend": self.backend_id,
            "model_id": str(self._config.model_id),
            "sampling_rate": int(sample_rate),
            "duration_s": float(duration_s),
            "format": fmt,
            "format_source": format_source,
            "num_inference_steps": _used_value(call_sig, kwargs, "num_inference_steps", steps, steps_source)[0],
            "num_inference_steps_source": _used_value(call_sig, kwargs, "num_inference_steps", steps, steps_source)[1],
            "lyrics": bool(lyrics.strip()),
            "vocal_language": vocal_language,
            "device": str(self._pipe_device or ""),
            "device_requested": str(configured_device or "auto"),
            "dtype": _dtype_name(torch, self._pipe_dtype),
            "dtype_requested": str(self._config.torch_dtype or "auto"),
            "fallback_events": tuple(fallback_events),
            "sampling_rate_source": sample_rate_source,
            "duration_enforcement": duration_report,
            "instrumental": bool(instrumental) or lyrics_say_instrumental,
            "instrumental_marker_added": bool(instrumental) and not str(request.lyrics or "").strip(),
            "settings_not_sent": tuple(not_sent),
            "text_lengths": text_lengths,
            "seed": int(seed_used),
            "seed_source": seed_source,
            "audio_stats": {
                "channels": int(stats.channels),
                "frames": int(stats.frames),
                "duration_s": float(stats.duration_s),
                "peak": float(stats.peak),
                "rms": float(stats.rms),
                "dc_offset": float(stats.dc_offset),
                "clipped_ratio": float(stats.clipped_ratio),
                "zero_crossing_rate": float(stats.zero_crossing_rate),
                "probably_noise_or_invalid": bool(stats.is_probably_noise_or_invalid),
                "probably_noise_texture": noise_texture_flag,
            },
            "energy_continuity_stats": {
                "low_energy_floor": float(continuity_stats.low_energy_floor),
                "low_energy_fraction": float(continuity_stats.low_energy_fraction),
                "max_low_energy_s": float(continuity_stats.max_low_energy_s),
                "max_low_energy_start_s": float(continuity_stats.max_low_energy_start_s),
                "leading_low_energy_s": float(continuity_stats.leading_low_energy_s),
                "trailing_low_energy_s": float(continuity_stats.trailing_low_energy_s),
                "has_long_low_energy_gap": bool(continuity_stats.has_long_low_energy_gap),
                "has_long_trailing_fade": bool(continuity_stats.has_long_trailing_fade),
            },
        }
        # The value the pipeline USED: what was sent, else the pipeline's own default.
        metadata["guidance_scale"], metadata["guidance_scale_source"] = _used_value(
            call_sig, kwargs, "guidance_scale", guidance_scale, guidance_source
        )
        if self._device_fallback is not None:
            metadata["device_fallback_from"] = self._device_fallback["from"]
            metadata["device_fallback_reason"] = self._device_fallback["reason"]
        for key in ("bpm", "keyscale", "timesignature"):
            if key in kwargs:
                metadata[key] = kwargs[key]

        return GeneratedAsset(data=bytes(wav_bytes), mime_type="audio/wav", metadata=metadata)
