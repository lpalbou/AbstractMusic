"""
Diffusers-based local text-to-audio backend.

This backend loads a Diffusers audio pipeline from a Hugging Face model id and
generates audio in-process. Output is encoded as WAV bytes using the stdlib
`wave` module (no external codecs required).
"""

from __future__ import annotations

import gc
import inspect
import io
import sys
import wave
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

from ..errors import CapabilityNotSupportedError, OptionalDependencyMissingError, UnknownModelError
from ._weights import weights_missing_error
from .base_backend import module_weights_bytes, run_before_load
from ..huggingface import require_hf_repo_id
from .base_backend import generic_block as _generic_block
from . import _request_checks as _checks
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities


def _lazy_import_torch():
    try:
        import torch  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): torch. Install via: pip install 'torch'"
        ) from e
    return torch


def _lazy_import_diffusers():
    try:
        import diffusers  # type: ignore
        from diffusers import DiffusionPipeline  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): diffusers. Install via: pip install 'diffusers'"
        ) from e
    return diffusers, DiffusionPipeline


def _lazy_import_numpy():
    try:
        import numpy as np  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): numpy. Install via: pip install 'numpy'"
        ) from e
    return np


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
    return "cpu"


_BACKEND_NAME = "Diffusers (abstractmusic:diffusers)"
_DTYPE_NAMES = {"auto": "auto", "float16": "float16", "fp16": "float16", "half": "float16", "bfloat16": "bfloat16",
                "bf16": "bfloat16", "float32": "float32", "fp32": "float32", "float": "float32"}
#: Pipeline arguments the backend fills from request fields; an `extra` key may not set them.
_MAPPED_PIPELINE_ARGS = frozenset({
    "prompt", "num_inference_steps", "guidance_scale", "negative_prompt", "generator", "audio_length_in_s",
    "audio_end_in_s",
})
#: Keys the CLI forwards to every engine with a value meaning "no choice".
_NEUTRAL_EXTRA = {"composition_mode": ("auto",)}


def resolve_dtype_name(dtype: Any, *, device: str, backend: str = _BACKEND_NAME) -> str:
    """The dtype to load: `auto` chooses (float16 on CUDA/MPS, float32 on CPU); an explicit
    dtype the device cannot run raises. Never substituted."""

    raw = str(dtype or "").strip().lower() or "auto"
    d = _DTYPE_NAMES.get(raw)
    dev = str(device or "").strip().lower() or "cpu"
    if d is None:
        raise _checks.MusicRequestError(f"{backend}: torch_dtype={dtype!r} is not one of auto, float16, bfloat16, float32.")
    if d == "auto":
        return "float16" if dev in {"cuda", "mps"} else "float32"
    if d == "float16" and dev == "cpu":
        raise _checks.MusicRequestError(
            f"{backend}: torch_dtype='float16' is not supported on the CPU. Use torch_dtype='float32' (or 'auto')."
        )
    if d == "bfloat16" and dev not in {"cuda", "xpu"}:
        raise _checks.MusicRequestError(
            f"{backend}: torch_dtype='bfloat16' is supported on cuda/xpu only by this backend; device is {dev!r}. "
            "Use torch_dtype='float32' (or 'auto')."
        )
    return d


def _resolve_dtype(torch_mod: Any, dtype: str, *, device: str, backend: str = _BACKEND_NAME) -> Any:
    return getattr(torch_mod, resolve_dtype_name(dtype, device=device, backend=backend))


def _coerce_waveform_to_np(audio: Any) -> Tuple[Any, int]:
    """Return (np.ndarray waveform, inferred_channels_hint).

    The channel hint is the number of channels when inferable, otherwise 1.
    """
    np = _lazy_import_numpy()

    if hasattr(audio, "detach") and callable(getattr(audio, "detach", None)):
        # torch tensor
        audio = audio.detach().cpu().float().numpy()
    else:
        audio = np.asarray(audio)

    if audio.ndim == 1:
        return audio, 1
    if audio.ndim == 2:
        # Heuristic: many libraries represent audio as (channels, samples).
        # If first dim is small, assume channels-first.
        if int(audio.shape[0]) <= 8 and int(audio.shape[1]) > int(audio.shape[0]):
            return audio.T, int(audio.shape[0])
        return audio, int(audio.shape[1])
    raise ValueError("Unsupported audio array shape; expected 1D or 2D waveform")


def _encode_wav_bytes(audio_np: Any, *, sample_rate: int) -> bytes:
    np = _lazy_import_numpy()
    x, _ = _coerce_waveform_to_np(audio_np)
    x = np.asarray(x, dtype=np.float32)

    # Ensure (samples, channels)
    if x.ndim == 1:
        x = x[:, None]
    elif x.ndim != 2:
        raise ValueError("Unsupported audio array shape after coercion")

    # Clip and convert to 16-bit PCM.
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2", copy=False)
    n_channels = int(pcm.shape[1])

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes(order="C"))
    return buf.getvalue()


def _pipeline_text_lengths(pipe: Any, prompt: str, negative_prompt: Optional[str], *, backend: str) -> Dict[str, Any]:
    """Refuse text a Diffusers audio pipeline would cut: StableAudioPipeline and AudioLDM2Pipeline
    tokenize the prompt (and negative prompt) with truncation=True at each tokenizer's
    model_max_length. Tokenizers checked: `tokenizer` and `tokenizer_2` (a VITS tokenizer reads the
    transcription, not the prompt, and is skipped). A pipeline exposing none is recorded unchecked."""

    out: Dict[str, Any] = {}
    texts = [("prompt", prompt)]
    if isinstance(negative_prompt, str) and negative_prompt.strip():
        texts.append(("negative_prompt", negative_prompt))
    for attr in ("tokenizer", "tokenizer_2"):
        tokenizer = getattr(pipe, attr, None)
        limit = getattr(tokenizer, "model_max_length", None)
        if tokenizer is None or "vits" in type(tokenizer).__name__.lower():
            continue
        if not isinstance(limit, int) or not 0 < limit < 1_000_000:
            continue
        for field, text in texts:
            out[f"{field}@{attr}"] = _checks.refuse_over_long(
                text, tokenizer, limit, field=field, backend=backend,
                where=f"{type(pipe).__name__}.{attr} model_max_length {limit}",
            )
    return out or {"checked": False, "reason": f"{type(pipe).__name__} exposes no tokenizer with a model_max_length"}


def _reject_known_incompatible_model(model_id: str) -> None:
    """Fail fast on checkpoints the registry knows no Diffusers pipeline can load.

    Without this, `from_pretrained` on a native-runtime-layout checkpoint dies
    with a misleading 404/network error while its weights sit fully cached.
    """

    try:
        from ..model_capabilities import MusicModelCapabilitiesRegistry

        spec = MusicModelCapabilitiesRegistry().get(str(model_id))
    except UnknownModelError:
        return  # an id the registry does not list: the pipeline loads it or fails on it
    # Any other failure (an unreadable registry) is raised: the layout check is never skipped silently.
    if "acestep15" in {str(k) for k in spec.backend_kinds}:
        raise CapabilityNotSupportedError(
            f"{model_id} is the native-layout ACE-Step 1.5 repository, which no Diffusers pipeline can load; it runs "
            "on the acestep15 backend (CLI: --backend acestep15)."
        )
    if str(spec.status).startswith("incompatible"):
        raise CapabilityNotSupportedError(
            f"{model_id} is published in a repository layout no Diffusers pipeline can load "
            f"(registry status: {spec.status}). Choose a Diffusers-layout checkpoint instead."
        )


@dataclass(frozen=True)
class DiffusersAudioBackendConfig:
    model_id: str
    device: str = "auto"
    # auto: float16 on CUDA/MPS, float32 on CPU (the old "float16" default did the same by
    # silently replacing float16 on the CPU; an explicit float16 on the CPU now raises).
    torch_dtype: str = "auto"
    pipeline_class: Optional[str] = None  # e.g. "AudioLDMPipeline", "AudioLDM2Pipeline", "StableAudioPipeline"
    num_inference_steps: int = 50
    guidance_scale: Optional[float] = None
    duration_s: Optional[float] = 10.0
    sampling_rate: Optional[int] = None
    # On Apple Silicon MPS some vocoder convs raise "Output channels > 65536 not supported at
    # the MPS device." True allows ONE CPU float32 retry then, only with device='auto' (off by default).
    auto_retry_cpu_on_mps_error: bool = False
    # True: read the Hugging Face cache only and raise ModelWeightsMissingError when the checkpoint
    # is not there (the AbstractCore plugin always sets it: a request may name any checkpoint, and
    # naming one must never fetch it); False: Diffusers fetches missing files (the CLI).
    local_files_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", require_hf_repo_id(self.model_id, field_name="model_id"))
        _checks.check_cpu_retry_switch(self.device, self.auto_retry_cpu_on_mps_error, backend=_BACKEND_NAME)


class DiffusersAudioBackend:
    """Local text-to-audio backend powered by Diffusers."""

    backend_id = "abstractmusic:diffusers"

    def __init__(self, *, config: DiffusersAudioBackendConfig) -> None:
        self._config = config
        self._pipe = None
        self._pipe_device = None
        self._pipe_dtype: Optional[str] = None
        self._device_fallback: Optional[Dict[str, Any]] = None

        mid = str(config.model_id or "").strip()
        if not mid:
            raise ValueError("model_id is required for DiffusersAudioBackend")

    def preload(self) -> None:
        """Best-effort: load the Diffusers pipeline into memory."""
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
        """Best-effort: release the Diffusers pipeline and free allocator caches."""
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
        # What this backend's code does with a request, whatever the checkpoint (the generic block).
        return _checks.flat_capabilities(
            _generic_block("diffusers"),
            model_id=str(self._config.model_id),
            unknown_model=dict(
                supported_tasks=("text_to_music", "text_to_audio"),
                output_formats=("wav",),
                supports_lyrics=False,
            ),
            official_8bit_available=False,
            preferred_precision="official pipeline dtype; prefer official 8-bit artifacts when available",
        )

    def _load_pipe(self, *, device_override: Optional[str] = None, dtype_override: Optional[str] = None):
        if self._pipe is not None:
            return self._pipe

        _reject_known_incompatible_model(str(self._config.model_id))
        model_id = str(self._config.model_id)
        if self._config.local_files_only:
            from ..availability import is_model_cached, whole_repository_complete

            # Cache only: the weights are verified complete (model_index.json and every component
            # folder it names) before Diffusers or the Hub library is called; the loader is never the
            # missing-weights detector (it would ask the Hub library, which may contact huggingface.co).
            if not is_model_cached(model_id, snapshot_check=whole_repository_complete):
                raise weights_missing_error("diffusers", "Diffusers", model_id)
        torch = _lazy_import_torch()
        diffusers, DiffusionPipeline = _lazy_import_diffusers()

        device = device_override or _resolve_device(torch, self._config.device)
        dtype_name = resolve_dtype_name(dtype_override or self._config.torch_dtype, device=device)
        dtype = getattr(torch, dtype_name)

        pipe_cls = None
        if isinstance(self._config.pipeline_class, str) and self._config.pipeline_class.strip():
            pipe_cls = getattr(diffusers, self._config.pipeline_class.strip(), None)
            if pipe_cls is None:
                raise ValueError(f"Unknown diffusers pipeline class: {self._config.pipeline_class!r}")
        else:
            pipe_cls = DiffusionPipeline

        if self._config.local_files_only:
            run_before_load(self)  # its weights are here: release a previously resident checkpoint now
            try:
                pipe = pipe_cls.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True)  # type: ignore[attr-defined]
            except FileNotFoundError as e:  # a file the pipeline needs is not in the cache
                raise weights_missing_error("diffusers", "Diffusers", model_id, cause=e) from e
        else:
            run_before_load(self)
            pipe = pipe_cls.from_pretrained(model_id, torch_dtype=dtype)  # type: ignore[attr-defined]

        # Move to device when supported.
        to_fn = getattr(pipe, "to", None)
        if callable(to_fn):
            pipe = to_fn(device)

        self._pipe = pipe
        self._pipe_device = device
        self._pipe_dtype = dtype_name
        return self._pipe

    def _pipeline_sampling_rate(self, pipe: Any) -> Optional[int]:
        """The rate the loaded pipeline states (StableAudioPipeline: vae.sampling_rate;
        AudioLDM/AudioLDM2: vocoder.config.sampling_rate), or None."""

        for owner_name, attr in (("vae", "sampling_rate"), ("vocoder", "config")):
            owner = getattr(pipe, owner_name, None)
            value = getattr(owner, attr, None) if owner is not None else None
            if attr == "config":
                value = getattr(value, "sampling_rate", None) if value is not None else None
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return int(value)
        return None

    def _sampling_rate_and_source(self, pipe: Any) -> Tuple[int, str]:
        stated = self._pipeline_sampling_rate(pipe)
        configured = self._config.sampling_rate
        if isinstance(configured, int) and configured > 0:
            if stated is not None and int(stated) != int(configured):
                raise _checks.MusicRequestError(
                    f"{_BACKEND_NAME}: sampling_rate={configured} is configured but the pipeline produces {stated} Hz; "
                    "the samples would be mislabelled (nothing is resampled). Remove sampling_rate from the config."
                )
            return int(configured), ("pipeline" if stated is not None else "config")
        if stated is not None:
            return int(stated), "pipeline"
        # Common default for the AudioLDM family, used only when the pipeline states nothing.
        return 16000, "assumed_16000"

    def _infer_sampling_rate(self, pipe: Any) -> int:
        return self._sampling_rate_and_source(pipe)[0]

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        name = _BACKEND_NAME
        fmt, format_source = _checks.resolve_format(request.format, ("wav",), backend=name, default="wav")
        for field, value in (
            ("lyrics", request.lyrics),
            ("vocal_language", request.vocal_language),
            ("composition_plan", request.composition_plan),
        ):
            if value is not None and (not isinstance(value, str) or value.strip()):
                raise _checks.MusicRequestError(
                    f"{name}: a Diffusers audio pipeline takes no {field}: it would be ignored. Remove it."
                )
        seed = _checks.parse_seed(request.seed, backend=name)
        torch = _lazy_import_torch()
        pipe = self._load_pipe()
        pipe_name = type(pipe).__name__

        prompt = str(request.prompt or "")
        if not prompt.strip():
            prompt = ""

        steps = int(request.num_inference_steps) if request.num_inference_steps is not None else int(self._config.num_inference_steps)
        duration_s = float(request.duration_s) if request.duration_s is not None else (float(self._config.duration_s) if self._config.duration_s is not None else None)
        guidance_scale = float(request.guidance_scale) if request.guidance_scale is not None else (float(self._config.guidance_scale) if self._config.guidance_scale is not None else None)

        try:
            call_sig = inspect.signature(pipe.__call__)
        except Exception as exc:
            raise _checks.MusicRequestError(
                f"{name}: cannot read the arguments of {pipe_name}.__call__ ({exc}); no request field can be "
                "checked, so nothing is sent."
            ) from exc
        params = set(call_sig.parameters.keys())

        refused = []
        if request.num_inference_steps is not None and "num_inference_steps" not in params:
            refused.append("num_inference_steps")
        if request.guidance_scale is not None and "guidance_scale" not in params:
            refused.append("guidance_scale")
        if isinstance(request.negative_prompt, str) and request.negative_prompt.strip() and "negative_prompt" not in params:
            refused.append("negative_prompt")
        if seed is not None and "generator" not in params:
            refused.append("seed")
        duration_param = "audio_length_in_s" if "audio_length_in_s" in params else ("audio_end_in_s" if "audio_end_in_s" in params else None)
        if request.duration_s is not None and duration_param is None:
            refused.append("duration_s")
        if refused:
            raise _checks.MusicRequestError(
                f"{name}: the loaded pipeline {pipe_name} ({self._config.model_id}) takes no "
                f"{', '.join(refused)}: the value(s) would be dropped. Remove them."
            )
        accepted_extra = sorted(params - _MAPPED_PIPELINE_ARGS - {"self", "args", "kwargs"})
        extra = _checks.refuse_unknown_extra(
            request.extra, accepted_extra, backend=f"{name} pipeline {pipe_name}", neutral=_NEUTRAL_EXTRA
        )
        _checks.refuse_unsupported_fields(request, (), backend=name)

        text_lengths = _pipeline_text_lengths(pipe, prompt, request.negative_prompt, backend=name)
        sr, sr_source = self._sampling_rate_and_source(pipe)
        _checks.check_sample_rate(
            request.sample_rate, sr if sr_source != "assumed_16000" else None, backend=name
        )

        seed_used: Optional[int] = None
        seed_source = "pipeline_has_no_generator"
        kwargs: Dict[str, Any] = {}
        if "num_inference_steps" in params:
            kwargs["num_inference_steps"] = int(steps)
        if guidance_scale is not None and "guidance_scale" in params:
            kwargs["guidance_scale"] = float(guidance_scale)
        if isinstance(request.negative_prompt, str) and request.negative_prompt.strip():
            kwargs["negative_prompt"] = str(request.negative_prompt)
        if "generator" in params:
            seed_used, seed_source = _checks.resolve_seed(seed, backend=name)
            kwargs["generator"] = torch.Generator(device=str(self._pipe_device or "cpu")).manual_seed(int(seed_used))
        if duration_s is not None and duration_param is not None:
            kwargs[duration_param] = float(duration_s)
        enforce_duration = duration_s is not None and duration_param is not None
        kwargs.update(extra)

        configured_device = self._config.device
        try:
            out = pipe(prompt, **kwargs)
        except NotImplementedError as e:
            msg = str(e)
            failed_device = str(self._pipe_device or "")
            is_known_mps_limit = "Output channels > 65536 not supported at the MPS device" in msg
            if not (failed_device.lower() == "mps" and is_known_mps_limit):
                raise
            if not _checks.cpu_retry_allowed(configured_device, failed_device, self._config.auto_retry_cpu_on_mps_error):
                raise _checks.device_failure(name, failed_device, configured_device, e) from e
            print(
                "WARNING #FALLBACK (opted in) : PyTorch MPS limitation in vocoder (Output channels > 65536). "
                "Retrying music generation on CPU with torch_dtype=float32.",
                file=sys.stderr,
            )
            # Reload on CPU in float32 (do NOT move a float16 pipeline to CPU).
            self._pipe = None
            self._pipe_device = None
            self._pipe_dtype = None
            pipe = self._load_pipe(device_override="cpu", dtype_override="float32")
            self._device_fallback = {"from": failed_device, "reason": msg}
            if "generator" in kwargs:
                kwargs["generator"] = torch.Generator(device="cpu").manual_seed(int(seed_used))
            out = pipe(prompt, **kwargs)

        audios = getattr(out, "audios", None)
        if audios is None and isinstance(out, dict):
            audios = out.get("audios") or out.get("audio")
        if audios is None:
            raise ValueError("Diffusers pipeline did not return .audios")

        # Pick first waveform.
        audio0 = audios[0] if isinstance(audios, (list, tuple)) else audios

        wav_bytes = _encode_wav_bytes(audio0, sample_rate=sr)
        duration_report: Optional[Dict[str, Any]] = None
        if enforce_duration:
            wav_bytes, duration_report = _checks.fit_wav_to_duration(wav_bytes, duration_s=float(duration_s), backend=name)
        frames, _rate = _checks.wav_frames(wav_bytes)

        meta: Dict[str, Any] = {
            "backend": self.backend_id,
            "model_id": str(self._config.model_id),
            "pipeline_class": pipe_name,
            "format": fmt,
            "format_source": format_source,
            "device": str(self._pipe_device or ""),
            "device_requested": str(configured_device or "auto"),
            "dtype": self._pipe_dtype,
            "dtype_requested": str(self._config.torch_dtype or "auto"),
            "sampling_rate": int(sr),
            "sampling_rate_source": sr_source,
            "duration_s": frames / float(sr),
            "duration_source": ("request" if request.duration_s is not None else "config") if enforce_duration else "pipeline",
            "seed": seed_used,
            "seed_source": seed_source,
            "text_lengths": text_lengths,
        }
        # The values the pipeline USED: what was sent, else the pipeline's own default.
        for key, source in (
            ("num_inference_steps", "request" if request.num_inference_steps is not None else "config"),
            ("guidance_scale", "request" if request.guidance_scale is not None else "config"),
        ):
            param = call_sig.parameters.get(key)
            if key in kwargs:
                meta[key], meta[f"{key}_source"] = kwargs[key], source
            elif param is not None and param.default is not inspect.Parameter.empty:
                meta[key], meta[f"{key}_source"] = param.default, "pipeline_default"
        if duration_report is not None:
            meta["duration_enforcement"] = duration_report
        if extra:
            meta["pipeline_extra"] = sorted(extra)
        if self._device_fallback is not None:
            meta["device_fallback_from"] = self._device_fallback["from"]
            meta["device_fallback_reason"] = self._device_fallback["reason"]

        return GeneratedAsset(data=bytes(wav_bytes), mime_type="audio/wav", metadata=meta)
