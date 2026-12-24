"""
Stable Audio Open backend adapter.

This backend targets Stability AI's gated Stable Audio Open Small checkpoint.
AbstractMusic vendors the minimal `stable-audio-tools==0.0.19` model code under
`abstractmusic.vendor.stable_audio_open_min` so users do not need to install
the upstream package (which pulls heavy UI/training dependencies). The model
is gated on Hugging Face, so loading may require `huggingface-cli login` and
license acceptance.
"""

from __future__ import annotations

import gc
import sys
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Sequence

from ..errors import AbstractMusicError, OptionalDependencyMissingError
from ._weights import weights_missing_error
from .base_backend import module_weights_bytes, run_before_load
from ..huggingface import require_hf_repo_id
from .base_backend import registry_block as _registry_block
from . import _request_checks as _checks
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities, ProviderModelInfo
from .diffusers_audio import _encode_wav_bytes, _resolve_device


def _lazy_import_torch():
    try:
        import torch  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): torch. "
            "Install via: pip install 'abstractmusic[stable-audio]'"
        ) from e
    return torch


def _lazy_import_stable_audio_open_min():
    try:
        from ..vendor import stable_audio_open_min  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): abstractmusic stable-audio vendor runtime. "
            "Reinstall AbstractMusic or file a bug report."
        ) from e
    return stable_audio_open_min


_BACKEND_NAME = "Stable Audio Open (abstractmusic:stable-audio)"
#: The longest request this backend accepts (the checkpoint's window is 11.889 s).
_MAX_DURATION_S = 11.0
#: Request `extra` keys this backend uses (anything else set by the caller is refused).
_ACCEPTED_EXTRA = frozenset({"sampler_type"})
#: Keys the CLI forwards to every engine with a value meaning "no choice".
_NEUTRAL_EXTRA = {"composition_mode": ("auto",)}
#: The files of the checkpoint repository the vendored loader reads
#: (`vendor/stable_audio_open_min/models/pretrained.py::get_pretrained_model`: model_config.json,
#: then model.safetensors; model.ckpt only when a repository has no model.safetensors, which the
#: published checkpoint has). What an explicit download of the declared model fetches. The T5
#: text encoder (`t5-base`) is another repository, which the loader fetches itself at first load.
DOWNLOAD_ALLOW_PATTERNS = ("model_config.json", "model.safetensors")
#: The separate repository the checkpoint's conditioning config names (`t5_model_name: t5-base`):
#: its text encoder, read by transformers at load (the four files it reads, 0.89 GB measured).
#: An explicit download of the model fetches it too; a local-only load needs it in the cache.
T5_ENCODER_REPO = "t5-base"
T5_ENCODER_ALLOW_PATTERNS = ("config.json", "model.safetensors", "spiece.model", "tokenizer.json")
T5_ENCODER_BYTES = 893_828_607


def t5_encoder_cached() -> bool:
    """Whether the t5-base text encoder is whole in the Hugging Face cache (every file its declared
    download states). Its id has no organisation part, which `is_model_cached` does not accept."""

    from ..availability import repo_snapshot_passes, snapshot_matches_patterns

    return repo_snapshot_passes(T5_ENCODER_REPO, lambda snap: snapshot_matches_patterns(snap, T5_ENCODER_ALLOW_PATTERNS))


def _model_dtype(model: Any) -> Optional[str]:
    """The dtype the loaded weights are in (None when the model does not say)."""

    try:
        return str(next(model.parameters()).dtype).replace("torch.", "")
    except Exception:
        return None


def _apply_runtime_flags(config: "StableAudioBackendConfig", runtime: Any = None) -> None:
    """Pass the runtime switches down to the vendored runtime (module-level flags there; off by
    default). A runtime without the switch can only run with it off: asking for it is an error."""

    runtime = runtime if runtime is not None else _lazy_import_stable_audio_open_min()
    setter = getattr(runtime, "set_torch_compile", None)
    if callable(setter):
        setter(bool(config.torch_compile))
    elif config.torch_compile:
        raise AbstractMusicError(
            "StableAudioBackend: torch_compile=True, but the loaded Stable Audio Open runtime has no torch.compile switch."
        )


def _prompt_length(model: Any, prompt: str, *, backend: str, encoder: str) -> Dict[str, Any]:
    """Refuse a prompt the model's prompt conditioner would cut: it tokenizes with truncation=True at
    its `max_length`, which the checkpoint's model_config.json sets (read from the loaded model)."""

    conditioners = getattr(getattr(model, "conditioner", None), "conditioners", None)
    cond = conditioners["prompt"] if conditioners is not None and "prompt" in conditioners else None
    tokenizer = getattr(cond, "tokenizer", None)
    limit = getattr(cond, "max_length", None)
    if tokenizer is None or not isinstance(limit, int):
        return {"checked": False, "reason": "the loaded model exposes no prompt conditioner with a tokenizer and max_length"}
    return _checks.refuse_over_long(
        prompt, tokenizer, limit, field="prompt", backend=backend,
        where=f"the {encoder} prompt conditioner's max_length {limit} from the checkpoint's model_config.json",
    )


def _time_shift(dist_shift: Any, t: Any, seq_len: int) -> Any:
    if dist_shift is None:
        return t
    time_shift = getattr(dist_shift, "time_shift", None)
    if callable(time_shift):
        return time_shift(t, seq_len)
    return t


def _sample_rf_pingpong(torch: Any, model_fn: Any, noise: Any, *, steps: int, dist_shift: Any, **extra_args: Any) -> Any:
    t = torch.linspace(1, 0, int(steps) + 1, device=noise.device, dtype=noise.dtype)
    t = _time_shift(dist_shift, t, int(noise.shape[-1]))
    ts = noise.new_ones([noise.shape[0]])
    x = noise
    for i in range(len(t) - 1):
        denoised = x - t[i] * model_fn(x, t[i] * ts, **extra_args)
        t_next = t[i + 1]
        x = (1 - t_next) * denoised + t_next * torch.randn_like(x)
    return x


def _sample_rf_euler(torch: Any, model_fn: Any, noise: Any, *, steps: int, dist_shift: Any, **extra_args: Any) -> Any:
    t = torch.linspace(1, 0, int(steps) + 1, device=noise.device, dtype=noise.dtype)
    t = _time_shift(dist_shift, t, int(noise.shape[-1]))
    x = noise
    for t_curr, t_prev in zip(t[:-1], t[1:]):
        t_curr_tensor = t_curr * torch.ones((x.shape[0],), dtype=x.dtype, device=x.device)
        dt = t_prev - t_curr
        v = model_fn(x, t_curr_tensor, **extra_args)
        x = x + dt * v
    return x


def _generate_diffusion_cond_minimal(
    torch: Any,
    model: Any,
    *,
    steps: int,
    cfg_scale: float,
    conditioning: Any,
    sample_size: int,
    sampler_type: str,
    seed: int,
    device: str,
    ) -> Any:
    """Minimal Stable Audio RF generation path.

    AbstractMusic keeps this rectified-flow loop local so the `stable-audio`
    backend does not depend on upstream sampling stacks (k-diffusion, UI, and
    training tooling). Stable Audio Open Small uses the rectified-flow path,
    which is small enough to keep here.
    """

    pretransform = getattr(model, "pretransform", None)
    latent_sample_size = int(sample_size)
    if pretransform is not None:
        latent_sample_size = latent_sample_size // int(getattr(pretransform, "downsampling_ratio", 1) or 1)

    seed = int(seed) if int(seed) >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
    torch.manual_seed(seed)
    if str(device) == "cuda":
        try:
            torch.cuda.manual_seed_all(seed)
        except Exception:
            pass

    noise = torch.randn([1, int(getattr(model, "io_channels")), latent_sample_size], device=device)
    conditioning_tensors = model.conditioner(conditioning, device)
    conditioning_inputs = model.get_conditioning_inputs(conditioning_tensors)

    model_dtype = next(model.model.parameters()).dtype
    noise = noise.type(model_dtype)
    conditioning_inputs = {
        key: value.type(model_dtype) if value is not None and hasattr(value, "type") else value
        for key, value in conditioning_inputs.items()
    }

    diff_objective = str(getattr(model, "diffusion_objective", ""))
    if diff_objective not in {"rectified_flow", "rf_denoiser"}:
        raise ValueError(
            "StableAudioBackend's minimal dependency path only supports rectified-flow Stable Audio models. "
            f"Model diffusion_objective={diff_objective!r}."
        )

    sampler = str(sampler_type or "pingpong").strip().lower()
    sampler_kwargs = {
        **conditioning_inputs,
        "dist_shift": getattr(model, "dist_shift", None),
        "cfg_scale": float(cfg_scale),
        "batch_cfg": True,
        "rescale_cfg": True,
    }
    if sampler == "pingpong":
        sampled = _sample_rf_pingpong(torch, model.model, noise, steps=int(steps), **sampler_kwargs)
    elif sampler == "euler":
        sampled = _sample_rf_euler(torch, model.model, noise, steps=int(steps), **sampler_kwargs)
    else:
        raise ValueError("StableAudioBackend supports sampler_type='pingpong' or 'euler' in minimal mode.")

    if pretransform is not None:
        sampled = sampled.to(next(pretransform.parameters()).dtype)
        sampled = pretransform.decode(sampled)

    try:
        if str(device) == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass
    return sampled


@dataclass(frozen=True)
class StableAudioBackendConfig:
    model_id: str = "stabilityai/stable-audio-open-small"
    device: str = "auto"
    duration_s: float = 11.0
    num_inference_steps: int = 8
    guidance_scale: float = 1.0
    sampler_type: str = "pingpong"
    # One CPU retry after a RuntimeError on MPS, only with device='auto' (off by default).
    auto_retry_cpu_on_mps_error: bool = False
    # torch.compile in the vendored runtime (formerly the ENABLE_TORCH_COMPILE variable); off by default.
    torch_compile: bool = False
    # True: read the Hugging Face cache only (the checkpoint and its t5-base text encoder) and raise
    # ModelWeightsMissingError when they are not there (the AbstractCore plugin always sets it);
    # False: fetch missing files (the CLI).
    local_files_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", require_hf_repo_id(self.model_id, field_name="model_id"))
        _checks.check_cpu_retry_switch(self.device, self.auto_retry_cpu_on_mps_error, backend=_BACKEND_NAME)


class StableAudioBackend:
    """Local text-to-audio backend powered by stable-audio-tools."""

    backend_id = "abstractmusic:stable-audio"

    def __init__(self, *, config: Optional[StableAudioBackendConfig] = None) -> None:
        self._config = config or StableAudioBackendConfig()
        self._model = None
        self._model_config: Optional[Dict[str, Any]] = None
        self._device: Optional[str] = None
        self._device_fallback: Optional[Dict[str, Any]] = None

    def get_capabilities(self) -> MusicBackendCapabilities:
        return _checks.flat_capabilities(
            _registry_block(str(self._config.model_id)),
            model_id=str(self._config.model_id),
            unknown_model=dict(
                supported_tasks=("text_to_audio",),
                output_formats=("wav",),
                supports_lyrics=False,
                supports_negative_prompt=False,
                supports_guidance_scale=True,
                supports_reference_audio=False,
                supports_video=False,
                max_duration_s=_MAX_DURATION_S,
            ),
            official_8bit_available=False,
            preferred_precision="official stable-audio-tools checkpoint; no official 8-bit artifact reviewed",
        )

    def list_provider_models(self, *, task: Optional[str] = None) -> Sequence[ProviderModelInfo]:
        if task is not None and task not in {"text_to_audio"}:
            return ()
        return (
            ProviderModelInfo(
                id=str(self._config.model_id),
                object="model",
                owned_by="stabilityai",
                capabilities=("text_to_audio",),
                raw={"license": self.get_capabilities().license, "backend": self.backend_id},
            ),
        )

    def preload(self, *, device_override: Optional[str] = None) -> None:
        if self._model is not None and self._model_config is not None:
            return

        local_only = bool(self._config.local_files_only)
        if local_only:
            # Cache only (the AbstractCore plugin): refused before any Hugging Face function is
            # asked (and before any runtime is imported) when the checkpoint or the t5-base text encoder it loads is not in the cache.
            from ..availability import is_model_cached, snapshot_matches_patterns

            model_id = str(self._config.model_id)
            if not is_model_cached(model_id, snapshot_check=lambda snap: snapshot_matches_patterns(snap, DOWNLOAD_ALLOW_PATTERNS)):
                raise weights_missing_error("stable-audio", "Stable Audio Open", model_id)
            if not t5_encoder_cached():
                raise weights_missing_error(
                    "stable-audio", "Stable Audio Open", model_id, missing=f"The {T5_ENCODER_REPO} text encoder {model_id} loads"
                )

        run_before_load(self)  # its weights are here: release a previously resident checkpoint now
        torch = _lazy_import_torch()
        stable_audio_open = _lazy_import_stable_audio_open_min()
        _apply_runtime_flags(self._config, stable_audio_open)

        device = device_override or _resolve_device(torch, self._config.device)
        try:
            if local_only:
                model, model_config = stable_audio_open.get_pretrained_model(str(self._config.model_id), local_files_only=True)
            else:
                model, model_config = stable_audio_open.get_pretrained_model(str(self._config.model_id))
        except Exception as exc:
            if local_only and isinstance(exc, OSError):  # FileNotFoundError (the hub) or transformers' OSError
                from ..availability import is_model_cached, snapshot_matches_patterns

                model_id = str(self._config.model_id)
                if not is_model_cached(model_id, snapshot_check=lambda snap: snapshot_matches_patterns(snap, DOWNLOAD_ALLOW_PATTERNS)):
                    raise weights_missing_error("stable-audio", "Stable Audio Open", model_id, cause=exc) from exc
                if not t5_encoder_cached():
                    raise weights_missing_error(
                        "stable-audio", "Stable Audio Open", model_id, cause=exc,
                        missing=f"The {T5_ENCODER_REPO} text encoder {model_id} loads",
                    ) from exc
            msg = str(exc)
            name = type(exc).__name__
            lowered = msg.lower()
            if "gated" in lowered or "forbidden" in lowered or "403" in lowered or name in {"GatedRepoError"}:
                raise AbstractMusicError(
                    "Cannot download Stable Audio Open Small weights from Hugging Face (gated). "
                    "Accept the model terms on Hugging Face and set `HF_TOKEN`, "
                    "or run `huggingface-cli login`."
                ) from exc
            raise
        to_fn = getattr(model, "to", None)
        if callable(to_fn):
            model = to_fn(device)
        eval_fn = getattr(model, "eval", None)
        if callable(eval_fn):
            eval_fn()

        self._model = model
        self._model_config = dict(model_config or {})
        self._device = device

    def set_before_load(self, callback: Any) -> None:
        """Called once just before this backend starts loading weights (see `run_before_load`)."""
        self._before_load = callback

    def loaded_state(self) -> Optional[Dict[str, Any]]:
        """The checkpoint this backend holds in memory now (None: nothing loaded)."""
        if self._model is None:
            return None
        return {"model": str(self._config.model_id), "device": str(self._device) if self._device else None,
                "size_bytes": module_weights_bytes(self._model)}

    def unload(self) -> None:
        """Best-effort: release Stable Audio Open model weights and allocator caches."""
        self._model = None
        self._model_config = None
        self._device = None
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

    def _sample_rate(self) -> int:
        cfg = self._model_config or {}
        sr = cfg.get("sample_rate")
        try:
            if int(sr) > 0:
                return int(sr)
        except Exception:
            pass
        return 44100

    def _sample_size(self) -> int:
        cfg = self._model_config or {}
        sample_size = cfg.get("sample_size")
        try:
            if int(sample_size) > 0:
                return int(sample_size)
        except Exception:
            pass
        return int(self._sample_rate() * 11.0)

    def _generate_with_current_device(
        self,
        *,
        prompt: str,
        duration_s: float,
        steps: int,
        cfg_scale: float,
        sampler_type: str,
        seed: Optional[int],
    ) -> Any:
        torch = _lazy_import_torch()
        assert self._model is not None
        _apply_runtime_flags(self._config, _lazy_import_stable_audio_open_min())

        device = str(self._device or "cpu")
        if isinstance(seed, int) and seed >= 0:
            try:
                torch.manual_seed(int(seed))
                if device == "cuda":
                    torch.cuda.manual_seed_all(int(seed))
            except Exception:
                pass

        conditioning = [{"prompt": prompt, "seconds_total": float(duration_s)}]
        with torch.no_grad():
            return _generate_diffusion_cond_minimal(
                torch,
                self._model,
                steps=int(steps),
                cfg_scale=float(cfg_scale),
                conditioning=conditioning,
                sample_size=int(self._sample_size()),
                sampler_type=str(sampler_type),
                seed=int(seed) if seed is not None else -1,
                device=device,
            )

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        name = _BACKEND_NAME
        fmt, format_source = _checks.resolve_format(request.format, ("wav",), backend=name, default="wav")
        for field, value in (
            ("lyrics", request.lyrics),
            ("negative_prompt", request.negative_prompt),
            ("vocal_language", request.vocal_language),
            ("composition_plan", request.composition_plan),
        ):
            if value is not None and (not isinstance(value, str) or value.strip()):
                raise _checks.MusicRequestError(f"{name} takes no {field}: it would be ignored. Remove it.")
        extra = _checks.refuse_unknown_extra(request.extra, _ACCEPTED_EXTRA, backend=name, neutral=_NEUTRAL_EXTRA)
        _checks.refuse_unsupported_fields(request, (), backend=name)
        seed, seed_source = _checks.resolve_seed(request.seed, backend=name)

        prompt = str(request.prompt or "")
        duration_s = float(request.duration_s if request.duration_s is not None else self._config.duration_s)
        if duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if duration_s > _MAX_DURATION_S:
            raise ValueError(f"Stable Audio Open Small supports up to {_MAX_DURATION_S:g} seconds")

        steps = int(request.num_inference_steps if request.num_inference_steps is not None else self._config.num_inference_steps)
        cfg_scale = float(request.guidance_scale if request.guidance_scale is not None else self._config.guidance_scale)
        sampler_type = str(extra.get("sampler_type", self._config.sampler_type) or self._config.sampler_type)

        self.preload()
        assert self._model is not None
        _checks.check_sample_rate(request.sample_rate, self._sample_rate(), backend=name)
        text_lengths = {"prompt": _prompt_length(self._model, prompt, backend=name, encoder="T5")}
        window = int(self._sample_size())
        if _checks.required_samples(duration_s, self._sample_rate()) > window:
            raise _checks.MusicRequestError(
                f"{name}: the model generates a fixed window of {window / self._sample_rate():.3f} s; "
                f"duration_s={duration_s:g} does not fit in it."
            )

        configured_device = self._config.device
        try:
            audio = self._generate_with_current_device(
                prompt=prompt,
                duration_s=duration_s,
                steps=steps,
                cfg_scale=cfg_scale,
                sampler_type=sampler_type,
                seed=seed,
            )
        except RuntimeError as e:
            if isinstance(e, _checks.AbstractMusicError):
                raise
            failed_device = str(self._device or "")
            if failed_device.lower() != "mps":
                raise
            if not _checks.cpu_retry_allowed(configured_device, failed_device, self._config.auto_retry_cpu_on_mps_error):
                raise _checks.device_failure(name, failed_device, configured_device, e) from e
            print(
                "WARNING #FALLBACK (opted in) : stable-audio-tools failed on Apple MPS; retrying on CPU. "
                f"Original error: {e}",
                file=sys.stderr,
            )
            self._model = None
            self._model_config = None
            self._device = None
            self.preload(device_override="cpu")
            self._device_fallback = {"from": failed_device, "reason": f"{type(e).__name__}: {e}"}
            audio = self._generate_with_current_device(
                prompt=prompt,
                duration_s=duration_s,
                steps=steps,
                cfg_scale=cfg_scale,
                sampler_type=sampler_type,
                seed=seed,
            )

        if hasattr(audio, "detach"):
            if int(getattr(audio, "ndim", 0) or 0) >= 3:
                audio = audio[0]
        elif isinstance(audio, (list, tuple)) and audio:
            audio = audio[0]

        sample_rate = self._sample_rate()
        wav_bytes = _encode_wav_bytes(audio, sample_rate=sample_rate)
        # The model fills a fixed window (seconds_total only conditions it): the result is cut to
        # the requested length, never returned longer.
        wav_bytes, duration_report = _checks.fit_wav_to_duration(wav_bytes, duration_s=duration_s, backend=name)

        metadata: Dict[str, Any] = {
            "backend": self.backend_id,
            "model_id": str(self._config.model_id),
            "device": str(self._device or "cpu"),
            "device_requested": str(configured_device or "auto"),
            "dtype": _model_dtype(self._model),
            "sampling_rate_source": "model_config" if (self._model_config or {}).get("sample_rate") else "assumed_44100",
            "duration_s": float(duration_s),
            "duration_enforcement": duration_report,
            "sampling_rate": int(sample_rate),
            "num_inference_steps": int(steps),
            "num_inference_steps_source": "request" if request.num_inference_steps is not None else "config",
            "guidance_scale": float(cfg_scale),
            "guidance_scale_source": "request" if request.guidance_scale is not None else "config",
            "sampler_type": sampler_type,
            "seed": int(seed),
            "format": fmt,
            "format_source": format_source,
            "seed_source": seed_source,
            "text_lengths": text_lengths,
        }
        if self._device_fallback is not None:
            metadata["device_fallback_from"] = self._device_fallback["from"]
            metadata["device_fallback_reason"] = self._device_fallback["reason"]
        return GeneratedAsset(data=bytes(wav_bytes), mime_type="audio/wav", metadata=metadata)
