"""
Stable Audio 3 backend adapter.

This backend uses AbstractMusic-owned runtime code under
`abstractmusic.vendor.stable_audio3_min` plus Hugging Face model files. It must
not import or wrap the upstream `stable_audio_3` package.
"""

from __future__ import annotations

import gc
import json
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from ..errors import OptionalDependencyMissingError
from ._weights import weights_missing_error
from .base_backend import module_weights_bytes, run_before_load
from ..huggingface import require_hf_repo_id
from .base_backend import registry_block as _registry_block
from . import _request_checks as _checks
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities, ProviderModelInfo
from .diffusers_audio import _encode_wav_bytes, _resolve_device


MODEL_ID_SMALL_MUSIC = "stabilityai/stable-audio-3-small-music"
MODEL_ID_SMALL_SFX = "stabilityai/stable-audio-3-small-sfx"
MODEL_ID_MEDIUM = "stabilityai/stable-audio-3-medium"

_MODEL_INFO: Dict[str, Dict[str, Any]] = {
    MODEL_ID_SMALL_MUSIC: {
        "name": "small-music",
        "display": "Stable Audio 3 Small Music",
        "max_duration_s": 120.0,
        "default_duration_s": 30.0,
        "sample_rate_hz": 44100,
        "hardware": "CPU",
    },
    MODEL_ID_SMALL_SFX: {
        "name": "small-sfx",
        "display": "Stable Audio 3 Small SFX",
        "max_duration_s": 120.0,
        # A sound effect is short: a request without a length gets 5 s, not a
        # 30 s bed the model then fills (R10.1, 2026-10-04).
        "default_duration_s": 5.0,
        "sample_rate_hz": 44100,
        "hardware": "CPU",
    },
    MODEL_ID_MEDIUM: {
        "name": "medium",
        "display": "Stable Audio 3 Medium",
        "max_duration_s": 380.0,
        "default_duration_s": 30.0,
        "sample_rate_hz": 44100,
        "hardware": "CUDA",
    },
}

_MODEL_ALIASES = {
    "small": MODEL_ID_SMALL_MUSIC,
    "small-music": MODEL_ID_SMALL_MUSIC,
    "small-sfx": MODEL_ID_SMALL_SFX,
    "sfx": MODEL_ID_SMALL_SFX,
    "stable-audio-3-small": MODEL_ID_SMALL_MUSIC,
    "stable-audio-3-small-music": MODEL_ID_SMALL_MUSIC,
    MODEL_ID_SMALL_MUSIC.lower(): MODEL_ID_SMALL_MUSIC,
    "stable-audio-3-small-sfx": MODEL_ID_SMALL_SFX,
    MODEL_ID_SMALL_SFX.lower(): MODEL_ID_SMALL_SFX,
    "medium": MODEL_ID_MEDIUM,
    "stable-audio-3-medium": MODEL_ID_MEDIUM,
    MODEL_ID_MEDIUM.lower(): MODEL_ID_MEDIUM,
}


def _lazy_import_torch():
    try:
        import torch  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): torch. "
            "Install via: pip install 'abstractmusic[stable-audio-3]'"
        ) from e
    return torch


def _lazy_import_huggingface_hub():
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): huggingface_hub. "
            "Install via: pip install 'abstractmusic[stable-audio-3]'"
        ) from e
    return hf_hub_download


def _lazy_import_safetensors():
    try:
        from safetensors.torch import load_file  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): safetensors. "
            "Install via: pip install 'abstractmusic[stable-audio-3]'"
        ) from e
    return load_file


def _canonical_model_id(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return MODEL_ID_SMALL_MUSIC
    aliased = _MODEL_ALIASES.get(raw.lower())
    if aliased:
        return aliased
    repo_id = require_hf_repo_id(raw, field_name="model_id")
    if repo_id not in _MODEL_INFO:
        allowed = ", ".join(sorted(_MODEL_INFO))
        raise ValueError(f"StableAudio3Backend supports model_id values: {allowed}. Got {repo_id!r}.")
    return repo_id


def _hf_token(explicit: Optional[str] = None) -> Optional[str]:
    """The Hugging Face credential: the explicit config value, else one of the token variables
    (a credential is the only thing read from the environment). Never written to the environment:
    it is passed to each download call."""

    if explicit and str(explicit).strip():
        return str(explicit).strip()
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(key)
        if value and str(value).strip():
            return str(value).strip()
    return None


def _apply_runtime_flags(config: "StableAudio3BackendConfig") -> None:
    """Pass the runtime switches down to the vendored runtime (module-level flags there)."""

    from abstractmusic.vendor.stable_audio3_min.models import utils as vendor_utils

    vendor_utils.set_torch_compile(bool(config.torch_compile))


_BACKEND_NAME = "Stable Audio 3 (abstractmusic:stable-audio-3)"
#: Request `extra` keys this backend uses (anything else set by the caller is refused).
_ACCEPTED_EXTRA = frozenset({"sampler_type", "duration_padding_sec", "apg_scale", "chunked_decode"})
#: Keys the CLI forwards to every engine with a value meaning "no choice".
_NEUTRAL_EXTRA = {"composition_mode": ("auto",)}
#: Checkpoint tensors this module deliberately does not load, with the reason. Empty: the
#: T5Gemma text encoder is loaded by its own `from_pretrained` (subfolder t5gemma-b-b-ul2) and
#: is not part of the module's state_dict, and every tensor of model.safetensors maps 1:1 onto
#: the module (checked against the headers of small-music, small-sfx and medium, 2026-12-02).
_NOT_LOADED_FROM_CHECKPOINT: Dict[str, str] = {}
#: The files of a checkpoint repository `load()` reads: its config, its weights, and the T5Gemma
#: text encoder's subfolder (every published checkpoint's model_config.json names that subfolder).
#: `DOWNLOAD_ALLOW_PATTERNS` is what an explicit download of a declared model fetches, nothing else.
CONFIG_FILE = "model_config.json"
WEIGHTS_FILE = "model.safetensors"
T5GEMMA_SUBFOLDER = "t5gemma-b-b-ul2"
DOWNLOAD_ALLOW_PATTERNS = (CONFIG_FILE, WEIGHTS_FILE, f"{T5GEMMA_SUBFOLDER}/*")


def _resolve_model_half(dtype: str, *, device: str) -> bool:
    """True = float16 weights. `auto`: float16 on CUDA, float32 elsewhere. An explicit dtype
    is used as named or refused (this runtime runs float32 everywhere, float16 on CUDA only)."""

    d = str(dtype or "").strip().lower() or "auto"
    dev = str(device or "").strip().lower() or "cpu"
    if d == "auto":
        return dev == "cuda"
    if d in {"float32", "fp32", "float"}:
        return False
    if d in {"float16", "fp16", "half"}:
        if dev == "cuda":
            return True
        raise _checks.MusicRequestError(
            f"{_BACKEND_NAME}: torch_dtype={dtype!r} runs on CUDA only in this runtime; device is {dev!r}. "
            "Use torch_dtype='float32' (or 'auto')."
        )
    raise _checks.MusicRequestError(
        f"{_BACKEND_NAME}: torch_dtype={dtype!r} is not supported; this runtime takes auto, float32, or float16 "
        "(CUDA only)."
    )


def _is_finite_audio(torch: Any, audio: Any) -> bool:
    try:
        if hasattr(audio, "detach"):
            return bool(torch.isfinite(audio.detach()).all().item())
    except Exception:
        return False
    try:
        import numpy as np  # type: ignore

        return bool(np.isfinite(np.asarray(audio)).all())
    except Exception:
        return False


def _first_audio(audio: Any) -> Any:
    if hasattr(audio, "detach"):
        ndim = int(getattr(audio, "ndim", 0) or 0)
        if ndim >= 3:
            return audio[0]
        return audio
    if isinstance(audio, (list, tuple)) and audio:
        return audio[0]
    return audio


def _align_sample_size(model_config: Dict[str, Any], target_samples: int) -> int:
    model_block = dict(model_config.get("model") or {})
    pretransform = dict(model_block.get("pretransform") or {})
    pre_cfg = dict(pretransform.get("config") or {})
    ratio = int(pre_cfg.get("downsampling_ratio") or 1)
    if ratio > 1:
        target_samples = ((int(target_samples) + ratio - 1) // ratio) * ratio
        encoder_cfg = dict(dict(pre_cfg.get("encoder") or {}).get("config") or {})
        strides = encoder_cfg.get("strides") or [1]
        try:
            stride = int(strides[0])
        except Exception:
            stride = 1
        chunk_size = int(encoder_cfg.get("chunk_size") or 32)
        latent_align = max(1, chunk_size // max(1, stride))
        align = max(1, ratio * latent_align)
        target_samples = ((int(target_samples) + align - 1) // align) * align
    sample_size = int(model_config.get("sample_size") or target_samples)
    return min(int(target_samples), sample_size)


def _load_state_dict_strict(model: Any, state_dict: Dict[str, Any], *, source: str = "model.safetensors", show: int = 10) -> None:
    """Load every checkpoint tensor into the module, by exact name and shape, or raise.

    Missing, unexpected and shape-mismatched tensors are listed (first `show` of each, with
    counts). Only names listed in `_NOT_LOADED_FROM_CHECKPOINT` may be left out, by design.
    """

    model_state = model.state_dict()
    skipped = set(_NOT_LOADED_FROM_CHECKPOINT)
    expected = {k: tuple(v.shape) for k, v in model_state.items() if k not in skipped}
    given = {k: tuple(v.shape) for k, v in state_dict.items() if k not in skipped}
    missing = sorted(set(expected) - set(given))
    unexpected = sorted(set(given) - set(expected))
    mismatched = sorted(k for k in set(expected) & set(given) if expected[k] != given[k])
    if missing or unexpected or mismatched:
        def _part(label: str, keys: Any, fmt: Any) -> str:
            if not keys:
                return ""
            shown = ", ".join(fmt(k) for k in keys[:show])
            more = f", ... ({len(keys) - show} more)" if len(keys) > show else ""
            return f" {len(keys)} {label}: {shown}{more}."

        raise _checks.AbstractMusicError(
            f"{_BACKEND_NAME}: {source} does not match the model built from model_config.json; nothing was loaded."
            + _part("missing from the checkpoint", missing, str)
            + _part("unexpected in the checkpoint", unexpected, str)
            + _part("with a different shape", mismatched, lambda k: f"{k} (model {expected[k]}, checkpoint {given[k]})")
        )
    model.load_state_dict({k: v for k, v in state_dict.items() if k not in skipped}, strict=not skipped)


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


def _t5gemma_cached(model_id: str) -> bool:
    """Whether the T5Gemma encoder folder of `model_id` is in the Hugging Face cache (its config)."""

    try:
        from huggingface_hub import try_to_load_from_cache  # type: ignore

        found = try_to_load_from_cache(model_id, f"{T5GEMMA_SUBFOLDER}/config.json")
    except Exception:
        return False
    return isinstance(found, str)


def _normalize_config_for_selected_repo(model_config: Dict[str, Any], model_id: str, *, local_files_only: bool = False) -> Dict[str, Any]:
    data = json.loads(json.dumps(model_config))
    conditioning = data.get("model", {}).get("conditioning", {})
    for item in conditioning.get("configs", []):
        if item.get("type") == "t5gemma":
            cfg = item.setdefault("config", {})
            cfg["repo_id"] = model_id
            cfg.setdefault("subfolder", T5GEMMA_SUBFOLDER)
            if local_files_only:
                cfg["local_files_only"] = True
    return data


@dataclass(frozen=True)
class StableAudio3BackendConfig:
    model_id: str = MODEL_ID_SMALL_MUSIC
    device: str = "auto"
    torch_dtype: str = "auto"
    # None = the checkpoint's own default length (`default_duration_s` above:
    # 5 s for small-sfx, 30 s for the music checkpoints).
    duration_s: Optional[float] = None
    # Model cards (small-music, small-sfx): 8 steps, cfg_scale 1.0, pingpong.
    # The checkpoints are adversarially post-trained: cfg 1.0 means no
    # unconditional pass, so a negative prompt has no effect and is refused.
    num_inference_steps: int = 8
    guidance_scale: float = 1.0
    sampler_type: str = "pingpong"
    duration_padding_sec: float = 6.0
    apg_scale: float = 1.0
    chunked_decode: Optional[bool] = True
    # One CPU float32 retry after a RuntimeError on MPS, only with device='auto' (off by default).
    auto_retry_cpu_on_mps_error: bool = False
    # torch.compile in the vendored runtime (formerly the ENABLE_TORCH_COMPILE variable); off by default.
    torch_compile: bool = False
    # Hugging Face credential for the gated repositories; None = HF_TOKEN / HUGGINGFACE_HUB_TOKEN.
    hf_token: Optional[str] = field(default=None, repr=False)
    # True: read the Hugging Face cache only and raise ModelWeightsMissingError when the weights
    # are not there (the AbstractCore plugin always sets it); False: fetch missing files (the CLI).
    local_files_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", _canonical_model_id(self.model_id))
        _checks.check_cpu_retry_switch(self.device, self.auto_retry_cpu_on_mps_error, backend=_BACKEND_NAME)


class _StableAudio3Runtime:
    def __init__(self, config: StableAudio3BackendConfig) -> None:
        self.config = config
        self.model = None
        self.dtype_name: Optional[str] = None
        self.model_config: Dict[str, Any] = {}
        self.device: str = "cpu"
        self.model_half = False

    def load(self) -> None:
        if self.model is not None:
            return

        if self.config.local_files_only:
            # Cache only (the AbstractCore plugin): refused before any runtime is imported and any
            # Hugging Face function is asked when the checkpoint or its text encoder folder is absent.
            from ..availability import is_model_cached, snapshot_matches_patterns

            model_id = str(self.config.model_id)
            # Complete means every file its declared download states (DOWNLOAD_ALLOW_PATTERNS).
            if not is_model_cached(model_id, snapshot_check=lambda snap: snapshot_matches_patterns(snap, DOWNLOAD_ALLOW_PATTERNS)):
                raise weights_missing_error("stable-audio-3", "Stable Audio 3", model_id)

        _apply_runtime_flags(self.config)
        torch = _lazy_import_torch()
        hf_hub_download = _lazy_import_huggingface_hub()
        load_file = _lazy_import_safetensors()
        from abstractmusic.vendor.stable_audio3_min.factory import create_diffusion_cond_from_config

        device = _resolve_device(torch, self.config.device)
        # Refused before any file is read or downloaded when the dtype cannot run on the device.
        model_half = _resolve_model_half(self.config.torch_dtype, device=device)

        token = _hf_token(self.config.hf_token)
        model_id = str(self.config.model_id)
        local_only = bool(self.config.local_files_only)
        if local_only:
            try:
                config_path = Path(hf_hub_download(repo_id=model_id, filename=CONFIG_FILE, token=token, local_files_only=True))
                ckpt_path = Path(hf_hub_download(repo_id=model_id, filename=WEIGHTS_FILE, token=token, local_files_only=True))
            except FileNotFoundError as e:  # huggingface_hub's LocalEntryNotFoundError: a file is not cached
                raise weights_missing_error("stable-audio-3", "Stable Audio 3", model_id, cause=e) from e
        else:
            config_path = Path(hf_hub_download(repo_id=model_id, filename=CONFIG_FILE, token=token))
            ckpt_path = Path(hf_hub_download(repo_id=model_id, filename=WEIGHTS_FILE, token=token))
        model_config = _normalize_config_for_selected_repo(
            json.loads(config_path.read_text()), model_id, local_files_only=local_only
        )

        run_before_load(self)  # files, device and dtype checked: release a previously resident checkpoint now
        try:
            model = create_diffusion_cond_from_config(model_config, hf_token=token)
        except OSError as e:  # transformers: the T5Gemma encoder folder is not in the cache
            if not local_only or _t5gemma_cached(model_id):
                raise
            raise weights_missing_error(
                "stable-audio-3", "Stable Audio 3", model_id, cause=e,
                missing=f"The T5Gemma text encoder ({T5GEMMA_SUBFOLDER}/) of {model_id}",
            ) from e
        state = load_file(str(ckpt_path))
        _load_state_dict_strict(model, state, source=f"{model_id} model.safetensors")
        model.to(device).eval().requires_grad_(False)
        if model_half:
            model.to(torch.float16)

        self.model = model
        self.model_config = model_config
        self.device = str(device)
        self.model_half = bool(model_half)
        self.dtype_name = "float16" if model_half else "float32"

    def unload(self) -> None:
        """Best-effort: release the loaded model and allocator caches."""
        self.model = None
        self.model_config = {}
        self.device = "cpu"
        self.model_half = False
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
        if self.model is not None:
            try:
                sr = int(getattr(self.model, "sample_rate"))
                if sr > 0:
                    return sr
            except Exception:
                pass
        return int(_MODEL_INFO[str(self.config.model_id)]["sample_rate_hz"])

    def generate(
        self,
        *,
        prompt: str,
        duration_s: float,
        steps: int,
        cfg_scale: float,
        seed: Optional[int],
        sampler_type: str,
        duration_padding_sec: float,
        apg_scale: float,
        chunked_decode: Optional[bool],
    ) -> Any:
        self.load()
        assert self.model is not None
        _apply_runtime_flags(self.config)
        self.last_text_lengths = {"prompt": _prompt_length(self.model, prompt, backend=_BACKEND_NAME, encoder="T5Gemma")}

        torch = _lazy_import_torch()
        from abstractmusic.vendor.stable_audio3_min.inference.sampling import sample_diffusion

        device = self.device
        sample_rate = self._sample_rate()
        target_samples = int((float(duration_s) + float(duration_padding_sec)) * float(sample_rate))
        audio_sample_size = _align_sample_size(self.model_config, target_samples)
        pretransform = getattr(self.model, "pretransform", None)
        latent_sample_size = int(audio_sample_size)
        if pretransform is not None:
            latent_sample_size = latent_sample_size // int(getattr(pretransform, "downsampling_ratio", 1) or 1)

        if seed is None:
            raise ValueError("internal: the backend resolves the seed before calling the runtime")
        seed_value = int(seed)
        torch.manual_seed(seed_value)
        if str(device) == "cuda":
            torch.cuda.manual_seed_all(seed_value)

        noise = torch.randn([1, int(getattr(self.model, "io_channels")), latent_sample_size], device=device)
        conditioning = [{"prompt": prompt, "seconds_total": float(duration_s)}]
        conditioning_tensors = self.model.conditioner(conditioning, device)

        mask = torch.zeros((1, 1, latent_sample_size), device=device)
        inpaint_input = torch.zeros((1, int(getattr(self.model, "io_channels")), latent_sample_size), device=device)
        conditioning_tensors["inpaint_mask"] = [mask]
        conditioning_tensors["inpaint_masked_input"] = [inpaint_input]
        conditioning_inputs = self.model.get_conditioning_inputs(conditioning_tensors)

        model_dtype = next(self.model.model.parameters()).dtype
        noise = noise.type(model_dtype)
        conditioning_inputs = {
            key: value.type(model_dtype) if value is not None and hasattr(value, "type") else value
            for key, value in conditioning_inputs.items()
        }

        result = sample_diffusion(
            model=self.model.model,
            noise=noise,
            cond_inputs=conditioning_inputs,
            diffusion_objective=str(getattr(self.model, "diffusion_objective")),
            steps=int(steps),
            cfg_scale=float(cfg_scale),
            conditioning=conditioning,
            sample_rate=sample_rate,
            pretransform=pretransform,
            mask_padding_attention=bool(getattr(self.model, "mask_padding_attention", False)),
            use_effective_length_for_schedule=bool(getattr(self.model, "use_effective_length_for_schedule", False)),
            headroom_seconds=float(duration_padding_sec),
            dist_shift=getattr(self.model, "sampling_dist_shift", None),
            sampler_type=str(sampler_type or "pingpong"),
            batch_cfg=True,
            rescale_cfg=True,
            apg_scale=float(apg_scale),
            chunked_decode=chunked_decode,
            disable_tqdm=True,
        )
        result = result.to(torch.float32).clamp(-1, 1)
        max_length = _checks.required_samples(duration_s, sample_rate)
        produced = int(result.shape[-1])
        if produced < max_length:
            raise _checks.AbstractMusicError(
                f"{_BACKEND_NAME} produced {produced} samples for a {float(duration_s):g} s request "
                f"({max_length} samples at {sample_rate} Hz); nothing was padded."
            )
        return result[:, :, :max_length]


class StableAudio3Backend:
    """Local text-to-music backend powered by an AbstractMusic-owned SA3 runtime."""

    backend_id = "abstractmusic:stable-audio-3"

    def __init__(self, *, config: Optional[StableAudio3BackendConfig] = None) -> None:
        self._config = config or StableAudio3BackendConfig()
        self._runtime = _StableAudio3Runtime(self._config)
        self._device_fallback: Optional[Dict[str, Any]] = None

    def get_capabilities(self) -> MusicBackendCapabilities:
        info = _MODEL_INFO[str(self._config.model_id)]
        return _checks.flat_capabilities(
            _registry_block(str(self._config.model_id)),
            model_id=str(self._config.model_id),
            unknown_model=dict(
                supported_tasks=("text_to_music", "text_to_audio"),
                output_formats=("wav",),
                supports_lyrics=False,
                supports_negative_prompt=False,
                supports_guidance_scale=True,
                supports_reference_audio=False,
                supports_video=False,
                max_duration_s=float(info["max_duration_s"]),
                sample_rates_hz=(int(info["sample_rate_hz"]),),
            ),
            official_8bit_available=False,
            preferred_precision="package-owned runtime; float32 on CPU/MPS, float16 only on CUDA",
        )

    def list_provider_models(self, *, task: Optional[str] = None) -> Sequence[ProviderModelInfo]:
        if task is not None and task not in {"text_to_music", "text_to_audio"}:
            return ()
        return tuple(
            ProviderModelInfo(
                id=model_id,
                object="model",
                owned_by="stabilityai",
                capabilities=("text_to_music", "text_to_audio"),
                raw={"backend": self.backend_id, "license": _checks.flat_capabilities(
                    _registry_block(model_id), model_id=model_id, unknown_model={}).license, **info},
            )
            for model_id, info in _MODEL_INFO.items()
        )

    def preload(self) -> None:
        self._runtime.load()

    def set_before_load(self, callback: Any) -> None:
        """Called once just before this backend starts loading weights (see `run_before_load`)."""
        self._runtime._before_load = callback

    def loaded_state(self) -> Optional[Dict[str, Any]]:
        """The checkpoint this backend holds in memory now (None: nothing loaded)."""
        runtime = self._runtime
        if getattr(runtime, "model", None) is None:
            return None
        return {"model": str(self._config.model_id), "device": getattr(runtime, "device", None),
                "size_bytes": module_weights_bytes(runtime.model)}

    def unload(self) -> None:
        self._runtime.unload()
        if self._device_fallback is not None:
            self._runtime = _StableAudio3Runtime(self._config)
            self._device_fallback = None

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        name = _BACKEND_NAME
        if request.lyrics:
            raise ValueError("Stable Audio 3 backend does not support lyrics.")
        if request.negative_prompt:
            raise ValueError("Stable Audio 3 backend does not support negative_prompt yet.")
        fmt, format_source = _checks.resolve_format(request.format, ("wav",), backend=name, default="wav")
        for field, value in (("vocal_language", request.vocal_language), ("composition_plan", request.composition_plan)):
            if value is not None and (not isinstance(value, str) or value.strip()):
                raise _checks.MusicRequestError(f"{name} takes no {field}: it would be ignored. Remove it.")
        extra = _checks.refuse_unknown_extra(request.extra, _ACCEPTED_EXTRA, backend=name, neutral=_NEUTRAL_EXTRA)
        _checks.refuse_unsupported_fields(request, (), backend=name)
        seed, seed_source = _checks.resolve_seed(request.seed, backend=name)
        _checks.check_sample_rate(
            request.sample_rate, int(_MODEL_INFO[str(self._config.model_id)]["sample_rate_hz"]), backend=name
        )

        duration_s = float(
            request.duration_s
            if request.duration_s is not None
            else self._config.duration_s
            if self._config.duration_s is not None
            else _MODEL_INFO[str(self._config.model_id)]["default_duration_s"]
        )
        if duration_s <= 0:
            raise ValueError("duration_s must be positive")
        max_duration_s = float(_MODEL_INFO[str(self._config.model_id)]["max_duration_s"])
        if duration_s > max_duration_s:
            raise ValueError(f"Stable Audio 3 model supports up to {max_duration_s:g} seconds")

        steps = int(request.num_inference_steps if request.num_inference_steps is not None else self._config.num_inference_steps)
        cfg_scale = float(request.guidance_scale if request.guidance_scale is not None else self._config.guidance_scale)
        sampler_type = str(extra.get("sampler_type", self._config.sampler_type) or self._config.sampler_type)
        duration_padding_sec = _checks.parse_float(
            extra.get("duration_padding_sec", self._config.duration_padding_sec), field="duration_padding_sec", backend=name
        )
        apg_scale = _checks.parse_float(extra.get("apg_scale", self._config.apg_scale), field="apg_scale", backend=name)
        chunked_decode = extra.get("chunked_decode", self._config.chunked_decode)
        if chunked_decode is not None:
            chunked_decode = _checks.parse_bool(chunked_decode, field="chunked_decode", backend=name)

        settings = dict(
            prompt=str(request.prompt or ""),
            duration_s=duration_s,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            sampler_type=sampler_type,
            duration_padding_sec=float(duration_padding_sec),
            apg_scale=float(apg_scale),
            chunked_decode=chunked_decode,
        )
        configured_device = self._config.device
        try:
            audio = self._runtime.generate(**settings)
        except RuntimeError as e:
            if isinstance(e, _checks.AbstractMusicError):
                raise
            failed_device = str(getattr(self._runtime, "device", ""))
            if failed_device.lower() != "mps":
                raise
            if not _checks.cpu_retry_allowed(configured_device, failed_device, self._config.auto_retry_cpu_on_mps_error):
                raise _checks.device_failure(name, failed_device, configured_device, e) from e
            print(
                "WARNING #FALLBACK (opted in) : Stable Audio 3 internal runtime failed on Apple MPS; "
                f"retrying on CPU float32. Original error: {e}",
                file=sys.stderr,
            )
            self._runtime = _StableAudio3Runtime(
                replace(self._config, device="cpu", torch_dtype="float32", auto_retry_cpu_on_mps_error=False)
            )
            self._device_fallback = {"from": failed_device, "reason": f"{type(e).__name__}: {e}"}
            audio = self._runtime.generate(**settings)

        torch = _lazy_import_torch()
        if not _is_finite_audio(torch, audio):
            raise RuntimeError("Stable Audio 3 internal runtime produced non-finite audio.")

        sample_rate = int(self._runtime._sample_rate())
        _checks.check_sample_rate(request.sample_rate, sample_rate, backend=name)
        wav_bytes = _encode_wav_bytes(_first_audio(audio), sample_rate=sample_rate)
        wav_bytes, duration_report = _checks.fit_wav_to_duration(wav_bytes, duration_s=duration_s, backend=name)
        model_half = bool(getattr(self._runtime, "model_half", False))
        metadata: Dict[str, Any] = {
            "backend": self.backend_id,
            "model_id": str(self._config.model_id),
            "device": str(getattr(self._runtime, "device", "cpu")),
            "device_requested": str(configured_device or "auto"),
            "model_half": model_half,
            "dtype": getattr(self._runtime, "dtype_name", None) or ("float16" if model_half else "float32"),
            "dtype_requested": str(self._config.torch_dtype or "auto"),
            "duration_s": float(duration_s),
            "duration_enforcement": duration_report,
            "sampling_rate": int(sample_rate),
            "num_inference_steps": int(steps),
            "num_inference_steps_source": "request" if request.num_inference_steps is not None else "config",
            "guidance_scale": float(cfg_scale),
            "guidance_scale_source": "request" if request.guidance_scale is not None else "config",
            "sampler_type": sampler_type,
            "duration_padding_sec": float(duration_padding_sec),
            "apg_scale": float(apg_scale),
            "chunked_decode": chunked_decode,
            "runtime": "abstractmusic.vendor.stable_audio3_min",
            "format": fmt,
            "format_source": format_source,
            "seed": int(seed),
            "seed_source": seed_source,
            "text_lengths": getattr(self._runtime, "last_text_lengths", None)
            or {"prompt": {"checked": False, "reason": "the runtime reported no prompt length"}},
        }
        if self._device_fallback is not None:
            metadata["device_fallback_from"] = self._device_fallback["from"]
            metadata["device_fallback_reason"] = self._device_fallback["reason"]
        return GeneratedAsset(data=bytes(wav_bytes), mime_type="audio/wav", metadata=metadata)
