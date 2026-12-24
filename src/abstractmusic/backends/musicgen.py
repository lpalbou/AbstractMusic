"""
MusicGen backend adapter.

This backend uses the Hugging Face Transformers MusicGen implementation
directly. It is intentionally separate from the generic Diffusers backend
because MusicGen is not a Diffusers pipeline.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

from ..errors import OptionalDependencyMissingError
from ..huggingface import require_hf_repo_id
from .base_backend import registry_block as _registry_block
from . import _request_checks as _checks
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities, ProviderModelInfo
from .diffusers_audio import _encode_wav_bytes, _resolve_device, resolve_dtype_name

_BACKEND_NAME = "MusicGen (abstractmusic:musicgen)"
#: The longest request this backend accepts (the Transformers MusicGen limit: 30 s, 1503 tokens).
_MAX_DURATION_S = 30.0
#: Request `extra` keys this backend uses (anything else set by the caller is refused).
_ACCEPTED_EXTRA = frozenset({"token_rate_hz", "max_new_tokens", "do_sample", "temperature", "top_k", "top_p"})
#: Keys the CLI forwards to every engine with a value meaning "no choice".
_NEUTRAL_EXTRA = {"composition_mode": ("auto",)}


def _lazy_import_torch():
    try:
        import torch  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): torch. "
            "Install via: pip install 'abstractmusic[musicgen]'"
        ) from e
    return torch


def _lazy_import_transformers():
    try:
        from transformers import AutoProcessor, MusicgenForConditionalGeneration  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Optional dependency missing (or failed to import): transformers with MusicGen support. "
            "Install via: pip install 'abstractmusic[musicgen]'"
        ) from e
    return AutoProcessor, MusicgenForConditionalGeneration


def _move_inputs_to_device(inputs: Any, device: str) -> Any:
    to_fn = getattr(inputs, "to", None)
    if callable(to_fn):
        try:
            return to_fn(device)
        except Exception:
            pass
    if isinstance(inputs, dict):
        out: Dict[str, Any] = {}
        for key, value in inputs.items():
            value_to = getattr(value, "to", None)
            out[key] = value_to(device) if callable(value_to) else value
        return out
    return inputs


def _first_audio(audio_values: Any) -> Any:
    if hasattr(audio_values, "detach"):
        ndim = int(getattr(audio_values, "ndim", 0) or 0)
        if ndim >= 3:
            return audio_values[0]
        if ndim == 2:
            # MusicGen commonly returns (batch, samples) for mono.
            return audio_values[0]
        return audio_values
    try:
        return audio_values[0]
    except Exception:
        return audio_values


@dataclass(frozen=True)
class MusicGenBackendConfig:
    model_id: str = "facebook/musicgen-small"
    device: str = "auto"
    torch_dtype: str = "auto"
    duration_s: float = 10.0
    token_rate_hz: int = 50
    do_sample: bool = True
    guidance_scale: Optional[float] = 3.0
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", require_hf_repo_id(self.model_id, field_name="model_id"))


class MusicGenBackend:
    """Local text-to-music backend powered by Transformers MusicGen."""

    backend_id = "abstractmusic:musicgen"

    def __init__(self, *, config: Optional[MusicGenBackendConfig] = None) -> None:
        self._config = config or MusicGenBackendConfig()
        self._processor = None
        self._model = None
        self._device: Optional[str] = None
        self._dtype_name: Optional[str] = None

    def get_capabilities(self) -> MusicBackendCapabilities:
        return _checks.flat_capabilities(
            _registry_block(str(self._config.model_id)),
            model_id=str(self._config.model_id),
            unknown_model=dict(
                supported_tasks=("text_to_music",),
                output_formats=("wav",),
                supports_lyrics=False,
                supports_negative_prompt=False,
                supports_guidance_scale=True,
                supports_reference_audio=False,
                supports_video=False,
                max_duration_s=_MAX_DURATION_S,
            ),
            official_8bit_available=False,
            preferred_precision="official Transformers weights; no official 8-bit artifact reviewed",
        )

    def list_provider_models(self, *, task: Optional[str] = None) -> Sequence[ProviderModelInfo]:
        if task is not None and task != "text_to_music":
            return ()
        return (
            ProviderModelInfo(
                id=str(self._config.model_id),
                object="model",
                owned_by="facebook",
                capabilities=("text_to_music",),
                raw={"license": self.get_capabilities().license, "backend": self.backend_id},
            ),
        )

    def preload(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        torch = _lazy_import_torch()
        AutoProcessor, MusicgenForConditionalGeneration = _lazy_import_transformers()

        device = _resolve_device(torch, self._config.device)
        dtype_name = resolve_dtype_name(self._config.torch_dtype, device=device, backend=_BACKEND_NAME)
        dtype = getattr(torch, dtype_name)

        processor = AutoProcessor.from_pretrained(str(self._config.model_id))
        model = MusicgenForConditionalGeneration.from_pretrained(str(self._config.model_id), torch_dtype=dtype)
        to_fn = getattr(model, "to", None)
        if callable(to_fn):
            model = to_fn(device)

        eval_fn = getattr(model, "eval", None)
        if callable(eval_fn):
            eval_fn()

        self._processor = processor
        self._model = model
        self._device = device
        self._dtype_name = dtype_name

    def unload(self) -> None:
        """Best-effort: release MusicGen weights and allocator caches."""
        self._processor = None
        self._model = None
        self._device = None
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

    def _stated_sample_rate(self) -> Optional[int]:
        model = self._model
        try:
            audio_encoder = getattr(getattr(model, "config", None), "audio_encoder", None)
            sr = getattr(audio_encoder, "sampling_rate", None)
            if isinstance(sr, int) and sr > 0:
                return int(sr)
        except Exception:
            pass
        return None

    def _sample_rate(self) -> int:
        return self._stated_sample_rate() or 32000

    def _num_codebooks(self) -> int:
        """The loaded model's codebook count (config.decoder.num_codebooks, else the decoder's own
        attribute). Never assumed: it sets how many tokens a length needs."""

        for owner in (getattr(getattr(self._model, "config", None), "decoder", None), getattr(self._model, "decoder", None)):
            value = getattr(owner, "num_codebooks", None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return int(value)
        raise _checks.AbstractMusicError(
            f"{_BACKEND_NAME}: the loaded model ({self._config.model_id}) states no codebook count "
            "(config.decoder.num_codebooks); the token count for the requested length cannot be computed."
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
        if request.num_inference_steps is not None:
            raise _checks.MusicRequestError(
                f"{name} is autoregressive and has no num_inference_steps; omit it (the length sets the token count)."
            )
        extra = _checks.refuse_unknown_extra(request.extra, _ACCEPTED_EXTRA, backend=name, neutral=_NEUTRAL_EXTRA)
        _checks.refuse_unsupported_fields(request, ("instrumental",), backend=name)
        # MusicGen has no vocals: an instrumental request is what it always makes.
        instrumental = _checks.parse_bool(request.instrumental, field="instrumental", backend=name)
        if instrumental is False:
            raise _checks.MusicRequestError(f"{name} makes instrumental music only; instrumental=False cannot be honoured.")
        seed, seed_source = _checks.resolve_seed(request.seed, backend=name)

        prompt = str(request.prompt or "")
        duration_s = float(request.duration_s if request.duration_s is not None else self._config.duration_s)
        if duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if duration_s > _MAX_DURATION_S:
            raise ValueError(f"MusicGen small backend currently caps duration_s at {_MAX_DURATION_S:g} seconds")

        self.preload()
        assert self._processor is not None
        assert self._model is not None
        _checks.check_sample_rate(request.sample_rate, self._stated_sample_rate(), backend=name)

        torch = _lazy_import_torch()
        # The processor does not truncate; the T5 text encoder's tokenizer states model_max_length
        # (512 for the MusicGen checkpoints): a longer prompt is refused, not sent.
        tokenizer = getattr(self._processor, "tokenizer", None)
        limit = getattr(tokenizer, "model_max_length", None)
        if tokenizer is not None and isinstance(limit, int) and 0 < limit < 1_000_000:
            text_lengths = {"prompt": _checks.refuse_over_long(
                prompt, tokenizer, limit, field="prompt", backend=name,
                where=f"the text encoder tokenizer's model_max_length {limit}",
            )}
        else:
            text_lengths = {"prompt": {"checked": False, "reason": "the processor exposes no tokenizer with a model_max_length"}}
        inputs = self._processor(text=[prompt], padding=True, return_tensors="pt")
        device = str(self._device or "cpu")
        inputs = _move_inputs_to_device(inputs, device)

        torch.manual_seed(int(seed))
        if device == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        token_rate = _checks.parse_int(
            extra.get("token_rate_hz", self._config.token_rate_hz or 50), field="token_rate_hz", backend=name, minimum=1
        )
        if "max_new_tokens" in extra:
            max_new_tokens = _checks.parse_int(extra["max_new_tokens"], field="max_new_tokens", backend=name, minimum=1)
        else:
            # The delay pattern costs (num_codebooks - 1) frames: ask for enough tokens that the
            # decoded audio is at least the requested length, then cut it to that length. Transformers
            # docs: "cannot generate more than 30 seconds of audio (1503 tokens)" = 1500 + (4 - 1).
            max_new_tokens = -(-(int(round(duration_s * 1000)) * int(token_rate)) // 1000) + self._num_codebooks() - 1

        guidance_scale = (
            float(request.guidance_scale)
            if request.guidance_scale is not None
            else (float(self._config.guidance_scale) if self._config.guidance_scale is not None else None)
        )

        generate_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(_checks.parse_bool(extra.get("do_sample", self._config.do_sample), field="do_sample", backend=name)),
        }
        if guidance_scale is not None:
            generate_kwargs["guidance_scale"] = float(guidance_scale)
        temperature = _checks.parse_float(extra.get("temperature", self._config.temperature), field="temperature", backend=name)
        if temperature is not None:
            generate_kwargs["temperature"] = float(temperature)
        top_k = _checks.parse_int(extra.get("top_k", self._config.top_k), field="top_k", backend=name)
        if top_k is not None:
            generate_kwargs["top_k"] = int(top_k)
        top_p = _checks.parse_float(extra.get("top_p", self._config.top_p), field="top_p", backend=name)
        if top_p is not None:
            generate_kwargs["top_p"] = float(top_p)

        with torch.no_grad():
            audio_values = self._model.generate(**inputs, **generate_kwargs)

        sample_rate = self._sample_rate()
        wav_bytes = _encode_wav_bytes(_first_audio(audio_values), sample_rate=sample_rate)
        wav_bytes, duration_report = _checks.fit_wav_to_duration(wav_bytes, duration_s=duration_s, backend=name)
        metadata: Dict[str, Any] = {
            "backend": self.backend_id,
            "model_id": str(self._config.model_id),
            "device": device,
            "format": fmt,
            "format_source": format_source,
            "dtype": self._dtype_name,
            "dtype_requested": str(self._config.torch_dtype or "auto"),
            "duration_s": float(duration_s),
            "duration_enforcement": duration_report,
            "sampling_rate": int(sample_rate),
            "sampling_rate_source": "model_config" if self._stated_sample_rate() else "assumed_32000",
            "max_new_tokens": int(max_new_tokens),
            "guidance_scale": guidance_scale,
            # None: not sent; the checkpoint's generation_config then decides (not read here).
            "guidance_scale_source": "request" if request.guidance_scale is not None
            else ("config" if guidance_scale is not None else "not_sent"),
            "seed": int(seed),
            "seed_source": seed_source,
            "text_lengths": text_lengths,
        }
        return GeneratedAsset(data=bytes(wav_bytes), mime_type="audio/wav", metadata=metadata)
