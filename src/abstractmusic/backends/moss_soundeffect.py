"""
MOSS-SoundEffect v2.0 backend (`OpenMOSS-Team/MOSS-SoundEffect-v2.0`, Apache-2.0) on the
package-owned runtime.

A description -> a sound effect, 48 kHz mono, 0.1 to 30 s, through
`abstractmusic.runtimes.moss_soundeffect` (PyTorch on CUDA, Apple MPS or CPU; numpy,
safetensors, tokenizers) over the published weights. No upstream inference code, no
diffusers, no transformers.

Constructing the backend, `get_capabilities()` and `list_provider_models()` import no model
runtime and read no weights. The runtime is built on first use (`preload()` or
`generate_audio()`); the request is checked (fields, text length) before anything loads.
"""

from __future__ import annotations

import gc
import io
import math
import os
import re
import secrets
import threading
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..errors import AbstractMusicError, ModelWeightsMissingError, explicit_download_ways
from ..prompt_planner import MusicRequestError
from ..runtimes.moss_soundeffect import contract
from ..runtimes.moss_soundeffect.contract import MossSoundEffectSettings
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities, ProviderModelInfo
from .base_backend import registry_block as _registry_block
from .base_backend import run_before_load

MODEL_ID = contract.MODEL_ID
BACKEND_ID = "abstractmusic:moss-soundeffect"
BACKEND_KIND = "moss-soundeffect"

LICENSE_NAME = "Apache-2.0"
LICENSE_URL = "https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/blob/main/README.md"
COMMERCIAL_ALLOWED = True

SAMPLE_RATE_HZ = contract.SAMPLE_RATE_HZ
MIN_DURATION_S = contract.MIN_DURATION_S
MAX_DURATION_S = contract.MAX_DURATION_S
#: What an explicit download fetches (the transformer, the VAE, Qwen3-1.7B and its tokenizer), in GB.
DOWNLOAD_GB = round(contract.DOWNLOAD_BYTES / 1e9, 2)
DOWNLOAD_ALLOW_PATTERNS = tuple(contract.ALLOW_PATTERNS)

RUNTIMES = ("auto", "torch")
DEVICES = ("auto", "cuda", "mps", "cpu")
_DTYPES = {"auto": "auto", "bf16": "bfloat16", "bfloat16": "bfloat16", "fp32": "float32", "float32": "float32", "float": "float32"}
_FLOAT16_NAMES = frozenset({"float16", "fp16", "half"})

#: One load/unload/generation at a time in this process (the runtime keeps per-call state).
_PROCESS_LOCK = threading.RLock()

_OUT_OF_MEMORY = re.compile(r"out of memory|OOM|insufficient memory|cannot allocate|failed to allocate|MPS backend out of memory", re.IGNORECASE)

_INSTALL_HINT = "Install via: pip install 'abstractmusic[moss-soundeffect]' (torch, numpy, safetensors, tokenizers, huggingface_hub)."

#: `extra` keys this backend reads (per-request settings); the typed request fields it uses are
#: `_SUPPORTED_FIELDS`, and any other typed field is refused by name.
_ACCEPTED_EXTRAS = frozenset({"seconds", "shift"})
_SUPPORTED_FIELDS = frozenset({"negative_prompt", "positive_styles"})


class MossSoundEffectRequestError(MusicRequestError):
    """A request this backend cannot honour as stated."""


class MossSoundEffectRuntimeError(AbstractMusicError):
    """The runtime failed (memory, numerics, device)."""


def _as_number(name: str, value: Any, kind: type) -> Any:
    if isinstance(value, bool):
        raise MossSoundEffectRequestError(f"{name} must be a number, got {value!r}.")
    if kind is int and isinstance(value, float) and not value.is_integer():
        raise MossSoundEffectRequestError(f"{name} must be a whole number, got {value!r}.")
    try:
        number = kind(value)
    except (TypeError, ValueError):
        raise MossSoundEffectRequestError(f"{name} must be a number, got {value!r}.") from None
    if kind is float and not math.isfinite(number):
        raise MossSoundEffectRequestError(f"{name} must be finite, got {value!r}.")
    return number


def _canonical_model_id(value: Any) -> str:
    """The one model this backend runs, or a local directory laid out like its repository.
    Any other Hugging Face id is refused: it would not be what runs."""

    text = str(value or "").strip()
    if not text:
        return MODEL_ID
    if text.lower() == MODEL_ID.lower():
        return MODEL_ID
    if os.path.isdir(os.path.expanduser(text)) or text.startswith((".", "/", "~")) or (len(text) > 1 and text[1] == ":"):
        return text
    raise ValueError(f"The moss-soundeffect backend runs {MODEL_ID} only (or a local directory laid out like it); got model_id={value!r}.")


def _hf_token() -> Optional[str]:
    # Credentials are the one thing the environment may configure.
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _load_tokenizer(snapshot: Any) -> Any:
    from ..runtimes.moss_soundeffect.weights import load_tokenizer

    return load_tokenizer(snapshot)


def _create_runtime(snapshot: Any, **kwargs: Any) -> Any:
    from ..runtimes.moss_soundeffect import create_runtime

    return create_runtime(snapshot, **kwargs)


def _wav_bytes(audio: Any, sample_rate: int) -> bytes:
    """(channels, samples) float32 in [-1, 1] -> 16-bit PCM WAV."""

    import numpy as np  # type: ignore

    x = np.clip(np.asarray(audio, dtype=np.float32).T, -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2", copy=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(int(pcm.shape[1]))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes(order="C"))
    return buf.getvalue()


@dataclass(frozen=True)
class MossSoundEffectBackendConfig:
    #: `OpenMOSS-Team/MOSS-SoundEffect-v2.0` (default) or a local directory laid out like it.
    #: Another Hugging Face id is refused.
    model_id: Optional[str] = None
    #: auto | torch (one runtime here).
    runtime: str = "auto"
    #: auto | cuda | cuda:N | mps | cpu
    device: str = "auto"
    #: auto (bfloat16 on CUDA/MPS, float32 on CPU) | bfloat16 | float32 for the transformers;
    #: the VAE decoder always runs float32. float16 is refused.
    dtype: str = "auto"
    #: Default length of a generated clip, in seconds (a request's `duration_s` overrides it).
    duration_s: float = contract.DEFAULT_DURATION_S
    #: True (default): read the Hugging Face cache only; weights are never fetched unasked.
    local_files_only: bool = True
    cache_dir: Optional[str] = None
    revision: Optional[str] = None
    #: Euler steps on the shifted schedule, 1 to 500 (`num_inference_steps` overrides per request).
    steps: int = contract.DEFAULT_STEPS
    #: Classifier-free guidance, 1 (none) to 20 (`guidance_scale` overrides per request).
    guidance_scale: float = contract.DEFAULT_GUIDANCE_SCALE
    #: Timestep shift of the flow-matching schedule, 1 to 20 (`shift` in `extra` overrides per request).
    shift: float = contract.DEFAULT_SHIFT
    #: Further opaque keyword options for the runtime constructor.
    runtime_options: Optional[Mapping[str, Any]] = None
    #: Build the runtime: `factory(snapshot, runtime=, device=, dtype=, **options)`.
    #: Default: `abstractmusic.runtimes.moss_soundeffect.create_runtime`. Tests inject their own.
    runtime_factory: Optional[Callable[..., Any]] = None
    #: progress(stage, done, total) for the encode/diffusion/vae stages.
    progress: Optional[Callable[[str, int, int], None]] = None
    #: Called with {"description", "settings"} right before the runtime generates.
    before_generate: Optional[Callable[[Dict[str, Any]], None]] = None

    def __post_init__(self) -> None:
        runtime = str(self.runtime or "auto").strip().lower()
        if runtime not in RUNTIMES:
            raise ValueError(f"runtime must be one of {', '.join(RUNTIMES)}; got {self.runtime!r}.")
        object.__setattr__(self, "runtime", runtime)
        device = str(self.device or "auto").strip().lower()
        if device == "mps:0":
            device = "mps"
        if device not in DEVICES and not re.fullmatch(r"cuda:\d+", device):
            raise ValueError(f"device must be one of {', '.join(DEVICES)} (or cuda:N); got {self.device!r}.")
        object.__setattr__(self, "device", device)
        dtype_name = str(self.dtype or "auto").strip().lower()
        if dtype_name in _FLOAT16_NAMES:
            raise ValueError("MOSS-SoundEffect refuses dtype float16 (the transformer overflows). Use auto, bfloat16 or float32.")
        dtype = _DTYPES.get(dtype_name)
        if dtype is None:
            raise ValueError(f"dtype must be one of auto, bfloat16, float32; got {self.dtype!r}.")
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "model_id", _canonical_model_id(self.model_id))
        try:
            MossSoundEffectSettings(
                duration_s=float(self.duration_s),
                steps=int(self.steps) if not isinstance(self.steps, bool) else self.steps,
                guidance_scale=float(self.guidance_scale),
                shift=float(self.shift),
            ).validate()
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid MOSS-SoundEffect setting: {e}") from e


class MossSoundEffectBackend:
    """Local MOSS-SoundEffect v2.0 backend (sound effects from a description, 48 kHz mono, Apache-2.0)."""

    backend_id = BACKEND_ID

    def __init__(self, *, config: Optional[MossSoundEffectBackendConfig] = None) -> None:
        self._config = config or MossSoundEffectBackendConfig()
        self._runtime: Any = None
        self._snapshot: Any = None
        self._tokenizer: Any = None
        self._tokenizer_unavailable = False
        self._lock = _PROCESS_LOCK

    # ----------------------------------------------------------------- discovery

    def get_capabilities(self) -> MusicBackendCapabilities:
        return MusicBackendCapabilities(
            supported_tasks=("text_to_audio",),
            output_formats=("wav",),
            supports_lyrics=False,
            supports_negative_prompt=True,
            supports_guidance_scale=True,
            supports_reference_audio=False,
            supports_video=False,
            max_duration_s=float(MAX_DURATION_S),
            sample_rates_hz=(int(SAMPLE_RATE_HZ),),
            model_id=MODEL_ID,
            license=LICENSE_NAME,
            commercial_allowed=COMMERCIAL_ALLOWED,
            official_8bit_available=False,
            preferred_precision=(
                f"bfloat16 transformers on CUDA/MPS (float32 on the CPU), float32 VAE; ~{DOWNLOAD_GB:g} GB download, "
                "~7 GB resident on an Apple GPU"
            ),
            model_capabilities=_registry_block(MODEL_ID),
        )

    def list_provider_models(self, *, task: Optional[str] = None) -> Sequence[ProviderModelInfo]:
        if task is not None and task != "text_to_audio":
            return ()
        return (
            ProviderModelInfo(
                id=MODEL_ID,
                object="model",
                owned_by="OpenMOSS",
                capabilities=("text_to_audio",),
                raw={
                    "backend": self.backend_id,
                    "license": LICENSE_NAME,
                    "license_url": LICENSE_URL,
                    "commercial_allowed": COMMERCIAL_ALLOWED,
                    "min_duration_s": float(MIN_DURATION_S),
                    "max_duration_s": float(MAX_DURATION_S),
                    "sample_rate_hz": int(SAMPLE_RATE_HZ),
                    "channels": int(contract.CHANNELS),
                    "supports_lyrics": False,
                    "supports_negative_prompt": True,
                    "languages": ["en", "zh"],
                    "download_gb": DOWNLOAD_GB,
                    "runtimes": {"torch": ["cuda", "mps", "cpu"]},
                },
            ),
        )

    # ------------------------------------------------------------------ lifecycle

    def _check_runtime_installed(self) -> None:
        if self._config.runtime_factory is not None:
            return
        from ..errors import OptionalDependencyMissingError
        from ..runtimes.moss_soundeffect import select_runtime

        try:
            select_runtime(self._config.runtime, self._config.device)
        except OptionalDependencyMissingError as e:
            raise OptionalDependencyMissingError(f"{e} {_INSTALL_HINT}") from e

    def _cache_location(self) -> str:
        if self._config.cache_dir:
            return str(Path(self._config.cache_dir).expanduser())
        from ..availability import hf_cache_root

        return str(hf_cache_root())

    def _resolve_snapshot(self) -> Any:
        """Locate the repository once per backend. Downloads only when the caller set
        `local_files_only=False` (CLI: an explicit --download)."""

        if self._snapshot is not None:
            return self._snapshot
        from ..runtimes.moss_soundeffect.weights import resolve_snapshot

        cfg = self._config
        model_dir = None if cfg.model_id == MODEL_ID else cfg.model_id
        try:
            self._snapshot = resolve_snapshot(
                local_files_only=bool(cfg.local_files_only),
                cache_dir=cfg.cache_dir,
                revision=cfg.revision,
                token=_hf_token(),
                model_dir=model_dir,
            )
        except FileNotFoundError as e:
            if cfg.local_files_only:
                hint = (
                    f"Downloading it is ~{DOWNLOAD_GB:g} GB into {self._cache_location()} (the transformer, the VAE, "
                    f"Qwen3-1.7B and its tokenizer from {MODEL_ID}) and happens only when asked: "
                    f"{explicit_download_ways(BACKEND_KIND, MODEL_ID)}."
                )
            else:
                hint = "Re-run with downloads allowed to fetch the remaining files."
            raise ModelWeightsMissingError(f"MOSS-SoundEffect weights are not complete on this machine: {e}. {hint}") from e
        return self._snapshot

    def _runtime_options(self) -> Dict[str, Any]:
        return dict(self._config.runtime_options or {})

    def _ensure_runtime(self) -> Any:
        if self._runtime is not None:
            return self._runtime
        cfg = self._config
        self._check_runtime_installed()
        snapshot = self._resolve_snapshot()
        factory = cfg.runtime_factory or _create_runtime
        options = self._runtime_options()
        if cfg.runtime_factory is None and self._tokenizer is not None:
            options.setdefault("tokenizer", self._tokenizer)  # already verified: not read twice
        with self._runtime_errors(starting=True):
            runtime = factory(snapshot, runtime=cfg.runtime, device=cfg.device, dtype=cfg.dtype, **options)
        run_before_load(self)
        self._runtime = runtime
        return self._runtime

    def set_before_load(self, callback: Any) -> None:
        """Called once just before this backend starts loading weights (see `run_before_load`)."""
        self._before_load = callback

    def loaded_state(self) -> Optional[Dict[str, Any]]:
        runtime = self._runtime
        if runtime is None or not bool(getattr(runtime, "is_loaded", False)):
            return None
        try:
            info = dict(runtime.describe() or {})
        except Exception:
            info = {}
        held = info.get("loaded_components")
        if not held:
            return None
        out: Dict[str, Any] = {"model": self._config.model_id, "runtime": info.get("runtime"), "components": list(held)}
        held_bytes = info.get("parameter_bytes")
        if isinstance(held_bytes, dict) and held_bytes:
            out["size_bytes"] = int(sum(int(v) for v in held_bytes.values()))
        return out

    def preload(self) -> None:
        with self._lock:
            runtime = self._ensure_runtime()
            if not bool(getattr(runtime, "is_loaded", False)):
                with self._runtime_errors():
                    runtime.load()

    def unload(self) -> None:
        with self._lock:
            runtime = self._runtime
            if runtime is not None:
                try:
                    runtime.unload()
                finally:
                    self._runtime = None
                    gc.collect()

    def _runtime_errors(self, *, starting: bool = False):
        """Translate a runtime's failures into package errors the CLI reports cleanly."""

        cfg = self._config

        class _Translate:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, tb):
                if exc is None or isinstance(exc, AbstractMusicError):
                    return False
                if isinstance(exc, (contract.PromptTooLongError, contract.MossSoundEffectContractError, TypeError)):
                    raise MossSoundEffectRequestError(str(exc)) from exc
                if isinstance(exc, contract.NumericalError):
                    raise MossSoundEffectRuntimeError(f"{exc} (CLI: --dtype float32, or --device to change where it runs.)") from exc
                if isinstance(exc, FileNotFoundError):
                    raise ModelWeightsMissingError(
                        f"MOSS-SoundEffect weight files are missing or unreadable: {exc}. The download may be incomplete "
                        f"(~{DOWNLOAD_GB:g} GB into {Path(cfg.cache_dir).expanduser() if cfg.cache_dir else 'the Hugging Face cache'}); "
                        f"ask for it again, explicitly: {explicit_download_ways(BACKEND_KIND, MODEL_ID)}."
                    ) from exc
                if isinstance(exc, MemoryError) or (isinstance(exc, RuntimeError) and _OUT_OF_MEMORY.search(str(exc))):
                    raise MossSoundEffectRuntimeError(
                        f"MOSS-SoundEffect ran out of memory ({type(exc).__name__}: {str(exc)[:200]}). Next: close other "
                        "programs using the GPU; the networks take ~7 GB in bfloat16 before the per-clip activations "
                        "(every request renders a 30 s latent)."
                    ) from exc
                if starting and isinstance(exc, (RuntimeError, ValueError)):
                    raise MossSoundEffectRuntimeError(
                        f"Could not start the MOSS-SoundEffect runtime (device={cfg.device}, dtype={cfg.dtype}): {exc} "
                        "Next: --device auto, or a device this machine has."
                    ) from exc
                return False

        return _Translate()

    # ----------------------------------------------------------------- generation

    def _check_text_length(self, description: str, settings: MossSoundEffectSettings) -> Optional[Dict[str, int]]:
        """Tokenize the request and refuse over-long text before any weights load. None when
        the tokenizer cannot be read (the runtime checks again)."""

        if self._tokenizer is None and not self._tokenizer_unavailable:
            try:
                self._tokenizer = _load_tokenizer(self._resolve_snapshot())
            except (OSError, ValueError, ImportError, ModelWeightsMissingError):
                self._tokenizer_unavailable = True
        if self._tokenizer is None:
            return None
        try:
            tokens = contract.encode_prompt(self._tokenizer, description, settings.duration_s)
            negative = len(self._tokenizer.encode(contract.clean_text(settings.negative_prompt)).ids) if settings.negative_prompt else 0
        except (contract.PromptTooLongError, ValueError, TypeError) as e:
            raise MossSoundEffectRequestError(str(e)) from e
        if negative > contract.MAX_PROMPT_TOKENS:
            raise MossSoundEffectRequestError(
                f"The negative prompt is {negative} tokens; MOSS-SoundEffect reads at most {contract.MAX_PROMPT_TOKENS}. Shorten it."
            )
        return {"prompt_tokens": len(tokens.ids), "negative_prompt_tokens": negative}

    def _resolve_duration(self, request: AudioGenerationRequest, extra: Dict[str, Any]) -> float:
        values: List[Tuple[str, float]] = []
        for name, raw in (("duration_s", request.duration_s), ("seconds", extra.get("seconds"))):
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                continue
            values.append((name, _as_number(name, raw, float)))
        if len(values) == 2 and values[0][1] != values[1][1]:
            raise MossSoundEffectRequestError(f"seconds ({values[1][1]:g}) and duration_s ({values[0][1]:g}) disagree; send one.")
        duration = values[0][1] if values else float(self._config.duration_s)
        if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
            raise MossSoundEffectRequestError(
                f"MOSS-SoundEffect generates {MIN_DURATION_S:g} to {MAX_DURATION_S:g} s per clip; requested {duration:g} s."
            )
        return duration

    def _settings(self, request: AudioGenerationRequest, extra: Dict[str, Any], duration_s: float, seed: int) -> MossSoundEffectSettings:
        cfg = self._config
        values: Dict[str, Any] = {
            "duration_s": duration_s,
            "seed": seed,
            "steps": int(cfg.steps),
            "guidance_scale": float(cfg.guidance_scale),
            "shift": float(cfg.shift),
            "negative_prompt": contract.clean_text(request.negative_prompt) if request.negative_prompt else "",
        }
        if request.num_inference_steps is not None:
            values["steps"] = _as_number("num_inference_steps", request.num_inference_steps, int)
        if request.guidance_scale is not None:
            values["guidance_scale"] = _as_number("guidance_scale", request.guidance_scale, float)
        if extra.get("shift") is not None:
            values["shift"] = _as_number("shift", extra["shift"], float)
        try:
            return MossSoundEffectSettings(**values).validate()
        except contract.MossSoundEffectContractError as e:
            raise MossSoundEffectRequestError(f"Invalid MOSS-SoundEffect setting: {e}") from e

    @staticmethod
    def _description(prompt: str, styles: Any) -> Tuple[str, List[str]]:
        """The description the model reads: the prompt, with explicit style words appended.
        Returns (description, additions)."""

        from ._request_checks import style_words

        description = " ".join(str(prompt).split())
        additions: List[str] = []
        try:
            words = style_words(styles, field="positive_styles", backend="MOSS-SoundEffect")
        except MusicRequestError as error:
            raise MossSoundEffectRequestError(str(error)) from None
        lowered = description.lower()
        for word in words:
            if word.lower() not in lowered:
                additions.append(word)
        if additions:
            description = ", ".join([description, *additions]) if description else ", ".join(additions)
        return description, additions

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        with self._lock:
            return self._generate_locked(request)

    def _generate_locked(self, request: AudioGenerationRequest) -> GeneratedAsset:
        if str(request.format or "wav").strip().lower() != "wav":
            raise MossSoundEffectRequestError(f"MOSS-SoundEffect writes WAV only; got format={request.format!r}.")
        if request.sample_rate is not None and int(request.sample_rate) != int(SAMPLE_RATE_HZ):
            raise MossSoundEffectRequestError(
                f"MOSS-SoundEffect produces {SAMPLE_RATE_HZ} Hz audio; got sample_rate={request.sample_rate!r}. "
                "Omit sample_rate (or pass 48000) and resample downstream."
            )
        if request.lyrics is not None and str(request.lyrics).strip():
            raise MossSoundEffectRequestError("MOSS-SoundEffect makes sound effects, not songs: it has no lyrics input. Describe the sound in the prompt.")
        if request.composition_plan is not None:
            raise MossSoundEffectRequestError("MOSS-SoundEffect takes no composition plan: one description, one sound effect.")
        if request.vocal_language is not None and str(request.vocal_language).strip():
            raise MossSoundEffectRequestError(
                f"MOSS-SoundEffect has no vocal-language input: vocal_language={request.vocal_language!r} would be ignored. Remove it."
            )
        extra = dict(request.extra or {})
        if extra.get("min_duration_s") is not None:
            raise MossSoundEffectRequestError("MOSS-SoundEffect has one duration: duration_s is the exact length of the generated clip.")
        from ._request_checks import refuse_unknown_extra, refuse_unsupported_fields

        try:
            refuse_unknown_extra(extra, _ACCEPTED_EXTRAS, backend="MOSS-SoundEffect")
            refuse_unsupported_fields(request, _SUPPORTED_FIELDS, backend="MOSS-SoundEffect")
        except MusicRequestError as error:
            raise MossSoundEffectRequestError(str(error)) from None

        prompt = str(request.prompt or "").strip()
        if not prompt:
            raise MossSoundEffectRequestError("MOSS-SoundEffect needs a description (the prompt), for example 'a dog barking loudly in a park'.")
        duration_s = self._resolve_duration(request, extra)
        requested_seed = _as_number("seed", request.seed, int) if request.seed is not None else None
        if requested_seed is not None and not 0 <= requested_seed <= contract.MAX_SEED:
            raise MossSoundEffectRequestError(f"seed must be a whole number in [0, {contract.MAX_SEED}], got {request.seed!r}.")
        seed_was_random = requested_seed is None
        seed = secrets.randbelow(2**31 - 1) if seed_was_random else int(requested_seed)
        settings = self._settings(request, extra, duration_s, seed)
        description, additions = self._description(prompt, request.positive_styles)
        text_lengths = self._check_text_length(description, settings)

        runtime = self._ensure_runtime()
        if self._config.before_generate is not None:
            self._config.before_generate({"description": description, "settings": asdict(settings)})
        with self._runtime_errors():
            if not bool(getattr(runtime, "is_loaded", False)):
                runtime.load()
            result = runtime.generate(description, settings, self._config.progress)
        audio = self._checked_audio(result)
        sample_rate = int(getattr(result, "sample_rate", SAMPLE_RATE_HZ) or SAMPLE_RATE_HZ)
        actual_duration = float(audio.shape[1]) / float(sample_rate)
        wav_bytes = _wav_bytes(audio, sample_rate)
        try:
            described = dict(runtime.describe() or {})
        except Exception:
            described = {}
        timings = dict(getattr(result, "timings", {}) or {})
        details = dict(getattr(result, "details", {}) or {})
        metadata: Dict[str, Any] = {
            "backend": self.backend_id,
            "model": self._config.model_id,
            "runtime": str(getattr(result, "runtime", "") or described.get("runtime") or ""),
            "device": str(getattr(result, "device", "") or described.get("device") or ""),
            "dtype": str(getattr(result, "dtype", "") or described.get("dtype") or ""),
            "runtime_info": described,
            "seed": int(settings.seed),
            "seed_was_random": bool(seed_was_random),
            "settings": asdict(settings),
            "num_inference_steps": int(settings.steps),
            "guidance_scale": float(settings.guidance_scale),
            "shift": float(settings.shift),
            "requested_duration_s": float(duration_s),
            "duration_s": actual_duration,
            "rendered_duration_s": float(contract.FULL_SECONDS),
            "frames": int(getattr(result, "frames", 0) or 0),
            "timings": timings,
            "sampling_rate": sample_rate,
            "channels": int(audio.shape[0]),
            "description": description,
            "description_additions": tuple(additions),
            "prompt_sent": details.get("prompt", ""),
            "negative_prompt": settings.negative_prompt,
            "license": LICENSE_NAME,
            "license_url": LICENSE_URL,
        }
        if text_lengths:
            metadata["text_tokens"] = text_lengths
        warnings: List[str] = []
        notes: List[str] = []
        rounded = contract.check_duration(duration_s)
        if abs(rounded - float(duration_s)) > 1e-9:
            notes.append(f"The duration tag the model reads is written to a tenth of a second: {duration_s:g} s was rounded to {rounded:g} s.")
        if abs(rounded - actual_duration) > 1.0 / float(sample_rate):
            warnings.append("duration_differs_from_request")
            notes.append(f"The runtime returned {actual_duration:.3f} s for a {rounded:g} s request.")
        if details:
            metadata["runtime_details"] = details
        if warnings:
            metadata["warnings"] = tuple(warnings)
        if notes:
            metadata["notes"] = tuple(notes)
        return GeneratedAsset(data=bytes(wav_bytes), mime_type="audio/wav", metadata=metadata)

    @staticmethod
    def _checked_audio(result: Any) -> Any:
        try:
            import numpy as np  # type: ignore
        except Exception as e:  # pragma: no cover
            from ..errors import OptionalDependencyMissingError

            raise OptionalDependencyMissingError(f"Optional dependency missing: numpy. {_INSTALL_HINT}") from e
        audio = np.asarray(result.audio, dtype=np.float32)
        if audio.ndim != 2 or audio.shape[0] != contract.CHANNELS or audio.shape[1] < 1:
            raise MossSoundEffectRuntimeError(f"MOSS-SoundEffect runtime returned audio of shape {tuple(audio.shape)}; expected ({contract.CHANNELS}, samples).")
        if not bool(np.isfinite(audio).all()):
            bad = int((~np.isfinite(audio)).sum())
            raise MossSoundEffectRuntimeError(
                f"MOSS-SoundEffect runtime produced non-finite audio ({bad} of {audio.size} samples; runtime={result.runtime}, "
                f"device={result.device}, dtype={result.dtype}). Not encoding it: retry with dtype float32 or another device."
            )
        return audio


__all__ = [
    "BACKEND_ID",
    "BACKEND_KIND",
    "COMMERCIAL_ALLOWED",
    "DOWNLOAD_ALLOW_PATTERNS",
    "DOWNLOAD_GB",
    "LICENSE_NAME",
    "LICENSE_URL",
    "MAX_DURATION_S",
    "MIN_DURATION_S",
    "MODEL_ID",
    "MossSoundEffectBackend",
    "MossSoundEffectBackendConfig",
    "MossSoundEffectRequestError",
    "MossSoundEffectRuntimeError",
]
