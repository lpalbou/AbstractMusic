"""
HeartMuLa backend (HeartMuLa-oss-3B + HeartCodec-oss, Apache-2.0).

Style tags + lyrics -> a song with vocals (or an instrumental), 48 kHz stereo, on an
AbstractMusic-owned PyTorch runtime (`abstractmusic.runtimes.heartmula`; CUDA, Apple MPS or
CPU) over the published Hugging Face weights. No upstream inference code is used.

Constructing the backend, `get_capabilities()` and `list_provider_models()` import no model
runtime and read no weights. The runtime is built on first use (`preload()` or
`generate_audio()`).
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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..errors import AbstractMusicError, ModelWeightsMissingError, explicit_download_ways
from ..prompt_planner import MusicRequestError
from ..runtimes.heartmula import contract
from ..runtimes.heartmula.contract import HeartMuLaSettings
from .base_backend import registry_block as _registry_block
from .base_backend import run_before_load
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities, ProviderModelInfo

MODEL_ID = contract.MODEL_ID
CODEC_MODEL_ID = contract.CODEC_MODEL_ID
TOKENIZER_REPO = contract.TOKENIZER_REPO
BACKEND_ID = "abstractmusic:heartmula"
BACKEND_KIND = "heartmula"

LICENSE_NAME = "Apache-2.0"
LICENSE_URL = "https://raw.githubusercontent.com/HeartMuLa/heartlib/main/LICENSE"
COMMERCIAL_ALLOWED = True

SAMPLE_RATE_HZ = contract.SAMPLE_RATE_HZ
MAX_DURATION_S = contract.MAX_DURATION_S
#: Everything an explicit download fetches (language model, codec, tokenizer), in GB.
DOWNLOAD_GB = round((contract.MODEL_BYTES + contract.CODEC_BYTES + contract.TOKENIZER_BYTES) / 1e9, 1)
#: What an explicit download of MODEL_ID fetches, and the repositories it needs at load.
DOWNLOAD_ALLOW_PATTERNS = tuple(contract.MODEL_ALLOW_PATTERNS)
REQUIRED_REPOSITORIES = (
    {"repo_id": CODEC_MODEL_ID, "allow_patterns": list(contract.CODEC_ALLOW_PATTERNS), "size_bytes": contract.CODEC_BYTES},
    {"repo_id": TOKENIZER_REPO, "allow_patterns": list(contract.TOKENIZER_ALLOW_PATTERNS), "size_bytes": contract.TOKENIZER_BYTES},
)

RUNTIMES = ("auto", "torch")
DEVICES = ("auto", "cuda", "mps", "cpu")
MEMORY_MODES = ("resident", "staged")
_DTYPES = {"auto": "auto", "bf16": "bfloat16", "bfloat16": "bfloat16", "fp32": "float32", "float32": "float32", "float": "float32"}
_FLOAT16_NAMES = frozenset({"float16", "fp16", "half"})

#: One load/unload/generation at a time in this process: the runtime holds a KV cache and
#: the codec's chunk state per call.
_PROCESS_LOCK = threading.RLock()

_OUT_OF_MEMORY = re.compile(r"out of memory|OOM|insufficient memory|cannot allocate|failed to allocate|MPS backend out of memory", re.IGNORECASE)

_INSTALL_HINT = "Install via: pip install 'abstractmusic[heartmula]' (torch, numpy, safetensors, tokenizers, huggingface_hub)."

#: `extra` keys this backend reads. Anything else is refused (never dropped).
_SETTING_EXTRAS = ("top_k", "temperature", "codec_steps", "codec_guidance_scale")
#: `extra` keys this backend reads (per-request settings); the typed request fields it uses are
#: `_SUPPORTED_FIELDS`, and any other typed field (tempo, key, metre, negative styles) is refused by name.
_ACCEPTED_EXTRAS = frozenset({"seconds", "allow_early_end", *_SETTING_EXTRAS})
_SUPPORTED_FIELDS = frozenset({"instrumental", "positive_styles"})

LYRICS_GUIDANCE = (
    "Lyrics are sung as written, lower-cased, with section tags such as [verse] and [chorus] on their own "
    "lines; without lyrics the model receives '[instrumental]'."
)


class HeartMuLaRequestError(MusicRequestError):
    """A request this backend cannot honour as stated."""


class HeartMuLaRuntimeError(AbstractMusicError):
    """The runtime failed (memory, numerics, device)."""


def _as_bool(name: str, raw: Any, default: bool) -> bool:
    from ._request_checks import parse_bool

    try:
        value = parse_bool(raw, field=name, backend="HeartMuLa")
    except MusicRequestError as error:
        raise HeartMuLaRequestError(str(error)) from None
    return default if value is None else bool(value)


def _as_number(name: str, value: Any, kind: type) -> Any:
    if isinstance(value, bool):
        raise HeartMuLaRequestError(f"{name} must be a number, got {value!r}.")
    if kind is int and isinstance(value, float) and not value.is_integer():
        raise HeartMuLaRequestError(f"{name} must be a whole number, got {value!r}.")
    try:
        number = kind(value)
    except (TypeError, ValueError):
        raise HeartMuLaRequestError(f"{name} must be a number, got {value!r}.") from None
    if kind is float and not math.isfinite(number):
        raise HeartMuLaRequestError(f"{name} must be finite, got {value!r}.")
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
    raise ValueError(
        f"HeartMuLa runs {MODEL_ID} only (or a local directory laid out like it); got model_id={value!r}."
    )


def _hf_token() -> Optional[str]:
    # Credentials are the one thing the environment may configure.
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _load_tokenizer(snapshots: Any) -> Any:
    from ..runtimes.heartmula.weights import load_tokenizer

    return load_tokenizer(snapshots)


def _create_runtime(snapshots: Any, **kwargs: Any) -> Any:
    from ..runtimes.heartmula import create_runtime

    return create_runtime(snapshots, **kwargs)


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
class HeartMuLaBackendConfig:
    #: `HeartMuLa/HeartMuLa-oss-3B-happy-new-year` (default) or a local directory laid out
    #: like it. Another Hugging Face id is refused.
    model_id: Optional[str] = None
    #: Local directories for the codec and tokenizer repositories (default: the Hugging Face cache).
    codec_dir: Optional[str] = None
    tokenizer_dir: Optional[str] = None
    #: auto | torch (HeartMuLa ships one runtime).
    runtime: str = "auto"
    #: auto | cuda | cuda:N | mps | cpu
    device: str = "auto"
    #: auto (bfloat16 on CUDA/MPS, float32 on CPU) | bfloat16 | float32 for the language model;
    #: the codec always runs float32. float16 is refused.
    dtype: str = "auto"
    #: Default length of a generated song, in seconds (a request's `duration_s` overrides it).
    duration_s: float = contract.DEFAULT_DURATION_S
    #: False (default): the result has the requested length. True: the model may end the song
    #: where it decides, so the result can be shorter.
    allow_early_end: bool = False
    #: True (default): read the Hugging Face cache only; weights are never fetched unasked.
    local_files_only: bool = True
    cache_dir: Optional[str] = None
    revision: Optional[str] = None
    codec_revision: Optional[str] = None
    #: resident (default; both networks stay loaded, ~14 GB on an Apple GPU) or staged (the
    #: language model is released before the codec loads; both reload every call).
    memory_mode: str = "resident"
    #: Classifier-free guidance on the language model (`guidance_scale` overrides per request; 1 = none).
    guidance_scale: float = contract.CFG_SCALE
    top_k: int = contract.TOP_K
    temperature: float = contract.TEMPERATURE
    #: Codec flow-matching steps (`num_inference_steps` overrides per request) and guidance.
    codec_steps: int = contract.CODEC_STEPS
    codec_guidance_scale: float = contract.CODEC_GUIDANCE_SCALE
    #: Further opaque keyword options for the runtime constructor.
    runtime_options: Optional[Mapping[str, Any]] = None
    #: Build the runtime: `factory(snapshots, runtime=, device=, dtype=, **options)`.
    #: Default: `abstractmusic.runtimes.heartmula.create_runtime`. Tests inject their own.
    runtime_factory: Optional[Callable[..., Any]] = None
    #: progress(stage, done, total) for the ar/codec stages.
    progress: Optional[Callable[[str, int, int], None]] = None
    #: Called with {"tags", "lyrics", "settings"} right before the runtime generates.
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
            raise ValueError("HeartMuLa refuses dtype float16 (the language model overflows). Use auto, bfloat16 or float32.")
        dtype = _DTYPES.get(dtype_name)
        if dtype is None:
            raise ValueError(f"dtype must be one of auto, bfloat16, float32; got {self.dtype!r}.")
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "model_id", _canonical_model_id(self.model_id))
        mode = str(self.memory_mode or "resident").strip().lower()
        if mode == "auto":
            mode = "resident"  # the backend's choice: both networks stay loaded (about 14 GB)
        if mode not in MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {', '.join(MEMORY_MODES)}; got {self.memory_mode!r}.")
        object.__setattr__(self, "memory_mode", mode)
        duration = float(self.duration_s)
        if not (0 < duration <= MAX_DURATION_S):
            raise ValueError(f"duration_s must be in (0, {MAX_DURATION_S:g}] seconds; got {self.duration_s!r}.")
        try:
            HeartMuLaSettings(
                duration_s=duration,
                cfg_scale=float(self.guidance_scale),
                top_k=int(self.top_k),
                temperature=float(self.temperature),
                codec_steps=int(self.codec_steps),
                codec_guidance_scale=float(self.codec_guidance_scale),
            ).validate()
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid HeartMuLa setting: {e}") from e


class HeartMuLaBackend:
    """Local HeartMuLa backend (songs with vocals or instrumentals, 48 kHz stereo, Apache-2.0)."""

    backend_id = BACKEND_ID

    def __init__(self, *, config: Optional[HeartMuLaBackendConfig] = None) -> None:
        self._config = config or HeartMuLaBackendConfig()
        self._runtime: Any = None
        self._snapshots: Any = None
        self._tokenizer: Any = None
        self._tokenizer_unavailable = False
        self._lock = _PROCESS_LOCK

    # ----------------------------------------------------------------- discovery

    def get_capabilities(self) -> MusicBackendCapabilities:
        return MusicBackendCapabilities(
            supported_tasks=("text_to_music",),
            output_formats=("wav",),
            supports_lyrics=True,
            supports_negative_prompt=False,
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
                f"bfloat16 language model on CUDA/MPS (float32 on the CPU), float32 codec; ~{DOWNLOAD_GB:g} GB download, "
                "~14 GB resident on an Apple GPU"
            ),
            model_capabilities=_registry_block(MODEL_ID),
        )

    def list_provider_models(self, *, task: Optional[str] = None) -> Sequence[ProviderModelInfo]:
        if task is not None and task != "text_to_music":
            return ()
        return (
            ProviderModelInfo(
                id=MODEL_ID,
                object="model",
                owned_by="HeartMuLa",
                capabilities=("text_to_music",),
                raw={
                    "backend": self.backend_id,
                    "license": LICENSE_NAME,
                    "license_url": LICENSE_URL,
                    "commercial_allowed": COMMERCIAL_ALLOWED,
                    "lyrics_guidance": LYRICS_GUIDANCE,
                    "max_duration_s": float(MAX_DURATION_S),
                    "sample_rate_hz": int(SAMPLE_RATE_HZ),
                    "supports_lyrics": True,
                    "supports_vocals": True,
                    "supports_instrumental": True,
                    "download_gb": DOWNLOAD_GB,
                    "requires": [CODEC_MODEL_ID, TOKENIZER_REPO],
                    "runtimes": {"torch": ["cuda", "mps", "cpu"]},
                },
            ),
        )

    # ------------------------------------------------------------------ lifecycle

    def _check_runtime_installed(self) -> None:
        if self._config.runtime_factory is not None:
            return
        from ..errors import OptionalDependencyMissingError
        from ..runtimes.heartmula import select_runtime

        try:
            select_runtime(self._config.runtime, self._config.device)
        except OptionalDependencyMissingError as e:
            raise OptionalDependencyMissingError(f"{e} {_INSTALL_HINT}") from e

    def _cache_location(self) -> str:
        if self._config.cache_dir:
            return str(Path(self._config.cache_dir).expanduser())
        from ..availability import hf_cache_root

        return str(hf_cache_root())

    def _resolve_snapshots(self) -> Any:
        """Locate the three repositories once per backend. Downloads only when the caller set
        `local_files_only=False` (CLI: an explicit --download)."""

        if self._snapshots is not None:
            return self._snapshots
        from ..runtimes.heartmula.weights import resolve_snapshots

        cfg = self._config
        model_dir = None if cfg.model_id == MODEL_ID else cfg.model_id
        try:
            self._snapshots = resolve_snapshots(
                local_files_only=bool(cfg.local_files_only),
                cache_dir=cfg.cache_dir,
                revision=cfg.revision,
                codec_revision=cfg.codec_revision,
                token=_hf_token(),
                model_dir=model_dir,
                codec_dir=cfg.codec_dir,
                tokenizer_dir=cfg.tokenizer_dir,
            )
        except FileNotFoundError as e:
            if cfg.local_files_only:
                hint = (
                    f"Downloading them is ~{DOWNLOAD_GB:g} GB into {self._cache_location()} (the language model, "
                    f"{CODEC_MODEL_ID} and {TOKENIZER_REPO}) and happens only when asked: "
                    f"{explicit_download_ways(BACKEND_KIND, MODEL_ID)}."
                )
            else:
                hint = "Re-run with downloads allowed to fetch the remaining files."
            raise ModelWeightsMissingError(f"HeartMuLa weights are not complete on this machine: {e}. {hint}") from e
        return self._snapshots

    def _runtime_options(self) -> Dict[str, Any]:
        cfg = self._config
        options: Dict[str, Any] = {"memory_mode": cfg.memory_mode}
        options.update(dict(cfg.runtime_options or {}))
        return options

    def _ensure_runtime(self) -> Any:
        if self._runtime is not None:
            return self._runtime
        cfg = self._config
        self._check_runtime_installed()
        snapshots = self._resolve_snapshots()
        factory = cfg.runtime_factory or _create_runtime
        options = self._runtime_options()
        if cfg.runtime_factory is None and self._tokenizer is not None:
            options.setdefault("tokenizer", self._tokenizer)  # already verified: not read twice
        with self._runtime_errors(starting=True):
            runtime = factory(snapshots, runtime=cfg.runtime, device=cfg.device, dtype=cfg.dtype, **options)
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
        out: Dict[str, Any] = {
            "model": self._config.model_id,
            "memory_mode": info.get("memory_mode"),
            "runtime": info.get("runtime"),
            "components": list(held),
        }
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
                if isinstance(exc, (contract.PromptTooLongError, TypeError)):
                    raise HeartMuLaRequestError(str(exc)) from exc
                if isinstance(exc, contract.NumericalError):
                    raise HeartMuLaRuntimeError(f"{exc} (CLI: --dtype float32, or --device to change where it runs.)") from exc
                if isinstance(exc, contract.NoAudioGeneratedError):
                    raise HeartMuLaRuntimeError(f"{exc} Retry with another seed.") from exc
                if isinstance(exc, FileNotFoundError):
                    raise ModelWeightsMissingError(
                        f"HeartMuLa weight files are missing or unreadable: {exc}. The download may be incomplete "
                        f"(~{DOWNLOAD_GB:g} GB into {Path(cfg.cache_dir).expanduser() if cfg.cache_dir else 'the Hugging Face cache'}); "
                        f"ask for it again, explicitly: {explicit_download_ways(BACKEND_KIND, MODEL_ID)}."
                    ) from exc
                if isinstance(exc, MemoryError) or (isinstance(exc, RuntimeError) and _OUT_OF_MEMORY.search(str(exc))):
                    raise HeartMuLaRuntimeError(
                        f"HeartMuLa ran out of memory ({type(exc).__name__}: {str(exc)[:200]}). Next: memory_mode='staged' "
                        "(CLI: --memory-mode staged), a shorter duration, or close other programs using the GPU; the "
                        "language model takes ~7.9 GB in bfloat16 and the codec ~6.3 GB."
                    ) from exc
                if starting and isinstance(exc, (RuntimeError, ValueError)):
                    raise HeartMuLaRuntimeError(
                        f"Could not start the HeartMuLa runtime (device={cfg.device}, dtype={cfg.dtype}): {exc} "
                        "Next: --device auto, or a device this machine has."
                    ) from exc
                return False

        return _Translate()

    # ----------------------------------------------------------------- generation

    def _prompt_frames(self, tags: str, lyrics: Optional[str], settings: HeartMuLaSettings) -> Optional[int]:
        """Tokenize the request and refuse one that does not fit the model's positions, before
        any weights load. None when the tokenizer cannot be read (the runtime checks again)."""

        if self._tokenizer is None and not self._tokenizer_unavailable:
            try:
                self._tokenizer = _load_tokenizer(self._resolve_snapshots())
            except (OSError, ValueError, ImportError, ModelWeightsMissingError):
                self._tokenizer_unavailable = True
        if self._tokenizer is None:
            return None
        try:
            prompt = contract.encode_prompt(self._tokenizer, tags, lyrics)
            contract.check_positions(prompt.length, settings.max_frames)
        except (contract.PromptTooLongError, ValueError, TypeError) as e:
            raise HeartMuLaRequestError(str(e)) from e
        return prompt.length

    def _resolve_duration(self, request: AudioGenerationRequest, extra: Dict[str, Any]) -> float:
        values: List[Tuple[str, float]] = []
        for name, raw in (("duration_s", request.duration_s), ("seconds", extra.get("seconds"))):
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                continue
            values.append((name, _as_number(name, raw, float)))
        if len(values) == 2 and values[0][1] != values[1][1]:
            raise HeartMuLaRequestError(f"seconds ({values[1][1]:g}) and duration_s ({values[0][1]:g}) disagree; send one.")
        duration = values[0][1] if values else float(self._config.duration_s)
        if duration <= 0:
            raise HeartMuLaRequestError(f"duration_s must be positive, got {duration:g}.")
        if duration > MAX_DURATION_S:
            raise HeartMuLaRequestError(
                f"HeartMuLa generates at most {MAX_DURATION_S:g} s per song in this package; requested {duration:g} s."
            )
        if round(duration * contract.FRAME_RATE_HZ) < 1:
            raise HeartMuLaRequestError(f"duration_s={duration:g} is shorter than one audio frame (1/{contract.FRAME_RATE_HZ:g} s).")
        return duration

    def _settings(self, request: AudioGenerationRequest, extra: Dict[str, Any], duration_s: float, seed: int) -> HeartMuLaSettings:
        cfg = self._config
        values: Dict[str, Any] = {
            "duration_s": duration_s,
            "seed": seed,
            "cfg_scale": cfg.guidance_scale,
            "top_k": cfg.top_k,
            "temperature": cfg.temperature,
            "codec_steps": cfg.codec_steps,
            "codec_guidance_scale": cfg.codec_guidance_scale,
            "allow_early_end": _as_bool("allow_early_end", extra.get("allow_early_end"), cfg.allow_early_end),
        }
        if request.num_inference_steps is not None:
            values["codec_steps"] = _as_number("num_inference_steps", request.num_inference_steps, int)
        if request.guidance_scale is not None:
            values["cfg_scale"] = _as_number("guidance_scale", request.guidance_scale, float)
        for key in _SETTING_EXTRAS:
            raw = extra.get(key)
            if raw is not None:
                values[key] = _as_number(key, raw, int if key in ("top_k", "codec_steps") else float)
        try:
            return HeartMuLaSettings(**values).validate()
        except ValueError as e:
            raise HeartMuLaRequestError(f"Invalid HeartMuLa setting: {e}") from e

    @staticmethod
    def _tags(prompt: str, styles: Any, vocal_language: Optional[str]) -> Tuple[str, List[str]]:
        """The model's tag string: the prompt split into tags, explicit styles and the vocal
        language (as an English language word) appended as tags. Returns (tags, additions)."""

        from ._request_checks import style_words

        tags = contract.tags_from_prompt(prompt)
        additions: List[str] = []
        try:
            words = style_words(styles, field="positive_styles", backend="HeartMuLa")
        except MusicRequestError as error:
            raise HeartMuLaRequestError(str(error)) from None
        for style in words:
            word = style.lower()
            if word not in tags.split(",") and word not in additions:
                additions.append(word)
        if vocal_language:
            from ..prompt_planner import minimax_music3_language_name as language_name

            try:
                word = language_name(vocal_language).lower()
            except MusicRequestError as error:
                raise HeartMuLaRequestError(str(error)) from None
            if word not in tags.split(","):
                additions.append(word)
        if additions:
            tags = ",".join([tags, *additions]) if tags else ",".join(additions)
        return tags, additions

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        with self._lock:
            return self._generate_locked(request)

    def _generate_locked(self, request: AudioGenerationRequest) -> GeneratedAsset:
        if request.negative_prompt:
            raise HeartMuLaRequestError("HeartMuLa has no negative prompt; describe what you want in the prompt tags instead.")
        if str(request.format or "wav").strip().lower() != "wav":
            raise HeartMuLaRequestError(f"HeartMuLa writes WAV only; got format={request.format!r}.")
        if request.sample_rate is not None and int(request.sample_rate) != int(SAMPLE_RATE_HZ):
            raise HeartMuLaRequestError(
                f"HeartMuLa produces {SAMPLE_RATE_HZ} Hz audio; got sample_rate={request.sample_rate!r}. "
                "Omit sample_rate (or pass 48000) and resample downstream."
            )
        if request.composition_plan is not None:
            # The model reads [section] tags and style tags: the plan becomes those (and the length).
            from ..composition import apply_composition_plan

            try:
                request = apply_composition_plan(request, backend="HeartMuLa", styles_supported=True)
            except MusicRequestError as error:
                raise HeartMuLaRequestError(str(error)) from None
        extra = dict(request.extra or {})
        if extra.get("min_duration_s") is not None:
            raise HeartMuLaRequestError(
                "HeartMuLa has one duration: duration_s is the length of the generated song. Pass allow_early_end=True "
                "(CLI: --allow-early-end) to let the model end the song before duration_s."
            )
        from ._request_checks import refuse_unknown_extra, refuse_unsupported_fields

        try:
            refuse_unknown_extra(extra, _ACCEPTED_EXTRAS, backend="HeartMuLa")
            refuse_unsupported_fields(request, _SUPPORTED_FIELDS, backend="HeartMuLa")
        except MusicRequestError as error:
            raise HeartMuLaRequestError(str(error)) from None

        prompt = str(request.prompt or "").strip()
        if not prompt:
            raise HeartMuLaRequestError("HeartMuLa needs style tags (the prompt), for example 'pop, female vocals, upbeat'.")
        from ..prompt_planner import is_auto_lyrics_value, is_instrumental_lyrics

        if is_auto_lyrics_value(request.lyrics):
            raise HeartMuLaRequestError(
                f"lyrics={request.lyrics!r} asks for generated lyrics, which the text planner writes: pass auto_lyrics=True "
                "with planning (CLI: --auto-lyrics), or write the lyrics. It is never sung as a word."
            )
        duration_s = self._resolve_duration(request, extra)
        requested_seed = _as_number("seed", request.seed, int) if request.seed is not None else None
        if requested_seed is not None and not 0 <= requested_seed <= contract.MAX_SEED:
            raise HeartMuLaRequestError(f"seed must be a whole number in [0, {contract.MAX_SEED}], got {request.seed!r}.")
        seed_was_random = requested_seed is None
        seed = secrets.randbelow(2**31 - 1) if seed_was_random else int(requested_seed)
        settings = self._settings(request, extra, duration_s, seed)

        lyrics_in = request.lyrics if isinstance(request.lyrics, str) and request.lyrics.strip() else None
        instrumental_flag = _as_bool("instrumental", request.instrumental, False)
        if instrumental_flag and lyrics_in is not None and not is_instrumental_lyrics(lyrics_in):
            raise HeartMuLaRequestError(
                "HeartMuLa: instrumental=True and lyrics were both given; the lyrics would not be sung. Remove one of "
                "the two: the lyrics for an instrumental piece, or instrumental=True (CLI: --instrumental) to sing them."
            )
        instrumental = instrumental_flag or lyrics_in is None or is_instrumental_lyrics(lyrics_in)
        lyrics = contract.INSTRUMENTAL_LYRICS if instrumental else contract.normalize_lyrics(lyrics_in or "")
        tags, tag_additions = self._tags(prompt, request.positive_styles, request.vocal_language)
        prompt_frames = self._prompt_frames(tags, lyrics, settings)

        runtime = self._ensure_runtime()
        if self._config.before_generate is not None:
            self._config.before_generate({"tags": tags, "lyrics": lyrics, "settings": asdict(settings)})
        with self._runtime_errors():
            if not bool(getattr(runtime, "is_loaded", False)):
                runtime.load()
            result = runtime.generate(tags, lyrics, settings, self._config.progress)
        audio = self._checked_audio(result)
        sample_rate = int(getattr(result, "sample_rate", SAMPLE_RATE_HZ) or SAMPLE_RATE_HZ)
        actual_duration = float(audio.shape[1]) / float(sample_rate)
        wav_bytes = _wav_bytes(audio, sample_rate)
        try:
            described = dict(runtime.describe() or {})
        except Exception:
            described = {}
        timings = dict(getattr(result, "timings", {}) or {})
        metadata: Dict[str, Any] = {
            "backend": self.backend_id,
            "model": self._config.model_id,
            "codec_model": CODEC_MODEL_ID,
            "runtime": str(getattr(result, "runtime", "") or described.get("runtime") or ""),
            "device": str(getattr(result, "device", "") or described.get("device") or ""),
            "dtype": str(getattr(result, "dtype", "") or described.get("dtype") or ""),
            "memory_mode": str(described.get("memory_mode") or self._config.memory_mode),
            "runtime_info": described,
            "seed": int(settings.seed),
            "seed_was_random": bool(seed_was_random),
            "settings": asdict(settings),
            "num_inference_steps": int(settings.codec_steps),
            "guidance_scale": float(settings.cfg_scale),
            "requested_duration_s": float(duration_s),
            "allow_early_end": bool(settings.allow_early_end),
            "duration_s": actual_duration,
            "ended_by_end_token": bool(getattr(result, "ended_by_end_token", False)),
            "frames": int(getattr(result, "frames", 0) or 0),
            "prompt_frames": int(getattr(result, "prompt_frames", 0) or prompt_frames or 0),
            "timings": timings,
            "sampling_rate": sample_rate,
            "channels": int(audio.shape[0]),
            "lyrics": not instrumental,
            "instrumental": bool(instrumental),
            "tags": tags,
            "tag_additions": tuple(tag_additions),
            "lyrics_sent": lyrics,
            "license": LICENSE_NAME,
            "license_url": LICENSE_URL,
        }
        warnings: List[str] = []
        notes: List[str] = []
        if metadata["ended_by_end_token"] and actual_duration + 0.5 / contract.FRAME_RATE_HZ < float(duration_s):
            warnings.append("song_ended_before_duration")
            notes.append(f"The model ended the song at {actual_duration:.1f} s of the {float(duration_s):g} s allowed.")
        if not settings.allow_early_end and float(duration_s) - actual_duration > 0.5 / contract.FRAME_RATE_HZ + 1.0 / contract.FRAME_RATE_HZ:
            warnings.append("shorter_than_requested")
            notes.append(f"The runtime returned {actual_duration:.2f} s for a {float(duration_s):g} s request.")
        details = dict(getattr(result, "details", {}) or {})
        if details.get("peak_scaling") is not None:
            notes.append(
                f"The codec's output peaked at {details.get('peak_before_scaling')} (above full scale) and was scaled by "
                f"{details['peak_scaling']} before writing the WAV."
            )
        if request.vocal_language:
            metadata["vocal_language"] = str(request.vocal_language)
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
        if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] < 1:
            raise HeartMuLaRuntimeError(f"HeartMuLa runtime returned audio of shape {tuple(audio.shape)}; expected (2, samples).")
        if not bool(np.isfinite(audio).all()):
            bad = int((~np.isfinite(audio)).sum())
            raise HeartMuLaRuntimeError(
                f"HeartMuLa runtime produced non-finite audio ({bad} of {audio.size} samples; runtime={result.runtime}, "
                f"device={result.device}, dtype={result.dtype}). Not encoding it: retry with dtype float32 or another device."
            )
        return audio


__all__ = [
    "BACKEND_ID",
    "BACKEND_KIND",
    "CODEC_MODEL_ID",
    "COMMERCIAL_ALLOWED",
    "DOWNLOAD_ALLOW_PATTERNS",
    "DOWNLOAD_GB",
    "LICENSE_NAME",
    "LICENSE_URL",
    "LYRICS_GUIDANCE",
    "MODEL_ID",
    "REQUIRED_REPOSITORIES",
    "TOKENIZER_REPO",
    "HeartMuLaBackend",
    "HeartMuLaBackendConfig",
    "HeartMuLaRequestError",
    "HeartMuLaRuntimeError",
]
