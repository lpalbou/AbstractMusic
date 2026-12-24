"""
ACE-Step 1.5 turbo backend (`ACE-Step/Ace-Step1.5`, MIT) on the package-owned runtime.

Caption + lyrics -> a song with vocals (or an instrumental), 48 kHz stereo, 10 to 600 s,
through `abstractmusic.runtimes.acestep15` (PyTorch on CUDA, Apple MPS or CPU; numpy,
safetensors, tokenizers) over the published native-layout weights. No upstream inference
code, no diffusers, no transformers.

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
from ..runtimes.acestep15 import contract
from ..runtimes.acestep15.contract import AceStep15Settings
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities, ProviderModelInfo
from .base_backend import registry_block as _registry_block
from .base_backend import run_before_load

MODEL_ID = contract.MODEL_ID
BACKEND_ID = "abstractmusic:acestep15"
BACKEND_KIND = "acestep15"

LICENSE_NAME = "MIT"
LICENSE_URL = "https://raw.githubusercontent.com/ace-step/ACE-Step-1.5/main/LICENSE"
COMMERCIAL_ALLOWED = True

SAMPLE_RATE_HZ = contract.SAMPLE_RATE_HZ
MIN_DURATION_S = contract.MIN_DURATION_S
MAX_DURATION_S = contract.MAX_DURATION_S
#: What an explicit download fetches (the turbo DiT, the VAE, Qwen3-Embedding-0.6B), in GB.
DOWNLOAD_GB = round(contract.DOWNLOAD_BYTES / 1e9, 2)
DOWNLOAD_ALLOW_PATTERNS = tuple(contract.ALLOW_PATTERNS)

RUNTIMES = ("auto", "torch")
DEVICES = ("auto", "cuda", "mps", "cpu")
_DTYPES = {"auto": "auto", "bf16": "bfloat16", "bfloat16": "bfloat16", "fp32": "float32", "float32": "float32", "float": "float32"}
_FLOAT16_NAMES = frozenset({"float16", "fp16", "half"})

#: One load/unload/generation at a time in this process (the runtime keeps per-call state).
_PROCESS_LOCK = threading.RLock()

_OUT_OF_MEMORY = re.compile(r"out of memory|OOM|insufficient memory|cannot allocate|failed to allocate|MPS backend out of memory", re.IGNORECASE)

_INSTALL_HINT = "Install via: pip install 'abstractmusic[acestep15]' (torch, numpy, safetensors, tokenizers, huggingface_hub)."

#: `extra` keys this backend reads. Anything else is refused (never dropped).
#: `extra` keys this backend reads (per-request settings); the typed request fields it uses are
#: `_SUPPORTED_FIELDS`, and any other typed field is refused by name.
_ACCEPTED_EXTRAS = frozenset({"seconds", "shift", "dcw"})
_SUPPORTED_FIELDS = frozenset({"instrumental", "positive_styles", "bpm", "keyscale", "timesignature"})

LYRICS_GUIDANCE = (
    "Lyrics are sent as written with their [Verse]/[Chorus] section tags; without lyrics (or with "
    "instrumental=True) the model receives '[Instrumental]'. The vocal language is a header of the lyric branch."
)


class AceStep15RequestError(MusicRequestError):
    """A request this backend cannot honour as stated."""


class AceStep15RuntimeError(AbstractMusicError):
    """The runtime failed (memory, numerics, device)."""


def _as_bool(name: str, raw: Any, default: bool) -> bool:
    from ._request_checks import parse_bool

    try:
        value = parse_bool(raw, field=name, backend="ACE-Step 1.5")
    except MusicRequestError as error:
        raise AceStep15RequestError(str(error)) from None
    return default if value is None else bool(value)


def _as_number(name: str, value: Any, kind: type) -> Any:
    if isinstance(value, bool):
        raise AceStep15RequestError(f"{name} must be a number, got {value!r}.")
    if kind is int and isinstance(value, float) and not value.is_integer():
        raise AceStep15RequestError(f"{name} must be a whole number, got {value!r}.")
    try:
        number = kind(value)
    except (TypeError, ValueError):
        raise AceStep15RequestError(f"{name} must be a number, got {value!r}.") from None
    if kind is float and not math.isfinite(number):
        raise AceStep15RequestError(f"{name} must be finite, got {value!r}.")
    return number


def _canonical_model_id(value: Any) -> str:
    """The one model this backend runs, or a local directory laid out like its repository.
    Any other Hugging Face id is refused: it would not be what runs."""

    text = str(value or "").strip()
    if not text:
        return MODEL_ID
    if text.lower() in (MODEL_ID.lower(), "ace-music/ace-step1.5"):
        # Hugging Face redirects the historical organisation name to ACE-Music; one id here.
        return MODEL_ID
    if os.path.isdir(os.path.expanduser(text)) or text.startswith((".", "/", "~")) or (len(text) > 1 and text[1] == ":"):
        return text
    raise ValueError(
        f"The acestep15 backend runs {MODEL_ID} only (or a local directory laid out like it); got model_id={value!r}. "
        "The Diffusers conversions (ACE-Step/acestep-v15-xl-*-diffusers) run on the acestep backend."
    )


def _hf_token() -> Optional[str]:
    # Credentials are the one thing the environment may configure.
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _load_tokenizer(snapshot: Any) -> Any:
    from ..runtimes.acestep15.weights import load_tokenizer

    return load_tokenizer(snapshot)


def _create_runtime(snapshot: Any, **kwargs: Any) -> Any:
    from ..runtimes.acestep15 import create_runtime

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
class AceStep15BackendConfig:
    #: `ACE-Step/Ace-Step1.5` (default) or a local directory laid out like it (the three
    #: component folders inside). Another Hugging Face id is refused.
    model_id: Optional[str] = None
    #: auto | torch (ACE-Step 1.5 ships one runtime here).
    runtime: str = "auto"
    #: auto | cuda | cuda:N | mps | cpu
    device: str = "auto"
    #: auto (bfloat16 on CUDA/MPS, float32 on CPU) | bfloat16 | float32 for the transformers;
    #: the VAE decoder always runs float32. float16 is refused.
    dtype: str = "auto"
    #: Default length of a generated song, in seconds (a request's `duration_s` overrides it).
    duration_s: float = contract.DEFAULT_DURATION_S
    #: True (default): read the Hugging Face cache only; weights are never fetched unasked.
    local_files_only: bool = True
    cache_dir: Optional[str] = None
    revision: Optional[str] = None
    #: Euler steps on the shifted schedule, 1 to 20 (`num_inference_steps` overrides per request).
    steps: int = contract.DEFAULT_STEPS
    #: Timestep shift, 1, 2 or 3 (`shift` in `extra` overrides per request).
    shift: float = contract.DEFAULT_SHIFT
    #: Differential correction in the wavelet domain after each step (`dcw` in `extra` overrides).
    dcw: bool = contract.DCW_ENABLED
    #: Default vocal language code when a request names none (the model's lyric header; default en).
    vocal_language: Optional[str] = None
    #: Further opaque keyword options for the runtime constructor.
    runtime_options: Optional[Mapping[str, Any]] = None
    #: Build the runtime: `factory(snapshot, runtime=, device=, dtype=, **options)`.
    #: Default: `abstractmusic.runtimes.acestep15.create_runtime`. Tests inject their own.
    runtime_factory: Optional[Callable[..., Any]] = None
    #: progress(stage, done, total) for the encode/diffusion/vae stages.
    progress: Optional[Callable[[str, int, int], None]] = None
    #: Called with {"caption", "lyrics", "settings"} right before the runtime generates.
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
            raise ValueError("ACE-Step 1.5 refuses dtype float16 (the transformer overflows). Use auto, bfloat16 or float32.")
        dtype = _DTYPES.get(dtype_name)
        if dtype is None:
            raise ValueError(f"dtype must be one of auto, bfloat16, float32; got {self.dtype!r}.")
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "model_id", _canonical_model_id(self.model_id))
        try:
            AceStep15Settings(
                duration_s=float(self.duration_s),
                steps=int(self.steps) if not isinstance(self.steps, bool) else self.steps,
                shift=float(self.shift),
                dcw=self.dcw,
                language=self.vocal_language or contract.DEFAULT_LANGUAGE,
            ).validate()
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid ACE-Step 1.5 setting: {e}") from e


class AceStep15Backend:
    """Local ACE-Step 1.5 turbo backend (songs with vocals or instrumentals, 48 kHz stereo, MIT)."""

    backend_id = BACKEND_ID

    def __init__(self, *, config: Optional[AceStep15BackendConfig] = None) -> None:
        self._config = config or AceStep15BackendConfig()
        self._runtime: Any = None
        self._snapshot: Any = None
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
            supports_guidance_scale=False,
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
                "~5.5 GB resident on an Apple GPU"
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
                owned_by="ACE-Step",
                capabilities=("text_to_music",),
                raw={
                    "backend": self.backend_id,
                    "license": LICENSE_NAME,
                    "license_url": LICENSE_URL,
                    "commercial_allowed": COMMERCIAL_ALLOWED,
                    "lyrics_guidance": LYRICS_GUIDANCE,
                    "min_duration_s": float(MIN_DURATION_S),
                    "max_duration_s": float(MAX_DURATION_S),
                    "sample_rate_hz": int(SAMPLE_RATE_HZ),
                    "supports_lyrics": True,
                    "supports_vocals": True,
                    "supports_instrumental": True,
                    "languages": list(contract.LANGUAGES),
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
        from ..runtimes.acestep15 import select_runtime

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
        from ..runtimes.acestep15.weights import resolve_snapshot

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
                    f"Downloading it is ~{DOWNLOAD_GB:g} GB into {self._cache_location()} (the turbo transformer, the VAE "
                    f"and Qwen3-Embedding-0.6B from {MODEL_ID}) and happens only when asked: "
                    f"{explicit_download_ways(BACKEND_KIND, MODEL_ID)}."
                )
            else:
                hint = "Re-run with downloads allowed to fetch the remaining files."
            raise ModelWeightsMissingError(f"ACE-Step 1.5 weights are not complete on this machine: {e}. {hint}") from e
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
        out: Dict[str, Any] = {
            "model": self._config.model_id,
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
                if isinstance(exc, (contract.PromptTooLongError, contract.AceStep15ContractError, TypeError)):
                    raise AceStep15RequestError(str(exc)) from exc
                if isinstance(exc, contract.NumericalError):
                    raise AceStep15RuntimeError(f"{exc} (CLI: --dtype float32, or --device to change where it runs.)") from exc
                if isinstance(exc, FileNotFoundError):
                    raise ModelWeightsMissingError(
                        f"ACE-Step 1.5 weight files are missing or unreadable: {exc}. The download may be incomplete "
                        f"(~{DOWNLOAD_GB:g} GB into {Path(cfg.cache_dir).expanduser() if cfg.cache_dir else 'the Hugging Face cache'}); "
                        f"ask for it again, explicitly: {explicit_download_ways(BACKEND_KIND, MODEL_ID)}."
                    ) from exc
                if isinstance(exc, MemoryError) or (isinstance(exc, RuntimeError) and _OUT_OF_MEMORY.search(str(exc))):
                    raise AceStep15RuntimeError(
                        f"ACE-Step 1.5 ran out of memory ({type(exc).__name__}: {str(exc)[:200]}). Next: a shorter duration "
                        "(the transformer attends over the whole clip), or close other programs using the GPU; the networks "
                        "take ~5.5 GB in bfloat16 before the per-clip activations."
                    ) from exc
                if starting and isinstance(exc, (RuntimeError, ValueError)):
                    raise AceStep15RuntimeError(
                        f"Could not start the ACE-Step 1.5 runtime (device={cfg.device}, dtype={cfg.dtype}): {exc} "
                        "Next: --device auto, or a device this machine has."
                    ) from exc
                return False

        return _Translate()

    # ----------------------------------------------------------------- generation

    def _check_text_lengths(self, caption: str, lyrics: Optional[str], settings: AceStep15Settings) -> Optional[Dict[str, int]]:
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
            prompt = contract.build_prompt(
                caption, bpm=settings.bpm, timesignature=settings.timesignature, keyscale=settings.keyscale, duration_s=settings.duration_s
            )
            tokens = contract.encode_texts(self._tokenizer, prompt, contract.build_lyrics(lyrics, settings.language))
        except (contract.PromptTooLongError, ValueError, TypeError) as e:
            raise AceStep15RequestError(str(e)) from e
        return {"caption_tokens": len(tokens.prompt_ids), "lyric_tokens": len(tokens.lyric_ids)}

    def _resolve_duration(self, request: AudioGenerationRequest, extra: Dict[str, Any]) -> float:
        values: List[Tuple[str, float]] = []
        for name, raw in (("duration_s", request.duration_s), ("seconds", extra.get("seconds"))):
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                continue
            values.append((name, _as_number(name, raw, float)))
        if len(values) == 2 and values[0][1] != values[1][1]:
            raise AceStep15RequestError(f"seconds ({values[1][1]:g}) and duration_s ({values[0][1]:g}) disagree; send one.")
        duration = values[0][1] if values else float(self._config.duration_s)
        if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
            raise AceStep15RequestError(
                f"ACE-Step 1.5 generates {MIN_DURATION_S:g} to {MAX_DURATION_S:g} s per song; requested {duration:g} s."
            )
        return duration

    def _settings(self, request: AudioGenerationRequest, extra: Dict[str, Any], duration_s: float, seed: int) -> AceStep15Settings:
        cfg = self._config
        values: Dict[str, Any] = {
            "duration_s": duration_s,
            "seed": seed,
            "steps": int(cfg.steps),
            "shift": float(cfg.shift),
            "dcw": _as_bool("dcw", extra.get("dcw"), bool(cfg.dcw)),
        }
        if request.num_inference_steps is not None:
            values["steps"] = _as_number("num_inference_steps", request.num_inference_steps, int)
        if extra.get("shift") is not None:
            values["shift"] = _as_number("shift", extra["shift"], float)
        try:
            values["bpm"] = contract.normalize_bpm(request.bpm)
            values["timesignature"] = contract.normalize_timesignature(request.timesignature)
            values["keyscale"] = contract.normalize_keyscale(request.keyscale)
            values["language"] = contract.normalize_language(request.vocal_language or cfg.vocal_language)
            return AceStep15Settings(**values).validate()
        except contract.AceStep15ContractError as e:
            raise AceStep15RequestError(f"Invalid ACE-Step 1.5 setting: {e}") from e

    @staticmethod
    def _caption(prompt: str, styles: Any) -> Tuple[str, List[str]]:
        """The caption the model reads: the prompt, with explicit style words appended.
        Returns (caption, additions)."""

        from ._request_checks import style_words

        caption = " ".join(str(prompt).split())
        additions: List[str] = []
        try:
            words = style_words(styles, field="positive_styles", backend="ACE-Step 1.5")
        except MusicRequestError as error:
            raise AceStep15RequestError(str(error)) from None
        lowered = caption.lower()
        for word in words:
            if word.lower() not in lowered:
                additions.append(word)
        if additions:
            caption = ", ".join([caption, *additions]) if caption else ", ".join(additions)
        return caption, additions

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        with self._lock:
            return self._generate_locked(request)

    def _generate_locked(self, request: AudioGenerationRequest) -> GeneratedAsset:
        if request.negative_prompt:
            raise AceStep15RequestError("ACE-Step 1.5 has no negative prompt; describe what you want in the caption instead.")
        if str(request.format or "wav").strip().lower() != "wav":
            raise AceStep15RequestError(f"ACE-Step 1.5 writes WAV only; got format={request.format!r}.")
        if request.sample_rate is not None and int(request.sample_rate) != int(SAMPLE_RATE_HZ):
            raise AceStep15RequestError(
                f"ACE-Step 1.5 produces {SAMPLE_RATE_HZ} Hz audio; got sample_rate={request.sample_rate!r}. "
                "Omit sample_rate (or pass 48000) and resample downstream."
            )
        if request.composition_plan is not None:
            # The model reads [section] tags and style words: the plan becomes those (and the length).
            from ..composition import apply_composition_plan

            try:
                request = apply_composition_plan(request, backend="ACE-Step 1.5", styles_supported=True)
            except MusicRequestError as error:
                raise AceStep15RequestError(str(error)) from None
        if request.guidance_scale is not None and float(request.guidance_scale) != 1.0:
            raise AceStep15RequestError(
                f"ACE-Step 1.5 turbo is guidance-distilled: it has no guidance scale (got guidance_scale={request.guidance_scale!r}). "
                "Omit it, or pass 1.0."
            )
        extra = dict(request.extra or {})
        if extra.get("min_duration_s") is not None:
            raise AceStep15RequestError("ACE-Step 1.5 has one duration: duration_s is the exact length of the generated song.")
        from ._request_checks import refuse_unknown_extra, refuse_unsupported_fields

        try:
            refuse_unknown_extra(extra, _ACCEPTED_EXTRAS, backend="ACE-Step 1.5")
            refuse_unsupported_fields(request, _SUPPORTED_FIELDS, backend="ACE-Step 1.5")
        except MusicRequestError as error:
            raise AceStep15RequestError(str(error)) from None

        prompt = str(request.prompt or "").strip()
        if not prompt:
            raise AceStep15RequestError("ACE-Step 1.5 needs a caption (the prompt), for example 'upbeat pop rock, female vocals, electric guitar'.")
        from ..prompt_planner import is_auto_lyrics_value, is_instrumental_lyrics

        if is_auto_lyrics_value(request.lyrics):
            raise AceStep15RequestError(
                f"lyrics={request.lyrics!r} asks for generated lyrics, which the text planner writes: pass auto_lyrics=True "
                "with planning (CLI: --auto-lyrics), or write the lyrics. It is never sung as a word."
            )
        duration_s = self._resolve_duration(request, extra)
        requested_seed = _as_number("seed", request.seed, int) if request.seed is not None else None
        if requested_seed is not None and not 0 <= requested_seed <= contract.MAX_SEED:
            raise AceStep15RequestError(f"seed must be a whole number in [0, {contract.MAX_SEED}], got {request.seed!r}.")
        seed_was_random = requested_seed is None
        seed = secrets.randbelow(2**31 - 1) if seed_was_random else int(requested_seed)
        settings = self._settings(request, extra, duration_s, seed)

        lyrics_in = request.lyrics if isinstance(request.lyrics, str) and request.lyrics.strip() else None
        instrumental_flag = _as_bool("instrumental", request.instrumental, False)
        if instrumental_flag and lyrics_in is not None and not is_instrumental_lyrics(lyrics_in):
            raise AceStep15RequestError(
                "ACE-Step 1.5: instrumental=True and lyrics were both given; the lyrics would not be sung. Remove one of "
                "the two: the lyrics for an instrumental piece, or instrumental=True (CLI: --instrumental) to sing them."
            )
        instrumental = instrumental_flag or lyrics_in is None or is_instrumental_lyrics(lyrics_in)
        lyrics = contract.INSTRUMENTAL_LYRICS if instrumental else str(lyrics_in).replace("\r\n", "\n").replace("\r", "\n").strip()
        caption, caption_additions = self._caption(prompt, request.positive_styles)
        text_lengths = self._check_text_lengths(caption, lyrics, settings)

        runtime = self._ensure_runtime()
        if self._config.before_generate is not None:
            self._config.before_generate({"caption": caption, "lyrics": lyrics, "settings": asdict(settings)})
        with self._runtime_errors():
            if not bool(getattr(runtime, "is_loaded", False)):
                runtime.load()
            result = runtime.generate(caption, lyrics, settings, self._config.progress)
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
            "guidance_scale": 1.0,
            "shift": float(settings.shift),
            "dcw": bool(settings.dcw),
            "requested_duration_s": float(duration_s),
            "duration_s": actual_duration,
            "frames": int(getattr(result, "frames", 0) or 0),
            "timings": timings,
            "sampling_rate": sample_rate,
            "channels": int(audio.shape[0]),
            "lyrics": not instrumental,
            "instrumental": bool(instrumental),
            "vocal_language": settings.language,
            "caption": caption,
            "caption_additions": tuple(caption_additions),
            "lyrics_sent": lyrics,
            "license": LICENSE_NAME,
            "license_url": LICENSE_URL,
        }
        for key in ("bpm", "timesignature", "keyscale"):
            value = getattr(settings, key)
            if value is not None:
                metadata[key] = value
        if text_lengths:
            metadata["text_tokens"] = text_lengths
        warnings: List[str] = []
        notes: List[str] = []
        if abs(float(duration_s) - actual_duration) > 1.0 / float(sample_rate):
            warnings.append("duration_differs_from_request")
            notes.append(f"The runtime returned {actual_duration:.3f} s for a {float(duration_s):g} s request.")
        peak = details.get("peak_before_normalization")
        if details.get("normalization_gain") is not None:
            notes.append(f"The decoder's output peaked at {peak} and was scaled by {details['normalization_gain']} to -1 dBFS before writing the WAV.")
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
            raise AceStep15RuntimeError(f"ACE-Step 1.5 runtime returned audio of shape {tuple(audio.shape)}; expected (2, samples).")
        if not bool(np.isfinite(audio).all()):
            bad = int((~np.isfinite(audio)).sum())
            raise AceStep15RuntimeError(
                f"ACE-Step 1.5 runtime produced non-finite audio ({bad} of {audio.size} samples; runtime={result.runtime}, "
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
    "LYRICS_GUIDANCE",
    "MAX_DURATION_S",
    "MIN_DURATION_S",
    "MODEL_ID",
    "AceStep15Backend",
    "AceStep15BackendConfig",
    "AceStep15RequestError",
    "AceStep15RuntimeError",
]
