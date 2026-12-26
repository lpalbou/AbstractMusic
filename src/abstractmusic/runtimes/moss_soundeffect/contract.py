"""What the MOSS-SoundEffect v2.0 checkpoint expects and produces, in plain Python.

The numbers and formats below were read from the published repository
`OpenMOSS-Team/MOSS-SoundEffect-v2.0` (its `model_index.json`, the component `config.json`
files, the safetensors headers, the VAE checkpoint's metadata) and from the reference
implementation (`MOSS-TTS/moss_soundeffect_v2`); this module is the single place they are
written down. Nothing here imports torch: the backend uses it to validate a request before
any weights load, and the runtime uses it so that the constants live in one place.

Pipeline (text to sound effect):

1. The description is cleaned the way the reference cleans it (whitespace collapsed, HTML
   entities and curly quotes straightened, full-width forms narrowed), the duration tag
   ` duration: <seconds>s` is appended, and the text is tokenized with the Qwen2 byte-level BPE
   tokenizer shipped in `tokenizer/tokenizer.json` (no special tokens are added).
2. The ids run through the Qwen3-1.7B decoder (28 causal layers, width 2048); its final hidden
   state is the text context, zero-padded to 512 positions as the model was trained
   (`CONTEXT_TOKENS`). The unconditional context of classifier-free guidance is the context of
   the empty prompt: 512 zero vectors.
3. The diffusion transformer (30 layers, width 1536) predicts a flow-matching velocity for the
   50 Hz, 128-channel latent of a whole 30 s clip (1500 frames, whatever the requested length):
   `steps` Euler steps (default 100) on the shift-5 schedule (`schedule`), with classifier-free
   guidance (default 4.0) between the conditional and the unconditional prediction.
4. The DAC-VAE decoder turns the latent into 48 kHz mono audio (960 samples per latent frame);
   the clip is cut to the requested length (rounded to a tenth of a second, as the duration tag
   is written).
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

# --- repository and files -------------------------------------------------------------------

MODEL_ID = "OpenMOSS-Team/MOSS-SoundEffect-v2.0"
#: The published revision this contract was read from.
REVISION = "517659da401f2702565ddafda9379efc7ccfc6ab"
TEXT_ENCODER_DIR = "text_encoder"
TOKENIZER_DIR = "tokenizer"
TRANSFORMER_DIR = "transformer"
VAE_DIR = "vae"
VAE_FILE = "vae_128d_48k.pth"

#: The files a generation reads; an explicit download fetches exactly these (the README, the
#: tokenizer's redundant `vocab.json`/`merges.txt` and the text encoder's generation config are
#: not used and not fetched).
ALLOW_PATTERNS: Tuple[str, ...] = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    f"{TEXT_ENCODER_DIR}/config.json",
    f"{TEXT_ENCODER_DIR}/model-00001-of-00002.safetensors",
    f"{TEXT_ENCODER_DIR}/model-00002-of-00002.safetensors",
    f"{TEXT_ENCODER_DIR}/model.safetensors.index.json",
    f"{TOKENIZER_DIR}/tokenizer.json",
    f"{TRANSFORMER_DIR}/config.json",
    f"{TRANSFORMER_DIR}/diffusion_pytorch_model.safetensors",
    f"{VAE_DIR}/config.json",
    f"{VAE_DIR}/{VAE_FILE}",
)
#: Bytes of the files above in the published snapshot (517659da).
DOWNLOAD_BYTES = 11_225_706_220
REQUIRED_FILES: Tuple[str, ...] = ALLOW_PATTERNS

# --- audio ------------------------------------------------------------------------------------

SAMPLE_RATE_HZ = 48_000
CHANNELS = 1
LATENT_DIM = 128
#: DAC-VAE hop: decoder upsampling rates 8*5*4*3*2 (its checkpoint metadata).
SAMPLES_PER_LATENT = 960
LATENT_RATE_HZ = SAMPLE_RATE_HZ / SAMPLES_PER_LATENT  # 50
#: The model always renders a whole clip of this length and the result is cut (`model_index.json`
#: `max_inference_seconds`; the reference denoises a fixed-size latent).
FULL_SECONDS = 30
FULL_FRAMES = SAMPLE_RATE_HZ * FULL_SECONDS // SAMPLES_PER_LATENT  # 1500
FULL_SAMPLES = FULL_FRAMES * SAMPLES_PER_LATENT

MIN_DURATION_S = 0.1
MAX_DURATION_S = 30.0
DEFAULT_DURATION_S = 10.0

# --- text --------------------------------------------------------------------------------------

#: Qwen2 byte-level BPE; the tokenizer adds no special tokens. `<|endoftext|>` pads in the reference.
PAD_ID = 151_643
TEXT_HIDDEN_DIM = 2048
#: Positions of the text context the transformer attends over (the reference pads or cuts every
#: prompt to this length; a longer prompt is refused here, never cut).
CONTEXT_TOKENS = 512
MAX_PROMPT_TOKENS = CONTEXT_TOKENS
DURATION_SUFFIX = " duration: {seconds:.1f}s"

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"'})
_WIDE = re.compile(r"[\uff00-\uffef\ufb00-\ufb06\u3000]+")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_SPACES = re.compile(r"\s+")

# --- sampling ----------------------------------------------------------------------------------

DEFAULT_STEPS = 100
MAX_STEPS = 500
DEFAULT_GUIDANCE_SCALE = 4.0
MAX_GUIDANCE_SCALE = 20.0
#: `scheduler/scheduler_config.json`: shift 5.0, sigma_min 0.0, extra_one_step true, 1000 train steps.
DEFAULT_SHIFT = 5.0
MIN_SHIFT = 1.0
MAX_SHIFT = 20.0
TRAIN_TIMESTEPS = 1000
MAX_SEED = 2**32 - 1

# --- errors -------------------------------------------------------------------------------------


class MossSoundEffectContractError(ValueError):
    """A request value the checkpoint cannot take."""


class PromptTooLongError(MossSoundEffectContractError):
    def __init__(self, tokens: int, limit: int) -> None:
        super().__init__(
            f"The description is {tokens} tokens; MOSS-SoundEffect reads at most {limit} (duration tag included). Shorten it."
        )
        self.tokens, self.limit = tokens, limit


class NumericalError(RuntimeError):
    """A stage produced NaN or Inf."""

    def __init__(self, stage: str, *, device: str, dtype: str, detail: str = "") -> None:
        self.stage, self.device, self.dtype, self.detail = stage, device, dtype, detail
        tail = f" ({detail})" if detail else ""
        super().__init__(f"MOSS-SoundEffect produced non-finite values in the {stage} stage on {device} in {dtype}{tail}.")


# --- request values ------------------------------------------------------------------------------


def _finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MossSoundEffectContractError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise MossSoundEffectContractError(f"{name} must be finite, got {value!r}")
    return number


def check_duration(seconds: Any) -> float:
    """The requested length rounded to a tenth of a second (the precision of the duration tag),
    within 0.1 and 30 s."""

    value = round(_finite_number("duration_s", seconds), 1)
    if value < MIN_DURATION_S or value > MAX_DURATION_S:
        raise MossSoundEffectContractError(f"duration_s must be between {MIN_DURATION_S:g} and {MAX_DURATION_S:g} seconds, got {seconds!r}")
    return value


def target_samples(seconds: float) -> int:
    return int(SAMPLE_RATE_HZ * check_duration(seconds))


def check_steps(steps: Any) -> int:
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= MAX_STEPS:
        raise MossSoundEffectContractError(f"steps must be an integer from 1 to {MAX_STEPS}, got {steps!r}")
    return steps


def check_guidance_scale(scale: Any) -> float:
    value = _finite_number("guidance_scale", scale)
    if not 1.0 <= value <= MAX_GUIDANCE_SCALE:
        raise MossSoundEffectContractError(f"guidance_scale must be between 1 and {MAX_GUIDANCE_SCALE:g} (1 = no guidance), got {scale!r}")
    return value


def check_shift(shift: Any) -> float:
    value = _finite_number("shift", shift)
    if not MIN_SHIFT <= value <= MAX_SHIFT:
        raise MossSoundEffectContractError(f"shift must be between {MIN_SHIFT:g} and {MAX_SHIFT:g}, got {shift!r}")
    return value


# --- prompt text ----------------------------------------------------------------------------------


def clean_text(text: Any) -> str:
    """The reference's prompt cleaning for well-formed text: HTML entities decoded, Unicode
    composed (NFC), curly quotes straightened, full-width forms and Latin ligatures narrowed,
    control characters dropped, whitespace collapsed to single spaces, ends trimmed."""

    value = html.unescape(html.unescape(str(text if text is not None else "")))
    value = unicodedata.normalize("NFC", value).translate(_QUOTES)
    value = _WIDE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), value)
    value = _CONTROL.sub("", value)
    return _SPACES.sub(" ", value).strip()


def build_prompt(description: str, duration_s: float) -> str:
    """The text the model reads: the cleaned description and the duration tag."""

    return clean_text(description) + DURATION_SUFFIX.format(seconds=check_duration(duration_s))


#: The tokenizer's encoding of `build_prompt("A dog barking loudly in a park.", 10)`: a fingerprint
#: of the published `tokenizer.json` (Qwen2 byte-level BPE, no special tokens).
FINGERPRINT_PROMPT = ("A dog barking loudly in a park.", 10.0)
FINGERPRINT_IDS: Tuple[int, ...] = (32, 5562, 293, 33452, 53845, 304, 264, 6118, 13, 8090, 25, 220, 16, 15, 13, 15, 82)


def verify_tokenizer(tokenizer: Any) -> None:
    ids = tuple(int(i) for i in tokenizer.encode(build_prompt(*FINGERPRINT_PROMPT)).ids)
    if ids != FINGERPRINT_IDS:
        raise ValueError(
            "tokenizer.json is not the Qwen2 tokenizer this contract was written for "
            f"(encoded the fingerprint prompt as {list(ids)[:17]}, expected {list(FINGERPRINT_IDS)})."
        )


@dataclass(frozen=True)
class PromptTokens:
    ids: Tuple[int, ...]
    prompt: str


def encode_prompt(tokenizer: Any, description: str, duration_s: float) -> PromptTokens:
    """Token ids of the prompt; over-long text is refused, never cut."""

    prompt = build_prompt(description, duration_s)
    ids = tuple(int(i) for i in tokenizer.encode(prompt).ids)
    if len(ids) > MAX_PROMPT_TOKENS:
        raise PromptTooLongError(len(ids), MAX_PROMPT_TOKENS)
    return PromptTokens(ids, prompt)


# --- sampling schedule -------------------------------------------------------------------------------


def schedule(steps: int = DEFAULT_STEPS, shift: float = DEFAULT_SHIFT) -> List[float]:
    """Noise levels sigma_0 > ... > sigma_{n-1} (the implicit end is 0): `1 - i/n` for i in 0..n-1,
    shifted by `s*sigma / (1 + (s-1)*sigma)`. The model's timestep is `1000 * sigma`."""

    n = check_steps(steps)
    s = check_shift(shift)
    raw = [1.0 - i / n for i in range(n)]
    return [s * t / (1.0 + (s - 1.0) * t) for t in raw]


# --- settings, result, runtime interface -------------------------------------------------------------


@dataclass(frozen=True)
class MossSoundEffectSettings:
    """Per-generation settings. Defaults are the reference pipeline's."""

    duration_s: float = DEFAULT_DURATION_S
    seed: Optional[int] = None
    steps: int = DEFAULT_STEPS
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE
    shift: float = DEFAULT_SHIFT
    negative_prompt: str = ""

    def validate(self) -> "MossSoundEffectSettings":
        check_duration(self.duration_s)
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= MAX_SEED:
                raise MossSoundEffectContractError(f"seed must be an integer in [0, {MAX_SEED}], got {self.seed!r}")
        check_steps(self.steps)
        check_guidance_scale(self.guidance_scale)
        check_shift(self.shift)
        if not isinstance(self.negative_prompt, str):
            raise MossSoundEffectContractError(f"negative_prompt must be text, got {self.negative_prompt!r}")
        return self

    @property
    def sigmas(self) -> List[float]:
        return schedule(self.steps, self.shift)

    @property
    def samples(self) -> int:
        return target_samples(self.duration_s)


@dataclass
class MossSoundEffectResult:
    audio: Any  # numpy.ndarray, float32, shape (1, samples)
    sample_rate: int
    frames: int
    runtime: str
    device: str
    dtype: str
    timings: Dict[str, float] = field(default_factory=dict)  # seconds: encode, diffusion, vae, total
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        samples = int(self.audio.shape[-1]) if hasattr(self.audio, "shape") else 0
        return samples / float(self.sample_rate) if self.sample_rate else 0.0


# progress(stage, done, total): stage is "encode", "diffusion" (steps) or "vae".
ProgressCallback = Callable[[str, int, int], None]


class MossSoundEffectRuntime(Protocol):
    runtime_name: str

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def describe(self) -> Dict[str, Any]: ...

    def generate(self, description: str, settings: MossSoundEffectSettings, *, progress: Optional[ProgressCallback] = None) -> MossSoundEffectResult: ...


__all__ = [
    "ALLOW_PATTERNS",
    "CHANNELS",
    "CONTEXT_TOKENS",
    "DEFAULT_DURATION_S",
    "DEFAULT_GUIDANCE_SCALE",
    "DEFAULT_SHIFT",
    "DEFAULT_STEPS",
    "DOWNLOAD_BYTES",
    "DURATION_SUFFIX",
    "FINGERPRINT_IDS",
    "FINGERPRINT_PROMPT",
    "FULL_FRAMES",
    "FULL_SAMPLES",
    "FULL_SECONDS",
    "LATENT_DIM",
    "LATENT_RATE_HZ",
    "MAX_DURATION_S",
    "MAX_GUIDANCE_SCALE",
    "MAX_PROMPT_TOKENS",
    "MAX_SEED",
    "MAX_SHIFT",
    "MAX_STEPS",
    "MIN_DURATION_S",
    "MIN_SHIFT",
    "MODEL_ID",
    "MossSoundEffectContractError",
    "MossSoundEffectResult",
    "MossSoundEffectRuntime",
    "MossSoundEffectSettings",
    "NumericalError",
    "PAD_ID",
    "ProgressCallback",
    "PromptTokens",
    "PromptTooLongError",
    "REQUIRED_FILES",
    "REVISION",
    "SAMPLES_PER_LATENT",
    "SAMPLE_RATE_HZ",
    "TEXT_ENCODER_DIR",
    "TEXT_HIDDEN_DIM",
    "TOKENIZER_DIR",
    "TRAIN_TIMESTEPS",
    "TRANSFORMER_DIR",
    "VAE_DIR",
    "VAE_FILE",
    "build_prompt",
    "check_duration",
    "check_guidance_scale",
    "check_shift",
    "check_steps",
    "clean_text",
    "encode_prompt",
    "schedule",
    "target_samples",
    "verify_tokenizer",
]
