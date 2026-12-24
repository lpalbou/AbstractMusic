"""What the ACE-Step 1.5 turbo checkpoint expects and produces, in plain Python.

The numbers and formats below were read from the published repository
`ACE-Step/Ace-Step1.5` (its `config.json` files and safetensors headers) and from the
reference implementation; this module is the single place they are written down. Nothing
here imports torch: the backend uses it to validate a request before any weights load, and
the runtimes use it so that two implementations agree on every constant.

Pipeline (text to music, no reference audio, no 5 Hz language model):

1. The caption, the metas (bpm, time signature, key, duration) and the lyrics are written
   into two prompt strings (`build_prompt`, `build_lyrics`) and tokenized with the Qwen2 BPE
   tokenizer shipped in `Qwen3-Embedding-0.6B/tokenizer.json` (which appends the
   end-of-text token to every sequence).
2. The caption ids run through the Qwen3-Embedding-0.6B encoder (28 causal layers); the
   last hidden state is projected 1024 -> 2048. The lyric ids are looked up in the same
   embedding table and run through the 8-layer bidirectional lyric encoder. One constant
   timbre token (the timbre encoder applied to 750 frames of the silence latent) sits
   between them: the cross-attention context is [lyrics | timbre | caption].
3. The diffusion transformer (24 layers, width 2048, patch 2) predicts a flow-matching
   velocity for 25 Hz latents of 64 channels, conditioned on the context and on the
   "silence" source latent concatenated with an all-ones chunk mask. The turbo checkpoint
   is guidance-distilled: 8 Euler steps on a shifted schedule (`schedule`), no
   classifier-free guidance, with the wavelet-domain differential correction (DCW) the
   reference applies after every step.
4. The Oobleck VAE decoder turns the latents into 48 kHz stereo audio (1920 samples per
   latent frame); the result is peak-normalised to -1 dBFS.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

# --- repositories and files -------------------------------------------------------------

MODEL_ID = "ACE-Step/Ace-Step1.5"
DIT_DIR = "acestep-v15-turbo"
VAE_DIR = "vae"
TEXT_ENCODER_DIR = "Qwen3-Embedding-0.6B"

#: The files a generation reads; an explicit download fetches exactly these. The 5 Hz
#: language model (`acestep-5Hz-lm-1.7B/`, 3.7 GB) and the Python modeling files are not
#: used and not fetched.
ALLOW_PATTERNS: Tuple[str, ...] = (
    "config.json",
    f"{DIT_DIR}/config.json",
    f"{DIT_DIR}/model.safetensors",
    f"{DIT_DIR}/silence_latent.pt",
    f"{VAE_DIR}/config.json",
    f"{VAE_DIR}/diffusion_pytorch_model.safetensors",
    f"{TEXT_ENCODER_DIR}/config.json",
    f"{TEXT_ENCODER_DIR}/model.safetensors",
    f"{TEXT_ENCODER_DIR}/tokenizer.json",
)
#: Bytes of the files above in the published snapshot (19671f406d60).
DOWNLOAD_BYTES = 6_332_114_048
REQUIRED_FILES: Tuple[str, ...] = ALLOW_PATTERNS

# --- audio -----------------------------------------------------------------------------

SAMPLE_RATE_HZ = 48_000
CHANNELS = 2
LATENT_DIM = 64
#: VAE hop: downsampling ratios 2*4*4*6*10.
SAMPLES_PER_LATENT = 1920
LATENT_RATE_HZ = SAMPLE_RATE_HZ / SAMPLES_PER_LATENT  # 25
#: The reference never renders fewer latent frames than this (5.12 s).
MIN_LATENT_FRAMES = 128
#: The silence latent shipped with the checkpoint covers 600 s (15000 frames).
SILENCE_LATENT_FRAMES = 15_000

MIN_DURATION_S = 10.0
MAX_DURATION_S = 600.0
DEFAULT_DURATION_S = 30.0

# --- text ------------------------------------------------------------------------------

#: Qwen2 BPE: `<|endoftext|>`, appended by the tokenizer's post-processor and also written
#: literally into the prompt strings (where it is read as this special token).
END_OF_TEXT_ID = 151_643
TEXT_HIDDEN_DIM = 1024
MAX_PROMPT_TOKENS = 256
MAX_LYRIC_TOKENS = 2048

INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
PROMPT_TEMPLATE = "# Instruction\n{instruction}\n\n# Caption\n{caption}\n\n# Metas\n{metas}<|endoftext|>\n"
METAS_TEMPLATE = "- bpm: {bpm}\n- timesignature: {timesignature}\n- keyscale: {keyscale}\n- duration: {duration} seconds\n"
LYRICS_TEMPLATE = "# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>"
META_MISSING = "N/A"
#: The lyrics text the reference documentation uses for a piece without vocals.
INSTRUMENTAL_LYRICS = "[Instrumental]"
DEFAULT_LANGUAGE = "en"

#: ISO 639-1 codes (plus `yue`) the reference accepts for the `# Languages` header.
LANGUAGES: Tuple[str, ...] = (
    "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en",
    "es", "fa", "fi", "fr", "he", "hi", "hr", "ht", "hu", "id",
    "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no",
    "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw",
    "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh",
)
#: English names accepted for the codes above (lower-case).
LANGUAGE_NAMES: Dict[str, str] = {
    "arabic": "ar", "azerbaijani": "az", "bulgarian": "bg", "bengali": "bn", "catalan": "ca",
    "czech": "cs", "danish": "da", "german": "de", "greek": "el", "english": "en",
    "spanish": "es", "persian": "fa", "farsi": "fa", "finnish": "fi", "french": "fr",
    "hebrew": "he", "hindi": "hi", "croatian": "hr", "haitian": "ht", "hungarian": "hu",
    "indonesian": "id", "icelandic": "is", "italian": "it", "japanese": "ja", "korean": "ko",
    "latin": "la", "lithuanian": "lt", "malay": "ms", "nepali": "ne", "dutch": "nl",
    "norwegian": "no", "punjabi": "pa", "polish": "pl", "portuguese": "pt", "romanian": "ro",
    "russian": "ru", "sanskrit": "sa", "slovak": "sk", "serbian": "sr", "swedish": "sv",
    "swahili": "sw", "tamil": "ta", "telugu": "te", "thai": "th", "tagalog": "tl",
    "turkish": "tr", "ukrainian": "uk", "urdu": "ur", "vietnamese": "vi", "cantonese": "yue",
    "chinese": "zh", "mandarin": "zh",
}

BPM_MIN = 30
BPM_MAX = 300
TIME_SIGNATURES: Tuple[int, ...] = (2, 3, 4, 6)
_KEY_NOTES = "ABCDEFG"
_KEY_ACCIDENTALS = {"": "", "#": "#", "♯": "#", "b": "b", "♭": "b", "flat": "b", "sharp": "#"}
_KEY_MODES = {"major": "major", "maj": "major", "minor": "minor", "min": "minor", "m": "minor"}
_KEY_RE = re.compile(r"^\s*([A-Ga-g])\s*([#♯b♭]|sharp|flat)?\s*[- ]?\s*(major|minor|maj|min|m)?\s*$", re.IGNORECASE)

# --- sampling ---------------------------------------------------------------------------

DEFAULT_STEPS = 8
MAX_STEPS = 20
SHIFTS: Tuple[float, ...] = (1.0, 2.0, 3.0)
DEFAULT_SHIFT = 3.0
#: Differential correction in the wavelet domain (reference defaults for turbo).
DCW_ENABLED = True
DCW_LOW_SCALER = 0.05
DCW_HIGH_SCALER = 0.02
NORMALIZATION_DB = -1.0
MAX_SEED = 2**32 - 1

# --- errors -----------------------------------------------------------------------------


class AceStep15ContractError(ValueError):
    """A request value the checkpoint cannot take."""


class PromptTooLongError(AceStep15ContractError):
    def __init__(self, what: str, tokens: int, limit: int) -> None:
        super().__init__(
            f"The {what} is {tokens} tokens; ACE-Step 1.5 reads at most {limit} ({what}, template included). Shorten it."
        )
        self.what, self.tokens, self.limit = what, tokens, limit


class NumericalError(RuntimeError):
    """A stage produced NaN or Inf."""

    def __init__(self, stage: str, *, device: str, dtype: str, detail: str = "") -> None:
        self.stage, self.device, self.dtype, self.detail = stage, device, dtype, detail
        tail = f" ({detail})" if detail else ""
        super().__init__(f"ACE-Step 1.5 produced non-finite values in the {stage} stage on {device} in {dtype}{tail}.")


# --- request values ---------------------------------------------------------------------


def normalize_language(value: Optional[str]) -> str:
    """An ISO 639-1 code from a code or an English name; the reference's list only."""

    if value is None or not str(value).strip():
        return DEFAULT_LANGUAGE
    text = str(value).strip().lower().replace("_", "-")
    base = text.split("-")[0]
    if base in LANGUAGES:
        return base
    if text in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[text]
    raise AceStep15ContractError(
        f"Unrecognised vocal language {value!r}; ACE-Step 1.5 takes an ISO 639-1 code from: {', '.join(LANGUAGES)}."
    )


def normalize_keyscale(value: Optional[str]) -> Optional[str]:
    """`"F# minor"`, `"Bb major"`: note, optional accidental, mode. None for no key."""

    if value is None or not str(value).strip():
        return None
    match = _KEY_RE.match(str(value))
    if not match:
        raise AceStep15ContractError(
            f"Unrecognised key {value!r}; write a note (A-G), an optional # or b, and major or minor, for example 'F# minor'."
        )
    note, accidental, mode = match.groups()
    accidental = _KEY_ACCIDENTALS[(accidental or "").lower()] if accidental else ""
    mode_word = "major" if mode == "M" else (_KEY_MODES[mode.lower()] if mode else "major")  # "CM" is C major, "Cm" C minor
    return f"{note.upper()}{accidental} {mode_word}"


def normalize_bpm(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise AceStep15ContractError(f"bpm must be a whole number from {BPM_MIN} to {BPM_MAX}, got {value!r}.")
    if isinstance(value, float):
        if not value.is_integer():
            raise AceStep15ContractError(f"bpm must be a whole number from {BPM_MIN} to {BPM_MAX}, got {value!r}.")
        value = int(value)
    if isinstance(value, str):
        text = value.strip().lower().replace("bpm", "").strip()
        if not re.fullmatch(r"\d+", text):
            raise AceStep15ContractError(f"bpm must be a whole number from {BPM_MIN} to {BPM_MAX}, got {value!r}.")
        value = int(text)
    if not isinstance(value, int) or not BPM_MIN <= value <= BPM_MAX:
        raise AceStep15ContractError(f"bpm must be a whole number from {BPM_MIN} to {BPM_MAX}, got {value!r}.")
    return value


def normalize_timesignature(value: Any) -> Optional[int]:
    """The beats per bar the checkpoint knows: 2, 3, 4 or 6 (`"3/4"` and `"6/8"` are read as 3 and 6)."""

    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    text = str(value).strip()
    if "/" in text:
        text = text.split("/", 1)[0].strip()
    if not re.fullmatch(r"\d+", text) or int(text) not in TIME_SIGNATURES:
        raise AceStep15ContractError(
            f"Unrecognised time signature {value!r}; ACE-Step 1.5 takes {', '.join(str(t) for t in TIME_SIGNATURES)} beats per bar (for example '4/4' or 4)."
        )
    return int(text)


# --- prompt strings ----------------------------------------------------------------------


def build_metas(*, bpm: Optional[int], timesignature: Optional[int], keyscale: Optional[str], duration_s: float) -> str:
    return METAS_TEMPLATE.format(
        bpm=META_MISSING if bpm is None else int(bpm),
        timesignature=META_MISSING if timesignature is None else int(timesignature),
        keyscale=META_MISSING if not keyscale else keyscale,
        duration=int(duration_s),
    )


def build_prompt(caption: str, *, bpm: Optional[int], timesignature: Optional[int], keyscale: Optional[str], duration_s: float) -> str:
    """The caption-branch text, exactly as the reference formats it."""

    metas = build_metas(bpm=bpm, timesignature=timesignature, keyscale=keyscale, duration_s=duration_s)
    return PROMPT_TEMPLATE.format(instruction=INSTRUCTION, caption=str(caption).strip(), metas=metas)


def build_lyrics(lyrics: Optional[str], language: str) -> str:
    """The lyric-branch text: a language header and the lyrics as written (section tags such
    as `[Verse]` and `[Chorus]` are plain text to the model). Empty lyrics are allowed."""

    body = "" if lyrics is None else str(lyrics).replace("\r\n", "\n").replace("\r", "\n").strip()
    return LYRICS_TEMPLATE.format(language=language, lyrics=body)


#: The tokenizer's encoding of `build_lyrics("", "en")`: a fingerprint of the published
#: `tokenizer.json` (byte-level BPE, no BOS, `<|endoftext|>` appended).
EMPTY_LYRICS_IDS: Tuple[int, ...] = (2, 54964, 198, 268, 271, 2, 15953, 2216, 198, 151643, 151643)


def verify_tokenizer(tokenizer: Any) -> None:
    ids = tuple(tokenizer.encode(build_lyrics("", DEFAULT_LANGUAGE)).ids)
    if ids != EMPTY_LYRICS_IDS:
        raise ValueError(
            "tokenizer.json is not the Qwen3-Embedding tokenizer this contract was written for "
            f"(encoded the empty lyric header as {list(ids)[:12]}, expected {list(EMPTY_LYRICS_IDS)})."
        )


@dataclass(frozen=True)
class PromptTokens:
    prompt_ids: Tuple[int, ...]
    lyric_ids: Tuple[int, ...]
    prompt: str
    lyrics: str


def encode_texts(tokenizer: Any, prompt: str, lyrics: str) -> PromptTokens:
    """Token ids of the two branches; over-long text is refused, never cut."""

    prompt_ids = tuple(int(i) for i in tokenizer.encode(prompt).ids)
    lyric_ids = tuple(int(i) for i in tokenizer.encode(lyrics).ids)
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise PromptTooLongError("caption", len(prompt_ids), MAX_PROMPT_TOKENS)
    if len(lyric_ids) > MAX_LYRIC_TOKENS:
        raise PromptTooLongError("lyrics", len(lyric_ids), MAX_LYRIC_TOKENS)
    return PromptTokens(prompt_ids, lyric_ids, prompt, lyrics)


# --- durations ----------------------------------------------------------------------------


def _finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AceStep15ContractError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise AceStep15ContractError(f"{name} must be finite, got {value!r}")
    return number


def check_duration(seconds: Any) -> float:
    value = _finite_number("duration_s", seconds)
    if value < MIN_DURATION_S or value > MAX_DURATION_S:
        raise AceStep15ContractError(f"duration_s must be between {MIN_DURATION_S:g} and {MAX_DURATION_S:g} seconds, got {value!r}")
    return value


def target_samples(seconds: float) -> int:
    return int(round(check_duration(seconds) * SAMPLE_RATE_HZ))


def latent_frames(seconds: float) -> int:
    """Latent frames rendered for a duration: enough to cover it (the runtime trims the
    audio to the exact sample count), never fewer than the reference's floor of 128."""

    frames = int(math.ceil(target_samples(seconds) / SAMPLES_PER_LATENT - 1e-9))
    return max(frames, MIN_LATENT_FRAMES)


# --- sampling schedule --------------------------------------------------------------------


def check_steps(steps: Any) -> int:
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= MAX_STEPS:
        raise AceStep15ContractError(f"steps must be an integer from 1 to {MAX_STEPS} for the turbo checkpoint, got {steps!r}")
    return steps


def check_shift(shift: Any) -> float:
    value = _finite_number("shift", shift)
    if value not in SHIFTS:
        raise AceStep15ContractError(f"shift must be one of {', '.join(f'{s:g}' for s in SHIFTS)}, got {shift!r}")
    return value


def schedule(steps: int = DEFAULT_STEPS, shift: float = DEFAULT_SHIFT) -> List[float]:
    """Timesteps t_0 > ... > t_{n-1} (the implicit end is 0): `1 - i/n`, shifted by
    `s*t / (1 + (s-1)*t)`. For 8 steps and shift 3: 1, 0.9545, 0.9, 0.8333, 0.75, 0.6429, 0.5, 0.3."""

    n = check_steps(steps)
    s = check_shift(shift)
    raw = [1.0 - i / n for i in range(n)]
    if s != 1.0:
        raw = [s * t / (1.0 + (s - 1.0) * t) for t in raw]
    return raw


# --- settings, result, runtime interface --------------------------------------------------


@dataclass(frozen=True)
class AceStep15Settings:
    """Per-generation settings. Defaults are the reference pipeline's for the turbo model."""

    duration_s: float = DEFAULT_DURATION_S
    seed: Optional[int] = None
    steps: int = DEFAULT_STEPS
    shift: float = DEFAULT_SHIFT
    dcw: bool = DCW_ENABLED
    dcw_low_scaler: float = DCW_LOW_SCALER
    dcw_high_scaler: float = DCW_HIGH_SCALER
    bpm: Optional[int] = None
    timesignature: Optional[int] = None
    keyscale: Optional[str] = None
    language: str = DEFAULT_LANGUAGE

    def validate(self) -> "AceStep15Settings":
        check_duration(self.duration_s)
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= MAX_SEED:
                raise AceStep15ContractError(f"seed must be an integer in [0, {MAX_SEED}], got {self.seed!r}")
        check_steps(self.steps)
        check_shift(self.shift)
        if not isinstance(self.dcw, bool):
            raise AceStep15ContractError(f"dcw must be True or False, got {self.dcw!r}")
        _finite_number("dcw_low_scaler", self.dcw_low_scaler)
        _finite_number("dcw_high_scaler", self.dcw_high_scaler)
        normalize_bpm(self.bpm)
        normalize_timesignature(self.timesignature)
        normalize_keyscale(self.keyscale)
        normalize_language(self.language)
        return self

    @property
    def frames(self) -> int:
        return latent_frames(self.duration_s)

    @property
    def timesteps(self) -> List[float]:
        return schedule(self.steps, self.shift)


@dataclass
class AceStep15Result:
    audio: Any  # numpy.ndarray, float32, shape (2, samples)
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


# progress(stage, done, total): stage is "encode", "diffusion" (steps) or "vae" (chunks).
ProgressCallback = Callable[[str, int, int], None]


class AceStep15Runtime(Protocol):
    runtime_name: str

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def describe(self) -> Dict[str, Any]: ...

    def generate(
        self,
        caption: str,
        lyrics: Optional[str],
        settings: AceStep15Settings,
        *,
        progress: Optional[ProgressCallback] = None,
    ) -> AceStep15Result: ...


__all__ = [
    "ALLOW_PATTERNS",
    "AceStep15ContractError",
    "AceStep15Result",
    "AceStep15Runtime",
    "AceStep15Settings",
    "BPM_MAX",
    "BPM_MIN",
    "CHANNELS",
    "DCW_ENABLED",
    "DCW_HIGH_SCALER",
    "DCW_LOW_SCALER",
    "DEFAULT_DURATION_S",
    "DEFAULT_LANGUAGE",
    "DEFAULT_SHIFT",
    "DEFAULT_STEPS",
    "DIT_DIR",
    "DOWNLOAD_BYTES",
    "EMPTY_LYRICS_IDS",
    "END_OF_TEXT_ID",
    "INSTRUMENTAL_LYRICS",
    "INSTRUCTION",
    "LANGUAGES",
    "LANGUAGE_NAMES",
    "LATENT_DIM",
    "LATENT_RATE_HZ",
    "MAX_DURATION_S",
    "MAX_LYRIC_TOKENS",
    "MAX_PROMPT_TOKENS",
    "MAX_SEED",
    "MAX_STEPS",
    "MIN_DURATION_S",
    "MIN_LATENT_FRAMES",
    "MODEL_ID",
    "NORMALIZATION_DB",
    "NumericalError",
    "ProgressCallback",
    "PromptTokens",
    "PromptTooLongError",
    "REQUIRED_FILES",
    "SAMPLES_PER_LATENT",
    "SAMPLE_RATE_HZ",
    "SHIFTS",
    "SILENCE_LATENT_FRAMES",
    "TEXT_ENCODER_DIR",
    "TEXT_HIDDEN_DIM",
    "TIME_SIGNATURES",
    "VAE_DIR",
    "build_lyrics",
    "build_metas",
    "build_prompt",
    "check_duration",
    "check_shift",
    "check_steps",
    "encode_texts",
    "latent_frames",
    "normalize_bpm",
    "normalize_keyscale",
    "normalize_language",
    "normalize_timesignature",
    "schedule",
    "target_samples",
    "verify_tokenizer",
]
