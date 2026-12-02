"""MiniMax Music 3 checkpoint contract.

Everything in this module is plain Python (no numpy, torch or mlx) and is shared by
every runtime that executes the `MiniMaxAI/MiniMax-Music3` weights:

* the prompt format the checkpoint was trained on (special tokens, caption cleaning,
  lyric normalization),
* the autoregressive sampling defaults,
* the window plan that maps autoregressive frames onto flow-matching windows and the
  spans kept from each decoded window,
* the settings and result types, and the interface a runtime implements.

The weights were trained on one exact prompt layout. Altering the template, the token ids,
or even a space or line break in the assembled text gives the model a different input and
therefore different audio.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

MODEL_ID = "MiniMaxAI/MiniMax-Music3"

#: Pre-quantized packages of MODEL_ID for the MLX runtime (written by `mlx_package`): the
#: language model and the flow transformer stored quantized, the rest as published.
PACKAGE_MODEL_IDS = ("AbstractFramework/minimax-music3-8bit", "AbstractFramework/minimax-music3-4bit")
#: Key in a component's `config.json` that marks such a package.
PACKAGE_KEY = "abstractmusic_mlx_package"

# --- special tokens -----------------------------------------------------------------

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
CAPTION_START = "<|caption_start|>"
CAPTION_END = "<|caption_end|>"
LYRICS_START = "<|lyrics_start|>"
LYRICS_END = "<|lyrics_end|>"
AUDIO_START = "<|audio_start|>"

AUDIO_END_TOKEN_ID = 151670
AUDIO_CFG_TOKEN_ID = 151654
# Semantic codes are language-model vocabulary rows [offset, offset + SEMANTIC_VOCAB_SIZE).
AUDIO_CODE_OFFSET = 151675
SEMANTIC_VOCAB_SIZE = 16384

# Expected ids of the structure tokens, checked against the loaded tokenizer.
EXPECTED_TOKEN_IDS: Dict[str, int] = {
    IM_START: 151644,
    IM_END: 151645,
    AUDIO_START: 151669,
    "<|audio_end|>": AUDIO_END_TOKEN_ID,
    "<|audio_cfg|>": AUDIO_CFG_TOKEN_ID,
    CAPTION_START: 151671,
    CAPTION_END: 151672,
    LYRICS_START: 151673,
    LYRICS_END: 151674,
}

# The tokenizer's added (special) tokens occupy [RESERVED_TOKEN_START, AUDIO_CODE_OFFSET);
# audio codes above have no string form. A well-formed prompt holds exactly these seven,
# in this order, and no other reserved token.
RESERVED_TOKEN_START = 151643
TEMPLATE_TOKEN_IDS: Tuple[int, ...] = (151644, 151671, 151672, 151673, 151674, 151645, 151669)

# --- limits ---------------------------------------------------------------------------

MAX_PROMPT_TOKENS = 5_000
MAX_AUDIO_FRAMES = 9_000
FRAME_RATE_HZ = 25.0  # autoregressive frames per second (24000 / 960)
SAMPLE_RATE_HZ = 44_100  # vocoder output rate (the model card's "32 kHz" is not what the weights produce)
LATENT_HOP_SAMPLES = 512  # waveform samples per Flow-VAE latent frame
NUM_CODEBOOKS = 8
DEPTH_VOCAB_SIZE = 1024
MAX_DURATION_S = MAX_AUDIO_FRAMES / FRAME_RATE_HZ  # 360 s

# --- reference sampling recipe ------------------------------------------------------
#
# Rules every runtime follows, so that two runtimes given the same logits sample from
# the same distribution:
#
# * A generation runs `max_frames + 1` decode steps. Step 0 samples codes and feeds them
#   back but emits no frame; frame k (k >= 1) is the language-model state that predicted
#   step k's semantic code, followed by the seven depth-decoder states of that step.
# * Semantic logits cover only the 16384 semantic rows and the end token, in float32.
#   `min_frames = m` masks the end token on steps 0..m inclusive, before anything else,
#   which guarantees m frames. `MiniMaxMusic3Settings.min_frames` is `max_frames` (the
#   requested duration is the generated length) unless `allow_early_end` is set, in which
#   case it is 1; a runtime given 0 masks nothing.
# * Guidance: `uncond + scale * (cond - uncond)`. Candidates are then limited to the ids
#   whose conditional logit is >= the conditional branch's `ar_guidance_top_k`-th largest.
# * Temperature divides the guided logits after that restriction; then top-k keeps every
#   id whose value is >= the k-th largest (ties at the threshold all stay), softmax,
#   one multinomial draw.
# * Depth codes: guidance over the two rows, temperature, top-k (capped at 1024), one
#   draw; the sampled code is used for both rows.
# * Non-finite logits, latents or samples raise `NumericalError`; they are never replaced
#   by a number and never reach the waveform. An end token at step 0 or 1 raises
#   `NoAudioGeneratedError`.
# * Rotary positions are computed, not tabulated: a legal request reaches 14000 positions,
#   beyond the config's `max_position_embeddings` (10240).
# * Conditioning is resampled with `nearest_source_indices`.

AR_GUIDANCE_SCALE = 1.5
AR_GUIDANCE_TOP_K = 50
AR_TOP_K = 50
FM_STEPS = 30
FM_GUIDANCE_SCALE = 1.7

# --- flow-matching window plan ------------------------------------------------------

CHUNK_FRAMES = 200
CHUNK_HOP_FRAMES = 100
# Neighbouring windows overlap by ~344 latent frames (100 frames at ~3.445 latents per
# frame). The first 172 of them are re-used: conditioning is spliced in and the latents
# are blended toward the previous window's latents [L - 344, L - 172) at every step.
OVERLAP_LATENTS = 172
WINDOW_OVERLAP_LATENTS = 344
# Stitching: the decoded audio of a window is trimmed by 86 latent frames at its start
# (except for the first window) and by the remaining 258 of the 344-frame overlap at its
# end (except for the last window), so consecutive windows abut without doubling.
CROP_LEFT_LATENTS = 86
CROP_RIGHT_LATENTS = WINDOW_OVERLAP_LATENTS - CROP_LEFT_LATENTS

# Lyrics sent when the request has no lyrics (instrumental music). The checkpoint always
# receives a lyrics block, and what it holds decides whether the model sings anyway.
# Measured on real weights (30 s clips of solo piano, orchestral and electronic prompts,
# seconds of singing found by speech recognition, 2026-12-01):
#   "[instrumental]" alone                               14.0 / 15.5 / 6.5
#   "[intro]" + "(instrumental)"                          6.5 /  2.5 / 5.5
#   intro and outro, each followed by "(instrumental)"    3.0 /  3.5 / 1.0
#   four sections, each followed by "(instrumental)"      2.0 /  0.0 / 0.0
# A section tag followed by the literal line "(instrumental)" is the form upstream's
# serving guide uses; more such sections leave less room for invented vocals. The music
# description must also say the piece is instrumental.
INSTRUMENTAL_LYRICS = (
    "[intro]\n(instrumental)\n[instrumental]\n(instrumental)\n[solo]\n(instrumental)\n[outro]\n(instrumental)"
)

# Raw-text budget per field, checked before any cleaning. 5,000 tokens is at most about
# 20,000 characters of English, far less for CJK; anything longer cannot fit.
MAX_FIELD_CHARS = 32_000

# The text patterns below, and the literal replacements in `clean_caption` and
# `normalize_lyrics`, are the input format the published weights were trained with. They
# are reproduced as the model's reference pipeline defines them (Apache-2.0; see
# ACKNOWLEDGMENTS.md), because any other spelling would change what the model receives;
# a differential test against that pipeline guards them. The functions that apply them
# are this package's own.
_SPECIAL_LOOKALIKE = re.compile(r"<\|([^|]*)\|>")
_HEADING_PREFIX = re.compile(r"^\s{0,3}#{1,6}\s+")
_BULLET_PREFIX = re.compile(r"^\s*[*+-]\s+")
_STAR_PREFIX = re.compile(r"^\s*\*\s+")
_BOLD_SPAN = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC_SPAN = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_RULE_LINE = re.compile(r"\s*[-*_]{3,}\s*")
_BLANK_RUN = re.compile(r"\n{2,}")
_TAG_GAP = " \t"


def _check_field_length(name: str, text: str) -> None:
    if len(text) > MAX_FIELD_CHARS:
        raise PromptTooLongError(
            len(text),
            MAX_FIELD_CHARS,
            message=(
                f"The {name} has {len(text)} characters; MiniMax Music 3 accepts at most {MAX_PROMPT_TOKENS} "
                f"prompt tokens in total, and this package refuses a single field over {MAX_FIELD_CHARS} characters."
            ),
        )


def _lookalike_to_prose(match: "re.Match[str]") -> str:
    words = match.group(1).strip().split(None, 1)
    if len(words) == 2:
        return f"{words[0]} is {words[1]}"
    return match.group(1).strip()


def _plain_caption_line(line: str) -> str:
    """One caption line without markdown heading, bullet and emphasis markers."""

    line = _HEADING_PREFIX.sub("", line)
    line = _BULLET_PREFIX.sub("", line)
    line = _STAR_PREFIX.sub("", line)
    while "**" in line:
        unwrapped = _BOLD_SPAN.sub(r"\1", line)
        if unwrapped == line:
            break
        line = unwrapped
    line = _ITALIC_SPAN.sub(r"\1", line).rstrip()
    # A line holding only a horizontal rule carries nothing to describe.
    return "" if _RULE_LINE.fullmatch(line) else line


def clean_caption(caption: str) -> str:
    """Normalize a music description into the plain-text form the checkpoint was trained on.

    Special-token look-alikes (``<|bpm 92|>``) become prose (``bpm is 92``); markdown
    headings, bullets, emphasis and horizontal rules are removed; four-space indents and
    bullet dots are dropped; blank lines collapse. The result is what upstream feeds the
    tokenizer for the same input (differentially fuzzed against it), computed line by line
    so the cost stays linear in the text length.

    This does not make user text safe on its own: `encode_prompt` rejects any prompt whose
    tokens contain a structure token outside the template.
    """

    text = _SPECIAL_LOOKALIKE.sub(_lookalike_to_prose, str(caption))
    text = "\n".join(_plain_caption_line(line) for line in text.splitlines())
    text = text.replace("• ", "").replace("    ", "")
    return _BLANK_RUN.sub("\n", text)


def _leading_tags_end(line: str) -> int:
    """Index just past the run of ``[tag]`` groups that opens `line` (0 when there is none).

    Blanks and tabs may precede the run and separate the groups. A group is ``[``, at
    least one character that is not ``]``, then ``]``.
    """

    position = 0
    size = len(line)
    while position < size and line[position] in _TAG_GAP:
        position += 1
    end = 0
    while position < size and line[position] == "[":
        close = line.find("]", position + 1)
        if close <= position + 1:
            break
        position = close + 1
        while position < size and line[position] in _TAG_GAP:
            position += 1
        end = position
    return end


def _lowercase_tags(text: str) -> str:
    """Lower-case the inside of every ``[...]`` group, in one left-to-right pass."""

    pieces: List[str] = []
    cursor = 0
    while True:
        opening = text.find("[", cursor)
        if opening < 0:
            break
        close = text.find("]", opening + 1)
        if close < 0:
            break
        if close == opening + 1:  # "[]" is not a tag; keep scanning after the bracket
            pieces.append(text[cursor : opening + 1])
            cursor = opening + 1
            continue
        pieces.append(text[cursor:opening])
        pieces.append(text[opening : close + 1].lower())
        cursor = close + 1
    pieces.append(text[cursor:])
    return "".join(pieces)


def normalize_lyrics(lyrics: str) -> str:
    """Normalize lyrics into the form the checkpoint was trained on.

    A line that opens with section tags keeps only those tags: words after them on the
    same line are dropped (the checkpoint's contract; `split_inline_section_tags` moves
    such words to their own line first). Tags are lower-cased and put on their own lines,
    ``" ^ "`` is a line break, and the block always opens with ``[start]``. The result is
    what upstream feeds the tokenizer for the same input (differentially fuzzed).
    """

    kept: List[str] = []
    for line in str(lyrics).split("\n"):
        end = _leading_tags_end(line)
        kept.append(line[:end].strip() if end else line)
    text = "\n".join(kept)
    text = text.replace("] ", "]\n").replace(" [", "\n[").replace(" ^ ", "\n")
    return "[start]\n" + _lowercase_tags(text)


def split_inline_section_tags(lyrics: str) -> str:
    """Move sung text that shares a line with leading section tags onto its own line.

    ``"[Verse] Morning light"`` becomes ``"[Verse]\\nMorning light"`` so that
    `normalize_lyrics` keeps the words instead of dropping them. Line endings are
    normalized to ``\\n``.
    """

    output: List[str] = []
    for line in str(lyrics).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        end = _leading_tags_end(line)
        if not end:
            output.append(line)
            continue
        # The remainder may itself open with tags once its (unicode) whitespace is
        # stripped, so peel until it does not.
        while end:
            output.append(line[:end].strip())
            line = line[end:].strip()
            end = _leading_tags_end(line)
        if line:
            output.append(line)
    return "\n".join(output)


def assemble_prompt_text(caption: str, lyrics: str) -> str:
    """Return the exact text the tokenizer receives for one generation."""

    return (
        f"{IM_START}{CAPTION_START}{clean_caption(caption)}{CAPTION_END}"
        f"{LYRICS_START}{normalize_lyrics(lyrics)}{LYRICS_END}{IM_END}{AUDIO_START}"
    )


class PromptTooLongError(ValueError):
    """The caption and lyrics together exceed the checkpoint's prompt budget."""

    def __init__(self, tokens: int, limit: int = MAX_PROMPT_TOKENS, *, message: Optional[str] = None) -> None:
        self.tokens = int(tokens)
        self.limit = int(limit)
        super().__init__(
            message
            or f"The assembled prompt has {self.tokens} tokens; MiniMax Music 3 accepts at most {self.limit}."
        )


class ReservedTokenError(ValueError):
    """User text produced one of the checkpoint's structure tokens."""


class NumericalError(RuntimeError):
    """A stage produced non-finite values. No audio is returned for such a run."""

    def __init__(self, stage: str, *, device: str = "", dtype: str = "", detail: str = "") -> None:
        self.stage = str(stage)
        self.device = str(device)
        self.dtype = str(dtype)
        where = ", ".join(part for part in (f"device={device}" if device else "", f"dtype={dtype}" if dtype else "") if part)
        super().__init__(
            f"MiniMax Music 3 produced non-finite values in the {stage} stage"
            + (f" ({where})" if where else "")
            + (f": {detail}" if detail else "")
            + ". No audio was written. Try dtype='float32' for this stage or another device."
        )


class NoAudioGeneratedError(RuntimeError):
    """The language model ended the song before emitting a single frame."""


@dataclass(frozen=True)
class PromptTokens:
    """Conditional prompt ids and their classifier-free counterpart (same length)."""

    conditional: Tuple[int, ...]
    unconditional: Tuple[int, ...]
    text: str

    def __len__(self) -> int:
        return len(self.conditional)


def encode_prompt(tokenizer: Any, caption: str, lyrics: Optional[str]) -> PromptTokens:
    """Tokenize one request.

    `tokenizer` is a `tokenizers.Tokenizer` (or anything whose ``encode(text)`` returns
    an object with ``.ids``). `lyrics` may be ``None`` or blank for instrumental music.
    The unconditional row keeps the first token and the two trailing structure tokens
    and replaces everything in between with the audio-CFG token.

    User text can never add structure: a prompt whose tokens contain any reserved token
    beyond the seven of the template raises `ReservedTokenError`.
    """

    if not isinstance(caption, str):
        raise TypeError(f"caption must be a string, got {type(caption).__name__}")
    if lyrics is not None and not isinstance(lyrics, str):
        raise TypeError(f"lyrics must be a string or None, got {type(lyrics).__name__}")
    _check_field_length("music description", caption)
    if lyrics is not None:
        _check_field_length("lyrics", lyrics)
    if not clean_caption(caption).strip():
        raise ValueError("MiniMax Music 3 needs a non-empty music description (caption).")
    lyric_text = lyrics if lyrics is not None and lyrics.strip() else INSTRUMENTAL_LYRICS
    text = assemble_prompt_text(caption, lyric_text)
    encoded = tokenizer.encode(text)
    ids = [int(i) for i in getattr(encoded, "ids", encoded)]
    if len(ids) > MAX_PROMPT_TOKENS:
        raise PromptTooLongError(len(ids))
    reserved = [i for i in ids if i >= RESERVED_TOKEN_START]
    if reserved != list(TEMPLATE_TOKEN_IDS):
        if len(reserved) > len(TEMPLATE_TOKEN_IDS):
            raise ReservedTokenError(
                "The music description or the lyrics contain MiniMax Music 3 control tokens "
                "(text of the form <|...|>). Remove them: they are reserved for the prompt structure."
            )
        raise ValueError(
            "The tokenizer did not produce the MiniMax Music 3 structure tokens; "
            "the tokenizer file does not match this checkpoint."
        )
    if ids[0] != TEMPLATE_TOKEN_IDS[0] or ids[-2:] != list(TEMPLATE_TOKEN_IDS[-2:]):
        raise ReservedTokenError("The prompt's structure tokens are out of place; remove <|...|> text from the input.")
    unconditional = list(ids)
    unconditional[1:-2] = [AUDIO_CFG_TOKEN_ID] * (len(ids) - 3)
    return PromptTokens(conditional=tuple(ids), unconditional=tuple(unconditional), text=text)


def verify_tokenizer(tokenizer: Any) -> None:
    """Fail loudly when a tokenizer does not carry this checkpoint's structure tokens."""

    for token, expected in EXPECTED_TOKEN_IDS.items():
        actual = tokenizer.token_to_id(token)
        if actual != expected:
            raise ValueError(
                f"Tokenizer mismatch for {token!r}: expected id {expected}, got {actual!r}. "
                "This tokenizer does not belong to MiniMaxAI/MiniMax-Music3."
            )


# --- frames, windows and crops ------------------------------------------------------


MAX_SEED = 2**32 - 1  # every runtime's generator accepts this range


def _finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def frames_for_duration(duration_s: float) -> int:
    """Autoregressive frame budget for a requested length (25 frames per second)."""

    seconds = _finite_number("duration_s", duration_s)
    if seconds <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s!r}")
    # 201 / 25 s is 200.99999999999997 frames in binary floating point; the nudge keeps
    # a duration that is a whole number of frames from losing its last frame.
    frames = min(int(seconds * FRAME_RATE_HZ + 1e-6), MAX_AUDIO_FRAMES)
    if frames < 1:
        raise ValueError(f"duration_s={duration_s!r} is shorter than one audio frame (1/{FRAME_RATE_HZ:g} s)")
    return frames


def latent_length_for_frames(num_frames: int) -> int:
    """Flow-VAE latent frames covering `num_frames` autoregressive frames."""

    return max(1, int(num_frames * SAMPLE_RATE_HZ / 24_000 * 960 / LATENT_HOP_SAMPLES))


def _float32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def nearest_source_indices(num_frames: int, latent_length: int) -> List[int]:
    """Frame index feeding each latent position when conditioning is resampled.

    This is nearest-neighbour resampling with the reference's single-precision index
    arithmetic: ``floor(float32(i * float32(n / L)))``, capped at ``n - 1``. Array
    libraries disagree on this rounding (and one of them disagrees with itself between
    CPU and GPU), so every runtime gathers with these host-computed indices.
    """

    if num_frames < 1 or latent_length < 1:
        raise ValueError("num_frames and latent_length must be positive")
    scale = _float32(num_frames / latent_length)
    return [min(int(math.floor(_float32(i * scale))), num_frames - 1) for i in range(latent_length)]


@dataclass(frozen=True)
class Window:
    """One flow-matching window over the autoregressive frames."""

    index: int
    frame_start: int
    frame_end: int  # exclusive
    latent_length: int
    crop_left_samples: int
    crop_right_samples: int

    @property
    def kept_samples(self) -> int:
        return self.latent_length * LATENT_HOP_SAMPLES - self.crop_left_samples - self.crop_right_samples


def plan_windows(num_frames: int) -> List[Window]:
    """Split `num_frames` into 200-frame windows with a 100-frame hop."""

    if num_frames < 1:
        raise ValueError("at least one autoregressive frame is required")
    starts = [0] if num_frames <= CHUNK_FRAMES else list(range(0, num_frames - CHUNK_HOP_FRAMES, CHUNK_HOP_FRAMES))
    windows: List[Window] = []
    for index, start in enumerate(starts):
        end = min(start + CHUNK_FRAMES, num_frames)
        windows.append(
            Window(
                index=index,
                frame_start=start,
                frame_end=end,
                latent_length=latent_length_for_frames(end - start),
                crop_left_samples=0 if index == 0 else CROP_LEFT_LATENTS * LATENT_HOP_SAMPLES,
                crop_right_samples=0 if index == len(starts) - 1 else CROP_RIGHT_LATENTS * LATENT_HOP_SAMPLES,
            )
        )
    return windows


def carry_span(latent_length: int) -> Tuple[int, int]:
    """Latent span [start, end) of a finished window that seeds the next window's overlap."""

    start = max(0, latent_length - 2 * OVERLAP_LATENTS)
    end = max(start, latent_length - OVERLAP_LATENTS)
    return start, end


def target_samples(duration_s: float) -> int:
    """Waveform length of a clip that is exactly `duration_s` long."""

    return int(round(_finite_number("duration_s", duration_s) * SAMPLE_RATE_HZ))


def expected_samples(num_frames: int) -> int:
    """Waveform length produced for `num_frames` autoregressive frames."""

    return sum(max(0, window.kept_samples) for window in plan_windows(num_frames))


# --- settings, result, runtime interface --------------------------------------------


@dataclass(frozen=True)
class MiniMaxMusic3Settings:
    """Per-generation settings. Defaults are the reference recipe."""

    # The generated length. The end-of-audio token is masked until this much audio has
    # been produced, so a request for 180 s returns 180 s.
    duration_s: float = 30.0
    # True lets the language model end the song where it decides the song is over; the
    # result is then at most `duration_s` long. There is no second duration value.
    allow_early_end: bool = False
    seed: Optional[int] = None
    # Autoregressive stage (global language model + residual depth decoder).
    ar_guidance_scale: float = AR_GUIDANCE_SCALE
    ar_guidance_top_k: int = AR_GUIDANCE_TOP_K
    ar_top_k: int = AR_TOP_K
    ar_temperature: float = 1.0
    depth_guidance_scale: Optional[float] = None  # None = ar_guidance_scale
    depth_top_k: Optional[int] = None  # None = ar_top_k
    depth_temperature: Optional[float] = None  # None = ar_temperature
    # Flow-matching stage.
    fm_steps: int = FM_STEPS
    fm_guidance_scale: float = FM_GUIDANCE_SCALE

    def validate(self) -> "MiniMaxMusic3Settings":
        frames_for_duration(self.duration_s)
        if not isinstance(self.allow_early_end, bool):
            raise ValueError(f"allow_early_end must be True or False, got {self.allow_early_end!r}")
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= MAX_SEED:
                raise ValueError(f"seed must be an integer in [0, {MAX_SEED}], got {self.seed!r}")
        for name in ("fm_steps", "ar_guidance_top_k", "ar_top_k", "depth_top_k"):
            value = getattr(self, name)
            if value is None and name == "depth_top_k":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        for name in ("ar_guidance_scale", "fm_guidance_scale", "depth_guidance_scale"):
            value = getattr(self, name)
            if value is None and name == "depth_guidance_scale":
                continue
            _finite_number(name, value)
        for name in ("ar_temperature", "depth_temperature"):
            value = getattr(self, name)
            if value is None and name == "depth_temperature":
                continue
            if not _finite_number(name, value) > 0:
                raise ValueError(f"{name} must be > 0, got {value!r}")
        return self

    @property
    def max_frames(self) -> int:
        return frames_for_duration(self.duration_s)

    @property
    def min_frames(self) -> int:
        # The requested length by default. With `allow_early_end` the model may stop after
        # its first frame (never before it: a chance end token on the first two decode
        # steps would turn a valid request into an error).
        return 1 if self.allow_early_end else self.max_frames

    @property
    def resolved_depth_guidance_scale(self) -> float:
        return float(self.ar_guidance_scale if self.depth_guidance_scale is None else self.depth_guidance_scale)

    @property
    def resolved_depth_top_k(self) -> int:
        wanted = int(self.ar_top_k if self.depth_top_k is None else self.depth_top_k)
        return min(wanted, DEPTH_VOCAB_SIZE)

    @property
    def resolved_depth_temperature(self) -> float:
        return float(self.ar_temperature if self.depth_temperature is None else self.depth_temperature)


@dataclass
class MiniMaxMusic3Result:
    """One generated waveform plus what produced it."""

    audio: Any  # numpy.ndarray, float32, shape (2, samples), values in [-1, 1]
    sample_rate: int
    frames: int
    ended_by_end_token: bool
    prompt_tokens: int
    runtime: str
    device: str
    dtype: str
    timings: Dict[str, float] = field(default_factory=dict)  # seconds: ar, flow, vocoder, total
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        samples = int(self.audio.shape[-1]) if hasattr(self.audio, "shape") else 0
        return samples / float(self.sample_rate) if self.sample_rate else 0.0


# progress(stage, done, total): stage is "ar" (frames), "flow" (steps over all windows)
# or "vocoder" (windows).
ProgressCallback = Callable[[str, int, int], None]


class MiniMaxMusic3Runtime(Protocol):
    """What the backend needs from a runtime (torch or MLX)."""

    runtime_name: str

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def describe(self) -> Dict[str, Any]:
        """Runtime, device, dtype and (when loaded) memory facts for metadata and logs."""
        ...

    def generate(
        self,
        caption: str,
        lyrics: Optional[str],
        settings: MiniMaxMusic3Settings,
        *,
        progress: Optional[ProgressCallback] = None,
    ) -> MiniMaxMusic3Result: ...


# Component folders of the Hugging Face repository this package reads. The repository
# also ships the same weights in two legacy layouts (`qwen_7B/`, `flowmatching_vae.pth`,
# `dav.pth`, ~31 GB); they are never downloaded.
COMPONENT_FOLDERS: Sequence[str] = (
    "language_model",
    "rvq_depth_decoder",
    "condition_encoder",
    "transformer",
    "vocoder",
    "tokenizer",
)
SNAPSHOT_ALLOW_PATTERNS: Sequence[str] = tuple(f"{name}/*" for name in COMPONENT_FOLDERS) + (
    "config.json",
    "LICENSE",
)
