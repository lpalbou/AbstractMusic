"""HeartMuLa checkpoint contract.

Plain Python (no numpy, torch or mlx), shared by every runtime that executes the
`HeartMuLa/HeartMuLa-oss-3B-happy-new-year` weights with the `HeartMuLa/HeartCodec-oss-20260123`
codec:

* the artifacts (three Hugging Face repositories: the language model, the codec, and the
  tokenizer with the generation ids),
* the prompt layout (tags, a reference-audio slot, lyrics; 9-wide token frames),
* the sampling recipe and its defaults,
* the codec's chunk plan (372-code windows, hop 320, linear cross-fade),
* the settings and result types, and the interface a runtime implements.

The model was trained on one exact prompt layout: lower-cased tags wrapped in ``<tag>...</tag>``
and lower-cased lyrics, each as ``[BOS ... EOS]`` text frames, with one conditioning frame between
them. Changing a token changes the song.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

MODEL_ID = "HeartMuLa/HeartMuLa-oss-3B-happy-new-year"
CODEC_MODEL_ID = "HeartMuLa/HeartCodec-oss-20260123"
TOKENIZER_REPO = "HeartMuLa/HeartMuLaGen"

#: Everything a generation reads, per repository (`huggingface_hub` allow patterns).
MODEL_ALLOW_PATTERNS: Sequence[str] = ("config.json", "model.safetensors.index.json", "model-*.safetensors")
CODEC_ALLOW_PATTERNS: Sequence[str] = ("config.json", "model.safetensors.index.json", "model-*.safetensors")
TOKENIZER_ALLOW_PATTERNS: Sequence[str] = ("tokenizer.json", "gen_config.json", "config.json")
#: Download sizes (bytes on the Hub, 2026-12-24).
MODEL_BYTES = 15_752_486_168
CODEC_BYTES = 6_638_383_908
TOKENIZER_BYTES = 9_085_859

# --- generation ids (HeartMuLaGen/gen_config.json) ------------------------------------

TEXT_BOS_ID = 128000
TEXT_EOS_ID = 128001
AUDIO_EOS_ID = 8193
EMPTY_ID = 0
TEXT_VOCAB_SIZE = 128_256
AUDIO_VOCAB_SIZE = 8197  # per codebook: 8192 codec codes, then 5 control rows
CODEBOOK_SIZE = 8192
NUM_CODEBOOKS = 8
#: Audio rows the codec cannot decode and the model card does not document: never sampled.
#: Only AUDIO_EOS_ID ends a song; the others would index past the codebook upstream.
UNDECODABLE_AUDIO_IDS: Tuple[int, ...] = (8192, 8194, 8195, 8196)

# --- timing ----------------------------------------------------------------------------

FRAME_RATE_HZ = 12.5  # codec frames per second (80 ms)
SAMPLE_RATE_HZ = 48_000
SAMPLES_PER_FRAME = 3_840  # 48000 / 12.5
MAX_POSITIONS = 8_192  # the backbone's position budget: prompt frames + audio frames
MAX_DURATION_S = 480.0  # this package's limit: 6000 frames leave room for a 2000-token prompt
DEFAULT_DURATION_S = 30.0

# --- reference sampling recipe ---------------------------------------------------------
#
# * One frame per step: the backbone samples codebook 0, the depth decoder samples
#   codebooks 1..7 in order, every codebook with the same top-k / temperature rule.
# * Guidance: `uncond + scale * (cond - uncond)` over the two batch rows (row 0 conditional,
#   row 1 with every text embedding replaced by the null embedding); the sampled code is
#   used for both rows. `cfg_scale == 1` runs one row and no guidance.
# * Top-k keeps every logit >= the k-th largest (ties stay), temperature divides first,
#   softmax, one categorical draw.
# * The end row (8193) is masked until `min_frames` frames exist, which makes the requested
#   duration the generated length unless `allow_early_end` is set; the undecodable rows are
#   masked always.

CFG_SCALE = 1.5
TOP_K = 50
TEMPERATURE = 1.0

# --- codec chunk plan (HeartCodec-oss-20260123) ---------------------------------------

CODEC_CHUNK_S = 29.76
CODEC_CHUNK_CODES = 372  # int(29.76 * 12.5)
CODEC_HOP_CODES = 320  # 372 // 93 * 80
CODEC_OVERLAP_CODES = CODEC_CHUNK_CODES - CODEC_HOP_CODES  # 52
CODEC_LATENTS_PER_CODE = 2  # the flow-matching latent runs at 25 Hz
CODEC_CHUNK_LATENTS = CODEC_CHUNK_CODES * CODEC_LATENTS_PER_CODE  # 744
CODEC_OVERLAP_LATENTS = CODEC_OVERLAP_CODES * CODEC_LATENTS_PER_CODE  # 104
CODEC_SAMPLES_PER_LATENT = 1_920
CODEC_LATENT_DIM = 256
CODEC_STEPS = 10
CODEC_GUIDANCE_SCALE = 1.25
CODEC_CHUNK_SAMPLES = CODEC_CHUNK_LATENTS * CODEC_SAMPLES_PER_LATENT  # 1,428,480
CODEC_HOP_SAMPLES = CODEC_HOP_CODES * SAMPLES_PER_FRAME  # 1,228,800
CODEC_OVERLAP_SAMPLES = CODEC_CHUNK_SAMPLES - CODEC_HOP_SAMPLES  # 199,680

MAX_SEED = 2**32 - 1

# Lyrics sent when the request has no lyrics. HeartMuLa has no instrumental switch; this
# is the plainest statement the lyric slot can carry and is recorded in the metadata.
INSTRUMENTAL_LYRICS = "[instrumental]"

_TAG_SPLIT = re.compile(r"[,\n;]+")


class PromptTooLongError(ValueError):
    """The prompt and the requested frames do not fit the backbone's positions."""


class NumericalError(RuntimeError):
    """A stage produced non-finite values. No audio is returned for such a run."""

    def __init__(self, stage: str, *, device: str = "", dtype: str = "", detail: str = "") -> None:
        self.stage = str(stage)
        where = ", ".join(p for p in (f"device={device}" if device else "", f"dtype={dtype}" if dtype else "") if p)
        super().__init__(
            f"HeartMuLa produced non-finite values in the {stage} stage"
            + (f" ({where})" if where else "")
            + (f": {detail}" if detail else "")
            + ". No audio was written."
        )


class NoAudioGeneratedError(RuntimeError):
    """The model ended the song before emitting a single frame."""


def tags_from_prompt(prompt: str) -> str:
    """The comma-separated, lower-cased tag list HeartMuLa reads, from a request prompt.

    Commas, semicolons and line breaks separate tags; blanks around them are dropped. A
    prompt without separators is one tag (a free sentence is accepted by the model but it
    was trained on tag lists such as ``piano,happy,wedding,synthesizer,romantic``).
    """

    parts = [part.strip() for part in _TAG_SPLIT.split(str(prompt or ""))]
    return ",".join(part for part in parts if part).lower()


def normalize_lyrics(lyrics: str) -> str:
    """Lyrics as the model reads them: line endings normalized, lower-cased."""

    return str(lyrics).replace("\r\n", "\n").replace("\r", "\n").strip().lower()


@dataclass(frozen=True)
class PromptTokens:
    """The two text spans of a prompt and the frame count they take."""

    tag_ids: Tuple[int, ...]
    lyric_ids: Tuple[int, ...]
    tags: str
    lyrics: str

    @property
    def length(self) -> int:
        """Prompt frames: tags, one conditioning frame, lyrics."""

        return len(self.tag_ids) + 1 + len(self.lyric_ids)

    @property
    def conditioning_index(self) -> int:
        return len(self.tag_ids)


def _ids(tokenizer: Any, text: str) -> List[int]:
    encoded = tokenizer.encode(text)
    ids = [int(i) for i in getattr(encoded, "ids", encoded)]
    if not ids or ids[0] != TEXT_BOS_ID:
        ids.insert(0, TEXT_BOS_ID)
    if ids[-1] != TEXT_EOS_ID:
        ids.append(TEXT_EOS_ID)
    return ids


def encode_prompt(tokenizer: Any, tags: str, lyrics: Optional[str]) -> PromptTokens:
    """Tokenize one request. `tokenizer` is a `tokenizers.Tokenizer` (or anything whose
    ``encode(text)`` returns an object with ``.ids``). `lyrics` None or blank means an
    instrumental request (see `INSTRUMENTAL_LYRICS`)."""

    if not isinstance(tags, str):
        raise TypeError(f"tags must be a string, got {type(tags).__name__}")
    if lyrics is not None and not isinstance(lyrics, str):
        raise TypeError(f"lyrics must be a string or None, got {type(lyrics).__name__}")
    tag_text = tags.strip().lower()
    if not tag_text:
        raise ValueError("HeartMuLa needs at least one style tag (the prompt).")
    if not tag_text.startswith("<tag>"):
        tag_text = "<tag>" + tag_text
    if not tag_text.endswith("</tag>"):
        tag_text = tag_text + "</tag>"
    lyric_text = normalize_lyrics(lyrics) if lyrics is not None and lyrics.strip() else INSTRUMENTAL_LYRICS
    return PromptTokens(
        tag_ids=tuple(_ids(tokenizer, tag_text)),
        lyric_ids=tuple(_ids(tokenizer, lyric_text)),
        tags=tag_text,
        lyrics=lyric_text,
    )


def verify_tokenizer(tokenizer: Any) -> None:
    """Fail loudly when a tokenizer is not the Llama-3 vocabulary HeartMuLa reads."""

    expected = {"<|begin_of_text|>": TEXT_BOS_ID, "<|end_of_text|>": TEXT_EOS_ID}
    for token, want in expected.items():
        got = tokenizer.token_to_id(token)
        if got != want:
            raise ValueError(
                f"Tokenizer mismatch for {token!r}: expected id {want}, got {got!r}. "
                f"This tokenizer is not {TOKENIZER_REPO}'s."
            )
    size = tokenizer.get_vocab_size(with_added_tokens=True) if hasattr(tokenizer, "get_vocab_size") else None
    if size is not None and int(size) != TEXT_VOCAB_SIZE:
        raise ValueError(f"Tokenizer vocabulary {size} != {TEXT_VOCAB_SIZE}; not {TOKENIZER_REPO}'s tokenizer.")


def _finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def frames_for_duration(duration_s: float) -> int:
    """Codec frames covering a requested length (12.5 per second, rounded up: the runtime
    trims the decoded audio to the exact sample count)."""

    seconds = _finite_number("duration_s", duration_s)
    if seconds <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s!r}")
    if seconds > MAX_DURATION_S:
        raise ValueError(f"duration_s={duration_s!r} is above this package's limit of {MAX_DURATION_S:g} s")
    frames = int(math.ceil(seconds * FRAME_RATE_HZ - 1e-9))
    if frames < 1:
        raise ValueError(f"duration_s={duration_s!r} is shorter than one frame (1/{FRAME_RATE_HZ:g} s)")
    return frames


def target_samples(duration_s: float) -> int:
    return int(round(_finite_number("duration_s", duration_s) * SAMPLE_RATE_HZ))


def check_positions(prompt_frames: int, audio_frames: int) -> None:
    """The prompt, every audio frame and the final step must fit the position budget."""

    needed = prompt_frames + audio_frames + 1
    if needed > MAX_POSITIONS:
        raise PromptTooLongError(
            f"The prompt takes {prompt_frames} frames and the requested length {audio_frames} frames; "
            f"together with the final step that is {needed}, above HeartMuLa's {MAX_POSITIONS} positions. "
            "Shorten the lyrics or the duration."
        )


@dataclass(frozen=True)
class CodecChunk:
    """One codec window over the code timeline."""

    index: int
    code_start: int  # inclusive, on the padded code timeline
    context_latents: int  # latents carried from the previous window (0 for the first)


def padded_code_length(num_codes: int) -> int:
    """Codes after the reference's tiling: at least one window, then whole hops."""

    length = max(int(num_codes), CODEC_CHUNK_CODES)
    remainder = (length - CODEC_OVERLAP_CODES) % CODEC_HOP_CODES
    if remainder:
        length = math.ceil((length - CODEC_OVERLAP_CODES) / CODEC_HOP_CODES) * CODEC_HOP_CODES + CODEC_OVERLAP_CODES
    return length


def plan_codec_chunks(num_codes: int) -> List[CodecChunk]:
    if num_codes < 1:
        raise ValueError("at least one code frame is required")
    length = padded_code_length(num_codes)
    starts = list(range(0, length - CODEC_HOP_CODES + 1, CODEC_HOP_CODES))
    return [
        CodecChunk(index=i, code_start=start, context_latents=0 if i == 0 else CODEC_OVERLAP_LATENTS)
        for i, start in enumerate(starts)
    ]


# --- settings, result, runtime interface --------------------------------------------


@dataclass(frozen=True)
class HeartMuLaSettings:
    """Per-generation settings. Defaults are the reference pipeline's."""

    duration_s: float = DEFAULT_DURATION_S
    # True lets the model end the song where it decides; the result is then at most
    # `duration_s` long.
    allow_early_end: bool = False
    seed: Optional[int] = None
    cfg_scale: float = CFG_SCALE
    top_k: int = TOP_K
    temperature: float = TEMPERATURE
    codec_steps: int = CODEC_STEPS
    codec_guidance_scale: float = CODEC_GUIDANCE_SCALE

    def validate(self) -> "HeartMuLaSettings":
        frames_for_duration(self.duration_s)
        if not isinstance(self.allow_early_end, bool):
            raise ValueError(f"allow_early_end must be True or False, got {self.allow_early_end!r}")
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= MAX_SEED:
                raise ValueError(f"seed must be an integer in [0, {MAX_SEED}], got {self.seed!r}")
        for name in ("top_k", "codec_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        if self.top_k > AUDIO_VOCAB_SIZE:
            raise ValueError(f"top_k must be at most {AUDIO_VOCAB_SIZE}, got {self.top_k!r}")
        if _finite_number("cfg_scale", self.cfg_scale) < 1.0:
            raise ValueError(f"cfg_scale must be >= 1 (1 = no guidance), got {self.cfg_scale!r}")
        _finite_number("codec_guidance_scale", self.codec_guidance_scale)
        if not _finite_number("temperature", self.temperature) > 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature!r}")
        return self

    @property
    def max_frames(self) -> int:
        return frames_for_duration(self.duration_s)

    @property
    def min_frames(self) -> int:
        return 1 if self.allow_early_end else self.max_frames

    @property
    def guided(self) -> bool:
        return float(self.cfg_scale) != 1.0


@dataclass
class HeartMuLaResult:
    """One generated waveform plus what produced it."""

    audio: Any  # numpy.ndarray, float32, shape (2, samples)
    sample_rate: int
    frames: int
    ended_by_end_token: bool
    prompt_frames: int
    runtime: str
    device: str
    dtype: str
    timings: Dict[str, float] = field(default_factory=dict)  # seconds: ar, codec, total
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        samples = int(self.audio.shape[-1]) if hasattr(self.audio, "shape") else 0
        return samples / float(self.sample_rate) if self.sample_rate else 0.0


# progress(stage, done, total): stage is "ar" (frames) or "codec" (solver steps over all chunks).
ProgressCallback = Callable[[str, int, int], None]


class HeartMuLaRuntime(Protocol):
    """What the backend needs from a runtime."""

    runtime_name: str

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def describe(self) -> Dict[str, Any]: ...

    def generate(
        self,
        tags: str,
        lyrics: Optional[str],
        settings: HeartMuLaSettings,
        *,
        progress: Optional[ProgressCallback] = None,
    ) -> HeartMuLaResult: ...
