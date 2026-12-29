"""
MiniMax-Music3 backend.

Lyrics + a music description -> a full song with vocals (or an instrumental piece),
up to 6 minutes, 44.1 kHz stereo. Generation runs on AbstractMusic-owned runtimes
(`abstractmusic.runtimes.minimax_music3`: MLX on Apple silicon, torch on CUDA, MPS or
CPU) over the published Hugging Face weights; no upstream inference code is used.

Constructing the backend, `get_capabilities()` and `list_provider_models()` import no
model runtime and read no weights. The runtime is built on first use (`preload()` or
`generate_audio()`).
"""

from __future__ import annotations

import gc
import math
import os
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..errors import AbstractMusicError, ModelWeightsMissingError, explicit_download_ways
from .base_backend import run_before_load
from ..prompt_planner import MusicRequestError, MusicRequestWarning, emit_request_warning
from ..huggingface import require_hf_repo_id
from ..runtimes.minimax_music3 import contract
from ..runtimes.minimax_music3.contract import MiniMaxMusic3Settings
from .base_backend import registry_block as _registry_block
from ..types import AudioGenerationRequest, GeneratedAsset, MusicBackendCapabilities, ProviderModelInfo

MODEL_ID = contract.MODEL_ID
#: Pre-quantized MLX packages of MODEL_ID this backend also runs (MLX runtime only).
PACKAGE_MODEL_IDS = contract.PACKAGE_MODEL_IDS
#: The model a request that names none runs on the MLX runtime: the 8-bit package (12.6 GB
#: instead of 28.6 GB; it needs none of the published weights on the machine).
DEFAULT_PACKAGE_ID = "AbstractFramework/minimax-music3-8bit"
BACKEND_ID = "abstractmusic:minimax-music3"

LICENSE_NAME = "MiniMax-Music3 Community License"
#: The authority. Everything below is a summary of it, not a substitute.
LICENSE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/main/LICENSE"
#: Conditions the license attaches to use (summary; the LICENSE file in the weights repo governs).
LICENSE_CONDITIONS: Tuple[str, ...] = (
    "The copyright notice and the permission notice must be included in all copies or substantial portions of the model.",
    "A commercial product or service using the model must prominently display \"MiniMax-Music3\" in its user interface.",
    "Above USD 20 million aggregate yearly revenue (with affiliates), separate prior written authorization from MiniMax is required.",
    "A product or hosted service that lets third parties generate outputs must implement and maintain safeguards against uses and outputs that violate the license (including third-party IP).",
    "Use must follow the Acceptable Use Policy (Exhibit A), which MiniMax may revise; among other things it requires disclosing machine-generated content published in public environments and forbids military use.",
    "The user indemnifies MiniMax against losses arising from a breach of the license.",
)
#: `commercial_allowed` in this package means: the published license lets ANY user use the
#: model commercially without a separate agreement. This license requires MiniMax's
#: authorization above USD 20M yearly revenue, so it is False here (as for the Stability AI
#: Community License, which requires an enterprise license above USD 1M); smaller users may
#: use it commercially under LICENSE_CONDITIONS.
COMMERCIAL_ALLOWED = False

DOWNLOAD_GB = 28.6
#: Download size of each pre-quantized MLX package.
PACKAGE_DOWNLOAD_GB = {"AbstractFramework/minimax-music3-8bit": 12.6, "AbstractFramework/minimax-music3-4bit": 9.6}
#: Lyrics guidance measured on real weights: three lines of lyrics in a 60 s request were
#: sung in the first ~35 s, then the model filled the rest with wordless syllables.
LYRICS_GUIDANCE = "Size lyrics to the requested duration: roughly 1.5 to 2.5 sung words per second."

SAMPLE_RATE_HZ = contract.SAMPLE_RATE_HZ
MAX_DURATION_S = contract.MAX_DURATION_S
MAX_PROMPT_TOKENS = contract.MAX_PROMPT_TOKENS

RUNTIMES = ("auto", "mlx", "torch")
DEVICES = ("auto", "mlx", "cuda", "mps", "cpu")
#: auto (default): the runtime keeps every component resident when the device has room
#: and stages them otherwise, and reports which it chose and why.
MEMORY_MODES = ("auto", "resident", "staged")

# One MiniMax-Music3 load/unload/generation at a time in this PROCESS, across backend
# instances: each runtime holds 17 to 29 GB, and neither runtime is thread-safe, so two
# instances (e.g. two plugin owners) must queue instead of loading two models at once.
_PROCESS_LOCK = threading.RLock()

_OUT_OF_MEMORY = re.compile(
    r"out of memory|unable to allocate|insufficient memory|metal::malloc|cannot allocate memory|"
    r"failed to allocate|allocation .*failed",
    re.IGNORECASE,
)
_DTYPE_ALIASES = {
    "auto": "auto",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float32": "float32",
    "fp32": "float32",
}
_FLOAT16_NAMES = {"float16", "fp16", "half"}
LM_BITS = (8,)

_MODEL_ALIASES = {
    "minimax-music3": MODEL_ID,
    "minimax-music-3": MODEL_ID,
    "minimax": MODEL_ID,
    "music3": MODEL_ID,
    MODEL_ID.lower(): MODEL_ID,
    **{package.lower(): package for package in PACKAGE_MODEL_IDS},
    **{package.split("/", 1)[1].lower(): package for package in PACKAGE_MODEL_IDS},
}

_INSTALL_HINT = (
    "Install via: pip install 'abstractmusic[minimax-music3]' (torch: CUDA, MPS, CPU) "
    "or 'abstractmusic[minimax-music3-mlx]' (Apple silicon)."
)

# Request `extra` keys this backend maps onto the runtime settings.
_SETTING_EXTRAS = (
    "fm_guidance_scale",
    "ar_guidance_top_k",
    "ar_top_k",
    "ar_temperature",
    "depth_guidance_scale",
    "depth_top_k",
    "depth_temperature",
)
# Typed request fields written into the caption as hints (the checkpoint's only channel).
_CAPTION_HINT_FIELDS = ("bpm", "keyscale", "timesignature", "positive_styles")
#: The typed request fields this backend uses; any other (negative styles) is refused by name.
_SUPPORTED_FIELDS = frozenset({"instrumental", *_CAPTION_HINT_FIELDS})
_ACCEPTED_EXTRAS = frozenset(
    {
        *_SETTING_EXTRAS,
        "seconds",
        "allow_early_end",
        "structure_fill",
        "silence_after_song_end",
        "fade_out_s",
    }
)
# An unknown key containing one of these words is a sampling setting this backend does
# not have; ignoring it would silently change what the caller asked for.
_SAMPLING_WORDS = (
    "step",
    "guidance",
    "cfg",
    "temperature",
    "top_k",
    "topk",
    "top_p",
    "topp",
    "sampler",
    "scheduler",
    "shift",
    "seed",
    "scale",
    "eta",
    "noise",
    "duration",
    "length",
    "penalty",
    "sample_rate",
    "frames",
)


class MiniMaxMusic3RequestError(MusicRequestError):
    """A request this model cannot run as asked (limits, unsupported or invalid settings)."""


class MiniMaxMusic3RuntimeError(AbstractMusicError):
    """A generation that ran and failed (numerical failure, no audio, missing weight files)."""


# Sung words per second of song. Measured on real weights: dense lyrics are sung at about
# 1.5 to 2.5 words per second overall (intro and instrumental passages included).
LYRICS_WORDS_PER_SECOND = (1.5, 2.5)
#: Above this many sung words per requested second the song (which has the requested
#: length) ends before the lyrics do.
MAX_SUNG_WORDS_PER_SECOND = 3.5


class MiniMaxMusic3Warning(MusicRequestWarning):
    """Something about a MiniMax-Music3 request the caller should know before a long
    generation: lyrics too short or too long for the duration, nothing to sing, a
    prompt that disagrees with an explicit value, lyrics dropped for an instrumental.

    Emitted with `warnings.warn` before generation starts (filter it with
    ``warnings.filterwarnings("ignore", category=MiniMaxMusic3Warning)``); the same
    text is in the result metadata ``notes`` and its code in ``warnings``. The CLI
    prints each as a ``NOTE:`` line.
    """


# Script classes for counting sung words (see `count_sung_words`).
_IDEOGRAPHIC = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")  # kana, CJK
_UNSPACED_SYLLABIC = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u0f00-\u0fff]")  # Thai, Lao, Myanmar, Khmer, Tibetan
_WORD_JOINERS = "'\u2019\u02bc-"


def _without_tags_and_cues(text: str) -> str:
    """Replace each `[...]` tag and `(...)` cue (spanning lines or not) with a space.

    One pass: every closing bracket is searched for at most once beyond the current
    position, and once none is left no further search is made, so the cost stays linear
    even for 100 KB of unmatched brackets.
    """

    out: List[str] = []
    exhausted = {"]": False, ")": False}
    index, length = 0, len(text)
    while index < length:
        char = text[index]
        if char in "[(":
            closing = "]" if char == "[" else ")"
            end = -1 if exhausted[closing] else text.find(closing, index + 1)
            if end < 0:
                exhausted[closing] = True
                out.append(char)
                index += 1
                continue
            out.append(" ")
            index = end + 1
            continue
        out.append(char)
        index += 1
    return "".join(out)


def count_sung_words(lyrics: Optional[str]) -> int:
    """Words the lyrics ask the model to sing. One rule per script class:

    * Not sung: section tags ``[verse]`` and parenthetical cues ``(instrumental)``,
      even when the parentheses span lines.
    * Spaced scripts (Latin, Cyrillic, Greek, Arabic, Hebrew, Devanagari and other
      Indic scripts, Hangul): a word is a run of letters and combining marks (so
      Devanagari vowel signs stay inside their word), joined across apostrophes and
      inner hyphens ("don't", "rock'n'roll", "J'ai", "l'âme" are one word each).
    * Numbers are sung: each run of digits is one word.
    * Chinese and Japanese (ideographs and kana, written without spaces): two
      characters count as one word.
    * Thai, Lao, Myanmar, Khmer, Tibetan (written without spaces): three letters count
      as one word (an approximation; combining vowel and tone marks are not counted).
    * Emoji, punctuation and symbols are not words.
    """

    import unicodedata

    text = _without_tags_and_cues(str(lyrics or ""))
    ideographic = len(_IDEOGRAPHIC.findall(text))
    unspaced = sum(1 for ch in _UNSPACED_SYLLABIC.findall(text) if unicodedata.category(ch).startswith("L"))
    text = _UNSPACED_SYLLABIC.sub(" ", _IDEOGRAPHIC.sub(" ", text))
    words = 0
    in_word = False
    for index, ch in enumerate(text):
        category = unicodedata.category(ch)
        letter = category[0] in {"L", "M"} or category == "Nd"
        if letter:
            if not in_word:
                words += 1
            in_word = True
        elif ch in _WORD_JOINERS and in_word:
            following = text[index + 1] if index + 1 < len(text) else ""
            in_word = bool(following) and (unicodedata.category(following)[0] in {"L", "M"})
            if not in_word:
                continue
        else:
            in_word = False
    return int(round(words + ideographic / 2.0 + unspaced / 3.0))


def lyrics_are_short(lyrics: Optional[str], duration_s: float) -> bool:
    """Fewer sung words than seconds (and at least one): the "too few words" condition."""

    words = count_sung_words(lyrics) if lyrics else 0
    return 0 < words < float(duration_s)


# Measured on real weights through the CLI (30 s clips, MLX): a requested bpm landed
# within 5% on 1 of 12 clips (70/100/130/160 bpm x 3 seeds) and within 10% on 2 of 12;
# guidance 2.5 did not fix it. Key requests: 6 of 8 exact.
TEMPO_HINT_NOTE = (
    "MiniMax-Music3 treats a tempo request as a hint: in measurements only about one clip in ten landed within 5% "
    "of the requested bpm. If the tempo matters, generate several seeds and keep the one that fits."
)


def _hint_values(request: AudioGenerationRequest) -> Dict[str, Any]:
    """The typed request fields the caption hints are written from."""

    return {name: getattr(request, name, None) for name in _CAPTION_HINT_FIELDS}


def _tempo_was_requested(prompt: str, extra: Mapping[str, Any]) -> bool:
    """An explicit bpm: the `bpm` field, or a bpm the prompt states unambiguously ("92 bpm")."""

    from ..prompt_planner import stated_facts

    bpm = extra.get("bpm")
    if bpm is not None and not (isinstance(bpm, str) and not bpm.strip()):
        return True
    return bool(stated_facts(prompt)["bpm"])


def lyrics_duration_notes(
    lyrics: Optional[str],
    duration_s: float,
    *,
    allow_early_end: bool = False,
    structure_fill: Optional[Sequence[str]] = None,
    fill_capped: bool = False,
    short_note: bool = True,
    suggest_fill: bool = True,
) -> List[Tuple[str, str]]:
    """(code, sentence) pairs for lyrics that do not fit the requested length.

    Too few words: with `structure_fill` (the sections added) the note says
    instrumental sections were added around the unchanged words; without it, that the
    song is likely to end before the requested length, leaving silence (measured: 21%
    and 64% of a 90 s clip dead after 19 words). Too many (over 3.5 per second): the
    song ends before the lyrics do. No words at all: nothing is sung. `lyrics` is the
    user's lyrics; pass None for an instrumental request. `suggest_fill=False` leaves the
    structure fill out of the advice (it was on but could not be used).
    """

    if lyrics is None or not str(lyrics).strip():
        return []
    words = count_sung_words(lyrics)
    seconds = float(duration_s)
    low, high = (int(round(seconds * rate)) for rate in LYRICS_WORDS_PER_SECOND)
    if words == 0:
        return [(
            "lyrics_have_nothing_to_sing",
            "The lyrics contain no words to sing (only section tags, cues in parentheses or symbols): the song will "
            "be instrumental or wordless. Add sung lines, or ask for an instrumental.",
        )]
    if words > seconds * MAX_SUNG_WORDS_PER_SECOND:
        fit = int(seconds * MAX_SUNG_WORDS_PER_SECOND)
        return [(
            "lyrics_long_for_duration",
            f"The lyrics have {words} sung words for a {seconds:g} s song; at most about {fit} fit that length "
            f"(about {low} to {high} is comfortable). The song ends at {seconds:g} s, before the lyrics do: shorten "
            f"the lyrics or raise the duration (at most {MAX_DURATION_S:g} s).",
        )]
    if allow_early_end or words >= seconds:
        return []
    if not structure_fill and not short_note:
        return []
    if structure_fill:
        return [(
            "lyrics_short_structure_filled",
            f"The lyrics have {words} sung words for a {seconds:g} s song; about {low} to {high} words would fill "
            f"that length with singing. Instrumental sections ({', '.join(structure_fill)}) were added around your "
            f"words to fill {seconds:g} s; your words are unchanged. "
            + (
                f"The lyrics are very short for {seconds:g} s: the fill is capped at {MAX_FILL_SECTIONS} added "
                "instrumental and solo sections (plus the intro and outro), so the song may end early; the rest "
                "is then faded to silence. "
                if fill_capped
                else ""
            )
            + "Turn this off with structure_fill=False (CLI: --no-structure-fill).",
        )]
    return [(
        "lyrics_short_for_duration",
        f"The lyrics have {words} sung words for a {seconds:g} s song; about {low} to {high} words fill that length. "
        f"The song is likely to end before {seconds:g} s, leaving silence after it. Add lyrics, shorten the "
        + ("duration, keep structure_fill on (CLI: --structure-fill), " if suggest_fill else "duration, ")
        + "or pass allow_early_end=True (CLI: --allow-early-end) to let the model end the song.",
    )]


def lyrics_duration_note(lyrics: Optional[str], duration_s: float, *, allow_early_end: bool = False) -> Optional[str]:
    """The first of `lyrics_duration_notes` as one sentence, or None."""

    notes = lyrics_duration_notes(lyrics, duration_s, allow_early_end=allow_early_end)
    return notes[0][1] if notes else None


# --- tail handling: structure fill, end-of-song safety net, fade at the cut ---------
#
# Measured on real weights (owner's caption, 19 words in three lines, 90 s, two seeds):
# the lyrics as given left 21% and 64% of the clip silent (the song ended at 69 s and
# 34 s); the same lines wrapped in instrumental sections played to the cut with every
# word sung once and no end signal. That layout was intro + the user's two sections (3
# lines) + one [instrumental] + one [solo] + outro. Played section timings, measured:
#: Seconds one sung lyric line takes (measured about 4.5 s per line, 1.6 to 2.0 words/s).
SECONDS_PER_SUNG_LINE = 4.5
#: Seconds before the first sung word (measured played intro: median 13 s, 10 to 23 s).
INTRO_SECONDS = 14.0
#: Seconds one added [instrumental], [solo] or [outro] section carries. Measured at 180 s
#: (owner's 19 words, intro + 6 middle + outro): the 8 added sections carried about 117 s
#: of non-sung music, about 15 s each, and the song still ended at 146.8 s. (An earlier
#: 19 s figure came from one 90 s clip.)
FILL_SECTION_SECONDS = 15.0
#: Seconds an added [outro] carries (counted in the estimate like the middle sections).
OUTRO_SECONDS = 15.0
#: At most this many sections added after the lyrics (plus the outro): the largest fill
#: heard to keep every word sung. Measured at 180 s: with sections inserted between the
#: user's verse and chorus (ten in all) the chorus was not sung on either seed (word
#: recall 0.74 and 0.68), while the earlier fill with nothing between the user's sections
#: sang every word. Beyond the cap the note says the song may end before the duration and
#: the safety net silences whatever follows the model's end of the song.
MAX_FILL_SECTIONS = 6
_FILL_CUE = "(instrumental)"


#: Section tags that start a new section for placement. Any other bracketed tag (a
#: performance cue such as [whispered]) stays inside its section: nothing is inserted next to it.
SECTION_BOUNDARY_KINDS = frozenset({"intro", "verse", "pre-chorus", "chorus", "post-chorus", "bridge", "outro"})
#: The user laid the song out: their own instrumental passages turn the fill off.
_INSTRUMENTAL_KINDS = frozenset({"instrumental", "solo"})
_INSTRUMENTAL_TAG_WORDS = re.compile(r"^\s*(?:interlude|break|instrumental break|instrumental|solo)\b", re.IGNORECASE)
_INSTRUMENTAL_CUE_LINE = re.compile(
    r"^\s*\([^()\n]*\b(?:instrumental|inst|solo|interlude|break)\b[^()\n]*\)\s*$", re.IGNORECASE
)
#: Room the fill needs: at least an intro and an outro.
FILL_MIN_ROOM_S = INTRO_SECONDS + OUTRO_SECONDS


def _tag_lines(lyrics: str):
    from ..prompt_planner import _TAG_RE

    for line in str(lyrics).split("\n"):
        stripped = line.strip()
        if stripped and not _TAG_RE.sub("", stripped).strip():
            match = _TAG_RE.search(stripped)
            yield line, stripped, (match.group(1) if match else "")
        else:
            yield line, None, None


def _lyric_sections(lyrics: str) -> List[Tuple[Optional[str], List[str]]]:
    """[(tag or None, lines)] in order; lines before the first section tag have tag None.

    Only `SECTION_BOUNDARY_KINDS` tags start a section; other tag lines are kept as lines
    of the section they are in.
    """

    from ..prompt_planner import _canonical_minimax_tag

    sections: List[Tuple[Optional[str], List[str]]] = []
    for line, stripped, first_tag in _tag_lines(lyrics):
        if stripped is not None and (_canonical_minimax_tag(first_tag) or "") in SECTION_BOUNDARY_KINDS:
            sections.append((stripped, []))
            continue
        if not sections:
            sections.append((None, []))
        sections[-1][1].append(line)
    return [(tag, lines) for tag, lines in sections if tag is not None or any(l.strip() for l in lines)]


def _section_kind(tag: Optional[str]) -> str:
    from ..prompt_planner import _TAG_RE, _canonical_minimax_tag

    if not tag:
        return ""
    match = _TAG_RE.search(tag)
    return (_canonical_minimax_tag(match.group(1)) or "") if match else ""


def _has_unclosed_bracket(lyrics: str) -> bool:
    """A "[" with no "]" before the next "[" or the end of its line (linear scan)."""

    for line in str(lyrics).split("\n"):
        open_at = -1
        for char in line:
            if char == "[":
                if open_at >= 0:
                    return True
                open_at = 1
            elif char == "]":
                open_at = -1
        if open_at >= 0:
            return True
    return False


def _has_own_instrumental_structure(lyrics: str) -> bool:
    from ..prompt_planner import _canonical_minimax_tag

    for line, stripped, first_tag in _tag_lines(lyrics):
        if stripped is not None:
            if (_canonical_minimax_tag(first_tag) or "") in _INSTRUMENTAL_KINDS or _INSTRUMENTAL_TAG_WORDS.match(first_tag or ""):
                return True
        elif _INSTRUMENTAL_CUE_LINE.match(line):
            return True
    return False


def _sung_line_count(lyrics: str) -> int:
    return sum(1 for line, stripped, _tag in _tag_lines(lyrics) if stripped is None and count_sung_words(line) > 0)


def structure_fill_room_s(lyrics: str, duration_s: float) -> float:
    """Seconds left after the lyrics as written: sung lines x 4.5 s plus the user's own
    intro (14 s) and outro (15 s) sections, if any."""

    sections = _lyric_sections(lyrics)
    estimate = _sung_line_count(lyrics) * SECONDS_PER_SUNG_LINE
    kinds = [_section_kind(tag) for tag, _lines in sections]
    estimate += INTRO_SECONDS * kinds.count("intro") + OUTRO_SECONDS * kinds.count("outro")
    return float(duration_s) - estimate


def structure_fill_skip_reason(lyrics: str, duration_s: float) -> Optional[str]:
    """Why short lyrics must go as written (None: the fill may be applied)."""

    if structure_fill_room_s(lyrics, duration_s) < FILL_MIN_ROOM_S:
        return "the lyrics leave no room for an added intro and outro"
    if _has_own_instrumental_structure(lyrics):
        return "lyrics already contain instrumental sections"
    if _has_unclosed_bracket(lyrics):
        return "lyrics contain an unclosed ["
    return None


def _structure_fill_size(lyrics: str, duration_s: float) -> Tuple[List[Tuple[Optional[str], List[str]]], bool, bool, int, bool]:
    """(sections, has_intro, has_outro, middle sections, capped)."""

    sections = _lyric_sections(lyrics)
    sung_lines = _sung_line_count(lyrics)
    has_intro = bool(sections) and _section_kind(sections[0][0]) == "intro"
    has_outro = bool(sections) and _section_kind(sections[-1][0]) == "outro"
    estimate = sung_lines * SECONDS_PER_SUNG_LINE
    estimate += 0.0 if has_intro else INTRO_SECONDS
    estimate += 0.0 if has_outro else OUTRO_SECONDS
    # Round UP, so the estimate reaches the duration. The two errors are not symmetric:
    # too many sections and the song is cut at the requested length (with the short
    # fade at the cut, fine); too few and the model ends the song early, leaving silence.
    middle = max(0, math.ceil((float(duration_s) - estimate) / FILL_SECTION_SECONDS - 1e-9))
    capped = middle > MAX_FILL_SECTIONS
    return sections, has_intro, has_outro, min(middle, MAX_FILL_SECTIONS), capped


def structure_fill_capped(lyrics: str, duration_s: float) -> bool:
    """True when the lyrics are so short that the fill hit `MAX_FILL_SECTIONS`."""

    return _structure_fill_size(lyrics, duration_s)[4]


def structure_fill_plan(lyrics: str, duration_s: float) -> Tuple[str, List[str]]:
    """(lyrics to send, labels of the sections added) for short lyrics.

    The user's lyrics stay together exactly as written, as one block: their lines are
    never changed, repeated or reordered, and nothing is ever inserted between two of
    their sections (measured: sections inserted between a verse and its chorus cost the
    chorus). Added sections, each ``[tag]`` + ``(instrumental)``, go only before the
    block (``[intro]``, unless the lyrics open with an intro) and after it
    (``[instrumental]`` and ``[solo]`` alternating, then ``[outro]`` unless the lyrics end
    with an outro; a user's own outro stays last, with the added sections before it):

        estimate = sung lines x 4.5 s + intro 14 s + outro 15 s + 15 s per added section,
        added sections = the smallest count whose estimate reaches the duration, at most 6.
    """

    sections, has_intro, has_outro, middle, _capped = _structure_fill_size(lyrics, duration_s)
    user_lines = [line.rstrip() for line in str(lyrics).split("\n")]
    closing: List[str] = []
    if has_outro:
        # The user's own outro stays last: added sections go before it.
        outro_tag, outro_lines = sections[-1]
        start = max(i for i, line in enumerate(user_lines) if line.strip() == outro_tag)
        user_lines, closing = user_lines[:start], user_lines[start:]
    labels = ["instrumental" if i % 2 == 0 else "solo" for i in range(middle)]

    def _block(label: str) -> List[str]:
        return [f"[{label}]", _FILL_CUE]

    out: List[str] = []
    added: List[str] = []
    if not has_intro:
        out += _block("intro")
        added.append("intro")
    out += user_lines  # one contiguous block, blank lines included
    for label in labels:
        out += _block(label)
        added.append(label)
    if closing:
        out += closing
    else:
        out += _block("outro")
        added.append("outro")
    text = "\n".join(out).strip("\n")
    return text, added


#: The persistent end-of-song rule, measured: the first frame where the end-of-song
#: probability is >= 0.5 and at least 10% of the following 5 s of frames are too
#: (65.0 s and 34.7 s against measured music ends of 69.2 s and 34.1 s; it never fired
#: on six filled clips, and a single spike that does not persist is ignored).
END_PROBABILITY_THRESHOLD = 0.5
END_PERSIST_WINDOW_S = 5.0
END_PERSIST_FRACTION = 0.10
#: The safety net acts only when the song ends this long before the clip does.
END_MIN_TAIL_S = 2.0
#: Fade from the end signal to digital silence (shorter when less time is left).
END_FADE_S = 4.0
#: The fade at the cut when none is configured (capped at a quarter of the clip).
DEFAULT_FADE_OUT_S = 1.0
#: More than this share of the clip silenced: the take is mostly silent.
MOSTLY_SILENT_FRACTION = 0.5


def persistent_end_frame(probabilities: Any, *, frame_rate_hz: float = contract.FRAME_RATE_HZ) -> Optional[int]:
    """First frame of the persistent end-of-song signal, or None."""

    import numpy as np  # type: ignore

    values = np.asarray(probabilities if probabilities is not None else [], dtype=np.float64).ravel()
    if values.size == 0:
        return None
    high = values >= END_PROBABILITY_THRESHOLD
    window = max(1, int(round(END_PERSIST_WINDOW_S * frame_rate_hz)))
    # following[i] = how many of frames i+1 .. i+window are high (prefix sums: linear).
    prefix = np.concatenate([[0], np.cumsum(high, dtype=np.int64)])
    for index in np.flatnonzero(high):
        stop = min(values.size, index + 1 + window)
        available = stop - (index + 1)
        if available <= 0:
            continue
        if (prefix[stop] - prefix[index + 1]) >= END_PERSIST_FRACTION * available:
            return int(index)
    return None


def _cosine_fade(length: int) -> Any:
    """Monotone 1 -> 0 over `length` samples (half cosine), last sample exactly 0."""

    import numpy as np  # type: ignore

    if length <= 1:
        return np.zeros(max(0, length), dtype=np.float32)
    position = np.arange(length, dtype=np.float64) / (length - 1)
    return (0.5 * (1.0 + np.cos(np.pi * position))).astype(np.float32)


def silence_after(audio: Any, start_sample: int, fade_samples: int) -> Any:
    """Copy of `audio` (channels, samples): untouched before `start_sample`, faded to zero
    over `fade_samples`, exactly zero after."""

    import numpy as np  # type: ignore

    out = np.array(audio, dtype=np.float32, copy=True)
    total = out.shape[-1]
    start = max(0, min(int(start_sample), total))
    stop = min(total, start + int(fade_samples))
    if stop > start:
        out[..., start:stop] *= _cosine_fade(int(fade_samples))[: stop - start]
    out[..., stop:] = 0.0
    return out


def fade_out_end(audio: Any, fade_samples: int) -> Any:
    """Copy of `audio` with its last `fade_samples` faded to zero (last sample 0)."""

    import numpy as np  # type: ignore

    out = np.array(audio, dtype=np.float32, copy=True)
    count = min(int(fade_samples), out.shape[-1])
    if count > 0:
        out[..., -count:] *= _cosine_fade(count)
    return out


def _prompt_asks_for_a_voice(caption: str) -> bool:
    from ..prompt_planner import asks_for_a_voice

    return asks_for_a_voice(caption)


def runtime_duration_s(duration_s: float) -> float:
    """The duration to ask a runtime for so its output covers `duration_s` exactly.

    A runtime renders whole 40 ms frames and its decode windows end on latent
    boundaries, so some lengths (5 s among them) come out a few milliseconds short.
    This rounds the request up to the smallest frame count whose audio covers the
    requested sample count; the backend then cuts the result to that count.
    """

    target = contract.target_samples(duration_s)
    frames = contract.frames_for_duration(duration_s)
    while frames < contract.MAX_AUDIO_FRAMES and contract.expected_samples(frames) < target:
        frames += 1
    return frames / contract.FRAME_RATE_HZ


def _as_bool(name: str, raw: Any, default: bool) -> bool:
    if raw is None:
        return bool(default)
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    raise MiniMaxMusic3RequestError(f"{name} must be true or false, got {raw!r}.")


def default_model_id(
    runtime: Any = "auto", device: Any = "auto", dtype: Any = "auto", lm_bits: Any = None
) -> Tuple[str, str]:
    """`(model id, why)` for a request that names no model.

    The 8-bit MLX package wherever it can run as asked: the MLX runtime (Apple silicon),
    its own widths, bfloat16. The published weights when the settings need them: the torch
    runtime or a torch device, `lm_bits`, a float32 dtype, or a machine without MLX. A
    named model is never replaced by this rule; the resolved `model_id` says which case
    applied (the result reports it).
    """

    from ..errors import OptionalDependencyMissingError
    from ..runtimes.minimax_music3 import _is_apple_silicon, select_runtime

    wanted = str(runtime or "auto").strip().lower()
    dev = str(device or "auto").strip().lower()
    dtype_name = str(dtype or "auto").strip().lower()
    if wanted == "torch":
        return MODEL_ID, "default for the torch runtime (the 8-bit package is for MLX)"
    if dev not in {"auto", "mlx", "gpu"}:
        return MODEL_ID, f"default for device {dev} (a torch device; the 8-bit package is for MLX)"
    if lm_bits is not None:
        return MODEL_ID, "default with lm_bits (load-time quantization applies to the published weights)"
    if dtype_name not in {"auto", "bfloat16", "bf16"}:
        return MODEL_ID, f"default with dtype {dtype_name} (the 8-bit package computes in bfloat16)"
    try:
        chosen = select_runtime(wanted, dev)[0]
    except OptionalDependencyMissingError:
        chosen = "mlx" if _is_apple_silicon() else "torch"  # the load then reports the missing runtime
    if chosen == "mlx":
        return DEFAULT_PACKAGE_ID, "default for the MLX runtime (8-bit package)"
    return MODEL_ID, "default for the torch runtime (the 8-bit package is for MLX)"


def _canonical_model_id(value: Any) -> str:
    """Return the canonical repository id, or a local snapshot directory as given."""

    raw = str(value or "").strip()
    if not raw:
        return default_model_id()[0]
    aliased = _MODEL_ALIASES.get(raw.lower())
    if aliased:
        return aliased
    from ..runtimes.minimax_music3.weights import is_snapshot_dir

    if is_snapshot_dir(raw):
        return str(Path(raw).expanduser())
    repo_id = require_hf_repo_id(raw, field_name="model_id")
    if repo_id != MODEL_ID:
        raise ValueError(
            f"MiniMaxMusic3Backend runs {MODEL_ID}, its MLX packages {', '.join(PACKAGE_MODEL_IDS)}, or a local "
            f"directory holding the component folders; got {repo_id!r}."
        )
    return repo_id


def _refuse_for_package(what: str, *, runtime: str, device: str, dtype: str, lm_bits: Any) -> None:
    """A pre-quantized MLX package fixes its runtime, widths and dtype: refuse what contradicts it."""

    if runtime == "torch" or device not in {"auto", "mlx"}:
        named = f"runtime={runtime!r}" if runtime == "torch" else f"device={device!r}"
        raise ValueError(
            f"{what} is a pre-quantized package for the MLX runtime (Apple silicon); {named} needs the torch "
            f"runtime, which reads the published weights only. Use runtime='mlx' (CLI: --runtime mlx), or "
            f"model {MODEL_ID} for torch."
        )
    if lm_bits is not None:
        raise ValueError(f"lm_bits={lm_bits!r} does not apply to {what}: the package's widths are fixed. Omit lm_bits.")
    if dtype not in {"auto", "bfloat16"}:
        raise ValueError(
            f"dtype={dtype!r} does not apply to {what}: the package computes in bfloat16. Use auto or bfloat16, "
            f"or model {MODEL_ID} for another dtype."
        )


def _hf_token() -> Optional[str]:
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(key)
        if value and str(value).strip():
            return str(value).strip()
    return None


def _create_runtime(snapshot_dir: Any, **kwargs: Any) -> Any:
    from ..runtimes.minimax_music3 import create_runtime

    return create_runtime(snapshot_dir, **kwargs)


def _load_tokenizer(snapshot_dir: Any) -> Any:
    from ..runtimes.minimax_music3.weights import load_tokenizer

    return load_tokenizer(snapshot_dir)


@dataclass(frozen=True)
class MiniMaxMusic3BackendConfig:
    #: Hugging Face repository id (MiniMaxAI/MiniMax-Music3 or one of its MLX packages) or a
    #: local directory laid out like the repository. None (default): `default_model_id`
    #: decides from the runtime settings: the 8-bit MLX package where it can run, else the
    #: published weights; the resolved `model_id` says which.
    model_id: Optional[str] = None
    #: "configured", or the reason the default was chosen (set by __post_init__); named in the
    #: weights-missing message. Not a result key: a result's `model_id_source` is the manager's.
    model_id_source: str = field(default="", init=False, compare=False)
    #: auto (MLX on Apple silicon when installed, else torch) | mlx | torch
    runtime: str = "auto"
    #: auto | cuda | mps | cpu (torch runtime); MLX always runs on the Apple GPU.
    device: str = "auto"
    #: auto | bfloat16 | float32 (the runtime picks per component and device on auto).
    #: float16 is refused: it produced NaN in the vocoder on Apple GPUs.
    dtype: str = "auto"
    #: Default length of a generated song, in seconds (a request's `duration_s` overrides it).
    duration_s: float = 30.0
    #: False (default): the result has the requested length. True: the model may end the
    #: song where it decides the song is over, so the result can be shorter.
    allow_early_end: bool = False
    #: Short lyrics (fewer sung words than seconds), sung, fixed length: wrap the user's
    #: unchanged lines in instrumental sections sized to the duration (see
    #: `structure_fill_plan`). False: the lyrics go as written.
    structure_fill: bool = True
    #: When the model's end-of-song signal persists more than 2 s before the end of the
    #: clip, fade to silence over 4 s from there (the length does not change).
    silence_after_song_end: bool = True
    #: Fade-out over the last seconds of a clip cut at the requested length (0 = none).
    #: None (default): 1 s, and never more than a quarter of the clip. An explicit value
    #: must lie between 0 and the clip length.
    fade_out_s: Optional[float] = None
    local_files_only: bool = True
    cache_dir: Optional[str] = None
    revision: Optional[str] = None
    #: auto (default): resident when the device has room, staged otherwise (the runtime
    #: reports the choice and the reason). resident: every component stays in memory
    #: (fastest for repeated calls); staged: components are loaded per stage and released
    #: after it (same audio, lower peak memory, a few seconds of extra loading per call).
    memory_mode: str = "auto"
    #: Flow-matching steps (`num_inference_steps` overrides per request).
    num_inference_steps: int = contract.FM_STEPS
    #: Autoregressive (prompt-adherence) guidance (`guidance_scale` overrides per request).
    guidance_scale: float = contract.AR_GUIDANCE_SCALE
    fm_guidance_scale: float = contract.FM_GUIDANCE_SCALE
    ar_guidance_top_k: int = contract.AR_GUIDANCE_TOP_K
    ar_top_k: int = contract.AR_TOP_K
    ar_temperature: float = 1.0
    #: Language-model weight quantization, passed to the runtime as `lm_bits` when set:
    #: None or 8 (MLX runtime only; 4 bits measured a 21% logit error and is refused).
    lm_bits: Optional[int] = None
    #: Further opaque keyword options for the runtime constructor.
    runtime_options: Optional[Mapping[str, Any]] = None
    #: Build the runtime: `factory(snapshot_dir, runtime=, device=, dtype=, **options)`.
    #: Default: `abstractmusic.runtimes.minimax_music3.create_runtime`. Tests and
    #: embedders inject their own here.
    runtime_factory: Optional[Callable[..., Any]] = None
    #: progress(stage, done, total) for the ar/flow/vocoder stages.
    progress: Optional[Callable[[str, int, int], None]] = None
    #: Called with {"caption", "lyrics", "settings"} right before the runtime generates:
    #: the exact text the model receives (the CLI's --print-plan prints it).
    before_generate: Optional[Callable[[Dict[str, Any]], None]] = None

    def __post_init__(self) -> None:
        runtime = str(self.runtime or "auto").strip().lower()
        if runtime not in RUNTIMES:
            raise ValueError(f"runtime must be one of {', '.join(RUNTIMES)}; got {self.runtime!r}.")
        object.__setattr__(self, "runtime", runtime)
        device = str(self.device or "auto").strip().lower()
        if device not in DEVICES and not re.fullmatch(r"cuda:\d+", device):
            raise ValueError(f"device must be one of {', '.join(DEVICES)} (or cuda:N); got {self.device!r}.")
        if runtime == "mlx" and device not in {"auto", "mlx"}:
            raise ValueError(f"The MLX runtime runs on the Apple GPU; device={self.device!r} needs runtime='torch'.")
        object.__setattr__(self, "device", device)
        dtype_name = str(self.dtype or "auto").strip().lower()
        if dtype_name in _FLOAT16_NAMES:
            raise ValueError(
                "MiniMax-Music3 refuses dtype float16: measured on real weights it produces NaN in the vocoder "
                "on Apple GPUs. Use auto, bfloat16 or float32."
            )
        dtype = _DTYPE_ALIASES.get(dtype_name)
        if dtype is None:
            raise ValueError(f"dtype must be one of auto, bfloat16, float32; got {self.dtype!r}.")
        object.__setattr__(self, "dtype", dtype)
        if self.lm_bits is not None and (isinstance(self.lm_bits, bool) or self.lm_bits not in LM_BITS):
            raise ValueError(
                f"lm_bits must be None or 8, got {self.lm_bits!r} (4-bit language-model weights measured a 21% "
                "logit error)."
            )
        if str(self.model_id or "").strip():
            model_id, source = _canonical_model_id(self.model_id), "configured"
        else:
            model_id, source = default_model_id(runtime, device, dtype, self.lm_bits)
        object.__setattr__(self, "model_id", model_id)
        object.__setattr__(self, "model_id_source", source)
        if self.model_id in PACKAGE_MODEL_IDS:
            _refuse_for_package(self.model_id, runtime=runtime, device=device, dtype=dtype, lm_bits=self.lm_bits)
        mode = str(self.memory_mode or "auto").strip().lower()
        if mode not in MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {', '.join(MEMORY_MODES)}; got {self.memory_mode!r}.")
        object.__setattr__(self, "memory_mode", mode)
        duration = float(self.duration_s)
        if not (0 < duration <= MAX_DURATION_S):
            raise ValueError(f"duration_s must be in (0, {MAX_DURATION_S:g}] seconds; got {self.duration_s!r}.")
        fade = 0.0 if self.fade_out_s is None else float(self.fade_out_s)
        if not math.isfinite(fade) or fade < 0:
            raise ValueError(f"fade_out_s must be 0 (no fade) or a positive number of seconds; got {self.fade_out_s!r}.")


def _as_number(name: str, value: Any, kind: type) -> Any:
    if isinstance(value, bool):
        raise MiniMaxMusic3RequestError(f"{name} must be a number, got {value!r}.")
    if kind is int and isinstance(value, float) and not value.is_integer():
        raise MiniMaxMusic3RequestError(f"{name} must be a whole number, got {value!r}.")
    try:
        number = kind(value)
    except (TypeError, ValueError):
        raise MiniMaxMusic3RequestError(f"{name} must be a number, got {value!r}.") from None
    if kind is float and not math.isfinite(number):
        raise MiniMaxMusic3RequestError(f"{name} must be finite, got {value!r}.")
    return number


def _looks_like_sampling_setting(key: str) -> bool:
    lowered = str(key or "").strip().lower()
    return any(word in lowered for word in _SAMPLING_WORDS)


def _describe_instrumental(text: str) -> bool:
    """The text says the whole piece is instrumental ("an instrumental piece", "no vocals"),
    not merely "an instrumental break" or "no vocals in the intro"."""

    from ..prompt_planner import states_instrumental

    return states_instrumental(text)


def _caption_states_no_vocals(text: str) -> bool:
    return "Instrumental, no vocals" in text or "Vocals: none" in text


class MiniMaxMusic3Backend:
    """Local MiniMax-Music3 backend (songs with vocals or instrumentals, up to 6 min)."""

    backend_id = BACKEND_ID

    def __init__(self, *, config: Optional[MiniMaxMusic3BackendConfig] = None) -> None:
        self._config = config or MiniMaxMusic3BackendConfig()
        self._runtime: Any = None
        self._snapshot_dir: Optional[Path] = None
        self._tokenizer: Any = None
        self._tokenizer_unavailable = False
        # Neither runtime is thread-safe: one load/unload/generation at a time per backend.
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
            model_id=self._registry_id(),
            license=LICENSE_NAME,
            commercial_allowed=COMMERCIAL_ALLOWED,
            official_8bit_available=False,
            preferred_precision=(
                f"pre-quantized MLX package (~{self._download_gb():g} GB download), bfloat16 compute; Apple silicon only"
                if self._registry_id() != MODEL_ID
                else "bfloat16 weights (~28.6 GB download); measured peak memory 22 to 29 GB resident, ~17 GB staged; "
                "MLX on Apple silicon, torch on CUDA/MPS, CPU float32 is slow"
            ),
            model_capabilities=_registry_block(self._registry_id()),
            # Emitted by generate_audio itself, with the measured rate.
            own_request_notes=("tempo_request_is_a_hint",),
        )

    def list_provider_models(self, *, task: Optional[str] = None) -> Sequence[ProviderModelInfo]:
        if task is not None and task != "text_to_music":
            return ()
        packaged = self._registry_id() != MODEL_ID
        return (
            ProviderModelInfo(
                id=self._registry_id(),
                object="model",
                owned_by="AbstractFramework" if packaged else "MiniMaxAI",
                capabilities=("text_to_music",),
                raw={
                    "backend": self.backend_id,
                    "license": LICENSE_NAME,
                    "license_url": LICENSE_URL,
                    "commercial_allowed": COMMERCIAL_ALLOWED,
                    "license_conditions": list(LICENSE_CONDITIONS),
                    "lyrics_guidance": LYRICS_GUIDANCE,
                    "max_duration_s": float(MAX_DURATION_S),
                    "sample_rate_hz": int(SAMPLE_RATE_HZ),
                    "supports_lyrics": True,
                    "supports_vocals": True,
                    "supports_instrumental": True,
                    "download_gb": self._download_gb(),
                    **(
                        {"runtimes": {"mlx": ["apple-gpu"]}, "quantized_package_of": MODEL_ID}
                        if packaged
                        else {
                            "memory_gb": {"resident_mlx": 29, "resident_torch_mps": 22, "staged": 17, "cpu_float32": 51},
                            "runtimes": {"mlx": ["apple-gpu"], "torch": ["cuda", "mps", "cpu"]},
                        }
                    ),
                },
            ),
        )

    # ------------------------------------------------------------------ lifecycle

    def _check_runtime_installed(self) -> None:
        """Fail on a missing torch/MLX before touching the hub (no download for nothing)."""

        if self._config.runtime_factory is not None:
            return  # an injected runtime brings its own dependencies
        from ..errors import OptionalDependencyMissingError
        from ..runtimes.minimax_music3 import select_runtime

        try:
            select_runtime(self._config.runtime, self._config.device)
        except OptionalDependencyMissingError as e:
            raise OptionalDependencyMissingError(f"{e} {_INSTALL_HINT}") from e

    def _cache_location(self) -> str:
        if self._config.cache_dir:
            return str(Path(self._config.cache_dir).expanduser())
        from ..availability import hf_cache_root

        return str(hf_cache_root())

    def _resolve_snapshot(self) -> Path:
        """Locate the weights once per backend. Downloads only when the caller set
        `local_files_only=False` (CLI: an explicit --download)."""

        if self._snapshot_dir is not None:
            return self._snapshot_dir
        from ..runtimes.minimax_music3.weights import resolve_snapshot

        cfg = self._config
        try:
            path = resolve_snapshot(
                cfg.model_id,
                local_files_only=bool(cfg.local_files_only),
                cache_dir=cfg.cache_dir,
                revision=cfg.revision,
                token=_hf_token(),
            )
        except FileNotFoundError as e:  # includes huggingface_hub's LocalEntryNotFoundError
            if cfg.local_files_only:
                hint = (
                    f"Downloading them is ~{self._download_gb():g} GB into {self._cache_location()} and happens only when "
                    f"asked: {explicit_download_ways('minimax-music3', cfg.model_id)}."
                )
            else:
                hint = "Re-run with downloads allowed to fetch the remaining files."
            present = self._other_models_on_this_machine()
            if present:
                # Said, never used in its place: the caller chooses.
                hint += (
                    f" Complete on this machine: {', '.join(present)}; name one to use it "
                    f"(CLI: --model-id {present[0]}, Python: model_id='{present[0]}')."
                )
            chosen = "" if cfg.model_id_source == "configured" else f" ({cfg.model_id_source})"
            raise ModelWeightsMissingError(
                f"MiniMax-Music3 weights for {cfg.model_id}{chosen} are not complete on this machine: {e}. {hint}"
            ) from e
        self._snapshot_dir = Path(path)
        return self._snapshot_dir

    def _is_weight_file_error(self, exc: FileNotFoundError) -> bool:
        """True when a missing file is one of the model's weight files: the runtime's own
        "weight files are missing" error, or a path inside the resolved snapshot or the model
        cache. Any other missing file (an output path, a temporary file) is not a weights problem."""

        if str(exc).startswith("MiniMax Music 3 weight files are missing"):
            return True
        where = " ".join(str(x) for x in (getattr(exc, "filename", None), getattr(exc, "filename2", None), exc) if x)
        roots = [str(self._snapshot_dir)] if self._snapshot_dir is not None else []
        roots.append(self._cache_location())
        return any(root and root in where for root in roots)

    def _other_models_on_this_machine(self) -> List[str]:
        """The other MiniMax-Music3 models whose weights are complete in the cache (for an error message)."""

        from ..runtimes.minimax_music3.weights import resolve_snapshot

        cfg = self._config
        # A package is named only when it could run with the settings given (MLX, its own widths, bfloat16).
        packages_can_run = (
            cfg.runtime != "torch" and cfg.device in {"auto", "mlx"} and cfg.lm_bits is None and cfg.dtype in {"auto", "bfloat16"}
        )
        found: List[str] = []
        for model_id in (*(PACKAGE_MODEL_IDS if packages_can_run else ()), MODEL_ID):
            if model_id == self._config.model_id:
                continue
            try:
                resolve_snapshot(model_id, local_files_only=True, cache_dir=self._config.cache_dir)
            except Exception:
                continue
            found.append(model_id)
        return found

    def _registry_id(self) -> str:
        """The registry model this backend is configured for: a package id, else the published model
        (a local directory is reported as the published model; its runtime details say what it holds)."""

        return self._config.model_id if self._config.model_id in PACKAGE_MODEL_IDS else MODEL_ID

    def _download_gb(self) -> float:
        return PACKAGE_DOWNLOAD_GB.get(self._config.model_id, DOWNLOAD_GB)

    def _check_package(self, snapshot: Path) -> None:
        """What the weights on disk are must match what was asked: a package runs on MLX only,
        and a package id whose files are the published layout is not that package."""

        from ..runtimes.minimax_music3 import select_runtime
        from ..runtimes.minimax_music3.weights import package_record

        cfg = self._config
        record = package_record(snapshot)
        if record is None:
            if cfg.model_id in PACKAGE_MODEL_IDS:
                raise AbstractMusicError(
                    f"The files for {cfg.model_id} at {snapshot} are not a pre-quantized package "
                    "(language_model/config.json carries no package record). Download the package again."
                )
            return
        what = cfg.model_id if cfg.model_id in PACKAGE_MODEL_IDS else f"the package at {snapshot}"
        try:
            _refuse_for_package(what, runtime=cfg.runtime, device=cfg.device, dtype=cfg.dtype, lm_bits=cfg.lm_bits)
            if cfg.runtime_factory is None and select_runtime(cfg.runtime, cfg.device)[0] != "mlx":
                raise ValueError(
                    f"{what} is a pre-quantized package for the MLX runtime, which is not available here (it needs "
                    f"an Apple silicon Mac with 'abstractmusic[minimax-music3-mlx]'). Use model {MODEL_ID} with torch."
                )
        except ValueError as exc:
            raise MiniMaxMusic3RequestError(str(exc)) from exc

    def _runtime_options(self) -> Dict[str, Any]:
        cfg = self._config
        options: Dict[str, Any] = {"memory_mode": cfg.memory_mode}
        if cfg.lm_bits is not None:
            options["lm_bits"] = int(cfg.lm_bits)
        options.update(dict(cfg.runtime_options or {}))
        return options

    def _ensure_runtime(self) -> Any:
        if self._runtime is not None:
            return self._runtime
        cfg = self._config
        self._check_runtime_installed()
        snapshot = self._resolve_snapshot()
        self._check_package(snapshot)
        factory = cfg.runtime_factory or _create_runtime
        options = self._runtime_options()
        if cfg.runtime_factory is None and self._tokenizer is not None:
            # Both package runtimes accept the already-verified tokenizer.
            options.setdefault("tokenizer", self._tokenizer)
        with self._runtime_errors(starting=True):
            runtime = factory(
                snapshot,
                runtime=cfg.runtime,
                device=cfg.device,
                dtype=cfg.dtype,
                **options,
            )  # builds the runtime; its weights load on its first load() or generate()
        run_before_load(self)  # every refusal (request, weights, package, runtime options) is behind us
        self._runtime = runtime
        return self._runtime

    def set_before_load(self, callback: Any) -> None:
        """Called once just before this backend starts loading weights (see `run_before_load`)."""
        self._before_load = callback

    def loaded_state(self) -> Optional[Dict[str, Any]]:
        """What this backend holds in memory now, from its runtime (None: nothing kept). In
        staged memory mode the runtime keeps no component between generations: None."""
        runtime = self._runtime
        if runtime is None or not bool(getattr(runtime, "is_loaded", False)):
            return None
        try:
            info = dict(runtime.describe() or {})
        except Exception:
            info = {}
        held = info.get("resident_components") or info.get("loaded_components")
        if not held:
            return None
        out: Dict[str, Any] = {
            "model": self._config.model_id,
            "memory_mode": info.get("memory_mode"),
            "runtime": info.get("runtime"),
            "components": list(held),
        }
        active = info.get("active_memory_gb")
        if isinstance(active, (int, float)):
            out["active_memory_bytes"] = int(float(active) * 1e9)
            out["active_memory_scope"] = "process: every MLX array in this process, not this model alone"
        held_bytes = info.get("parameter_bytes")  # per resident component, from the loaded arrays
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

        backend = self
        cfg = self._config

        class _Translate:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, tb):
                if exc is None or isinstance(exc, AbstractMusicError):
                    return False
                if isinstance(exc, contract.PromptTooLongError):
                    raise backend._prompt_error(str(exc)) from exc
                if isinstance(exc, (contract.ReservedTokenError, TypeError)):
                    raise MiniMaxMusic3RequestError(str(exc)) from exc
                if isinstance(exc, contract.NumericalError):
                    raise MiniMaxMusic3RuntimeError(
                        f"{exc} (CLI: --dtype float32, or --device/--runtime to change where it runs.)"
                    ) from exc
                if isinstance(exc, contract.NoAudioGeneratedError):
                    raise MiniMaxMusic3RuntimeError(
                        f"{str(exc) or 'The model ended the song before producing any audio.'} Retry with another seed."
                    ) from exc
                if isinstance(exc, FileNotFoundError) and not backend._is_weight_file_error(exc):
                    raise MiniMaxMusic3RuntimeError(f"MiniMax-Music3 could not read a file it needs: {exc}") from exc
                if isinstance(exc, FileNotFoundError):
                    raise ModelWeightsMissingError(
                        f"MiniMax-Music3 weight files for {cfg.model_id} are missing or unreadable: {exc}. The download "
                        f"may be incomplete (~{backend._download_gb():g} GB into {backend._cache_location()}); ask for it "
                        f"again, explicitly: {explicit_download_ways('minimax-music3', cfg.model_id)}."
                    ) from exc
                if isinstance(exc, MemoryError) or (
                    isinstance(exc, RuntimeError) and _OUT_OF_MEMORY.search(str(exc))
                ):
                    raise MiniMaxMusic3RuntimeError(
                        f"MiniMax-Music3 ran out of memory ({type(exc).__name__}: {str(exc)[:200]}). "
                        "Next: memory_mode='staged' (CLI: --memory-mode staged), a shorter duration, or close other "
                        "programs using the GPU; measured peaks are 22 to 29 GB resident and about 17 GB staged."
                    ) from exc
                if starting and isinstance(exc, (RuntimeError, ValueError)):
                    raise MiniMaxMusic3RuntimeError(
                        f"Could not start the MiniMax-Music3 runtime (runtime={cfg.runtime}, device={cfg.device}, "
                        f"dtype={cfg.dtype}): {exc} Next: --device auto (or a device this machine has), or "
                        "--runtime mlx on Apple silicon."
                    ) from exc
                return False

        return _Translate()

    # ----------------------------------------------------------------- generation

    def _token_count(self, caption: str, lyrics: Optional[str]) -> Optional[int]:
        """Count prompt tokens before any weights load; None when the tokenizer is unavailable."""

        if self._tokenizer is None and not self._tokenizer_unavailable:
            # Unavailable (weights or `tokenizers` missing): the runtime reports that
            # itself, and validates the prompt again when it encodes it.
            try:
                snapshot = self._snapshot_dir
                if snapshot is not None and (snapshot / "tokenizer" / "tokenizer.json").is_file():
                    self._tokenizer = _load_tokenizer(snapshot)
                else:
                    self._tokenizer_unavailable = True
            except Exception:
                # Best-effort early check: an unreadable tokenizer is reported by the
                # runtime when it loads, with its own error.
                self._tokenizer_unavailable = True
        if self._tokenizer is None:
            return None
        try:
            return len(contract.encode_prompt(self._tokenizer, caption, lyrics))
        except contract.PromptTooLongError as e:
            raise self._prompt_error(str(e)) from e
        except (ValueError, TypeError) as e:
            # Reserved control tokens in user text, an empty description, a non-string field.
            raise MiniMaxMusic3RequestError(str(e)) from e

    @staticmethod
    def _prompt_error(message: str) -> MiniMaxMusic3RequestError:
        return MiniMaxMusic3RequestError(
            f"{message} The caption (music description) and the lyrics share this {MAX_PROMPT_TOKENS}-token budget: "
            "shorten the lyrics or the description, or split the song into shorter generations."
        )

    def _resolve_duration(self, request: AudioGenerationRequest, extra: Dict[str, Any]) -> float:
        values: List[Tuple[str, float]] = []
        for name, raw in (("duration_s", request.duration_s), ("seconds", extra.get("seconds"))):
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                continue
            values.append((name, _as_number(name, raw, float)))
        if len(values) == 2 and values[0][1] != values[1][1]:
            raise MiniMaxMusic3RequestError(
                f"seconds ({values[1][1]:g}) and duration_s ({values[0][1]:g}) disagree; send one."
            )
        duration = values[0][1] if values else float(self._config.duration_s)
        if duration <= 0:
            raise MiniMaxMusic3RequestError(f"duration_s must be positive, got {duration:g}.")
        if duration > MAX_DURATION_S:
            raise MiniMaxMusic3RequestError(
                f"MiniMax-Music3 generates at most {MAX_DURATION_S:g} s (6 min) per song; requested {duration:g} s. "
                "Ask for 360 s or less."
            )
        if duration * contract.FRAME_RATE_HZ < 1:
            raise MiniMaxMusic3RequestError(
                f"duration_s={duration:g} is shorter than one audio frame (1/{contract.FRAME_RATE_HZ:g} s)."
            )
        return duration

    def _settings(self, request: AudioGenerationRequest, extra: Dict[str, Any], duration_s: float, seed: int) -> MiniMaxMusic3Settings:
        cfg = self._config
        values: Dict[str, Any] = {
            "duration_s": runtime_duration_s(duration_s),
            "seed": seed,
            "fm_steps": cfg.num_inference_steps,
            "ar_guidance_scale": cfg.guidance_scale,
            "fm_guidance_scale": cfg.fm_guidance_scale,
            "ar_guidance_top_k": cfg.ar_guidance_top_k,
            "ar_top_k": cfg.ar_top_k,
            "ar_temperature": cfg.ar_temperature,
        }
        if request.num_inference_steps is not None:
            values["fm_steps"] = _as_number("num_inference_steps", request.num_inference_steps, int)
        if request.guidance_scale is not None:
            values["ar_guidance_scale"] = _as_number("guidance_scale", request.guidance_scale, float)
        values["allow_early_end"] = _as_bool("allow_early_end", extra.get("allow_early_end"), cfg.allow_early_end)
        integer_keys = {"ar_guidance_top_k", "ar_top_k", "depth_top_k"}
        for key in _SETTING_EXTRAS:
            raw = extra.get(key)
            if raw is None:
                continue
            values[key] = _as_number(key, raw, int if key in integer_keys else float)
        try:
            return MiniMaxMusic3Settings(**values).validate()
        except ValueError as e:
            raise MiniMaxMusic3RequestError(f"Invalid MiniMax-Music3 setting: {e}") from e

    @staticmethod
    def _caption_hints(
        caption: str, extra: Dict[str, Any], *, vocal_language: Optional[str] = None, sung: bool = True
    ) -> Tuple[str, List[str], List[Tuple[str, str]]]:
        """Write explicit bpm/key/time-signature/style/language requests into the caption.

        The checkpoint has no metadata inputs: its caption is the only channel. The
        explicit value is written once in the checkpoint's phrasing ("bpm is 92. key is
        E, and scale is minor. Electric Blues."; "The lyrics are sung in French."), on the
        Basic Attributes / Vocal Style line of a structured caption or as one more line of
        a free-text one. A value the caption already states is not repeated; a different
        value in the user's text is kept, the explicit one added, and the disagreement
        returned as a (code, message) conflict.
        """

        from ..prompt_planner import explicit_fact_hints, insert_caption_hints

        try:
            basic, vocal, conflicts = explicit_fact_hints(
                caption,
                bpm=extra.get("bpm"),
                keyscale=extra.get("keyscale"),
                timesignature=extra.get("timesignature"),
                styles=extra.get("positive_styles") or (),
                vocal_language=vocal_language if sung else None,
            )
        except ValueError as e:
            raise MiniMaxMusic3RequestError(str(e)) from e
        return insert_caption_hints(caption, basic, vocal), [*basic, *vocal], conflicts

    def generate_audio(self, request: AudioGenerationRequest) -> GeneratedAsset:
        with self._lock:
            return self._generate_locked(request)

    def _generate_locked(self, request: AudioGenerationRequest) -> GeneratedAsset:
        if request.negative_prompt:
            raise MiniMaxMusic3RequestError(
                "MiniMax-Music3 has no negative prompt; describe what you want in the prompt instead."
            )
        if str(request.format or "wav").strip().lower() != "wav":
            raise MiniMaxMusic3RequestError(f"MiniMax-Music3 writes WAV only; got format={request.format!r}.")
        if request.sample_rate is not None and int(request.sample_rate) != int(SAMPLE_RATE_HZ):
            raise MiniMaxMusic3RequestError(
                f"MiniMax-Music3 produces {SAMPLE_RATE_HZ} Hz audio; got sample_rate={request.sample_rate!r}. "
                "Omit sample_rate (or pass 44100) and resample downstream."
            )
        extra = dict(request.extra or {})
        if extra.get("min_duration_s") is not None:
            raise MiniMaxMusic3RequestError(
                "MiniMax-Music3 has one duration: duration_s is the length of the generated song, and "
                "min_duration_s is not a setting. Pass allow_early_end=True (CLI: --allow-early-end) to let the "
                "model end the song before duration_s."
            )
        # F9: a key this model does not read is an error, never dropped (a None value means
        # "not set": the CLI and the manager send unset keys). Shared helper with the backends.
        from ._request_checks import refuse_unknown_extra, refuse_unsupported_fields

        try:
            refuse_unknown_extra(extra, _ACCEPTED_EXTRAS, backend="MiniMax-Music3")
            refuse_unsupported_fields(request, _SUPPORTED_FIELDS, backend="MiniMax-Music3")
        except MusicRequestError as error:
            raise MiniMaxMusic3RequestError(str(error)) from None
        if request.composition_plan is not None:
            # The checkpoint reads [tag] lines in the lyrics and style hints in the caption: the
            # plan becomes those (and the length).
            from ..composition import apply_composition_plan

            try:
                request = apply_composition_plan(request, backend="MiniMax-Music3", styles_supported=True)
            except MusicRequestError as error:
                raise MiniMaxMusic3RequestError(str(error)) from None

        caption = str(request.prompt or "").strip()
        if not caption:
            raise MiniMaxMusic3RequestError("MiniMax-Music3 needs a music description (prompt).")
        # Field sizes first: nothing below (word counting, tokenizing) runs on oversized text.
        for name, text in (("music description", caption), ("lyrics", request.lyrics)):
            if isinstance(text, str) and len(text) > contract.MAX_FIELD_CHARS:
                raise self._prompt_error(
                    f"The {name} has {len(text)} characters; this package refuses a single field over "
                    f"{contract.MAX_FIELD_CHARS} characters."
                )
        from ..prompt_planner import is_auto_lyrics_value

        if is_auto_lyrics_value(request.lyrics):
            raise MiniMaxMusic3RequestError(
                f"lyrics={request.lyrics!r} asks for generated lyrics, which the text planner writes: pass "
                "auto_lyrics=True with planning (MusicManager.generate_audio(..., planning=True, auto_lyrics=True); "
                "CLI: --auto-lyrics), or write the lyrics. It is never sung as a word."
            )
        duration_s = self._resolve_duration(request, extra)
        requested_seed = _as_number("seed", request.seed, int) if request.seed is not None else None
        if requested_seed is not None and requested_seed < 0:
            raise MiniMaxMusic3RequestError(
                f"seed must be a whole number of at least 0, got {request.seed!r}; leave it unset for a random seed."
            )
        seed_was_random = requested_seed is None
        seed = secrets.randbelow(2**31 - 1) if seed_was_random else int(requested_seed)
        settings = self._settings(request, extra, duration_s, seed)

        # Lyrics: no lyrics, an instrumental marker, or instrumental=True -> instrumental.
        lyrics_in = request.lyrics if isinstance(request.lyrics, str) and request.lyrics.strip() else None
        from ..prompt_planner import canonicalize_minimax_music3_section_tags, is_instrumental_lyrics

        from ._request_checks import parse_bool

        try:
            instrumental_flag = bool(parse_bool(request.instrumental, field="instrumental", backend="MiniMax-Music3"))
        except MusicRequestError as error:
            raise MiniMaxMusic3RequestError(str(error)) from None
        instrumental = instrumental_flag or lyrics_in is None or is_instrumental_lyrics(lyrics_in)
        if instrumental_flag and lyrics_in is not None and not is_instrumental_lyrics(lyrics_in):
            # Never a dropped request field: the two contradict, the caller removes one.
            raise MiniMaxMusic3RequestError(
                "MiniMax-Music3: instrumental=True and lyrics were both given; the lyrics would not be sung. "
                "Remove one of the two: the lyrics (CLI: --lyrics/--lyrics-file) for an instrumental piece, or "
                "instrumental=True (CLI: --instrumental) to sing them."
            )
        if instrumental:
            lyrics = contract.INSTRUMENTAL_LYRICS
        else:
            # "[Verse] words" keeps the words: tags go on their own line before the
            # checkpoint's normalization, which drops text sharing a line with a tag.
            lyrics = canonicalize_minimax_music3_section_tags(contract.split_inline_section_tags(lyrics_in)).strip()

        # Things the caller should know before a long generation: (code, message),
        # emitted as MiniMaxMusic3Warning now and kept in the metadata.
        advisories: List[Tuple[str, str]] = []
        users_caption = caption
        caption_additions: List[str] = []
        hint_values = _hint_values(request)
        caption, hints, conflicts = self._caption_hints(
            caption, hint_values, vocal_language=request.vocal_language, sung=not instrumental
        )
        caption_additions.extend(hints)
        advisories.extend(conflicts)
        if _tempo_was_requested(users_caption, hint_values):
            advisories.append(("tempo_request_is_a_hint", TEMPO_HINT_NOTE))
        if instrumental and lyrics_in is None and not instrumental_flag and _prompt_asks_for_a_voice(users_caption):
            advisories.append((
                "no_lyrics_instrumental",
                "The prompt asks for a voice but no lyrics were given: MiniMax-Music3 sings only the lyrics it "
                "receives, so this is an instrumental request. Pass lyrics (CLI: --lyrics or --lyrics-file) or "
                "auto_lyrics=True (CLI: --auto-lyrics) for a song with vocals.",
            ))
        if not instrumental and _describe_instrumental(users_caption):
            advisories.append((
                "prompt_mentions_instrumental_explicit_lyrics_kept",
                "The prompt mentions an instrumental or no vocals, but lyrics were given: the lyrics are sung. Pass "
                "instrumental=True (CLI: --instrumental) for an instrumental piece.",
            ))
        # Tail handling switches (config defaults, per-request overrides).
        structure_fill_on = _as_bool("structure_fill", extra.get("structure_fill"), self._config.structure_fill)
        silence_on = _as_bool(
            "silence_after_song_end", extra.get("silence_after_song_end"), self._config.silence_after_song_end
        )
        if extra.get("fade_out_s") is not None:
            fade_s = _as_number("fade_out_s", extra.get("fade_out_s"), float)
        elif self._config.fade_out_s is not None:
            fade_s = float(self._config.fade_out_s)
        else:
            # The default fade: 1 s, never more than a quarter of the clip.
            fade_s = min(DEFAULT_FADE_OUT_S, float(duration_s) / 4.0)
        if fade_s < 0 or fade_s > duration_s:
            raise MiniMaxMusic3RequestError(
                f"fade_out_s must be between 0 (no fade) and the clip length ({duration_s:g} s); got {fade_s:g}."
            )
        lyrics_sent = lyrics
        structure_fill: List[str] = []
        fill_capped = False
        fill_skipped: Optional[str] = None
        short_note = False
        if not instrumental and not settings.allow_early_end and lyrics_are_short(lyrics, duration_s):
            # Gate: only where there is room for at least an intro and an outro, and only
            # when the user did not lay out instrumental passages of their own.
            fill_skipped = structure_fill_skip_reason(lyrics, duration_s)
            if fill_skipped is None and not structure_fill_on:
                fill_skipped = "switched off"
            if fill_skipped is None:
                lyrics_sent, structure_fill = structure_fill_plan(lyrics, duration_s)
                fill_capped = structure_fill_capped(lyrics, duration_s)
            # The "likely to end early" note only where the fill had room and was not used.
            short_note = fill_skipped in {"switched off", "lyrics contain an unclosed ["}
        if not instrumental:
            advisories.extend(
                lyrics_duration_notes(
                    lyrics,
                    duration_s,
                    allow_early_end=settings.allow_early_end,
                    structure_fill=structure_fill,
                    fill_capped=fill_capped,
                    short_note=short_note,
                    suggest_fill=fill_skipped == "switched off",
                )
            )
        if instrumental and not _caption_states_no_vocals(caption):
            caption = f"{caption.rstrip()}\nInstrumental, no vocals."
            caption_additions.append("Instrumental, no vocals.")

        ignored: Dict[str, Any] = {}  # every unread key is refused above (F9)

        # The "sections were added" note waits for the token budget: when the filled
        # lyrics do not fit, the fill is dropped and only the notes that are true remain.
        fill_note_codes = {"lyrics_short_structure_filled"}

        def _emit(notes: Sequence[Tuple[str, str]]) -> None:
            for code, message in notes:
                # Every request's note is delivered (not once per code location) and the
                # caller's filters still apply; turned into errors, it raises here, before
                # generation, and the generation lock is released by the `with` block.
                emit_request_warning(MiniMaxMusic3Warning(message, code))

        _emit([note for note in advisories if note[0] not in fill_note_codes])

        # Order matters: runtime dependencies, then the weights (once), then the prompt
        # budget, and only then the runtime that loads the weights.
        if self._runtime is None:
            self._check_runtime_installed()
            self._resolve_snapshot()

        def _drop_fill_for_budget() -> None:
            nonlocal lyrics_sent, structure_fill, fill_skipped, fill_capped
            lyrics_sent, structure_fill, fill_capped = lyrics, [], False
            fill_skipped = "the filled lyrics exceed the prompt's token budget"
            advisories[:] = [note for note in advisories if note[0] not in fill_note_codes]
            notes = [(
                "structure_fill_dropped_token_budget",
                f"With the added instrumental sections the prompt exceeds the {MAX_PROMPT_TOKENS}-token budget, so "
                "the lyrics are sent as written (no structure fill); the song may end before the requested length.",
            )]
            notes += lyrics_duration_notes(
                lyrics, duration_s, allow_early_end=settings.allow_early_end, suggest_fill=False
            )
            advisories.extend(notes)
            _emit(notes)

        try:
            prompt_tokens = self._token_count(caption, lyrics_sent)
        except MiniMaxMusic3RequestError as error:
            if not (structure_fill and isinstance(error.__cause__, contract.PromptTooLongError)):
                raise
            prompt_tokens = self._token_count(caption, lyrics)  # still too long: that error stands
            _drop_fill_for_budget()
        # Kept fill (or no local tokenizer: the runtime counts, below): its note now.
        _emit([note for note in advisories if note[0] in fill_note_codes])

        runtime = self._ensure_runtime()
        started = time.monotonic()

        def _announce() -> None:
            if self._config.before_generate is not None:
                self._config.before_generate({"caption": caption, "lyrics": lyrics_sent, "settings": settings})

        try:
            _announce()
            with self._runtime_errors():
                result = runtime.generate(caption, lyrics_sent, settings, progress=self._config.progress)
        except MiniMaxMusic3RequestError as error:
            # Without a local tokenizer the runtime is the one that counts: same fallback.
            if not (structure_fill and isinstance(error.__cause__, contract.PromptTooLongError)):
                raise
            _drop_fill_for_budget()
            _announce()
            with self._runtime_errors():
                result = runtime.generate(caption, lyrics_sent, settings, progress=self._config.progress)
        wall_s = time.monotonic() - started

        audio = self._checked_audio(result)
        import numpy as np  # type: ignore  # present: _checked_audio needs it
        from .diffusers_audio import _encode_wav_bytes

        sample_rate = int(getattr(result, "sample_rate", 0) or SAMPLE_RATE_HZ)
        # The requested duration is the length: overlapping decode windows leave a few
        # extra milliseconds per seam, which are cut so 180 s is 180.00 s.
        target = int(round(float(duration_s) * sample_rate))
        if audio.shape[-1] > target >= 1:
            audio = audio[..., :target]
        shortfall_s = (target - int(audio.shape[-1])) / float(sample_rate)
        # Tail handling, on the float waveform; the sample count never changes.
        song_ended_at_s: Optional[float] = None
        silenced_tail_s = 0.0
        clip_s = float(audio.shape[-1]) / float(sample_rate)
        details = getattr(result, "details", None)
        details = dict(details) if isinstance(details, Mapping) else {}
        end_fade_s = 0.0
        unreadable_trace: Optional[str] = None
        trace = details.get("end_token_probability")
        if silence_on and not bool(result.ended_by_end_token) and trace is not None:
            frame = None
            try:
                values = np.asarray(trace, dtype=np.float64).ravel()
                # An empty trace is no trace: nothing to read, nothing to report.
                if values.size and values.size != int(result.frames):
                    raise ValueError(f"{values.size} values for {int(result.frames)} frames")
                frame = persistent_end_frame(values) if values.size else None
            except (TypeError, ValueError) as error:
                # A custom runtime's malformed trace never costs a finished generation.
                unreadable_trace = f"{type(error).__name__}: {str(error)[:120]}"
            if frame is not None and frame / contract.FRAME_RATE_HZ < clip_s - END_MIN_TAIL_S:
                song_ended_at_s = frame / contract.FRAME_RATE_HZ
                start = int(round(song_ended_at_s * sample_rate))
                # The fade always reaches silence at or before the last sample.
                fade_samples = min(int(round(END_FADE_S * sample_rate)), int(audio.shape[-1]) - start)
                audio = silence_after(audio, start, fade_samples)
                end_fade_s = fade_samples / float(sample_rate)
                silenced_tail_s = clip_s - song_ended_at_s
        fade_applied = 0.0
        if fade_s > 0 and song_ended_at_s is None and not bool(result.ended_by_end_token):
            audio = fade_out_end(audio, int(round(fade_s * sample_rate)))
            fade_applied = fade_s
        wav_bytes = _encode_wav_bytes(audio, sample_rate=sample_rate)
        actual_duration = float(audio.shape[-1]) / float(sample_rate)

        try:
            described = dict(runtime.describe() or {})
        except Exception as e:  # describe() is informational; never fail a finished render on it
            described = {"describe_error": f"{type(e).__name__}: {e}"}
        timings = {str(k): float(v) for k, v in dict(getattr(result, "timings", {}) or {}).items()}
        timings.setdefault("backend_wall", float(wall_s))
        metadata: Dict[str, Any] = {
            "backend": self.backend_id,
            "model_id": self._registry_id(),
            # WAV is this backend's only format; when the request named none it is the default.
            "format": "wav",
            "format_source": "request" if request.format else "backend_default",
            "snapshot_dir": str(self._snapshot_dir) if self._snapshot_dir is not None else None,
            "runtime": str(result.runtime),
            "device": str(result.device),
            "dtype": str(result.dtype),
            # What the runtime resolved ("auto" becomes resident or staged), when it says.
            "memory_mode": str(described.get("memory_mode") or self._config.memory_mode),
            "memory_mode_requested": self._config.memory_mode,
            "runtime_info": described,
            "seed": int(settings.seed),
            "seed_was_random": bool(seed_was_random),
            "settings": asdict(settings),
            "num_inference_steps": int(settings.fm_steps),
            "guidance_scale": float(settings.ar_guidance_scale),
            "fm_guidance_scale": float(settings.fm_guidance_scale),
            "requested_duration_s": float(duration_s),
            "runtime_duration_s": float(settings.duration_s),
            "allow_early_end": bool(settings.allow_early_end),
            "duration_s": actual_duration,
            "ended_by_end_token": bool(result.ended_by_end_token),
            "frames": int(result.frames),
            "prompt_tokens": int(getattr(result, "prompt_tokens", 0) or (prompt_tokens or 0)),
            "timings": timings,
            "sampling_rate": sample_rate,
            "channels": int(audio.shape[0]),
            "lyrics": not instrumental,
            "instrumental": bool(instrumental),
            "caption": caption,
            "caption_additions": tuple(caption_additions),
            "structure_fill": list(structure_fill),
            "structure_fill_capped": bool(fill_capped),
            "structure_fill_skipped": fill_skipped,
            "lyrics_sent": lyrics_sent,
            "song_ended_at_s": song_ended_at_s,
            "silenced_tail_s": float(silenced_tail_s),
            "end_fade_s": float(end_fade_s),
            "fade_out_s": float(fade_applied),
            "license": LICENSE_NAME,
            "license_url": LICENSE_URL,
            "license_conditions": LICENSE_CONDITIONS,
        }
        warning_codes: List[str] = [code for code, _message in advisories]
        if advisories:
            metadata["notes"] = tuple(message for _code, message in advisories)
        if warning_codes:
            metadata["warnings"] = tuple(warning_codes)
        if described.get("memory_mode_reason"):
            metadata["memory_mode_reason"] = str(described["memory_mode_reason"])
        if unreadable_trace is not None:
            warning_codes.append("end_signal_unreadable")
            metadata["warnings"] = tuple(warning_codes)
            metadata["end_signal_unreadable"] = unreadable_trace
        if song_ended_at_s is not None:
            silent_s = max(0.0, clip_s - song_ended_at_s - end_fade_s)
            advice = (
                "Add lyrics or sections to fill the length."
                if structure_fill_on
                else "Turn structure fill on (CLI: --structure-fill) or add lyrics to fill the length."
            )
            message = (
                f"The model ended the song at {song_ended_at_s:.1f} s: the audio fades out over {end_fade_s:.1f} s "
                f"and the last {silent_s:.1f} s are silent. {advice}"
            )
            warning_codes.append("song_ended_before_duration")
            if silenced_tail_s > MOSTLY_SILENT_FRACTION * clip_s:
                warning_codes.append("mostly_silent")
            metadata["warnings"] = tuple(warning_codes)
            metadata["notes"] = tuple(metadata.get("notes") or ()) + (message,)
            metadata["notes_after_run"] = (message,)
            # After the run: library callers see it now; the CLI prints it after the run line.
            emit_request_warning(MiniMaxMusic3Warning(message, "song_ended_before_duration"))
        if not settings.allow_early_end and shortfall_s > 0.5 / contract.FRAME_RATE_HZ:
            # The contract says this cannot happen; if a runtime breaks it, say so loudly.
            warning_codes.append("shorter_than_requested")
            metadata["notes"] = tuple(metadata.get("notes") or ()) + (
                f"The runtime returned {actual_duration:.2f} s for a {float(duration_s):g} s request.",
            )
            metadata["warnings"] = tuple(warning_codes)
        if request.vocal_language:
            metadata["vocal_language"] = str(request.vocal_language)
        if ignored:
            metadata["ignored_request_fields"] = ignored
        if getattr(result, "details", None):
            metadata["runtime_details"] = dict(result.details)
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
            raise MiniMaxMusic3RuntimeError(
                f"MiniMax-Music3 runtime returned audio of shape {tuple(audio.shape)}; expected (2, samples)."
            )
        if not bool(np.isfinite(audio).all()):
            bad = int((~np.isfinite(audio)).sum())
            raise MiniMaxMusic3RuntimeError(
                f"MiniMax-Music3 runtime produced non-finite audio ({bad} of {audio.size} samples; "
                f"runtime={result.runtime}, device={result.device}, dtype={result.dtype}). Not encoding it: "
                "retry with dtype float32 or another device."
            )
        return audio


__all__ = [
    "BACKEND_ID",
    "COMMERCIAL_ALLOWED",
    "LICENSE_CONDITIONS",
    "LICENSE_NAME",
    "LICENSE_URL",
    "LYRICS_GUIDANCE",
    "MODEL_ID",
    "MiniMaxMusic3Backend",
    "MiniMaxMusic3BackendConfig",
    "MiniMaxMusic3RequestError",
    "MiniMaxMusic3RuntimeError",
    "MiniMaxMusic3Warning",
    "count_sung_words",
    "lyrics_duration_note",
    "lyrics_duration_notes",
    "runtime_duration_s",
]
