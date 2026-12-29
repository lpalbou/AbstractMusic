"""
Small local prompt/lyrics planner for music generation.

This module is intentionally dependency-free. It is not a replacement for
ACE-Step's 5 Hz LM, but it gives short user queries the richer caption,
metadata, and optional lyric structure that ACE-Step generally responds to
better than a bare phrase.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .capabilities import LANGUAGE_CODES_WITHOUT_ISO_639_1
from .errors import CapabilityNotSupportedError, MusicRequestError


_AUTO_VALUES = {"auto", "generate", "generated", "lyrics", "__auto__"}
_INSTRUMENTAL_VALUES = {"[instrumental]", "[inst]", "instrumental", "inst"}
_PLAN_FIELD_NAMES = {
    "prompt",
    "lyrics",
    "vocal_language",
    "bpm",
    "keyscale",
    "timesignature",
    "positive_styles",
    "negative_styles",
    "enhanced_prompt",
    "structured_prompt",
    "generated_lyrics",
    "instrumental",
    "planner_backend",
    "planner_id",
    "planner_model",
    "generated_fields",
    "confidence",
    "warnings",
    "composition_plan",
}


def _dedupe_tuple(values: Sequence[Any]) -> Tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        values = (values,)
    out = []
    for value in values:
        text = str(value).strip()
        if text and text not in out:
            out.append(text)
    return tuple(out)


@dataclass(frozen=True)
class MusicPlanningRequest:
    """Input contract for text/music planning providers."""

    prompt: str
    lyrics: Optional[str] = None
    vocal_language: Optional[str] = None
    duration_s: Optional[float] = None
    bpm: Optional[int] = None
    keyscale: Optional[str] = None
    timesignature: Optional[str] = None
    positive_styles: Sequence[str] = field(default_factory=tuple)
    negative_styles: Sequence[str] = field(default_factory=tuple)
    instrumental: bool = False
    enhance_prompt: bool = False
    structure_prompt: bool = True
    auto_lyrics: bool = False
    backend: Optional[str] = None
    model_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "lyrics": self.lyrics,
            "vocal_language": self.vocal_language,
            "duration_s": self.duration_s,
            "bpm": self.bpm,
            "keyscale": self.keyscale,
            "timesignature": self.timesignature,
            "positive_styles": list(self.positive_styles) if self.positive_styles else [],
            "negative_styles": list(self.negative_styles) if self.negative_styles else [],
            "instrumental": self.instrumental,
            "enhance_prompt": self.enhance_prompt,
            "structure_prompt": self.structure_prompt,
            "auto_lyrics": self.auto_lyrics,
            "backend": self.backend,
            "model_id": self.model_id,
        }


@dataclass(frozen=True)
class MusicPromptPlan:
    """Resolved text conditioning for a music generation request."""

    prompt: str
    lyrics: Optional[str]
    vocal_language: Optional[str] = None
    bpm: Optional[int] = None
    keyscale: Optional[str] = None
    timesignature: Optional[str] = None
    positive_styles: Tuple[str, ...] = ()
    negative_styles: Tuple[str, ...] = ()
    enhanced_prompt: bool = False
    structured_prompt: bool = False
    generated_lyrics: bool = False
    instrumental: bool = False
    planner_backend: str = "deterministic-fallback"
    planner_model: Optional[str] = None
    generated_fields: Tuple[str, ...] = ()
    confidence: Optional[float] = None
    warnings: Tuple[str, ...] = ()
    composition_plan: Optional[Any] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    #: The user's own prompt (set by `validate_music_prompt_plan`), so a target that
    #: must not receive planner inventions can fall back to it.
    request_prompt: Optional[str] = None
    #: The request the plan was validated against (lets `compile_music_prompt_plan`
    #: apply a target's rules when the request did not name the target).
    request: Optional[Any] = None


class MusicRequestWarning(UserWarning):
    """A request was changed, partly ignored, or will not produce what it seems to ask.

    Emitted with `warnings.warn` before generation so library and plugin callers see it
    in time; the CLI prints each one as a ``NOTE:`` line. The same text is kept in the
    result metadata.
    """

    def __init__(self, message: str, code: str = "") -> None:
        super().__init__(message)
        self.code = str(code or "")


def emit_request_warning(warning: "MusicRequestWarning") -> None:
    """Deliver one request's warning even when an identical one was shown before.

    `warnings.warn` shows a repeated warning once per code location under Python's
    default filter, so a long-lived host would see a note for its first request only.
    `warn_explicit` with a fresh registry delivers every request's note while still
    honouring the caller's filters ("ignore", "once", ...). A note is advisory: with
    warnings turned into errors (``-W error``, ``filterwarnings=error``) it is still
    delivered (shown once on stderr) and never aborts the request; the same text is
    kept in the result metadata.
    """

    import sys
    import warnings

    frame = sys._getframe(2)
    module = frame.f_globals.get("__name__", "abstractmusic")
    try:
        warnings.warn_explicit(
            warning,
            type(warning),
            frame.f_code.co_filename,
            frame.f_lineno,
            module=module,
            registry={},
            module_globals=frame.f_globals,
        )
    except MusicRequestWarning:
        # The "error" action raised it: show it instead of aborting the request.
        with warnings.catch_warnings():
            warnings.simplefilter("always", MusicRequestWarning)
            warnings.warn_explicit(
                warning,
                type(warning),
                frame.f_code.co_filename,
                frame.f_lineno,
                module=module,
                registry={},
                module_globals=frame.f_globals,
            )


def warn_request(message: str, code: str) -> None:
    emit_request_warning(MusicRequestWarning(message, code))




class MusicPlanningProvider(Protocol):
    """Protocol for objects that can create music prompt plans."""

    def create_plan(self, request: MusicPlanningRequest) -> MusicPromptPlan: ...


@dataclass(frozen=True)
class CompiledMusicPromptPlan:
    """Deterministic rendering of a plan for one backend capability surface."""

    prompt: str
    lyrics: Optional[str]
    composition_plan: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _StyleProfile:
    name: str
    caption: str
    motifs: tuple[str, ...]
    bpm: int
    keyscale: str
    timesignature: str = "4"


_STYLE_PROFILES = (
    _StyleProfile(
        name="heroic_fantasy",
        caption=(
            "A heroic fantasy orchestral cue with a dramatic minor-mode theme, "
            "low strings, bold French horns, trombones, timpani, taiko-like war drums, "
            "wide cinematic percussion, solemn choir pads, and a rising adventure arc. "
            "It begins with a restrained modal motif, builds through layered ostinato strings, "
            "opens into a powerful brass-led chorus, then resolves with a memorable noble theme."
        ),
        motifs=("stone", "fire", "steel", "storm", "crown", "dawn"),
        bpm=96,
        keyscale="D minor",
    ),
    _StyleProfile(
        name="ambient_lofi",
        caption=(
            "Warm ambient lo-fi study music with soft dusty drums, mellow electric piano chords, "
            "subtle vinyl texture, rounded bass, evolving pads, gentle melodic fragments, "
            "and relaxed section changes that avoid looping one repeated note."
        ),
        motifs=("window", "rain", "lamp", "paper", "night", "city"),
        bpm=78,
        keyscale="C major",
    ),
    _StyleProfile(
        name="synthwave",
        caption=(
            "Melodic synthwave with analog arpeggios, wide gated drums, pulsing bass, "
            "bright lead synth hooks, lush pads, and a clear verse-to-chorus lift."
        ),
        motifs=("neon", "highway", "signal", "midnight", "horizon", "stars"),
        bpm=112,
        keyscale="A minor",
    ),
    _StyleProfile(
        name="rock",
        caption=(
            "Full-band rock music with tight drums, driving bass, layered rhythm guitars, "
            "a clear lead motif, dynamic fills, and a strong chorus payoff."
        ),
        motifs=("road", "spark", "thunder", "heart", "fire", "night"),
        bpm=128,
        keyscale="E minor",
    ),
    _StyleProfile(
        name="jazz",
        caption=(
            "Expressive jazz arrangement with brushed drums, walking bass, warm piano voicings, "
            "tasteful horn phrases, swing feel, and improvised melodic call-and-response."
        ),
        motifs=("moon", "smoke", "corner", "blue", "glass", "morning"),
        bpm=92,
        keyscale="Bb major",
    ),
    _StyleProfile(
        name="piano",
        caption=(
            "Emotional piano-led composition with clear chord movement, lyrical right-hand melody, "
            "supportive low register, subtle strings, and a natural cinematic build."
        ),
        motifs=("light", "river", "memory", "home", "winter", "breath"),
        bpm=72,
        keyscale="G major",
    ),
    _StyleProfile(
        name="electronic",
        caption=(
            "Polished electronic music with a defined groove, evolving bass movement, crisp drums, "
            "layered synth motifs, filtered transitions, and a strong musical arc."
        ),
        motifs=("pulse", "signal", "glass", "gravity", "motion", "echo"),
        bpm=124,
        keyscale="F minor",
    ),
    _StyleProfile(
        name="arcade_shooter",
        caption=(
            "Original retro arcade space-shooter game music with urgent 16-bit synth bass, "
            "rapid arpeggiated ostinatos, punchy electronic drums, syncopated snare fills, "
            "dark minor-mode chord stabs, alarm-like lead synth hooks, and constant forward momentum. "
            "The cue feels like a side-scrolling spaceship battle: fast, tense, rhythmic, and instrumental."
        ),
        motifs=("orbit", "laser", "engine", "sector", "warning", "vector"),
        bpm=150,
        keyscale="C minor",
    ),
    _StyleProfile(
        name="arcade_platformer",
        caption=(
            "Original colorful retro platform-game music with bouncy chiptune leads, square-wave bass, "
            "bright syncopated drums, playful call-and-response motifs, quick melodic turnarounds, "
            "and a loopable upbeat arrangement. The cue is energetic, whimsical, rhythmic, and instrumental."
        ),
        motifs=("coin", "jump", "pipe", "cloud", "star", "castle"),
        bpm=132,
        keyscale="C major",
    ),
    _StyleProfile(
        name="arcade_action",
        caption=(
            "Original retro video-game action music with a tight drum loop, driving bass line, "
            "clear synth hook, short melodic phrases, quick fills, and loopable section changes. "
            "The cue is active, rhythmic, instrumental, and built for gameplay rather than a ballad."
        ),
        motifs=("level", "score", "spark", "drive", "quest", "signal"),
        bpm=128,
        keyscale="A minor",
    ),
)

_DEFAULT_PROFILE = _StyleProfile(
    name="general",
    caption=(
        "A complete, coherent music arrangement with a clear intro, theme development, contrasting middle section, "
        "and satisfying outro. Use varied harmony, evolving instrumentation, natural dynamics, and melodic movement "
        "instead of a static repeated tone."
    ),
    motifs=("light", "heart", "sky", "night", "road", "dream"),
    bpm=100,
    keyscale="C major",
)


def is_auto_lyrics_value(value: object) -> bool:
    """Return whether a user lyrics value requests automatic lyric generation."""

    return isinstance(value, str) and value.strip().lower() in _AUTO_VALUES


def is_instrumental_lyrics(value: object) -> bool:
    """Return whether lyrics explicitly request instrumental output."""

    return isinstance(value, str) and value.strip().lower() in _INSTRUMENTAL_VALUES


def _has_explicit_lyrics(value: object) -> bool:
    """Words the user wants sung: not blank, not 'auto', not an instrumental marker."""

    return (
        isinstance(value, str)
        and bool(value.strip())
        and not is_auto_lyrics_value(value)
        and not is_instrumental_lyrics(value)
    )


# A prompt that merely mentions "instrumental" never overrides lyrics the user wrote.
_PROMPT_INSTRUMENTAL_LYRICS_KEPT = "prompt_mentions_instrumental_explicit_lyrics_kept"
PLANNER_CAPTION_REPLACED = "planner_caption_replaced_unrequested_facts"
PLANNER_FIELD_NOT_TEXT = "planner_field_not_text"
PLANNER_FIELD_NOT_RECOGNISED = "planner_field_not_recognised"


class DeterministicMusicPlanner:
    """Dependency-free fallback planner.

    This is intentionally conservative. It resolves explicit flags and adds
    low-confidence heuristic structure; it is not a substitute for a real text
    planner supplied by AbstractCore or another host.
    """

    planner_backend = "deterministic-fallback"

    def create_plan(self, request: MusicPlanningRequest) -> MusicPromptPlan:
        return _create_deterministic_prompt_plan(request)


class PassthroughMusicPlanner:
    """Planner mode that preserves user text and explicit metadata only."""

    planner_backend = "off"

    def create_plan(self, request: MusicPlanningRequest) -> MusicPromptPlan:
        raw_prompt = _clean_lines(request.prompt) or "music"
        lyrics = request.lyrics.strip() if isinstance(request.lyrics, str) and request.lyrics.strip() else None
        explicit = _has_explicit_lyrics(lyrics)
        prompt_instrumental = _looks_instrumental(raw_prompt)
        instrumental = bool(request.instrumental) or is_instrumental_lyrics(lyrics) or (prompt_instrumental and not explicit)
        warnings = []
        if prompt_instrumental and explicit and not request.instrumental:
            warnings.append(_PROMPT_INSTRUMENTAL_LYRICS_KEPT)
        if instrumental:
            lyrics = "[Instrumental]"
        elif is_auto_lyrics_value(lyrics) or bool(request.auto_lyrics):
            lyrics = None
            warnings.append("auto_lyrics_ignored_with_planner_off")
        return MusicPromptPlan(
            prompt=raw_prompt,
            lyrics=lyrics,
            vocal_language=request.vocal_language,
            bpm=request.bpm,
            keyscale=request.keyscale,
            timesignature=request.timesignature,
            instrumental=instrumental,
            planner_backend=self.planner_backend,
            generated_fields=(),
            confidence=None,
            warnings=tuple(warnings),
        )


def create_prompt_plan(
    prompt: str,
    *,
    lyrics: Optional[str] = None,
    vocal_language: Optional[str] = None,
    duration_s: Optional[float] = None,
    bpm: Optional[int] = None,
    keyscale: Optional[str] = None,
    timesignature: Optional[str] = None,
    instrumental: bool = False,
    enhance_prompt: bool = False,
    structure_prompt: bool = True,
    auto_lyrics: bool = False,
    model_id: Optional[str] = None,
    backend: Optional[str] = None,
) -> MusicPromptPlan:
    """Create richer text conditioning from a short user music query.

    Pass ``model_id`` (or ``backend``) when the target is known: caption-sensitive
    checkpoints get compact feature captions instead of template expansions, and
    MiniMax-Music3 gets a plan that states only what the request supplied.
    """

    request = MusicPlanningRequest(
        prompt=str(prompt or ""),
        lyrics=lyrics,
        vocal_language=vocal_language,
        duration_s=duration_s,
        bpm=bpm,
        keyscale=keyscale,
        timesignature=timesignature,
        instrumental=instrumental,
        enhance_prompt=enhance_prompt,
        structure_prompt=structure_prompt,
        auto_lyrics=auto_lyrics,
        backend=backend,
        model_id=model_id,
    )
    return DeterministicMusicPlanner().create_plan(request)


_PLANNER_OFF = frozenset({"off", "none", "raw", "0", "false", "no"})
#: Accepted text planner modes (anything else is an error, not `auto`).
PLANNER_MODES = frozenset({"deterministic", "fallback", "local", "auto", "required"} | _PLANNER_OFF)


def create_music_prompt_plan(
    request: MusicPlanningRequest,
    *,
    provider: Optional[Any] = None,
    mode: str = "deterministic",
) -> MusicPromptPlan:
    """Create a validated plan through an optional provider.

    `provider` is duck-typed so AbstractCore or tests can inject a planner
    without AbstractMusic importing AbstractCore. Supported provider shapes:
    - object with `create_plan(request)`
    - object with `plan_music_text(request_dict)`
    - callable accepting `request_dict`
    """

    if _targets_minimax_music3(request.backend, request.model_id):
        _check_field_lengths(request.prompt, request.lyrics)
    mode_s = str(mode or "deterministic").strip().lower()
    if mode_s not in PLANNER_MODES:
        raise MusicRequestError(
            f"Unknown text planner mode {mode!r}; use one of: deterministic, auto, required, off."
        )
    if mode_s in _PLANNER_OFF:
        return validate_music_prompt_plan(request, PassthroughMusicPlanner().create_plan(request))

    deterministic = DeterministicMusicPlanner()
    if provider is None:
        if mode_s == "required":
            raise MusicRequestError("Text planner mode is 'required', but no planner (LLM text service) is configured.")
        # `auto` with no planner configured chooses the deterministic planner; the plan's
        # planner_backend records the choice.
        return validate_music_prompt_plan(request, deterministic.create_plan(request))
    if mode_s in {"deterministic", "fallback", "local"}:
        return validate_music_prompt_plan(request, deterministic.create_plan(request))

    # `auto` or `required` with a configured planner: it plans, or the request fails.
    # Its failure is never replaced by the template planner (whose lyrics would be sung).
    raw_plan = _call_planning_provider(provider, request)
    plan = _coerce_music_prompt_plan(raw_plan)
    return validate_music_prompt_plan(request, plan)


def validate_music_prompt_plan(request: MusicPlanningRequest, plan: MusicPromptPlan) -> MusicPromptPlan:
    """Validate and normalize a planner result without changing the backend contract."""

    warnings = list(plan.warnings)
    prompt = _clean_lines(plan.prompt) or _clean_lines(request.prompt) or "music"
    lyrics = plan.lyrics.strip() if isinstance(plan.lyrics, str) and plan.lyrics.strip() else None

    user_lyrics = request.lyrics.strip() if isinstance(request.lyrics, str) and request.lyrics.strip() else None
    explicit_auto_lyrics = bool(request.auto_lyrics) or is_auto_lyrics_value(user_lyrics)
    prompt_instrumental = _looks_instrumental(request.prompt) and not _has_explicit_lyrics(user_lyrics)
    request_instrumental = bool(request.instrumental) or is_instrumental_lyrics(user_lyrics) or prompt_instrumental
    if _looks_instrumental(request.prompt) and _has_explicit_lyrics(user_lyrics) and not request.instrumental:
        warnings.append(_PROMPT_INSTRUMENTAL_LYRICS_KEPT)
    if request.instrumental and _has_explicit_lyrics(user_lyrics):
        # Never a dropped request field: the planner hands no lyrics to an instrumental
        # request, so the two together are refused here as every backend refuses them.
        raise MusicRequestError(
            "instrumental=True and lyrics were both given; the lyrics would not be sung. Remove one of the two: "
            "the lyrics (CLI: --lyrics/--lyrics-file) for an instrumental piece, or instrumental=True "
            "(CLI: --instrumental) to sing them."
        )
    if request_instrumental:
        lyrics = "[Instrumental]"
    elif user_lyrics and not explicit_auto_lyrics and lyrics != user_lyrics:
        lyrics = user_lyrics
        warnings.append("planner_lyrics_overwrite_ignored")

    bpm = plan.bpm
    if request.bpm is not None:
        bpm = request.bpm
    if bpm is not None:
        bpm = _checked_bpm(bpm)

    keyscale = request.keyscale if request.keyscale else plan.keyscale
    timesignature = request.timesignature if request.timesignature else plan.timesignature
    if timesignature is not None:
        timesignature = _checked_timesignature(timesignature)

    # A planner's language is for sung lyrics: an instrumental request has none to sing.
    vocal_language = request.vocal_language if request.vocal_language else (
        None if request.instrumental else plan.vocal_language
    )
    supplied = {
        name
        for name, value in (
            ("bpm", request.bpm),
            ("keyscale", request.keyscale),
            ("timesignature", request.timesignature),
            ("vocal_language", request.vocal_language),
            ("positive_styles", tuple(request.positive_styles or ())),
            ("negative_styles", tuple(request.negative_styles or ())),
        )
        if value not in (None, "", ())
    }
    # A field the request supplied is the request's, whatever the planner reports.
    generated_fields = tuple(
        str(v) for v in (plan.generated_fields or ()) if str(v).strip() and str(v) not in supplied
    )
    positive_styles = _dedupe_tuple(request.positive_styles or plan.positive_styles or ())
    negative_styles = _dedupe_tuple(request.negative_styles or plan.negative_styles or ())

    # Injected (non-deterministic) planners own their caption content, but a
    # long expansion aimed at a caption-sensitive checkpoint is the exact shape
    # that degraded guided XL output, so record it in provenance rather than
    # letting it pass silently. The plan is not rewritten: hosts that opt into
    # an LLM planner keep authority over its output.
    if (
        str(plan.planner_backend or "") not in {"", DeterministicMusicPlanner.planner_backend, "deterministic-fallback"}
        and _model_is_caption_sensitive(request.model_id)
        and len(prompt) > max(2 * len(_clean_space(request.prompt)), 200)
    ):
        warnings.append("long_planner_caption_on_caption_sensitive_model")
    validated = replace(
        plan,
        prompt=prompt,
        lyrics=lyrics,
        vocal_language=vocal_language,
        bpm=bpm,
        keyscale=str(keyscale).strip() if isinstance(keyscale, str) and keyscale.strip() else None,
        timesignature=timesignature,
        positive_styles=positive_styles,
        negative_styles=negative_styles,
        # The user's lyrics decide: a planner cannot declare an instrumental over them.
        instrumental=bool(request_instrumental or (plan.instrumental and not _has_explicit_lyrics(user_lyrics))),
        generated_fields=generated_fields,
        warnings=_dedupe_tuple(warnings),
        request_prompt=_clean_lines(request.prompt) or None,
        request=request,
    )
    if _targets_minimax_music3(request.backend, request.model_id):
        validated = _bind_to_request_for_minimax_music3(request, validated)
    return validated


PLANNER_LYRICS_DROPPED = "planner_lyrics_dropped_not_requested"
PLANNER_INSTRUMENTAL_IGNORED = "planner_instrumental_ignored_lyrics_sung"
AUTO_LYRICS_NOT_WRITTEN = "auto_lyrics_not_written"


def _check_field_lengths(prompt: object, lyrics: object) -> None:
    """MiniMax-Music3 refuses a field over 32,000 characters: refuse it before any scanning."""

    from .runtimes.minimax_music3.contract import MAX_FIELD_CHARS

    for name, field, text in (("music description", "prompt", prompt), ("lyrics", "lyrics", lyrics)):
        if isinstance(text, str) and len(text) > MAX_FIELD_CHARS:
            raise MusicRequestError(
                f"The {name} has {len(text)} characters; MiniMax-Music3 refuses a single field over "
                f"{MAX_FIELD_CHARS} characters.",
                named_by_source=field,
            )


def _bind_to_request_for_minimax_music3(request: MusicPlanningRequest, plan: MusicPromptPlan) -> MusicPromptPlan:
    """For MiniMax-Music3 a planner may only do what the request asked of it.

    * Lyrics come from the request, or from the planner only when auto-lyrics were
      requested. Planner lyrics nobody asked for are dropped (recorded): without
      lyrics the request stays instrumental.
    * The lyrics decide whether the piece is instrumental: a planner cannot declare an
      instrumental while the user's lyrics are sung.
    * Tempo, key, time signature, sung language and styles are the request's own values,
      whatever the planner returned or declared as generated.
    * Without an enhance request no planner prose reaches the model: the prompt goes as
      written. With one, the planner's descriptive prose is added after the user's
      prompt (kept verbatim at the start), unless it states a tempo, key, metre or
      language the user did not give, or a vocal statement that contradicts the lyrics;
      then the user's prompt goes alone and the reason is reported.
    """

    warnings = list(plan.warnings)
    user_prompt = _clean_lines(request.prompt) or "music"
    user_lyrics = request.lyrics.strip() if isinstance(request.lyrics, str) and request.lyrics.strip() else None
    auto = bool(request.auto_lyrics) or is_auto_lyrics_value(user_lyrics)
    planner = str(plan.planner_backend or "").strip().lower()
    deterministic = planner in {"", "off", DeterministicMusicPlanner.planner_backend, "deterministic-fallback"}
    generated: List[str] = []

    if bool(request.instrumental) or is_instrumental_lyrics(user_lyrics) or (
        _looks_instrumental(request.prompt) and not _has_explicit_lyrics(user_lyrics) and not auto
    ):
        lyrics: Optional[str] = "[Instrumental]"
    elif _has_explicit_lyrics(user_lyrics):
        lyrics = user_lyrics
    elif auto:
        lyrics = plan.lyrics if _has_explicit_lyrics(plan.lyrics) else None
        if lyrics is None:
            warnings.append(AUTO_LYRICS_NOT_WRITTEN)
            warn_request(
                "Auto-lyrics were requested but the text planner returned none: the piece is instrumental. Write "
                "the lyrics (CLI: --lyrics or --lyrics-file) or retry the planner.",
                AUTO_LYRICS_NOT_WRITTEN,
            )
        else:
            generated.append("lyrics")
    else:
        lyrics = None
        if _has_explicit_lyrics(plan.lyrics):
            warnings.append(PLANNER_LYRICS_DROPPED)
            warn_request(
                "The text planner wrote lyrics although none were requested: they are not sung, and the piece is "
                "instrumental. Ask for auto-lyrics (CLI: --auto-lyrics) to sing planner-written lyrics.",
                PLANNER_LYRICS_DROPPED,
            )
    sung = _has_explicit_lyrics(lyrics)
    if plan.instrumental and sung and not request.instrumental:
        warnings.append(PLANNER_INSTRUMENTAL_IGNORED)

    prompt = user_prompt
    if request.enhance_prompt and not deterministic:
        candidate = _clean_lines(plan.prompt)
        if candidate and candidate != user_prompt:
            problems = planner_prose_problems(candidate, user_prompt, sung=sung)
            from .runtimes.minimax_music3.contract import MAX_FIELD_CHARS

            if len(candidate) > MAX_FIELD_CHARS:
                problems.append(f"{len(candidate)} characters (over {MAX_FIELD_CHARS})")
            if problems:
                warnings.append(PLANNER_CAPTION_REPLACED)
                warn_request(
                    f"The text planner's caption stated {'; '.join(problems)}, which the request did not give; "
                    "MiniMax-Music3 receives your own prompt instead.",
                    PLANNER_CAPTION_REPLACED,
                )
            else:
                prompt = candidate if candidate.startswith(user_prompt) else f"{user_prompt.rstrip(' .')}. {candidate}"
                generated.append("prompt")

    def _request_value(value: Any) -> Any:
        return value if value not in (None, "", ()) else None

    return replace(
        plan,
        prompt=prompt,
        lyrics=lyrics,
        instrumental=not sung,
        bpm=_checked_bpm(request.bpm) if request.bpm is not None else None,
        keyscale=_request_value(request.keyscale),
        timesignature=_request_value(request.timesignature),
        vocal_language=_request_value(request.vocal_language),
        positive_styles=_dedupe_tuple(request.positive_styles or ()),
        negative_styles=_dedupe_tuple(request.negative_styles or ()),
        composition_plan=None,
        enhanced_prompt=bool(request.enhance_prompt),
        structured_prompt=False,
        generated_lyrics=bool(plan.generated_lyrics) and "lyrics" in generated,
        generated_fields=tuple(generated),
        warnings=_dedupe_tuple(warnings),
    )


# Vocal requests need explicit vocal words; instrument registers (tenor sax, alto flute,
# baritone guitar) and production terms (vocal chops, choir pad, singing bowls,
# singer-songwriter, voice-like, rap-style) are not a request for a voice.
_NOT_A_VOICE = re.compile(
    r"\bvocal (?:chops?|samples?|pads?|fx|effects?)\b|\bchoir pads?\b|\bchoir pad synth\b|\bsinging bowls?\b|"
    r"\bsinger-songwriter\b|\b(?:voice|vocal|rap|choir|sung|singing)-\w+|\btalk box\b|"
    r"\b(?:no|without|zero|minus)\s+(?:vocals?|voices?|singing|singers?|lyrics)\b",
    re.IGNORECASE,
)
_VOICE_WORDS = re.compile(
    r"(?<![\w-])(?:vocals?|vocalists?|voices?|singers?|singing|sung|sings?|choir|choral|rappers?|rapping|"
    r"rap vocals?|a cappella|crooners?|crooning|falsetto)(?![\w-])",
    re.IGNORECASE,
)
# Statements that the whole piece is instrumental (not "an instrumental break").
INSTRUMENTAL_STATEMENT = re.compile(
    r"\b(?:instrumental (?:piece|track|song|version|tune|only|work)|purely instrumental|entirely instrumental|"
    r"fully instrumental|instrumental throughout|all instrumental|an instrumental\s*[.!]?\s*$|no vocals(?!\s+(?:in|on|until|during|before|after|for|at(?! all))\b)|"
    r"without vocals(?!\s+(?:in|on|until|during|before|after|for|at(?! all))\b)|no singing|no lyrics|"
    r"Instrumental, no vocals|Vocals: none)",
    re.IGNORECASE | re.MULTILINE,
)


# In planner prose, a voice register named as the lead ("tenor lead", "soprano line").
_REGISTER_VOICE = re.compile(r"\b(?:tenor|soprano|mezzo|alto|baritone|falsetto)\s+(?:lead|voice|vocals?|line|melody)\b", re.IGNORECASE)


def asks_for_a_voice(text: object) -> bool:
    """The text explicitly asks for a voice (and does not say there is none)."""

    cleaned = _NOT_A_VOICE.sub(" ", str(text or ""))
    return bool(_VOICE_WORDS.search(cleaned)) and not INSTRUMENTAL_STATEMENT.search(cleaned)


def states_instrumental(text: object) -> bool:
    return bool(INSTRUMENTAL_STATEMENT.search(str(text or "")))


_PROSE_FACT_PATTERNS: List[Tuple[str, Any]] = []


def _prose_fact_patterns() -> List[Tuple[str, Any]]:
    if not _PROSE_FACT_PATTERNS:
        names = "|".join(
            sorted((re.escape(n) for n in set(_LANGUAGE_BY_NAME.values()) if " " not in n), key=len, reverse=True)
        )
        _PROSE_FACT_PATTERNS.extend(
            [
                ("a tempo", re.compile(
                    r"\b\d{2,3}\s*-?\s*(?:bpm|beats)\b|\bbeats? (?:a|per) minute\b|\bbpm\b|\btempo (?:of|is|at)\s*\d|"
                    r"\b(?:up|down|mid)-?tempo\b[\s,:]*\d{2,3}\b|"
                    r"\b(?:allegro|allegretto|andante|andantino|adagio|adagietto|largo|larghetto|lento|presto|"
                    r"prestissimo|vivace|vivacissimo|moderato)\b",
                    re.IGNORECASE,
                )),
                ("a key", re.compile(
                    rf"\bkey (?:of|is|:)|(?<![\w-]){_NOTE_NAME}[\s-]?(?:major|minor)\b|\b(?:major|minor) key\b|"
                    rf"\bin {_NOTE_NAME}(?=$|[\s,.;:!?)])|\bmodulat\w*\s+(?:up\s+|down\s+)?(?:to|into)\s+{_NOTE_NAME}",
                    re.IGNORECASE,
                )),
                ("a time signature", re.compile(
                    r"\b\d{1,2}/\d{1,2}\b|\btime signature\b|\bwaltz time\b|\b\d{1,2}-(?:2|4|8|16)(?![\d-])",
                    re.IGNORECASE,
                )),
                ("a sung language", re.compile(
                    rf"\b(?:sung |sings? |lyrics |vocals )?in (?:{names})\b|\b(?:{names}) (?:lyrics|vocals?|singing|words|language)\b|"
                    r"\b(?:en español|en espanol|en français|en francais|auf deutsch|em português|em portugues|"
                    r"in italiano|på svenska|in het nederlands|po russki|po-russki)\b",
                    re.IGNORECASE,
                )),
            ]
        )
    return _PROSE_FACT_PATTERNS


def planner_prose_problems(candidate: str, user_prompt: str, *, sung: bool) -> List[str]:
    """Hard facts and vocal statements in planner prose that the user's own prompt does
    not contain (deliberately broad: a false alarm only means the user's prompt goes
    alone)."""

    own = str(user_prompt or "").lower()
    problems: List[str] = []
    for label, pattern in _prose_fact_patterns():
        for match in pattern.finditer(candidate):
            if match.group(0).lower() not in own:
                problems.append(f'{label} ("{match.group(0)}")')
                break
    if sung and states_instrumental(candidate) and not states_instrumental(user_prompt):
        problems.append("that the piece is instrumental while lyrics are sung")
    if not sung and (asks_for_a_voice(candidate) or _REGISTER_VOICE.search(candidate)) and not (
        asks_for_a_voice(user_prompt) or _REGISTER_VOICE.search(user_prompt)
    ):
        problems.append("a voice although no lyrics are sung")
    return problems


def compile_music_prompt_plan(
    plan: MusicPromptPlan,
    *,
    backend: str,
    native_lyrics_supported: bool,
) -> CompiledMusicPromptPlan:
    """Render a validated plan into prompt/lyrics plus planner metadata."""

    from .types import MusicCompositionPlan

    def _backend_supports_composition_plan(backend_id: str) -> bool:
        kind = str(backend_id or "").strip().lower()
        if ":" in kind:
            kind = kind.split(":", 1)[1]
        return "elevenlabs" in kind

    def _apply_style_tags(prompt: str, styles: Tuple[str, ...]) -> str:
        if not styles:
            return str(prompt or "").strip()
        clean = str(prompt or "").strip()
        tag_text = ", ".join(str(s).strip() for s in styles if str(s).strip())
        if not tag_text:
            return clean
        if "\n" not in clean and len(clean) < 160:
            return f"{clean}, {tag_text}"
        return f"{clean}\n\nStyle tags: {tag_text}"

    if _is_minimax_music3_target(backend):
        # Nothing the request did not supply is stated as fact to this model: tempo, key
        # and metre that the deterministic planner inferred from a style profile are
        # dropped (from the caption and from what is forwarded to the backend).
        request = plan.request
        if request is not None and not _targets_minimax_music3(request.backend, request.model_id):
            # A plan made without naming the target (two-step API): the same rules apply.
            plan = _bind_to_request_for_minimax_music3(replace(request, backend="minimax-music3"), plan)
        plan = _without_inferred_metadata(plan)
    request_prompt = str(plan.prompt or "")
    request_lyrics = plan.lyrics
    positive_styles = tuple(str(v).strip() for v in (plan.positive_styles or ()) if str(v).strip())
    negative_styles = tuple(str(v).strip() for v in (plan.negative_styles or ()) if str(v).strip())
    warnings = list(plan.warnings)
    if not bool(native_lyrics_supported) and isinstance(request_lyrics, str) and request_lyrics.strip():
        request_prompt = f"{request_prompt}\n\nLyrics:\n{request_lyrics.strip()}"
        request_lyrics = None
        warnings.append("lyrics_folded_into_prompt")

    composition_plan = plan.composition_plan
    if composition_plan is None and (positive_styles or negative_styles):
        composition_plan = MusicCompositionPlan(
            positive_styles=positive_styles,
            negative_styles=negative_styles,
            sections=(),
            metadata={"source": "abstractmusic.styles"},
        )

    caption_format: Optional[str] = None
    if _is_minimax_music3_target(backend) and looks_like_structured_caption(request_prompt):
        # Already in the checkpoint's layout: never re-wrapped; explicit values the
        # caption lacks are added to its Basic Attributes / Vocal Details by the backend.
        caption_format = MINIMAX_MUSIC3_CAPTION_FORMAT + " (as given)"
    elif _is_minimax_music3_target(backend) and _plan_has_planning_content(plan):
        # MiniMax-Music3 has no metadata channel: bpm, key, styles and the section
        # plan all reach it through its structured caption.
        request_prompt = render_minimax_music3_caption(plan)
        caption_format = MINIMAX_MUSIC3_CAPTION_FORMAT
        # A value the user's text states differently from an explicit request value is
        # reported by the backend (metadata and a note before generation), the same as
        # on the plain path.
        if negative_styles:
            warnings.append("negative_styles_not_rendered_for_minimax_music3")
    elif _is_minimax_music3_target(backend):
        pass  # prompt as written; the backend adds explicit styles/bpm/key as caption hints
    elif positive_styles and not _backend_supports_composition_plan(backend):
        request_prompt = _apply_style_tags(request_prompt, positive_styles)
    if _is_minimax_music3_target(backend) and isinstance(request_lyrics, str) and request_lyrics.strip():
        if not is_instrumental_lyrics(request_lyrics):
            request_lyrics = normalize_minimax_music3_lyrics(request_lyrics)

    metadata: Dict[str, Any] = {
        "bpm": plan.bpm,
        "keyscale": plan.keyscale,
        "timesignature": plan.timesignature,
        "vocal_language": plan.vocal_language,
        "positive_styles": positive_styles,
        "negative_styles": negative_styles,
        "enhanced_prompt": plan.enhanced_prompt,
        "structured_prompt": plan.structured_prompt,
        "generated_lyrics": plan.generated_lyrics,
        "instrumental": plan.instrumental,
        "planner_backend": plan.planner_backend,
        "planner_model": plan.planner_model,
        "planner_generated_fields": tuple(plan.generated_fields),
        "planner_confidence": plan.confidence,
        "planner_warnings": _dedupe_tuple(warnings),
        "planner_target_backend": str(backend or ""),
    }
    if plan.raw:
        metadata["planner_raw"] = dict(plan.raw)
    if caption_format is not None:
        metadata["caption_format"] = caption_format
    if _is_minimax_music3_target(backend):
        metadata["caption_planner_enhanced"] = bool(
            plan.enhanced_prompt
            and "prompt" in set(plan.generated_fields or ())
            and str(plan.planner_backend or "").strip().lower()
            not in {"", "off", DeterministicMusicPlanner.planner_backend, "deterministic-fallback"}
        )
    return CompiledMusicPromptPlan(
        prompt=request_prompt,
        lyrics=request_lyrics,
        composition_plan=composition_plan,
        metadata=metadata,
    )


# --------------------------------------------------------------------------- #
# MiniMax-Music3 target: the "structured caption"
# --------------------------------------------------------------------------- #

MINIMAX_MUSIC3_CAPTION_FORMAT = "minimax-music3-structured-caption"

#: Lyric section tags the MiniMax-Music3 checkpoint knows (lower-case, one per line).
MINIMAX_MUSIC3_SECTION_TAGS: Tuple[str, ...] = (
    "intro",
    "verse",
    "pre-chorus",
    "chorus",
    "post-chorus",
    "bridge",
    "instrumental",
    "solo",
    "outro",
)

_MINIMAX_TAG_SYNONYMS = {
    "prechorus": "pre-chorus",
    "postchorus": "post-chorus",
    "refrain": "chorus",
    "hook": "chorus",
    "inst": "instrumental",
    "ending": "outro",
}

# A bracketed tag; "[" is excluded inside so a run of unmatched "[" is scanned once (linear).
_TAG_RE = re.compile(r"\[([^\[\]\n]+)\]")

# ISO 639-1 codes and their English names (vocal language: either form is accepted).
_ISO_639_1 = """
aa Afar|ab Abkhazian|af Afrikaans|ak Akan|am Amharic|an Aragonese|ar Arabic|as Assamese|av Avaric|ay Aymara|
az Azerbaijani|ba Bashkir|be Belarusian|bg Bulgarian|bi Bislama|bm Bambara|bn Bengali|bo Tibetan|br Breton|
bs Bosnian|ca Catalan|ce Chechen|ch Chamorro|co Corsican|cr Cree|cs Czech|cu Church Slavonic|cv Chuvash|cy Welsh|
da Danish|de German|dv Divehi|dz Dzongkha|ee Ewe|el Greek|en English|eo Esperanto|es Spanish|et Estonian|eu Basque|
fa Persian|ff Fulah|fi Finnish|fj Fijian|fo Faroese|fr French|fy Western Frisian|ga Irish|gd Scottish Gaelic|
gl Galician|gn Guarani|gu Gujarati|gv Manx|ha Hausa|he Hebrew|hi Hindi|ho Hiri Motu|hr Croatian|ht Haitian Creole|
hu Hungarian|hy Armenian|hz Herero|ia Interlingua|id Indonesian|ie Interlingue|ig Igbo|ii Sichuan Yi|ik Inupiaq|
io Ido|is Icelandic|it Italian|iu Inuktitut|ja Japanese|jv Javanese|ka Georgian|kg Kongo|ki Kikuyu|kj Kuanyama|
kk Kazakh|kl Kalaallisut|km Khmer|kn Kannada|ko Korean|kr Kanuri|ks Kashmiri|ku Kurdish|kv Komi|kw Cornish|
ky Kyrgyz|la Latin|lb Luxembourgish|lg Ganda|li Limburgish|ln Lingala|lo Lao|lt Lithuanian|lu Luba-Katanga|
lv Latvian|mg Malagasy|mh Marshallese|mi Maori|mk Macedonian|ml Malayalam|mn Mongolian|mr Marathi|ms Malay|
mt Maltese|my Burmese|na Nauru|nb Norwegian Bokmal|nd North Ndebele|ne Nepali|ng Ndonga|nl Dutch|
nn Norwegian Nynorsk|no Norwegian|nr South Ndebele|nv Navajo|ny Chichewa|oc Occitan|oj Ojibwa|om Oromo|or Odia|
os Ossetian|pa Punjabi|pi Pali|pl Polish|ps Pashto|pt Portuguese|qu Quechua|rm Romansh|rn Kirundi|ro Romanian|
ru Russian|rw Kinyarwanda|sa Sanskrit|sc Sardinian|sd Sindhi|se Northern Sami|sg Sango|si Sinhala|sk Slovak|
sl Slovenian|sm Samoan|sn Shona|so Somali|sq Albanian|sr Serbian|ss Swati|st Southern Sotho|su Sundanese|
sv Swedish|sw Swahili|ta Tamil|te Telugu|tg Tajik|th Thai|ti Tigrinya|tk Turkmen|tl Tagalog|tn Tswana|to Tongan|
tr Turkish|ts Tsonga|tt Tatar|tw Twi|ty Tahitian|ug Uyghur|uk Ukrainian|ur Urdu|uz Uzbek|ve Venda|vi Vietnamese|
vo Volapuk|wa Walloon|wo Wolof|xh Xhosa|yi Yiddish|yo Yoruba|za Zhuang|zh Chinese|zu Zulu
"""
_LANGUAGE_NAMES: Dict[str, str] = {
    entry.strip()[:2]: entry.strip()[3:]
    for entry in _ISO_639_1.replace("\n", "").split("|")
    if entry.strip()
}
_LANGUAGE_NAMES.update(LANGUAGE_CODES_WITHOUT_ISO_639_1)  # yue: Cantonese
_LANGUAGE_BY_NAME: Dict[str, str] = {name.lower(): name for name in _LANGUAGE_NAMES.values()}
_LANGUAGE_BY_NAME.update({"mandarin": "Chinese", "filipino": "Filipino", "farsi": "Persian"})

_KEYSCALE_RE = re.compile(
    r"^\s*(?P<tonic>[A-Ga-g])"
    r"(?:\s*(?P<acc>#|♯|♭|b(?=$|[\s\-mM])|-?\s*sharp|-?\s*flat))?"
    r"(?:\s*-?\s*(?P<mode>[A-Za-z]+))?\s*$",
    re.IGNORECASE,
)
KEYSCALE_FORMS = "C, C major, Am, A minor, A-minor, F# minor, F sharp minor, Bb, B flat major, Ebm"


def minimax_music3_language_name(language: object) -> str:
    """The English name of a vocal language: "en", "fr-FR", "pt_BR", "French" -> "English",
    "French", "Portuguese", "French". Raises MusicRequestError for anything else."""

    text = _clean_space(language)
    lowered = text.lower()
    if lowered in _LANGUAGE_BY_NAME:
        return _LANGUAGE_BY_NAME[lowered]
    base = re.split(r"[-_]", lowered, maxsplit=1)[0]
    if base in _LANGUAGE_NAMES and re.fullmatch(r"[a-z]{2,3}(?:[-_][a-z0-9]{2,8})*", lowered):
        return _LANGUAGE_NAMES[base]
    raise MusicRequestError(
        f"Unrecognised vocal language {language!r}; use an ISO 639-1 code (en, fr, pt, ja, optionally with a "
        "region such as fr-FR or pt_BR; yue for Cantonese) or an English language name (French, Portuguese, Japanese).",
        named_by_source="vocal_language",
    )


def _is_minimax_music3_target(backend: object) -> bool:
    kind = str(backend or "").strip().lower()
    if ":" in kind:
        kind = kind.split(":", 1)[1]
    return kind == "minimax-music3"


def _without_inferred_metadata(plan: MusicPromptPlan) -> MusicPromptPlan:
    """Keep only what the request supplied, on every planner path (deterministic,
    injected provider, host text service). Lyrics a planner wrote on request stay."""

    planner = str(plan.planner_backend or "").strip().lower()
    if planner in {"", "off"}:
        return plan  # pass-through: request values only
    generated = {str(name) for name in (plan.generated_fields or ())}
    dropped: Dict[str, Any] = {
        name: None for name in ("bpm", "keyscale", "timesignature", "vocal_language") if name in generated
    }
    for name in ("positive_styles", "negative_styles"):
        if name in generated:
            dropped[name] = ()
    deterministic = planner in {DeterministicMusicPlanner.planner_backend, "deterministic-fallback"}
    if deterministic:
        if "prompt" in generated:
            # A style-profile expansion names instruments, sections and moods the user
            # never asked for: keep the user's own words only.
            dropped["prompt"] = _strip_deterministic_template(plan.prompt)
            dropped["structured_prompt"] = False
    else:
        # An injected planner's voice/genre/instrument fields and section plan are its
        # inventions; and a caption it rewrote that states a tempo, key or metre the
        # user never gave is replaced by the user's own prompt.
        dropped["composition_plan"] = None
        stated = stated_facts(plan.prompt)
        own = stated_facts(plan.request_prompt or "")
        kept_bpm = {plan.bpm} if "bpm" not in dropped and plan.bpm is not None else set()
        kept_key = parse_keyscale(plan.keyscale)[0] if "keyscale" not in dropped and plan.keyscale else None
        kept_ts = {minimax_time_signature(plan.timesignature) or "4/4"} if "timesignature" not in dropped and plan.timesignature else set()
        own_tonics = {key[0] for key in own["key"]}
        invented = sorted(
            [f"{v} bpm" for v in stated["bpm"] - own["bpm"] - kept_bpm]
            + [f"key {k[0]}" for k in stated["key"] if k[0] not in own_tonics and k[0] != kept_key]
            + [f"{t} time" for t in stated["timesignature"] - own["timesignature"] - kept_ts]
        )
        if invented and plan.request_prompt:
            dropped["prompt"] = plan.request_prompt
            dropped["warnings"] = tuple(plan.warnings) + (PLANNER_CAPTION_REPLACED,)
            warn_request(
                f"The text planner's caption stated {', '.join(sorted(set(invented)))}, which the request did not give; "
                "MiniMax-Music3 receives your own prompt instead.",
                PLANNER_CAPTION_REPLACED,
            )
    return replace(plan, **dropped) if dropped else plan


def _strip_deterministic_template(prompt: str) -> str:
    """The user's prompt inside a deterministic `enhance_caption` expansion."""

    text = str(prompt or "")
    cut = len(text)
    for marker in (
        *(profile.caption for profile in _STYLE_PROFILES),
        _DEFAULT_PROFILE.caption,
        "Long-form structure:",
        "Target duration is about",
    ):
        index = text.find(marker)
        if 0 <= index < cut:
            cut = index
    return text[:cut].rstrip(" .") or text


def _targets_minimax_music3(backend: object, model_id: object) -> bool:
    if _is_minimax_music3_target(backend):
        return True
    text = str(model_id or "").strip()
    if not text:
        return False
    if text.lower() == "minimaxai/minimax-music3":
        return True
    try:
        from .model_capabilities import default_registry

        return "minimax-music3" in {str(k) for k in default_registry().get(text).backend_kinds}
    except Exception:
        return False


def _plan_has_planning_content(plan: MusicPromptPlan) -> bool:
    """True when planning was explicitly asked for: an injected planner, or an enhance request.

    Planning stays opt-in: a pass-through plan (planner off) or a deterministic plan
    without an enhance request is not rewritten into a structured caption.
    """

    planner = str(plan.planner_backend or "").strip().lower()
    if planner in {"", "off"}:
        return False
    # Only an explicit enhance request restructures the caption, whichever planner ran;
    # explicit bpm/key/styles otherwise reach the model as caption hints added by the
    # backend, and the prompt itself stays as written.
    return bool(plan.enhanced_prompt)


def _canonical_minimax_tag(tag: str) -> Optional[str]:
    text = str(tag or "").strip().lower()
    text = re.split(r"\s+[-–—:]\s*|:", text)[0].strip()
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-?\d+$", "", text)
    text = re.sub(r"^(?:final|last|first|second|third|double|repeat|main)-", "", text)
    text = _MINIMAX_TAG_SYNONYMS.get(text, text)
    if text.endswith("-solo"):
        text = "solo"
    return text if text in MINIMAX_MUSIC3_SECTION_TAGS else None


def canonicalize_minimax_music3_section_tags(lyrics: str) -> str:
    """Rewrite section tags the checkpoint knows in its spelling (``[Verse 1]`` -> ``[verse]``).

    Tags it does not know are left as written (the checkpoint lower-cases them).
    Lyric lines are never changed.
    """

    out = []
    for line in str(lyrics or "").split("\n"):
        stripped = line.strip()
        if stripped and not _TAG_RE.sub("", stripped).strip():
            line = _TAG_RE.sub(
                lambda match: f"[{_canonical_minimax_tag(match.group(1)) or match.group(1)}]", stripped
            )
        out.append(line)
    return "\n".join(out)


def normalize_minimax_music3_lyrics(lyrics: str) -> str:
    """Put each section tag on its own line (so the words after it are sung) and
    spell known tags the way MiniMax-Music3 was trained on."""

    from .runtimes.minimax_music3.contract import split_inline_section_tags

    return canonicalize_minimax_music3_section_tags(split_inline_section_tags(str(lyrics or ""))).strip()


def _composition_sections(composition_plan: Any) -> Tuple[Dict[str, Any], ...]:
    if composition_plan is None:
        return ()
    raw_sections = getattr(composition_plan, "sections", None)
    if raw_sections is None and isinstance(composition_plan, Mapping):
        raw_sections = composition_plan.get("sections")
    out = []
    for section in raw_sections or ():
        if isinstance(section, Mapping):
            item = dict(section)
        elif hasattr(section, "to_dict"):
            item = dict(section.to_dict())
        else:
            continue
        name = _clean_space(item.get("name") or item.get("section_name"))
        if not name:
            continue
        styles = item.get("positive_styles") or item.get("positive_local_styles") or ()
        if isinstance(styles, str):
            styles = (styles,)
        duration_ms = item.get("duration_ms")
        try:
            duration_ms = int(duration_ms) if duration_ms is not None else None
        except (TypeError, ValueError):
            duration_ms = None
        out.append({"name": name, "duration_ms": duration_ms, "styles": _dedupe_tuple(tuple(styles))})
    return tuple(out)


def _sentence(text: str) -> str:
    clean = _clean_space(text)
    return clean if not clean or clean[-1] in ".!?" else f"{clean}."


def parse_keyscale(keyscale: object) -> Tuple[str, str]:
    """(tonic, scale) from the usual ways of writing a key; ValueError when it is not one.

    Tonic spelling: letter plus " sharp" or " flat" ("F sharp", "B flat"); a bare letter
    ("C") is the major key, the usual convention.
    """

    text = _clean_space(keyscale)
    match = _KEYSCALE_RE.match(text) if text else None
    mode_raw = (match.group("mode") or "") if match else ""
    if mode_raw in {"M"} or mode_raw.lower() in {"", "major", "maj"}:
        scale = "major"
    elif mode_raw == "m" or mode_raw.lower() in {"minor", "min"}:
        scale = "minor"
    else:
        match = None
    if match is None:
        raise MusicRequestError(f"Unrecognised key {keyscale!r}; use a form such as {KEYSCALE_FORMS}.", named_by_source="keyscale")
    acc = (match.group("acc") or "").replace(" ", "").replace("-", "").lower()
    accidental = {"#": " sharp", "♯": " sharp", "sharp": " sharp", "b": " flat", "♭": " flat", "flat": " flat"}.get(acc, "")
    return match.group("tonic").upper() + accidental, scale


_TS_RE = re.compile(r"^\s*(\d{1,2})(?:\s*/\s*(\d{1,2}))?\s*$")


def minimax_time_signature(value: object) -> str:
    """"3" -> "3/4", "6/8" -> "6/8"; "" for 4/4 (not stated); ValueError for anything else."""

    text = _clean_space(value)
    if not text:
        return ""
    match = _TS_RE.match(text)
    if match is None or int(match.group(1)) < 1 or (match.group(2) and int(match.group(2)) not in {1, 2, 4, 8, 16, 32}):
        raise MusicRequestError(
            f"Unrecognised time signature {value!r}; use beats per bar or N/M, such as 3, 4, 6/8 or 7/8.",
            named_by_source="timesignature",
        )
    ts = f"{int(match.group(1))}/{int(match.group(2) or 4)}"
    return "" if ts == "4/4" else ts


# A note name in prose: capital letter (so "a minor detail" or "key change" is not a key),
# optional accidental, and no letter straight after it.
_NOTE_NAME = r"(?-i:[A-G])(?:\s?(?:#|♯|♭|sharp|flat)|(?-i:b))?(?![A-Za-z])"
# Unambiguous statements only: the trained phrasing and forms that cannot be read
# otherwise. Running prose ("in A minor", "in 3/4 full rooms", "A minor setback") is
# never read as a stated value: an explicit value is then appended (stating a value
# twice is harmless, dropping an explicit one is not), and no conflict is reported.
_STATED_BPM = (
    re.compile(r"\b(\d{2,3})\s*-?\s*bpm\b", re.IGNORECASE),
    re.compile(r"\bbpm\s*(?:is|:|=)\s*(\d{2,3})\b", re.IGNORECASE),
    re.compile(r"\b(\d{2,3})\s*beats per minute\b", re.IGNORECASE),
)
_STATED_KEY = (
    re.compile(rf"\bkey\s*(?:is|:|=)?\s*({_NOTE_NAME}),\s*and\s*scale\s*is\s*(major|minor)\b", re.IGNORECASE),
    re.compile(rf"\bkey\s*(?:is|of|:|=)\s*({_NOTE_NAME})[\s-]*(major|minor)\b", re.IGNORECASE),
)
_STATED_TS = (
    re.compile(r"\btime signature\s*(?:is|of|:|=)?\s*(\d{1,2}(?:/\d{1,2})?)", re.IGNORECASE),
    re.compile(r"\b(\d{1,2}/(?:2|4|8|16))\s*(?:time|meter|metre)\b", re.IGNORECASE),
)
_STATED_LANGUAGE = (re.compile(r"\b(?:sung|lyrics are|lyrics are sung|sings?|singing)\s+in\s+([A-Z][a-z]+)\b"),)


def stated_facts(text: object) -> Dict[str, set]:
    """Tempo, key, time signature and sung language that a caption states with a value.

    Used to decide whether an explicit request value must still be written into the
    caption (the caption does not state it), is already there (same value), or
    disagrees with the user's text (a conflict, reported, never resolved silently).
    """

    caption = str(text or "")
    facts: Dict[str, set] = {"bpm": set(), "key": set(), "timesignature": set(), "language": set()}
    for pattern in _STATED_BPM:
        facts["bpm"].update(int(m.group(1)) for m in pattern.finditer(caption))
    for pattern in _STATED_KEY:
        for m in pattern.finditer(caption):
            try:
                facts["key"].add(parse_keyscale(f"{m.group(1)} {m.group(2)}"))
            except ValueError:
                continue
    for pattern in _STATED_TS:
        for m in pattern.finditer(caption):
            try:
                facts["timesignature"].add(minimax_time_signature(m.group(1)) or "4/4")
            except ValueError:
                continue
    for pattern in _STATED_LANGUAGE:
        facts["language"].update(
            m.group(1).lower() for m in pattern.finditer(caption) if m.group(1).lower() in _LANGUAGE_BY_NAME
        )
    return facts


def key_is_stated(stated: set, key: Tuple[str, str]) -> bool:
    return key in stated


def looks_like_structured_caption(text: object) -> bool:
    """A caption already written in the checkpoint's structured layout (heading lines)."""

    lines = {line.strip() for line in str(text or "").splitlines()}
    return "Global Metadata" in lines and bool(lines & {"Vocal Details", "Arrangement"})


def _split_long_form_structure(prompt: str) -> Tuple[str, Tuple[str, ...]]:
    """Separate the deterministic planner's long-form section map from the prose."""

    match = re.search(r"Long-form structure:\s*(.*?)\.\s*(?:Add a clear change[^.]*\.)?", prompt)
    if match is None:
        return prompt, ()
    parts = tuple(_clean_space(p) for p in match.group(1).split(";") if _clean_space(p))
    rest = _clean_space(prompt[: match.start()] + " " + prompt[match.end():])
    return rest, parts


def _lyric_section_order(lyrics: Optional[str]) -> Tuple[str, ...]:
    if not isinstance(lyrics, str) or is_instrumental_lyrics(lyrics):
        return ()
    order = []
    for line in normalize_minimax_music3_lyrics(lyrics).split("\n"):
        stripped = line.strip()
        if stripped and not _TAG_RE.sub("", stripped).strip():
            for match in _TAG_RE.finditer(stripped):
                order.append(_canonical_minimax_tag(match.group(1)) or match.group(1).strip().lower())
    return tuple(order)


def _format_ms(value_ms: int) -> str:
    return _format_time(value_ms / 1000.0)


BPM_RANGE = (20, 300)


def _checked_timesignature(timesignature: object) -> str:
    """"4", "3" or "6/8"; anything else is refused."""

    ts = str(timesignature).strip()
    if not re.fullmatch(r"\d+(?:/\d+)?", ts):
        raise MusicRequestError(f"timesignature must look like 4, 3 or 6/8, got {timesignature!r}.", named_by_source="timesignature")
    return ts


def _checked_bpm(bpm: object) -> int:
    """A whole number of beats per minute in 20..300. A fractional value (119.6) is
    refused, never truncated: the caller asked for a tempo the model cannot be told."""

    problem = f"bpm must be a whole number between {BPM_RANGE[0]} and {BPM_RANGE[1]}, got {bpm!r}."
    if isinstance(bpm, bool):
        raise MusicRequestError(problem, named_by_source="bpm")
    try:
        value = float(bpm)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise MusicRequestError(problem, named_by_source="bpm") from None
    if not value == value or not value.is_integer() or not BPM_RANGE[0] <= value <= BPM_RANGE[1]:
        raise MusicRequestError(problem, named_by_source="bpm")
    return int(value)


def _style_list(styles: object) -> Tuple[str, ...]:
    if isinstance(styles, str):
        styles = re.split(r"[,\n]+", styles)
    return _dedupe_tuple(tuple(str(s).strip() for s in (styles or ()) if str(s).strip()))


def explicit_fact_hints(
    caption: str,
    *,
    bpm: object = None,
    keyscale: object = None,
    timesignature: object = None,
    styles: object = (),
    vocal_language: object = None,
) -> Tuple[List[str], List[str], List[Tuple[str, str]]]:
    """What explicit request values must still be written into `caption`, in the
    checkpoint's phrasing, and where the caption's own text disagrees with them.

    Returns ``(basic, vocal, conflicts)``: sentences for the metadata line ("bpm is 92.",
    "key is E, and scale is minor.", "time signature is 3/4.", "slide guitar, organ."),
    sentences for the vocal details ("The lyrics are sung in French."), and
    ``(code, message)`` pairs for values the caption states differently. A value the
    caption already states (in any common phrasing) is not repeated; a different value
    in the caption is kept as written and the explicit value is added: the request
    wins and the disagreement is reported, never resolved silently. Raises ValueError
    for a bpm outside 20 to 300, an unrecognised key or time signature.
    """

    stated = stated_facts(caption)
    basic: List[str] = []
    vocal: List[str] = []
    conflicts: List[Tuple[str, str]] = []

    def _conflict(kind: str, said: str, asked: str, sentence: str, appended: bool) -> None:
        what = f'"{sentence}" is added' if appended else f'"{sentence}" is already stated'
        conflicts.append((
            f"prompt_conflict_{kind}",
            f"The prompt says {said} and the request asks for {asked}: the prompt is kept as written and {what}, "
            "so the model receives both. Remove one of them for a clear instruction.",
        ))

    if bpm is not None and str(bpm).strip():
        value = _checked_bpm(bpm)
        sentence = f"bpm is {value}."
        if value not in stated["bpm"]:
            basic.append(sentence)
        others = stated["bpm"] - {value}
        if others:
            _conflict("bpm", ", ".join(f"{v} bpm" for v in sorted(others)), f"{value} bpm", sentence, value not in stated["bpm"])
    if keyscale is not None and str(keyscale).strip():
        key = parse_keyscale(keyscale)
        sentence = f"key is {key[0]}, and scale is {key[1]}."
        if not key_is_stated(stated["key"], key):
            basic.append(sentence)
        others = stated["key"] - {key}
        if others:
            _conflict("key", ", ".join(sorted(f"{t} {m}" for t, m in others)), f"{key[0]} {key[1]}", sentence, key not in stated["key"])
    if timesignature is not None and str(timesignature).strip():
        ts = minimax_time_signature(timesignature) or "4/4"
        sentence = f"time signature is {ts}."
        others = stated["timesignature"] - {ts}
        if ts not in stated["timesignature"] and (ts != "4/4" or others):
            basic.append(sentence)
        if others:
            _conflict("timesignature", ", ".join(f"{t} time" for t in sorted(others)), f"{ts} time", sentence, ts not in stated["timesignature"])
    missing = [s for s in _style_list(styles) if not re.search(rf"(?<!\w){re.escape(s)}(?!\w)", caption, re.IGNORECASE)]
    if missing:
        basic.append(_sentence(", ".join(missing)))
    language = _clean_space(vocal_language)
    if language:
        name = minimax_music3_language_name(language)
        sentence = f"The lyrics are sung in {name}."
        if name.lower() not in stated["language"]:
            vocal.append(sentence)
        others = stated["language"] - {name.lower()}
        if others:
            _conflict("language", "sung in " + ", ".join(sorted(o.capitalize() for o in others)), name, sentence, name.lower() not in stated["language"])
    return basic, vocal, conflicts


def fact_conflicts(caption: str, **values: object) -> List[Tuple[str, str]]:
    return explicit_fact_hints(caption, **values)[2]


def insert_caption_hints(caption: str, basic: Sequence[str], vocal: Sequence[str]) -> str:
    """Add hint sentences where the checkpoint expects them.

    A structured caption gets them on its ``Basic Attributes:`` line and in its
    ``Vocal Details`` section; a free-text caption gets one extra line.
    """

    if not basic and not vocal:
        return caption
    if not looks_like_structured_caption(caption) and "Global Metadata" not in caption.splitlines():
        return f"{caption.rstrip()}\n{' '.join([*basic, *vocal])}"
    lines = caption.rstrip().split("\n")

    def _index(prefix: str) -> int:
        return next((i for i, line in enumerate(lines) if line.strip().startswith(prefix)), -1)

    if basic:
        i = _index("Basic Attributes:")
        if i >= 0:
            lines[i] = f"{lines[i].rstrip()} {' '.join(basic)}"
        else:
            lines.insert(_index("Global Metadata") + 1, "Basic Attributes: " + " ".join(basic))
    if vocal:
        i = _index("Vocal Style:")
        if i >= 0:
            lines[i] = f"{lines[i].rstrip()} {' '.join(vocal)}"
        else:
            j = _index("Vocal Details")
            if j < 0:
                j = _index("Arrangement")
                lines.insert(j if j >= 0 else len(lines), "Vocal Details")
                j = j if j >= 0 else len(lines) - 1
            lines.insert(j + 1, "Vocal Style: " + " ".join(vocal))
    return "\n".join(lines)


def render_minimax_music3_caption(plan: MusicPromptPlan) -> str:
    """Render a plan as MiniMax-Music3's structured caption.

    Heading lines ``Global Metadata`` and, when they have content, ``Vocal Details`` and
    ``Arrangement``, each followed by ``Label: value`` lines. Every value is one the
    request supplied: its prompt (``Overview``), bpm, key, time signature and styles
    (``Basic Attributes``, in the reference order: tempo, key, then genre/style), sung
    language, and the section order of its lyrics. Nothing is inferred or filled in:
    a fact the request did not give is omitted. Without sung lyrics the piece is
    instrumental and the vocal section says so.
    """

    overview, long_form_parts = _split_long_form_structure(_clean_lines(plan.prompt))
    # The lyrics decide: sung lyrics are never described as "no vocals".
    instrumental = not _has_explicit_lyrics(plan.lyrics)
    sections = _composition_sections(plan.composition_plan)
    lyric_order = _lyric_section_order(plan.lyrics)

    lines = ["Global Metadata"]
    basic, vocal, _conflicts = explicit_fact_hints(
        "",
        bpm=plan.bpm,
        keyscale=plan.keyscale,
        timesignature=plan.timesignature,
        styles=plan.positive_styles,
        vocal_language=None if instrumental else plan.vocal_language,
    )
    if basic:
        lines.append("Basic Attributes: " + " ".join(basic))
    if overview:
        lines.append(f"Overview: {_sentence(overview)}")

    if instrumental:
        lines += ["Vocal Details", "Vocals: none. This is an instrumental piece with no singing."]
    elif vocal:
        lines += ["Vocal Details", "Vocal Style: " + " ".join(vocal)]

    arrangement = []
    if sections:
        timed = all(s["duration_ms"] for s in sections)
        start_ms = 0
        for section in sections:
            label = section["name"][:1].upper() + section["name"][1:]
            if timed:
                end_ms = start_ms + int(section["duration_ms"])
                label = f"{label} ({_format_ms(start_ms)}-{_format_ms(end_ms)})"
                start_ms = end_ms
            arrangement.append(f"{label}: {_sentence(', '.join(section['styles']))}" if section["styles"] else f"{label}.")
    elif long_form_parts:
        for part in long_form_parts:
            span, _, phrase = part.partition(" ")
            arrangement.append(f"Section {span}: {_sentence(phrase or span)}")
    elif lyric_order:
        arrangement.append("Section Order: " + _sentence(", ".join(lyric_order)))
    if arrangement:
        lines.append("Arrangement")
        lines.extend(arrangement)
    return "\n".join(lines)


def _create_deterministic_prompt_plan(request: MusicPlanningRequest) -> MusicPromptPlan:
    if _targets_minimax_music3(request.backend, request.model_id):
        return _create_minimax_music3_prompt_plan(request)
    raw_prompt = _clean_lines(request.prompt) or "music"
    profile = _select_profile(raw_prompt)
    wants_auto_lyrics = bool(request.auto_lyrics) or is_auto_lyrics_value(request.lyrics)
    profile_instrumental = (
        _profile_defaults_instrumental(profile)
        and not wants_auto_lyrics
        and not (isinstance(request.lyrics, str) and request.lyrics.strip())
    )
    explicit_lyrics = _has_explicit_lyrics(request.lyrics)
    wants_instrumental = (
        bool(request.instrumental)
        or is_instrumental_lyrics(request.lyrics)
        or (_looks_instrumental(raw_prompt) and not explicit_lyrics)
        or profile_instrumental
    )
    generated_fields = []
    warnings = []
    if _looks_instrumental(raw_prompt) and explicit_lyrics and not request.instrumental:
        warnings.append(_PROMPT_INSTRUMENTAL_LYRICS_KEPT)

    effective_lyrics: Optional[str]
    generated_lyrics = False
    if wants_instrumental:
        effective_lyrics = "[Instrumental]"
        generated_fields.append("lyrics")
    elif wants_auto_lyrics:
        effective_lyrics = generate_lyrics(raw_prompt, profile=profile)
        generated_lyrics = True
        generated_fields.append("lyrics")
        warnings.append("template_lyrics")
    elif isinstance(request.lyrics, str) and request.lyrics.strip():
        effective_lyrics = request.lyrics.strip()
    else:
        effective_lyrics = None

    use_structure = bool(request.structure_prompt) and _needs_long_form_structure(request.duration_s)
    # Enhancement is strictly opt-in (explicit flag, or a feature that needs a
    # caption: structure maps, auto-lyrics). Style profiles must never force it:
    # controlled A/B generations showed long template captions reliably degrade
    # guided (non-distilled) ACE-Step XL output — sometimes into unpitched
    # noise-sweep collapse — while the same seeds with the raw prompt (with or
    # without the profile's bpm/keyscale/timesignature hints) generate music.
    # The guidance-distilled turbo checkpoint tolerates, and can even benefit
    # from, the expanded captions; users get them back with --enhance-prompt.
    should_enhance = bool(request.enhance_prompt) or wants_auto_lyrics or use_structure
    # For checkpoints the registry marks caption-sensitive, features that merely
    # need a caption (structure maps, auto-lyrics) render it compactly — the raw
    # prompt plus the section map, none of the template prose. An explicit
    # enhance request still wins, with a provenance warning.
    caption_sensitive = _model_is_caption_sensitive(request.model_id)
    compact_caption = caption_sensitive and not bool(request.enhance_prompt)
    if should_enhance and caption_sensitive:
        warnings.append(
            "caption_expansion_on_caption_sensitive_model"
            if request.enhance_prompt
            else "compact_caption_for_caption_sensitive_model"
        )
    effective_prompt = (
        enhance_caption(
            raw_prompt,
            profile=profile,
            duration_s=request.duration_s,
            include_structure=use_structure,
            compact=compact_caption,
        )
        if should_enhance
        else raw_prompt
    )
    if effective_prompt != raw_prompt:
        generated_fields.append("prompt")
    inferred_bpm = request.bpm if request.bpm is not None else (profile.bpm if should_enhance or wants_auto_lyrics else None)
    inferred_keyscale = request.keyscale if request.keyscale else (profile.keyscale if should_enhance or wants_auto_lyrics else None)
    inferred_timesignature = (
        request.timesignature if request.timesignature else (profile.timesignature if should_enhance or wants_auto_lyrics else None)
    )
    if request.bpm is None and inferred_bpm is not None:
        generated_fields.append("bpm")
    if not request.keyscale and inferred_keyscale:
        generated_fields.append("keyscale")
    if not request.timesignature and inferred_timesignature:
        generated_fields.append("timesignature")

    return MusicPromptPlan(
        prompt=effective_prompt,
        lyrics=effective_lyrics,
        vocal_language=request.vocal_language,
        bpm=inferred_bpm,
        keyscale=inferred_keyscale,
        timesignature=inferred_timesignature,
        enhanced_prompt=bool(should_enhance and effective_prompt != raw_prompt),
        structured_prompt=use_structure,
        generated_lyrics=generated_lyrics,
        instrumental=wants_instrumental,
        planner_backend=DeterministicMusicPlanner.planner_backend,
        generated_fields=_dedupe_tuple(generated_fields),
        confidence=0.35 if generated_fields else None,
        warnings=_dedupe_tuple(warnings),
    )


def _create_minimax_music3_prompt_plan(request: MusicPlanningRequest) -> MusicPromptPlan:
    """Deterministic plan for MiniMax-Music3: nothing invented, nothing ACE-Step-shaped.

    The user's prompt is kept as written; bpm, key and time signature come only from
    the request; no style-profile prose, no auto long-form section map (its phrases name
    instruments the user never asked for). An explicit enhance request only marks the
    plan for the structured-caption rendering, which states request facts alone.
    """

    raw_prompt = _clean_lines(request.prompt) or "music"
    explicit_lyrics = _has_explicit_lyrics(request.lyrics)
    wants_auto_lyrics = bool(request.auto_lyrics) or is_auto_lyrics_value(request.lyrics)
    warnings = []
    generated_fields = []
    if _looks_instrumental(raw_prompt) and explicit_lyrics and not request.instrumental:
        warnings.append(_PROMPT_INSTRUMENTAL_LYRICS_KEPT)
    instrumental = (
        bool(request.instrumental)
        or is_instrumental_lyrics(request.lyrics)
        or (_looks_instrumental(raw_prompt) and not explicit_lyrics)
    )
    generated_lyrics = False
    lyrics: Optional[str]
    if instrumental:
        lyrics = "[Instrumental]"
    elif explicit_lyrics:
        lyrics = str(request.lyrics).strip()
    elif wants_auto_lyrics:
        language = _clean_space(request.vocal_language).lower()
        if language and language not in {"en", "english", "en-us", "en-gb", "en_us", "en_gb"}:
            raise ValueError(
                f"Auto-lyrics in {minimax_music3_language_name(request.vocal_language)} are not available: the "
                "built-in lyric templates are English only, and MiniMax-Music3 would sing English words. Write the "
                "lyrics (CLI: --lyrics or --lyrics-file), or let a text planner write them (AbstractCore: a host text "
                "service with music_text_planner_mode='auto'; Python: MusicManager(text_planner=...))."
            )
        lyrics = generate_lyrics(raw_prompt, profile=_select_profile(raw_prompt))
        generated_lyrics = True
        generated_fields.append("lyrics")
        warnings.append("template_lyrics")
    else:
        lyrics = None
    return MusicPromptPlan(
        prompt=raw_prompt,
        lyrics=lyrics,
        vocal_language=request.vocal_language,
        bpm=request.bpm,
        keyscale=request.keyscale,
        timesignature=request.timesignature,
        enhanced_prompt=bool(request.enhance_prompt),
        structured_prompt=False,
        generated_lyrics=generated_lyrics,
        instrumental=instrumental,
        planner_backend=DeterministicMusicPlanner.planner_backend,
        generated_fields=_dedupe_tuple(generated_fields),
        confidence=0.35 if generated_fields else None,
        warnings=_dedupe_tuple(warnings),
    )


def _call_planning_provider(provider: Any, request: MusicPlanningRequest) -> Any:
    create_plan = getattr(provider, "create_plan", None)
    if callable(create_plan):
        return create_plan(request)
    plan_music_text = getattr(provider, "plan_music_text", None)
    if callable(plan_music_text):
        return plan_music_text(request.to_dict())
    if callable(provider):
        return provider(request.to_dict())
    raise TypeError("music text planner must be callable or expose create_plan/plan_music_text")


def _coerce_music_prompt_plan(value: Any) -> MusicPromptPlan:
    if isinstance(value, MusicPromptPlan):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("music text planner must return MusicPromptPlan or mapping")
    raw = dict(value)
    dropped_fields: List[str] = []

    def _optional_str(name: str) -> Optional[str]:
        item = raw.get(name)
        if item is None:
            return None
        if not isinstance(item, str):
            # A dict or list printed with str() must never be sung or put in a caption.
            dropped_fields.append(name)
            return None
        text = item.strip()
        return text or None

    def _tuple_str(name: str) -> Tuple[str, ...]:
        item = raw.get(name)
        if item is None:
            return ()
        if isinstance(item, str):
            return (item,) if item.strip() else ()
        if isinstance(item, Sequence):
            return tuple(str(v).strip() for v in item if str(v).strip())
        return (str(item).strip(),)

    confidence = raw.get("confidence")
    try:
        confidence_f = float(confidence) if confidence is not None else None
    except Exception:
        confidence_f = None

    prompt = _optional_str("prompt") or ""
    lyrics = _optional_str("lyrics")
    for name in ("vocal_language", "keyscale", "timesignature", "planner_model"):
        _optional_str(name)  # records non-text values; the fields are read again below
    if dropped_fields:
        warn_request(
            f"The text planner returned non-text {', '.join(sorted(set(dropped_fields)))}: ignored.",
            PLANNER_FIELD_NOT_TEXT,
        )
    # A music fact the planner wrote (a language model's text) is sent only when it is one
    # the backends take; an invented value is dropped here, so it can never fail the request.
    unrecognised: List[str] = []

    def _fact(name: str, check: Callable[[object], object]) -> Any:
        item = raw.get(name)
        if item is None or (isinstance(item, str) and not item.strip()):
            return None
        try:
            return check(item)
        except Exception:
            unrecognised.append(f"{name} {item!r}")
            return None

    vocal_language = _fact("vocal_language", lambda v: (minimax_music3_language_name(v), str(v).strip())[1])
    bpm = _fact("bpm", _checked_bpm)
    keyscale = _fact("keyscale", lambda v: (parse_keyscale(v), str(v).strip())[1])
    timesignature = _fact("timesignature", _checked_timesignature)
    if unrecognised:
        warn_request(
            f"The text planner returned {', '.join(unrecognised)}, which is not a value the models take: ignored.",
            PLANNER_FIELD_NOT_RECOGNISED,
        )
    return MusicPromptPlan(
        prompt=prompt,
        lyrics=lyrics,
        vocal_language=vocal_language,
        bpm=bpm,
        keyscale=keyscale,
        timesignature=timesignature,
        positive_styles=_tuple_str("positive_styles"),
        negative_styles=_tuple_str("negative_styles"),
        enhanced_prompt=bool(raw.get("enhanced_prompt", False)),
        structured_prompt=bool(raw.get("structured_prompt", False)),
        generated_lyrics=bool(raw.get("generated_lyrics", False)),
        instrumental=bool(raw.get("instrumental", False)),
        planner_backend=str(raw.get("planner_backend") or raw.get("planner_id") or "injected"),
        planner_model=_optional_str("planner_model"),
        generated_fields=_tuple_str("generated_fields"),
        confidence=confidence_f,
        warnings=_tuple_str("warnings")
        + ((PLANNER_FIELD_NOT_TEXT,) if dropped_fields else ())
        + ((PLANNER_FIELD_NOT_RECOGNISED,) if unrecognised else ()),
        composition_plan=raw.get("composition_plan"),
        raw={k: v for k, v in raw.items() if k not in _PLAN_FIELD_NAMES},
    )


def _model_is_caption_sensitive(model_id: Optional[str]) -> bool:
    """Look up whether the registry marks this checkpoint as caption-sensitive."""

    text = str(model_id or "").strip()
    if not text:
        return False
    try:
        from .model_capabilities import default_registry

        return bool(default_registry().get(text).caption_sensitive)
    except Exception:
        return False  # unknown ids keep the default caption policy


def enhance_caption(
    prompt: str,
    *,
    profile: Optional[_StyleProfile] = None,
    duration_s: Optional[float] = None,
    include_structure: bool = False,
    compact: bool = False,
) -> str:
    """Expand a short caption into a detailed music-generation caption.

    ``compact=True`` keeps only the user's prompt plus the long-form section map
    (when requested), dropping all template prose. This is the rendering used
    for caption-sensitive checkpoints, whose output degrades under long dense
    instruction captions.
    """

    clean = _clean_space(prompt) or "music"
    prof = profile or _select_profile(clean)
    if compact:
        if include_structure:
            return f"{clean}. {_long_form_structure_text(prof, duration_s)}"
        return clean
    duration_text = ""
    if duration_s is not None and float(duration_s) > 0:
        duration_text = f" Target duration is about {int(round(float(duration_s)))} seconds."
    structure_text = f" {_long_form_structure_text(prof, duration_s)}" if include_structure else ""
    continuity_text = f" {_continuity_constraint(prof, duration_s)}"
    return (
        f"{clean}. {prof.caption}{duration_text}{structure_text}{continuity_text} "
        "Keep the arrangement musical and varied with changing chord voicings, counter-melodies, fills, "
        "and evolving texture across sections."
    )


def generate_lyrics(prompt: str, *, profile: Optional[_StyleProfile] = None) -> str:
    """Generate simple structured lyrics from a prompt without external services."""

    clean = _clean_space(prompt) or "music"
    prof = profile or _select_profile(clean)
    words = _theme_words(clean, prof)
    a, b, c, d, e, f = words[:6]
    title = _title_from_prompt(clean)
    return "\n".join(
        [
            f"[Intro - {title}]",
            f"{a.capitalize()} wakes beneath the {b}",
            f"Drums are calling through the {c}",
            "",
            "[Verse 1]",
            f"We walk the line where the {d} begins",
            f"With open hands and weathered skin",
            f"The {e} is rising, the road is wide",
            f"We carry the {f} through the turning tide",
            "",
            "[Pre-Chorus]",
            f"Hold the rhythm, hold the flame",
            "Every shadow learns our name",
            "",
            "[Chorus]",
            f"Raise the {a}, let the {b} sing",
            f"Through the {c}, hear the echoes ring",
            f"We are the spark, we are the sign",
            f"Moving as one across the line",
            "",
            "[Bridge]",
            f"If the {d} falls and the night is long",
            f"We answer back with a louder song",
            "",
            "[Final Chorus]",
            f"Raise the {a}, let the {b} sing",
            f"Through the {c}, hear the echoes ring",
            f"We are the spark, we are the sign",
            "Fading into the morning light",
        ]
    )


def _select_profile(prompt: str) -> _StyleProfile:
    text = prompt.lower()
    if any(
        k in text
        for k in (
            "r-type",
            "rtype",
            "r type",
            "space shooter",
            "shooter game",
            "shoot'em up",
            "shoot em up",
            "shmup",
            "bullet hell",
            "spaceship",
            "space battle",
            "side-scrolling shooter",
            "scrolling shooter",
        )
    ):
        return _profile_by_name("arcade_shooter")
    if any(k in text for k in ("mario", "mario bros", "mario bross", "platformer", "platform game", "jump and run")):
        return _profile_by_name("arcade_platformer")
    if any(k in text for k in ("video game", "game music", "arcade", "chiptune", "8-bit", "16-bit", "8 bit", "16 bit")):
        return _profile_by_name("arcade_action")
    if any(k in text for k in ("fantasy", "heroic", "epic", "barbarian", "conan", "orchestral", "cinematic", "battle")):
        return _STYLE_PROFILES[0]
    if any(k in text for k in ("lo-fi", "lofi", "ambient", "study", "chill", "downtempo")):
        return _STYLE_PROFILES[1]
    if any(k in text for k in ("synthwave", "retrowave", "cyber", "neon")):
        return _STYLE_PROFILES[2]
    if any(k in text for k in ("rock", "guitar", "punk", "metal")):
        return _STYLE_PROFILES[3]
    if any(k in text for k in ("jazz", "swing", "bebop", "sax")):
        return _STYLE_PROFILES[4]
    if any(k in text for k in ("piano", "keys", "solo piano")):
        return _STYLE_PROFILES[5]
    if any(k in text for k in ("electronic", "edm", "techno", "house", "trance", "dance")):
        return _STYLE_PROFILES[6]
    return _DEFAULT_PROFILE


def _profile_defaults_instrumental(profile: _StyleProfile) -> bool:
    return profile.name in {"arcade_shooter", "arcade_platformer", "arcade_action"}


def _profile_by_name(name: str) -> _StyleProfile:
    for profile in _STYLE_PROFILES:
        if profile.name == name:
            return profile
    return _DEFAULT_PROFILE


def _continuity_constraint(profile: _StyleProfile, duration_s: Optional[float]) -> str:
    try:
        long_form = duration_s is not None and float(duration_s) >= 45.0
    except (TypeError, ValueError):
        long_form = False
    if profile.name in {"arcade_shooter", "arcade_platformer", "arcade_action"}:
        return (
            "Keep a continuous gameplay loop: drums, bass, or arpeggio remain audible through every transition; "
            "use quick fills and pickups between sections, with no empty gaps and no long fade-out before the final hit."
        )
    if long_form:
        return (
            "Keep audible musical continuity through section changes; use fills, pickups, or crossfades instead of empty gaps, "
            "and keep the ending musical until the final beat."
        )
    return "Use smooth transitions and keep the musical pulse audible."


def _looks_instrumental(prompt: str) -> bool:
    text = prompt.lower()
    return any(k in text for k in ("instrumental", "no vocals", "without vocals", "no lyrics"))


def _needs_long_form_structure(duration_s: Optional[float]) -> bool:
    if duration_s is None:
        return False
    try:
        return float(duration_s) >= 45.0
    except (TypeError, ValueError):
        return False


def _long_form_structure_text(profile: _StyleProfile, duration_s: Optional[float]) -> str:
    try:
        duration = max(45.0, float(duration_s or 0.0))
    except (TypeError, ValueError):
        duration = 60.0
    sections = _section_phrases(profile)
    edges = (0.0, 0.12, 0.28, 0.45, 0.63, 0.80, 0.93, 1.0)
    parts = []
    for idx, phrase in enumerate(sections):
        start = _format_time(duration * edges[idx])
        end = _format_time(duration * edges[idx + 1])
        parts.append(f"{start}-{end} {phrase}")
    return (
        "Long-form structure: "
        + "; ".join(parts)
        + ". Add a clear change at each section boundary and avoid holding one motif for more than 8 bars."
    )


def _section_phrases(profile: _StyleProfile) -> tuple[str, ...]:
    by_profile = {
        "heroic_fantasy": (
            "sparse modal motif in low strings with distant war drums",
            "ostinato strings enter with horn responses",
            "brass main theme expands over timpani",
            "contrasting bridge with choir pads and lighter percussion",
            "full brass and wide drums reach the climax",
            "main theme returns with counter-melody",
            "final cadence and cinematic release",
        ),
        "ambient_lofi": (
            "warm keys and room tone introduce the harmony",
            "dusty drums and rounded bass establish the groove",
            "new melodic fragment answers the first theme",
            "filtered breakdown with pads and soft texture",
            "full groove returns with extra chord color",
            "reduced drums and bass variation",
            "gentle outro with fading keys",
        ),
        "synthwave": (
            "pulsing bass fades in under wide pads",
            "analog arpeggio and gated drums establish motion",
            "bright lead hook states the main theme",
            "breakdown with filtered pads and tom fills",
            "full chorus lift with lead synth counterline",
            "bass variation and reprise of the hook",
            "wide pad outro with fading arpeggio",
        ),
        "rock": (
            "drums and muted guitar introduce the riff",
            "driving bass locks with rhythm guitars",
            "lead motif opens into the main section",
            "contrasting bridge with lighter dynamics",
            "full-band chorus payoff with fills",
            "riff returns with added lead guitar",
            "tight final hit and decay",
        ),
        "jazz": (
            "piano voicings and brushed cymbals set the room",
            "walking bass enters with a relaxed swing feel",
            "horn phrase states the main theme",
            "improvised call-and-response bridge",
            "ensemble lift with stronger ride pattern",
            "theme reprise with tasteful fills",
            "soft tag ending",
        ),
        "piano": (
            "simple left-hand pulse and quiet melody",
            "fuller chords support the main theme",
            "strings enter under a higher piano line",
            "contrasting middle with softer dynamics",
            "cinematic build and widened harmony",
            "theme reprise in a higher register",
            "resolved final chord",
        ),
        "electronic": (
            "filtered groove and sub pulse fade in",
            "crisp drums and bass movement establish the rhythm",
            "lead synth motif defines the hook",
            "breakdown with texture and rising filter",
            "full drop with layered synth counterline",
            "groove variation and hook reprise",
            "stripped outro with echo tail",
        ),
        "arcade_shooter": (
            "tight electronic drum loop and pulsing minor synth bass launch immediately",
            "rapid arpeggio ostinato enters with short snare fills",
            "lead synth states a tense space-battle hook over driving percussion",
            "brief danger bridge shifts harmony while the bass pulse continues",
            "full-intensity shooter theme with extra counterline and crash hits",
            "hook returns with faster fills and brighter lead variations",
            "loopable final hit that stays energetic to the end",
        ),
        "arcade_platformer": (
            "bouncy square-wave bass and bright drum groove start the loop",
            "playful lead motif answers with short melodic jumps",
            "main platform theme opens with syncopated percussion",
            "brief bonus-room bridge changes harmony while the rhythm keeps moving",
            "full cheerful hook with octave lead and quick drum fills",
            "theme reprise adds a counter-melody",
            "loopable final tag with a clean upbeat hit",
        ),
        "arcade_action": (
            "drum loop and bass line establish gameplay momentum",
            "short synth motif enters with quick fills",
            "main hook opens into a stronger action groove",
            "compact bridge changes harmony without dropping the pulse",
            "full action theme peaks with layered lead and percussion",
            "hook reprise adds variation and fills",
            "loopable final tag that remains audible to the end",
        ),
    }
    return by_profile.get(
        profile.name,
        (
            "intro states a simple motif and tonal center",
            "main theme enters with a stronger groove",
            "second layer adds counter-melody and chord movement",
            "contrasting middle section changes texture",
            "full arrangement reaches the peak",
            "main theme returns with variation",
            "outro resolves the harmony",
        ),
    )


def _format_time(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    minutes, secs = divmod(total, 60)
    return f"{minutes}:{secs:02d}"


def _theme_words(prompt: str, profile: _StyleProfile) -> tuple[str, ...]:
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", prompt)]
    stop = {
        "the",
        "and",
        "with",
        "without",
        "music",
        "song",
        "style",
        "same",
        "like",
        "for",
        "that",
        "this",
        "from",
        "into",
    }
    picked = []
    for word in words:
        cleaned = word.strip("-'")
        if cleaned and cleaned not in stop and cleaned not in picked:
            picked.append(cleaned)
    for word in profile.motifs:
        if word not in picked:
            picked.append(word)
    return tuple((picked + list(_DEFAULT_PROFILE.motifs))[:6])


def _title_from_prompt(prompt: str) -> str:
    words = [w.capitalize() for w in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", prompt)[:3]]
    return " ".join(words) if words else "Theme"


def _clean_space(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _clean_lines(text: object) -> str:
    """Collapse runs of spaces within each line but keep the line breaks (a caption's
    layout is content: MiniMax-Music3's structured caption is one fact per line)."""

    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    out: list = []
    for line in lines:
        if not line and (not out or not out[-1]):
            continue
        out.append(line)
    while out and not out[-1]:
        out.pop()
    return "\n".join(out)
