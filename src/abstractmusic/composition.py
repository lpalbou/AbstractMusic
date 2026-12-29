"""Composition plans as text: one rendering for every model that reads section-tagged lyrics.

A `MusicCompositionPlan` names global styles and ordered sections (name, lines, duration).
ElevenLabs takes it as written. The local song models (ACE-Step 1.5, HeartMuLa, MiniMax-Music3,
the ACE-Step XL checkpoints) have no plan input but read `[Section]` tags in their lyrics and
style words in their caption, so `MusicManager` renders the plan into those two texts when a
model's capability block says `inputs.composition_plan.support == "prompt"`. Nothing is
inferred: a plan value the texts cannot carry is refused, never dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .errors import MusicRequestError
from .types import AudioGenerationRequest, MusicCompositionPlan, MusicSectionPlan

#: Codes of the notes `render_composition_plan` can return (reported in the run metadata).
NOTE_SECTION_STYLES_FOLDED = "section_styles_folded_into_styles"
NOTE_DURATION_FROM_PLAN = "duration_from_composition_plan"


@dataclass(frozen=True)
class RenderedCompositionPlan:
    """What a plan becomes for a model without a plan input."""

    #: `[Name]` lines with the section's lines under each; None when the plan has no sections.
    lyrics: Optional[str]
    positive_styles: Tuple[str, ...]
    negative_styles: Tuple[str, ...]
    #: The sections' total when every section states a duration; else None.
    duration_s: Optional[float]
    #: (name, line count, duration_ms or None) per section, for the metadata.
    sections: Tuple[Dict[str, Any], ...]
    notes: Tuple[str, ...]

    def as_metadata(self) -> Dict[str, Any]:
        return {
            "sections": [dict(s) for s in self.sections],
            "positive_styles": list(self.positive_styles),
            "negative_styles": list(self.negative_styles),
            "duration_s": self.duration_s,
            "notes": list(self.notes),
        }


def _words(value: Any, what: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise MusicRequestError(f"composition_plan: {what} must be a list of words, got {value!r}.", named_by_source="composition_plan")
    out: List[str] = []
    seen = set()
    for item in value:
        if not isinstance(item, str):
            raise MusicRequestError(f"composition_plan: {what} must contain words (strings), got {item!r}.", named_by_source="composition_plan")
        word = " ".join(item.split())
        if word and word.lower() not in seen:
            seen.add(word.lower())
            out.append(word)
    return tuple(out)


def _lines(value: Any, section: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = value.splitlines()
    if not isinstance(value, (list, tuple)):
        raise MusicRequestError(f"composition_plan: the lines of section {section!r} must be a list of strings, got {value!r}.", named_by_source="composition_plan")
    out = []
    for item in value:
        if not isinstance(item, str):
            raise MusicRequestError(f"composition_plan: the lines of section {section!r} must be strings, got {item!r}.", named_by_source="composition_plan")
        text = item.strip()
        if text:
            out.append(text)
    return tuple(out)


def _duration_ms(value: Any, section: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value) > 0:
        raise MusicRequestError(f"composition_plan: duration_ms of section {section!r} must be a positive number, got {value!r}.", named_by_source="composition_plan")
    return int(round(float(value)))


def coerce_composition_plan(plan: Any) -> MusicCompositionPlan:
    """A `MusicCompositionPlan` from the typed object or its dict form.

    The dict form takes this package's keys (`positive_styles`, `negative_styles`, `sections`
    with `name`, `lines`, `duration_ms`, `positive_styles`, `negative_styles`) and the
    ElevenLabs MusicPrompt spellings (`positive_global_styles`, `section_name`,
    `positive_local_styles`, ...). Anything else is refused by name.
    """

    if isinstance(plan, MusicCompositionPlan):
        return plan
    if hasattr(plan, "to_dict") and callable(plan.to_dict):
        plan = plan.to_dict()
    if not isinstance(plan, Mapping):
        raise MusicRequestError(f"composition_plan must be a MusicCompositionPlan or a dict, got {type(plan).__name__}.", named_by_source="composition_plan")
    known = {"positive_styles", "negative_styles", "positive_global_styles", "negative_global_styles", "sections", "metadata"}
    unknown = sorted(str(k) for k in plan.keys() if str(k) not in known)
    if unknown:
        raise MusicRequestError(f"composition_plan has unknown key(s) {', '.join(unknown)}; it takes {', '.join(sorted(known))}.", named_by_source="composition_plan")
    sections: List[MusicSectionPlan] = []
    raw_sections = plan.get("sections") or ()
    if not isinstance(raw_sections, (list, tuple)):
        raise MusicRequestError(f"composition_plan: sections must be a list, got {raw_sections!r}.", named_by_source="composition_plan")
    for index, raw in enumerate(raw_sections):
        if isinstance(raw, MusicSectionPlan):
            sections.append(raw)
            continue
        if hasattr(raw, "to_dict") and callable(raw.to_dict):
            raw = raw.to_dict()
        if not isinstance(raw, Mapping):
            raise MusicRequestError(f"composition_plan: section {index + 1} must be a dict, got {type(raw).__name__}.", named_by_source="composition_plan")
        name = " ".join(str(raw.get("name") or raw.get("section_name") or "").split())
        if not name:
            raise MusicRequestError(f"composition_plan: section {index + 1} has no name.", named_by_source="composition_plan")
        sections.append(
            MusicSectionPlan(
                name=name,
                duration_ms=_duration_ms(raw.get("duration_ms"), name),
                positive_styles=_words(raw.get("positive_styles", raw.get("positive_local_styles")), f"styles of section {name!r}"),
                negative_styles=_words(raw.get("negative_styles", raw.get("negative_local_styles")), f"negative styles of section {name!r}"),
                lines=_lines(raw.get("lines"), name),
            )
        )
    return MusicCompositionPlan(
        positive_styles=_words(plan.get("positive_styles", plan.get("positive_global_styles")), "positive_styles"),
        negative_styles=_words(plan.get("negative_styles", plan.get("negative_global_styles")), "negative_styles"),
        sections=tuple(sections),
        metadata=dict(plan.get("metadata") or {}),
    )


def render_composition_plan(
    plan: Any,
    *,
    lyrics: Optional[str] = None,
    duration_s: Optional[float] = None,
) -> RenderedCompositionPlan:
    """The plan as section-tagged lyrics and style words, for a model with no plan input.

    `lyrics`: the request's own lyrics; sung words beside a plan with sections are refused
    (the plan's lines are the lyrics). `duration_s`: the request's own length; when the
    sections state durations their total must equal it (within half a second), or the total
    is used when none was requested.
    """

    typed = coerce_composition_plan(plan)
    sections = tuple(typed.sections)
    own_lyrics = str(lyrics or "").strip()
    if sections and own_lyrics:
        raise MusicRequestError(
            "composition_plan and lyrics were both given; the plan's sections carry the lyrics. "
            "Pass one of the two: the lyrics, or a plan whose sections hold the lines."
        )
    notes: List[str] = []
    positive = list(typed.positive_styles)
    negative = list(typed.negative_styles)
    blocks: List[str] = []
    meta_sections: List[Dict[str, Any]] = []
    for section in sections:
        name = " ".join(str(section.name).split())
        if not name:
            raise MusicRequestError("composition_plan: every section needs a name.", named_by_source="composition_plan")
        lines = tuple(str(line).strip() for line in (section.lines or ()) if str(line).strip())
        blocks.append("\n".join([f"[{name}]", *lines]))
        if section.positive_styles:
            for word in section.positive_styles:
                if word.lower() not in (w.lower() for w in positive):
                    positive.append(word)
            if NOTE_SECTION_STYLES_FOLDED not in notes:
                notes.append(NOTE_SECTION_STYLES_FOLDED)
        for word in section.negative_styles or ():
            if word.lower() not in (w.lower() for w in negative):
                negative.append(word)
        meta_sections.append({"name": name, "lines": len(lines), "duration_ms": section.duration_ms})
    rendered_lyrics = "\n\n".join(blocks) if blocks else None

    total_s: Optional[float] = None
    if sections and all(s.duration_ms for s in sections):
        total_s = sum(int(s.duration_ms) for s in sections) / 1000.0
        if duration_s is not None and abs(float(duration_s) - total_s) > 0.5:
            raise MusicRequestError(
                f"duration_s={float(duration_s):g} but the composition plan's sections total {total_s:g} s. "
                "Pass one of the two, or make them agree."
            )
        if duration_s is None:
            notes.append(NOTE_DURATION_FROM_PLAN)
    return RenderedCompositionPlan(
        lyrics=rendered_lyrics,
        positive_styles=tuple(positive),
        negative_styles=tuple(negative),
        duration_s=total_s,
        sections=tuple(meta_sections),
        notes=tuple(notes),
    )


def merge_style_words(first: Sequence[str], second: Sequence[str]) -> Tuple[str, ...]:
    """The words of both, in order, without case-insensitive repeats or empties."""

    out: List[str] = []
    seen = set()
    for word in (*first, *second):
        clean = " ".join(str(word).split())
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            out.append(clean)
    return tuple(out)


def append_style_words(prompt: str, styles: Sequence[str]) -> str:
    """Style words written into a free-text prompt (a model with no style input of its own)."""

    text = ", ".join(styles)
    if not text:
        return prompt.strip()
    if not prompt.strip():
        return text
    if "\n" not in prompt and len(prompt.strip()) < 160:
        return f"{prompt.strip()}, {text}"
    return f"{prompt.strip()}\n\nStyle tags: {text}"


def refuse_plan_negative_styles(rendered: RenderedCompositionPlan, *, model: str) -> None:
    """A plan's negative styles on a model with no channel for them: refused, never dropped."""

    if rendered.negative_styles:
        raise MusicRequestError(
            f"{model}: the composition plan names negative styles ({', '.join(rendered.negative_styles)}) and this "
            "model has no channel for them. Remove them from the plan, or use negative_prompt where the model has one.",
            named_by_source="composition_plan",
        )


def apply_composition_plan(
    request: AudioGenerationRequest, *, backend: str, styles_supported: bool
) -> AudioGenerationRequest:
    """The request with its composition plan rendered in and removed, for a backend called directly.

    `MusicManager` renders a plan before its capability decision and hands the backend a request
    without one; a backend whose model reads [section] tags applies the same rendering here, so a
    plan given to it directly is honoured the same way. `styles_supported`: the plan's styles join
    `positive_styles` (a model with a style input) or are appended to the prompt.
    """

    if request.composition_plan is None:
        return request
    rendered = render_composition_plan(request.composition_plan, lyrics=request.lyrics, duration_s=request.duration_s)
    refuse_plan_negative_styles(rendered, model=backend)
    changes: Dict[str, Any] = {"composition_plan": None}
    if rendered.lyrics is not None:
        changes["lyrics"] = rendered.lyrics
    if rendered.positive_styles:
        if styles_supported:
            changes["positive_styles"] = merge_style_words(request.positive_styles, rendered.positive_styles)
        else:
            changes["prompt"] = append_style_words(str(request.prompt or ""), rendered.positive_styles)
    if rendered.duration_s is not None and request.duration_s is None:
        changes["duration_s"] = rendered.duration_s
    return replace(request, **changes)


__all__ = [
    "NOTE_DURATION_FROM_PLAN",
    "NOTE_SECTION_STYLES_FOLDED",
    "RenderedCompositionPlan",
    "append_style_words",
    "apply_composition_plan",
    "coerce_composition_plan",
    "merge_style_words",
    "refuse_plan_negative_styles",
    "render_composition_plan",
]
