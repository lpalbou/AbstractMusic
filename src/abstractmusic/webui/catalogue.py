"""What the page shows, read from the capability registry: the runnable models with their
state on this machine, and one form per model built from its capability block."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..capabilities import Feature, MusicModelCapabilities
from ..model_capabilities import MusicModelCapabilitiesRegistry, MusicModelSpec

#: Capability cells that become form fields: (cell group, cell name) -> field.
_LABELS = {
    "prompt": "Description",
    "lyrics": "Lyrics",
    "vocal_language": "Vocal language",
    "negative_prompt": "Avoid (negative prompt)",
    "composition_plan": "Composition plan (JSON)",
    "duration_s": "Length (seconds)",
    "format": "Output format",
    "seed": "Seed",
    "num_inference_steps": "Inference steps",
    "guidance_scale": "Guidance scale",
    "bpm": "Tempo (BPM)",
    "keyscale": "Key",
    "timesignature": "Time signature",
    "positive_styles": "Style words",
    "instrumental": "Instrumental (no vocals)",
    "allow_early_end": "Let the song end early",
    "planning": "Plan the text first",
}
#: Plain-language help per field; the registry's own note on the cell travels as `note`.
_HELP = {
    "prompt": "What the music should sound like: genre, mood, instruments, voice.",
    "lyrics": "Words to sing, with section tags such as [verse] and [chorus] on their own lines. Leave empty for an instrumental.",
    "instrumental": "No vocals. Not together with lyrics.",
    "vocal_language": "Language of the vocals. Empty: the model's default.",
    "negative_prompt": "What the music should not contain.",
    "composition_plan": 'Sections as JSON: {"positive_styles": ["..."], "sections": [{"name": "Verse", "duration_ms": 10000, "lines": ["..."]}]}. The sections become the lyrics and their total the length.',
    "duration_s": "Length of the result, in seconds.",
    "format": "File format of the result.",
    "seed": "Empty: a random seed, recorded in the result. The same seed and settings repeat a result on the same device.",
    "num_inference_steps": "More steps: slower, usually cleaner. The model's default is prefilled.",
    "guidance_scale": "How closely the model follows the description. The model's default is prefilled.",
    "bpm": "Beats per minute.",
    "keyscale": "Musical key, for example C major or F# minor.",
    "timesignature": "Beats per bar: 4 for 4/4, 3 for 3/4.",
    "positive_styles": "Comma-separated style words: instruments, vocal traits, production.",
    "allow_early_end": "The model may stop before the requested length when the song ends.",
    "planning": "Run the built-in text planner first: it structures the description, writes the style words into it and can write lyrics (lyrics: auto).",
}


def _support_text(feature: Feature) -> str:
    """How the model takes a value, in words: native, a hint read from the text, with its
    measured adherence when there is one."""

    if feature.support == "prompt":
        text = "read from the text as a hint"
        adherence = feature.primary_adherence
        if adherence is not None and adherence.metric == "share_of_clips":
            text += f"; followed on {adherence.rate:.0%} of {adherence.n} measured clips"
        return text
    return "a direct input of the model" if feature.support == "native" else str(feature.support or "")


def _field(name: str, kind: str, **more: Any) -> Dict[str, Any]:
    field = {"name": name, "label": _LABELS.get(name, name), "kind": kind, "help": _HELP[name]}
    field.update({k: v for k, v in more.items() if v is not None and v != ""})
    return field


def form_fields(block: MusicModelCapabilities) -> List[Dict[str, Any]]:
    """The form for one model: a field per capability the block says the model takes, with
    the range, default, choices and the registry's own note as help text."""

    inputs, controls, output = block.inputs, block.controls, block.output
    fields: List[Dict[str, Any]] = []
    fields.append(_field("prompt", "textarea", required=True))
    if inputs.lyrics.supported:
        fields.append(_field("lyrics", "textarea", note=inputs.lyrics.note, support=_support_text(inputs.lyrics)))
    switch = controls.instrumental_switch
    if switch.supported and switch.support != "inherent":
        fields.append(_field("instrumental", "checkbox", note=switch.note, support=_support_text(switch)))
    if inputs.vocal_language.supported:
        values = inputs.vocal_language.values
        fields.append(_field("vocal_language", "select" if isinstance(values, tuple) else "text",
                             options=list(values) if isinstance(values, tuple) else None,
                             default=inputs.vocal_language.default, note=inputs.vocal_language.note,
                             support=_support_text(inputs.vocal_language)))
    if inputs.negative_prompt.supported:
        fields.append(_field("negative_prompt", "text", note=inputs.negative_prompt.note, support=_support_text(inputs.negative_prompt)))
    if output.duration_set_s:
        fields.append(_field("duration_s", "select", options=[f"{v:g}" for v in output.duration_set_s],
                             default=f"{output.default_duration_s:g}" if output.default_duration_s else None, note=output.note))
    else:
        fields.append(_field("duration_s", "number", min=output.min_duration_s or None, max=output.max_duration_s,
                             default=output.default_duration_s, step=1, note=output.note))
    if len(output.formats) > 1:
        fields.append(_field("format", "select", options=list(output.formats), default=output.formats[0]))
    for name, cell, kind in (
        ("seed", controls.seed, "number"),
        ("num_inference_steps", controls.inference_steps, "number"),
        ("guidance_scale", controls.guidance_scale, "number"),
        ("bpm", controls.tempo, "number"),
        ("keyscale", controls.key, "text"),
        ("timesignature", controls.time_signature, "text"),
        ("positive_styles", controls.style_tags, "text"),
    ):
        if not cell.supported:
            continue
        more: Dict[str, Any] = {"note": cell.note, "support": _support_text(cell), "default": cell.default}
        if cell.range is not None:
            more["min"], more["max"] = cell.range
        if name == "guidance_scale":
            more["step"] = 0.1
        if isinstance(cell.values, tuple):
            more["options"] = list(cell.values)
            kind = "select"
        fields.append(_field(name, kind, **more))
    if controls.early_end.supported:
        fields.append(_field("allow_early_end", "checkbox", note=controls.early_end.note))
    if inputs.composition_plan.supported:
        fields.append(_field("composition_plan", "textarea", advanced=True, support=_support_text(inputs.composition_plan), note=inputs.composition_plan.note))
    fields.append(_field("planning", "checkbox", advanced=True))
    return fields


def request_kwargs(fields: List[Dict[str, Any]], values: Dict[str, Any]) -> Dict[str, Any]:
    """`MusicManager.generate_audio` keyword arguments from the form values (empty values are
    not sent; numbers are numbers; the plan is parsed from JSON)."""

    kwargs: Dict[str, Any] = {}
    for field in fields:
        name = field["name"]
        value = values.get(name)
        if value is None or value == "" or value is False:
            continue
        if field["kind"] == "number":
            number = float(value)
            value = int(number) if number.is_integer() and name != "guidance_scale" else number
        elif name == "composition_plan":
            value = json.loads(value) if isinstance(value, str) else value
        elif name == "duration_s":
            value = float(value)
        kwargs[name] = value
    return kwargs


def model_entries(
    registry: MusicModelCapabilitiesRegistry,
    *,
    installed: Any,
    cached: Any,
    credential_set: Any,
) -> List[Dict[str, Any]]:
    """The runnable models with their state here. `installed(extra)`, `cached(model_id)` and
    `credential_set(env_names)` are callables so the page's view of the machine is one place."""

    entries = []
    for spec in registry.find_models(include_unrunnable=False):
        entries.append(model_entry(spec, installed=installed, cached=cached, credential_set=credential_set))
    return entries


def model_entry(spec: MusicModelSpec, *, installed: Any, cached: Any, credential_set: Any) -> Dict[str, Any]:
    block = spec.capabilities
    runtime, licence = block.runtime, block.licence
    remote = runtime.location == "remote"
    kind = next((k for k in spec.backend_kinds), "")
    languages = block.content.vocals.values if isinstance(block.content.vocals.values, tuple) else ()
    state: Dict[str, Any] = {"remote": remote}
    if remote:
        state["api_key_env"] = list(runtime.api_key_env or ())
        state["api_key_set"] = bool(credential_set(runtime.api_key_env or ())) if runtime.api_key_required else None
    else:
        state["installed"] = installed(spec.dependency_extra)
        state["extra"] = spec.dependency_extra
        state["weights_present"] = bool(cached(spec.id)) if state["installed"] else None
    return {
        "id": spec.id,
        "provider": spec.provider,
        "backend": kind,
        "status": spec.status,
        "recommended": bool(spec.recommended),
        "tasks": list(block.tasks),
        "sings": block.inputs.lyrics.supported is True,
        "languages": list(languages),
        "max_duration_s": block.output.max_duration_s,
        "formats": list(block.output.formats),
        "licence": {"name": licence.name, "commercial_use": licence.commercial_use, "url": licence.url},
        "download_gb": runtime.download_gb,
        "memory_gb": dict(runtime.memory_gb) if runtime.memory_gb else None,
        "source_url": spec.source_url,
        "state": state,
    }


def _default_registry() -> MusicModelCapabilitiesRegistry:
    from ..model_capabilities import default_registry

    return default_registry()


__all__ = ["form_fields", "model_entries", "model_entry", "request_kwargs"]
