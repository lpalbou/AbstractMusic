"""
AbstractMusic high-level manager.

This mirrors AbstractVision's `VisionManager`: it is intentionally thin and
delegates execution to a configured backend.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .artifacts import MediaStore
from .errors import AbstractMusicError, BackendNotConfiguredError, CapabilityNotSupportedError
from .model_capabilities import MusicModelCapabilitiesRegistry, default_registry
from .capabilities import decide_request, request_features
from .composition import append_style_words, merge_style_words, refuse_plan_negative_styles, render_composition_plan
from .prompt_planner import (
    MusicPlanningRequest,
    MusicRequestError,
    MusicRequestWarning,
    compile_music_prompt_plan,
    create_music_prompt_plan,
    emit_request_warning,
    is_auto_lyrics_value,
)
from .types import AudioGenerationRequest, GeneratedAsset
from .backends.base_backend import MusicBackend


_UNSET = object()


#: Request keys a backend reads as the length, besides duration_s.
_DURATION_ALIASES = ("seconds", "music_length_ms")

#: The `model_id_source` vocabulary of every result: who named the model that ran. `request`:
#: the request to the surface that ran it (`MusicManager(model_id=...)`, the CLI's `--model-id`,
#: the plugin's `model=`); `host_config`: a host configuration key named it (the AbstractCore
#: plugin's `music_model_id` and per-backend keys); `backend_default`: nothing above the backend
#: named one, so the backend ran the model it was built with (its configuration or its own
#: default). The same words `duration_source` and `format_source` use. Written by the manager
#: (and refined by the surfaces above it); a backend does not report it.
MODEL_ID_SOURCES = ("request", "host_config", "backend_default")


def _style_list(value: Any, name: str) -> Tuple[str, ...]:
    """Style words as a tuple: a list/tuple of words, or one string split on commas/semicolons/newlines."""

    if value is None:
        return ()
    if isinstance(value, str):
        parts = [p.strip() for p in re.split(r"[,;\n]+", value)]
    elif isinstance(value, (list, tuple, set, frozenset)):
        parts = []
        for item in value:
            if not isinstance(item, str):
                raise MusicRequestError(f"{name} must be words (strings); got {item!r}.", named_by_source=name)
            parts.append(item.strip())
    else:
        raise MusicRequestError(f"{name} must be a list of words or one comma-separated string; got {value!r}.", named_by_source=name)
    return merge_style_words((), parts)


@dataclass
class MusicManager:
    """High-level orchestrator for music/audio generation tasks."""

    backend: Optional[MusicBackend] = None
    store: Optional[MediaStore] = None
    model_id: Optional[str] = None
    registry: Optional[MusicModelCapabilitiesRegistry] = None
    text_planner: Optional[Any] = None
    text_planner_mode: str = "auto"

    def __post_init__(self) -> None:
        if self.model_id and self.registry is None:
            self.registry = default_registry()

    def _require_backend(self) -> MusicBackend:
        if self.backend is None:
            raise BackendNotConfiguredError(
                "No music backend configured. Provide a backend to MusicManager(backend=...) before calling."
            )
        return self.backend

    def _maybe_store(self, asset: GeneratedAsset, *, tags: Optional[Dict[str, str]] = None) -> Union[GeneratedAsset, Dict[str, Any]]:
        if self.store is None:
            return asset
        return self.store.store_bytes(
            asset.data,
            content_type=asset.mime_type,
            filename="music.wav" if asset.mime_type == "audio/wav" else None,
            metadata=asset.metadata,
            tags=tags,
        )

    def _require_model_support(self, task: str) -> None:
        if not self.model_id or task == "lyrics_to_music":
            return  # (lyrics_to_music is decided by resolve_task from the block)
        reg = self.registry or default_registry()
        self.registry = reg
        reg.require_support(str(self.model_id), str(task))

    def _model_capabilities(self, caps: Any) -> Any:
        """The typed block of the model the backend runs; for a backend that reports none,
        the registry block of the manager's own `model_id` (the model the caller named)."""

        block = getattr(caps, "model_capabilities", None) if caps is not None else None
        if block is None and self.model_id:
            reg = self.registry or default_registry()
            self.registry = reg
            block = reg.get(str(self.model_id)).capabilities
        return block

    def resolved_task(self, task: Any = None) -> tuple:
        """`(task, source)` a request naming `task` runs on the backend's model (`resolve_task`
        against the model's block): the named task, or the model's own when none is named
        (`text_to_music` when it lists it, else its only task; "" when it does several). The
        rule `generate_audio` applies, for a caller that must know the task before the call
        (the AbstractCore plugin decides text planning from it)."""

        caps = _backend_capabilities(self._require_backend())
        return resolve_task(task, self._model_capabilities(caps), caps)

    def _require_named_model(self, caps: Any) -> None:
        """B11: the manager's `model_id` names the model the caller wants; a backend that
        runs another one is an error, never a silent substitution."""

        if not self.model_id or caps is None:
            return
        running = getattr(caps, "model_id", None)
        if not running or str(running) == str(self.model_id):
            return
        # A registry id and the backend's own short name for the same model (ElevenLabs:
        # "elevenlabs/music_v1" and "music_v1") agree when they resolve to the same record.
        reg = self.registry or default_registry()
        self.registry = reg
        try:
            named_block = reg.get(str(self.model_id)).capabilities
        except Exception:
            named_block = None
        backend_block = getattr(caps, "model_capabilities", None)
        if named_block is not None and backend_block is not None and named_block == backend_block:
            if default_registry().get(str(self.model_id)).capabilities is backend_block:
                return
        raise MusicRequestError(
            f"MusicManager(model_id={self.model_id!r}) names a model this backend does not run: "
            f"{getattr(self.backend, 'backend_id', type(self.backend).__name__)} runs {running!r}. "
            "Build the backend for that model, or drop model_id.",
            named_by_source="model_id",
        )

    def _require_backend_support(
        self,
        backend: MusicBackend,
        request: AudioGenerationRequest,
        task: str,
        *,
        planned: bool = False,
        caps: Any = _UNSET,
    ) -> None:
        if caps is _UNSET:
            caps = _backend_capabilities(backend)
        block = self._model_capabilities(caps)
        if block is not None or caps is None:
            return  # a model block: `decide_request` decided in generate_audio
        if (
            block is None
            and caps.supported_tasks is not None
            and str(task) not in {str(t) for t in caps.supported_tasks}
        ):
            raise CapabilityNotSupportedError(f"Backend does not support task {task!r}.", named_by_source="task")
        if request.lyrics and caps.supports_lyrics is False:
            raise CapabilityNotSupportedError("Backend does not support lyrics.", named_by_source="lyrics")
        if request.negative_prompt and caps.supports_negative_prompt is False:
            raise CapabilityNotSupportedError("Backend does not support negative_prompt.", named_by_source="negative_prompt")
        if request.guidance_scale is not None and caps.supports_guidance_scale is False:
            raise CapabilityNotSupportedError("Backend does not support guidance_scale.", named_by_source="guidance_scale")
        if request.format and caps.output_formats is not None:
            allowed = {str(fmt).lower() for fmt in caps.output_formats}
            if str(request.format).lower() not in allowed:
                raise CapabilityNotSupportedError(
                    f"Backend does not support format={request.format!r}; supported formats: {sorted(allowed)}",
                    named_by_source="format",
                )
        if request.duration_s is not None and caps.max_duration_s is not None:
            if float(request.duration_s) > float(caps.max_duration_s):
                raise CapabilityNotSupportedError(
                    f"Backend max duration is {float(caps.max_duration_s):g}s; requested {float(request.duration_s):g}s.",
                    named_by_source="duration_s",
                )

    def plan_text(
        self,
        request: MusicPlanningRequest,
        *,
        text_planner: Optional[Any] = None,
        mode: Optional[str] = None,
    ):
        """Create a validated music text plan through the configured planner."""

        return create_music_prompt_plan(
            request,
            provider=self.text_planner if text_planner is None else text_planner,
            mode=str(mode or self.text_planner_mode or "deterministic"),
        )

    def generate_audio(self, prompt: str, **kwargs: Any) -> Union[GeneratedAsset, Dict[str, Any]]:
        backend = self._require_backend()
        caps = _backend_capabilities(backend)
        self._require_named_model(caps)
        block = self._model_capabilities(caps)
        task, task_source = resolve_task(kwargs.pop("task", None), block, caps)
        request_metadata = kwargs.pop("metadata", None)
        extra_request_metadata = kwargs.pop("request_metadata", None)
        if request_metadata is None:
            request_metadata = extra_request_metadata
        elif isinstance(request_metadata, dict) and isinstance(extra_request_metadata, dict):
            request_metadata = {**request_metadata, **extra_request_metadata}

        planning_value = kwargs.pop("planning", kwargs.pop("plan_text", False))
        planning_enabled = parse_request_flag("planning", planning_value, default=False)
        text_planner = kwargs.pop("text_planner", None)
        text_planner_mode = str(kwargs.pop("text_planner_mode", self.text_planner_mode) or self.text_planner_mode)
        instrumental = parse_request_flag("instrumental", kwargs.pop("instrumental", False), default=False)
        enhance_prompt = parse_request_flag("enhance_prompt", kwargs.pop("enhance_prompt", False), default=False)
        structure_prompt = parse_request_flag("structure_prompt", kwargs.pop("structure_prompt", True), default=True)
        auto_lyrics = parse_request_flag("auto_lyrics", kwargs.pop("auto_lyrics", False), default=False)
        # The typed request fields every backend reads by name (not `extra` keys).
        positive_styles = _style_list(kwargs.pop("positive_styles", None), "positive_styles")
        negative_styles = _style_list(kwargs.pop("negative_styles", None), "negative_styles")
        bpm = kwargs.pop("bpm", None)
        keyscale = kwargs.pop("keyscale", None)
        timesignature = kwargs.pop("timesignature", None)

        lyrics = kwargs.pop("lyrics", None)
        vocal_language = kwargs.pop("vocal_language", None)
        negative_prompt = kwargs.pop("negative_prompt", None)
        duration_s = kwargs.pop("duration_s", None)
        # A length the caller gave under a backend's own name (MiniMax-Music3 `seconds`) is theirs too.
        given = duration_s is not None or any(kwargs.get(k) is not None for k in _DURATION_ALIASES)
        duration_source = "request" if given else None
        if not given and block is not None and block.output.default_duration_s is not None:
            # One default per model on every surface: the block's, recorded with its source.
            duration_s, duration_source = block.output.default_duration_s, "model_default"
        num_inference_steps = kwargs.pop("num_inference_steps", None)
        guidance_scale = kwargs.pop("guidance_scale", None)
        seed = kwargs.pop("seed", None)
        # (e) No format named: the model's own first format (ElevenLabs returns MP3, never WAV).
        output_format: Optional[str] = str(kwargs.pop("format", None) or "").strip().lower() or None
        format_source: Optional[str] = "request"
        if not output_format:
            output_format = default_output_format(caps, block)
            # None: the backend's own default, which it records (format_source "backend_default").
            format_source = "model_default" if output_format else None
        sample_rate = kwargs.pop("sample_rate", None)
        composition_plan = kwargs.pop("composition_plan", None)
        # A plan a planning step compiled outside the manager (the CLI plans itself): not the
        # caller's request value; attached below only to a model that takes a plan.
        planned_plan = kwargs.pop("planned_composition_plan", None)

        model_name = (getattr(caps, "model_id", None) if caps is not None else None) or self.model_id
        rendered_plan = None
        if composition_plan is not None and block is not None and block.inputs.composition_plan.support == "prompt":
            # A model with no plan input that reads [section] tags in its lyrics and style words
            # in its caption: the plan becomes those two texts (and the sections' total length).
            rendered_plan = render_composition_plan(
                composition_plan, lyrics=lyrics, duration_s=duration_s if given else None
            )
            if not block.controls.negative_styles.supported:
                refuse_plan_negative_styles(rendered_plan, model=str(model_name))
            if rendered_plan.lyrics is not None:
                lyrics = rendered_plan.lyrics
            if rendered_plan.positive_styles:
                if block.controls.style_tags.supported:
                    positive_styles = merge_style_words(positive_styles, rendered_plan.positive_styles)
                else:
                    prompt = append_style_words(str(prompt or ""), rendered_plan.positive_styles)
            if rendered_plan.duration_s is not None and not given:
                duration_s, duration_source = rendered_plan.duration_s, "composition_plan"
        if block is not None:
            # One decision, shared with find_models: on what the CALLER asked, before any
            # planning folds it away (lyrics a model does not sing, negative styles ...).
            caller = AudioGenerationRequest(
                prompt=str(prompt or ""),
                lyrics=lyrics,
                vocal_language=vocal_language,
                negative_prompt=negative_prompt,
                duration_s=duration_s,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                format=output_format,
                sample_rate=sample_rate,
                composition_plan=composition_plan,
                positive_styles=positive_styles,
                negative_styles=negative_styles,
                bpm=bpm,
                keyscale=keyscale,
                timesignature=timesignature,
                extra=dict(kwargs),
            )
            features = request_features(caller)
            features.update(task=task, instrumental=instrumental, auto_lyrics=auto_lyrics)
            decision = decide_request(
                block,
                features,
                planned=planning_enabled or auto_lyrics or is_auto_lyrics_value(lyrics),
                own_notes=tuple(getattr(caps, "own_request_notes", ()) or ()),
                model_id=model_name,
            )
            if decision.refused:
                raise decision.refusal_error()
            for code, message in decision.notes:
                emit_request_warning(MusicRequestWarning(message, code))
        if not planning_enabled and (auto_lyrics or is_auto_lyrics_value(lyrics)):
            # Generated lyrics are written by the planning step: asking for them runs it,
            # rather than sending the word "auto" to be sung or dropping the request.
            planning_enabled = True
        not_sent: Dict[str, Any] = {}
        if planning_enabled:
            plan_request = MusicPlanningRequest(
                prompt=str(prompt or ""),
                lyrics=lyrics,
                vocal_language=vocal_language,
                duration_s=duration_s,
                bpm=bpm,
                keyscale=keyscale,
                timesignature=timesignature,
                positive_styles=positive_styles,
                negative_styles=negative_styles,
                instrumental=instrumental,
                enhance_prompt=enhance_prompt,
                structure_prompt=structure_prompt,
                auto_lyrics=auto_lyrics,
                backend=str(getattr(backend, "backend_id", "")),
                # Backend capabilities name the concrete checkpoint when they can;
                # the manager's own model_id backstops backends that report none,
                # so checkpoint-aware planning (caption sensitivity) still fires.
                model_id=(getattr(caps, "model_id", None) or self.model_id) if caps is not None else self.model_id,
            )
            plan = self.plan_text(plan_request, text_planner=text_planner, mode=text_planner_mode)
            if block is not None:
                native_lyrics_supported = block.inputs.lyrics.supported is not False
            else:
                native_lyrics_supported = not (caps is not None and caps.supports_lyrics is False)
            compiled = compile_music_prompt_plan(
                plan,
                backend=str(getattr(backend, "backend_id", "")),
                native_lyrics_supported=native_lyrics_supported,
            )
            prompt = compiled.prompt
            lyrics = compiled.lyrics
            # (a) The planner consumed the styles: they stay only for a model with a style input.
            if block is not None and not block.controls.style_tags.supported:
                positive_styles = ()
            # The planner consumed the negative styles (they go into the plan it writes).
            negative_styles = ()
            # The compiled plan's content is already in the prompt and lyrics; the plan itself
            # goes only to a model that takes one as written (a caller's plan is checked above).
            if composition_plan is None and (block is None or block.inputs.composition_plan.support == "native"):
                composition_plan = compiled.composition_plan
            explicit = {"vocal_language": vocal_language, "bpm": bpm, "keyscale": keyscale, "timesignature": timesignature}
            send, not_sent = route_planned_values(block, explicit, compiled.metadata)
            vocal_language = send.pop("vocal_language", None)
            bpm, keyscale, timesignature = send.get("bpm"), send.get("keyscale"), send.get("timesignature")
            plan_meta = {k: v for k, v in compiled.metadata.items() if k not in not_sent}
            if not_sent:
                plan_meta["planner_values_not_sent"] = dict(not_sent)
            if isinstance(request_metadata, dict):
                request_metadata = {**plan_meta, **request_metadata}
            else:
                request_metadata = plan_meta

        if composition_plan is None and planned_plan is not None and (
            block is None or block.inputs.composition_plan.support == "native"
        ):
            composition_plan = planned_plan
            if isinstance(request_metadata, dict):
                request_metadata = {**request_metadata, "composition_plan_source": "planner"}
            else:
                request_metadata = {"composition_plan_source": "planner"}
        if rendered_plan is not None:
            # The plan is in the lyrics, the styles and the length now; the backend gets those.
            composition_plan = None
            plan_meta = {"composition_plan_rendered": rendered_plan.as_metadata()}
            request_metadata = {**plan_meta, **request_metadata} if isinstance(request_metadata, dict) else plan_meta
        # Backends read the switch from the request field (an "inherent" switch is satisfied
        # by construction and is not sent).
        send_instrumental: Optional[bool] = True if instrumental and not (
            block is not None and block.controls.instrumental_switch.support == "inherent"
        ) else None

        req = AudioGenerationRequest(
            prompt=str(prompt or ""),
            lyrics=lyrics,
            vocal_language=vocal_language,
            negative_prompt=negative_prompt,
            duration_s=duration_s,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            format=output_format,
            sample_rate=sample_rate,
            composition_plan=composition_plan,
            instrumental=send_instrumental,
            positive_styles=positive_styles,
            negative_styles=negative_styles,
            bpm=bpm,
            keyscale=keyscale,
            timesignature=timesignature,
            extra=dict(kwargs),
        )
        self._require_model_support(task)
        self._require_backend_support(backend, req, task, planned=planning_enabled, caps=caps)
        asset = backend.generate_audio(req)
        backend_meta = dict(asset.metadata or {})
        merged: Dict[str, Any] = {}
        if isinstance(request_metadata, dict) and request_metadata:
            # F13: what the backend reports about the run wins; request and planner values
            # fill only the keys it did not set, and all of them stay under their own key.
            merged.update(request_metadata)
            merged["request_metadata"] = dict(request_metadata)
        merged.update(backend_meta)
        for key in not_sent:
            if merged.get(key) == not_sent[key] and key not in backend_meta:
                merged.pop(key, None)  # B1: a planned value that was not sent is not reported as sent
        merged["capability_check"] = _capability_check_label(caps, block)
        # One report of the model that ran, on every backend. `model_id`: the backend's
        # capabilities' id (the one `_require_named_model` checked); a backend whose own report
        # names another model ran one it does not declare, the substitution this package
        # forbids, said even after generation. No capabilities: the caller's model, else what
        # the backend wrote. Its `model` key stays as written (a local directory for a model
        # loaded from one). `model_id_source`, who named the model, is known here and above
        # (the plugin, the CLI, the web UI refine it from their own knowledge), never to a
        # backend: the manager writes it and reads no backend's value for the key.
        running = str(getattr(caps, "model_id", None) or "") if caps is not None else ""
        reported = backend_meta.get("model_id")
        if running and isinstance(reported, str) and reported.strip() and reported.strip() != running:
            raise AbstractMusicError(
                f"{getattr(backend, 'backend_id', type(backend).__name__)} declares model {running!r} in its "
                f"capabilities and reports model_id={reported!r} for this generation: it ran a model it does not declare."
            )
        merged["model_id"] = model_name or reported or backend_meta.get("model")
        merged["model_id_source"] = "request" if self.model_id else "backend_default"
        if output_format:
            merged.setdefault("format", output_format)
        if format_source:
            merged["format_source"] = format_source
        merged["task"] = task
        merged["task_source"] = task_source
        if duration_source and "duration_source" not in merged:
            merged["duration_source"] = duration_source
        asset = replace(asset, metadata=merged)
        return self._maybe_store(asset, tags={"kind": "generated_media", "modality": "audio", "task": task})

    def t2m(self, prompt: str, **kwargs: Any) -> bytes:
        """Convenience: generate audio bytes directly (library-mode)."""
        out = self.generate_audio(prompt, **kwargs)
        if isinstance(out, dict):
            # In library-mode, store is usually None; if configured, return stored content is up to caller.
            raise TypeError("MusicManager.t2m returned an artifact ref dict; use generate_audio(...) to handle stores.")
        return bytes(out.data)


# --------------------------------------------------------------------------- #
# Uniform request checks against the typed capability block
# --------------------------------------------------------------------------- #

def _backend_capabilities(backend: Any) -> Any:
    """The backend's capabilities. Every backend this package ships has
    `get_capabilities()`; a third-party backend may lack it (the MusicBackend protocol's
    default is None), and the result metadata then says no capability check was possible.
    When the method exists it must work: a failure is raised, never read as "no limits"."""

    getter = getattr(backend, "get_capabilities", None)
    if not callable(getter):
        if type(backend).__module__.startswith("abstractmusic."):
            raise TypeError(f"{type(backend).__name__} must implement get_capabilities() (every shipped backend does).")
        return None
    return getter()


#: Planned value -> (the block feature that must take it, its group).
_PLANNED_VALUES = (
    ("vocal_language", "vocal_language", "inputs"),
    ("bpm", "tempo", "controls"),
    ("keyscale", "key", "controls"),
    ("timesignature", "time_signature", "controls"),
)


def route_planned_values(block: Any, explicit: Dict[str, Any], planned: Dict[str, Any]) -> tuple:
    """B1: (values to send, planner values not sent).

    A value the caller gave is sent (the checks then refuse it where the model cannot take
    it). A value the planner chose is sent only to a model that has that input or control,
    or when the model's capabilities are not established; otherwise it is not sent and is
    reported as such, never as a request value."""

    send: Dict[str, Any] = {}
    not_sent: Dict[str, Any] = {}
    for key, feature, group in _PLANNED_VALUES:
        if explicit.get(key) is not None:
            send[key] = planned.get(key) if planned.get(key) is not None else explicit[key]
            continue
        value = planned.get(key)
        if value is None:
            continue
        if block is None or getattr(getattr(block, group), feature).supported:
            send[key] = value
        else:
            not_sent[key] = value
    return send, not_sent


def resolve_task(named: Any, block: Any, caps: Any) -> tuple:
    """(task, source): the named task, or the model's own when none is named (text_to_music
    when it lists it, else its only task). Whether the model does it is `decide_request`'s
    decision (with a block) or the backend capabilities' (without one)."""

    tasks = tuple(block.tasks) if block is not None else tuple(getattr(caps, "supported_tasks", None) or ())
    text = str(named or "").strip()
    if text:
        return text, "request"
    if not tasks or "text_to_music" in tasks:
        return "text_to_music", "default"
    if len(tasks) == 1:
        return str(tasks[0]), "model_default"
    return "", "none"  # several tasks and none named: refused by decide_request


def default_output_format(caps: Any, block: Any) -> Optional[str]:
    """The format a request without one gets: the model's first format (block, else the
    backend's capabilities); None for a backend that reports none (it uses its own)."""

    if block is not None and block.output.formats:
        return str(block.output.formats[0]).lower()
    formats = getattr(caps, "output_formats", None) if caps is not None else None
    if formats:
        return str(tuple(formats)[0]).lower()
    return None


def _capability_check_label(caps: Any, block: Any) -> str:
    if block is not None:
        return "model capabilities"
    if caps is not None:
        return "backend capabilities only (the registry does not list this model)"
    return "none: the backend reports no capabilities"


def parse_request_flag(name: str, value: Any, *, default: bool) -> bool:
    """A request switch: True/False, 1/0, or yes/no, true/false, on/off text (any case).
    Anything else is an error naming the key; None means the default."""

    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off", "none", ""}:
            return False
    raise MusicRequestError(f"{name} must be true or false (yes/no, on/off, 1/0); got {value!r}.", named_by_source=name)
