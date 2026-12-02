"""Environment variables that no longer configure AbstractMusic.

Owner rule: the environment carries credentials only (ACEMUSIC_API_KEY, ELEVENLABS_API_KEY,
HF_TOKEN / HUGGINGFACE_HUB_TOKEN). Every other setting is an explicit parameter: a CLI flag,
a host config key (`music_*`) in the AbstractCore plugin, or a constructor field in Python.

This table is used ONLY to tell a user that a variable they still set is ignored (one note
line in the CLI, `ignored_environment` in plugin results): a stray variable never changes
behaviour, is never silently ignored, and never makes a correct command fail.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

#: variable -> (CLI flag, AbstractCore plugin host config key). "-" = none on that surface.
RETIRED_ENV: Dict[str, Tuple[str, str]] = {
    "ABSTRACTMUSIC_BACKEND": ("--backend", "the host's preferred music backend"),
    "ABSTRACTMUSIC_MODEL_ID": ("--model-id", "music_model_id"),
    "ABSTRACTMUSIC_DURATION_S": ("--duration", "music_duration_s"),
    "ABSTRACTMUSIC_TEXT_PLANNER": ("--text-planner", "music_text_planner_mode"),
    "ABSTRACTMUSIC_VOCAL_LANGUAGE": ("--vocal-language", "vocal_language (request)"),
    "ABSTRACTMUSIC_ACESTEP_VOCAL_LANGUAGE": ("--vocal-language", "vocal_language (request)"),
    "ABSTRACTMUSIC_TORCH_DTYPE": ("--dtype", "music_torch_dtype"),
    "ABSTRACTMUSIC_TIMESIGNATURE": ("--timesignature", "timesignature (request)"),
    "ABSTRACTMUSIC_STRUCTURE_PROMPT": ("--structure-prompt / --no-structure-prompt", "structure_prompt (request)"),
    "ABSTRACTMUSIC_RUNTIME": ("--runtime", "music_runtime"),
    "ABSTRACTMUSIC_REVISION": ("--revision", "music_revision"),
    "ABSTRACTMUSIC_PIPELINE_CLASS": ("--pipeline-class", "music_pipeline_class"),
    "ABSTRACTMUSIC_MEMORY_MODE": ("--memory-mode", "music_memory_mode"),
    "ABSTRACTMUSIC_KEYSCALE": ("--keyscale", "keyscale (request)"),
    "ABSTRACTMUSIC_INSTRUMENTAL": ("--instrumental", "instrumental (request)"),
    "ABSTRACTMUSIC_FORMAT": ("--format", "format (request)"),
    "ABSTRACTMUSIC_ENHANCE_PROMPT": ("--enhance-prompt", "enhance_prompt (request)"),
    "ABSTRACTMUSIC_DEVICE": ("--device", "music_device"),
    "ABSTRACTMUSIC_COMPOSITION_MODE": ("--composition-mode", "music_composition_mode"),
    "ABSTRACTMUSIC_BPM": ("--bpm", "bpm (request)"),
    "ABSTRACTMUSIC_AUTO_LYRICS": ("--auto-lyrics", "auto_lyrics (request)"),
    "ABSTRACTMUSIC_ACESTEP_SHIFT": ("--shift", "music_acestep_shift"),
    "ABSTRACTMUSIC_VERBOSE": ("--verbose", "-"),
    "ABSTRACTMUSIC_ACESTEP_VERBOSE": ("--verbose", "-"),
    "ABSTRACTMUSIC_PRINT_PLAN": ("--print-plan", "-"),
    "ABSTRACTMUSIC_LOCAL_FILES_ONLY": ("--no-download", "-"),
    "ABSTRACTMUSIC_NUM_INFERENCE_STEPS": ("--steps", "music_num_inference_steps"),
    "ABSTRACTMUSIC_GUIDANCE_SCALE": ("--guidance-scale", "music_guidance_scale"),
    "ABSTRACTMUSIC_LM_BITS": ("--lm-bits", "music_lm_bits"),
    "ABSTRACTMUSIC_ALLOW_EARLY_END": ("--allow-early-end", "music_allow_early_end"),
    "ABSTRACTMUSIC_STRUCTURE_FILL": ("--structure-fill / --no-structure-fill", "music_structure_fill"),
    "ABSTRACTMUSIC_SILENCE_AFTER_SONG_END": ("--silence-after-end / --no-silence-after-end", "music_silence_after_song_end"),
    "ABSTRACTMUSIC_FADE_OUT_S": ("--fade-out", "music_fade_out_s"),
    "ABSTRACTMUSIC_ALLOW_CPU_RETRY": ("--allow-cpu-retry", "music_allow_cpu_retry"),
    "ACEMUSIC_BASE_URL": ("--acemusic-base-url", "music_acemusic_base_url"),
    "ELEVENLABS_BASE_URL": ("--elevenlabs-base-url", "music_elevenlabs_base_url"),
    "ELEVENLABS_MUSIC_MODEL": ("--elevenlabs-model", "music_elevenlabs_model"),
    "ELEVENLABS_MUSIC_OUTPUT_FORMAT": ("--elevenlabs-output-format", "music_elevenlabs_output_format"),
    "ENABLE_TORCH_COMPILE": ("--torch-compile", "music_torch_compile"),
}

#: Read from the environment on purpose: credentials only.
CREDENTIALS = ("ACEMUSIC_API_KEY", "ELEVENLABS_API_KEY", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def ignored_environment(surface: str = "cli") -> List[Dict[str, str]]:
    """The retired configuration variables set in this process (name and replacement only:
    a value can carry a secret, e.g. a token in a base URL's query or userinfo).

    Only the names in RETIRED_ENV (the variables a released version read); the test suite's
    own opt-in variables (ABSTRACTMUSIC_RUN_REAL_MODEL_TESTS ...) are not configuration.
    `surface` picks the replacement shown: "cli" (a flag) or "plugin" (a host config key)."""

    out: List[Dict[str, str]] = []
    for name in sorted(RETIRED_ENV):
        if not str(os.environ.get(name, "")).strip():
            continue
        flag, key = RETIRED_ENV[name]
        out.append({"variable": name, "use": flag if surface == "cli" else key})
    return out


def ignored_environment_note(surface: str = "cli") -> str:
    """One line naming every ignored variable and its replacement ("" when none is set)."""

    found = ignored_environment(surface)
    if not found:
        return ""
    parts = [item["variable"] + (f" (use {item['use']})" if item["use"] != "-" else "") for item in found]
    return "ignored: " + "; ".join(parts) + " (environment variables no longer configure AbstractMusic)"
