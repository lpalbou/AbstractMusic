# Completed: Operation schemas derived from the capability blocks

## Metadata
- Created: 2026-12-25
- Status: Completed
- Completed: 2026-12-25
- Priority: P1

## Context

The AbstractCore plugin's `list_operations` published one static parameter schema per backend
(prompt, lyrics, styles, length, seed, format, steps, guidance, instrumental, planner flags). It
listed none of the typed fields added in 0.5.0 (`bpm`, `keyscale`, `timesignature`,
`vocal_language`, `composition_plan`, `negative_prompt`), and it listed `negative_styles` for
models that refuse it. AbstractCore relays that schema to hosts and agents as is, so what a host
could see of a model's capabilities through AbstractCore was less than what the model takes.
Found while auditing AbstractCore 2.43.2 against 0.6.0 (`061_abstractcore_plugin_end_to_end.md`).

## What was done

- `abstractmusic.capabilities.request_parameter_schema(blocks, formats=...)`: one JSON Schema
  from the capability blocks of the models that do a task. A property appears when a block
  supports the input or control behind it, with the widest range, the union of listed values
  (enforced as `enum` for a vocal language, named in the description for time signatures, which
  backends also read as `4/4`) and the registry's note as description; the length carries the
  widest bounds and a default when the models agree; the planner flags are always offered.
- The plugin builds `blocks_by_task` from its runnable models and publishes one schema per task
  (the generic Diffusers backend uses its generic block).

## Validation

- `tests/test_request_parameter_schema.py`: ACE-Step 1.5 (bpm 30 to 300, 49 language codes,
  time signatures named not enforced, no `negative_styles`, `negative_prompt` or
  `guidance_scale`), the SFX model (no song fields), ElevenLabs (plan channel fields), a merge of
  two blocks (widest range, union of fields), and the plugin's per-task schemas for Stable Audio 3.
- Full suite 2726 passed; clean Python 3.12 gate; mkdocs strict.

## Follow-ups

- The web UI's `form_fields` walks the same cells with its own form vocabulary; the two could
  share one field table.

## Dependencies and related tasks

- `docs/backlog/completed/061_abstractcore_plugin_end_to_end.md`
