# Completed: AbstractCore plugin verified end to end against AbstractCore 2.43.2

## Metadata
- Created: 2026-12-25
- Status: Completed
- Completed: 2026-12-25
- Priority: P1

## Context

The plugin's contract with AbstractCore (`abstractcore.capabilities_plugins` entry point,
`register_music_backend`, `declare_models`, the `llm.music` facade, the model materializer and
`abstractcore models download`) had been exercised by the unit suite against stand-in registries.
It had not been run against the released AbstractCore with real weights since the typed request
fields, composition plans and the engine table landed.

## What was done

- Installed AbstractCore 2.43.2 into the development environment and ran the plugin against it:
  discovery (`available_providers`, `list_models`, `provider_details`, `list_operations`,
  `capability_catalog`), model declarations with download plans, the materializer's presence
  probes, `abstractcore models download` (installed and dry-run), backend selection by full id,
  short name and by model, and generation through `llm.music.t2m` on ACE-Step 1.5 (typed fields,
  a composition plan), Stable Audio 3 SFX (model routing, provider short name), the
  `ModelWeightsMissingError` refusal for MiniMax-Music3 without weights, the `negative_styles`
  refusal on ACE-Step 1.5, and host config keys (`music_duration_s`, `music_acestep15_shift`).
- Fixed what the run found:
  - `music_duration_s` (and the per-backend key) was parsed into the backend configuration but the
    registry's model default overrode it for a request without a length. The plugin now sends the
    configured length as the request's, recorded as `duration_source: host_config`.
  - The host text planner (a language model) returned a voice description as `vocal_language`;
    the backend's own language check then failed the request. `_coerce_music_prompt_plan`
    validates the planner's vocal language, bpm, key and time signature and drops a value the
    models do not take with the warning `planner_field_not_recognised`. A planner's vocal
    language is not sent for an instrumental request.

## Validation

- Live, through AbstractCore 2.43.2 on this machine (MPS): four generations (ACE-Step 1.5 twice,
  Stable Audio 3 SFX twice), the two refusals, and the host keys honoured
  (`duration_s=12.0`, `duration_source=host_config`, `shift=2.0`, each with its source in
  `settings_sources`).
- `tests/test_sound_effect_seconds.py::test_the_hosts_configured_length_is_sent_when_the_request_gives_none`
  and `tests/test_minimax_music3_backend.py::test_planner_music_facts_the_models_cannot_take_are_dropped`.
- Full unit suite: 2721 passed, 16 skipped.

## Follow-ups

- AbstractCore's `models download` CLI rejects the positional provider and artifact when
  `--dry-run` follows them or when `--json` is absent (`abstractcore models --json --dry-run
  download -- <backend> <model>` works). That parsing belongs to AbstractCore.
- The root `abstractframework` profile pins still name abstractmusic 0.3.0.

## Dependencies and related tasks

- `docs/backlog/completed/059_engine_table.md`
