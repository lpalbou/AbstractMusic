# Completed: Adversarial review of the AbstractCore integration

## Metadata
- Created: 2026-12-25
- Status: Completed
- Completed: 2026-12-25
- Priority: P1

## Context

After 0.6.1 shipped the derived operation schemas, two independent reviewers were asked to break
the integration: one the plugin and its surfacing of capabilities, the other AbstractCore's music
facade, server routes and discovery. Every confirmed defect was fixed in the package that owns it:
this item records the AbstractMusic side; the AbstractCore side is a pull request against its main
branch (`changelog.d/music-surface-review.md` there).

## What was done

- `yue` (Cantonese) is a language code: the capability schema accepts ISO 639-1 codes or the codes
  in `LANGUAGE_CODES_WITHOUT_ISO_639_1`, the planner's language tables know `yue`/Cantonese, and
  the ACE-Step 1.5 block lists it (50 codes). `decide_request(vocal_language="yue")` no longer
  refuses a language the backend sings.
- Plugin: `_requested_seconds` raises `MusicRequestError`; a host-configured length outside the
  selected model's range is refused with `MusicConfigError` naming the key
  (`_refuse_configured_duration_the_model_cannot_make`); `lyrics_to_music` comes from
  `MusicModelSpec.effective_tasks` (native lyrics input); `acestep` reads `guidance_scale` from
  the host keys; `music_*` keys sent as request fields are refused before any model loads; the
  Diffusers capability's lyrics-folding `t2m` override is gone.
- `request_parameter_schema`: `seed` merged from `controls.seed`; vocal-language values named,
  not enforced.
- `OptionalDependencyMissingError.dependency_missing = True`.

## Validation

- `tests/test_plugin_review_2026_12_25.py` (one test per finding, with a recording fake backend),
  `tests/test_request_parameter_schema.py`, `tests/test_capabilities.py` (`language_code`,
  regenerated matrix), `tests/test_capabilities_decide.py`.
- Full suite, clean Python 3.12 gate, mkdocs strict, build and twine check (see the release).
- AbstractCore side, live against this working tree through its test client (no model loaded):
  an unknown task is 400, `lyrics_to_music` reaches the plugin as such, `music_duration_s` as a
  request field is 400, two model fields that disagree are 400, `format`/`response_format` that
  disagree are 400, `device` is not forwarded, the discovery routes list the sound-effect models.

## Follow-ups

- AbstractCore: the `X-AbstractCore-Music-Metadata` header is dropped whole above 4 KiB and the
  music route has no JSON variant; the plugin's metadata is about 1.5 KB today.

## Dependencies and related tasks

- `docs/backlog/completed/062_operation_schema_from_capability_blocks.md`
- `docs/backlog/completed/061_abstractcore_plugin_end_to_end.md`
