# Completed: Typed request fields and composition plans rendered for the song models

## Metadata
- Created: 2026-12-24
- Status: Completed
- Completed: 2026-12-24
- Priority: P2

## Context

After 0.4.0 the package had seven song-capable backends but two of its request abstractions were
conventions rather than types: style words, the instrumental switch, tempo, key and time signature
travelled as `extra` keys of `AudioGenerationRequest` (a typo was caught only by each backend's
unknown-extra refusal), and song structure was a lyrics convention (`[verse]` lines). The typed
`MusicCompositionPlan` / `MusicSectionPlan` existed but only ElevenLabs consumed it; every other
model refused a plan.

## Problem

A caller writing against the abstraction, not against one backend, needs the same six values to be
fields with one spelling and one refusal message, and needs a section plan to reach every model that
can follow sections, through whatever channel that model has.

## What was done

- `AudioGenerationRequest` gained `instrumental`, `positive_styles`, `negative_styles`, `bpm`,
  `keyscale`, `timesignature` (`PROMOTED_REQUEST_FIELDS`); `__post_init__` moves a legacy `extra`
  key into its field and refuses two different values for one key.
- `backends/_request_checks.refuse_unsupported_fields` and `style_words`; every backend declares the
  fields it reads and refuses the others by name; the accepted `extra` sets hold settings only.
- `abstractmusic.composition`: `coerce_composition_plan`, `render_composition_plan`,
  `RenderedCompositionPlan`, `apply_composition_plan` (the four song backends call it, so a plan
  given to a backend directly is rendered the same way; the block-versus-backend conformance test
  checks that the backend honours what the `prompt` cell says).
- `MusicManager.generate_audio`: the six values are popped into typed fields (the planner consumes
  styles and negative styles as before); a plan is rendered when the model's
  `inputs.composition_plan` cell is `prompt` (lyrics, styles into the field or the prompt, the
  sections' total as the length with `duration_source: composition_plan`, metadata
  `composition_plan_rendered`, refusals for lyrics beside sections, a differing `duration_s`, and
  negative styles in the plan); compiled and pre-planned plans attach only to a `native` model.
- Registry: six records moved from `unsupported` to `prompt` with notes saying what is rendered.
- Docs (`api.md` request fields and the plan table, `architecture.md`, model pages,
  `troubleshooting.md`, `repl.md`, skill, llms files), changelog `Unreleased`.

## Validation

- `tests/test_typed_request_fields.py` (17): the type, the move from `extra`, the twice-given
  refusal, the manager sending fields, string style lists, backend refusal by name, rendering
  (sections, folded section styles, ElevenLabs spellings, every refusal), the registry cells, and
  plans through the manager on MiniMax-Music3, ACE-Step XL, ElevenLabs and a model with no channel.
- Manager-level plan tests on the fake runtimes of `acestep15` and `heartmula` (lyrics, caption or
  tags, duration from the plan).
- CLI test: `--composition-plan` on `acestep15` renders the sections, takes their total as the
  length (`Generating 30 s with acestep15 (the composition plan's sections).`) and refuses a
  `--duration` that disagrees.
- Real weights, Apple M5 Max (MPS, bfloat16): `abstractmusic --backend acestep15 t2m "dreamy synth
  pop song" --composition-plan plan_30s.json --seed 1` (three sections, 12 + 12 + 6 s, styles
  `dreamy, synth pop, female vocals` plus a section style `anthemic`) produced a 30.00 s stereo WAV
  in 3.9 s of compute (8.3 s wall); the metadata shows the caption `dreamy synth pop song, female
  vocals, anthemic` (words already in the prompt not repeated), the three `[Section]` blocks as
  `lyrics_sent`, `duration_source: composition_plan` and `composition_plan_rendered`. Peak 0.89,
  RMS 0.11, a 3.3 s quiet tail after the outro line. Not listened to.
- Full unit suite: 2702 passed, 16 skipped; `mkdocs build --strict` exit 0.

## Follow-ups (not blockers)

- Per-section durations are not enforced by the local models (they read only the tags); the
  rendered plan records them, and a future adherence measurement could fill `controls.structure`.
- The CLI has no flag to write a plan inline; `--composition-plan PATH` takes a JSON file.

## Dependencies and related tasks

- `docs/backlog/completed/020_music_abstraction_and_capability_registry.md`
- `docs/backlog/completed/055_heartmula_optional_provider.md`
- `docs/backlog/completed/056_acestep15_native_runtime_provider.md`
