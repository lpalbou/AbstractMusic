# Proposed: ElevenLabs sound generation as a remote sound-effect backend

## Metadata
- Created: 2026-12-28
- Status: Proposed
- Completed: N/A

## ADR status
- Governing ADRs: `docs/adr/0001_music_provider_abstraction_and_dependency_policy.md`
- ADR impact: None (a remote backend over stdlib HTTP, credential from the environment only, no
  fallback: the same shape as the ElevenLabs Music backend).

## Context
Since 0.7.0 the package makes sound effects locally with MOSS-SoundEffect v2.0 (`moss-soundeffect`,
`completed/064_moss_soundeffect_backend.md`), and AbstractCore 2.44.0 recommends it for
`output.sound`. Every sound-effect backend is local and runs on PyTorch (`moss-soundeffect`,
`stable-audio-3`, `stable-audio`). A host without a GPU, or without PyTorch, has no sound-effect
path at all: AbstractCore's recommendation table tells such hosts to use another computer. Music
has a remote path for that case (`elevenlabs-music`); sound effects have none.

ElevenLabs offers sound generation as a separate endpoint of the same API the music backend
already speaks, with the same credential.

## Current code reality
Checked against the 0.7.0 tree (`d976ae0`):
- `src/abstractmusic/backends/elevenlabs_music.py`: stdlib HTTP only (`_request`), base URL
  `https://api.elevenlabs.io` as an explicit config field, the credential read from
  `ELEVENLABS_API_KEY` only (`ElevenLabsMusicBackendConfig.from_env`), health endpoint, error
  detail extraction, MIME sniffing and format handling (`_mime_for_format`, `_coerce_audio_bytes`).
  It calls `/v1/music` and `/v1/music/plan`; it has no sound-generation call.
- `src/abstractmusic/engines.py`: one `EngineSpec` per backend; `elevenlabs` (backend id
  `abstractmusic:elevenlabs-music`) declares `remote=True`. The plugin registers every
  `in_plugin` spec; nothing else in the package needs to change for a new engine to reach the
  CLI, REPL, web UI and AbstractCore (`completed/059_engine_table.md`).
- `src/abstractmusic/assets/music_model_capabilities.json`: `elevenlabs/music_v1` has
  `text_to_music` only. There is no remote `text_to_audio` record.
- `src/abstractmusic/integrations/abstractcore_plugin.py`: `_AbstractMusicElevenLabsMusicCapability`
  with `ELEVENLABS_PRIORITY` (below every local backend) and the credential probe.
- Research note (2026-12-26, to re-check against `https://api.elevenlabs.io/openapi.json`, which
  the music backend already cites as `_SPEC_URL`): `POST /v1/sound-generation` takes `text`,
  `duration_seconds` (0.5 to 30; omitted means the service chooses), `prompt_influence` (0 to 1),
  `loop` (seamless loop) and `model_id` (`eleven_text_to_sound_v2`; a v3 was announced), with
  `output_format` as a query parameter.

## Problem
A request for a sound effect on a machine that cannot run the local engines fails with no remote
option, while the credential and the HTTP plumbing for the same vendor are already in the package.

## What we want to do
Add a remote sound-effect backend, `elevenlabs-sound` (backend id
`abstractmusic:elevenlabs-sound`), that answers `text_to_audio` through ElevenLabs sound
generation, sharing the music backend's request, error and credential code.

## Why
- A sound-effect path for hosts without a GPU (AbstractCore's processor-only and Intel-Mac rows).
- The same vendor and key as the music path: one credential, one set of HTTP rules.
- Keeps the package's rule that a named backend runs or the call fails: this is a backend the
  caller names, never a fallback for a local engine that cannot load.

## Requirements
- stdlib HTTP only; the credential from `ELEVENLABS_API_KEY` only; base URL, model id and output
  format as explicit config fields and CLI flags (`--elevenlabs-base-url` already exists).
- A registry record `elevenlabs/sound_v1` (or the model id the spec names) with
  `tasks: [text_to_audio]`, the duration range from the spec, `prompt_influence` and `loop` as
  typed inputs with ranges, `negative_prompt` and `seed` marked unsupported (refused by name).
- `refuse_unsupported_fields` for every promoted field the endpoint has no channel for
  (`instrumental`, styles, `bpm`, `keyscale`, `timesignature`, `vocal_language`, lyrics).
- Length: `duration_s` sent as `duration_seconds`; outside 0.5 to 30 s refused before the call.
- The plugin registers it with a priority below the local sound-effect engines and the credential
  probe the music capability uses, so AbstractCore lists it as usable only with a key.
- Docs: `docs/models.md`, `docs/api.md`, the capability matrix, README's remote section, the
  skill; CHANGELOG entry.

## Suggested implementation
Share code with `elevenlabs_music.py` through a small module (`_elevenlabs_http.py`) holding
`_request`, `_env`, `_join_url`, the MIME helpers and the error extraction; the two backends
import it. Keep two backends and two engine specs rather than one backend with two tasks, so
capability blocks, priorities and docs stay per task.

## Scope
The backend, its engine spec, registry record, plugin registration, tests with a fake HTTP
transport, docs. A real call against the service with a key once, recorded in the completion
report.

## Non-goals
- No automatic use when a local engine is unavailable (no fallback).
- No change to the music backend's behaviour.
- No AbstractCore recommendation change: `output.sound` keeps recommending MOSS; a remote row would
  be a separate AbstractCore decision.

## Dependencies and related tasks
- `completed/064_moss_soundeffect_backend.md` (the local sound-effect path and its capability block
  shape), `completed/059_engine_table.md`, `completed/063_adversarial_review_abstractcore_integration.md`.
- AbstractCore 2.44.0 `docs/recommended-models.md` (the hosts that have no sound-effect path today).

## Expected outcomes
`abstractmusic --backend elevenlabs-sound t2m "glass shattering" --duration 2 --task text_to_audio`
produces a clip with a key, refuses without one, and AbstractCore lists the backend with its
credential state.

## Validation
- Unit tests with a fake transport: payload fields, duration bounds, refused fields, error
  mapping, format handling.
- One real request with a key (not in CI), its metadata in the completion report.
- `pytest -q -m "not integration"` in a clean venv; `mkdocs build --strict`.

## Promotion criteria
Promote when a host without a GPU needs sound effects through AbstractCore, or when the owner asks
for the remote path.
