# Proposed: Tempo matching by seed audition for MiniMax-Music3

## Metadata
- Created: 2026-12-02
- Status: Proposed
- Completed: N/A

## ADR status
- Governing ADRs: `docs/adr/0001_music_provider_abstraction_and_dependency_policy.md`
- ADR impact: None

## Context
MiniMax-Music3 has no tempo input; `--bpm` is written into its caption (`bpm is N.`). Measured on
real weights through the shipped CLI (Apple M5 Max, MLX, 30 s clips, a plain vocal prompt, tempo
measured with an onset-based estimator exact on 11 of 12 synthetic songs):

- At 70, 100, 130 and 160 bpm on three seeds each: within 5% of the request on 1 of 12 clips,
  within 10% on 2 of 12; measured tempos stayed between about 80 and 165 bpm whatever was asked
  (70 and 160 were missed on every clip).
- With `--guidance-scale 2.5`: 1 of 8 within 5%, 3 of 8 within 10%; lyric recall and generation
  time unchanged.

The key, by contrast, was followed on 6 of 8 clips. A longer request with the same seed and
prompt starts with the same music (the shorter clip is the opening of the longer one, up to the
decode window that contains the cut), so a short preview predicts the opening tempo of the full
render.

## Current code reality
`backends/minimax_music3.py` writes the bpm into the caption and returns one take per request.
`abstractmusic.audio_analysis.inspect_tempo_trajectory_file/bytes(...)` provides a diagnostic
beat-period trajectory (dominant onset rate, not exact tempo). Nothing searches seeds.

## Problem
A user who needs a given tempo has to generate, measure and retry by hand, at minutes per take.

## What we want to do
An opt-in mode (for example `--match-tempo` or a `MusicManager` helper) that renders short
previews (for example 15 to 20 s) on N seeds, measures each preview's tempo, and renders the full
length on the seed closest to the request, reporting every preview's measured tempo.

## Why
It turns a rarely followed request into a measured choice without changing the model, at the cost
of N short previews.

## Requirements
- Opt-in; the default path is unchanged.
- Report each preview's seed and measured tempo in the metadata, and the chosen seed.
- Refuse when no tempo is requested; respect the duration contract for the final render.

## Suggested implementation
Reuse the backend with a short `duration_s` per seed; measure with a tempo estimator validated on
synthetic songs first; pick the minimum relative error, ties broken by the lower seed.

## Scope
Backend or manager helper, CLI flag, tests with a stand-in runtime, docs.

## Non-goals
Changing the model's sampling or guidance; time-stretching the audio.

## Dependencies and related tasks
- `proposed/0090_tempo_stability_gate.md` (tempo measurement reliability)
- `completed/0093_minimax_music3_local_backend.md`

## Expected outcomes
Acceptance: on the 70 to 160 bpm matrix above, with 6 previews per request, the final render is
within 10% of the request on clearly more clips than the 2 of 12 baseline, with the preview cost
reported; the measured numbers are published in `docs/minimax-music3.md`.
