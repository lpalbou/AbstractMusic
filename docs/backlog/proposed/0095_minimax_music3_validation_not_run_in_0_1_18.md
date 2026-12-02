# Proposed: MiniMax-Music3 validation not run in 0.1.18

## Metadata
- Created: 2026-12-02
- Status: Proposed
- Completed: N/A

## ADR status
- Governing ADRs: `docs/adr/0001_music_provider_abstraction_and_dependency_policy.md`
- ADR impact: None

## Context
`completed/0093_minimax_music3_local_backend.md` shipped the backend with real-weights runs on
Apple silicon only (MLX up to 360 s; torch on MPS at 20, 30 and 45 s; torch on CPU in one 8 s
run). The user docs (`docs/minimax-music3.md`) state what was and was not run. This item lists the
runs that are still missing, so the docs can be widened only on evidence.

## What was not run
- NVIDIA CUDA (torch, bfloat16): implemented on the same code path as MPS; never run on NVIDIA
  hardware. Includes the automatic memory mode's 30 GiB CUDA threshold.
- Linux and Windows (any runtime).
- The torch runtime beyond 45 s on real weights (MLX has run up to 360 s).
- Structure fill beyond the one measured lyric shape (three lines, 19 words, at 90 s and 180 s):
  other line counts, lyrics with their own intro or outro, non-English lyrics, and the token-budget
  fallback on real weights.
- The caption phrasings not yet checked on real audio: `time signature is N/M.`, the language
  sentence (`The lyrics are sung in <Language>.`) and the spelled-out accidentals
  (`key is B flat, ...`). The tempo, key and style sentences follow the model's reference caption.

## Problem
These paths are documented as implemented but not run; users on them get no measured guarantee.

## What we want to do
Run each item with the shipped CLI and record the result (length exactness, lyric recall with the
lower-bound caveat, memory and time, end-of-song behaviour) the way 0093 recorded the Apple runs.

## Requirements
- Same measurement protocol as 0093 (named hardware, seeds, CLI defaults, commands next to WAVs).
- Update `docs/minimax-music3.md` ("What was run in this release" table) only with measured results.

## Scope
Measurement runs and documentation updates; code fixes found on the way get their own items.

## Non-goals
Performance tuning for CUDA; new features.

## Dependencies and related tasks
- `completed/0093_minimax_music3_local_backend.md`
- `proposed/0094_minimax_music3_tempo_matching_by_seed_audition.md`

## Expected outcomes
Each bullet above is either measured and documented, or explicitly deferred with a reason.
