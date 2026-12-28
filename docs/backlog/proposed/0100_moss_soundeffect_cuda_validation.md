# Proposed: MOSS-SoundEffect measured on CUDA (memory, speed, bit-level check)

## Metadata
- Created: 2026-12-28
- Status: Proposed
- Completed: N/A

## ADR status
- Governing ADRs: `docs/adr/0001_music_provider_abstraction_and_dependency_policy.md`
- ADR impact: None

## Context
The `moss-soundeffect` runtime (`completed/064_moss_soundeffect_backend.md`) was validated against
the reference implementation and measured on Apple MPS only. Its registry block says so:
`runtime.runtimes.torch: [cuda, mps, cpu]`, `validated_devices: [mps]`, `memory_gb:
{resident_bfloat16: 6.6}`, `memory_measured_on: "... CUDA and CPU not measured"`,
`compute_s_per_audio_s: {mps_resident: [2.1, 2.2]}`.

AbstractCore 2.44.0 recommends the model for `output.sound` on NVIDIA hosts too. Its catalog row
`moss-soundeffect-v2` carries the MPS figure (12.4 GB, the Metal driver's peak during a request)
as the memory need of every host, and its recommendation tables say "The memory shown was
measured on Apple MPS in bfloat16; CUDA is not measured". On the 16 GB NVIDIA class the fit
verdict is `tight` on that MPS figure.

## Current code reality
Checked against the 0.7.0 tree (`d976ae0`):
- `src/abstractmusic/runtimes/moss_soundeffect/torch_runtime.py`: `resolve_dtypes` picks
  bfloat16 on `cuda` and `mps`, float32 on `cpu`, refuses float16; nothing in the runtime is
  MPS-specific except `torch_common.attention`'s explicit mask on MPS.
- `docs/moss-soundeffect.md`: the measured table is MPS only.
- `untracked/moss/bench_mps.py` and `untracked/moss/oracle.py` (scratch, not committed): the
  benchmark and the reference comparison used on this Mac; both run unchanged on CUDA given the
  reference clone (`untracked/upstream-ref/MOSS-TTS/moss_soundeffect_v2/`).
- `proposed/0095_minimax_music3_validation_not_run_in_0_1_18.md`: the same blocker, no NVIDIA
  hardware available to this project.

## Problem
The NVIDIA recommendation rests on a figure measured on another kind of device. The CUDA peak
is unknown: the runtime renders 1500 frames whatever the requested length, so the activation
peak, not the 6.6 GB of weights, decides whether a 16 GB card runs it, and a CUDA allocator
behaves differently from the Metal driver.

## What we want to do
Run the runtime on an NVIDIA GPU, record the measurements in the registry block and the docs, and
hand AbstractCore the CUDA figure for its NVIDIA rows.

## Why
AbstractCore's recommendation and fit verdict should rest on a measurement from the kind of device
they describe. Until then the tables carry a caveat; a measurement removes it.

## Requirements
- Reference comparison on CUDA (the oracle: same seed, same steps, fp32, cosine and relative error
  against the reference implementation), once.
- Measurements, each in a fresh process, with `torch.cuda.max_memory_allocated` and
  `max_memory_reserved` after a request, on at least 3 s, 10 s and 30 s requests at 100 steps:
  peak memory, load time, seconds of compute per second of rendered audio.
- Registry block: `validated_devices` gains `cuda`; `memory_gb` gains the CUDA peak under its own
  key; `compute_s_per_audio_s` gains `cuda_resident`; `memory_measured_on` and
  `speed_measured_on` name the card, driver, torch version and date.
- `docs/moss-soundeffect.md` measured table and `docs/capabilities.md` matrix regenerated;
  CHANGELOG entry.
- Optional, if time allows: one CPU float32 request timed, so the processor row can say a number
  instead of "not timed".
- Hand-off to AbstractCore: the catalog row `moss-soundeffect-v2` (resident bytes and
  `measured_with` for the NVIDIA rows) and `_device_notes` in `config/recommendations.py`; a
  separate AbstractCore PR, regenerating `docs/recommended-models.md`.

## Suggested implementation
Reuse `untracked/moss/bench_mps.py` with the CUDA counters instead of the MPS ones, and the
oracle as is. Report cool and hot runs if the card throttles.

## Scope
Measurement and recording only. No runtime change unless the CUDA run exposes a defect, which
then becomes its own item.

## Non-goals
- No float16 path: refused by design (the residual stream overflows).
- No new quantized package.

## Dependencies and related tasks
- `completed/064_moss_soundeffect_backend.md`, `proposed/0095_minimax_music3_validation_not_run_in_0_1_18.md`
  (same hardware blocker), `recurrent/dependency_and_artifact_hygiene.md`.
- AbstractCore `abstractcore/assets/model_downloads_catalog.json` row `moss-soundeffect-v2`,
  `abstractcore/config/recommendations.py` (`_MEASURED_WITH`, `_device_notes`),
  `tests/config/test_recommendations_matrix.py` (`test_sound_effects_follow_the_pytorch_builds_and_the_memory_gate`).

## Expected outcomes
The registry, the docs and AbstractCore's NVIDIA rows carry a CUDA measurement; the "CUDA is not
measured" note disappears from AbstractCore's sound-effect rows.

## Validation
- The oracle's cosine and relative error on CUDA in the completion report.
- The registry tests (`tests/test_capabilities.py`, `tests/test_moss_soundeffect_backend.py`)
  and `abstractmusic models --markdown` regenerated into `docs/capabilities.md`.

## Promotion criteria
Promote when an NVIDIA GPU is available to this project, or when a user reports the 16 GB NVIDIA
verdict wrong in either direction.
