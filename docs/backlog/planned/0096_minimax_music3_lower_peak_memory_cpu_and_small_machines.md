# Planned: Lower peak memory for MiniMax-Music3 on the CPU path and on small machines

## Metadata
- Created: 2026-12-02
- Status: Planned
- Completed: N/A
- Priority: P1

## ADR status
- Governing ADRs: `docs/adr/0001_music_provider_abstraction_and_dependency_policy.md`
- ADR impact: None expected. If a default precision or memory mode changes per device, record the
  rule in the item's completion report and in `docs/minimax-music3.md`; an ADR is needed only if
  the rule is meant to apply to other local backends.

## Context
MiniMax-Music3 is 28.6 GB of 16-bit weights: an 8.6B-parameter language model (about 17 GB), a
0.6B depth decoder, a 2.4B flow transformer, a condition encoder and a vocoder. Peak memory
measured on one machine (Apple M5 Max, 128 GB, torch 2.12, mlx 0.31.2), from
`docs/minimax-music3.md`:

| Path | Peak memory |
| --- | --- |
| MLX, resident | 29.0 GB |
| MLX, staged | 17.5 GB |
| MLX, resident, 8-bit language model | 22.5 GB |
| torch on MPS, resident | about 22 GB allocated (26 GB driver) |
| torch on MPS, staged | about 17 GB |
| torch on CPU, float32, resident (8 s clip) | 51 GB process RSS |

The CPU figure is the outlier: it is what a user without an Apple or NVIDIA GPU gets.

## Current code reality
Read before editing; re-check each line, the runtime files change often.

- `src/abstractmusic/runtimes/minimax_music3/torch_runtime.py`:
  - `_AUTO_DTYPES["cpu"]` is float32 for every component (43.4 GB of weights, 51 GB peak RSS;
    autoregressive stage 0.92 frames/s, 5.2 s per guided transformer step).
  - The comment above `_AUTO_DTYPES` records a measured opt-in:
    `dtype={"language_model": "bfloat16", "rvq_depth_decoder": "bfloat16"}` on CPU runs the
    autoregressive stage at 2.9 frames/s with 16.7 GB instead of 33.4 GB (finite; the prompt
    prefill upcasts to float32). It is not the default and has no listening result.
  - `resolve_memory_mode`: `auto` picks `resident` on CPU only with at least 96 GiB
    (`CPU_FLOAT32_RESIDENT_MIN_SYSTEM_BYTES`), else `staged`. The staged peak on CPU has never
    been measured (the measuring machine has 128 GB, so `auto` chose resident).
  - The condition encoder and vocoder are pinned to float32 on every device (`_PINNED_FLOAT32`;
    a bfloat16 vocoder measured 37.9 to 41.6 dB SNR against float32, float16 produces NaN).
  - No weight quantization in the torch runtime.
- `src/abstractmusic/runtimes/minimax_music3/mlx_runtime.py`: `lm_bits=8` quantizes the
  language-model blocks at load (8-bit: 2.5% logit error, 98% guided top-50 overlap against
  float32). `lm_bits=4` is refused (21% logit error, 75% overlap). Staged mode combined with
  `lm_bits=8` has not been measured.
- `src/abstractmusic/backends/minimax_music3.py`: `MiniMaxMusic3BackendConfig.lm_bits`,
  `memory_mode`, `dtype`; CLI `--lm-bits`, `--memory-mode`, `--dtype`.
- The capability block of `MiniMaxAI/MiniMax-Music3` in
  `src/abstractmusic/assets/music_model_capabilities.json` carries `runtime.memory_gb`
  (`resident_bfloat16: 29`, `staged: 17.5`, `cpu_float32: 51`) with `memory_measured_on`, and
  `find_models(fits_memory_gb=...)` reads it.

## Problem
The CPU path needs 51 GB, which rules out most machines that have no supported GPU, and the
lowest measured figure on any path is 17 GB, above a 16 GB machine. The lower-memory
combinations that the code already allows have not been measured, and the cheapest one (16-bit
language model on CPU) is not the default although it measured both smaller and faster.

## What we want to do
Measure every lower-memory combination the code already supports, make the best one the default
where it is also not worse in quality, and add the missing pieces (quantization in the torch
runtime, a staged 8-bit path) only where the measurements show they are needed.

## Why
A CPU mode that needs a 64 GB machine is a CPU mode almost nobody can use; a model that cannot
run on a 16 GB machine excludes the most common Apple silicon laptops and 12 to 16 GB NVIDIA
cards.

## Requirements
- Every figure published is measured: peak memory (process RSS on CPU; allocator and driver
  figures on MPS; MLX peak), wall time per stage, on a named machine, for a stated clip length.
  The measurement states whether the page cache holding the weights is counted.
- Quality is checked for every change of precision or quantization, in this order: teacher-forced
  logit error and guided top-50 overlap against float32 on real weights; then at least four 20 s
  clips per configuration, with lyric recall, exact duration and a listening note, compared with
  the same seeds on the current default.
- No silent change of what a named setting does: an explicit `--dtype`, `--memory-mode` or
  `--lm-bits` is honoured or refused; `auto` may choose, and the result records what it chose and
  why (as `memory_mode_reason` does today).
- The capability block's `runtime.memory_gb` and `memory_measured_on` are updated from the
  measurements, one label per measured configuration.

## Suggested implementation
In order of expected gain per unit of work:

1. CPU, 16-bit language model and depth decoder (already runs: 16.7 GB instead of 33.4 GB for
   the autoregressive stage, 2.9 instead of 0.92 frames/s). Measure the full pipeline peak and
   quality; if it holds, make it the CPU `auto` precision and lower the resident threshold.
2. CPU, staged. Measure it as it is (float32) and with step 1.
3. Flow transformer in 16-bit on CPU (it is bfloat16 on MPS: latents within 1.8% of float32).
   Measure speed, since bfloat16 arithmetic on CPUs without native support can be slow.
4. Staged plus `lm_bits=8` on MLX: measure; expected to be the smallest GPU configuration.
5. 8-bit language-model weights in the torch runtime (CUDA, MPS, CPU), stored quantized and
   converted per layer at use, with the same error measurement as MLX. Only if steps 1 to 4
   leave a target unmet.
6. A mixed scheme below 8 bits (for example 4-bit for the least sensitive blocks) only with a
   per-block sensitivity measurement first; plain 4-bit is already measured and refused.

## Scope
Measurements, defaults of `auto` precision and memory mode per device, the capability block,
`docs/minimax-music3.md` (memory table and guidance), tests for the resolution rules with a
stand-in runtime.

## Non-goals
- Changing the vocoder or condition-encoder precision (measured, refused).
- Pre-quantized weight repositories: tracked separately (publishing 8-bit and mixed-precision
  copies on the AbstractFramework Hugging Face organization).
- Any change that shortens or alters the requested duration.

## Dependencies and related tasks
- `completed/0093_minimax_music3_local_backend.md`
- `proposed/0095_minimax_music3_validation_not_run_in_0_1_18.md` (NVIDIA, Linux, Windows)
- `docs/minimax-music3.md` ("Memory modes and precision", the measurement table)
- Machine rule for whoever runs it: one model process over about 4 GB at a time, through the
  shared GPU lock.

## Expected outcomes
- A published, measured table of peak memory and time for: CPU float32 resident (today), CPU
  staged, CPU with 16-bit language model (resident and staged), MLX staged with the 8-bit
  language model, and any configuration added.
- The CPU default needs clearly less than 51 GB, with the figure and the quality comparison
  recorded; a stated answer to "does it run on a 32 GB machine without a GPU" and "does any
  configuration run on a 16 GB machine".

## Validation
- Unit tests for `resolve_memory_mode` and the automatic precision per device (stand-in runtime,
  simulated memory sizes).
- Real-weights runs through the GPU lock, with the commands, seeds and measured figures kept in
  the completion report.
- `tests/test_capabilities_backends.py` and the registry tests stay green after the block is
  updated.

## Progress checklist
- [ ] Re-check current code and docs before editing.
- [ ] Measure the existing combinations (steps 1 to 4) before writing new code.
- [ ] Implement the smallest robust change.
- [ ] Add or update focused tests.
- [ ] Update user-facing docs and the capability block.
- [ ] Run validation and record results in a completion report.

## Guidance for the implementing agent
Favor clean, simple, robust, efficient work. Measure first: two of the candidate gains already
run today and only lack a full measurement and a listening check.
