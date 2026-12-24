# Completed: HeartMuLa optional provider on a package-owned PyTorch runtime

## Metadata
- Created: 2026-05-15
- Status: Completed
- Completed: 2026-12-24
- Priority: P2

## Context

HeartMuLa publishes `HeartMuLa/HeartMuLa-oss-3B-happy-new-year`, which the Hugging Face model card
describes as an open-source text-to-audio/music model with strong lyrics controllability and music
quality. The official `HeartMuLa/heartlib` GitHub repo documents local generation conditioned on
lyrics and tags with the paired HeartCodec checkpoint.

## Current code reality

- AbstractMusic has no HeartMuLa backend.
- `src/abstractmusic/assets/music_model_capabilities.json` includes HeartMuLa metadata as a
  planned research provider.
- The current unified request type has first-class `lyrics`, `vocal_language`, `duration_s`,
  `guidance_scale`, `format`, and `extra` fields. HeartMuLa also needs tags.
- HeartMuLa's official docs recommend Python 3.10, downloading `HeartMuLaGen`,
  `HeartMuLa-oss-3B-happy-new-year`, and `HeartCodec-oss-20260123`, then running
  `examples/run_music_generation.py`.
- The Hugging Face model files are sharded safetensors and the model card reports Apache-2.0
  licensing. The reviewed model page reported F32 tensor type; official runtime docs default
  HeartMuLa to bf16 and HeartCodec to fp32.

## Problem

HeartMuLa is a credible open-source music generator, but it is not a simple single-checkpoint
Diffusers pipeline. A naive integration would pull a heavy runtime stack and paired codec into the
base package.

## What we want to do

Evaluate and, if practical, implement HeartMuLa as an optional provider behind a dedicated extra
and explicit backend id.

## Why

HeartMuLa could complement ACE-Step because it is Apache-2.0, explicitly music-focused, and
lyrics/tags conditioned. It may be valuable for users who need controllable song generation.

## Requirements

- Keep HeartMuLa out of base dependencies.
- Use only official sources for model artifacts and runtime code.
- Prefer official 8-bit artifacts if HeartMuLa publishes them. If none exist, use official bf16
  for HeartMuLa and fp32 for HeartCodec as documented by upstream.
- Add `tags` support in a typed way if it becomes a common music-generation field; otherwise pass
  it through an explicit HeartMuLa config/extra path.
- Support `lyrics`, `duration_s`/`max_audio_length_ms`, `guidance_scale`/`cfg_scale`, seed or
  sampling controls if upstream exposes them, and output format handling.
- Avoid adding external codecs to base. If upstream only writes MP3, either keep MP3 as provider
  output or add a minimal, explicit conversion path under the HeartMuLa extra.
- Add real smoke validation gated by env vars because the model and codec are large.
- Document hardware, memory, expected runtime, and lazy-load behavior.

## Suggested implementation

Start with a wrapper around the official `heartlib` runtime or CLI in an optional backend. Only
recode internal glue where it reduces dependency surface without copying a large upstream project.
If official APIs are unstable, keep the provider experimental.

## Scope

- Provider feasibility spike.
- Optional dependency profile.
- Backend/config implementation if feasible.
- Registry/docs/tests updates.

## Non-goals

- Do not make HeartMuLa the default provider in this task.
- Do not vendor large upstream code unless there is no stable package/API and the license review is
  complete.
- Do not use unofficial quantized checkpoints as defaults.

## Dependencies and related tasks

- `docs/backlog/planned/020_music_abstraction_and_capability_registry.md`
- `docs/backlog/completed/040_real_generation_validation_matrix.md`
- `docs/backlog/completed/050_dependency_profiles_and_optional_providers.md`
- Sources:
  - `https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B-happy-new-year`
  - `https://github.com/HeartMuLa/heartlib`

## Expected outcomes

- Clear decision on whether HeartMuLa is a supported optional provider or research-only.
- If implemented, users can generate music through `MusicManager` with the same public abstraction.
- Heavy HeartMuLa/HeartCodec dependencies remain explicit.

## Validation

- `python -m pytest -q -m "not integration"`
- Fake-backed provider tests for argument mapping.
- Opt-in real smoke test using official checkpoints and a short lyrics/tags input.
- WAV/MP3 artifact validation and no generated media tracked in git.

## Progress checklist

- [x] Inspect official `heartlib` runtime API and dependency footprint (read-only clone under
  `untracked/upstream-ref/heartlib`; it pulls `transformers`, `torchaudio` and a vendored codec stack).
- [x] Decide wrapper vs minimal internal implementation: internal implementation on torch, numpy,
  safetensors and tokenizers only (same rule as MiniMax-Music3); no `heartlib` at runtime.
- [x] Add optional extra and backend config (`heartmula` extra, `HeartMuLaBackendConfig`).
- [x] Add tests and docs.
- [x] Run real smoke validation (Apple MPS, 8 s and 15 s songs).

## Completion report (2026-12-24)

What was done:

- `abstractmusic.runtimes.heartmula`: `contract` (frame layout, prompt encoding, sampling recipe,
  codec window plan, settings, runtime protocol), `weights` (three repositories resolved and
  verified in the Hugging Face cache, shard index check, download only when allowed),
  `torch_modules` (Llama-shaped backbone and depth decoder, HeartCodec residual quantizer, flow
  estimator and scalar decoder, built from the checkpoints' `config.json`; parameter plans validated
  against the real headers: 289 + 5 + 326 + 167 tensors, no mismatch), `torch_runtime` (CUDA, MPS,
  CPU; bfloat16 model on a GPU, float32 codec; `resident` and `staged` memory modes; CPU-seeded
  sampling; exact trimming; finite checks). Shared primitives moved to
  `abstractmusic.runtimes.torch_common`.
- `abstractmusic.backends.heartmula`: `HeartMuLaBackend`, `HeartMuLaBackendConfig`; refusals before
  any load (negative prompt, composition plan, minimum duration, non-WAV, sample rate, unknown
  extras, blank prompt, `lyrics="auto"`, lyrics with `instrumental`, the 8192-position budget); tags
  from the prompt plus `positive_styles` and `vocal_language`; exact duration or `allow_early_end`;
  metadata with tags, timings, runtime details, licence; `ModelWeightsMissingError` with the
  download size and commands.
- Integration: registry record runnable (`default_for_backend`, full capability block, status
  `smoke-validated-mps-bf16`), `RUNNABLE_BACKEND_KINDS`, CLI (`--backend heartmula`, aliases, song
  flags shared with `minimax-music3`, `--print-plan` tags), AbstractCore plugin (priority 15,
  `music_heartmula_*` keys, declared download with the two required repositories), `heartmula`
  extra, capability matrix, docs (`docs/heartmula.md` and every page that enumerates engines),
  skill, llms files, changelog.
- Tests: `tests/test_heartmula_backend.py` (24) and `tests/test_heartmula_torch_runtime.py` (40, on a
  miniature model through the real code: parameter plans, rotary, KV cache, weight-norm folding,
  decoder lengths, sampling masks and guidance, exact and seeded generation, staged order, guards),
  plus the enumerating suites updated; full suite 2579 passed.

Validation on the real weights (Apple M5 Max, PyTorch 2.12, MPS, bfloat16 model, float32 codec):
an 8 s clip in 34.1 s of compute (load 9.6 to 14.4 s, autoregression 24.9 s, codec 9.2 s; spectral
flatness median 0.0003, stereo correlation 0.87: tonal, structured audio), and a 15 s CLI
end-to-end song (exit 0, 188 frames, 89.4 s of compute on a busy machine). 14.17 GB allocated on
MPS after load.

Deviations from the plan: no wrapper around `heartlib` (the dependency rule forbids it); tags are
derived from the prompt rather than a new typed request field; WAV only (the codec produces PCM,
no MP3 path needed).

Follow-ups (not blockers): an MLX runtime for Apple silicon; CUDA and CPU runs on the real weights;
measurements of lyric recall, language and tag adherence; a wider listening validation before the
record's status moves beyond `smoke-validated`.

## Guidance for the implementing agent

Keep the provider optional and explicit. The main risk is not whether HeartMuLa can generate music;
the main risk is making its heavy paired-codec runtime part of AbstractMusic's base install.
