# Completed: ACE-Step 1.5 native-layout checkpoint on a package-owned PyTorch runtime

## Metadata
- Created: 2026-12-24
- Status: Completed
- Completed: 2026-12-24
- Priority: P2

## Context

`ACE-Step/Ace-Step1.5` is the official native-layout repository of ACE-Step 1.5: the
guidance-distilled turbo diffusion transformer (`acestep-v15-turbo/`), the Oobleck VAE (`vae/`),
the Qwen3-Embedding-0.6B text encoder and tokenizer, and a 5 Hz language-model planner. The weights
are MIT (the text encoder Apache-2.0). Until this item, the registry listed the repository as
`incompatible-native-runtime-layout`: the `acestep` backend runs the Diffusers conversions of the
XL checkpoints through `AceStepPipeline`, which cannot load the native layout, and the upstream
inference stack (`acestep` package: transformers, diffusers, pytorch-wavelets, Gradio) is not a
dependency this package may take.

## Problem

The package rule is one capability per published model with a package-owned runtime on low-level
permissive libraries (torch, numpy, safetensors, tokenizers, huggingface_hub). ACE-Step 1.5 is the
most capable permissively licensed song model in the catalogue that was not runnable, and its
native checkpoint is a third the size of the Diffusers XL conversions.

## What was done

- `abstractmusic.runtimes.acestep15`: `contract` (files and sizes, the prompt and lyrics templates
  with metas, the 50 language codes, tempo, key and time-signature normalisers, limits of 256 prompt
  and 2048 lyric tokens, the shifted Euler schedule, the wavelet-correction constants, settings,
  the runtime protocol), `weights` (one repository, nine files resolved and verified in the Hugging
  Face cache; the planner folder is neither fetched nor required), `torch_modules` (Qwen3 encoder,
  lyric and timbre encoders, the diffusion transformer with alternating 128-frame sliding and full
  attention, cross-attention and adaLN; the Oobleck decoder with weight-norm folding and snake
  activations; Haar wavelet DCW), `torch_runtime` (CUDA, MPS, CPU; bfloat16 transformers on a GPU,
  float32 VAE; tiled VAE decoding, 256 frames with 32 of context; CPU-seeded noise; exact trimming;
  -1 dBFS peak normalisation; finite checks). `torch_common.fold_weight_norm` now returns float32
  and `torch_common.attention` passes an explicit causal mask on MPS (PyTorch's fused causal kernel
  is wrong in bfloat16 there; the MiniMax runtime already worked around it locally).
- `abstractmusic.backends.acestep15`: `AceStep15Backend`, `AceStep15BackendConfig`; refusals before
  any load (negative prompt, composition plan, minimum duration, guidance scale, non-WAV, sample
  rate, unknown extras, blank prompt, `lyrics="auto"`, lyrics with `instrumental`, over-long text
  counted with the model's tokenizer); caption plus `positive_styles`; metas from `bpm`,
  `keyscale`, `timesignature`; language header from `vocal_language`; metadata with the caption and
  lyrics as sent, timings, runtime details and licence; `ModelWeightsMissingError` with the size and
  the commands.
- Integration: registry record runnable (`default_for_backend`, full capability block, status
  `smoke-validated-mps-bf16`); `RUNNABLE_BACKEND_KINDS`; CLI (`--backend acestep15` and aliases,
  `--steps`, `--shift`, `--bpm`, `--keyscale`, `--timesignature`, `--vocal-language`, `--download`,
  `--print-plan` caption, the pre-generation length line now printed for every song engine);
  `acestep` and `diffusers` refuse the repository with a message naming `acestep15`; AbstractCore
  plugin (priority 25, `music_acestep15_*` keys, declared download of exactly the nine files);
  `acestep15` extra; capability matrix; docs (`docs/acestep15.md` and every page that enumerates
  engines), skill, llms files, changelog.
- Tests: `tests/test_acestep15_backend.py` (52) and `tests/test_acestep15_torch_runtime.py` (19 on a
  miniature model through the real code: parameter plans against the published configs, band masks,
  Haar and DCW, schedules, templates and normalisers, VAE hop and tiling, DiT shapes and time
  constants, dtype policy, the MPS causal-attention regression, seeded and exact generation,
  guards), plus the enumerating suites updated.

## Validation on the real weights

Numerical oracles against the reference in float32 on the CPU (256 latent frames): Qwen3 text
encoder exact against Transformers' `Qwen3Model`; VAE decoder 9.0e-6 against the Diffusers decoder;
condition encoder 9.5e-7 and one velocity 1.3e-5 against the checkpoint's own modeling code; the
full 8-step sampler 4.9e-5 without DCW and 1.4e-3 (mean 1e-5) with it; one DCW step 7e-7 against
upstream `dcw_double`; tiled VAE decode identical to a whole decode. Parameter plans against the
real headers: condition 139, DiT 476, VAE 145, Qwen3 310 tensors, no mismatch.

Apple M5 Max, torch 2.12, MPS, bfloat16 transformers, float32 VAE, 8 steps, shift 3, DCW, each
request in a fresh process with warm Metal shaders: 30 s in 2.1 s (0.2 encode, 0.9 diffusion, 1.0
VAE), 120 s in 11.5 s (4.8, 6.5), 600 s in 74.2 s (44.9, 29.1); 5.51 GB allocated after the load
and unchanged after each request; the first run of a fresh install took 8.4 s for 30 s (shader
compilation). MPS bfloat16 latents match CPU bfloat16 to cosine 0.998 and CPU float32 to 0.987.
Clip metrics: harmonic ratio 0.58 to 0.64, voiced frames 99 to 100%, no clipping, no broadband
repetition. Not listened to.

## Deviations from the upstream pipeline

Text to music only: no reference audio, no repainting or extension, no 5 Hz language-model
planner (captions and lyrics come from the request or the package's text planner). The timbre
branch is fed the reference's silence latent, as the upstream text-to-music path does without
reference audio. `yue` is accepted by the contract but not listed in the capability record's
language values (the schema takes ISO 639-1 codes).

## Follow-ups (not blockers)

- CUDA run on the real weights; CPU timings on longer clips.
- Listening validation and measurements of lyric recall, language, tempo and key adherence before
  the record's status moves beyond `smoke-validated`.
- Audio-to-audio modes (repaint, extend, cover) of the same checkpoint, which need the VAE encoder
  and a reference-audio request field.
- An MLX runtime for Apple silicon.

## Dependencies and related tasks

- `docs/backlog/completed/030_acestep_diffusers_xl_provider.md`
- `docs/backlog/completed/055_heartmula_optional_provider.md`
- `docs/backlog/deprecated/035_acestep_v15_backend_compatibility_hardening.md`
- Sources: `https://huggingface.co/ACE-Step/Ace-Step1.5`, `https://github.com/ace-step/ACE-Step-1.5`
