# Completed: MOSS-SoundEffect v2.0 sound-effect backend on a package-owned PyTorch runtime

## Metadata
- Created: 2026-12-26
- Status: Completed
- Completed: 2026-12-26
- Priority: P2

## Context

Until this item the package's sound-effect models were the two Stability AI checkpoints (Stable
Audio 3 Small SFX and Stable Audio Open Small): gated weights under the Stability AI Community
License, no negative prompt on the SFX checkpoint. `OpenMOSS-Team/MOSS-SoundEffect-v2.0` (OpenMOSS,
Apache-2.0) is a text-to-sound-effect model of the MOSS-TTS family: a 1.3B flow-matching diffusion
transformer (diffusers-style `WanAudioModel` weights), a Qwen3-1.7B text encoder and a DAC-VAE
decoder, 48 kHz mono, up to 30 s, English and Chinese prompts. Upstream ships it as a pipeline over
`diffusers`, `transformers`, `audiotools` and its own `diffsynth` code, none of which this package
may take as a dependency.

## Problem

The package rule is one capability per published model with a package-owned runtime on low-level
permissive libraries (torch, numpy, safetensors, tokenizers, huggingface_hub), exposed through the
same abstractions (registry record, `MusicManager`, CLI, REPL, web UI, AbstractCore plugin) as the
song models. The strongest permissively licensed sound-effect model was not runnable here.

## What was done

- `abstractmusic.runtimes.torch_qwen3`: the Qwen3 decoder lifted out of `acestep15.torch_modules`
  (which re-exports it) so the two runtimes share one implementation. `torch_common.MappingReader`
  reads a parameter plan from an in-memory state dict (the VAE checkpoint is a torch archive, not
  safetensors).
- `abstractmusic.runtimes.moss_soundeffect`: `contract` (the eleven files and their 11,225,706,220
  bytes, the audio and latent constants, the prompt cleaning and the ` duration: <s>s` tag, the
  512-token limit, the tokenizer fingerprint, the shifted Euler schedule, settings and the runtime
  protocol), `weights` (one repository resolved and verified in the Hugging Face cache; the
  tokenizer's redundant vocabulary files and the README are neither fetched nor required),
  `torch_modules` (the diffusion transformer: 1x1 patch embedding, text and time MLPs, 30 blocks
  with self-attention under interleaved rotary embeddings, cross-attention over the 512-position
  text context, adaptive layer norms from a per-block modulation table, GELU-tanh feed-forward,
  float32 residual stream; the DAC decoder with weight-norm folding and snake activations) and
  `torch_runtime` (CUDA, MPS, CPU; bfloat16 transformers on a GPU with the timestep MLPs, modulation
  tables and layer norms in float32, float32 VAE; the empty negative prompt as 512 zero vectors
  without a forward pass; conditional and unconditional velocity in one batch; CPU-seeded noise;
  the 30 s latent always rendered and the clip cut to the tenth of a second; finite checks). The VAE
  checkpoint is unpickled with `weights_only=True` after its pickle was disassembled and found to
  hold only tensor-rebuild globals.
- `abstractmusic.backends.moss_soundeffect`: `MossSoundEffectBackend`, `MossSoundEffectBackendConfig`;
  refusals before any load (lyrics, composition plan, vocal language, minimum duration, non-WAV,
  sample rate, unknown extras and typed fields without a channel, blank prompt, over-long text
  counted with the model's tokenizer, out-of-range steps, guidance, shift, seed and duration);
  description plus `positive_styles`; negative prompt and guidance scale; metadata with the prompt
  as sent, timings, runtime details and licence; `ModelWeightsMissingError` with the size and the
  commands.
- Integration: registry record `OpenMOSS-Team/MOSS-SoundEffect-v2.0` (`default_for_backend`, full
  capability block with the measured runtime figures, status `smoke-validated-mps-bf16`); engine
  table row (`moss-soundeffect`, aliases `moss`, `sfx`, ...; options `device`, `dtype`, `download`,
  `revision`, `runtime`, `shift`; settings `steps`, `guidance_scale`; extras `positive_styles`,
  `shift`); CLI help; AbstractCore plugin (capability class, priority 12, `music_moss_*` keys,
  declared download of exactly the eleven files, `text_to_audio` operation schema);
  `moss-soundeffect` extra; capability matrix; docs (`docs/moss-soundeffect.md` and every page that
  enumerates engines), skill, llms files, changelog.
- Tests: `tests/test_moss_soundeffect_backend.py` (57) and
  `tests/test_moss_soundeffect_torch_runtime.py` (16 on a miniature model through the real code:
  parameter plans against the published configs, the schedule against the reference scheduler,
  prompt cleaning and the duration tag, the tokenizer fingerprint, DiT shapes and rotary tables, VAE
  hop, dtype policy, the VAE checkpoint reader, seeded and exact generation with and without
  guidance and a negative prompt, the 30 s render cut to the request, guards, contract checks at
  load), plugin tests (host settings, block decisions, operation schema), plus the enumerating
  suites updated.

## Validation on the real weights

Numerical oracles against the reference (`MOSS-TTS/moss_soundeffect_v2`, read-only clone) in
float32 on the CPU: Qwen3 text encoder 5.9e-5 (relative 8.9e-7) against Transformers'
`Qwen3ForCausalLM` hidden states; one DiT velocity 3.4e-4 (relative 9.5e-7, cosine 1.0) against the
checkpoint's own `WanAudioModel`; VAE decoder 1.05e-6 against the reference `DAC` decoder; stage by
stage against the reference pipeline (token ids equal, positive and negative hidden states 5.9e-5
and all-zero, embedded context 2.1e-5, noise identical, one velocity on 1500 frames 1.4e-5, sigmas
equal, one scheduler step 2.4e-6, batched conditional and unconditional velocities 1.4e-5 and 7.6e-6);
a 2-step end-to-end clip against `WanAudioPipeline` 5.9e-7 (cosine 1.0) sample for sample.
Parameter plans against the real headers: DiT 825 tensors all read, text encoder 310 (only
`lm_head.weight` unused), VAE decoder, `post_quant_conv` and nothing of the encoder, no mismatch.

Apple M5 Max, torch 2.12, MPS, bfloat16 transformers, float32 VAE, guidance 4, shift 5, through the
backend, with cool-downs: load 1.4 s; a 10 s clip at 100 steps 66.2 s then 64.2 s (text encoding
1.0 then 0.06 s, diffusion 64.1 then 63.2 s, VAE 1.1 then 1.0 s); a 30 s clip 63.3 s; a 3 s clip at
50 steps with a negative prompt 31.9 s; an 8 s Chinese prompt 62.6 s. 6.61 GB allocated after the
load and unchanged after each request; Metal driver peak 12.4 GB; 0.0 GB allocated after unload.
The same seed twice gave identical bytes. Clip statistics: the dog and the thunder fill their
length, the glass crash is a transient followed by quiet (43% near-silent frames), the rain is soft
(peak 0.11); the loud clips reach the decoder's full scale (0.997 to 0.999). Not listened to;
adherence to the description not measured.

## Deviations from the upstream pipeline

- No batching of several prompts in one call; one request is one clip.
- The empty negative prompt is not run through the text encoder (the reference encodes 512 pad
  tokens and zeroes every position; the result is the same all-zero tensor).
- The output is written as decoded (the reference does not normalise either); 16-bit WAV.
- Prompt cleaning covers the reference's `ftfy` cases for well-formed text (entities, quotes,
  full-width forms, control characters, whitespace); mojibake repair is not reproduced.

## Follow-ups

- CUDA has not been run; the code path is the same as MPS with bfloat16.
- A listening pass and a measured adherence protocol (description followed, negative prompt
  honoured) would raise the status above `smoke-validated-mps-bf16`.
- AbstractCore: pin floor `abstractmusic>=0.7.0`, the `output.sound` recommendation and a catalog
  row (tracked in AbstractCore's own backlog).
