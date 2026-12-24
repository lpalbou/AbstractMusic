# ACE-Step 1.5

`acestep15` is AbstractMusic's local backend for
[ACE-Step/Ace-Step1.5](https://huggingface.co/ACE-Step/Ace-Step1.5), the native-layout repository of
ACE-Step 1.5 with its guidance-distilled turbo diffusion transformer, its Oobleck VAE and the
Qwen3-Embedding-0.6B text encoder: you give it a caption and lyrics, and it returns a song with sung
vocals, or an instrumental piece, from 10 s to 10 minutes long, as 48 kHz stereo WAV. The weights
are published under the MIT licence (the text encoder under Apache-2.0), so the output can be used
without the conditions that apply to MiniMax-Music3. It runs the published Hugging Face weights
in-process with AbstractMusic's own PyTorch runtime on NVIDIA CUDA, Apple MPS or the CPU, and it
is the fastest local song model in this package: a 30 s song takes about two seconds of compute
on an Apple M5 Max once the GPU shaders are warm.

This page is the complete guide to the backend. For the package as a whole, start with
[Getting started](getting-started.md); the backend's place in the package is shown in
[Architecture](architecture.md), its Python surface in [API](api.md), its registry entry in
[Models](models.md), and its failure modes in [Troubleshooting](troubleshooting.md#ace-step-15).
The `acestep` backend is a different thing: it runs the Diffusers conversions of the ACE-Step 1.5 XL
checkpoints (`ACE-Step/acestep-v15-xl-turbo-diffusers` and its siblings) through `AceStepPipeline`.

## At a glance

| | |
| --- | --- |
| CLI backend | `--backend acestep15` (aliases `ace15`, `ace-15`, `acestep-1.5`, `acestep1.5`, `ace-step-1.5`, `ace-step-15`) |
| Backend id | `abstractmusic:acestep15` |
| Python | `AceStep15Backend`, `AceStep15BackendConfig` (`abstractmusic.backends`) |
| Model | `ACE-Step/Ace-Step1.5` (the turbo transformer, the VAE and the text encoder inside it); the only model this backend runs |
| Inputs | a caption (`prompt`), optional lyrics with section tags, optional tempo, key, time signature and vocal language |
| Output | WAV, 48 kHz, stereo, 16-bit, peak-normalised to -1 dBFS |
| Length | exactly the requested duration, 10 to 600 s |
| Extra | `abstractmusic[acestep15]` (PyTorch) |
| Weights | 6.33 GB in one repository (nine files), downloaded only when you ask for it |
| Licence | MIT (model, VAE); Apache-2.0 (Qwen3-Embedding-0.6B) |

## How it works

The caption, the metas (tempo, time signature, key and duration, or `N/A`) and the lyrics are written
into two prompt strings in the format the model was trained on and tokenized with the Qwen2 BPE
tokenizer shipped in the repository. The caption runs through Qwen3-Embedding-0.6B (28 causal
layers); the lyrics are looked up in the same embedding table and run through an 8-layer
bidirectional lyric encoder; one constant timbre token (the timbre encoder applied to 750 frames of
the silence latent the repository ships, since there is no reference audio) sits between them. The
diffusion transformer (24 layers, width 2048, alternating 128-frame sliding and full attention)
predicts a flow-matching velocity for 25 Hz latents of 64 channels. The turbo checkpoint is
guidance-distilled: 8 Euler steps on a shifted schedule, no classifier-free guidance, with the
wavelet-domain differential correction (DCW) the reference applies after each step. The Oobleck VAE
decoder turns the latents into 48 kHz stereo audio (1920 samples per latent frame), in tiles of 256
frames with 32 frames of context on each side, and the clip is peak-normalised to -1 dBFS as the
reference does.

AbstractMusic runs these weights with its own code in `abstractmusic.runtimes.acestep15`: a
runtime-neutral contract (prompt templates, limits, the sampling schedule), the PyTorch modules,
a PyTorch runtime and a weights resolver. It does not use `diffusers`, `transformers`, the upstream
`acestep` package or any upstream inference code; the runtime reads the published safetensors
directly. Every network was checked against the reference in float32: the text encoder matches
Transformers' `Qwen3Model` exactly, the VAE decoder matches the Diffusers decoder to 9e-6, the
condition encoder and one velocity match the checkpoint's own modeling code to 1e-6 and 1.3e-5, and
the full 8-step sampler matches the reference's latents to 5e-5 without the correction and 1.4e-3
with it. The parameter plans are checked against the checkpoint headers (every tensor the runtime
reads exists with the expected shape), and the unit tests exercise the full generate path on a
miniature model with the same code.

## Install

```bash
pip install "abstractmusic[acestep15]"
```

The extra installs `numpy` (1.26 or later), `torch` (2.3 or later), `safetensors`, `tokenizers` and
`huggingface_hub`: the same five packages as the `minimax-music3` and `heartmula` extras, so a
machine that runs either of those with PyTorch runs ACE-Step 1.5 too. There is no MLX runtime; on
Apple silicon the PyTorch runtime uses the GPU through MPS.

## Which model runs

There is one model. `--model-id` (Python `model_id`, plugin `music_model_id`) accepts
`ACE-Step/Ace-Step1.5` (Hugging Face redirects it to `ACE-Music/Ace-Step1.5`, which is accepted
too) or a local directory laid out like that repository; any other value is refused before anything
loads, with an error naming the model this backend runs. The Diffusers conversions
`ACE-Step/acestep-v15-xl-*-diffusers` belong to the `acestep` backend, and the
`acestep-v15-base` and `acestep-v15-sft` repositories (non-distilled checkpoints that need
classifier-free guidance) run on neither. `revision` pins the repository revision.

## Download the weights

The weights are never downloaded unasked. The first run with `--download` (REPL: `/download on`;
Python: `AceStep15BackendConfig(local_files_only=False)`) fetches nine files of the repository
into the Hugging Face cache:

| Folder | Files | Size |
| --- | --- | --- |
| `acestep-v15-turbo/` | `config.json`, `model.safetensors`, `silence_latent.pt` | 4.79 GB |
| `vae/` | `config.json`, `diffusion_pytorch_model.safetensors` | 0.34 GB |
| `Qwen3-Embedding-0.6B/` | `config.json`, `model.safetensors`, `tokenizer.json` | 1.20 GB |
| root | `config.json` | 2 kB |

The repository's 5 Hz language model (`acestep-5Hz-lm-1.7B/`, 3.7 GB), which the upstream project
uses to write captions and lyrics, is not read and not fetched. Without `--download`, a missing or
incomplete snapshot is an error (`ModelWeightsMissingError`) that names the missing files, the
size and the commands that fetch them; an interrupted download resumes with the same command.

## First song

A complete vocal example. The caption is a short description of the music (genre, mood, instruments,
voice); the lyrics carry the words, one section tag per line:

```bash
abstractmusic --backend acestep15 t2m \
  "upbeat pop rock, female vocals, electric guitar, driving drums, catchy chorus" \
  --lyrics "[Verse]
We ride the night on open roads
The city hums a song we know
[Chorus]
Hold on tight, we're never slowing down" \
  --duration 30 \
  --seed 42 \
  --download \
  --out song.wav
```

Before generating, the CLI states the length (`Generating 30 s with acestep15 (--duration).`);
with `--print-plan` it also prints the exact caption and lyrics the model receives
(`Caption sent to the model:` and `Lyrics sent to the model:`). With `--verbose` it reports
progress for the `encode`, `diffusion` and `vae` stages. The run line at the end reads:

```text
run: backend=abstractmusic:acestep15 model=ACE-Step/Ace-Step1.5 runtime=torch device=mps dtype=bfloat16 (vae=float32) audio=30.00s@48000Hz/2ch wall=... seed=42 timings[encode=..., diffusion=..., vae=..., total=...]
```

The same in Python:

```python
from abstractmusic import MusicManager
from abstractmusic.backends import AceStep15Backend, AceStep15BackendConfig

backend = AceStep15Backend(config=AceStep15BackendConfig(local_files_only=False))
music = MusicManager(backend=backend)
asset = music.generate_audio(
    "upbeat pop rock, female vocals, electric guitar, driving drums, catchy chorus",
    lyrics="[Verse]\nWe ride the night on open roads\nThe city hums a song we know\n"
    "[Chorus]\nHold on tight, we're never slowing down",
    duration_s=30,
    seed=42,
)
open("song.wav", "wb").write(asset.data)
print(asset.metadata["duration_s"], asset.metadata["caption"], asset.metadata["seed"])
```

## Caption and lyrics

The caption is sent as written (blank runs collapsed to one space), inside the model's prompt
template together with the metas. Words from `--style` (Python `positive_styles`, REPL `/style`)
are appended after a comma, without duplicates; the caption that was sent is in the metadata
(`caption`, `caption_additions`), and the CLI prints it with `--print-plan`. The deterministic text
planner treats this backend like the other song backends: without `--enhance-prompt` it changes
nothing but requested lyrics (`--auto-lyrics`), and for 45 s or more it adds a compact section map
unless you pass `--no-structure-prompt`.

`--bpm` (30 to 300), `--keyscale` (a note, an optional accidental and `major` or `minor`: `F# minor`,
`Eb major`, `Am`, `CM`) and `--timesignature` (2, 3, 4 or 6) are written into the metas of the
prompt, where the model reads them; left out, each is `N/A`. Whether the model follows them has not
been measured.

Lyrics are sent as written, with their line breaks (CRLF normalised), under a `# Languages` header
that carries the vocal language code: `--vocal-language` (Python `vocal_language`, config
`vocal_language`) takes a two-letter ISO 639-1 code or an English name from the model's list of 50
(`fr`, `french`, `ja`, `cantonese` for `yue`); the default is `en`. Section tags such as
`[Verse]`, `[Chorus]`, `[Bridge]`, `[Intro]` and `[Outro]` on their own lines structure the song.
Lyrics are never generated by the backend: `lyrics="auto"` goes to the text planner (CLI
`--lyrics auto` with a planner backend), and sent directly to the backend it is refused.

The caption's prompt may hold 256 tokens and the lyrics 2048, after the templates are applied; both
are counted with the model's tokenizer before any weights load, and a longer text is refused with
the counts (`text_tokens` in the metadata records them).

## Instrumental pieces

`--instrumental` (Python `instrumental=True`) sends the lyrics marker `[Instrumental]` instead of
words; a caption that describes an instrumental helps (`instrumental`, `no vocals`, instrument
names). A request without lyrics is an instrumental too. Lyrics given together with `--instrumental`
are refused rather than dropped. The metadata records `instrumental: true` and
`lyrics_sent: "[Instrumental]"`.

## Duration

The result is exactly as long as the request says, from 10 s to 600 s: the runtime renders the
latent frames that cover the duration (25 per second, rounded up) and trims the audio to the exact
sample count. Without a duration the backend's default (`duration_s`, 30 s) applies. A duration
under 10 s or over 600 s is refused, as is a minimum duration (`min_duration_s`): this model has
one length. The duration is also written into the prompt's metas, so a longer request with the same
seed is a different song, not a longer version of the same one.

## Seeds and variation

`--seed N` (0 to 4294967295) makes a run repeatable on the same runtime, device and precision;
without a seed, one is drawn and reported (`seed`, `seed_was_random: true`). The noise comes from a
CPU generator seeded by the request, so the same seed gives the same latents on a given device and
dtype; across devices and dtypes the latents are close (cosine similarity 0.99 between bfloat16 and
float32 on one 10 s clip, 0.998 between MPS and CPU in bfloat16) but not identical. Because the
duration enters the prompt, audition seeds at the length you intend to render.

## Settings

| Setting | CLI | Python / extra | Default | Meaning |
| --- | --- | --- | --- | --- |
| Steps | `--steps` | `num_inference_steps` (request), `steps` (config) | 8 | Euler steps on the shifted schedule, 1 to 20 |
| Shift | `--shift` | `shift` (extra or config) | 3 | Timestep shift, 1, 2 or 3; 3 is the reference's turbo setting |
| DCW | | `dcw` (extra or config) | on | Wavelet-domain differential correction after each step, as the reference applies it |
| Tempo | `--bpm` | `bpm` (extra) | `N/A` | 30 to 300, written into the metas |
| Key | `--keyscale` | `keyscale` (extra) | `N/A` | For example `F# minor`, written into the metas |
| Time signature | `--timesignature` | `timesignature` (extra) | `N/A` | 2, 3, 4 or 6, written into the metas |
| Vocal language | `--vocal-language` | `vocal_language` (request or config) | `en` | The `# Languages` header of the lyrics |

There is no guidance scale: the turbo checkpoint is guidance-distilled, and a `guidance_scale`
other than 1.0 is refused (the capability record says so, and the CLI refuses `--guidance-scale`
through it). The request-level names (`num_inference_steps`, `seed`, `duration_s` or `seconds`,
`instrumental`, `positive_styles`, `vocal_language`) and the extra keys above (`shift`, `dcw`,
`bpm`, `keyscale`, `timesignature`) are the only keywords the backend reads; any other `extra` key
is refused by name.

## Runtimes and devices

The runtime is PyTorch (`--runtime torch`, or `auto`; `mlx` is refused as an unknown runtime for
this model, there is no MLX runtime). `--device` is `auto`, `cuda`, `cuda:N`, `mps` or `cpu`;
`auto` picks CUDA, then MPS, then CPU. What has been run:

| Device | Status |
| --- | --- |
| Apple MPS (M5 Max, 128 GB) | 30 s, 120 s and 600 s songs generated in bfloat16; the measurements below |
| CPU | float32 and bfloat16 on 10 s clips, as the numerical reference (the latents match MPS to cosine 0.998); not timed on longer clips |
| NVIDIA CUDA | not run; the code path is the same as MPS with bfloat16 |

A failure on the requested device is an error, never a silent move to another device.

## Precision

`--dtype auto` loads the three transformers (text encoder, condition encoder, diffusion
transformer) in bfloat16 on a GPU and in float32 on the CPU; the VAE decoder always runs in
float32 (its weight-norm folding and snake activations are precision-sensitive). An explicit
`bfloat16` or `float32` is used as named for the transformers (bfloat16 on the CPU is slow); a GPU
that cannot compute in bfloat16 gets float32 and the metadata records the promotion in
`dtype_promotions`. `float16` is refused: the transformer overflows. The metadata `dtype` reads
`bfloat16 (vae=float32)` or `float32`.

On Apple MPS, PyTorch's fused causal attention kernel is wrong in bfloat16 (torch 2.12); the shared
runtime code passes an explicit causal mask there instead, which is why the text encoder matches the
CPU result. The networks stay resident after the first song, so the second song skips the load;
`unload()` in Python releases them.

## Measured performance

Apple M5 Max (128 GB), PyTorch 2.12 on MPS, bfloat16 transformers, float32 VAE, 8 steps, shift 3,
DCW on, resident after a 1.2 to 6.6 s load from a warm disk cache, Metal shaders already cached
(the first run of a fresh install compiles them: a 30 s request then took 8.4 s), each request in
a fresh process with a cool-down between them:

| Request | Conditioning | Diffusion (8 steps) | VAE decode | Total compute | Compute per second of audio |
| --- | --- | --- | --- | --- | --- |
| 30 s (750 frames) | 0.2 s | 0.9 s | 1.0 s (3 tiles) | 2.1 s | 0.07 s |
| 120 s (3000 frames) | 0.2 s | 4.8 s | 6.5 s (12 tiles) | 11.5 s | 0.10 s |
| 600 s (15000 frames) | 0.2 s | 44.9 s | 29.1 s (59 tiles) | 74.2 s | 0.12 s |

Memory after the load: 5.5 GB allocated on MPS (text encoder 1.2 GB, condition encoder 0.8 GB,
diffusion transformer 3.2 GB in bfloat16, VAE 0.3 GB in float32), unchanged by the requests; the
VAE tiles bound the activation peak. The diffusion stage grows a little faster than the duration
(the full-attention layers are quadratic in the frame count) and the VAE decode is proportional to
it. This Mac throttles under sustained GPU load, so long songs run slower per second than short
ones. The clips' signal metrics read as tonal, structured music (harmonic ratio 0.58 to 0.64,
voiced frames 99 to 100%, no clipping, no broadband repetition); they were not listened to, and
lyric recall, language, tempo and key adherence have not been measured.

## Output and metadata

`generate_audio` returns a `GeneratedAsset` with WAV bytes and metadata, including: `model`,
`runtime`, `device`, `dtype`, `seed`, `seed_was_random`, `settings` (the validated settings as
sent), `num_inference_steps`, `guidance_scale` (always 1.0), `shift`, `dcw`,
`requested_duration_s`, `duration_s`, `frames`, `timings` (seconds for `encode`, `diffusion`, `vae`,
`total`), `sampling_rate` (48000), `channels` (2), `lyrics` (whether words were sung),
`instrumental`, `vocal_language`, `caption` (as sent), `caption_additions` (words appended from
`--style`), `lyrics_sent`, `bpm`, `keyscale` and `timesignature` when given, `text_tokens`
(`caption_tokens`, `lyric_tokens`), `license` (`MIT`) and `license_url`. `runtime_info` describes
the loaded runtime (dtypes, load seconds, parameter sizes, device memory, VAE tiling) and
`runtime_details` the run (the prompt and lyrics as sent, the context token count, the timesteps,
the VAE tiles, `peak_before_normalization` and `normalization_gain`). The clip is always scaled to
-1 dBFS and a note says by how much; `warnings` holds `duration_differs_from_request` if the
runtime returned a different length (it does not in normal operation).

On the CLI, `--metadata-out PATH` writes the run's metadata as strict JSON, and
`--metadata-out auto` writes it next to the audio. A run that produces non-finite values at any
stage raises an error and writes no audio; the message suggests `--dtype float32` or another
device. Exit statuses are in [API: CLI Output](api.md#cli-output).

## Limits

- One model; a `--model-id` naming anything else is refused.
- WAV at 48 kHz stereo only: a `format` other than `wav` or a `sample_rate` other than 48000 is
  refused.
- Text to music only: no reference audio, no audio-to-audio, no repainting or extension, no
  negative prompt, no negative styles, no minimum duration, no guidance scale (the model is
  guidance-distilled), no voice selection beyond what the caption describes. The upstream 5 Hz
  language-model planner is not used.
- A composition plan is rendered into the lyrics (sections as `[Name]` lines), the caption (its
  styles) and the length (the sections' total); see `docs/api.md`.
- 10 to 600 s per song; 256 caption tokens and 2048 lyric tokens.
- The runtime refuses a second concurrent call on the same instance; the backend serializes loads,
  unloads and generations with one lock per process across its instances.
- Lyric recall, language, tempo and key adherence have not been measured; the record's status is
  `smoke-validated-mps-bf16`.

## AbstractCore

The AbstractCore plugin runs this backend as `abstractmusic:acestep15` (short name `acestep15`,
priority 25: below the Diffusers ACE-Step backend, above MiniMax-Music3 and HeartMuLa). Its settings
are host config keys: `music_device`, `music_torch_dtype`, `music_runtime`, `music_duration_s`,
`music_num_inference_steps`, `music_revision`, `music_shift`, `music_dcw` and
`music_vocal_language`; the same names with the `music_acestep15_` prefix apply to this backend only
and win. `music_guidance_scale` does not apply: the model has none. The plugin never downloads the
weights: `provider_details(...)` reports `no-local-weights` with the missing files until the nine
files are in the cache. Fetch them once with the CLI (`--download`) or with
`abstractcore models download acestep15 ACE-Step/Ace-Step1.5` (AbstractCore 2.43.0 or later), whose
declaration lists exactly those files (`allow_patterns`) and the 6.33 GB. See
[API](api.md#abstractcore-plugin).

## Licence

The ACE-Step 1.5 weights are published under the
[MIT licence](https://raw.githubusercontent.com/ace-step/ACE-Step-1.5/main/LICENSE): use,
modification, distribution and commercial use are permitted, keeping the copyright and permission
notice. The bundled text encoder, Qwen3-Embedding-0.6B, is published by Alibaba under Apache-2.0
and its notice travels with the weights. The capability record states `commercial_use: allowed`.
AbstractMusic's runtime is its own implementation and ships no upstream code.

## Troubleshooting

See [Troubleshooting: ACE-Step 1.5](troubleshooting.md#ace-step-15) for the errors you can meet
and their fixes: incomplete weights, a missing runtime, a model of another backend, a refused
request, over-long text, a numerical error, and speed.
