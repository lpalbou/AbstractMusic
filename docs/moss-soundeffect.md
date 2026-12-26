# MOSS-SoundEffect

`moss-soundeffect` is AbstractMusic's local backend for
[OpenMOSS-Team/MOSS-SoundEffect-v2.0](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0),
the sound-effect model of the MOSS-TTS family: a 1.3B flow-matching diffusion transformer conditioned
by a Qwen3-1.7B text encoder, with a DAC-VAE decoder. You describe a sound in English or Chinese,
and it returns that sound as 48 kHz mono WAV, 0.1 to 30 s long. The weights are published under the
Apache-2.0 licence, so the output carries no licence conditions. It runs the published Hugging Face
weights in-process with AbstractMusic's own PyTorch runtime on NVIDIA CUDA, Apple MPS or the CPU.

This page is the complete guide to the backend. For the package as a whole, start with
[Getting started](getting-started.md); the backend's place in the package is shown in
[Architecture](architecture.md), its Python surface in [API](api.md), its registry entry in
[Models](models.md), and its failure modes in [Troubleshooting](troubleshooting.md#moss-soundeffect).
The other sound-effect models of the package are Stable Audio 3 Small SFX and Stable Audio Open
Small (gated weights under the Stability AI Community License); MOSS-SoundEffect is the one with a
permissive licence, a negative prompt and a guidance scale.

## At a glance

| | |
| --- | --- |
| CLI backend | `--backend moss-soundeffect` (aliases `moss`, `sfx`, `moss-sfx`, `moss-sound-effect`, `moss_soundeffect`) |
| Backend id | `abstractmusic:moss-soundeffect` |
| Python | `MossSoundEffectBackend`, `MossSoundEffectBackendConfig` (`abstractmusic.backends`) |
| Model | `OpenMOSS-Team/MOSS-SoundEffect-v2.0` (the transformer, the VAE and the text encoder inside it); the only model this backend runs |
| Task | `text_to_audio` (its only task; selected on its own when you do not name one) |
| Inputs | a description (`prompt`), an optional negative prompt, optional style words |
| Output | WAV, 48 kHz, mono, 16-bit, as the model renders it (no normalisation) |
| Length | exactly the requested duration, 0.1 to 30 s, to a tenth of a second |
| Extra | `abstractmusic[moss-soundeffect]` (PyTorch) |
| Weights | 11.23 GB in one repository (eleven files), downloaded only when you ask for it |
| Licence | Apache-2.0 |

## How it works

The description is cleaned the way the reference cleans it (HTML entities decoded, curly quotes
straightened, full-width forms narrowed, whitespace collapsed), the duration tag
` duration: <seconds>s` is appended, and the text is tokenized with the Qwen2 byte-level BPE
tokenizer shipped in the repository. The ids run through Qwen3-1.7B (28 causal layers, width 2048)
and its final hidden state, zero-padded to 512 positions, is the text context; the unconditional
context of classifier-free guidance is the context of the empty prompt (512 zero vectors) or of
the negative prompt when you give one. The diffusion transformer (30 layers, width 1536, self- and
cross-attention with adaptive layer norms) predicts a flow-matching velocity for the 50 Hz,
128-channel latent of a whole 30 s clip: 100 Euler steps by default on a shift-5 schedule, with
classifier-free guidance 4.0 between the conditional and the unconditional prediction. The DAC-VAE
decoder turns the latent into 48 kHz mono audio (960 samples per latent frame), and the clip is cut
to the requested length. Because the model was trained on fixed 30 s latents with the duration
written into the prompt, every request renders the whole 30 s and the duration tag tells the model
how long the sound itself should last; the compute per request does not depend on the length.

AbstractMusic runs these weights with its own code in `abstractmusic.runtimes.moss_soundeffect`: a
runtime-neutral contract (the prompt format, limits, the sampling schedule), the PyTorch modules,
a PyTorch runtime and a weights resolver. It does not use `diffusers`, `transformers`, `audiotools`,
the upstream `moss_soundeffect_v2` package or any upstream inference code; the runtime reads the
published safetensors and the VAE checkpoint (a plain tensor archive, unpickled with
`weights_only=True`) directly. Every network was checked against the reference in float32: the
text encoder matches Transformers' `Qwen3Model` to 6e-5, the diffusion transformer matches the
checkpoint's own modeling code to 3e-4 (relative 1e-6) on one velocity, the VAE decoder matches the
reference `DAC` decoder to 1e-6, and the whole pipeline (tokens, context, noise, velocity, scheduler
step, guidance) reproduces the reference `WanAudioPipeline` end to end: a 2-step float32 clip
matches sample for sample to 6e-7. The parameter plans are checked against the checkpoint headers
(every tensor the runtime reads exists with the expected shape, and every tensor of the transformer
is read).

## Install

```bash
pip install "abstractmusic[moss-soundeffect]"
```

The extra installs `numpy` (1.26 or later), `torch` (2.3 or later), `safetensors`, `tokenizers` and
`huggingface_hub`: the same five packages as the `acestep15`, `heartmula` and `minimax-music3`
extras, so a machine that runs any of those with PyTorch runs MOSS-SoundEffect too. There is no MLX
runtime; on Apple silicon the PyTorch runtime uses the GPU through MPS.

## Which model runs

There is one model. `--model-id` (Python `model_id`, plugin `music_model_id`) accepts
`OpenMOSS-Team/MOSS-SoundEffect-v2.0` or a local directory laid out like that repository; any other
value is refused before anything loads, with an error naming the model this backend runs.
`revision` pins the repository revision (the contract was read from `517659da`).

## Download the weights

The weights are never downloaded unasked. The first run with `--download` (REPL: `/download on`;
Python: `MossSoundEffectBackendConfig(local_files_only=False)`) fetches eleven files of the
repository into the Hugging Face cache:

| Folder | Files | Size |
| --- | --- | --- |
| `transformer/` | `config.json`, `diffusion_pytorch_model.safetensors` | 5.66 GB |
| `text_encoder/` | `config.json`, `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors`, `model.safetensors.index.json` | 4.06 GB |
| `vae/` | `config.json`, `vae_128d_48k.pth` | 1.49 GB |
| `tokenizer/` | `tokenizer.json` | 11 MB |
| root | `model_index.json`, `scheduler/scheduler_config.json` | 1 kB |

The README, the tokenizer's redundant `vocab.json` and `merges.txt` and the text encoder's
generation config are not read and not fetched. Without `--download`, a missing or incomplete
snapshot is an error (`ModelWeightsMissingError`) that names the missing files, the size and the
commands that fetch them; an interrupted download resumes with the same command.

## First clip

```bash
abstractmusic --backend moss-soundeffect t2m "A dog barking loudly in a park." \
  --duration 10 --seed 0 --download --out dog.wav
```

The task is `text_to_audio` (the model's only one), so `--task` is not needed and the CLI says
`task: text_to_audio (the model's only task; --task to name it)` on stderr; the prompt goes to the model as written (the music
text planner is skipped for sound effects). With `--verbose` the CLI reports progress for the
`encode`, `diffusion` (per step) and `vae` stages. The run line at the end reads:

```text
run: backend=abstractmusic:moss-soundeffect model=OpenMOSS-Team/MOSS-SoundEffect-v2.0 runtime=torch device=mps dtype=bfloat16 (vae=float32) audio=10.00s@48000Hz/1ch wall=... seed=0 timings[encode=..., diffusion=..., vae=..., total=...]
```

The same in Python:

```python
from abstractmusic import MusicManager
from abstractmusic.backends import MossSoundEffectBackend, MossSoundEffectBackendConfig

backend = MossSoundEffectBackend(config=MossSoundEffectBackendConfig(local_files_only=False))
music = MusicManager(backend=backend)
asset = music.generate_audio("A dog barking loudly in a park.", duration_s=10, seed=0)
open("dog.wav", "wb").write(asset.data)
print(asset.metadata["duration_s"], asset.metadata["prompt_sent"], asset.metadata["seed"])
```

## Writing the description

Describe the sound, its source and its setting in one or two plain sentences: what makes the
sound, how (loud, distant, close-miked, rhythmic), where (a park, a tin roof, a concrete floor), and
what happens over time when the clip has a shape (`thunder rumbling in the distance, then heavy rain
starting on a tin roof`). English and Chinese prompts both work (the model card lists both); the
reference's own example is `A dog barking loudly in a park.`. Words from `--style` (Python
`positive_styles`, REPL `/style`) are appended to the description after a comma, without
duplicates; the description that was sent is in the metadata (`description`,
`description_additions`), and the exact prompt the model read, duration tag included, is
`prompt_sent`. The description may hold 512 tokens including the tag; it is counted with the
model's tokenizer before any weights load, and a longer text is refused with the count
(`text_tokens` in the metadata records it).

## Negative prompt and guidance

`--negative NEGATIVE` (Python `negative_prompt`) names what the sound should not contain (`music,
speech`); it is encoded like the prompt and becomes the unconditional context of classifier-free
guidance, which pushes the result away from it. `--guidance-scale` (Python `guidance_scale`, 1 to
20, default 4.0) sets how strongly the conditional prediction is followed: 1 disables the
unconditional pass (and with it the negative prompt), halving the compute; higher values follow the
text more literally and can sound harsher. The negative prompt is cleaned like the prompt and may
hold 512 tokens.

## Duration

The result is exactly as long as the request says, from 0.1 to 30 s, to a tenth of a second: the
duration tag the model reads is written as `duration: 2.6s`, so a request of 2.56 s is rendered as
2.6 s and a note in the metadata says so. Without a duration the backend's default (`duration_s`,
10 s) applies. A duration over 30 s is refused, as is a minimum duration (`min_duration_s`): this
model has one length. The whole 30 s latent is rendered for every request, so a 3 s clip costs the
same compute as a 30 s one; the duration enters the prompt, so a longer request with the same seed
is a different sound, not a longer version of the same one.

## Seeds and variation

`--seed N` (0 to 4294967295) makes a run repeatable on the same runtime, device and precision:
two runs of one request on Apple MPS in bfloat16 gave identical bytes. Without a seed, one is drawn
and reported (`seed`, `seed_was_random: true`). The noise comes from a CPU generator seeded by the
request, so the same seed gives the same starting noise on any device; GPU kernels still differ
across devices and dtypes, so the clips are close but not identical there.

## Settings

| Setting | CLI | Python / extra | Default | Meaning |
| --- | --- | --- | --- | --- |
| Steps | `--steps` | `num_inference_steps` (request), `steps` (config) | 100 | Euler steps on the shifted schedule, 1 to 500; the reference's default |
| Guidance | `--guidance-scale` | `guidance_scale` (request or config) | 4.0 | Classifier-free guidance, 1 (none) to 20 |
| Negative prompt | `--negative` | `negative_prompt` (request) | empty | The unconditional context |
| Shift | `--shift` | `shift` (extra or config) | 5 | Timestep shift of the flow-matching schedule, 1 to 20; 5 is the reference's setting |
| Styles | `--style` | `positive_styles` (request) | none | Words appended to the description |

The request-level names (`num_inference_steps`, `guidance_scale`, `negative_prompt`, `seed`,
`duration_s` or `seconds`, `positive_styles`) and the extra key `shift` are the only keywords the
backend reads; any other `extra` key, and the typed fields it has no input for (`lyrics`,
`instrumental`, `vocal_language`, `bpm`, `keyscale`, `timesignature`, `negative_styles`, a
composition plan), are refused by name.

## Runtimes and devices

The runtime is PyTorch (`--runtime torch`, or `auto`; `mlx` is refused as an unknown runtime for
this model, there is no MLX runtime). `--device` is `auto`, `cuda`, `cuda:N`, `mps` or `cpu`;
`auto` picks CUDA, then MPS, then CPU. What has been run:

| Device | Status |
| --- | --- |
| Apple MPS (M5 Max, 128 GB) | 3 s, 8 s, 10 s and 30 s clips generated in bfloat16; the measurements below |
| CPU | float32 as the numerical reference (2-step clips compared with the reference pipeline); not timed at 100 steps |
| NVIDIA CUDA | not run; the code path is the same as MPS with bfloat16 |

A failure on the requested device is an error, never a silent move to another device.

## Precision

`--dtype auto` loads the text encoder and the diffusion transformer in bfloat16 on a GPU and in
float32 on the CPU; the timestep MLPs, the modulation tables and the layer norms stay float32, as
the reference evaluates them, and the VAE decoder always runs in float32. An explicit `bfloat16`
or `float32` is used as named for the transformers (bfloat16 on the CPU is slow); a GPU that cannot
compute in bfloat16 gets float32 and the metadata records the promotion in `dtype_promotions`.
`float16` is refused: the transformer overflows. The metadata `dtype` reads `bfloat16 (vae=float32)`
or `float32`. The networks stay resident after the first clip, so the next clip skips the load;
`unload()` in Python releases them.

## Measured performance

Apple M5 Max (128 GB), PyTorch 2.12 on MPS, bfloat16 transformers, float32 VAE, guidance 4.0,
shift 5, resident after a 1.4 s load from a warm disk cache, with a cool-down between the requests:

| Request | Steps | Text encoding | Diffusion | VAE decode | Total compute |
| --- | --- | --- | --- | --- | --- |
| 10 s, first request after the load | 100 | 1.0 s | 64.1 s | 1.1 s | 66.2 s |
| 10 s, same request again | 100 | 0.1 s | 63.2 s | 1.0 s | 64.2 s |
| 30 s | 100 | 0.5 s | 61.8 s | 1.0 s | 63.3 s |
| 3 s, with a negative prompt | 50 | 0.8 s | 30.1 s | 0.9 s | 31.9 s |
| 8 s, Chinese prompt | 100 | 0.1 s | 61.5 s | 1.0 s | 62.6 s |

One step (the conditional and the unconditional velocity in one batched pass over 1500 frames)
takes about 0.63 s, so the compute is about 2.1 s per second of the 30 s latent, whatever the
requested length: a 10 s clip at the default 100 steps takes about a minute. Fewer steps cut the
time in proportion (50 steps, 32 s); `--guidance-scale 1` halves the work of each step. The first
request after a load spends one more second in the text encoder (Metal shader compilation).

Memory after the load: 6.6 GB allocated on MPS (text encoder 3.4 GB and diffusion transformer 2.9 GB
in bfloat16, VAE decoder 0.3 GB in float32), unchanged by the requests; the Metal driver held 12.4 GB
at the peak of a request (the activations of the 1500-frame latent). Unloading returns the
allocation to zero.

The five clips of the table were inspected by their signal statistics, not listened to: the dog and
the thunder fill their length (no silent frames), the glass crash is a short transient followed by
quiet (43% of its frames near silence), the rain is soft (peak 0.11), and the spectra sit where the
sounds suggest (thunder centred near 600 Hz, glass near 9 kHz). The loud clips reach the decoder's
full scale (peak 0.997 to 0.999); the backend does not normalise or limit the output. How closely
the model follows a description has not been measured; the record's status is
`smoke-validated-mps-bf16`.

## Output and metadata

`generate_audio` returns a `GeneratedAsset` with WAV bytes and metadata, including: `model`,
`runtime`, `device`, `dtype`, `seed`, `seed_was_random`, `settings` (the validated settings as
sent), `num_inference_steps`, `guidance_scale`, `shift`, `requested_duration_s`, `duration_s`,
`rendered_duration_s` (always 30), `frames` (1500), `timings` (seconds for `encode`, `diffusion`,
`vae`, `total`), `sampling_rate` (48000), `channels` (1), `description` (as sent),
`description_additions` (words appended from `--style`), `prompt_sent` (with the duration tag),
`negative_prompt`, `text_tokens` (`prompt_tokens`, `negative_prompt_tokens`), `license`
(`Apache-2.0`) and `license_url`. `runtime_info` describes the loaded runtime (dtypes, load seconds,
parameter sizes, device memory) and `runtime_details` the run (the prompt as sent, the token
counts, the sigmas, the peak). `notes` says when the duration was rounded to a tenth of a second;
`warnings` holds `duration_differs_from_request` if the runtime returned a different length (it does
not in normal operation).

On the CLI, `--metadata-out PATH` writes the run's metadata as strict JSON, and
`--metadata-out auto` writes it next to the audio. A run that produces non-finite values at any
stage raises an error and writes no audio; the message suggests `--dtype float32` or another
device. Exit statuses are in [API: CLI Output](api.md#cli-output).

## Limits

- One model; a `--model-id` naming anything else is refused.
- WAV at 48 kHz mono only: a `format` other than `wav` or a `sample_rate` other than 48000 is
  refused.
- Sound effects only (`text_to_audio`): no music task, no lyrics, no vocals, no reference audio, no
  audio-to-audio, no composition plan, no tempo, key or time signature, no minimum duration. The
  upstream batch mode (several prompts in one call) is not exposed; one request is one clip.
- 0.1 to 30 s per clip, to a tenth of a second; 512 prompt tokens, 512 negative-prompt tokens.
- Every request renders the full 30 s latent: a short clip takes as long as a long one.
- The runtime refuses a second concurrent call on the same instance; the backend serializes loads,
  unloads and generations with one lock per process across its instances.
- Adherence to the description has not been measured; the record's status is
  `smoke-validated-mps-bf16`.

## AbstractCore

The AbstractCore plugin runs this backend as `abstractmusic:moss-soundeffect` (short name
`moss-soundeffect`, priority 12: below the song backends, above Stable Audio 3). Its settings are
host config keys: `music_device`, `music_torch_dtype`, `music_runtime`, `music_duration_s`,
`music_num_inference_steps`, `music_guidance_scale`, `music_revision` and `music_shift`; the same
names with the `music_moss_` prefix apply to this backend only and win. Its operation schema lists
`text_to_audio` only, with `prompt`, `negative_prompt`, `positive_styles`, `duration_s` or
`seconds`, `seed`, `num_inference_steps` and `guidance_scale`. The plugin never downloads the
weights: `provider_details(...)` reports `no-local-weights` with the missing files until the eleven
files are in the cache. Fetch them once with the CLI (`--download`) or with
`abstractcore models download moss-soundeffect OpenMOSS-Team/MOSS-SoundEffect-v2.0` (AbstractCore
2.43.0 or later), whose declaration lists exactly those files (`allow_patterns`) and the 11.23 GB.
See [API](api.md#abstractcore-plugin).

## Licence

The MOSS-SoundEffect v2.0 weights are published by OpenMOSS under the
[Apache-2.0 licence](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/blob/main/README.md):
use, modification, distribution and commercial use are permitted, keeping the licence notice and
stating changes. The bundled text encoder is a Qwen3-1.7B checkpoint (Apache-2.0) and its notice
travels with the weights. The capability record states `commercial_use: allowed`. AbstractMusic's
runtime is its own implementation and ships no upstream code.

## Troubleshooting

See [Troubleshooting: MOSS-SoundEffect](troubleshooting.md#moss-soundeffect) for the errors you can
meet and their fixes: incomplete weights, a missing runtime, a model of another backend, a refused
request, over-long text, a numerical error, and speed.
