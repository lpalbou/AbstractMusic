# HeartMuLa

`heartmula` is AbstractMusic's local backend for
[HeartMuLa/HeartMuLa-oss-3B-happy-new-year](https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B-happy-new-year)
with its paired codec [HeartMuLa/HeartCodec-oss-20260123](https://huggingface.co/HeartMuLa/HeartCodec-oss-20260123):
you give it a list of style tags and lyrics, and it returns a song with sung vocals, or an
instrumental piece, up to 8 minutes long, as 48 kHz stereo WAV. Both the model and the codec are
published under the Apache-2.0 licence, so the output can be used without the conditions that
apply to MiniMax-Music3. It runs the published Hugging Face weights in-process with AbstractMusic's
own PyTorch runtime on NVIDIA CUDA, Apple MPS or the CPU.

This page is the complete guide to the backend. For the package as a whole, start with
[Getting started](getting-started.md); the backend's place in the package is shown in
[Architecture](architecture.md), its Python surface in [API](api.md), its registry entry in
[Models](models.md), and its failure modes in [Troubleshooting](troubleshooting.md#heartmula).

## At a glance

| | |
| --- | --- |
| CLI backend | `--backend heartmula` (aliases `heart`, `heart-mula`, `heartmula-oss`) |
| Backend id | `abstractmusic:heartmula` |
| Python | `HeartMuLaBackend`, `HeartMuLaBackendConfig` (`abstractmusic.backends`) |
| Model | `HeartMuLa/HeartMuLa-oss-3B-happy-new-year` with `HeartMuLa/HeartCodec-oss-20260123` and the `HeartMuLa/HeartMuLaGen` tokenizer; the only model this backend runs |
| Inputs | style tags (`prompt`, comma-separated) and optional lyrics with section tags |
| Output | WAV, 48 kHz, stereo, 16-bit |
| Length | exactly the requested duration, up to 480 s per song (shorter only with `--allow-early-end`) |
| Extra | `abstractmusic[heartmula]` (PyTorch) |
| Weights | 22.4 GB over three repositories, downloaded only when you ask for it |
| Licence | Apache-2.0 (model, codec and tokenizer) |

## How it works

The model generates a song in two stages. A 3B language model with the shape of Llama 3.2 reads
the tags and the lyrics and samples one acoustic frame per 80 ms of audio (12.5 frames per
second): a first code from its output head, then seven residual codes from a small depth decoder,
with classifier-free guidance over the text. HeartCodec then turns the codes into audio: a residual
vector quantizer sums the eight codebooks, a flow-matching estimator (Euler, 10 steps by default,
guidance 1.25) refines 372-code windows into latents with a 52-code overlap and a linear crossfade,
and a convolutional decoder produces the 48 kHz stereo waveform (3840 samples per frame).

AbstractMusic runs these weights with its own code in `abstractmusic.runtimes.heartmula`: a
runtime-neutral contract (prompt format, sampling recipe, codec window plan), the PyTorch modules,
a PyTorch runtime and a weights resolver. It does not use `diffusers`, `transformers`, `heartlib`
or any upstream inference code; the runtime reads the published safetensors directly. The module
parameter plans are checked against the checkpoint headers (every tensor the runtime reads exists
with the expected shape), and the unit tests exercise the full generate path on a miniature model
with the same code.

## Install

```bash
pip install "abstractmusic[heartmula]"
```

The extra installs `numpy` (1.26 or later), `torch` (2.3 or later, for bfloat16 on MPS and NumPy
2 support), `safetensors`, `tokenizers` and `huggingface_hub`. The `minimax-music3` extra and the
platform profiles `local`, `apple`, `gpu`, `all-apple` and `all-gpu` install the same packages, so a
machine that runs MiniMax-Music3 with PyTorch runs HeartMuLa too. There is no MLX runtime for
HeartMuLa yet; on Apple silicon the PyTorch runtime uses the GPU through MPS.

## Which model runs

There is one model. `--model-id` (Python `model_id`, plugin `music_model_id`) accepts
`HeartMuLa/HeartMuLa-oss-3B-happy-new-year` or a local directory laid out like that repository;
any other value is refused before anything loads, with an error naming the model this backend
runs. The codec and the tokenizer are taken from their own repositories in the Hugging Face cache
(or from `codec_dir` and `tokenizer_dir` in Python); `revision` and `codec_revision` pin the model
and codec revisions.

## Download the weights

The weights are never downloaded unasked. The first run with `--download` (REPL: `/download on`;
Python: `HeartMuLaBackendConfig(local_files_only=False)`) fetches three repositories into the
Hugging Face cache:

| Repository | Files | Size |
| --- | --- | --- |
| `HeartMuLa/HeartMuLa-oss-3B-happy-new-year` | `config.json`, `generation_config.json`, the safetensors shards and their index | 15.8 GB |
| `HeartMuLa/HeartCodec-oss-20260123` | `config.json`, `model.safetensors` | 6.6 GB |
| `HeartMuLa/HeartMuLaGen` | `tokenizer.json` | 9 MB |

Without `--download`, a missing or incomplete component is an error (`ModelWeightsMissingError`)
that names the missing files, the total size and the commands that fetch them; an interrupted
download resumes with the same command. The model is published in float32 (15.8 GB on disk); the
runtime loads it in bfloat16 on a GPU, which is why it needs about half that in memory.

## First song

A complete vocal example. The description is a list of tags separated by commas (genre, mood,
instruments, voice); the lyrics carry the words, one section tag per line:

```bash
abstractmusic --backend heartmula t2m \
  "indie folk, acoustic guitar, warm male vocals, mellow" \
  --lyrics "[verse]
Morning light on the kitchen floor
Coffee steam and an open door
[chorus]
Stay a while, stay a while" \
  --duration 30 \
  --seed 11 \
  --download \
  --out song.wav
```

Before generating, the CLI states the length (`Generating 30 s with heartmula (--duration).`);
with `--print-plan` it also prints the exact tags and lyrics the model receives
(`Tags sent to the model: indie folk,acoustic guitar,warm male vocals,mellow`). With `--verbose` it
reports progress for the `ar` and `codec` stages. The run line at the end reads:

```text
run: backend=abstractmusic:heartmula model=HeartMuLa/HeartMuLa-oss-3B-happy-new-year runtime=torch device=mps dtype=bfloat16 (codec=float32) audio=30.00s@48000Hz/2ch wall=... seed=11 timings[ar=..., codec=..., total=...]
```

The same in Python:

```python
from abstractmusic import MusicManager
from abstractmusic.backends import HeartMuLaBackend, HeartMuLaBackendConfig

backend = HeartMuLaBackend(config=HeartMuLaBackendConfig(local_files_only=False))
music = MusicManager(backend=backend)
asset = music.generate_audio(
    "indie folk, acoustic guitar, warm male vocals, mellow",
    lyrics="[verse]\nMorning light on the kitchen floor\nCoffee steam and an open door\n"
    "[chorus]\nStay a while, stay a while",
    duration_s=30,
    seed=11,
)
open("song.wav", "wb").write(asset.data)
print(asset.metadata["duration_s"], asset.metadata["tags"], asset.metadata["seed"])
```

## Tags and lyrics

The model was trained on comma-separated tag lists such as `piano,happy,wedding,synthesizer,romantic`,
not on sentences. The backend turns the request prompt into that form: commas, semicolons and line
breaks separate tags, blanks around them are dropped, and the text is lower-cased. A prompt without
separators is sent as one tag; the model accepts it, but short tags describe the song better. The
tags that were sent are in the metadata (`tags`), and the CLI prints them with `--print-plan`.

Words from `--style` (Python `positive_styles`, REPL `/style`) are appended as tags after the
prompt's, without duplicates; `--vocal-language fr` appends the English name of the language
(`french`) as a tag. Whether the model follows a language tag has not been measured. Tempo, key and
time signature are not inputs of this model: `--bpm`, `--keyscale` and `--timesignature` are refused
by the capability check, so write them into the tags (`120 bpm`, `g major`) if you want to try.

Lyrics are sent lower-cased with their line breaks; section tags such as `[verse]`, `[chorus]`,
`[bridge]`, `[intro]` and `[outro]` on their own lines structure the song. Lyrics are never
generated by the backend: `lyrics="auto"` goes to the text planner (CLI `--lyrics auto` with a
planner backend), and sent directly to the backend it is refused.

The tags, one conditioning frame and the lyrics occupy prompt positions in the model's 8192-frame
window, and the generated frames occupy the rest (12.5 per second). The budget is checked before
any weights load: a request whose prompt and duration do not fit is refused with the counts. A
480 s song leaves room for about 2190 prompt tokens.

## Instrumental pieces

`--instrumental` (Python `instrumental=True`) sends the lyrics marker `[instrumental]` instead of
words; tags that describe an instrumental help (`instrumental`, `no vocals`, instrument names).
Lyrics given together with `--instrumental` are refused rather than dropped. The metadata records
`instrumental: true` and `lyrics_sent: "[instrumental]"`.

## Duration and endings

The result is exactly as long as the request says, from 0.08 s (one frame) to 480 s: the model is
prevented from ending the song before the requested length, and the audio is trimmed to the exact
sample count. Without a duration the backend's default (`duration_s`, 30 s) applies.

`--allow-early-end` (Python and extra `allow_early_end=True`, REPL `/early-end on`) lets the model
end the song itself whenever it wants, so the result can be shorter than requested. The metadata
then has `ended_by_end_token: true`, the warning code `song_ended_before_duration` and a note with
the actual length. A song the model ends immediately, before its first frame, is an error (no
audio); try another seed or more tags.

## Seeds and variation

`--seed N` makes a run repeatable on the same runtime, device and precision; without a seed, one is
drawn and reported (`seed`, `seed_was_random: true`). The sampling draws run on the CPU from a
seeded generator, so the same seed gives the same codes on a given device and dtype; across devices
the results differ. The same seed with a longer duration gives the same opening, so audition seeds
on short clips and render the best one at full length.

## Settings

| Setting | CLI | Python / extra | Default | Meaning |
| --- | --- | --- | --- | --- |
| Guidance | `--guidance-scale` | `guidance_scale` (request or config) | 1.5 | Classifier-free guidance over the text; `1.0` runs without guidance and about twice as fast |
| Codec steps | `--steps` | `num_inference_steps` (request), `codec_steps` (config, extra) | 10 | Euler steps of the codec's flow estimator |
| Codec guidance | | `codec_guidance_scale` | 1.25 | Guidance of the codec's flow estimator |
| Top-k | | `top_k` | 50 | Keep the k most likely codes before sampling |
| Temperature | | `temperature` | 1.0 | Divides the logits before sampling |
| Early end | `--allow-early-end` | `allow_early_end` | off | See [Duration and endings](#duration-and-endings) |

The request-level names (`guidance_scale`, `num_inference_steps`, `seed`, `duration_s` or
`seconds`, `instrumental`, `positive_styles`, `vocal_language`) and the extra keys above are the
only keywords the backend reads; any other `extra` key is refused by name.

## Runtimes and devices

The runtime is PyTorch (`--runtime torch`, or `auto`; `mlx` is refused as an unknown runtime for
this model, there is no MLX runtime yet). `--device` is `auto`, `cuda`, `cuda:N`, `mps` or `cpu`;
`auto` picks CUDA, then MPS, then CPU. What has been run:

| Device | Status |
| --- | --- |
| Apple MPS (M5 Max, 128 GB) | 8 s, 15 s, 30 s and 120 s songs generated (the 8 s and 15 s ones listened to); the measurements below |
| NVIDIA CUDA | not run; the code path is the same as MPS with bfloat16 |
| CPU | not run on the real weights (float32, about 22 GB of memory expected) |

A failure on the requested device is an error, never a silent move to another device.

## Memory modes and precision

`--dtype auto` loads the language model in bfloat16 on a GPU and in float32 on the CPU; the codec
always runs in float32 (its flow estimator and decoder are sensitive to precision). An explicit
`bfloat16` or `float32` is used as named for the language model (bfloat16 on the CPU is slow); a
GPU that cannot compute in bfloat16 gets float32 and the metadata records the promotion in
`dtype_promotions`. `float16` is refused: the backbone overflows. The metadata `dtype` reads
`bfloat16 (codec=float32)` or `float32`.

`--memory-mode resident` (the default; the CLI's `auto` means resident) keeps both networks
loaded: 14.2 GB on MPS in bfloat16 (model 7.9 GB, codec 6.3 GB), so the second song skips the load.
`--memory-mode staged` keeps one network at a time: the model is released after the codes are
sampled and the codec after decoding, so the peak is the larger of the two plus activations, at the
cost of reloading both for every song (about 10 s each from a warm disk cache).

## Measured performance

Apple M5 Max (128 GB), PyTorch 2.12 on MPS, bfloat16 model, float32 codec, guidance 1.5, 10 codec
steps, resident, each song in a fresh process on an otherwise idle machine:

| Request | Autoregression | Codec | Total compute | Compute per second of audio |
| --- | --- | --- | --- | --- |
| 8 s (100 frames) | 24.9 s | 9.2 s | 34.1 s | 4.3 s |
| 30 s (375 frames) | 31.9 s | 18.1 s | 50.1 s | 1.7 s |
| 120 s (1500 frames) | 221.5 s | 46.9 s | 268.4 s | 2.2 s |

Loading both networks takes 10 to 14 s from a warm disk cache. The 8 s run was the first on a fresh
install and includes GPU shader compilation; a 15 s song run through the CLI while a test suite
shared the machine took 89 s. The autoregressive stage is proportional to the duration (one
forward pass of the 3B model and eight of the depth decoder per frame, twice with guidance); the
codec is proportional to the number of 372-code windows. This Mac throttles under sustained GPU
load, so the 120 s song costs more per second than the 30 s one. Memory stayed at 14.2 GB on MPS
for every length. The 30 s and 120 s clips' signal metrics read as tonal, structured music
(harmonic ratio 0.60 to 0.68, voiced frames 99.9%, no clipping); they were not listened to.

## Output and metadata

`generate_audio` returns a `GeneratedAsset` with WAV bytes and metadata, including: `model`,
`codec_model`, `runtime`, `device`, `dtype`, `memory_mode`, `seed`, `seed_was_random`, `settings`,
`requested_duration_s`, `duration_s`, `allow_early_end`, `ended_by_end_token`, `frames`,
`prompt_frames`, `timings` (seconds for `ar`, `codec`, `total`), `sampling_rate` (48000),
`channels` (2), `instrumental`, `tags` (as sent), `tag_additions` (tags appended from `--style`
and `--vocal-language`), `lyrics_sent`, `license` (`Apache-2.0`) and `license_url`. `runtime_info`
describes the loaded runtime (dtypes, load seconds, parameter sizes, device memory) and
`runtime_details` the run (the prompt as sent, the guidance settings, the codec window plan, and
`peak_before_scaling`). Audio whose peak exceeds full scale is scaled down to fit and the metadata
says so (`peak_scaling`, a note). `warnings` holds the codes `song_ended_before_duration` and
`shorter_than_requested`, and `notes` their text.

On the CLI, `--metadata-out PATH` writes the run's metadata as strict JSON, and
`--metadata-out auto` writes it next to the audio. A run that produces non-finite values at any
stage raises an error and writes no audio; the message suggests `--dtype float32` or another
device. Exit statuses are in [API: CLI Output](api.md#cli-output).

## Limits

- One model; a `--model-id` naming anything else is refused.
- WAV at 48 kHz stereo only: a `format` other than `wav` or a `sample_rate` other than 48000 is
  refused.
- No negative prompt, no negative styles, no minimum duration, no tempo, key or time signature
  control, no reference audio, no voice selection beyond what the tags describe. A composition
  plan is rendered into the lyrics (sections as `[name]` lines), the tags (its styles) and the
  length (the sections' total); see `docs/api.md`.
- Up to 480 s per song; the prompt and the song share 8192 frames.
- The runtime refuses a second concurrent call on the same instance; the backend serializes loads,
  unloads and generations with one lock per process across its instances.

## AbstractCore

The AbstractCore plugin runs this backend as `abstractmusic:heartmula` (short name `heartmula`,
priority 15: below ACE-Step and MiniMax-Music3, above the Stable Audio backends). Its settings are
host config keys: `music_device`, `music_torch_dtype`, `music_runtime`, `music_memory_mode`,
`music_duration_s`, `music_num_inference_steps`, `music_guidance_scale`, `music_revision` and
`music_allow_early_end`; the same names with the `music_heartmula_` prefix apply to this backend only
and win. The plugin never downloads the weights: `provider_details(...)` reports `no-local-weights`
with the missing files until all three repositories are complete in the cache. Fetch them once
with the CLI (`--download`) or with `abstractcore models download heartmula
HeartMuLa/HeartMuLa-oss-3B-happy-new-year` (AbstractCore 2.43.0 or later), whose declaration lists
the model files and the two required repositories. See [API](api.md#abstractcore-plugin).

## Licence

The model, the codec and the tokenizer are published under the
[Apache License 2.0](https://raw.githubusercontent.com/HeartMuLa/heartlib/main/LICENSE): use,
modification, distribution and commercial use are permitted, with attribution and the licence
notice. The capability record states `commercial_use: allowed` (the HeartMuLa README places the
repository and all weights published since 20 January 2026 under Apache 2.0; the codec and
tokenizer model cards carry the same licence). AbstractMusic's runtime is its own implementation and
ships no upstream code.

## Troubleshooting

See [Troubleshooting: HeartMuLa](troubleshooting.md#heartmula) for the errors you can meet and
their fixes: incomplete weights, a missing runtime, a refused request, memory, a numerical error,
and speed.
