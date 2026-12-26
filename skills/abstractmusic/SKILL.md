---
name: abstractmusic
description: Generate music, songs with sung vocals, instrumentals and sound effects with AbstractMusic, through the `abstractmusic` CLI (`abstractmusic t2m`, `abstractmusic repl`, the local page `abstractmusic webui`) or the Python API (`MusicManager` with a backend from `abstractmusic.backends`). Covers remote backends (ElevenLabs Music, self-hosted ACE-Step API servers) and local Hugging Face backends (ACE-Step 1.5 and ACE-Step XL, Stable Audio 3, Stable Audio Open Small, MusicGen, MiniMax-Music3 and HeartMuLa with lyrics, MOSS-SoundEffect for sound effects), choosing a model from its capability record (`abstractmusic models`), install extras, weight downloads, lyrics and instrumental requests, run metadata, provider discovery through AbstractCore, and licence checks. Use when a task asks to create music or audio from text or lyrics with abstractmusic.
license: MIT
compatibility: Python 3.10+. Remote backends need an API key and network access. Local backends need their extra and Hugging Face weights; MiniMax-Music3 needs 12.6 GB of disk and 10 to 21 GB of memory with its default 8-bit package on Apple silicon, or 28.6 GB of disk and 17 to 34 GB of memory with the published weights (PyTorch, or `--model-id MiniMaxAI/MiniMax-Music3`); HeartMuLa needs 22.4 GB of disk and about 14 GB of GPU memory (PyTorch, bfloat16); ACE-Step 1.5 needs 6.3 GB of disk and about 5.5 GB of GPU memory (PyTorch, bfloat16); MOSS-SoundEffect needs 11.2 GB of disk and about 6.6 GB of GPU memory (PyTorch, bfloat16).
metadata:
  package-version: "0.7.0"
---

# Use AbstractMusic

## Purpose and limits

AbstractMusic turns text (and optionally lyrics) into audio files through one CLI and one Python
facade, `MusicManager`, over interchangeable backends. Reach for it to generate music, songs with
vocals, instrumentals or short sound effects, locally or through a remote music API.

Limits to respect:

- Local generation is slow and heavy: MiniMax-Music3 takes minutes per song (151 to 188 s for 30 s
  of audio with MLX on an Apple M5 Max; about 32 minutes on a CPU, extrapolated); HeartMuLa about
  2 s of compute per second of audio on the same machine (PyTorch MPS; a 120 s song in 268 s). ACE-Step 1.5 is the
  exception: 0.07 to 0.12 s of compute per second of audio on the same machine (a 30 s song in
  about 2 s once the GPU shaders are warm). MOSS-SoundEffect takes about a minute per sound effect
  at its default 100 steps, whatever the clip's length (it always renders 30 s and cuts). Never
  start a slow one casually; confirm with the user first.
- Nothing is substituted. There is no default engine, and a value the model cannot honour is an
  error (exit status 2, `MusicRequestError`), never dropped: fix the command, do not retry it.
- Results vary with the seed. Measured for MiniMax-Music3 (shipped CLI, MLX, Apple silicon, 30 s
  clips): `--keyscale` gave the exact key on 6 of 8 clips (a related key on the other 2); tempo
  requests are not followed (`--bpm` within 5% on 2 of 20 clips, within 10% on 5 of 20); with a
  one-line caption the median share of lyric words recognized was 0.55 (range 0.00 to 1.00, 28
  clips; speech recognition, a lower bound). Treat `--bpm` as a hint, audition several seeds on
  short clips (same seed, longer request = same opening) and render the best at full length.
  Language, voice, structure and time signature adherence were not measured: promise nothing.
- Automated quality gates (`evaluate_music_quality_gates`) catch broken or collapsed audio, not
  whether lyrics were sung or the tempo is right. A human should listen before you call a take good.
- No voice cloning or text-to-speech: that is AbstractVoice. No reference-audio conditioning.
- Model licences differ (MIT, Apache-2.0, Stability AI Community License, CC BY-NC, MiniMax-Music3
  Community License): check the licence before commercial use. ACE-Step 1.5 (MIT) and HeartMuLa
  (Apache-2.0) are the song models without licence conditions; MOSS-SoundEffect (Apache-2.0) the
  sound-effect model without them.

## Install and verify

```bash
pip install abstractmusic                              # remote clients only (stdlib)
pip install "abstractmusic[acestep]"                   # local ACE-Step
pip install "abstractmusic[stable-audio-3]"            # local Stable Audio 3 (gated weights)
pip install "abstractmusic[minimax-music3-mlx]"        # songs with vocals, Apple silicon (MLX)
pip install "abstractmusic[minimax-music3]"            # songs with vocals, CUDA / MPS / CPU (torch)
pip install "abstractmusic[heartmula]"                 # songs with vocals, Apache-2.0, CUDA / MPS / CPU (torch)
pip install "abstractmusic[acestep15]"                 # songs with vocals, MIT, fast, CUDA / MPS / CPU (torch)
pip install "abstractmusic[moss-soundeffect]"          # sound effects, Apache-2.0, CUDA / MPS / CPU (torch)
```

This skill describes 0.7.0. When PyPI has an older version, install from the repository:
`pip install "abstractmusic[minimax-music3-mlx] @ git+https://github.com/lpalbou/AbstractMusic"`.

Verify (no model loads):

```bash
python -c "import abstractmusic; print(abstractmusic.__version__)"
abstractmusic models --usable          # the models that can run on this machine now (no network)
abstractmusic t2m --help | head -1
# MiniMax-Music3 only: which runtime would run (raises OptionalDependencyMissingError if none)
python -c "from abstractmusic.runtimes.minimax_music3 import select_runtime; print(select_runtime())"
```

Compare the printed version with `metadata.package-version` above; when they differ, the installed
version's docs win. Remote keys: ask the user to set `ELEVENLABS_API_KEY` (or `ACEMUSIC_API_KEY` for their own
ACE-Step API server) in the environment (never paste a key into the conversation). Credentials are
the only environment variables read: every other setting is a flag, a Python argument or an
AbstractCore `music_*` config key. A retired settings variable (`ABSTRACTMUSIC_*`,
`ACEMUSIC_BASE_URL`, ...) changes nothing, and the CLI prints `NOTE: ignored: NAME (use --flag)`. Gated Hugging Face models (Stable
Audio) need `HF_TOKEN` after the user accepts the model terms. Stop at the first authentication
failure.

## Mental model

- **Backend** = engine (`--backend`, alias `--engine`): `elevenlabs` (remote), `acemusic` (remote:
  a self-hosted ACE-Step API server, needs `--acemusic-base-url`; the hosted ACE Music API is
  retired and refused before any request), `acestep`, `acestep15`, `minimax-music3`, `heartmula`,
  `moss-soundeffect` (alias `sfx`), `stable-audio-3`, `stable-audio`, `musicgen`, `diffusers` (local). **There is no default engine**: every `t2m` and
  `repl` command names one, or a registry model with `--model-id` (its engine is then used and
  named on stderr). Without either the command exits 2 and lists the engines usable here.
  **Model** = Hugging Face repo id within a backend (`--model-id`); each backend has a default.
- **Capability record**: every model has one (`abstractmusic models --json`,
  `MusicModelCapabilitiesRegistry().capabilities(model_id)`): tasks, inputs, controls, formats,
  durations, limits, runtime, licence, and measured adherence. The CLI, `MusicManager` and the
  AbstractCore plugin check a request against it before anything loads or is sent. Query it before
  generating (recipe 9).
- **Request**: `prompt` (description), `lyrics` (section tags such as `[verse]`), `duration_s`,
  `seed`, `num_inference_steps`, `guidance_scale`, `format`, and the typed fields `instrumental`,
  `positive_styles`, `negative_styles`, `bpm`, `keyscale`, `timesignature`; a `composition_plan`
  (sections with names, lines and durations, plus styles) is sent as written to ElevenLabs and
  rendered into section-tagged lyrics, styles and the length for ACE-Step 1.5, HeartMuLa,
  MiniMax-Music3 and ACE-Step XL. Only backend-specific settings go to the backend in `extra`
  (`shift`, `dcw`, `allow_early_end`, ...). A field, value or keyword the model does not take is
  refused, never ignored (lyrics to
  a model that does not sing, `--bpm` to a model without a tempo control, `--instrumental` together
  with lyrics, a format the model does not write, a duration outside its limits, an option another
  engine reads). Without `--duration` the model's own default length is used (30 s for
  MiniMax-Music3). For MiniMax-Music3 `duration_s` is the length of the result
  (`--allow-early-end` / `allow_early_end=True` lets the model stop sooner).
- **Result**: `GeneratedAsset` (`data` bytes, `mime_type`, `metadata` with backend, model, device,
  dtype, seed and more). `MusicManager.t2m()` returns bytes only.
- **Downloads** (silent cost): in the CLI, local backends download missing weights by default (not
  with `--no-download`). Through AbstractCore (the plugin) no backend ever downloads: missing weights
  raise `ModelWeightsMissingError` (a refusal; fetch them with `abstractcore models download
  <backend> <model>` or the CLI's `--download`). MiniMax-Music3 downloads only with an explicit
  `--download` (Python: `local_files_only=False`). Its default model is the 8-bit package
  `AbstractFramework/minimax-music3-8bit` on the MLX runtime (Apple silicon; 12.6 GB, about 21 GB
  resident or 10 GB staged, needs none of the published weights) and the published weights
  `MiniMaxAI/MiniMax-Music3` (28.6 GB) with `--runtime torch`, a torch device, `--lm-bits` or
  `--dtype float32`. `--model-id` names a model explicitly, for example
  `AbstractFramework/minimax-music3-4bit` (9.6 GB; follows dense lyrics less closely). A named
  package refuses `--runtime torch`, `--lm-bits` and `--dtype float32`. HeartMuLa downloads its
  22.4 GB (model, codec, tokenizer) only with `--download` too; it has one model. ACE-Step 1.5
  (`acestep15`) downloads its 6.3 GB (nine files of `ACE-Step/Ace-Step1.5`) only with
  `--download`; it has one model, and `acestep` refuses that repository. MOSS-SoundEffect
  (`moss-soundeffect`) downloads its 11.2 GB (eleven files of `OpenMOSS-Team/MOSS-SoundEffect-v2.0`)
  only with `--download`; it has one model.
- **Text planner**: the CLI's deterministic planner may add a section map for durations of 45 s
  or more (`--no-structure-prompt` turns it off) and expands prompts only with `--enhance-prompt`.
  `--print-plan` shows what reaches the model. MiniMax-Music3 gets the prompt as written, plus
  explicit `--bpm`, `--keyscale`, `--timesignature`, `--style` and `--vocal-language` values written
  into it (`bpm is 92.`, `key is A, and scale is minor.`, `The lyrics are sung in French.`) unless
  the prompt already states the same value as `92 bpm`, `in the key of A minor`, `3/4 time` or
  `sung in French`. Without `--enhance-prompt` a text planner changes nothing for MiniMax-Music3
  except lyrics requested with `--auto-lyrics`; with it, the prompt stays verbatim at the start and
  the planner's wording follows. A phrase check drops that wording when it recognises an unrequested
  tempo, key, time signature or language or a contradiction with the lyrics, but paraphrases get
  through: when exact control matters, read metadata `caption` (or `--metadata-out`), or leave
  `--enhance-prompt` off.
- **Notes** (MiniMax-Music3): before generating, the backend warns about requests that will not do
  what they seem to ask (lyrics too short/long/empty for the duration, a voice asked for without
  lyrics, a tempo request, a prompt contradicting an option). The CLI prints each as a
  `NOTE:` line; Python gets `MiniMaxMusic3Warning` (`.code`; planner notes use its base
  `MusicRequestWarning`); metadata keeps `notes`/`warnings`. Notes arrive for every request; they
  are advisory and never abort a request, even under `-W error`. Read them and fix the request
  before spending minutes on a run.
- **Errors**: everything derives from `abstractmusic.errors.AbstractMusicError`:
  `OptionalDependencyMissingError` (extra missing), `CapabilityNotSupportedError` (request not
  runnable as asked), `abstractmusic.errors.MusicRequestError` (a refused request value,
  also a `ValueError`; MiniMax's `MiniMaxMusic3RequestError` derives from it), `DeviceRunError` (a
  run failed on the selected device; nothing was retried), `AceMusicEndpointRetiredError`,
  `MusicConfigError` (an AbstractCore config value that cannot be used), and for MiniMax
  `MiniMaxMusic3RuntimeError` (non-finite values, out of memory, runtime cannot start), and
  `ModelWeightsMissingError` (the model's weights are not complete on this machine: `named_by =
  "host"`, `named_by_source = "weights"`; download them, then retry). `error.request_refused` is
  `True` when the request or the settings must change (do not retry it) and `False` when a run
  failed. CLI exit statuses: 2 for a refused value (no engine named, an option the engine
  does not read, a field the model cannot honour, `--bpm` not a whole number from 20 to 300, bad
  `--keyscale`, `--timesignature` or `--vocal-language`, `--duration 0`, an unreadable or empty
  `--lyrics-file`); 1 for other package errors, and for unexpected failures printed as
  `ERROR: <Type>: <message> (rerun with --verbose for the traceback)`; 130 for Ctrl-C (no output).

## Capability map

| Capability | Entry point | Recipe |
| --- | --- | --- |

| Remote music (API key) | `--backend elevenlabs`; `--backend acemusic --acemusic-base-url URL` (your ACE-Step API server); `ElevenLabsMusicBackend`, `AceMusicBackend` | 4 |
| Local instrumental or vocal music | `--backend acestep`; `AceStepBackend` | 4 |
| Songs with sung lyrics, up to 360 s | `--backend minimax-music3`; `MiniMaxMusic3Backend` | 1, 5, 6 |
| Songs with sung lyrics under Apache-2.0, up to 480 s, from style tags | `--backend heartmula`; `HeartMuLaBackend` | 3 |
| Songs with sung lyrics under MIT, 10 to 600 s, in seconds of compute, with tempo, key and time signature | `--backend acestep15`; `AceStep15Backend` | 2 |
| Sound effects under Apache-2.0, 0.1 to 30 s, with a negative prompt | `--backend moss-soundeffect` (alias `sfx`); `MossSoundEffectBackend` | 7 |
| Sound effects on the gated Stability AI models | `--model-id stabilityai/stable-audio-3-small-sfx` (its engine follows) | 7 |
| Interactive iteration | `abstractmusic repl` (`/engine`, `/model`, `/run`) | — |

| A local web page: models with their state, a form per model, downloads on request, generation | `abstractmusic webui` (`--port`, `--no-open`) | 10 |
| Discovery (what can run now) | AbstractCore plugin `available_providers`, `provider_details` | 8 |
| Which model does what; licences | `abstractmusic models`; `MusicModelCapabilitiesRegistry().find_models(...)`, `.capabilities(model_id)` | 9 |

Not available: voice cloning/TTS, reference audio, streaming output, negative prompts outside
ElevenLabs and MOSS-SoundEffect, MP3/FLAC from local backends (WAV only), WAV from ElevenLabs (MP3 only), the hosted
ACE Music API. Side effects: files you name with `--out`; weights in the Hugging Face cache; remote
API calls (which may cost money) for `elevenlabs` and `acemusic`.

## Recipes

### 1. End-to-end: a song with vocals (MiniMax-Music3)

Goal: a WAV of a song singing the user's lyrics.

1. Check the runtime (Install and verify). Confirm with the user before the first run: it downloads
   12.6 GB once on Apple silicon (28.6 GB with the PyTorch runtime) and takes minutes.
2. Size the lyrics to the duration, roughly 1.5 to 2.5 sung words per second (45 to 75 words for
   30 s), one section tag per line, for singing throughout. With fewer sung words than seconds the
   backend keeps the lyrics as one block and adds an intro before and up to six instrumental and
   solo sections and an outro after them (structure fill, default on, when 29 s are left for an
   intro and an outro); the model may sing words of its own there. Three lines carry about 135 to
   150 s of music whatever is added: for longer songs write more lyrics. For clips of 30 s or
   less, do not start the lyrics with `[intro]` (it can leave the clip without singing).
3. Generate, then read the run line on stderr.

```bash
abstractmusic --backend minimax-music3 t2m \
  "<GENRE, INSTRUMENTS, VOICE, MOOD, LANGUAGE>" \
  --lyrics-file lyrics.txt \
  --duration 30 --seed 7 --download --out song.wav
```

`lyrics.txt` is UTF-8, one sung line per line, tags on their own lines (`[verse]`, `[chorus]`).
Inline, `--lyrics "[verse]\n<LINE>\n<LINE>\n[chorus]\n<LINE>"` works too: `\n` is a line break.
Never pass both.

Success: stderr first prints `Generating 30 s with minimax-music3 (--duration).` and any `NOTE:`
lines; then stdout prints `song.wav` and stderr
`run: backend=abstractmusic:minimax-music3 ... runtime=mlx|torch device=... audio=<s>s@44100Hz/2ch wall=<s>s memory_mode=... ended_by_end_token=yes|no seed=7 timings[...]`.
`audio=` equals `--duration`. A `NOTE:` about short lyrics names the instrumental sections added;
if the user wants singing throughout, add lyrics or shorten the duration first. A note about long
lyrics means more than 3.5 words per second (a guidance threshold): expect the song to end before
them. A `NOTE:` after the run line, "The model ended the song at X s: the audio fades out over F s
and the last Y s are silent.", means the end of the clip was faded to silence; tell the user. With
the warning `mostly_silent` in the metadata (over half silenced), treat the take as failed. Clips
cut at the duration fade out over 1 s, at most a quarter of the clip (`--fade-out`, 0 = none);
`--print-plan` prints the exact caption and lyrics sent; `--no-structure-fill` and `--no-silence-after-end` keep
the model's raw output. Only with `--allow-early-end` may the model end the song itself
(`ended_by_end_token=yes`, shorter `audio=`). Missing weights fail at once, before anything loads,
with the size and cache path: add `--download` only after the user agrees, and drop it once
cached. Options that change the result: `--seed`, `--duration`. `--memory-mode auto` (default)
runs resident with 48 GiB of memory or more (96 GiB for torch with a float32 language model; a
CUDA device reporting 30 GiB or more) and staged otherwise; the run line shows which ran. A longer
request with the same seed and prompt starts with the same music, so audition seeds on short clips
first.

### 2. A fast song with vocals under MIT (ACE-Step 1.5)

Goal: a WAV of a song singing the user's lyrics in seconds of compute, with a tempo, key or time
signature when asked, under a licence without conditions.

1. Install `abstractmusic[acestep15]`. The first run downloads 6.3 GB once (confirm with the user)
   and compiles GPU shaders (about 8 s for 30 s of audio); later runs take about 2 s for 30 s on an
   Apple M5 Max (MPS), 74 s for 10 minutes.
2. Write the caption as a short description (genre, mood, instruments, voice); add `--bpm`,
   `--keyscale` (`F# minor`) and `--timesignature` (2, 3, 4, 6) only when asked: they are written
   into the model's prompt. `--vocal-language` sets the lyrics' language header (default `en`).
3. Lyrics as for MiniMax-Music3 (section tags on their own lines); they are sent as written. For an
   instrumental pass `--instrumental` and no lyrics. Never pass `--guidance-scale`: the turbo
   checkpoint is guidance-distilled and the value is refused (exit 2).

```bash
abstractmusic --backend acestep15 t2m \
  "<GENRE, MOOD, INSTRUMENTS, VOICE>" \
  --lyrics-file lyrics.txt \
  --duration 30 --seed 42 --bpm 120 --download --out song.wav
```

Success: stderr prints `Generating 30 s with acestep15 (--duration).`, stdout `song.wav`, and
stderr `run: backend=abstractmusic:acestep15 ... runtime=torch device=... dtype=bfloat16 (vae=float32) audio=30.00s@48000Hz/2ch ... seed=42 timings[encode=..., diffusion=..., vae=..., total=...]`.
`audio=` always equals `--duration` (10 to 600 s). `--print-plan` prints `Caption sent to the
model:` and the lyrics as sent. Memory: about 5.5 GB on a GPU. Lyric recall, language, tempo and
key adherence have not been measured for this model: audition seeds (a different duration is a
different song, so audition at the intended length) and let a human listen.

### 3. A song with vocals under a permissive licence (HeartMuLa)

Goal: a WAV of a song singing the user's lyrics whose model licence carries no conditions.

1. Install `abstractmusic[heartmula]`. Confirm with the user before the first run: it downloads
   22.4 GB once and takes about 2 s of compute per second of audio on an Apple M5 Max (MPS; a 30 s
   song in 50 s, 120 s in 268 s).
2. Write the prompt as a comma-separated list of style tags (genre, mood, instruments, voice), not a
   sentence: `indie folk, acoustic guitar, warm male vocals, mellow`. Tempo, key and time signature
   are not inputs (`--bpm`, `--keyscale`, `--timesignature` exit 2): put them in the tags if asked.
3. Lyrics as for MiniMax-Music3 (section tags on their own lines); they are sent lower-cased. For an
   instrumental pass `--instrumental` and no lyrics.

```bash
abstractmusic --backend heartmula t2m \
  "<GENRE, MOOD, INSTRUMENTS, VOICE>" \
  --lyrics-file lyrics.txt \
  --duration 30 --seed 11 --download --out song.wav
```

Success: stderr prints `Generating 30 s with heartmula (--duration).`, stdout `song.wav`, and
stderr `run: backend=abstractmusic:heartmula ... runtime=torch device=... audio=30.00s@48000Hz/2ch ... seed=11 timings[ar=..., codec=..., total=...]`.
`audio=` equals `--duration` unless `--allow-early-end` let the model stop sooner (metadata
`ended_by_end_token`, warning `song_ended_before_duration`). `--print-plan` prints
`Tags sent to the model:` and the lyrics as sent. Memory: about 14 GB on a GPU resident;
`--memory-mode staged` holds one network at a time. Lyric recall, language and tag adherence have
not been measured for this model: audition seeds on short clips and let a human listen.

### 4. Generate with another backend

```bash
abstractmusic --backend acestep t2m "ambient lo-fi study music" --duration 10 --out out.wav
export ELEVENLABS_API_KEY="<KEY>"   # the user sets this
abstractmusic --backend elevenlabs t2m "cinematic instrumental synth cue" --duration 30 --out cue.mp3
export ACEMUSIC_API_KEY="<KEY>"     # the key of the user's own ACE-Step API server
abstractmusic --backend acemusic --acemusic-base-url http://127.0.0.1:8001 t2m "ambient lo-fi study music" --duration 30 --out out.wav
```

```python
from abstractmusic import MusicManager
from abstractmusic.backends import AceStepBackend, AceStepBackendConfig

music = MusicManager(backend=AceStepBackend(config=AceStepBackendConfig()))
wav = music.t2m("uplifting synthwave with punchy drums", duration_s=10.0)
open("out.wav", "wb").write(wav)
```

ElevenLabs writes MP3 only (`--format wav` is refused); the local engines write WAV only. Drop
`--format` to get the model's own. `--backend acemusic` without `--acemusic-base-url` is refused
(exit 2): the hosted API is retired. A missing key is `ERROR: Missing ACE Music API key. ...`
(exit 1); an unreachable server `ERROR: ACE Music API request failed: ...`. ElevenLabs HTTP 402
`limited_access` means the account tier lacks Music API access. A request the model cannot honour
raises `MusicRequestError` in Python before anything loads.

### 5. Songs from Python

```python
from abstractmusic import MusicManager
from abstractmusic.backends import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig
from abstractmusic.errors import AbstractMusicError

backend = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(local_files_only=False))
music = MusicManager(backend=backend)
try:
    asset = music.generate_audio(
        "<DESCRIPTION>",
        lyrics="[verse]\n<LINE>\n<LINE>\n[chorus]\n<LINE>",
        duration_s=30,
        seed=7,
    )
except AbstractMusicError as e:
    raise SystemExit(f"generation failed: {e}")
open("song.wav", "wb").write(asset.data)
meta = asset.metadata
print(meta["runtime"], meta["device"], meta["duration_s"], meta["ended_by_end_token"], meta["seed"])
for note in meta.get("notes", ()):  # request notes; also raised as MiniMaxMusic3Warning beforehand
    print("NOTE:", note)
backend.unload()  # release the weights when done
```

Without a seed, one is drawn and returned in `meta["seed"]` (`seed_was_random` true); a negative
seed is refused. Request fields `bpm`, `keyscale`, `timesignature` and `positive_styles` are
written into the description; the extra keyword `allow_early_end` lets the model end sooner.
`lm_bits=8` in the config (MLX only) lowers memory.

### 6. Instrumental pieces (MiniMax-Music3)

Pass no lyrics (or `instrumental=True` in Python, `--instrumental` on the CLI) and write
"instrumental, no vocals" in the description. The model can still sing: of 14 measured
instrumental clips, 7 had no recognizable singing and 3 had 4 s or more. Try another seed if a
take has vocals. Lyrics you pass are sung even if the description says "instrumental";
`instrumental=True` (or `--instrumental`) together with lyrics is refused: pass one of the two.

### 7. Sound effects

```bash
abstractmusic --backend moss-soundeffect t2m "Glass shattering on a concrete floor." \
  --negative "music, speech" --duration 3 --steps 50 --seed 2 --download --out glass.wav
```

MOSS-SoundEffect (Apache-2.0) has one task, so `--task` is not needed; describe the sound, its
source and its setting in one or two plain sentences (English or Chinese). `--negative` names what
the clip should not contain; `--guidance-scale` (default 4; 1 disables the negative prompt and
halves the compute) sets how literally the text is followed. The clip is 0.1 to 30 s, exact; every
clip takes the same compute (about a minute at 100 steps on an Apple M5 Max; `--steps 50` halves
it). The 11.2 GB download needs `--download` once (confirm with the user). The stderr line
`task: text_to_audio (the model's only task; --task to name it)` is expected.

The gated Stability AI alternative:

```bash
abstractmusic t2m --model-id stabilityai/stable-audio-3-small-sfx \
  --duration 3 --out sfx.wav "A short sci-fi laser zap, crisp transient, no reverb tail"
```

Naming the registry model selects its engine (`stable-audio-3`) and its task (`text_to_audio`).
Without `--duration` the model's own default is used (5 s). Gated: the user must accept the model
terms on Hugging Face and set `HF_TOKEN`.

### 8. What can run on this machine (AbstractCore host)

```python
for item in capability.provider_details(task="text_to_music"):
    print(item["provider_id"], item["usable"], item["status"], item["metadata"]["reason"])
```

`available_providers(...)` lists only runnable providers (runtime installed and weights cached, or
a remote key whose endpoint answers with a success status within 5 s). Statuses: `not-installed`
(install the extra), `no-local-weights` (download; for MiniMax an incomplete download is reported
here with the missing components), `not-configured` (set the key), `unauthorized`, `retired` (the
hosted ACE Music API: configure `music_acemusic_base_url`), `unreachable`, `unavailable`.
Discovery never loads weights and never downloads; neither does a generation through the plugin
(missing or incomplete weights raise `ModelWeightsMissingError`). `list_models(...)` lists every
declared model with `metadata.usable` and `metadata.cached`. Select a backend by its full id
(`music_backend="abstractmusic:minimax-music3"`); with no preference a local backend is used
(every local backend ranks above the remote ones). Settings are `music_*` host config keys
(`music_<backend>_<name>` wins over `music_<name>`); a model id the selected capability does not
run is refused. On the command line, `abstractmusic models --usable` answers "what can run here"
without any network request.

### 9. Choose a model from its capabilities; check its licence

```bash
abstractmusic models                                  # every model this package can run
abstractmusic models --needs lyrics --language fr     # models that sing French lyrics
abstractmusic models --needs key --min-duration 180   # a key control, at least 3 minutes
abstractmusic models --commercial allowed             # any user may use them commercially
abstractmusic models --usable                         # runnable on this machine now
abstractmusic models --engine minimax-music3 --json   # the full capability record
```

`--needs NAME[=VALUE]` is repeatable (`lyrics`, `vocals`, `instrumental`, `tempo=140`, `key`,
`negative_prompt`, ...); other filters: `--duration`, `--exact-duration`, `--fits-memory GB`,
`--task`, `--format`, `--where local|remote`, `--device`, `--all` (the whole catalogue). An unknown
name exits 2 and lists the names; no match exits 1.

```python
from abstractmusic import MusicModelCapabilitiesRegistry

registry = MusicModelCapabilitiesRegistry()
for spec in registry.find_models(needs=("lyrics", "key"), language="fr", duration_s=180):
    print(spec.id)
decision = registry.decide_request("facebook/musicgen-small", {"prompt": "calm piano", "lyrics": "hello"})
print(decision.verdict, decision.refusals)   # refuse, with the reason MusicManager would raise
caps = registry.capabilities("MiniMaxAI/MiniMax-Music3")
print(caps.licence.name, caps.licence.commercial_use, caps.licence.conditions)
```

`commercial_use` is `allowed` (any user), `conditional` (allowed under conditions that exclude some
users or uses: Stability AI, MiniMax-Music3, ElevenLabs plans), `not_allowed` (CC BY-NC) or `null`.
The older boolean `commercial_allowed` is true only for `allowed`. Read the conditions and report
them to the user; never summarize MiniMax-Music3 as "non-commercial" or "free for commercial use".

### 10. Try the models in the browser

```bash
abstractmusic webui --no-open        # prints http://127.0.0.1:8765/ ; Ctrl-C stops it
```

The page lists every runnable model with its state (`weights on disk`, `loaded`, `weights not
downloaded (N GB)` with a download button, `install abstractmusic[<extra>]`, `API key missing`),
builds the form of the selected model from its capability record (only the fields it takes, with
ranges and defaults; the registry's note behind ⓘ), generates through `MusicManager` and plays the
result with its metadata. One model is resident and one job runs at a time. Nothing downloads
unless the download button is used. It binds this machine only unless `--host` says otherwise and
has no authentication. A script can use its routes (`GET /api/models`, `POST /api/generate`,
`GET /api/jobs/<id>`, `GET /api/clips/<id>`; see `docs/webui.md`).

## Rules and sharp edges

- Costly calls: any local generation (minutes, GPU memory shared with other work), any first
  local run (gigabytes of download), remote calls (paid API usage). Check with `--help`, the
  verify step and discovery first; confirm duration, backend and download with the user.
- Always name the engine (`--backend`) or a registry model (`--model-id`). Never rely on an
  environment variable for a setting: only API keys and the Hugging Face token are read.
- A refusal (exit 2) means the command asks for something the model cannot do. Read the message,
  which names the value and what is accepted, and change the command; `abstractmusic models
  --needs ...` finds a model that takes the value. Do not work around it.
- Always pass `--duration`. Without it the CLI uses the model's own default (30 s for
  MiniMax-Music3 and Stable Audio 3 music, 5 s for the SFX checkpoint, 11 s for Stable Audio Open
  Small, 10 s otherwise). Local models return exactly the requested length.
- Always pass `--out` (it defaults to `out.<format>` in the working directory);
  stdout carries only the path, so scripts can capture it. Add `--metadata-out auto` to keep the
  run's metadata as JSON next to the audio (seed, settings, timings, notes and, for MiniMax, the
  end-of-song signal `runtime_details.end_signal_s`: where the model considered the song
  finished).
- Section tags go on their own lines; `[Verse 1]`, `[Hook]` are normalized, words after a tag on
  the same line are moved down.
- MiniMax-Music3: description + lyrics share 5,000 tokens; no `--negative`, no `--negative-style`,
  no `--instrumental` together with lyrics; WAV at 44.1 kHz only;
  `--dtype float16` is refused; `--device cuda|mps|cpu` forces the torch runtime; `--bpm` 20 to
  300; `--keyscale` forms like C, Am, F# minor, B flat major; `--vocal-language` an ISO 639-1
  code (`fr`, `fr-FR`) or an English language name; `--lyrics auto` is English only, and in Python
  `lyrics="auto"` goes through `MusicManager` (a direct backend call refuses it).
  It sings only the lyrics it receives: a prompt asking for a voice without lyrics is instrumental.
- One MiniMax-Music3 generation runs at a time per process; do not start parallel runs. The torch
  runtime needs `torch>=2.3` and `numpy>=1.26`, the MLX runtime `mlx>=0.24.2` (the extras and the
  platform profiles require them).
- A 360 s song took about 29 minutes with MLX on an Apple M5 Max (flat memory, 34 GB peak).
- MiniMax-Music3 has been run on Apple silicon only (MLX up to 360 s; torch/MPS at 20 and 30 s;
  torch/CPU in one 8 s run). NVIDIA CUDA, Linux and Windows runs have not been made: say so if
  the user runs there. The ElevenLabs and ACE-Step API server clients are checked against a
  stand-in HTTP layer, not live services: expect the first real call to need a look at the
  response.
- `--model-id` takes a Hugging Face repo id only; local checkpoint paths are refused on the CLI.

## When things fail

| Symptom | Cause | Fix |
| --- | --- | --- |
| `MiniMax-Music3 weights ... are not complete on this machine` / `HeartMuLa weights are not complete on this machine` / `ACE-Step 1.5 weights are not complete on this machine` / `MOSS-SoundEffect weights are not complete on this machine` | Weights not downloaded | Rerun with `--download` (resumes interrupted downloads) |
| `needs a model runtime` / `Optional dependency missing: mlx` / `Optional dependency missing: torch` | No runtime extra | Install `abstractmusic[minimax-music3-mlx]`, `[minimax-music3]`, `[heartmula]`, `[acestep15]` or `[moss-soundeffect]` |
| `runs on the acestep15 backend (CLI: --backend acestep15), not on acestep` | `ACE-Step/Ace-Step1.5` given to `acestep` | Use `--backend acestep15` (the Diffusers XL conversions stay on `acestep`) |
| `ended the song before producing any audio` | Early end token with `--allow-early-end` | Another seed, or drop `--allow-early-end` |
| `non-finite audio` / numerical error | Precision or device problem | `--dtype float32`, or another `--runtime`/`--device` |
| `ran out of memory`, heavy swapping | Too little free memory | `--memory-mode staged`; MLX `--lm-bits 8`; close other GPU jobs |
| `Could not start the MiniMax-Music3 runtime` | Device not on this machine | `--device auto`, or `--runtime mlx` on Apple silicon |
| `Unrecognised key ...` / `Unrecognised vocal language ...` / `--bpm must be a whole number ...` / `--fade-out must be between ...` | Invalid option value (exit 2) | Use a form the message lists |
| `ERROR: <Type>: ... (rerun with --verbose for the traceback)` | Unexpected failure | Rerun with `--verbose` and report the traceback |
| `No engine selected: ...` (exit 2) | No `--backend` and no registry `--model-id` | Name one; the message lists the engines usable here |
| `... does not apply to engine ...` (exit 2) | An option only another engine reads | Remove it |
| `<model> has no ... input` / `has no ... control` / `writes wav; format=...` / `makes at most ... s` (exit 2) | The model cannot honour that field or value | Remove it, or pick a model with `abstractmusic models --needs ...` |
| `instrumental_switch cannot be combined with lyrics` (exit 2) | `--instrumental` together with lyrics | Pass one of the two |
| `The hosted ACE Music API ... is retired` (exit 2) | `--backend acemusic` without a self-hosted server | Add `--acemusic-base-url URL`, or use another engine |
| `NOTE: ignored: NAME (use --flag)` | A retired settings variable is set | Pass the flag; unset the variable |
| `generation failed on device 'mps' ... The CPU was not tried` | A device failure is an error | `--device cpu`, or `--device auto --allow-cpu-retry` |

More: the troubleshooting page below.

## Go deeper

- Getting started: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/docs/getting-started.md (install profiles, first runs)
- Capabilities: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/docs/capabilities.md (the capability record, `abstractmusic models`, `find_models`, the capability matrix)
- Changelog: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/CHANGELOG.md (every changed call, with what to do instead)
- MiniMax-Music3 guide: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/docs/minimax-music3.md (lyrics, instrumentals, settings, measured performance, licence)
- HeartMuLa guide: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/docs/heartmula.md (tags and lyrics, settings, memory modes, measured performance, Apache-2.0)
- ACE-Step 1.5 guide: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/docs/acestep15.md (caption and lyrics, tempo, key and time signature, settings, measured performance, MIT)
- MOSS-SoundEffect guide: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/docs/moss-soundeffect.md (describing a sound, negative prompt and guidance, duration, settings, measured performance, Apache-2.0)
- API: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/docs/api.md (request fields, backend config tables, discovery, errors)
- Troubleshooting: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/docs/troubleshooting.md (symptoms and fixes per backend)
- Models: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/docs/models.md (catalog, licences)
- Full docs in one file: https://raw.githubusercontent.com/lpalbou/AbstractMusic/main/llms-full.txt
