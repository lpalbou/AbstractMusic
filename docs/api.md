# API

## MusicManager

```python
from abstractmusic import MusicManager
```

`MusicManager` delegates generation to a configured backend.

```python
asset = music.generate_audio(
    "cinematic orchestral intro",
    lyrics="[Verse]\n...",
    duration_s=10.0,
    seed=123,
    format="wav",
)
```

`generate_audio(...)` returns a `GeneratedAsset` unless a store is configured, in which case it can
return an artifact reference.

`t2m(...)` is a convenience method that returns audio bytes directly. WAV is the baseline format;
remote backends may support additional formats.

`instrumental=True` asks for instrumental output. It reaches the backend whether or not planning is
enabled (`acemusic`, `elevenlabs` and `minimax-music3` read it) and, with `planning=True`, also
shapes the plan. Lyrics you pass explicitly are kept when the prompt merely mentions
"instrumental" or "no vocals"; only `instrumental=True`, missing lyrics, or an instrumental marker
such as `[Instrumental]` select instrumental output. Other keyword arguments that are not request
fields travel to the backend in `request.extra` (for example `bpm`, `keyscale`, `allow_early_end`).

## Text Planning

AbstractMusic exposes a small planner boundary so host applications can improve prompt rewriting
without changing backend implementations:

```python
def planner(request_dict):
    return {
        "prompt": "cinematic orchestral intro with a brass theme and clear build",
        "lyrics": "[Instrumental]",
        "bpm": 96,
        "keyscale": "D minor",
        "planner_backend": "host-llm",
        "generated_fields": ["prompt", "lyrics", "bpm", "keyscale"],
    }

music = MusicManager(backend=backend, text_planner=planner, text_planner_mode="auto")
asset = music.generate_audio("heroic fantasy", duration_s=30, planning=True)
```

### Styles (instruments, vocal traits, mix notes)

You can pass lightweight provider-neutral “style tags” that describe instruments, vocalist traits, or
production notes.

When present:

- `elevenlabs` uses them as a provider-neutral `composition_plan`.
- other engines fold `positive_styles` into the prompt text as additional tags.

```python
asset = music.generate_audio(
    "smoky jazz with a clear hook",
    duration_s=25,
    planning=True,
    positive_styles=["saxophone", "brushed drums", "female vocalist"],
    negative_styles=["no autotune"],
)
```

Planner providers can be callables accepting `request_dict`, objects with
`plan_music_text(request_dict)`, or objects with `create_plan(MusicPlanningRequest)`. `auto` uses
the provider when present and falls back to the deterministic local planner. `required` raises on
provider failure. `off` preserves raw user text. Planners keep the prompt's line breaks (runs of
spaces within a line and repeated blank lines are collapsed).

For `minimax-music3`, without `enhance_prompt=True` a text planner never changes what the model
receives, except to write lyrics you asked for with `auto_lyrics=True` (or `lyrics="auto"`, which
runs the planning step even when planning is off; the word is never sung). With
`enhance_prompt=True`, the plan is rendered as the model's structured caption (`Global Metadata`,
`Vocal Details`, `Arrangement`): your prompt is kept verbatim at the start and the planner's
descriptive wording is added after it. When the backend recognises in that wording a tempo, key,
time signature or language you did not give, or a contradiction with your lyrics or instrumental
request, it discards the planner's whole wording and sends your own prompt, with a note; wording it
does not recognise can still imply such things. The same rules apply when a plan made without
naming the backend is compiled for `minimax-music3` later, and planner fields that are not text are
dropped with a note. The compiled metadata records
`caption_format: "minimax-music3-structured-caption"` and `caption_planner_enhanced`, and the
result metadata's `caption` holds the exact text sent (`--print-plan` prints it before generation):
check it when exact control matters. See
[MiniMax-Music3](minimax-music3.md#writing-the-description-and-the-lyrics).

In AbstractCore plugin mode, AbstractMusic also accepts a host-supplied text service structurally
when the owner context/config exposes `generate_text(...)` or `generate_structured(...)`. This keeps
LLM planning injectable without adding an AbstractCore dependency or passing raw provider objects
into AbstractMusic.

Sound effects and music through AbstractCore. A host calls `music.generate(prompt, task=...,
model=..., seconds=...)` (or `t2m(...)` with the same keywords):

- `task="text_to_audio"` is a sound effect: the prompt reaches the model as written (the music text
  planner is skipped) and a request without a length lasts 5 seconds. `text_to_music` keeps the
  planner and the backend's default length (30 seconds for Stable Audio 3).
- `seconds` is the clip length; `duration_s` is the same value (send one; different values are
  refused, and so is a length that is not a positive number).
- `model` selects the checkpoint for this request. With `stable-audio-3`, naming
  `stabilityai/stable-audio-3-small-sfx` runs the SFX checkpoint; one checkpoint stays loaded, and
  a request for another unloads it first.
- The Stable Audio 3 small checkpoints run with their model-card settings: 8 steps, `cfg_scale`
  1.0, `pingpong` sampler. They are adversarially post-trained, so there is no negative prompt:
  a `negative_prompt` is refused with a reason.

The plugin capability object exposes AbstractCore-friendly discovery methods:
`available_providers(task=...)`, `provider_details(task=...)`,
`list_models(task=..., provider=...)`, `list_provider_models(...)`, `list_operations(task=...)`,
and `capability_catalog(task=...)`.
They use the packaged model capability registry and only surface providers/models that can run right
now. Provider filters are backend-oriented ids such as `acemusic`, `elevenlabs`, `acestep`,
`stable-audio`, `stable-audio-3`, `minimax-music3`, and `diffusers`.

Discovery never imports a model runtime and never loads weights. Availability is answered by two
cheap probes in `abstractmusic.availability`:

- **Local providers** — the optional runtime must be installed, and at least one of the provider's
  models must already have weights in the Hugging Face cache. Cache-root resolution mirrors
  `huggingface_hub` (`HF_HUB_CACHE`, then `HUGGINGFACE_HUB_CACHE`, then `HF_HOME/hub`, then
  `~/.cache/huggingface/hub`), so discovery looks where the loader will look. Each model record
  carries `metadata.cached`.
- **Remote providers** — a provider with an API key configured is probed at its own read-only
  endpoint. All remote providers are probed concurrently in one round, bounded by a 5s deadline
  (`abstractmusic.availability.REMOTE_PROBE_TIMEOUT_S`). A provider that rejects the key or does not
  answer is not reported as available. Results are reused for a short window, and an unresponsive
  provider is never probed twice concurrently, so a `capability_catalog(...)` call pays that
  deadline at most once.

`available_providers(...)` answers "what can I run"; `provider_details(...)` answers "what else is
there, and what is missing". It returns every known provider with a `usable` boolean, a `status`
(`available`, `unauthorized`, `unavailable`, `unreachable`, `not-configured`, `not-installed`,
`no-local-weights`, `no-loadable-weights` when the only cached checkpoints use a repository layout
the backend cannot load, or `incompatible-model` when a configured model id is known to be
unloadable), `metadata.reason`, the provider's full model catalog in `metadata.models`, and
the subset already downloaded in `metadata.cached_models`. Use it whenever `available_providers(...)`
comes back short, and to show users what they could install or download.

## Audio quality analysis

`abstractmusic.audio_analysis` provides dependency-light quality inspection for generated audio.
The canonical validation gate set is:

```python
from abstractmusic.audio_analysis import evaluate_music_quality_gates

gates = evaluate_music_quality_gates("candidate.wav", "reference.wav")
accepted = all(gates.values())
```

It returns per-gate booleans for validity, noise texture, single-note collapse, pitch variety,
the reference floor, and repetition artifacts. The gate set does not measure tempo stability —
rhythm defects such as a double-time opening can pass every gate — so pair automated gates with
listening review for release decisions. `inspect_tempo_trajectory_file/bytes(...)` provides a
diagnostic windowed beat-period trajectory for inspecting suspected rhythm problems; read its
values as dominant onset rate rather than exact tempo. `is_probably_noise_texture(...)` screens
for wind/whoosh-like generative failures that pass basic validity checks; treat it as a warning
to review rather than proof on its own. The `acestep` backend reports the same screen on every
generation as `metadata["audio_stats"]["probably_noise_texture"]`.

Prompt captions are checkpoint-sensitive: template caption expansion (`--enhance-prompt`) can
improve the guidance-distilled turbo checkpoint but degraded the guided XL checkpoints in
30-second validation runs, so expansion is strictly opt-in. Registry entries marked
`caption_sensitive` get compact feature captions (the prompt plus the long-form section map)
from the deterministic planner instead of template prose.

When running under AbstractCore, the capability object also exposes an optional residency surface
for local backends:

- `load_resident_model(request)`
- `list_loaded_models(filters=None)`
- `list_resident_models(filters=None)`
- `unload_resident_model(request)`

Remote providers remain stateless and do not show up as loaded. Local backends implement best-effort
`preload()` / `unload()` so AbstractCore can warm and release in-process music engines without
abusing discovery as a proxy for residency.

Planners that understand song structure can return `composition_plan` in addition to prompt/lyrics.
Backends that support structured plans, such as `elevenlabs`, translate that provider-neutral plan
into their native request format. Backends that do not support plans continue using the compiled
prompt/lyrics fields.

## Request Fields

Core fields:

- `prompt`
- `lyrics`
- `vocal_language`
- `negative_prompt`
- `duration_s`
- `num_inference_steps`
- `guidance_scale`
- `seed`
- `format`
- `sample_rate`
- `composition_plan`
- `extra`

Backends must raise clear errors for unsupported fields when support is known.

## Model Registry

```python
from abstractmusic.model_capabilities import MusicModelCapabilitiesRegistry

registry = MusicModelCapabilitiesRegistry()
spec = registry.get("ACE-Step/acestep-v15-xl-turbo-diffusers")
```

The registry is metadata only. It must not silently change the configured provider or model.

Licence fields on a model spec:

- `license`: the licence name.
- `commercial_allowed`: `True` when the published licence lets any user use the model
  commercially without a separate agreement (MIT, Apache-2.0); `False` when some commercial use
  needs one (a revenue threshold, as in the Stability AI and MiniMax-Music3 community licences) or
  is forbidden (CC BY-NC); `None` when unknown (remote APIs).
- `license_conditions`: the conditions a licence attaches to use, when the registry records them
  (for example for `MiniMaxAI/MiniMax-Music3`); empty otherwise.
- `license_url` (in `spec.raw`): the licence text that governs, when recorded.

## MiniMax-Music3 Backend

```python
from abstractmusic import MusicManager
from abstractmusic.backends import MiniMaxMusic3Backend, MiniMaxMusic3BackendConfig

backend = MiniMaxMusic3Backend(config=MiniMaxMusic3BackendConfig(local_files_only=False))
music = MusicManager(backend=backend)
asset = music.generate_audio(
    "Upbeat indie pop, bright guitars, male vocal",
    lyrics="[verse]\nRunning down the empty street tonight\nNeon signs are burning bright\n"
    "[chorus]\nWe are the summer, we are the light\nNever coming down tonight",
    duration_s=15,
    seed=3,
)
```

`MiniMaxMusic3BackendConfig` fields (all optional):

| Field | Default | Meaning |
| --- | --- | --- |
| `model_id` | `MiniMaxAI/MiniMax-Music3` | Also accepts the aliases `minimax-music3`, `minimax`, `music3`, or a local directory laid out like the repository |
| `runtime` | `auto` | `auto`, `mlx`, or `torch` |
| `device` | `auto` | torch device: `auto`, `cuda`, `cuda:N`, `mps`, `cpu` (MLX always uses the Apple GPU) |
| `dtype` | `auto` | `auto`, `bfloat16` (language model, depth decoder and flow transformer; the condition encoder and vocoder stay float32), `float32`; `float16` is refused |
| `duration_s` | 30.0 | Default length of a generated song in seconds, at most 360 |
| `allow_early_end` | `False` | `True` lets the model end the song itself, so the result can be shorter than `duration_s` |
| `structure_fill` | `True` | Wrap short lyrics (fewer sung words than seconds, with room for an intro and an outro) unchanged in instrumental sections sized to the duration |
| `silence_after_song_end` | `True` | Fade to silence over 4 s (or the time left) from a persistent end-of-song signal more than 2 s before the end of the clip |
| `fade_out_s` | `None` | Fade-out at the end of a clip cut at the requested length: `None` = 1 s but never more than a quarter of the clip; an explicit value is used as given (0 = none) |
| `local_files_only` | `True` | Set `False` to allow the one-time download (about 28.6 GB) |
| `cache_dir`, `revision` | `None` | Hugging Face cache directory and revision |
| `memory_mode` | `auto` | `auto`, `resident`, or `staged`; `auto` is resident with at least 48 GiB of memory (MLX; torch on MPS or CPU, 96 GiB with a float32 language model) or a CUDA device reporting at least 30 GiB, staged otherwise or when the size is unknown |
| `num_inference_steps` | 30 | Flow-matching steps |
| `guidance_scale` | 1.5 | Autoregressive (prompt-adherence) guidance |
| `fm_guidance_scale` | 1.7 | Flow-matching guidance |
| `ar_top_k`, `ar_guidance_top_k` | 50, 50 | Sampling top-k |
| `ar_temperature` | 1.0 | Sampling temperature |
| `lm_bits` | `None` | `8` loads the language model with 8-bit weights (MLX runtime only) |
| `progress` | `None` | `progress(stage, done, total)` callback for the `ar`, `flow` and `vocoder` stages |

Request mapping: `prompt` is the music description (required); `lyrics` are the sung words with
section tags; `duration_s` (or `seconds`) is the length of the result; `seed` makes a run
repeatable (a random seed is drawn and reported when omitted); `num_inference_steps` and
`guidance_scale` override the config per request. Extra keywords: `allow_early_end`,
`structure_fill`, `silence_after_song_end`, `fade_out_s` (0 to the clip length),
`fm_guidance_scale`, `ar_guidance_top_k`, `ar_top_k`, `ar_temperature`, `depth_guidance_scale`,
`depth_top_k`, `depth_temperature`, `instrumental`, and the caption hints `bpm` (a whole number from
20 to 300; `119.6` is refused), `keyscale`, `timesignature` and `positive_styles`; `vocal_language`
(an ISO 639-1 code, optionally with a region such as `fr-FR` or `pt_BR`, or an English language
name) is written into the caption when lyrics are sung. An unknown keyword that names a sampling
setting is refused; a `negative_prompt`, a format other than `wav`, a `sample_rate` other than
44100, an unrecognised key, time signature or language, a bpm outside 20 to 300, and
`lyrics="auto"` sent directly to the backend are refused. What each hint writes into the caption
is listed in [MiniMax-Music3](minimax-music3.md#writing-the-description-and-the-lyrics).

Notes: before generation, the backend emits `MiniMaxMusic3Warning` (a `UserWarning` subclass in
`abstractmusic.backends.minimax_music3`, base class `abstractmusic.prompt_planner.MusicRequestWarning`,
with a `.code`) for lyrics too short, too long or empty for the duration, a voice asked for without
lyrics, lyrics dropped for an instrumental, a prompt that mentions an instrumental while lyrics are
given, and a prompt that disagrees with an explicit tempo, key, time signature or language. The text
planner adds its own notes (`MusicRequestWarning`): a caption with facts the request did not give,
lyrics written although none were requested, auto-lyrics requested but none returned. Notes are
delivered for every request, including identical ones, and follow Python's warning filters (with
warnings as errors, a note raises before generation). The backend's notes are kept in the result
metadata `notes` and their codes in `warnings`. See
[Notes before generation](minimax-music3.md#notes-before-generation).

Errors: `MiniMaxMusic3RequestError` (a subclass of `abstractmusic.prompt_planner.MusicRequestError`,
itself a `CapabilityNotSupportedError` and a `ValueError`) for a request the model cannot run as
asked (limits, unsupported or out-of-range values, reserved control text);
`MiniMaxMusic3RuntimeError` (an `AbstractMusicError`) for a generation that ran and failed
(non-finite values, no audio, out of memory, a runtime that cannot start on the requested device,
unreadable weight files); `OptionalDependencyMissingError` when no
runtime is installed; `AbstractMusicError` when the weights are not on the machine and downloads
are not allowed. Requests are validated, and the prompt's token budget checked, before any weights
load.

Metadata also carries `runtime_details` with `end_token_probability` (one value per generated
frame: the probability the model gave to ending the song there), `end_signal_frame` and
`end_signal_s` (the first point where that probability reached 0.5, or `None`): where the model
considered the song finished. The tail handling adds `structure_fill` (sections added),
`structure_fill_skipped` (why the fill was not applied), `lyrics_sent`, `song_ended_at_s`,
`end_fade_s`, `silenced_tail_s`, `fade_out_s` (applied) and `notes_after_run`, and the warning
codes `mostly_silent` and `end_signal_unreadable`;
see [Short lyrics and the end of the song](minimax-music3.md#short-lyrics-and-the-end-of-the-song).

`preload()` loads the weights; `unload()` releases them. One load, unload or generation of this
backend runs at a time per process, across backend instances; other calls wait. See
[MiniMax-Music3](minimax-music3.md) for usage guidance, measurements and the metadata each
generation returns.

Through AbstractCore, the plugin builds this backend from owner config keys (or environment
variables): `music_runtime` (`ABSTRACTMUSIC_RUNTIME`), `music_device` (`ABSTRACTMUSIC_DEVICE`),
`music_torch_dtype` (`ABSTRACTMUSIC_TORCH_DTYPE`), `music_memory_mode`
(`ABSTRACTMUSIC_MEMORY_MODE`), `music_duration_s` (`ABSTRACTMUSIC_DURATION_S`),
`music_num_inference_steps` (`ABSTRACTMUSIC_NUM_INFERENCE_STEPS`), `music_guidance_scale`
(`ABSTRACTMUSIC_GUIDANCE_SCALE`), `music_allow_early_end` (`ABSTRACTMUSIC_ALLOW_EARLY_END`),
`music_structure_fill` (`ABSTRACTMUSIC_STRUCTURE_FILL`), `music_silence_after_song_end`
(`ABSTRACTMUSIC_SILENCE_AFTER_SONG_END`), `music_fade_out_s` (`ABSTRACTMUSIC_FADE_OUT_S`), and
`music_lm_bits` (`ABSTRACTMUSIC_LM_BITS`). The plugin never downloads weights; discovery offers
the model once all of its component folders are in the cache. A host text planner follows the
same rule as above: without prompt enhancement it changes nothing but requested lyrics.

## CLI Output

`abstractmusic t2m` writes the audio to `--out` (default `out.wav` in the working directory), the
output path to stdout and, after every generation and for every backend, a one-line run summary to
stderr:

```text
run: backend=<backend id> model=<model id> runtime=<runtime> device=<device> dtype=<dtype> audio=<seconds>s@<rate>Hz/<channels>ch wall=<seconds>s memory_mode=<mode> ended_by_end_token=<yes|no> seed=<seed> timings[<stage>=<seconds>s, ...]
```

`runtime`, `memory_mode` (the mode that ran), `ended_by_end_token`, `seed`, `timings` and
`fallbacks` appear when the backend reports them; `device` and `dtype` read `unreported` when it
does not. The REPL prints the same line after each generation.

`--metadata-out PATH` also writes the run's metadata as strict JSON (NaN and infinity as `null`;
backend, model, device, dtype, seed, settings, timings, notes, warnings, and for `minimax-music3`
the caption sent and the end-of-song signal), for every backend; `--metadata-out auto` uses the
`--out` path with a `.json` suffix. The CLI then prints `metadata: <path>` on stderr. `--out` and
`--metadata-out` are checked before generating: missing directories are created, and a directory
path or an unwritable location is an error (exit 2). If the metadata cannot be written after the
audio was saved, the CLI warns and exits 0.

`--print-plan` prints the plan and, for `minimax-music3`, `Caption sent to the model:` and
`Lyrics sent to the model:` with the exact text, just before generation.

Lyrics: `--lyrics` reads the two characters `\n` as a line break; `--lyrics-file PATH` reads a
UTF-8 file, one sung line per line; a byte-order mark is ignored (pass one or the other:
`Pass either --lyrics or --lyrics-file, not both.`; an unreadable file stops with
`Could not read the lyrics file <path>: ...`, an empty one with
`The lyrics file <path> is empty: ...`).
`--duration`, when not given, is `$ABSTRACTMUSIC_DURATION_S` if set, otherwise 30 s for
`minimax-music3` and 10 s for every other engine.

For `minimax-music3`, before generating, the CLI prints on stderr the length it is about to render
and where it came from (`Generating 30 s with minimax-music3 (default; --duration to change).`,
`(--duration)` or `($ABSTRACTMUSIC_DURATION_S)`), then each request note once as `NOTE: ...`. A
note about the finished audio (the model ended the song early and the rest was silenced) is printed
after the run line. The REPL prints the same notes.

Errors are one line on stderr:

- A usage error exits with status 2 and prints `ERROR: <message> (see: abstractmusic <command>
  --help)` with the accepted forms: an unrecognised
  `--keyscale`, `--timesignature` or `--vocal-language`, a `--bpm` that is not a whole number from
  20 to 300, a `--fade-out` below 0 or longer than the duration, `--duration 0`, an unreadable or
  empty `--lyrics-file`, `--lyrics auto` with a non-English `--vocal-language`, an `--out` or
  `--metadata-out` that is a directory or cannot be written, and the model's own request limits
  (`MusicRequestError`). `--keyscale`, `--timesignature` and `--vocal-language` are
  checked before anything loads. For example:
  `ERROR: Unrecognised vocal language 'xx'; use an ISO 639-1 code (en, fr, pt, ja, optionally with a region such as fr-FR or pt_BR) or an English language name (French, Portuguese, Japanese). (see: abstractmusic t2m --help)`
- Another package error (`AbstractMusicError`) prints `ERROR: <message>` and exits with status 1;
  out of memory also exits 1, with a message that points to `--memory-mode staged`.
- Any other failure prints `ERROR: <Type>: <message> (rerun with --verbose for the traceback)` and
  exits with status 1.
- Ctrl-C exits with status 130 and no output.

Package errors live in `abstractmusic.errors`: `AbstractMusicError` (base),
`OptionalDependencyMissingError` (a backend's extra is not installed),
`BackendNotConfiguredError`, `CapabilityNotSupportedError` (the backend or model cannot run the
request as asked), and `UnknownModelError`. `abstractmusic.prompt_planner.MusicRequestError` (a
`CapabilityNotSupportedError` that is also a `ValueError`) marks a request value the package
refuses; `abstractmusic.prompt_planner.MusicRequestWarning` is the base class of request notes.

## Built-In Backend Kinds

- `acemusic`: default lightweight remote backend for the ACE Music hosted API. It requires a remote
  API key and can request WAV, MP3, or FLAC.
- `elevenlabs`: lightweight remote backend for ElevenLabs Music only. It requires
  `ELEVENLABS_API_KEY`, calls `/v1/music` and `/v1/music/plan`, and can request WAV or MP3. Voice
  and text-to-speech routes are intentionally not exposed here.
- `acestep`: local ACE-Step adapter for `AceStepPipeline`. Defaults to the official
  `ACE-Step/acestep-v15-xl-turbo-diffusers` checkpoint. Other trained AceStepPipeline-compatible
  checkpoints can be selected explicitly with `model_id`, but the packaged discovery catalog only
  surfaces reviewed entries.
- `diffusers`: generic Diffusers audio backend for compatible audio pipelines.
- `musicgen`: Transformers MusicGen adapter for `facebook/musicgen-small` (non-commercial).
- `stable-audio`: vendored Stable Audio Open Small adapter for
  `stabilityai/stable-audio-open-small` (gated, non-default, short clips).
- `stable-audio-3`: internal AbstractMusic runtime for `stabilityai/stable-audio-3-small-music`,
  `stabilityai/stable-audio-3-small-sfx` and tracked Medium support. Without a requested length,
  Small SFX produces 5 seconds and the music checkpoints 30 seconds. Uses Hugging Face weights/configs only; it does not import the
  upstream `stable_audio_3` package.
- `minimax-music3`: AbstractMusic-owned runtimes (MLX on Apple silicon; torch on CUDA, MPS, CPU)
  for `MiniMaxAI/MiniMax-Music3`: songs with sung vocals or instrumentals from lyrics and a
  description, up to 360 seconds, 44.1 kHz stereo WAV. Weights download only on explicit request.
  See [MiniMax-Music3](minimax-music3.md).
