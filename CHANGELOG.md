# Changelog

All notable changes to AbstractMusic will be documented in this file.

## [Unreleased]

## [0.1.18] - 2026-12-02

### Added

- `minimax-music3` backend (`abstractmusic:minimax-music3`; CLI `--backend minimax-music3`,
  aliases `minimax` and `music3`; Python `MiniMaxMusic3Backend` / `MiniMaxMusic3BackendConfig`)
  for `MiniMaxAI/MiniMax-Music3`: lyrics and a music description to a song with sung vocals, or an
  instrumental piece, up to 360 seconds, 44.1 kHz stereo WAV. Section tags (`[verse]`,
  `[chorus]`, `[bridge]`, ...) are normalized to the model's spelling and words sharing a line with
  a tag are kept. Explicit `--bpm`, `--keyscale`, `--timesignature`, `--style` and
  `--vocal-language` values are written into the description (`bpm is 92.`,
  `key is B flat, and scale is major.`, `The lyrics are sung in French.`) unless the prompt already
  states them; the tempo, key and style sentences follow the form of the model's reference
  caption. Requests are validated (5,000-token prompt budget, 360 s, no negative prompt,
  recognised key and time signature) before any weights load. The file is as long as the requested
  duration: the test suite checks every duration from 0.04 to 360 s to the sample, and on real
  weights MLX returned exactly 20, 30, 180 and 360 s (and 45, 60 and 90 s through the CLI) and
  torch on MPS 20, 30 and 45 s;
  `--allow-early-end` (Python: `allow_early_end=True`) lets the model end the song itself. On the
  CLI its duration defaults to 30 s, and the CLI states the length before generating
  (`Generating 30 s with minimax-music3 (default; --duration to change).`). Weights (about 28.6 GB,
  only the component folders) download only on explicit request. Measured on real weights, a
  requested key is followed in most cases (6 of 8 clips) and a requested tempo rarely (within 10%
  on 2 of 12), so `--bpm` is a hint and a note says so (`tempo_request_is_a_hint`); the guide lists what was measured and how to get close
  results. See [docs/minimax-music3.md](docs/minimax-music3.md).
- Notes before generation for MiniMax-Music3: lyrics too short, too long (a guidance threshold of
  3.5 sung words per second) or empty for the duration; a prompt that asks for a voice in explicit
  vocal words without lyrics; lyrics dropped for an instrumental; a prompt that mentions an
  instrumental while lyrics are given; a prompt that states a different tempo, key, time signature
  or language than an explicit option; a text planner's caption that states facts the request did
  not give, lyrics a planner wrote although none were requested (not sung), and auto-lyrics the
  planner did not return (instrumental). Notes are delivered for every request, including
  identical ones, and follow Python's warning filters. The CLI and REPL print each once as a `NOTE:`
  line; Python and AbstractCore callers receive `MiniMaxMusic3Warning` (a `UserWarning` with a
  `.code`, base class `abstractmusic.prompt_planner.MusicRequestWarning`); the metadata keeps
  `notes` and `warnings`.
- Two AbstractMusic-owned runtimes for it in the new `abstractmusic.runtimes.minimax_music3`
  package: MLX on Apple silicon and PyTorch on NVIDIA CUDA, Apple MPS, or CPU. No `diffusers`,
  `transformers`, or upstream inference code. Run on Apple silicon: MLX up to 360 s and torch on
  MPS at 20 and 30 s, both checked with speech recognition on the vocals, and torch on the CPU in
  one 8 s generation; NVIDIA CUDA, Linux and Windows have not been run. One load or
  generation runs at a time per process, across backend instances; a runtime used directly raises
  an error on a second concurrent call. Both runtimes share one precision rule (`--dtype bfloat16`
  sets the language model, depth decoder and flow transformer; the condition encoder and vocoder
  stay float32; a half-precision vocoder is refused). A longer request with the same seed and
  prompt starts with the same music. Measured on an Apple M5 Max with MLX, a 360 s request returns
  360.00 s in about 29 minutes with flat memory (34 GB peak).
- Extras `minimax-music3` (torch runtime: `torch>=2.3`, `numpy>=1.26.0`) and `minimax-music3-mlx`
  (MLX runtime, macOS arm64: `mlx>=0.24.2`, the oldest release with the attention call the runtime
  uses; 0.24.2 to 0.31.2 pass the runtime tests). The `local`, `apple`, `gpu`, `all-apple` and `all-gpu` profiles now include
  `tokenizers`, so they cover the torch runtime (and `apple`/`all-apple` the MLX runtime).
- Automatic memory mode (`memory_mode="auto"`, the default): resident with at least 48 GiB of
  memory (MLX; torch on MPS or CPU, 96 GiB when the language model runs in float32) or a CUDA device
  reporting at least 30 GiB (a nominal 32 GB card runs resident), staged otherwise or when the size
  is unknown. The reason, with the measured value and the threshold in GiB, is in the metadata.
- CLI flags `--runtime auto|mlx|torch`, `--memory-mode auto|resident|staged` (default `auto`) and
  `--allow-early-end`, and REPL commands `/runtime`, `/memory-mode` and `/early-end`; `--device`
  accepts `cuda:N` for this backend. `--verbose` prints its stage progress. The run line shows the
  memory mode that ran, and the metadata carries `memory_mode`, `memory_mode_requested`,
  `memory_mode_reason`, `requested_duration_s`, `runtime_duration_s` and `allow_early_end`.
- `--lyrics-file PATH` (t2m and repl) and REPL `/lyrics-file PATH` read lyrics from a UTF-8 file, one
  sung line per line (a byte-order mark is ignored; an empty file is refused); `--lyrics` and
  `/lyrics` read the two characters `\n` as a line break. REPL `/duration default` returns to the
  engine default.
- Handling of short lyrics and of the end of the clip for MiniMax-Music3, all on by default, none
  changing the length:
  - structure fill: lyrics with fewer sung words than seconds, leaving room for an intro and an
    outro (29 s after about 4.5 s per sung line), are kept together as one block exactly as
    written, with an `[intro]` before them and alternating `[instrumental]` and `[solo]` sections
    of about 15 s (rounded up to reach the duration, at most six) and an `[outro]` after them;
    beyond the cap the note says the song may end early. It is skipped when the lyrics already
    contain instrumental passages or an unclosed `[` (the latter with a short-lyrics note), and
    dropped, with `structure_fill_dropped_token_budget` and `lyrics_short_for_duration`, when it
    would exceed the token budget (`--no-structure-fill`, REPL `/structure-fill`, `structure_fill`, plugin
    `music_structure_fill`). Measured on an Apple M5 Max with MLX through the CLI defaults, three
    lines (19 words): at 90 s every line was sung once and the music ran to the end (1% of the
    clip under -45 dBFS); at 180 s every line was sung once and the model ended the song at
    148.6 s and 134.2 s, after which the rest was faded to silence. Three lines carry about 135 to
    150 s of music whatever is added; a full 180 s needs more lyrics;
  - silence after the end of the song: when the model's end-of-song signal persists more than 2 s
    before the end of the clip, the rest fades to silence over 4 s (or the time left), with a note
    after the run and the warning `mostly_silent` when over half the clip is silenced
    (`--no-silence-after-end`, `/silence-after-end`, `silence_after_song_end`,
    `music_silence_after_song_end`);
  - a fade at the cut, 1 s by default and never more than a quarter of the clip; explicit values
    are used as given (`--fade-out SECONDS`, 0 = none; `/fade-out`, `fade_out_s`,
    `music_fade_out_s`).
  The REPL switches take effect on the next run without reloading the model. New metadata:
  `structure_fill`, `structure_fill_skipped`, `lyrics_sent`, `song_ended_at_s`, `end_fade_s`,
  `silenced_tail_s`, `fade_out_s`, `notes_after_run`; new note and warning codes
  `lyrics_short_structure_filled`, `structure_fill_dropped_token_budget`,
  `song_ended_before_duration`, `mostly_silent`, `end_signal_unreadable`.
- `t2m --metadata-out PATH` (or `--metadata-out auto`: the `--out` path with `.json`) writes the
  run's metadata as strict JSON for every backend and prints `metadata: <path>` on stderr; `--out`
  and `--metadata-out` are checked before generating (missing directories created; a directory or
  unwritable path exits 2), and a metadata write failure after the audio is saved only warns.
- `--print-plan` with MiniMax-Music3 prints `Caption sent to the model:` and
  `Lyrics sent to the model:` with the exact text, just before generation.
- MiniMax-Music3 metadata records where the model considered the song finished:
  `runtime_details.end_token_probability` (one value per generated frame), `end_signal_frame` and
  `end_signal_s` (the first point where that probability reached 0.5, or null).
- A structured-caption planner target for MiniMax-Music3. Without `--enhance-prompt`, a text
  planner never changes what the model receives except to write lyrics requested with
  `--auto-lyrics`; with it, the user's prompt is kept verbatim at the start of the model's
  `Global Metadata` / `Vocal Details` / `Arrangement` caption and the planner's descriptive wording
  follows. The planner's wording is discarded, with a note, when the backend recognises a tempo, key,
  time signature or language the user did not give or a contradiction with the lyrics or the
  instrumental request (wording it does not recognise can still imply them). The same rules apply
  to a plan made without naming the backend and compiled for MiniMax-Music3 later; planner fields
  that are not text are dropped with a note. The metadata records `caption_planner_enhanced` and
  the exact `caption` sent. A prompt already in that layout is kept as written. In Python,
  `lyrics="auto"` or `auto_lyrics=True` runs the planning step even with planning off (the word is
  never sung; a direct backend call with `lyrics="auto"` is refused).
- The CLI prints a one-line run summary on stderr after every `t2m` generation, for every backend
  (backend, model, runtime, device, dtype, audio length, sample rate, channels, wall time, seed,
  stage timings); the REPL prints it after each generation. stdout still carries only the output
  path.
- Registry: model records can carry `license_conditions` and `license_url`
  (`MusicModelSpec.license_conditions`); the MiniMax-Music3 record lists its licence conditions.
- AbstractCore plugin: MiniMax-Music3 discovery and generation, configured with `music_runtime`,
  `music_memory_mode` and `music_lm_bits` (and their `ABSTRACTMUSIC_*` variables) alongside the
  existing keys. The plugin never downloads its weights, and discovery reports an incomplete
  download as not runnable.

### Changed

- Explicit lyrics are kept when the prompt merely mentions "instrumental" or "no vocals" (the plan
  records `prompt_mentions_instrumental_explicit_lyrics_kept`); only `instrumental=True`, missing
  lyrics, or an instrumental marker select instrumental output. This applies to every backend.
- The text planner keeps the prompt's line breaks (spaces within a line and repeated blank lines
  are still collapsed), with the planner off and with the deterministic planner.
- `--download` / `--no-download` now defaults to "not said": each backend applies its own default.
  Other backends behave as before (downloads allowed unless an offline variable is set);
  `minimax-music3` downloads only with an explicit `--download`.
- `commercial_allowed` in the registry has one documented meaning: any user may use the model
  commercially under its published licence without a separate agreement.
- The `local`, `apple`, `gpu`, `all-apple` and `all-gpu` profiles require `torch>=2.3` (was 2.0),
  `numpy>=1.26.0` and `safetensors>=0.7.0`, and `apple`/`all-apple` `mlx>=0.24.2`; older torch
  releases fail with NumPy 2 and have no bfloat16 on MPS. The
  single-backend extras of the other engines keep their floors.
- `--duration` without a value: `$ABSTRACTMUSIC_DURATION_S` when set, otherwise 30 s for
  `minimax-music3` and 10 s for every other engine (as before).
- CLI argument checks for every backend: `--bpm` must be a whole number from 20 to 300,
  `--timesignature` must look like 4, 3 or 6/8, and `--duration` must be positive; invalid values
  stop with one `ERROR:` line naming the accepted values and exit status 2. Out-of-memory failures
  print one line pointing to the next step.
- When both lyrics and `--instrumental` are requested, the instrumental request wins and a note
  says the lyrics are not sung.
- Explicit `--bpm`, `--keyscale`, `--timesignature` and `--vocal-language` values are always written
  into the MiniMax-Music3 caption; they are skipped only when the prompt states the same value in a
  recognised form (`92 bpm`, `in the key of A minor`, `3/4 time`, `sung in French`, ...). An
  instrumental request always ends the caption with `Instrumental, no vocals.`.
- `--vocal-language` accepts ISO 639-1 codes, codes with a region (`fr-FR`, `pt_BR`) and English
  language names; anything else is refused. `--keyscale`, `--timesignature` and `--vocal-language`
  are checked before anything loads. A refused request value raises `MusicRequestError` (in
  `abstractmusic.prompt_planner`, a package error that is also a `ValueError`; the MiniMax-Music3
  request error derives from it) and the CLI exits with status 2 with one line ending in
  `(see: abstractmusic <command> --help)`, as every CLI usage error does. Other unexpected CLI
  failures
  print `ERROR: <Type>: <message> (rerun with --verbose for the traceback)` and exit 1; Ctrl-C
  exits 130 with no output. `--out` help states its default (`out.wav`).
- `--lyrics auto` with a non-English `--vocal-language` is refused for `minimax-music3` (the
  built-in lyric templates are English only).

### Fixed

- `MusicManager.generate_audio(..., instrumental=True)` reaches the backend when planning is off
  (`acemusic`, `elevenlabs` and `minimax-music3` read it); it previously reached only the planner.

## [0.1.17] - 2026-10-17

### Fixed

- `abstractmusic` no longer stops with `UnicodeEncodeError` when its output is piped or
  redirected on Windows; a character the code page lacks is written as `?`.

## [0.1.16] - 2026-10-05

### Fixed

- AbstractCore plugin: a request's `model` now selects the Stable Audio 3 checkpoint, so the
  sound-effect route (`stabilityai/stable-audio-3-small-sfx`) runs the SFX checkpoint instead of
  the configured or default music checkpoint. One checkpoint stays loaded; switching unloads the
  previous one.
- Sound effects (`task="text_to_audio"`) last 5 seconds when no length is requested (they were
  30 seconds), and their prompt skips the music text planner. Music keeps 30 seconds.

### Added

- `seconds` request argument (same value as `duration_s`; conflicting or non-positive values are
  refused) and a `generate(prompt, task=..., **kwargs)` entry point on the plugin capability so
  AbstractCore hands over the task.
- Stable Audio 3 checkpoints carry a default length (`default_duration_s`: 5 s for Small SFX,
  30 s for Small Music and Medium); `StableAudio3BackendConfig.duration_s` defaults to it.

## [0.1.15] - 2026-08-04

### Fixed

- The deterministic prompt planner no longer forces template caption expansion for
  arcade/game-music style prompts. Expansion now happens only when requested
  (`--enhance-prompt`) or required by an opted-in feature (long-form structure maps,
  auto-lyrics). Controlled A/B generations showed the long template captions reliably
  degrade the guided ACE-Step XL checkpoints — sometimes into unpitched noise-sweep
  output — while the same seeds with the raw prompt generate music; the profile's
  bpm/keyscale/timesignature hints were tested separately and are harmless. The
  guidance-distilled turbo checkpoint tolerates the expanded captions and can benefit
  from them, so pass `--enhance-prompt` explicitly to keep the previous behavior there.
- Caption rendering is now checkpoint-aware. Registry entries can declare
  `caption_sensitive`; for those checkpoints the planner renders feature-driven captions
  (long-form structure maps, auto-lyrics) compactly — the user's prompt plus the section
  map, none of the template prose — and records a
  `compact_caption_for_caption_sensitive_model` provenance warning. An explicit
  `--enhance-prompt` still applies the full expansion, with a warning. The two XL
  Diffusers checkpoints are marked sensitive; at 60 s the full-bundle, compact, and raw
  configurations all passed the automated quality-gate set on XL SFT, but the full-bundle
  control later failed a listening review with a double-time opening the gates cannot
  measure — reinforcing the compact default. Injected LLM planners
  keep authority over their captions; a long planner caption aimed at a caption-sensitive
  checkpoint is recorded as `long_planner_caption_on_caption_sensitive_model` in plan
  provenance. Caption-policy warnings print to stderr even without `--print-plan`.
- Corrected the catalog status of `ACE-Step/Ace-Step1.5`, `ACE-Step/acestep-v15-base`, and
  `ACE-Step/acestep-v15-sft`. These official checkpoints are published in the native ACE-Step
  transformers repository layout (no Diffusers `model_index.json`) and cannot be loaded by the
  `acestep` backend's `AceStepPipeline`; they were previously labelled pipeline-compatible.
  They remain in the catalog as `incompatible-native-runtime-layout` and are no longer offered
  as runnable by discovery, even when their weights are cached locally — including when one of
  them is set as `music_model_id` for the generic diffusers route.
- Selecting an incompatible checkpoint explicitly now fails fast with an error naming the
  loadable Diffusers-layout alternatives, instead of surfacing a misleading network error from
  `from_pretrained`. When the only cached ACE-Step weights are an incompatible checkpoint,
  `provider_details(...)` reports `no-loadable-weights` and names it, rather than claiming no
  weights exist.

### Added

- `abstractmusic.audio_analysis.is_probably_noise_texture(...)`: a warning-grade screen for
  the wind/whoosh collapse signature — non-silent audio with no percussive transients, a
  static spectral envelope, and little harmonic variety — which the existing validity and
  repetition checks do not catch. It flagged every listening-confirmed noise-sweep artifact
  in the validation corpus while sparing all musical files; thresholds are fitted to that
  corpus, so treat a flag as a signal to review rather than proof. The `acestep` backend now
  reports it as `audio_stats.probably_noise_texture` in generation metadata.
- `abstractmusic.audio_analysis.evaluate_music_quality_gates(candidate, reference)`: the
  canonical validation gate set (validity, noise texture, collapse, pitch variety, reference
  floor, repetition) that the packaged model registry's validation notes refer to. The gate set
  does not measure tempo stability: a listening review found a 60-second generation with a
  double-time opening that passed every gate.
- `abstractmusic.audio_analysis.inspect_tempo_trajectory_file/bytes(...)`: a diagnostic
  windowed beat-period trajectory (opening vs steady tempo, plateau detection) for inspecting
  rhythm defects. Its `has_probably_double_time_opening` flag is experimental — fitted to a
  single listening-confirmed failure — and is deliberately not part of the canonical gate set.
- Registered the official Diffusers-layout XL checkpoints `ACE-Step/acestep-v15-xl-sft-diffusers`
  and `ACE-Step/acestep-v15-xl-base-diffusers` under the `acestep` backend. They are not
  guidance-distilled: AbstractMusic applies the model card's recommended
  `num_inference_steps=50` and `guidance_scale=7.0` by default for non-turbo variants. The
  8-step XL Turbo checkpoint remains the default and recommended model.

## [0.1.14] - 2026-08-03

### Changed

- Made AbstractCore music discovery cold-start cheap. `available_providers`, `list_models`,
  `list_provider_models`, and `capability_catalog` no longer import `torch`, `transformers`, or
  `diffusers`: a full `capability_catalog(task="text_to_music")` went from ~6-30s and ~3800 loaded
  modules to ~0.03s and ~190 modules.
- Local provider availability is now answered from the filesystem: a provider is reported when its
  optional runtime is installed **and** at least one of its models already has weights in the
  Hugging Face cache. `list_models` reports the models that can run now, each with
  `metadata.cached`.
- Remote provider availability is now measured instead of assumed. Providers with an API key
  configured are probed concurrently, in a single round bounded by a 5s deadline; a provider whose
  API rejects the key or does not answer is no longer reported as available. An unresponsive
  provider costs that deadline once, not once per discovery call, and never accumulates threads.
- ACE-Step runtime detection checks whether the installed `diffusers` ships the ACE-Step pipeline by
  inspecting the package on disk. This is correct for pre-releases, editable installs, and source
  checkouts.

### Compatibility

- Discovery results are narrower than in 0.1.13. `available_providers(...)` and `list_models(...)`
  now omit local providers whose weights are not downloaded and remote providers that do not answer,
  where previously they were listed as available. If you relied on those methods for the full
  catalog, use `provider_details(...)`, or read the packaged registry through
  `MusicModelCapabilitiesRegistry`, which is unchanged and still lists every known model.

### Added

- `provider_details(task=...)` on the capability, also included in `capability_catalog(...)`. It
  reports every known provider with `usable` plus the reason it is not — rejected credentials, an
  uninstalled extra, or weights that have not been downloaded — along with its full model catalog
  and which of those models are cached. `available_providers(...)` stays limited to runnable
  providers, so an empty list is no longer a dead end. (Addresses backlog 0087.)
- `abstractmusic.availability`: a stdlib-only module for Hugging Face cache-presence checks
  (`hf_cache_root`, `is_model_cached`, `cached_model_ids`) and bounded parallel endpoint probes
  (`RemoteEndpoint`, `probe_endpoints`). It mirrors `huggingface_hub`'s own cache-root precedence so
  discovery looks exactly where the loader will look, without adding a dependency. Presence honours
  the checked-out revision and shard index files, so a half-downloaded checkpoint is not reported as
  ready; leftover `.incomplete` blobs, which `huggingface_hub` keeps for resuming, do not hide an
  otherwise complete model.
- `health_endpoint()` on `AceMusicBackendConfig` and `ElevenLabsMusicBackendConfig`, so each remote
  backend owns the endpoint and auth header used to check that it is answering.

## [0.1.13] - 2026-06-03

### Changed

- Added route-specific audio generation registry coverage so music output and sound-effects output can be selected independently by hosts.
- Tightened Stable Audio model capability metadata and plugin discovery tests for the separated `output.music` and `output.sound` routes.

## [0.1.12] - 2026-05-23

### Changed

- Collapsed the public ACE-Step surface to a single `acestep` backend backed by the package-owned
  `AceStepPipeline` adapter and removed the old `acestep-v15` / `acestep-diffusers` backend split.
- Removed vendored ACE-Step v1.5 model/runtime code from the package and kept local ACE-Step
  execution on Hugging Face weights plus AbstractMusic-owned orchestration only.
- Reduced the packaged ACE-Step discovery catalog to reviewed official checkpoints under the public
  `acestep` backend and stopped surfacing unreviewed community conversions in the default model
  registry.
- Made AbstractCore music discovery report backend-oriented provider ids and only return
  providers/models whose runtime is actually usable in the current environment.

### Docs

- Updated README, getting-started, API, models, troubleshooting, backlog overview, and
  `llms-full.txt` for the single-backend ACE-Step contract and truthful discovery behavior.
- Repaired the AI-readable docs index link to `ACKNOWLEDGMENTS.md`.

## [0.1.11] - 2026-05-21

### Changed

- `stable-audio` no longer requires installing `stable-audio-tools`; AbstractMusic now vendors the minimal `stable-audio-tools==0.0.19` model code for Stable Audio Open Small.

### Docs

- Added Stable Audio 3 Small SFX and Stable Audio Open Small SFX examples to `README.md` and `docs/getting-started.md`.

## [0.1.10] - 2026-05-21

### Added

- Exposed `positive_styles` / `negative_styles` in the AbstractCore plugin operation schema so hosts can discover and pass style tags.

## [0.1.9] - 2026-05-21

### Added

- Added provider-neutral style tags: CLI `--style/--negative-style` and REPL `/style` + `/negative-style`.
- Added `stabilityai/stable-audio-3-small-sfx` to the Stable Audio 3 backend and packaged model registry.

### Changed

- AbstractCore host text-planner schema now allows `positive_styles` / `negative_styles` in structured plans.

### Docs

- Documented style tags, instruments, and vocal-trait prompting in `docs/repl.md`, `docs/api.md`, and `docs/faq.md`.
- Added Stable Audio 3 Small SFX to `docs/models.md`.

## [0.1.8] - 2026-05-21

### Added

- Added `abstractmusic cli` as an alias for launching the interactive REPL.
- Added REPL discovery commands: `/status` and `/engines`.
- Added a download/offline toggle: CLI `--download/--no-download` and REPL `/download on|off`.

### Changed

- REPL `/model <id>` now auto-switches the engine when the model is known in the packaged registry,
  and auto-clamps duration when a model has a declared max duration.
- REPL `/models` output is now an aligned table grouped by engine for readability.
- CLI default models are now sourced from the packaged model registry (via `default_for_backend`)
  instead of hardcoded mappings.

### Docs

- Added a dedicated REPL guide (`docs/repl.md`) and linked it from the docs index and MkDocs nav.
- Refreshed backlog lifecycle state (moved completed/deprecated items) and expanded `llms-full.txt`
  to include ADR and backlog overview content for tool-friendly ingest.

## [0.1.7] - 2026-05-21

### Added

- Exposed a Core-friendly music residency surface (`load_resident_model`, `list_loaded_models`,
  `list_resident_models`, `unload_resident_model`) for local backends, with best-effort backend
  `preload()` / `unload()` hooks.

### Changed

- Expanded the ACE-Step Diffusers model registry with additional community Diffusers conversions
  (Runware) so users can test smaller/alternate DiT variants via `--model-id`.
- ACE-Step Diffusers now advertises and forwards `guidance_scale` when provided.

### Docs

- Documented the residency surface and community ACE-Step Diffusers conversions.

## [0.1.6] - 2026-05-21

### Added

- Added an AbstractCore plugin backend for Stable Audio Open Small (`abstractmusic:stable-audio`)
  so discovery/catalog routing matches the advertised optional backend.

### Changed

- ACE Music requests use `<prompt>...</prompt>` tagged mode by default for more reliable duration
  behavior.

### Fixed

- ACE Music WAV responses are trimmed/padded to the requested duration when the remote API returns
  a mismatched length.

## [0.1.5] - 2026-05-21

### Added

- Added a stdlib-only `elevenlabs` remote backend scoped to ElevenLabs Music endpoints, with
  composition-plan request support and AbstractCore plugin registration.
- Added an explicit `stable-audio-3` local backend for `stabilityai/stable-audio-3-small-music`
  using AbstractMusic-owned runtime code and Hugging Face weights/configs only.

### Changed

- Added a provider-neutral `MusicCompositionPlan` request path so host text planners can hand
  structured music intent to compatible backends without coupling planning to transport code.
- Kept Stable Audio 3 behind its own optional extra and excluded upstream Stable Audio runtime
  packages, Flash-Attn, audio codec libraries, UI, training, LoRA, and local-checkout paths from
  that minimal dependency profile.

## [0.1.4] - 2026-05-21

### Added

- Added a stdlib-only `acemusic` remote backend for ACE Music-compatible hosted text-to-music APIs.
- Added `remote` as a no-op optional extra and expanded `all-apple` / `all-gpu` profiles to include
  supported local runtime dependency groups.

### Changed

- Changed the CLI and AbstractCore plugin default backend to lightweight remote generation
  (`acemusic`) so `pip install abstractmusic` remains remote-capable without local ML libraries.
- Standardized ACE Music remote configuration on `ACEMUSIC_API_KEY` and `ACEMUSIC_BASE_URL`.
- Documented that Suno is not included as a default backend until an official stable API contract is
  available; OpenAI and Anthropic are not treated as music-generation providers.

## [0.1.3] - 2026-05-21

### Added

- Added a MkDocs documentation build and GitHub Pages deployment path to the release workflow.
- Added release rehearsal support for manually dispatched releases, including explicit publish
  confirmation before PyPI publication.
- Added AI-readable documentation indexes with `llms.txt` and `llms-full.txt`.
- Added troubleshooting and release-process documentation for installation, local runtime,
  Apple/MPS, Stable Audio, and publishing workflows.
- Added Dependabot configuration for GitHub Actions and Python dependency maintenance.

### Changed

- Documented the AbstractMusic text-planning boundary, including deterministic fallback planning
  and host-injected planning services.
- Documented the default ACE-Step Diffusers backend as the package-owned `acestep` route, with
  Hugging Face model weights allowed and external ACE-Step source/runtime code excluded.
- Documented Apple MPS dtype behavior for ACE-Step Diffusers, preferring stable MPS dtypes before
  CPU fallback.

### Fixed

- Made Python 3.10 test metadata compatible by using `tomli` where `tomllib` is unavailable.
- Hardened release validation to refuse duplicate PyPI versions before publishing.

## [0.1.2] - 2026-05-08

### Added

- Added GitHub Actions CI for Python 3.10 through 3.12 with pytest and package
  build checks.
- Added a trusted-publishing release workflow for tagged or manually dispatched
  releases, including version/changelog validation, distribution artifacts,
  PyPI publication, and GitHub Release creation.
- Added an AbstractMusic GitHub bug report template.

### Changed

- Moved the package version source to `abstractmusic._version` so release
  validation and packaging metadata use the same lightweight version module.

## [0.1.1] - 2026-05-08

### Added

- Added framework-wide install-profile aliases:
  `abstractmusic[apple]`, `abstractmusic[gpu]`,
  `abstractmusic[all-apple]`, and `abstractmusic[all-gpu]`.

### Notes

- AbstractMusic is currently local-first and already installs its ACE-Step
  runtime stack in the base package. The new extras are no-op compatibility
  aliases so Core, Gateway, and root aggregate profiles can cascade cleanly.

## [0.1.0] - 2026-02-12

### Added

- Initial local music/audio generation package with native AbstractCore
  capability plugin integration.
