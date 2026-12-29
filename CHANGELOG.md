# Changelog

All notable changes to AbstractMusic will be documented in this file.

## [0.8.0] - 2026-12-29

Every result names the model that ran and who named it, every refusal names who named the
refused value and which field or key, and the capabilities registry is parsed once per process.

### Changed

- Every result names the model that ran and who named it. `MusicManager.generate_audio` sets
  `model_id` (the backend's capabilities' id, the one a named model is checked against; a backend
  reporting no capabilities gets the caller's model or its own `model_id` / `model` key) and
  `model_id_source`, in the vocabulary `duration_source` and `format_source` already use:
  `request` (this call named the model: `MusicManager(model_id=...)`, the CLI's `--model-id` or a
  checkpoint alias, the web UI's model, the plugin's `model=`), `host_config` (a host
  configuration key did: the plugin's `music_model_id`, a per-backend key,
  `music_acemusic_model` / `music_elevenlabs_model`, or an injected backend) or `backend_default`
  (nothing above the backend did; it ran the model it was built with). The key is the manager's:
  a backend does not report it, and a value a backend writes under it is not what the result
  says. A backend whose reported `model_id` differs from the model its capabilities declare ran
  a model it does not declare: an `AbstractMusicError`, never a relabelled result. The plugin
  derives `model_id_source` and `settings_sources["model_id"]` from one origin, and a blank
  `model=""` names no model.
- ACE-Step API backend: `model_id` is the id the backend runs by (its capabilities': the
  configured `model`, or `acemusic/ace-step-api` when none or `"auto"` is configured); the
  checkpoint the server says made the audio is `served_model_id` (None when the response named
  none).
- Refusals carry the whole contract. `MusicRequestError` and `CapabilityNotSupportedError` carry
  `named_by` (`request`, or `host` when the raiser says so) and `named_by_source` (the request
  field or host key refused) beside `request_refused`; `MusicConfigError` carries
  `named_by_source` (the key). `decide_request` refusals name their field
  (`RequestDecision.refusals` are `Refusal` strings with `.field`; `refusal_error()` is the error
  the manager raises). The plugin names `task`, `model`, `duration_s` / `seconds`, `format`, a
  `music_*` key sent as a request field, `music_model_id` / `music_<backend>_model_id` (a
  configured model this backend does not run), `music_duration_s` / the per-backend key (a
  configured length the model cannot make, also when the backend's own configuration refuses it
  and that is the one host key set), and `music_backend` / `capabilities_preferred_backends` /
  `preferred_backends` (an unresolved preference); a refusal about a field the request sent under
  an alias names the key the request used (`seconds` for `duration_s`, `model_id` for `model`).
  A residency load's failure record carries `named_by_source` too.
- AbstractCore plugin residency records (`load_resident_model`, `unload_resident_model`,
  `list_loaded_models`) carry the model's own task when the request names none, resolved by the
  manager's rule (`text_to_audio` for MOSS-SoundEffect, also for a model that is not loaded),
  and `None` when the model has no single own task or is unknown here; `unload` of a model that
  is not loaded answered `text_to_music` whatever the model, and a remote (stateless) load record
  answered `""`.
- The packaged capabilities registry is parsed once per process. The AbstractCore plugin's
  discovery (`list_operations`, `list_models`, the Diffusers formats), `MusicManager`, the text
  planner, the CLI and the ACE-Step / Diffusers backends read it through `default_registry()`
  (cached) instead of constructing `MusicModelCapabilitiesRegistry()` per call: ten
  `list_operations()` calls across the registered capabilities went from 0.50 s and 22 parses of
  the 462-model asset to 0.023 s and one (0.002 s warm) on an M5 Max.

### Migrating from 0.7.x

- `CapabilityNotSupportedError`, `MusicRequestError` and `MusicConfigError` take keyword-only
  arguments beyond the message: a subclass calling `super().__init__(message, x)` must pass
  `named_by=` / `named_by_source=` by keyword.
- A backend's metadata read directly (`backend.generate_audio(...)`) no longer carries
  `model_id_source`: `MusicManager` writes it. Through the manager nothing changes but the
  vocabulary, now `request` / `host_config` / `backend_default` on every backend (MiniMax-Music3
  wrote `configured` or the reason its default was chosen, the ACE-Step API backend `response` /
  `request` / `unstated`, ElevenLabs `request`; the other backends wrote nothing, and through
  AbstractCore a MOSS-SoundEffect result reported `model_id: None, model_id_source: None`).
- `RequestDecision.refusals` items are `Refusal` objects: still `str` (every string operation
  and comparison holds), with a `.field` naming the request field.
- ACE-Step API backend: read the checkpoint the server reported from `served_model_id`;
  `model_id` is the id the backend runs by (`acemusic/ace-step-api` unless `model` is configured).
- A backend whose reported `model_id` differs from its declared capabilities' `model_id` now
  raises `AbstractMusicError` from `MusicManager.generate_audio` (a third-party backend must
  report the model it declares, or report none and let the manager name it).
- Through AbstractCore, refusals that answered `"named_by": null, "named_by_source": null` now
  name `request` / `host` and the field or key.

## [0.7.1] - 2026-12-29

The AbstractCore plugin applies the manager's task rule to a request that names no task.

### Changed

- `MusicManager.resolved_task(task=None)`: `(task, source)` a request runs on the backend's model,
  the rule `generate_audio` applies (the named task; none named: `text_to_music` when the model lists
  it, else its only task), for callers that must know the task before the call.
- AbstractCore plugin: a request that names no task runs the model's own task, and the plugin's own
  decisions follow it. A sound-effect-only model (MOSS-SoundEffect) named without a task gets no music
  text planning (the prompt reaches the model as written, as for `task="text_to_audio"`), the load
  note and `list_loaded_models` record `text_to_audio`, and `load_resident_model` without a task
  records the loaded model's own task instead of `text_to_music`, and an artifact the plugin stores
  through a host's artifact store is tagged with the task that ran (it was tagged `text2music`
  whatever ran; `MusicManager` already tagged its own stored assets with the task). Pairs with
  AbstractCore 2.45.0, which hands the plugin no task when the request names none.

## [0.7.0] - 2026-12-26

A sound-effect model under a permissive licence, on the package's own runtime.

### Added

- `moss-soundeffect` backend (`abstractmusic:moss-soundeffect`; aliases `moss`, `sfx`): sound
  effects from a description in English or Chinese with an optional negative prompt and a guidance
  scale, 0.1 to 30 s at 48 kHz mono, exactly the requested length, from
  `OpenMOSS-Team/MOSS-SoundEffect-v2.0` (Apache-2.0) on AbstractMusic's own PyTorch runtime
  (`abstractmusic.runtimes.moss_soundeffect`: CUDA, Apple MPS, CPU; numpy, torch, safetensors,
  tokenizers and huggingface_hub only, no Diffusers, Transformers or upstream code). Extra
  `abstractmusic[moss-soundeffect]`; the 11.23 GB download (eleven files) happens only with
  `--download`. The runtime was checked against the reference pipeline network by network and end
  to end in float32, and smoke-validated on Apple MPS in bfloat16 (3 to 30 s clips, about a minute
  of compute per clip at the default 100 steps, 6.6 GB resident). Exposed on every surface: CLI
  (`--backend moss-soundeffect`, `--negative`, `--guidance-scale`, `--steps`, `--shift`), REPL,
  web UI, `MusicManager` and the AbstractCore plugin (`text_to_audio`, priority 12, host keys
  `music_moss_*`, declared download). Registry record `OpenMOSS-Team/MOSS-SoundEffect-v2.0` with
  measured runtime figures; guide at `docs/moss-soundeffect.md`.
- `abstractmusic.runtimes.torch_qwen3`: the Qwen3 decoder the ACE-Step 1.5 and MOSS-SoundEffect
  runtimes share (`acestep15.torch_modules` re-exports it; nothing changes for callers).
  `torch_common.MappingReader` reads parameter plans from an in-memory state dict.

## [0.6.2] - 2026-12-25

Fixes from an adversarial review of the AbstractCore integration; AbstractCore's own fixes from the
same review ship in its next release.

### Fixed

- Cantonese: `yue` (and the name `Cantonese`) is a language code the registry lists for ACE-Step 1.5
  and `decide_request`, `language_code` and the CLI accept; it was refused as "not an ISO 639-1
  code" although the backend sings it. A capability block's vocal-language values are ISO 639-1
  codes or `yue` (`LANGUAGE_CODES_WITHOUT_ISO_639_1`).
- AbstractCore plugin: a `seconds` value that does not parse is a request refusal
  (`MusicRequestError`, 400 on the server), not a `ValueError` (500).
- AbstractCore plugin: a host-configured length (`music_duration_s` or the per-backend key) that
  the selected model cannot make is refused naming the key (`MusicConfigError`, 409 on the server)
  before the backend runs; the request's own length is checked as before.
- AbstractCore plugin: `lyrics_to_music` is listed for every model whose capability block has a
  native lyrics input (`MusicModelSpec.effective_tasks`), so `list_models(task="lyrics_to_music")`
  and `list_operations` agree with what the models do; only the models whose `tasks` named it
  were listed.
- AbstractCore plugin: the `acestep` backend reads `music_guidance_scale` and
  `music_acestep_guidance_scale` like the other backends; the key was dropped.
- AbstractCore plugin: a host configuration key sent as a request field (`music_duration_s=20`) is
  refused by name before any model loads, instead of reaching the backend as an unread extra.
- AbstractCore plugin: the generic Diffusers capability refuses lyrics (its block has no lyrics
  input) instead of folding them into the prompt.
- `request_parameter_schema`: `seed` carries the models' bounds, and only where a model takes it;
  vocal-language codes are named in the description rather than enforced as an `enum`, since a
  language name is accepted too.
- `OptionalDependencyMissingError` carries `dependency_missing = True`, the contract a host reads
  (AbstractCore answers 501, "not part of this install").

## [0.6.1] - 2026-12-25

### Changed

- AbstractCore plugin: each operation's `parameter_schema` (`list_operations`, `capability_catalog`)
  is derived from the capability blocks of the models that do the task, through the new
  `abstractmusic.capabilities.request_parameter_schema`. A field appears when a model takes it,
  with its range, listed values and the registry's note: `bpm`, `keyscale`, `timesignature`,
  `vocal_language`, `composition_plan`, `negative_prompt`, `allow_early_end` and `fade_out_s` are
  offered where they apply, and `negative_styles` only where a model has a channel for it. One
  static schema per backend listed neither the typed fields nor the refusals.

## [0.6.0] - 2026-12-25

Every engine declared once (`abstractmusic.engines.ENGINES`) and read by every surface, and two
fixes seen while generating through AbstractCore: the host's configured length is honoured, and
a text planner's invented values no longer fail a request.

### Changed

- One engine table. `abstractmusic.engines.ENGINES` declares each engine once (name, aliases,
  checkpoint aliases, backend and config classes, install extra and runtime imports, credentials,
  download policy, default-model rule, AbstractCore config prefix, the CLI options it reads and
  their config fields); the CLI, the REPL, the web UI, the AbstractCore plugin, the registry's
  runnable kinds and `abstractmusic.backends` read it. The command line, its refusals and the
  built backends are unchanged. Adding an engine is one `EngineSpec` plus its backend module.
- `HeartMuLaBackendConfig(memory_mode="auto")` is accepted and means `resident`, as the CLI's
  `--memory-mode auto` already did for this engine.

### Fixed

- AbstractCore plugin: a host-configured length (`music_duration_s`, or the per-backend key such
  as `music_acestep15_duration_s`) is the length of a request that names none, recorded as
  `duration_source: host_config`; the model's own default applies only when neither the request
  nor the host configuration gives one. The key was parsed before but the registry default
  overrode it.
- Text planner: a vocal language, bpm, key or time signature the planner wrote that the models
  do not take (a voice description as the language, "fast" as a bpm) is dropped at the planner
  boundary with the warning `planner_field_not_recognised`, instead of failing the request in
  the backend's own check. A planner's vocal language is not sent for an instrumental request.

## [0.5.0] - 2026-12-24

A local web page to try every model (`abstractmusic webui`); style words, the instrumental switch,
tempo, key and time signature as typed fields of `AudioGenerationRequest`; and composition plans
on every song model: as written on ElevenLabs, rendered into section-tagged lyrics, styles and the
length on ACE-Step 1.5, HeartMuLa, MiniMax-Music3 and the ACE-Step XL checkpoints.

### Added

- `abstractmusic webui` (`--host`, `--port`, `--no-open`; also `python -m abstractmusic webui`):
  a local page, on the standard library's HTTP server with no new dependency, that lists the
  models this package can run with their state on this machine (runtime installed, weights on
  disk, loaded, API key set), builds one form per model from its capability record (a field per
  supported cell with the cell's range, default, choices, a plain help line and the registry's
  note), downloads missing weights on request through the backend's own rules, generates through
  `MusicManager`, plays the result and shows the metadata. One model resident and one job at a
  time; clips of the session kept in memory. `abstractmusic.webui` exposes `serve`,
  `create_server` and `WebUIState` (a `manager_factory` can serve the page over other backends);
  its routes are documented in `docs/webui.md`.

- `AudioGenerationRequest.instrumental`, `positive_styles`, `negative_styles`, `bpm`, `keyscale`,
  `timesignature` (`abstractmusic.types.PROMOTED_REQUEST_FIELDS`). A misspelt field is a `TypeError`;
  a field the model has no channel for is refused by name, by the capability decision in
  `MusicManager` and by every backend called directly (`<backend> does not use the request field(s)
  ...`). `positive_styles` and `negative_styles` take a list of words or one comma-separated string.
- `abstractmusic.composition`: `coerce_composition_plan` (the typed `MusicCompositionPlan`, its dict
  form, or the ElevenLabs MusicPrompt spellings) and `render_composition_plan` (sections to `[Name]`
  lines with their lines, styles collected, the sections' total as the duration), with
  `RenderedCompositionPlan.as_metadata()`.
- `MusicManager.generate_audio` renders a `composition_plan` for a model whose
  `inputs.composition_plan` cell is `prompt`: the plan's lines become the lyrics, its styles join
  `positive_styles` (or the prompt, for a model without a style input), and the sections' total is
  the length when no `duration_s` was given (`duration_source: composition_plan`). The run metadata
  records `composition_plan_rendered`. On the CLI, `--composition-plan PATH` without `--duration`
  takes the sections' total as the length. Refused there: a plan with sections beside your own lyrics,
  a `duration_s` that differs from the sections' total by more than half a second, negative styles
  in the plan (these models have no channel for them). The `acestep15`, `heartmula`,
  `minimax-music3` and `acestep` backends apply the same rendering to a plan given to them
  directly (`abstractmusic.composition.apply_composition_plan`).
- Registry: `inputs.composition_plan` is `prompt` for `ACE-Step/Ace-Step1.5`,
  `HeartMuLa/HeartMuLa-oss-3B-happy-new-year`, `MiniMaxAI/MiniMax-Music3` (and its 8-bit and 4-bit
  packages) and the three ACE-Step XL Diffusers checkpoints, so `abstractmusic models --needs
  composition_plan` lists them and their `input_modalities` include `composition_plan`.

### Changed

- A plan the planning step compiled is attached to the request only for a model whose cell is
  `native` (ElevenLabs); for the others its content is already in the prompt and lyrics.
- Backends read the six typed fields from the request, not from `extra`: `acestep15`, `heartmula`,
  `minimax-music3`, `acestep`, `acemusic`, `elevenlabs`, `musicgen`. The accepted `extra` keys of
  each backend are its own settings only (`shift`, `dcw`, `allow_early_end`, `memory_mode`, ...).

### Migration

- Code that passed `instrumental`, `positive_styles`, `negative_styles`, `bpm`, `keyscale` or
  `timesignature` under `extra=` keeps working: the value is moved to the field. The same key given
  both as the field and under `extra` with two different values raises `ValueError`. Code that read
  those keys from `request.extra` in a custom backend must read the fields.
- A `composition_plan` sent to MiniMax-Music3, HeartMuLa, ACE-Step 1.5 or ACE-Step XL, through
  `MusicManager`, the CLI (`--composition-plan`) or the backend itself, is no longer refused: it is
  rendered as described above.

## [0.4.0] - 2026-12-24

Two song backends under permissive licences on AbstractMusic's own PyTorch runtimes: ACE-Step 1.5
(`acestep15`, MIT) and HeartMuLa (`heartmula`, Apache-2.0). No existing call changes meaning; the
`acestep` backend now names `acestep15` when given the native ACE-Step 1.5 repository.

### Added

- `acestep15` backend (`AceStep15Backend`, `AceStep15BackendConfig`, backend id
  `abstractmusic:acestep15`, CLI aliases `ace15`, `ace-15`, `acestep-1.5`, `acestep1.5`,
  `ace-step-1.5`, `ace-step-15`): the native-layout ACE-Step 1.5 repository `ACE-Step/Ace-Step1.5`
  (the guidance-distilled turbo diffusion transformer, its Oobleck VAE and Qwen3-Embedding-0.6B;
  MIT, the text encoder Apache-2.0) on AbstractMusic's own PyTorch runtime
  (`abstractmusic.runtimes.acestep15`: contract, torch modules, torch runtime, weights resolver;
  CUDA, MPS, CPU; no `diffusers`, `transformers` or upstream code). A caption and lyrics to a song
  with sung vocals, or an instrumental, WAV at 48 kHz stereo, exactly the requested length from 10
  to 600 s; tempo (`bpm`, 30 to 300), key (`keyscale`), time signature (`timesignature`, 2, 3, 4,
  6) and the vocal language (49 codes) are inputs written into the model's prompt. Settings: 8
  Euler steps (`--steps`, 1 to 20), `shift` 1, 2 or 3 (default 3), `dcw` (the reference's
  wavelet-domain correction, on), no guidance scale (a value other than 1.0 is refused). The 6.33 GB
  (nine files; the repository's language-model planner is not fetched) download only with
  `--download` (`local_files_only=False`). Every network was checked against the reference in
  float32 (text encoder exact, VAE 9e-6, one velocity 1.3e-5, the 8-step sampler 5e-5 without and
  1.4e-3 with the correction). Measured on an Apple M5 Max (MPS, bfloat16): a 30 s song in 2.1 s
  of compute, 120 s in 11.5 s, 600 s in 74 s, 5.5 GB resident; CUDA has not been run. Extra
  `abstractmusic[acestep15]` (NumPy, Torch, Safetensors, Tokenizers, Hugging Face Hub).
- AbstractCore: `abstractmusic:acestep15` is registered at priority 25 (below the Diffusers
  ACE-Step backend, above MiniMax-Music3 and HeartMuLa) with host keys `music_runtime`,
  `music_device`, `music_torch_dtype`, `music_duration_s`, `music_num_inference_steps`,
  `music_revision`, `music_shift`, `music_dcw`, `music_vocal_language` (`music_acestep15_*` wins;
  no `music_guidance_scale`). Its declared download lists exactly the nine files the runtime reads,
  so `abstractcore models download acestep15 ACE-Step/Ace-Step1.5` fetches 6.33 GB and discovery
  reports an incomplete download with the missing files.
- Registry: the `ACE-Step/Ace-Step1.5` record is runnable (status `smoke-validated-mps-bf16`, the
  `acestep15` engine's default) with a full capability block: native lyrics, instrumental switch,
  style tags, seed, inference steps, tempo, key, time signature and vocal language; guidance scale,
  negative prompt, early end, fade, reference audio unsupported; 256 prompt and 2,048 lyric tokens;
  5.5 GB resident in bfloat16; 0.07 to 0.12 s of compute per second of audio on MPS.
  `abstractmusic models --needs lyrics`, `--commercial allowed` and `--fits-memory 8` list it.
  `ACE-Step/acestep-v15-base` and `-sft` stay `incompatible-native-runtime-layout`.
- CLI: `--runtime`, `--download`, `--revision`, `--dtype`, `--shift` and `--steps` apply to
  `acestep15`; `--print-plan` prints `Caption sent to the model:` and the lyrics as sent;
  `--duration` defaults to 30 s for it; the pre-generation line `Generating N s with <engine>
  (...)` is printed for `heartmula` and `acestep15` as well as `minimax-music3`; the REPL's
  `/download` label and `/engine` help name every song engine.
- `heartmula` backend (`HeartMuLaBackend`, `HeartMuLaBackendConfig`, backend id
  `abstractmusic:heartmula`, CLI aliases `heart`, `heart-mula`, `heartmula-oss`): songs with sung
  vocals or instrumentals up to 480 s from comma-separated style tags and lyrics, WAV at 48 kHz
  stereo, exactly the requested length (`allow_early_end` lets the model end sooner). It runs
  `HeartMuLa/HeartMuLa-oss-3B-happy-new-year` with `HeartMuLa/HeartCodec-oss-20260123` and the
  `HeartMuLa/HeartMuLaGen` tokenizer, all Apache-2.0, on AbstractMusic's own PyTorch runtime
  (`abstractmusic.runtimes.heartmula`: contract, torch modules, torch runtime, weights resolver; CUDA,
  MPS, CPU; no `heartlib`, `transformers` or `diffusers`). The 22.4 GB of weights download only with
  `--download` (`local_files_only=False`). Settings: `guidance_scale` 1.5, `top_k` 50, `temperature`
  1.0, `codec_steps` 10 (`--steps`, `num_inference_steps`), `codec_guidance_scale` 1.25,
  `memory_mode` `resident` or `staged`, `dtype` auto (bfloat16 model on a GPU, float32 on the CPU,
  codec float32; float16 refused). Extra `abstractmusic[heartmula]` (NumPy, Torch, Safetensors,
  Tokenizers, Hugging Face Hub). Validated on Apple MPS with 8 s and 15 s songs (about 4 s of
  compute per second of audio on an M5 Max); CUDA and the CPU have not been run on the real weights.
- `abstractmusic.runtimes.torch_common`: the PyTorch primitives shared by the package-owned runtimes
  (RMSNorm, rotary embeddings, attention, SwiGLU, weight-norm folding, a KV cache, safetensors
  readers, parameter assignment and materialisation on a device).
- AbstractCore: `abstractmusic:heartmula` is registered at priority 15 (below ACE-Step and
  MiniMax-Music3, above the Stable Audio backends) with host keys `music_runtime`, `music_device`,
  `music_torch_dtype`, `music_memory_mode`, `music_duration_s`, `music_num_inference_steps`,
  `music_guidance_scale`, `music_revision`, `music_allow_early_end` (`music_heartmula_*` wins). Its
  declared download lists the model files and the two required repositories (codec, tokenizer), so
  `abstractcore models download heartmula HeartMuLa/HeartMuLa-oss-3B-happy-new-year` fetches exactly
  the 22.4 GB the runtime reads, and discovery reports an incomplete download with the missing
  files.
- Registry: the HeartMuLa record is runnable (status `smoke-validated-mps-bf16`, the `heartmula`
  engine's default) with a full capability block: native lyrics, instrumental switch, style tags,
  seed, early end; tempo, key and time signature unsupported; 8,192 positions shared by the prompt
  and the generated frames; resident memory 14.2 GB in bfloat16; compute 4.3 s per second of audio on
  MPS. `abstractmusic models --needs lyrics` and `--commercial allowed` now list it.
- CLI: `--runtime`, `--memory-mode` and `--allow-early-end` apply to `heartmula` as well as
  `minimax-music3`; `--download`, `--revision` and `--dtype` include it; `--print-plan` prints
  `Tags sent to the model:` and the lyrics as sent; `--duration` defaults to 30 s for it; `--style`
  words become tags; `--vocal-language` appends the language name as a tag.

### Changed

- `acestep` refuses `ACE-Step/Ace-Step1.5` with a message naming the `acestep15` backend (it used
  to name only the Diffusers alternatives), and `diffusers` refuses it the same way.
- `abstractmusic.runtimes.torch_common.attention` passes an explicit causal mask on Apple MPS:
  PyTorch's fused `is_causal` kernel returns wrong values in bfloat16 there (torch 2.12; relative
  error about 0.5). HeartMuLa's language model, which used the fused kernel on MPS, is affected:
  its outputs on MPS now match the CPU. `fold_weight_norm` returns float32 so a bfloat16 checkpoint
  is not rounded twice.
- `RUNNABLE_BACKEND_KINDS` gains `heartmula` and `acestep15`; the catalogue-only kinds are `yue`,
  `midi` and `omni2sound-external`.

## [0.3.0] - 2026-12-04

Through AbstractCore, a backend the AbstractMusic plugin builds never downloads, and a model is
usable only when everything its own declared download states is on the machine. This changes calls
that used to download at the first generation or to read as runnable: read
[Migrating from 0.2.2](#migrating-from-022) before upgrading. The CLI and direct Python use keep their
download behaviour.

### Added

- The AbstractCore plugin states, in its one model declaration, what an explicit download of each
  model of a local backend fetches (`abstractcore_plugin.declared_model_downloads()`, handed to
  `CapabilityRegistry.declare_models` as `{model_id: None | {"download": {...}}}`): the published
  MiniMax-Music3 weights only in the component folders the runtimes read (28.6 GB), the
  pre-quantized MiniMax-Music3 packages and the ACE-Step checkpoints as whole repositories, Stable
  Audio 3 its `model_config.json`, `model.safetensors` and T5Gemma encoder folder, Stable Audio Open
  its `model_config.json` and `model.safetensors` and the `t5-base` text encoder it requires
  (`requires`), each with its download size. With AbstractCore 2.43.0,
  `abstractcore models download minimax-music3 AbstractFramework/minimax-music3-8bit` fetches exactly
  that; AbstractCore 2.42.0 reads the mapping as the model ids and downloads none of them. Nothing is
  downloaded at registration.
- `ModelWeightsMissingError` (`abstractmusic.errors`): the weights of the model a request would run
  are not complete on this machine and are not fetched unasked. It carries `request_refused = True`,
  `named_by = "host"` (the machine's state, not the request) and `named_by_source = "weights"`, so a
  host answers it as a refusal, does not retry it, and can offer the download. Every local backend
  the AbstractCore plugin builds raises it. The message names what is missing, its size, and the
  explicit ways to download it: the CLI's `--download`, Python `local_files_only=False`, and
  `abstractcore models download <backend> <model>`.
- `local_files_only` on the Stable Audio 3, Stable Audio Open and Diffusers backend configs (default
  `False`, the CLI's behaviour; the plugin sets `True`).
- Every local backend (MiniMax-Music3, ACE-Step, Stable Audio 3, Stable Audio Open, Diffusers) reports
  what it holds in memory, `loaded_state()` (the `model`, `size_bytes` counted from the loaded
  weights, and what its runtime reports; `None` when it holds nothing), and takes
  `set_before_load(callback)`, called once right before it starts loading weights. Both
  MiniMax-Music3 runtimes' `describe()` report `parameter_bytes` per resident component, read from
  the loaded arrays (quantized weights with their scales and biases); the MLX runtime adds
  `parameter_gb` as the torch runtime already had.

### Changed

- **A backend built by the AbstractCore plugin never downloads.** Every local backend reads the
  Hugging Face cache only, Stable Audio Open's `t5-base` text encoder and LUT tokenizer included,
  and missing weights raise `ModelWeightsMissingError`. Each backend verifies the weights complete
  on disk before calling Diffusers, Transformers or the Hub library, so absent weights make no Hub
  call at all (a loader asked to read the cache builds Hub request headers, which can contact
  huggingface.co); MiniMax-Music3 resolves a named revision from disk too. Present weights loaded
  through Diffusers, Transformers or `hf_hub_download` (ACE-Step, Diffusers, Stable Audio 3, Stable
  Audio Open) may still let the Hub library contact huggingface.co for its own metadata unless
  `HF_HUB_OFFLINE=1`. The CLI keeps its behaviour (downloads unless `--no-download`;
  MiniMax-Music3 only with `--download`).
- **A model is cached and usable only when everything its own declared download states is here**:
  its files (a folder holding a model's `config.json` must hold its weights too), the whole
  repository (a Diffusers pipeline needs `model_index.json` and every component it names, with
  weights for its model components), and every repository it `requires`. An interrupted download
  reads as not usable (`provider_details` reason: "incomplete download (missing: ...)"), and a
  generation or residency load on it raises `ModelWeightsMissingError`. The Diffusers backend checks
  a checkpoint the same way before loading it.
- `list_models` lists every model a provider declares, downloaded or not; each record's `metadata`
  carries `usable` (it can run now), `cached` (its weights are here) and `cached_models` (the
  provider's verdict, as in `provider_details`).
- A residency load that names its model (`load_resident_model({"model": ...})`) loads that model,
  replacing the resident checkpoint, or is refused naming the backend that runs it. While a
  generation runs, such a switch is answered `error.code: "in_use"`, like an unload. A load that
  loads nothing answers `state: "failed"`, `loaded: false`, with the error's refusal fields
  (`request_refused`, `named_by`; `code: "weights_missing"` for missing weights). A load in a memory
  mode that keeps nothing between generations (MiniMax-Music3 `staged`) answers
  `state: "not_resident"`, `error.code: "not_kept_resident"`. A load answer carries `loaded_new`
  (the name AbstractCore and AbstractVision use): `true` when this call loaded the weights, `false`
  when the model was already resident or nothing was loaded, decided under the lock the load holds.
  A load that names no model is answered `in_use` during a generation too.
- `list_loaded_models` and `list_resident_models` report what the backend holds in memory now, asked
  of the backend (`loaded_state()`), not from a record of past calls: a model a generation left
  resident is listed (`source: "generation"`), as is a residency load's (`source:
  "explicit_preload"`); after an unload, or in `staged` memory mode, nothing is. A loaded model
  belongs to the capability instance that loaded it: two instances of one backend in one process
  hold two copies, and an unload through one frees only its own (backlog 0098). Records say
  `scope: null` (0.2.2 said `"process"`, which was not true; remote records say `"remote"`). A record carries
  `size_bytes` (the bytes of the weights held) and what the runtime reports: `memory_mode`,
  `components`, and for MiniMax-Music3 on MLX `active_memory_bytes` with `active_memory_scope` (MLX's
  counter covers every MLX array of the process, not this model alone). An unload is confirmed by
  the backend: one that still holds the model answers `error.code: "unload_failed"`. An unload looks
  at what is resident only once it holds the model-use lock, and answers for the model it released;
  one naming a model that is no longer resident answers `not_loaded` and releases nothing.

### Fixed

- A request or residency load naming another model no longer unloads the resident model when it is
  then refused (its weights not on this machine, a request field or its package refused): the
  previous checkpoint is released only when the new one starts loading weights, after every check
  that can refuse the request, and a refused request leaves it resident, listed and in use.
  A refusal that only the loaded model can decide still comes after the previous checkpoint is
  released, so it costs the resident model: Diffusers (the arguments the pipeline accepts, an
  unknown `extra`, its sample rate), ACE-Step (its sample rate, a control the pipeline does not take,
  guidance on a turbo checkpoint), Stable Audio Open (its sample rate, a prompt longer than its
  encoder reads, a duration beyond its window) and MiniMax-Music3 (a refusal the runtime itself raises, such as a
  prompt only it can count).
- A model a generation left resident (MiniMax-Music3 in resident memory mode: 12.6 GB) was not
  listed as loaded; only residency loads were.

### Migrating from 0.2.2

- **Generation through AbstractCore with Stable Audio 3, Stable Audio Open or a Diffusers checkpoint
  not yet downloaded**: 0.2.2 fetched the files at the first generation; 0.3.0 raises
  `ModelWeightsMissingError`. Download first: `abstractcore models download <backend> <model>`
  (AbstractCore 2.43.0), or the CLI (`abstractmusic --backend <backend> --model-id <model> t2m ...`).
  For Stable Audio Open, the `t5-base` text encoder is part of that download.
- **Reading `list_models` (or `list_provider_models`) as "what can run now"**: it now lists every
  declared model; keep the records whose `metadata.usable` is true.
- **`load_resident_model({"model": ...})`**: 0.2.2 loaded the capability's current model whatever was
  named; 0.3.0 loads the named one or refuses. A failed load answers `state: "failed"` (0.2.2 said
  `state: "active"`): read `loaded`.
- **Catching missing weights**: a missing-weights failure is `ModelWeightsMissingError` (an
  `AbstractMusicError`, `request_refused = True`). `MiniMaxMusic3RuntimeError` no longer covers a
  weight file missing during a MiniMax-Music3 run (any other missing file still is one). Read
  `request_refused` rather than the class name.
- **A backend injected with `music_backend_instance` or `music_backend_factory`**: listing what is
  loaded asks it `loaded_state()` (a dict naming the `model` it holds, or `None`); without that
  method `list_loaded_models` raises `AbstractMusicError` instead of answering from a record of
  past calls.
- **A cached snapshot that 0.2.2 reported usable may now be reported not usable** when it is
  incomplete (for example a Stable Audio 3 checkpoint without its encoder weights): download the
  model again to complete it.

## [0.2.2] - 2026-12-03

### Added

- The AbstractCore plugin declares at registration which backend runs which model
  (`abstractmusic.integrations.abstractcore_plugin.declared_models()`), so an AbstractCore that
  routes a request by its model selects the backend without building one and without using the
  network. A model whose weights are not on the machine is declared too: the request reaches its
  own backend, which reports the missing weights.
- Errors carry `request_refused`: `True` on an error that means the request or the settings must
  change (`CapabilityNotSupportedError` and `MusicRequestError`, `MusicConfigError`,
  `UnknownModelError`, `AceMusicEndpointRetiredError`), `False` on the others. A host answers a
  refused request as a client error and does not retry it.

### Fixed

- A model named by a request applies to that request only. A capability object that serves many
  requests (an AbstractCore host or server) runs a request that names no model on its own model,
  configured or default; it used to keep the checkpoint the previous request named. The choice of
  the checkpoint and the generation are one step, so a second request waits instead of unloading
  the checkpoint a running generation uses, and an unload asked for during a generation is
  answered `in_use` instead of dropping the checkpoint. Remote backends serve concurrent requests
  as before.
- Through AbstractCore, the Diffusers backend runs the model a request names
  (`model="<Diffusers audio model id>"`); it used to read the host's `music_model_id` only. With no
  model named anywhere it raises `MusicConfigError` naming the three ways to give one.

### Changed

- With an AbstractCore that resolves backend names against the registered backends, backend
  selection is left entirely to it: a short-name preference, a per-request `provider` and a model
  named alone all reach the backend they name. With AbstractCore 2.41.0 the behaviour is unchanged:
  a host preference names the full backend id.
- With such an AbstractCore, the shared host key `music_model_id` configures the backend that runs
  that model. A backend selected by something that outranks it (the request, or the host's backend
  preference) runs its own model and records why in `settings_sources`. A per-backend key
  (`music_<backend>_model_id`) and a model named in the request stay strict: a backend refuses a
  model it does not run. `MusicConfigError` carries `named_by = "host"`.

## [0.2.1] - 2026-12-02

### Changed

- MiniMax-Music3: when no model is named, the default model is the 8-bit MLX package
  `AbstractFramework/minimax-music3-8bit` (12.6 GB) wherever it can run: the MLX runtime on Apple
  silicon, with `--dtype` auto or bfloat16 and no `--lm-bits`. With `--runtime torch`, a torch
  device, `--lm-bits`, `--dtype float32`, or on a machine without MLX, the default stays the
  published weights `MiniMaxAI/MiniMax-Music3` (28.6 GB). The same rule applies in the CLI, the
  REPL, `MiniMaxMusic3BackendConfig()` (its `model_id` default is now `None`) and the AbstractCore
  plugin. The run line and the metadata name the model that ran, and the new metadata key
  `model_id_source` says whether it was configured or why the default was chosen. A named model is
  used as named, as before. See
  [docs/minimax-music3.md](docs/minimax-music3.md#which-model-runs).
- The 8-bit package is a complete model: the published weights do not need to be on the machine.
- When the weights of the model that would run are absent and another MiniMax-Music3 model is
  complete in the cache, the error names it and how to select it (`--model-id`); it is never used
  in the other's place.
- The metadata's `memory_mode_reason` no longer quotes the published weights' memory peaks when a
  pre-quantized package runs.

### Migrating from 0.2.0

- **Apple silicon, MLX runtime, published weights in the cache, no `--model-id`**: 0.2.0 ran
  `MiniMaxAI/MiniMax-Music3`; 0.2.1 looks for the 8-bit package. Either add `--download` once to
  fetch it (12.6 GB), or pass `--model-id MiniMaxAI/MiniMax-Music3` (Python
  `model_id="MiniMaxAI/MiniMax-Music3"`, plugin `music_model_id`) to keep running the published
  weights. The error message states both.
- Code that read `MiniMaxMusic3BackendConfig.__dataclass_fields__["model_id"].default` gets `None`;
  read `abstractmusic.backends.minimax_music3.default_model_id()` instead.

## [0.2.0] - 2026-12-02

This release changes calls that used to succeed silently: read
[Migrating from 0.1.18](#migrating-from-0118) before upgrading. Three rules now hold on every
surface (CLI, REPL, `MusicManager`, backends, AbstractCore plugin):

1. A named engine, model, runtime, device, precision, format or request field is used exactly, or
   the call fails with an error that names the value and what is accepted. Nothing is substituted,
   dropped or cut silently, and there is no default engine.
2. Environment variables carry credentials only. Every setting is a CLI flag, a Python argument or
   an AbstractCore host config key.
3. Every model has one capability record, the same shape for every provider, and one function
   decides what happens to a request on a model.

### Added

- Capability record per model: `abstractmusic.capabilities.MusicModelCapabilities` (frozen, strict
  `from_dict` / `to_dict`, `schema_version` 1) with the groups `tasks`, `inputs`, `content`,
  `output`, `controls`, `limits`, `runtime`, `licence` and `evidence`. Every input and control is
  one cell (`support`, `range`, `default`, `values`, `adherence`, `requires`, `excludes`,
  `model_supports`, `note`); `support` is `native`, `prompt`, `post`, `inherent`, `unsupported` or
  `null` (not established). Each group states what its values rest on (`measured`, `documented`,
  `code`, `not_established`). See [docs/capabilities.md](docs/capabilities.md).
- `MusicModelCapabilitiesRegistry.capabilities(model_id)`, `generic_capabilities(kind)`,
  `find_models(...)` with requirements (`needs`, `language`, `duration_s`, `min_duration_s`,
  `exact_duration`, `fits_memory_gb`, `commercial`, `task`, `format`, `location`, `device`),
  `decide_request(model_id, request)` and `capability_matrix(fmt=...)`.
  `abstractmusic.capabilities.decide_request` returns a `RequestDecision` (`verdict`, `refusals`,
  `unknowns`, `notes`); the CLI, `MusicManager` and the AbstractCore plugin apply it before
  generation, so a query and a generation cannot disagree.
- `abstractmusic models`: lists the models this package can run with their capabilities. Filters:
  `--needs NAME[=VALUE]` (repeatable), `--language`, `--duration`, `--min-duration`,
  `--exact-duration`, `--fits-memory GB`, `--commercial allowed|conditional|not-allowed`, `--task`,
  `--format`, `--where local|remote`, `--device`, `--engine`, `--usable` (usable on this machine
  now), `--all` (the whole catalogue), `--json`, `--markdown`. An unknown capability name exits 2; a
  query no model meets exits 1.
- Licence field `commercial_use` (`allowed`, `conditional`, `not_allowed` or `null`) with conditions
  and licensed components. The boolean `commercial_allowed` remains as its restrictive projection
  (true only for `allowed`).
- AbstractCore plugin: every model record carries `capabilities` and `metadata.capabilities`, and
  every provider record carries `metadata.capabilities` as a map of model id to block.
- MiniMax-Music3 pre-quantized packages for the MLX runtime on Apple silicon:
  `AbstractFramework/minimax-music3-8bit` (12.6 GB) and `AbstractFramework/minimax-music3-4bit`
  (9.6 GB), selected with `--model-id` (Python `model_id`, plugin `music_model_id`). The language
  model and the flow transformer are stored quantized; the widths are read from the package, and
  `--runtime torch`, a torch device, `--lm-bits` and `--dtype float32` are refused with a package.
  `python -m abstractmusic.runtimes.minimax_music3.mlx_package` writes a package from the published
  weights. The registry lists each package as a model with the published model's capabilities
  (a record's `packages` entry). See
  [docs/minimax-music3.md](docs/minimax-music3.md#pre-quantized-packages-apple-silicon).
- CLI flags `--lm-bits`, `--torch-compile`, `--allow-cpu-retry`, `--elevenlabs-base-url`,
  `--elevenlabs-model`, `--elevenlabs-output-format` and `t2m --task`. Plugin config keys
  `music_revision`, `music_acestep_shift`, `music_torch_compile`, `music_allow_cpu_retry`, and
  per-backend keys `music_<backend>_<name>` that win over the shared `music_<name>` keys.
- Result metadata records what was actually used and where each value came from: `format` and
  `format_source`, `task` and `task_source`, `duration_source`, the seed and `seed_source`
  (`random` when the backend drew it), the steps and guidance with their source, and
  `device_fallback_from` after an opted-in CPU retry. Plugin results record `settings_sources` per
  setting and `ignored_environment`.
- Errors: `MusicConfigError` (a host config value that cannot be used; the message names the key),
  `DeviceRunError` (a generation failed on the selected device; nothing was retried) and
  `AceMusicEndpointRetiredError`.
- `GeneratedAudioBytes`: the AbstractCore plugin without an artifact store returns this `bytes`
  subclass with `.metadata` and `.mime_type`.
- ElevenLabs results carry a `deprecation` entry: `music_v1` is deprecated by ElevenLabs (removal
  2027-01-31, replacement `music_v2_5`, not yet supported here).
- MiniMax-Music3 measurements published in [docs/minimax-music3.md](docs/minimax-music3.md) and in
  the model's capability record (shipped CLI, MLX runtime, Apple silicon, 30 s clips unless stated):
  output length exact to the sample on 99 of 99 clips from 20 to 180 s; lyrics with a one-line
  caption, median word recall 0.55 (range 0.00 to 1.00, 28 clips; speech recognition, a lower
  bound); `--keyscale` exact on 6 of 8 clips and a related key on the other 2; `--bpm` within 5% on
  2 of 20 clips and within 10% on 5 of 20 (tempo requests are not followed); instrumental requests
  with no recognizable singing on 7 of 14 clips and 4 s or more of singing on 3 of 14; short lyrics
  (19 words) with the structure fill, all words sung on 4 of 4 clips. Language, voice, structure
  and time signature adherence were not measured.

### Changed

- No silent fallback. A request the model cannot honour raises
  `abstractmusic.errors.MusicRequestError` (a `CapabilityNotSupportedError` and a
  `ValueError`; MiniMax-Music3 limits raise its subclass `MiniMaxMusic3RequestError`) before any
  model loads or any request is sent. The message names the model and the value. The CLI prints
  one `ERROR:` line and exits 2.
- No default engine. `t2m`, `repl` and `cli` need `--backend`, or a registry `--model-id` (its
  engine is selected and named on stderr); without either they exit 2 and list the engines with
  which of them are usable on this machine.
- No configuration from the environment. Only `ELEVENLABS_API_KEY`, `ACEMUSIC_API_KEY` and the
  Hugging Face token variables (`HF_TOKEN`, `HUGGINGFACE_HUB_TOKEN`, `HUGGING_FACE_HUB_TOKEN`) are
  read, plus Hugging Face's own cache variables to locate the cache. A retired variable that is
  still set changes nothing and never fails a command: the CLI prints one
  `NOTE: ignored: NAME (use --flag)` line and plugin results list it under `ignored_environment`.
- The hosted ACE Music API is retired (`api.acemusic.ai` answers HTTP 410 for the API the
  `acemusic` backend speaks). The backend works with a self-hosted ACE-Step API server:
  `--backend acemusic` requires `--acemusic-base-url` (Python `AceMusicBackendConfig(base_url=...)`,
  plugin `music_acemusic_base_url`) and is refused before any request otherwise. The registry
  entry has the status `retired-hosted-endpoint` and is not returned by `find_models` by default.
  The hosted service's task API is not implemented.
- AbstractCore plugin: every local backend ranks above every remote one, so a request that names
  no backend does not leave the machine. Priorities: `acestep` 30, `minimax-music3` 20,
  `stable-audio-3` 10, `stable-audio` 8, `diffusers` 0, `elevenlabs` -5, `acemusic` -10. A model id
  the capability does not run, given as `t2m(model=...)` or configured (`music_model_id`,
  `music_<backend>_model_id`), is refused with the name of the capability that runs it.
- Discovery reports a remote service as available only on a success answer: HTTP 410 is `retired`,
  401 and 403 `unauthorized`, 404, 429 and other client errors `unavailable`.
- Instrumental together with lyrics is refused on every singing model (ACE-Step, MiniMax-Music3,
  ElevenLabs, an ACE-Step API server). MiniMax-Music3 used to drop the lyrics with a note.
- Durations. With no duration, every surface uses the model's own default
  (`output.default_duration_s`): 5 s for `stabilityai/stable-audio-3-small-sfx`, 11 s for
  `stabilityai/stable-audio-open-small`, 30 s for the Stable Audio 3 music checkpoints and
  MiniMax-Music3, 10 s for ACE-Step and MusicGen. Local backends return exactly the requested
  length (a shorter result raises). A duration outside a model's limits is refused (ACE-Step 10 to
  600 s, ElevenLabs 3 to 600 s, Stable Audio Open Small at most 11 s).
- Formats and tasks. With no format, the model's first format is used and recorded (WAV for the
  local models, MP3 for ElevenLabs, which now returns MP3 labelled as MP3); `t2m --out` defaults to
  `out.<format>`. With no task, the model's own task is used, so sound-effect models
  (`text_to_audio`) run through `MusicManager` without naming one; `lyrics_to_music` is accepted
  where the model has native lyrics.
- Text over a model's limit is refused, not cut: ACE-Step 256 prompt tokens and 2,048 lyric
  tokens, Stable Audio Open Small 64 tokens, Stable Audio 3 256, MusicGen 512, generic Diffusers
  per tokenizer, ElevenLabs 4,100 characters, MiniMax-Music3 5,000 tokens (caption and lyrics).
- Devices and precision. An explicit device or dtype is used or the call fails. A failure on Apple
  MPS is an error; one CPU retry happens only with `device="auto"` and the opt-in
  `--allow-cpu-retry` (Python `auto_retry_cpu_on_mps_error=True`, plugin `music_allow_cpu_retry`),
  and the result records it.
- Seeds are whole numbers from 0 (to 2^64-1; MiniMax-Music3 to 4,294,967,295; ElevenLabs to
  2,147,483,647 and only with lyrics, a negative prompt or a plan). With no seed, the one drawn is
  recorded.
- Text planning. `auto` uses the configured planner or the deterministic one and records which; a
  configured planner that fails raises; an unknown mode is refused. Values a planner chose are
  sent only to models that take them, otherwise recorded under `planner_values_not_sent`.
- ACE-Step: turbo checkpoints refuse a guidance value (they are guidance-distilled); tempo 30 to
  300; `instrumental=True` sends the `[Instrumental]` lyrics marker and only that exact marker
  means instrumental.
- Stable Audio 3 loads weights strictly (a checkpoint that does not match is an error) and
  defaults to 8 steps.
- MiniMax-Music3: a copied snapshot without `refs/main` loads; a note is advisory and no longer
  aborts a request when warnings are turned into errors (`-W error`).
- `find_models` and `abstractmusic models` list runnable models only by default.

### Removed

- The default engine (`acemusic`) of the CLI and REPL.
- Every configuration variable: all `ABSTRACTMUSIC_*` settings, `ACEMUSIC_BASE_URL`,
  `ELEVENLABS_BASE_URL`, `ELEVENLABS_MUSIC_MODEL`, `ELEVENLABS_MUSIC_OUTPUT_FORMAT` and
  `ENABLE_TORCH_COMPILE` (39 names, listed with their replacing flag and config key in
  `src/abstractmusic/_retired_env.py`). `HF_HUB_OFFLINE` no longer changes the CLI's download
  behaviour: pass `--no-download`. The test-only opt-ins read by `tests/integration`
  (`ABSTRACTMUSIC_RUN_REAL_MODEL_TESTS`, `ABSTRACTMUSIC_REAL_*`) remain.
- The hosted ACE Music endpoint as the `acemusic` backend's default target.
- Silent substitutions: the automatic CPU retry after an MPS failure, the ACE-Step dtype retry,
  the fallback to the deterministic planner when a configured planner fails, and the dropping of
  lyrics on a MiniMax-Music3 instrumental request (note `lyrics_dropped_for_instrumental`).

### Migrating from 0.1.18

Each entry is a call that ran at 0.1.18 and now raises or behaves differently, with what to pass
instead. `except CapabilityNotSupportedError` and `except ValueError` written for 0.1.18 still
catch the new refusals. No CLI option was removed or renamed.

Command line:

- **No engine named** (0.1.18 ran `acemusic`): add `--backend <engine>`, or `--model-id` of a
  registry model. `abstractmusic models --usable` lists what runs on this machine.
- **`--backend acemusic` without a server**: add `--acemusic-base-url http://<your server>` of a
  self-hosted ACE-Step API server, or use another engine. The hosted URL is refused.
- **An abbreviated option** (`--dur 10` for `--duration 10`): write the full name. Options are
  matched by their full name on every Python version; an abbreviation is an unrecognized argument.
- **A setting in an environment variable** (for example `ABSTRACTMUSIC_DURATION_S`,
  `ABSTRACTMUSIC_DEVICE`, `ACEMUSIC_BASE_URL`): pass the flag named in the `NOTE:` line
  (`--duration`, `--device`, `--acemusic-base-url`, ...). `HF_HUB_OFFLINE=1`: pass `--no-download`.
- **An option another engine reads** (for example `--runtime`, `--memory-mode` or `--lm-bits`
  outside `minimax-music3`, `--shift` outside `acestep`, `--composition-mode` outside
  `elevenlabs`, `--no-download` outside `acestep` and `minimax-music3`): remove it.
- **`--model-id` of another engine's model, or not in the registry**: name the engine that runs it
  (the error names it), or `--backend diffusers` for an unlisted Diffusers checkpoint.
- **A checkpoint alias with a different `--model-id`** (`--backend stable-audio-3-medium
  --model-id ...`): give one of the two.
- **`--format wav` with `elevenlabs`, or `mp3` / `flac` with a local engine**: drop `--format`
  (the model's own format is written) and convert afterwards. Name `--out` with the matching
  extension, or drop it to get `out.<format>`.
- **`--lyrics`, `--auto-lyrics` or `--lyrics auto` on an engine that does not sing** (MusicGen,
  Stable Audio, Diffusers): remove them, or choose a model from `abstractmusic models --needs lyrics`.
- **`--instrumental` together with lyrics**: pass one. For an instrumental, drop the lyrics.
- **`--instrumental` on Stable Audio 3, Stable Audio Open or Diffusers**: remove it and say
  "instrumental" in the prompt.
- **`--negative-style` on an engine whose model takes no composition plan** (every engine but
  `elevenlabs`): remove it and describe what you want in the prompt.
- **`--bpm`, `--keyscale`, `--timesignature` or `--vocal-language` on a model without that
  input**: write it in the prompt, or choose a model from `abstractmusic models --needs tempo`
  (`key`, `time_signature`, `vocal_language`).
- **`--steps` on `elevenlabs`, `acemusic` or `musicgen`; `--steps 0`; `--guidance-scale` on the
  ACE-Step turbo checkpoint**: remove the option (use the base or sft checkpoint for guidance).
- **`--duration` outside the model's limits** (below 10 s on ACE-Step, outside 3 to 600 s on
  ElevenLabs, above 11 s on Stable Audio Open Small, zero or negative anywhere): pass a value
  within them; `abstractmusic models --duration N` lists the models that make N seconds.
- **`--seed -1`** (or any negative seed, MiniMax-Music3 included): omit `--seed` for a random one.
  On `elevenlabs`, a seed is accepted only with lyrics, a negative prompt or a plan.
- **`--text-planner` values other than `deterministic`, `auto`, `off`**: pass one of the three.
- **`--device` or `--dtype` the machine cannot run**: pass one it can, or `auto`. For a CPU retry
  after an MPS failure, pass `--device auto --allow-cpu-retry`.
- **No `--duration` on a sound-effect or Stable Audio 3 model** (0.1.18 made 10 s): the model's own
  default is used (5 s, 11 s or 30 s); pass `--duration` for another length.
- **`abstractmusic models --commercial`** needs a value: `allowed`, `conditional` or `not-allowed`.

Python (`MusicManager` and backends):

- **`MusicManager(model_id=...)` naming a model the backend does not run**: build the backend for
  that model (for example `AceStepBackendConfig(model_id=...)`), or drop `model_id`.
- **A named `task` the model does not list** (`task="text_to_audio"` on a music model,
  `task="text_to_music"` on a sound-effect model): drop `task`; the model's own is used.
- **`format` or `sample_rate` the model does not produce**: drop them and convert or resample
  afterwards (`caps.output.formats`, `caps.output.sample_rates_hz`).
- **`instrumental=True` with lyrics; `instrumental=True` on a model without an instrumental
  switch; lyrics, `auto_lyrics=True` or `lyrics="auto"` on a model that does not sing**: as on the
  command line.
- **`bpm`, `keyscale`, `timesignature`, `vocal_language`, `num_inference_steps`,
  `guidance_scale`, `positive_styles` (without planning) or `negative_styles` where the model has
  no such control, or a value outside its range**: remove the keyword, or check
  `registry.decide_request(model_id, request)` first.
- **`allow_early_end`, `fade_out_s`, `structure_fill`, `shift` and other backend-specific
  keywords on another backend; unknown keywords (`foo=1`; `steps=12` and `seconds=20` on every
  backend but MiniMax-Music3)**: remove them. The standard names are `num_inference_steps` and
  `duration_s`.
- **`reference_audio`, `source_audio`, `video`, and a `composition_plan` on a model that takes
  none** (every model but ElevenLabs; on ElevenLabs a plan beside a non-empty prompt): remove them;
  on ElevenLabs put the prompt's content in the plan.
- **Text values for switches** (`planning="maybe"`): pass a boolean (yes/no, on/off, true/false and
  1/0 are also read).
- **A seed that is negative, fractional or not a number**: pass a whole number from 0, or `None`.
- **`duration_s` that is zero, negative, not a number or outside the model's limits**: pass a value
  within `caps.output.min_duration_s` and `max_duration_s`.
- **Over-long prompt or lyrics**: shorten the text (nothing is cut).
- **`text_planner_mode` unknown, `required` without a planner, or a configured planner that
  fails**: pass `deterministic`, `auto` or `off`, and fix or remove the planner.
- **An explicit device or dtype that cannot run; a failure on MPS**: raises (`DeviceRunError` for
  a run failure). Set `auto_retry_cpu_on_mps_error=True` with `device="auto"` for one CPU retry.
- **Backend-specific**: ACE-Step refuses other pipeline arguments in `extra` and no longer retries
  with another dtype; ElevenLabs refuses non-MP3 output formats; an ACE-Step API server
  (`acemusic`) refuses `num_inference_steps` and `batch_size > 1`, and raises on a shorter or
  unreadable file or when the server runs a model other than the configured one; Stable Audio 3
  raises on a checkpoint that does not match; MiniMax-Music3 refuses unknown request keys.

AbstractCore plugin:

- **A setting in an environment variable**: set the host config key named in
  `ignored_environment` (`music_model_id`, `music_device`, `music_acemusic_base_url`, ...).
- **`t2m(model=X)` or a configured `music_model_id` that the selected capability does not run**:
  select the capability that runs it (the error names it), for example
  `music_backend="abstractmusic:minimax-music3"`.
- **No backend preference**: a local backend is used (remote ones rank below every local one).
  Name `abstractmusic:elevenlabs-music` explicitly to use ElevenLabs.
- **Host config values that cannot be parsed**: raise `MusicConfigError` naming the key; fix the
  value.
- **A configured text planner or backend factory that fails**: raises in every mode; fix it or
  remove it.
- **An explicit format outside the model's formats, or a task the model does not list**: as in
  Python.
- **`type(result) is bytes`** on a result without an artifact store: use
  `isinstance(result, bytes)` (the result is `GeneratedAudioBytes`).

Behaviour that differs without an error:

- Stable Audio Open Small and MusicGen return the requested length (Stable Audio Open Small used
  to return its full window of about 11.9 s).
- Lyrics spellings such as `[inst]` are sung as lyrics on ACE-Step; write `[Instrumental]` or pass
  `instrumental=True`.
- Stable Audio 3 uses 8 steps by default (was 16): pass `--steps 16` for the former setting.
- ElevenLabs output is MP3, labelled as MP3; the default output file is `out.mp3`.
- Discovery no longer reports a remote service as usable on HTTP 404, 410 or 429.
- `find_models` returns runnable models only: pass `include_unrunnable=True` (CLI `--all`) for the
  whole catalogue.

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
