# AbstractMusic Backlog Overview

## Current status

AbstractMusic has a thin public manager, a minimal backend protocol, stdlib-only ACE Music and
ElevenLabs Music remote backends, a generic Diffusers audio backend, a single public ACE-Step
backend built on `AceStepPipeline`, an internal Stable Audio 3 Small Music spike, a
MiniMax-Music3 song backend on package-owned MLX and torch runtimes (`abstractmusic.runtimes`), a
HeartMuLa song backend (Apache-2.0) on a package-owned torch runtime, an ACE-Step 1.5 song backend
(MIT, the native-layout turbo checkpoint without Diffusers) on a package-owned torch runtime, a
MOSS-SoundEffect sound-effect backend (Apache-2.0) on a package-owned torch runtime, and an
AbstractCore capability plugin. The ACE-Step path must not call a local ACE-Step source checkout or
external ACE-Step package, and the Stable Audio 3 path must not import or wrap the upstream Stable
Audio runtime package.

The repository has the baseline docs, hygiene files, import-light packaging, a model registry, a
CLI REPL, a local web UI (`abstractmusic webui`), and a real smoke validation harness. Previous external-runtime experiments are no longer
supported provider paths; accepted reference WAVs remain comparison artifacts only.

## Status counts

- Planned: 2
- Proposed: 11
- Completed: 22
- Deprecated: 5
- Recurrent: 2

## Priority bands

- P1: keep provider routing, defaults, and duration handling truthful and robust.
- P1: broaden local-engine validation (Stable Audio 3 and ACE-Step Diffusers) before changing any
  recommendation/default status.
- P2: evaluate optional/non-core model families without polluting the base install.

## Next recommended work

1. Complete `planned/0096_minimax_music3_lower_peak_memory_cpu_and_small_machines.md`.
2. Complete `planned/060_yue_optional_provider.md`.

## Planned work

| Priority | Item | Outcome |
| --- | --- | --- |
| P1 | `planned/0096_minimax_music3_lower_peak_memory_cpu_and_small_machines.md` | Measure the lower-memory MiniMax-Music3 configurations and lower the CPU path's 51 GB peak (16-bit language model on CPU, staged on CPU, staged with the 8-bit language model, quantization in the torch runtime if still needed). |
| P2 | `planned/060_yue_optional_provider.md` | Evaluate YuE as an optional multi-stage lyrics-to-music provider without claiming partial token generation is audio. |

## Completed work

| Completed | Item | Outcome |
| --- | --- | --- |
| 2026-05-15 | `completed/000_critical_assessment_and_roadmap.md` | Preserved the assessment and created the implementation roadmap. |
| 2026-05-15 | `completed/010_repo_hygiene_docs_and_packaging.md` | Added repo/docs baseline, license/security/contribution files, ignore rules, and cleaned generated tracked artifacts. |
| 2026-05-15 | `completed/020_music_abstraction_and_capability_registry.md` | Added capability types, request fields, backend capability hooks, packaged model registry, and registry tests. |
| 2026-05-15 | `completed/040_real_generation_validation_matrix.md` | Added opt-in real generation tests and tightened WAV/music-likeness inspection after a short MPS smoke failed listening review. |
| 2026-05-21 | `completed/030_acestep_diffusers_xl_provider.md` | Added and validated the package-owned ACE-Step XL Turbo path that now backs the public `acestep` backend. |
| 2026-05-21 | `completed/045_audio_artifact_screening_and_quality_metadata.md` | Strengthened artifact screening and made validation state more explicit through smoke metrics, tests, and registry status. |
| 2026-05-21 | `completed/050_dependency_profiles_and_optional_providers.md` | Added the lightweight ACE Music remote backend, kept base dependencies empty, expanded local platform extras, and documented optional provider boundaries. |
| 2026-05-21 | `completed/065_acestep_repetition_quality_gate.md` | Added repetition/novelty-oriented artifact screening and wired it into ACE-Step quality reporting. |
| 2026-05-21 | `completed/0083_stable_audio_3_local_provider_spike.md` | Implemented and validated Stable Audio 3 Small Music as a package-owned local backend (Small validated; Medium deferred). |
| 2026-05-21 | `completed/0084_music_capability_residency_contract.md` | Exposed Core-friendly load/list/unload residency for local music engines without confusing remote discovery with local loaded state. |
| 2026-05-21 | `completed/0085_truthful_stable_audio_capability_registration_and_music_routing.md` | Registered Stable Audio Open Small as a real capability backend and aligned discovery/catalog routing truth. |
| 2026-05-21 | `completed/0086_repl_ux_and_default_model_routing_hardening.md` | Made the REPL discoverable and robust (engine/model routing, aligned model listing, downloads toggle, and data-driven defaults). |
| 2026-08-04 | `completed/0089_checkpoint_aware_caption_enhancement.md` | Added registry-driven caption sensitivity so structure/auto-lyrics render compact captions on guided XL checkpoints; 60s automated gate runs on XL sft (base pending; the full-bundle 60s control later failed listening on rhythm — 0090). |
| 2026-12-26 | `completed/064_moss_soundeffect_backend.md` | Added the `moss-soundeffect` sound-effect backend (a description with an optional negative prompt to 48 kHz mono clips of 0.1 to 30 s, Apache-2.0) for `OpenMOSS-Team/MOSS-SoundEffect-v2.0` on a package-owned torch runtime checked network by network and end to end against the reference; smoke-validated on Apple MPS (about a minute per clip at 100 steps, 6.6 GB resident); exposed on every surface and in the AbstractCore plugin as `text_to_audio`; CUDA not yet run. |
| 2026-12-25 | `completed/059_engine_table.md` | Declared every engine once in `abstractmusic.engines.ENGINES` (name, aliases, classes, extra, imports, credentials, download policy, CLI options and config fields, host prefix) and made the CLI, REPL, web UI, plugin, registry constants and `abstractmusic.backends` read it; adding an engine is one entry plus its backend module. |
| 2026-12-25 | `completed/061_abstractcore_plugin_end_to_end.md` | Ran the plugin against AbstractCore 2.43.2 with real weights (discovery, declarations, download plans, selection, generation, refusals, host keys) and fixed the two defects found: the host's `music_duration_s` was overridden by the registry default, and a planner's invented vocal language failed the request. |
| 2026-12-25 | `completed/062_operation_schema_from_capability_blocks.md` | Derived the plugin's per-task `parameter_schema` from the models' capability blocks (`request_parameter_schema`): typed fields with ranges, listed values and notes where a model takes them, nothing a model refuses. |
| 2026-12-25 | `completed/063_adversarial_review_abstractcore_integration.md` | Two independent reviewers attacked the plugin and AbstractCore's music surface; fixed every confirmed defect on the AbstractMusic side (Cantonese accepted, host length refused naming the key, `lyrics_to_music` from the lyrics input, `acestep` guidance key, host keys refused as request fields, seed bounds, `dependency_missing`) and opened the AbstractCore pull request for the rest. |
| 2026-12-24 | `completed/058_webui_demonstrator.md` | Added `abstractmusic webui`, a dependency-free local page that lists the runnable models with their machine state, builds a form per model from its capability record, downloads weights on request and generates through `MusicManager`; the shortest complete example of the public API. |
| 2026-12-24 | `completed/057_typed_request_fields_and_rendered_composition_plans.md` | Promoted `instrumental`, `positive_styles`, `negative_styles`, `bpm`, `keyscale`, `timesignature` to typed request fields refused by name where a model has no channel, and made `MusicManager` render a composition plan into section-tagged lyrics, styles and the length for ACE-Step 1.5, HeartMuLa, MiniMax-Music3 and ACE-Step XL (ElevenLabs still takes it as written). |
| 2026-12-24 | `completed/056_acestep15_native_runtime_provider.md` | Added the `acestep15` song backend (caption, lyrics, tempo, key and time signature to vocals or instrumentals, 10 to 600 s, MIT) for the native-layout `ACE-Step/Ace-Step1.5` turbo checkpoint on a package-owned torch runtime checked against the reference; smoke-validated on Apple MPS (30 s in 2.1 s of compute); CUDA not yet run. |
| 2026-12-24 | `completed/055_heartmula_optional_provider.md` | Added the `heartmula` song backend (style tags + lyrics to vocals or instrumentals, up to 480 s, Apache-2.0) on a package-owned torch runtime with HeartCodec; smoke-validated on Apple MPS; CUDA and CPU not yet run. |
| 2026-12-01 | `completed/0093_minimax_music3_local_backend.md` | Added the `minimax-music3` song backend (lyrics + description to vocals or instrumentals, up to 360 s) on package-owned MLX and torch runtimes; validated on Apple silicon (MLX, MPS) and CPU, CUDA not yet validated; shipped in 0.1.18 with the CLI run summary line. |

## Proposed work

| Item | Promotion criteria |
| --- | --- |
| `proposed/0080_text_planning_provider_contract_for_music.md` | Promote when advanced music quality requires LLM-generated captions/lyrics/metadata and a no-AbstractCore-dependency planner boundary is clear. |
| `proposed/0082_local_engine_priority_after_remote_baseline.md` | Promote when choosing the next local/open-weight engine spike after the two remote endpoint baseline. |
| `proposed/0087_truthful_music_provider_runtime_availability.md` | Promote before clients rely on provider lists for selectable music backends; provider availability must mean runnable in the connected deployment. |
| `proposed/0088_reference_floor_exemplar_review.md` | Promote before judging further local checkpoints against the reference floor; 7 of 7 matrix failures hinged on one entropy ratio and the exemplar has a near-silent tail. |
| `proposed/0091_stable_audio_documented_cli_command_fails_task_mismatch.md` | Promote before the next release: the documented `--backend stable-audio t2m` command fails at once (`Backend does not support task 'text_to_music'`); found in the 0.14.0 profile proof. |
| `proposed/0092_cli_prints_no_device_dtype_stable_audio_float32_and_duration.md` | Promote with 0091 for the remaining parts: the run summary line shipped in 0.1.18 (0093); `--json`, per-stage timings for the other local backends, the Stable Audio dtype report and its 11.9 s for 8 s duration remain. |
| `proposed/0094_minimax_music3_tempo_matching_by_seed_audition.md` | Promote when a requested tempo must be met: MiniMax-Music3 followed `--bpm` within 10% on 2 of 12 measured clips; audition short previews on several seeds and render the closest. |
| `proposed/0095_minimax_music3_validation_not_run_in_0_1_18.md` | Promote when NVIDIA, Linux or Windows hardware is available, or before widening the documented validation (torch beyond 45 s, other structure-fill shapes, remaining caption phrasings). |
| `proposed/0097_remove_abstractcore_2_41_compatibility_from_the_plugin.md` | Promote when AbstractCore 2.41.0 no longer needs support (the root profile and AbstractGateway both require a later AbstractCore). |
| `proposed/0098_process_wide_holder_for_resident_models.md` | Promote when a host builds two AbstractCore registries in one process (AbstractRuntime's standalone client, its item 1216): each capability instance holds its own copy of a resident model and an unload frees only one. |
| `proposed/0090_tempo_stability_gate.md` | Promote before trusting automated gates on rhythm: a listening-failed double-time opening passed every gate, and the candidate metric is fitted to one labeled example. |
| `proposed/0099_elevenlabs_sound_generation_backend.md` | Promote when a host without a GPU needs sound effects (every sound-effect backend is local PyTorch; AbstractCore's processor-only and Intel-Mac rows have no path) or when the owner asks for the remote path: ElevenLabs sound generation over the music backend's stdlib HTTP and credential, named by the caller, never a fallback. |
| `proposed/0100_moss_soundeffect_cuda_validation.md` | Promote when an NVIDIA GPU is available: `moss-soundeffect` is validated and measured on Apple MPS only, and AbstractCore 2.44.0's NVIDIA rows carry the MPS figure (12.4 GB request peak) with a "CUDA is not measured" note; the 16 GB NVIDIA verdict rests on it. |

## Deprecated work

| Deprecated | Item | Reason |
| --- | --- | --- |
| 2026-05-20 | `deprecated/0025_external_acestep_runtime_wrapper.md` | Removed the out-of-package ACE-Step runtime wrapper path; standalone package code is required. |
| 2026-05-21 | `deprecated/035_acestep_v15_backend_compatibility_hardening.md` | Superseded by the single-backend `acestep` contract; the old standalone `acestep-v15` path is no longer part of the supported surface. |
| 2026-05-21 | `deprecated/0081_music_install_profile_boundary.md` | Superseded by completed dependency-profile implementation. |
| 2026-05-21 | `deprecated/0075_stable_audio_open_small_validation.md` | Open Small validation is no longer tracked as separate planned work; keep it as an optional legacy backend and focus validation on Stable Audio 3. |
| 2026-05-21 | `deprecated/070_musicgen_small_optional_provider.md` | MusicGen Small remains an optional non-commercial backend, but we are not pursuing further validation/recommendation work as part of the core roadmap. |

## Completion process

When a planned item is complete:

1. Add a completion report to the item.
2. Set `Status: Completed` and `Completed: <YYYY-MM-DD>`.
3. Move it from `planned/` to `completed/`.
4. Update this overview, including counts and any changed priorities.
5. Run recurrent tasks whose conditions apply.

## Planning notes

- ACE-Step discovery/UI must stay on the single public `acestep` backend contract.
- Previous external-runtime smoke artifacts remain useful as references, but they do not define the
  supported package path.
- On Apple hardware, prefer PyTorch MPS for the `acestep` backend with clear CPU fallbacks for
  known unstable decode steps.
- No additional model should be marked recommended until it passes a real generation smoke test
  through AbstractMusic.
- The ACE-Step XL Turbo Diffusers checkpoint is the cleanest near-term improvement path
  because it uses a standard Diffusers pipeline layout and `AceStepPipeline`.
- `facebook/musicgen-small` is a useful small validation provider because it has a simple
  Transformers path and 300M weights, but it is CC BY-NC 4.0 and must not become the commercial
  default.
- `stabilityai/stable-audio-open-small` is a 341M gated short text-to-audio model worth tracking
  for sound effects/loops and Apple/Arm-friendly experiments, but it is not currently a strong
  default music model candidate.
- TinyMozart is small and local but is unconditional MIDI piano, not general prompt-to-music, and
  has no declared license in the Hugging Face metadata reviewed on 2026-05-15.
- Omni2Sound is useful research for multimodal audio/foley, but it is CC BY-NC 4.0, CUDA/script
  oriented, very large, and not suitable for a default commercial-capable music provider.
- ACE-Step 1.5's native-layout turbo checkpoint (MIT) is now the `acestep15` backend on a
  package-owned torch runtime (`completed/056_acestep15_native_runtime_provider.md`); the
  non-distilled `acestep-v15-base` and `-sft` repositories stay incompatible, and the XL Diffusers
  conversions stay on `acestep`.
- HeartMuLa (Apache-2.0) is now the `heartmula` backend on a package-owned torch runtime with
  HeartCodec (`completed/055_heartmula_optional_provider.md`); its extra installs the same five
  packages as the MiniMax-Music3 torch runtime.
- YuE Stage-1 is music-relevant and Apache-2.0, but it is not an end-to-end audio generator by
  itself. A YuE provider needs the Stage-2 and codec/upsampler path before it can satisfy
  AbstractMusic's generation goal.
- With ACE Music and ElevenLabs Music in the base package, remote coverage is sufficient for now.
  Future provider work should prioritize local/open-weight generation unless a remote endpoint
  proves a reusable abstraction needed by local engines.
- MiniMax-Music3 runs locally through `minimax-music3` (0093). Before marking it recommended,
  validate the CUDA path on NVIDIA hardware and align the registry memory figures with the
  measured peaks.
- MiniMax documents a `music-2.6-free` API model, but its pricing and access pages still frame
  music usage around token plans, pay-as-you-go balance, and limited-free quotas. Do not add it as
  a third remote backend unless a user explicitly wants that provider and accepts the access
  ambiguity.
- Stable Audio 3.0 Small now has an internal package-owned text-to-music path that passed focused
  30-second and 120-second validation runs at 16 steps. It is still a spike, not a recommended
  default, until broader prompt/seed and GPU validation are recorded.
- Stable Audio Open Small is registered and routed truthfully through the AbstractCore plugin as
  `abstractmusic:stable-audio`, but it remains a gated short-clip legacy backend and is not marked
  recommended.
