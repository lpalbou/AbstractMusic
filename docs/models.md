# Music Models

AbstractMusic keeps its model catalogue in `src/abstractmusic/assets/music_model_capabilities.json`.
Every record carries a typed capability block (`MusicModelCapabilities`): what the model takes, what
it writes, its limits, its runtime and its licence. That block decides every request: a value the
model cannot honour is refused before generation. [Capabilities](capabilities.md) explains the
block, how to query it (`abstractmusic models`, `find_models`, `decide_request`) and shows the
generated capability matrix; this page describes each model in prose.

The registry never changes the model you name. On the CLI, a model is a Hugging Face repo id
(`--model-id`); local checkpoint directories are not accepted there. In Python,
`MiniMaxMusic3BackendConfig`, `HeartMuLaBackendConfig` and `AceStep15BackendConfig` also accept a
`cache_dir` and a local directory laid out like their model repository. Remote engines run their own model only.

## Licence fields

Each block's `licence` group records the licence name and URL, `commercial_use` (`allowed`,
`conditional`, `not_allowed`, or `null` when not established) and the conditions. The flat record
keeps `license`, `license_url`, `license_conditions` and `commercial_allowed` (true only for
`allowed`). Filter with `abstractmusic models --commercial allowed|conditional|not-allowed`.

## Models this package can run

`abstractmusic models` lists them (all of them, or with `--usable` the ones you can run here now).

- `elevenlabs/music_v1` (engine `elevenlabs`, remote, recommended): text-to-music with optional
  lyrics and composition plans, MP3 output, 3 to 600 s. It calls only ElevenLabs Music endpoints;
  voice and text-to-speech belong in AbstractVoice. API access needs a paid ElevenLabs plan.
  ElevenLabs has deprecated `music_v1` and will remove it on 2027-01-31 (replacement `music_v2_5`,
  not yet supported here); results carry a `deprecation` entry. ElevenLabs Music Terms:
  commercial rights depend on the plan (`commercial_use: conditional`).
- `ACE-Step/Ace-Step1.5` (engine `acestep15`, local, the engine's only model): the native-layout
  ACE-Step 1.5 repository: the guidance-distilled turbo diffusion transformer, its Oobleck VAE and
  the Qwen3-Embedding-0.6B text encoder, 6.33 GB in nine files, downloaded only on request. A
  caption and lyrics to a song with sung vocals, or an instrumental, 10 to 600 s, WAV at 48 kHz
  stereo, exactly the requested length; tempo (30 to 300), key, time signature (2, 3, 4, 6) and the
  vocal language (49 codes) are inputs; 8 Euler steps by default (1 to 20), shift 1, 2 or 3, no
  guidance value (one is refused). AbstractMusic-owned PyTorch runtime (CUDA, MPS, CPU; no
  `diffusers`, `transformers` or upstream code), checked network by network against the reference
  in float32. Smoke-validated on Apple MPS in bfloat16 (30 s, 120 s and 600 s songs, 0.07 to 0.12 s of
  compute per second of audio); CUDA has not been run. MIT for the model and VAE, Apache-2.0 for the
  text encoder (`commercial_use: allowed`). Lyric recall, language, tempo and key adherence have not
  been measured. See [ACE-Step 1.5](acestep15.md).
- `OpenMOSS-Team/MOSS-SoundEffect-v2.0` (engine `moss-soundeffect`, local, the engine's only model):
  sound effects (`text_to_audio`, its only task) from a description in English or Chinese, with an
  optional negative prompt; a 1.3B flow-matching diffusion transformer, a Qwen3-1.7B text encoder
  and a DAC-VAE decoder, 11.23 GB in eleven files, downloaded only on request. WAV at 48 kHz mono,
  0.1 to 30 s, exactly the requested length (to a tenth of a second); 100 Euler steps by default
  (1 to 500), guidance 4.0 (1 to 20), shift 5 (1 to 20); every request renders the whole 30 s
  latent. AbstractMusic-owned PyTorch runtime (CUDA, MPS, CPU; no `diffusers`, `transformers` or
  upstream code), checked network by network and end to end against the reference in float32.
  Smoke-validated on Apple MPS in bfloat16 (3 to 30 s clips, about 63 s of compute per clip at 100
  steps, 6.6 GB resident); CUDA has not been run. Apache-2.0 (`commercial_use: allowed`).
  Adherence to the description has not been measured. See [MOSS-SoundEffect](moss-soundeffect.md).
- `ACE-Step/acestep-v15-xl-turbo-diffusers` (engine `acestep`, local, recommended, the engine's
  default): text-to-music with lyrics, MIT. Guidance-distilled: 8 steps, and no guidance value
  (one is refused). 10 to 600 s, WAV at 48 kHz, exactly the requested length. Package-owned
  orchestration around Diffusers `AceStepPipeline`; no external ACE-Step source tree. Tolerates
  template caption expansion (`--enhance-prompt`) and can benefit from it.
- `ACE-Step/acestep-v15-xl-sft-diffusers` and `ACE-Step/acestep-v15-xl-base-diffusers` (engine
  `acestep`, local): the XL supervised fine-tuned and base variants, not guidance-distilled: 50 steps
  and guidance 7.0 by default. Smoke-tested on MPS bfloat16 with raw short prompts (seed-sensitive);
  long template captions degrade them, so keep `--enhance-prompt` off.
- `MiniMaxAI/MiniMax-Music3` (engine `minimax-music3`, local; the engine's default with the PyTorch
  runtime, `--lm-bits` or `--dtype float32`): songs with
  sung vocals, or instrumentals, from lyrics and a description, up to 360 s, WAV at 44.1 kHz stereo
  (the model card says 32 kHz; the published vocoder produces 44.1 kHz). AbstractMusic-owned
  runtimes: MLX on Apple silicon and PyTorch on CUDA, MPS or CPU; about 28.6 GB of weights,
  downloaded only on request. Run on Apple silicon through MLX (up to 360 s) and PyTorch MPS (20,
  30 and 45 s), and in one 8 s CPU generation; NVIDIA CUDA, Linux and Windows have not been run.
  MiniMax-Music3 Community License (`commercial_use: conditional`): commercial use is permitted
  under conditions (display "MiniMax-Music3" in a commercial product, separate authorization above
  USD 20 million yearly revenue, safeguards for hosted services, acceptable-use policy, notice
  retention, indemnification). See [MiniMax-Music3](minimax-music3.md).
- `AbstractFramework/minimax-music3-8bit` (12.6 GB; the engine's default on the MLX runtime) and
  `AbstractFramework/minimax-music3-4bit` (9.6 GB) (engine `minimax-music3`, local): pre-quantized
  packages of MiniMax-Music3 for the MLX runtime on Apple silicon. They are complete models: the
  published weights do not need to be on the machine. Same capabilities, limits and licence as the published model; smaller
  download and lower memory. The PyTorch runtime does not read them. See
  [Pre-quantized packages](minimax-music3.md#pre-quantized-packages-apple-silicon).
- `HeartMuLa/HeartMuLa-oss-3B-happy-new-year` (engine `heartmula`, local, the engine's only model):
  songs with sung vocals, or instrumentals, from comma-separated style tags and lyrics, up to 480 s,
  WAV at 48 kHz stereo, exactly the requested length. AbstractMusic-owned PyTorch runtime (CUDA,
  MPS, CPU) over three repositories: the 3B language model (15.8 GB), the paired codec
  `HeartMuLa/HeartCodec-oss-20260123` (6.6 GB) and the `HeartMuLa/HeartMuLaGen` tokenizer; 22.4 GB
  in all, downloaded only on request. Smoke-validated on Apple MPS in bfloat16 (8 s and 15 s songs);
  CUDA and the CPU have not been run on the real weights. Apache-2.0 for the model, the codec and
  the tokenizer (`commercial_use: allowed`). Tempo, key and time signature are not inputs; language,
  lyric recall and tag adherence have not been measured. See [HeartMuLa](heartmula.md).
- `stabilityai/stable-audio-3-small-music` (engine `stable-audio-3`, local, gated, the engine's
  default): text-to-music up to 120 s, 44.1 kHz stereo, 8 steps by default. Stability AI Community
  License plus text-encoder terms (`commercial_use: conditional`). Weights load strictly: a
  checkpoint that does not match the model is an error. Text-to-music only here; LoRA, inpainting,
  continuation and audio-to-audio are not implemented.
- `stabilityai/stable-audio-3-small-sfx` (engine `stable-audio-3`, local, gated): sound effects
  (`text_to_audio`, its only task), up to 120 s, 5 s when no length is requested (on the CLI, in
  Python and through AbstractCore). Model-card settings: 8 steps, `cfg_scale` 1.0, `pingpong` sampler, no negative
  prompt.
- `stabilityai/stable-audio-3-medium` (engine `stable-audio-3`, local, gated): up to 380 s,
  heavier and GPU-oriented; not recommended.
- `stabilityai/stable-audio-open-small` (engine `stable-audio`, local, gated): short sound effects
  and loops (`text_to_audio`), up to 11 s, returned at the requested length. Stability AI Community
  License.
- `facebook/musicgen-small` (engine `musicgen`, local): 300M text-to-music model through
  Transformers, instrumental only, up to 30 s, exactly the requested length. CC BY-NC 4.0
  (non-commercial).

The `diffusers` engine runs any Diffusers audio checkpoint you name with `--model-id`; its block is
`registry.generic_capabilities("diffusers")`, and the checkpoint's licence is yours to check.

Each record's `status` names its validation level (see [Evidence](capabilities.md#evidence)).

## Catalogue entries this package cannot run

`abstractmusic models --all` and `find_models(..., include_unrunnable=True)` include them.

- `acemusic/ace-step-api` (engine `acemusic`, status `retired-hosted-endpoint`): the hosted ACE Music
  service (`api.acemusic.ai`) has retired the chat-completions API the `acemusic` backend speaks
  (HTTP 410). The backend works with a self-hosted ACE-Step API server (`--acemusic-base-url`); the
  hosted service's task API is not implemented here.
- `ACE-Step/acestep-v15-base`, `ACE-Step/acestep-v15-sft` (status
  `incompatible-native-runtime-layout`): the non-distilled checkpoints in the native ACE-Step
  repository layout, which `AceStepPipeline` cannot load and the `acestep15` runtime (turbo only)
  does not run. Running one fails before any weights load, with an error that names the loadable
  alternatives.
- `m-a-p/YuE-s1-7B-anneal-en-cot` (planned research): Apache-2.0 YuE Stage-1 model; not an
  end-to-end audio checkpoint by itself.
- `LH-Tech-AI/TinyMozart_v2_85M` (research): small unconditional MIDI piano generator, licence not
  declared.
- `Dalision/Omni2Sound` (research): CC BY-NC 4.0 multimodal audio generation.

The 5 Hz language-model checkpoints such as `ACE-Step/acestep-5Hz-lm-0.6B` are planner/code models,
not end-to-end music generators, and are not listed.

## Precision

Prefer official 8-bit artifacts when available, then official 16-bit artifacts; none of the listed
models publishes an official 8-bit checkpoint. MiniMax-Music3's MLX runtime can load its language
model with 8-bit weights (`--lm-bits 8`). HeartMuLa is published in float32 and runs its language
model in bfloat16 on a GPU (float32 on the CPU), its codec always in float32; float16 is refused.
ACE-Step 1.5 (`acestep15`) runs its three transformers in bfloat16 on a GPU (float32 on the CPU)
and its VAE decoder always in float32; float16 is refused. MOSS-SoundEffect (`moss-soundeffect`)
follows the same rule for its text encoder and diffusion transformer, keeping the timestep MLPs,
modulation tables and layer norms in float32 as the reference does; its VAE decoder is float32.

An explicit `--dtype` or `--device` is used as named, or refused when the backend knows it cannot
run it. With `auto`, each backend chooses and records its choice: ACE-Step picks bfloat16 on
CUDA, bfloat16 on MPS when the PyTorch stack supports it (else float32), and float32 on the CPU. A
failure on Apple MPS is an error unless you opt into one CPU retry with `--allow-cpu-retry`
(ACE-Step, Stable Audio, Stable Audio 3, Diffusers; `--device auto` only), which the run line and
metadata record as `device_fallback_from`.
