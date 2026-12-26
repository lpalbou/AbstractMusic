# Architecture

AbstractMusic is organized around a small public contract:

- `MusicManager`: the facade that builds a request, asks the capability registry whether the model
  can honour it, and delegates generation to a backend.
- `abstractmusic.webui`: the local page (`abstractmusic webui`): a model list and a form per model
  read from the registry and the cache state, jobs over `MusicManager`, on the standard library's
  HTTP server. See [Web UI](webui.md).
- `MusicBackend`: the provider interface implemented by each engine (remote or local).
- `abstractmusic.engines`: the engine table. One `EngineSpec` per engine declares its name,
  aliases, backend and config classes, install extra and runtime imports, credentials, download
  policy, the CLI options it reads and the host config prefix; the CLI, the REPL, the web UI,
  the AbstractCore plugin, the registry's runnable kinds and `abstractmusic.backends` read it.
  Adding an engine is one entry here plus its backend module.
- `AudioGenerationRequest`: the normalized request (prompt, lyrics, duration, format, seed,
  the typed fields `instrumental`, `positive_styles`, `negative_styles`, `bpm`, `keyscale`,
  `timesignature`, optional composition plan, backend-specific `extra` keys).
- `GeneratedAsset`: the result: bytes, MIME type and metadata (what ran, and where each value came
  from).
- `MusicModelCapabilities` and `MusicModelCapabilitiesRegistry`: one typed capability block per
  model, and the registry that loads, queries and applies them (`find_models`, `decide_request`,
  `capability_matrix`). See [Capabilities](capabilities.md).

## Components

```mermaid
flowchart TB
    subgraph entry ["Entry points"]
        CLI["CLI / REPL<br/>abstractmusic t2m, repl, models"]
        LIB["Library<br/>MusicManager"]
        PLUGIN["AbstractCore plugin<br/>music capability"]
        WEBUI["Web UI<br/>abstractmusic webui"]
    end

    subgraph decide ["Capability layer"]
        REGISTRY["Capability registry<br/>MusicModelCapabilities per model<br/>(packaged JSON)"]
        DECIDE["decide_request<br/>accept / refuse / unknown"]
        FIND["find_models<br/>abstractmusic models"]
    end

    subgraph core ["Request path"]
        MANAGER["MusicManager"]
        PLANNER["Prompt planner<br/>MusicPlanningRequest to MusicPromptPlan"]
        REQUEST["AudioGenerationRequest"]
        AVAIL["availability<br/>cache check + endpoint probe"]
    end

    subgraph backends ["MusicBackend implementations"]
        REMOTE["Remote<br/>elevenlabs, acemusic (self-hosted ACE-Step API)"]
        LOCAL["Local<br/>acestep, stable-audio,<br/>stable-audio-3, diffusers, musicgen"]
        MINIMAX["Local<br/>minimax-music3"]
        HEART["Local<br/>heartmula"]
        ACE15["Local<br/>acestep15"]
        MOSS["Local<br/>moss-soundeffect"]
    end

    subgraph runtimes ["AbstractMusic-owned runtimes"]
        CONTRACT["abstractmusic.runtimes.minimax_music3<br/>contract: prompt format,<br/>sampling recipe, window plan"]
        TORCH["torch runtime<br/>CUDA, MPS, CPU"]
        MLX["MLX runtime<br/>Apple silicon"]
        HCONTRACT["abstractmusic.runtimes.heartmula<br/>contract + torch runtime<br/>CUDA, MPS, CPU"]
        A15CONTRACT["abstractmusic.runtimes.acestep15<br/>contract + torch runtime<br/>CUDA, MPS, CPU"]
        MOSSCONTRACT["abstractmusic.runtimes.moss_soundeffect<br/>contract + torch runtime<br/>CUDA, MPS, CPU"]
    end

    WEIGHTS[("Published weights<br/>Hugging Face cache")]
    ASSET["GeneratedAsset<br/>bytes + MIME + metadata"]
    STORE["MediaStore<br/>optional artifact persistence"]

    CLI --> FIND
    CLI --> MANAGER
    LIB --> MANAGER
    PLUGIN --> MANAGER
    PLUGIN --> AVAIL
    PLUGIN --> REGISTRY
    WEBUI --> REGISTRY
    WEBUI --> AVAIL
    WEBUI --> MANAGER
    FIND --> DECIDE
    MANAGER --> DECIDE
    DECIDE --> REGISTRY
    MANAGER --> PLANNER
    PLANNER --> REQUEST
    MANAGER --> REQUEST
    REQUEST --> REMOTE
    REQUEST --> LOCAL
    REQUEST --> MINIMAX
    REQUEST --> HEART
    REQUEST --> ACE15
    REQUEST --> MOSS
    MINIMAX --> CONTRACT
    CONTRACT --> TORCH
    CONTRACT --> MLX
    HEART --> HCONTRACT
    ACE15 --> A15CONTRACT
    MOSS --> MOSSCONTRACT
    TORCH --> WEIGHTS
    MLX --> WEIGHTS
    HCONTRACT --> WEIGHTS
    A15CONTRACT --> WEIGHTS
    MOSSCONTRACT --> WEIGHTS
    LOCAL --> WEIGHTS
    REMOTE --> ASSET
    LOCAL --> ASSET
    MINIMAX --> ASSET
    HEART --> ASSET
    ACE15 --> ASSET
    MOSS --> ASSET
    ASSET --> STORE
```

The capability layer sits between the entry points and the backends: every request reaches a
backend only after `decide_request` accepted it for the model that backend runs. Heavy model
runtimes load only inside a local backend, on the generation path; every other box runs on the
standard library plus packaged metadata.

## Request Lifecycle

```mermaid
sequenceDiagram
    participant U as CLI / Python / AbstractCore
    participant M as MusicManager
    participant R as Capability registry
    participant P as Prompt planner
    participant B as Backend
    U->>M: generate_audio(prompt, **request)
    M->>M: model named by the manager = model the backend runs?
    M->>R: decide_request(model block, request)
    alt refuse
        R-->>M: refusals
        M-->>U: MusicRequestError (names the value and what is accepted)
    else accept or unknown
        R-->>M: notes (emitted as warnings)
        opt planning, auto_lyrics or lyrics="auto"
            M->>P: plan, then compile for this model
            P-->>M: prompt, lyrics, values the model takes (others recorded, not sent)
        end
        M->>B: AudioGenerationRequest
        B->>B: own checks (limits, device, dtype, seed, extra keys)
        B-->>M: GeneratedAsset (exact length or an error)
        M-->>U: asset with format_source, task_source, capability_check
    end
```

The CLI adds its own checks before the manager: an engine must be named (`--backend`) or derived
from a registry `--model-id`; an option the selected engine does not read is an error; the output
paths must be writable.

## Runtimes Layer

Most local backends drive an existing model library (Diffusers, Transformers, or vendored model
code). `abstractmusic.runtimes` holds model runtimes that AbstractMusic implements itself, on top of
low-level array libraries only. Its first family is `abstractmusic.runtimes.minimax_music3`, which
runs the published `MiniMaxAI/MiniMax-Music3` weights:

- `contract` describes the checkpoint in plain Python: the prompt format, the sampling recipe and
  its defaults, the flow-matching window plan, and the runtime interface every runtime implements.
- `torch_runtime` implements it with PyTorch on CUDA, Apple MPS, or CPU.
- `mlx_runtime` implements it with MLX on Apple silicon.
- `weights` resolves and verifies the component folders in the Hugging Face cache, downloading
  them only when the caller allows it.

Importing `abstractmusic.runtimes` or the contract imports no runtime. The backend
(`MiniMaxMusic3Backend`) owns request validation, lyrics and caption handling, and metadata;
`select_runtime` picks MLX on Apple silicon when it is installed and torch otherwise, without
importing either. Neither runtime depends on `diffusers` or `transformers`.

The second family is `abstractmusic.runtimes.heartmula`, which runs
`HeartMuLa/HeartMuLa-oss-3B-happy-new-year` with `HeartMuLa/HeartCodec-oss-20260123` on the same
rule: `contract` (the 9-slot frame layout, the prompt encoding, the sampling recipe, the codec
window plan), `torch_modules` (the Llama-shaped backbone and depth decoder, the codec's residual
quantizer, flow estimator and convolutional decoder, built from the checkpoints' `config.json`),
`torch_runtime` (PyTorch on CUDA, MPS or CPU) and `weights` (the three repositories in the cache).
The third family is `abstractmusic.runtimes.acestep15`, which runs the native-layout
`ACE-Step/Ace-Step1.5` repository (the guidance-distilled turbo diffusion transformer, its Oobleck
VAE and the Qwen3-Embedding-0.6B text encoder) without Diffusers: `contract` (prompt and lyrics
templates, limits, the shifted Euler schedule and the wavelet-domain correction constants),
`torch_modules` (the Qwen3 encoder, the condition encoders, the diffusion transformer with its
alternating sliding and full attention, the Oobleck decoder, the Haar wavelet correction),
`torch_runtime` (PyTorch on CUDA, MPS or CPU; tiled VAE decoding) and `weights` (one repository,
nine files). The fourth family is `abstractmusic.runtimes.moss_soundeffect`, which runs
`OpenMOSS-Team/MOSS-SoundEffect-v2.0` (a flow-matching diffusion transformer, a Qwen3-1.7B text
encoder and a DAC-VAE decoder) for sound effects: `contract` (the prompt cleaning and duration tag,
limits, the shifted Euler schedule, the fingerprint of the published tokenizer), `torch_modules`
(the diffusion transformer with self- and cross-attention and adaptive layer norms, the DAC decoder
with weight-norm folding and snake activations), `torch_runtime` (PyTorch on CUDA, MPS or CPU;
batched classifier-free guidance; the VAE checkpoint read with weights-only unpickling) and
`weights` (one repository, eleven files). The Qwen3 decoder the ACE-Step 1.5 and MOSS-SoundEffect
families share lives in `abstractmusic.runtimes.torch_qwen3`. Primitives the families share (RMSNorm, rotary embeddings, attention, weight-norm
folding, a KV cache, safetensors readers and parameter assignment) live in
`abstractmusic.runtimes.torch_common`.
Every tensor a runtime reads is checked against the checkpoint headers before any weights load; a
missing tensor or a shape change is an error.

```mermaid
flowchart LR
    REQ["AudioGenerationRequest<br/>description + lyrics"] --> BACKEND["MiniMaxMusic3Backend<br/>validation, lyrics tags,<br/>caption hints, metadata"]
    BACKEND --> SELECT{"select_runtime<br/>auto / mlx / torch"}
    SELECT -->|Apple silicon + mlx| MLXRT["MLX runtime"]
    SELECT -->|otherwise| TORCHRT["torch runtime<br/>CUDA, then MPS, then CPU"]
    MLXRT --> AR["Stage 1: language model<br/>+ depth decoder<br/>25 frames per second"]
    TORCHRT --> AR
    AR --> FLOW["Stage 2: flow-matching<br/>transformer, windowed"]
    FLOW --> VOC["Vocoder<br/>44.1 kHz stereo"]
    VOC --> WAV["WAV bytes + metadata"]
```

```mermaid
flowchart LR
    HREQ["AudioGenerationRequest<br/>tags + lyrics"] --> HBACKEND["HeartMuLaBackend<br/>validation, tags, metadata"]
    HBACKEND --> HAR["3B language model<br/>+ depth decoder<br/>12.5 frames per second, CFG"]
    HAR --> HCODEC["HeartCodec: RVQ sum,<br/>flow estimator (372-code windows),<br/>convolutional decoder"]
    HCODEC --> HWAV["WAV 48 kHz stereo<br/>+ metadata"]
```

```mermaid
flowchart LR
    AREQ["AudioGenerationRequest<br/>caption + lyrics + metas"] --> ABACKEND["AceStep15Backend<br/>validation, templates, metadata"]
    ABACKEND --> AENC["Qwen3-Embedding text encoder<br/>+ lyric and timbre encoders"]
    AENC --> ADIT["Diffusion transformer<br/>8 Euler steps, shift 3, DCW<br/>25 latent frames per second"]
    ADIT --> AVAE["Oobleck VAE decoder<br/>tiles of 256 frames"]
    AVAE --> AWAV["WAV 48 kHz stereo<br/>peak -1 dBFS + metadata"]
```

In `staged` memory mode, the runtime releases the stage-1 components before it loads the stage-2
components; in `resident` mode it keeps all of them loaded; `auto` (the default) picks one of the two
from the machine's memory and reports the choice and its reason in the metadata (thresholds in
[MiniMax-Music3](minimax-music3.md#memory-modes-and-precision)). A runtime instance refuses a second
concurrent call with an error. The backend serializes loads, unloads and
generations with one lock per process, across backend instances, so two callers never hold two
copies of the weights. See
[MiniMax-Music3](minimax-music3.md) for usage and measurements. HeartMuLa has the same two memory
modes without `auto` (`resident` is the default) and the same per-process lock; see
[HeartMuLa](heartmula.md). ACE-Step 1.5 keeps its four networks resident (5.5 GB in bfloat16) under
the same lock; see [ACE-Step 1.5](acestep15.md). MOSS-SoundEffect keeps its three networks resident
(6.6 GB in bfloat16) under the same lock; see [MOSS-SoundEffect](moss-soundeffect.md).

## Discovery Flow

Discovery answers "what can this machine run right now" without loading a model.

```mermaid
flowchart LR
    ASK["available_providers(task)<br/>provider_details(task)"] --> REG["Registry<br/>runnable models per provider"]
    REG --> SPLIT{"Provider kind"}

    SPLIT -->|local| DEPS["Runtime extra installed?<br/>importlib.util.find_spec"]
    DEPS --> CACHE["Weights in the Hugging Face cache,<br/>complete as the model's download declares?"]
    CACHE --> STATE["Provider state<br/>usable + status + reason"]

    SPLIT -->|remote| KEY["API key configured?"]
    KEY --> PROBE["Probe endpoint<br/>all providers in parallel, 5s deadline"]
    PROBE --> STATE

    STATE --> USABLE["available_providers<br/>usable providers only"]
    STATE --> ALL["provider_details<br/>every provider, with reasons"]
```

## Provider Boundary

Provider-specific logic belongs in backends, and every backend states what it does with a request
in its model's capability block. The public API stays provider-neutral: prompt, lyrics, duration,
format, seed, sample rate, vocal language and the controls are first-class request fields, and a
field a model cannot honour is refused rather than ignored. Engine-specific options (runtime,
memory mode, shift, pipeline class, base URLs) are explicit flags, Python arguments or host config
keys, accepted only by the engines that read them.

## Text Planning Boundary

Text planning is a separate layer from backend generation. `MusicPlanningRequest` captures the
raw prompt, lyrics, duration, metadata hints, and model/backend context. A planner returns a
`MusicPromptPlan`; `compile_music_prompt_plan(...)` renders that plan for the selected backend.
Values the planner chose (a tempo, a key, a language) are sent only to a model that takes them and
are otherwise recorded under `planner_values_not_sent`. A composition plan goes as written only to
a model that takes one (ElevenLabs); for the song models that read `[section]` tags and style words
(`inputs.composition_plan` is `prompt`) `MusicManager` renders it into the lyrics, the styles and
the length (`abstractmusic.composition`); on any other model it is refused.

The built-in planner is dependency-free and low-confidence by design. AbstractMusic does not import
AbstractCore or any LLM runtime for planning. Hosts can inject a planner through `MusicManager` or
through AbstractCore plugin config (`music_text_planner`, `music_text_planner_instance`, or
`music_text_planner_factory`). In `auto` mode the configured planner is used, or the deterministic
one when none is configured (recorded); a configured planner that fails raises; `required` without a
planner raises.

For `minimax-music3`, whose caption is its only conditioning input, the compile step bounds what a
planner may change: without prompt enhancement a planner changes nothing but lyrics requested with
auto-lyrics; with it, the user's prompt stays verbatim at the start and the planner's descriptive
wording follows. A phrase check discards the planner's wording, with a note, when it recognises a
tempo, key, time signature or language the request did not give, or a contradiction with the lyrics
or the instrumental request; it cannot catch every paraphrase, so the caption actually sent is
recorded in the metadata.

When hosted by AbstractCore, the plugin may also use a narrow host text-generation service if the
host supplies one structurally through context/config. AbstractMusic only calls `generate_text(...)`
or `generate_structured(...)`, records planner provenance, and never receives raw AbstractCore
provider/facade objects.

## Configuration Boundary

Environment variables carry credentials only: `ELEVENLABS_API_KEY`, `ACEMUSIC_API_KEY`, and the
Hugging Face token variables (`HF_TOKEN`, `HUGGINGFACE_HUB_TOKEN`, `HUGGING_FACE_HUB_TOKEN`);
Hugging Face's own cache variables locate the cache. Every setting is a CLI flag, a Python argument
or an AbstractCore host config key (`music_<name>`, or `music_<backend>_<name>` for one backend,
which wins). A configuration variable that earlier versions read changes nothing: the CLI names it
in one `NOTE:` line with its replacement, and plugin results list it under `ignored_environment`.

## Discovery Boundary

Discovery reads packaged model metadata and never loads a generation backend or imports
`torch`, `transformers`, or `diffusers`. Availability comes from `abstractmusic.availability`,
which is standard-library only:

- A local provider is usable when its runtime extra is installed and at least one of its models
  already has weights in the Hugging Face cache. Cache-root resolution mirrors `huggingface_hub`,
  so discovery looks where the loader will look, and presence honours the checked-out revision and
  shard index files.
- A remote provider is usable when an API key is configured and its endpoint answers with a success
  status. HTTP 401 and 403 are `unauthorized`, 410 `retired`, 404, 429 and other errors
  `unavailable`, no answer `unreachable`. Remote providers are probed concurrently under a single
  5-second deadline, and results are reused for a short window so repeated discovery calls do not
  re-probe.

`available_providers(...)` returns usable providers; `provider_details(...)` returns every known
provider with a `usable` flag and the reason it is not, so an empty list is always explainable.
When the host names no backend, the plugin's provider priorities decide, and every local backend
ranks above every remote one, so such a request never leaves the machine: ACE-Step 30, ACE-Step
1.5 25, MiniMax-Music3 20, HeartMuLa 15, Stable Audio 3 10, Stable Audio 8, Diffusers 0, ElevenLabs -5,
ACE Music -10.

The CLI's `abstractmusic models --usable` and the no-engine message use the same local rule but
never probe a remote endpoint: a remote engine counts as usable when its key is set.

## Dependency Boundary

Heavy runtime stacks are imported lazily. The base package holds contracts, manager code, artifact
helpers, the CLI and plugin shells, the registry, and standard-library remote clients (ElevenLabs
Music, and the ACE-Step chat-completions protocol of self-hosted ACE-Step API servers). Local
engines live behind explicit extras such as `acestep`, `stable-audio`, `stable-audio-3`,
`musicgen`, `minimax-music3`, `minimax-music3-mlx`, `heartmula`, `acestep15`, `moss-soundeffect`,
`diffusers`, `apple`, `gpu`, `all-apple`, and `all-gpu`. The `minimax-music3`, `heartmula`, `acestep15`
and `moss-soundeffect` extras install only NumPy, Torch,
Safetensors, Tokenizers, and Hugging Face Hub for the torch runtimes; `minimax-music3-mlx` installs
MLX (macOS arm64 only), NumPy, Tokenizers, and Hugging Face Hub. Stable Audio Open Small and Stable Audio 3 run on inference
code bundled under `abstractmusic.vendor` (modified copies of Stability AI's MIT-licensed code), so
their extras exclude the upstream runtime packages, UI, training, LoRA and Flash-Attn.

## Precision And Device Policy

When official 8-bit model artifacts exist, prefer them for local providers. If no official 8-bit
artifact exists, prefer the smallest official 16-bit path. Do not invent unofficial quantized
checkpoints as defaults.

An explicit device or precision is used as named, or refused when the backend knows it cannot run
it. `auto` lets the backend choose and record its choice. A failure on Apple MPS is an error; with
`device="auto"` and the opt-in `auto_retry_cpu_on_mps_error` (CLI `--allow-cpu-retry`, plugin
`music_allow_cpu_retry`), ACE-Step, Stable Audio, Stable Audio 3 and Diffusers retry once on the CPU
and record `device_fallback_from`.

`minimax-music3` has no official 8-bit artifact. Its automatic precision runs the large components
in bfloat16 and the condition encoder and vocoder in float32 (an explicit `bfloat16` changes only
the large components; a half-precision vocoder is refused), refuses float16, and never encodes
non-finite audio: a non-finite value at any stage raises an error instead. On Apple silicon it
prefers MLX when installed; the MLX runtime can optionally load the language model with 8-bit
weights (`lm_bits=8`).

`heartmula` has no official 8-bit artifact either: the model is published in float32 and runs its
language model in bfloat16 on CUDA or MPS and in float32 on the CPU, the codec always in float32;
float16 is refused and non-finite values at any stage are an error.

`acestep15` runs the checkpoint as published: its three transformers in bfloat16 on CUDA or MPS and
in float32 on the CPU, the VAE decoder always in float32; float16 is refused and non-finite values
are an error. On Apple MPS, bfloat16 attention uses an explicit causal mask (torch 2.12), so the
text encoder's outputs there match the CPU's.

`moss-soundeffect` follows the same rule: its text encoder and diffusion transformer run in
bfloat16 on CUDA or MPS and in float32 on the CPU, with the timestep MLPs, modulation tables and
layer norms kept in float32 as the reference evaluates them, and its VAE decoder always in float32;
float16 is refused and non-finite values are an error. The output is written as the decoder
renders it, without normalisation.

## Discovery Of Partially Downloaded Repositories

Some model repositories are downloaded partially by design. For `MiniMaxAI/MiniMax-Music3`,
AbstractMusic fetches only the component folders its runtimes read, so discovery checks those
folders rather than "any weights present": a half-finished download is reported by
`provider_details(...)` as not runnable, with the missing components in the reason. Every other
local model is checked the same way against its own declared download (its files, the whole
Diffusers pipeline, the repositories it requires). HeartMuLa declares its model files and the two
repositories it requires (codec and tokenizer), so a missing codec is reported the same way;
ACE-Step 1.5 declares its nine files, so the repository's unused language-model folder is neither
fetched nor required; MOSS-SoundEffect declares its eleven files, so the tokenizer's redundant
vocabulary files and the README are not fetched. The
MiniMax-Music3 provider counts as installed when either of its runtimes is: the torch extra on any
platform, or the MLX extra on Apple silicon.
