# Architecture

AbstractMusic is organized around a small public contract:

- `MusicManager`: user-facing facade that builds requests and delegates to a backend.
- `MusicBackend`: provider interface for local or remote-compatible generation engines.
- `AudioGenerationRequest`: normalized request object for text-to-music/audio, including optional
  structured composition plans.
- `GeneratedAsset`: binary media result with MIME type and metadata.
- Model capability registry: packaged metadata describing known providers and model constraints.

## Components

```mermaid
flowchart TB
    subgraph entry ["Entry points"]
        CLI["CLI / REPL<br/>abstractmusic"]
        LIB["Library<br/>MusicManager"]
        PLUGIN["AbstractCore plugin<br/>music capability"]
    end

    subgraph core ["Core contract"]
        MANAGER["MusicManager"]
        PLANNER["Prompt planner<br/>MusicPlanningRequest to MusicPromptPlan"]
        REQUEST["AudioGenerationRequest"]
        REGISTRY["Model capability registry<br/>packaged JSON metadata"]
        AVAIL["availability<br/>cache probe + endpoint probe"]
    end

    subgraph backends ["MusicBackend implementations"]
        REMOTE["Remote<br/>acemusic, elevenlabs"]
        LOCAL["Local<br/>acestep, stable-audio,<br/>stable-audio-3, diffusers, musicgen"]
        MINIMAX["Local<br/>minimax-music3"]
    end

    subgraph runtimes ["AbstractMusic-owned runtimes"]
        CONTRACT["abstractmusic.runtimes.minimax_music3<br/>contract: prompt format,<br/>sampling recipe, window plan"]
        TORCH["torch runtime<br/>CUDA, MPS, CPU"]
        MLX["MLX runtime<br/>Apple silicon"]
    end

    WEIGHTS[("Published weights<br/>Hugging Face cache")]
    ASSET["GeneratedAsset<br/>bytes + MIME + metadata"]
    STORE["MediaStore<br/>optional artifact persistence"]

    CLI --> MANAGER
    LIB --> MANAGER
    PLUGIN --> MANAGER
    PLUGIN --> REGISTRY
    PLUGIN --> AVAIL
    MANAGER --> PLANNER
    PLANNER --> REQUEST
    MANAGER --> REQUEST
    MANAGER --> REGISTRY
    REQUEST --> REMOTE
    REQUEST --> LOCAL
    REQUEST --> MINIMAX
    MINIMAX --> CONTRACT
    CONTRACT --> TORCH
    CONTRACT --> MLX
    TORCH --> WEIGHTS
    MLX --> WEIGHTS
    LOCAL --> WEIGHTS
    REMOTE --> ASSET
    LOCAL --> ASSET
    MINIMAX --> ASSET
    ASSET --> STORE
```

Heavy model runtimes load only inside a local backend, on the generation path. Every other box in
this diagram runs on the standard library plus packaged metadata.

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

In `staged` memory mode, the runtime releases the stage-1 components before it loads the stage-2
components; in `resident` mode it keeps all of them loaded; `auto` (the default) picks one of the two
from the machine's memory and reports the choice and its reason in the metadata (thresholds in
[MiniMax-Music3](minimax-music3.md#memory-modes-and-precision)). A runtime instance refuses a second
concurrent call with an error. The backend serializes loads, unloads and
generations with one lock per process, across backend instances, so two callers never hold two
copies of the weights. See
[MiniMax-Music3](minimax-music3.md) for usage and measurements.

## Discovery Flow

Discovery answers "what can this machine run right now" without loading a model.

```mermaid
flowchart LR
    ASK["available_providers(task)<br/>provider_details(task)"] --> REG["Registry<br/>runnable models per provider"]
    REG --> SPLIT{"Provider kind"}

    SPLIT -->|local| DEPS["Runtime extra installed?<br/>importlib.util.find_spec"]
    DEPS --> CACHE["Weights in the<br/>Hugging Face cache?"]
    CACHE --> STATE["Provider state<br/>usable + status + reason"]

    SPLIT -->|remote| KEY["API key configured?"]
    KEY --> PROBE["Probe endpoint<br/>all providers in parallel, 5s deadline"]
    PROBE --> STATE

    STATE --> USABLE["available_providers<br/>usable providers only"]
    STATE --> ALL["provider_details<br/>every provider, with reasons"]
```

## Provider Boundary

Provider-specific logic belongs in backends. The public API should not become ACE-Step-specific,
HeartMuLa-specific, or Diffusers-specific. Common concepts such as prompt, lyrics, duration,
format, seed, sample rate, and vocal language can be first-class request fields. Specialized
options should be explicit and documented.

## Text Planning Boundary

Text planning is a separate layer from backend generation. `MusicPlanningRequest` captures the
raw prompt, lyrics, duration, metadata hints, and model/backend context. A planner returns a
`MusicPromptPlan`; `compile_music_prompt_plan(...)` renders that plan into the deterministic
prompt/lyrics/metadata contract required by the selected backend. A planner can also provide a
provider-neutral `MusicCompositionPlan`; compatible backends translate it into their native
structured request shape, and incompatible backends ignore it rather than learning provider-specific
planning logic.

The built-in planner is dependency-free and low-confidence by design. AbstractMusic must not import
AbstractCore or any LLM runtime for planning. Hosts can inject a planner through `MusicManager` or
through AbstractCore plugin config (`music_text_planner`, `music_text_planner_instance`, or
`music_text_planner_factory`). This keeps the intelligence layer swappable while preserving a stable
backend request contract.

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

The plugin surface is bidirectional: AbstractCore can also discover AbstractMusic providers,
models, and operations through lightweight `available_providers(...)`, `provider_details(...)`,
`list_models(...)`, `list_operations(...)`, and `capability_catalog(...)` methods.

## Discovery Boundary

Discovery reads packaged model metadata and never loads a generation backend or imports
`torch`, `transformers`, or `diffusers`. Availability comes from `abstractmusic.availability`,
which is standard-library only:

- A local provider is usable when its runtime extra is installed and at least one of its models
  already has weights in the Hugging Face cache. Cache-root resolution mirrors `huggingface_hub`,
  so discovery looks where the loader will look, and presence honours the checked-out revision and
  shard index files.
- A remote provider is usable when an API key is configured and its endpoint answers. Remote
  providers are probed concurrently under a single 5-second deadline, and results are reused for a
  short window so repeated discovery calls do not re-probe.

`available_providers(...)` returns usable providers; `provider_details(...)` returns every known
provider with a `usable` flag and the reason it is not, so an empty list is always explainable.

## Dependency Boundary

Heavy runtime stacks must be imported lazily. The base package stays focused on contracts, manager
code, artifact helpers, docs, CLI/plugin shells, provider metadata, and stdlib-only remote clients.
The base default is `acemusic`, which calls a configured hosted ACE Music-compatible API and does
not install local ML libraries. The second remote client is `elevenlabs`, which is scoped to
ElevenLabs Music endpoints only. Local model engines live behind explicit extras such as `acestep`,
`stable-audio-3`, `minimax-music3`, `minimax-music3-mlx`, `diffusers`, `apple`, `gpu`, `all-apple`,
and `all-gpu`.
The `acestep` extra installs the supported local ACE-Step provider.
The `minimax-music3` extra installs only NumPy, Torch, Safetensors, Tokenizers, and Hugging Face
Hub for the torch runtime; `minimax-music3-mlx` installs MLX (macOS arm64 only), NumPy, Tokenizers,
and Hugging Face Hub for the MLX runtime.
The `stable-audio-3` extra installs only the top-level libraries needed by the internal Small Music
text-to-music path and intentionally excludes upstream Stable Audio runtime packages, UI, training,
LoRA, Flash-Attn, and audio codec libraries.

## Precision Policy

When official 8-bit model artifacts exist, prefer them for local providers. If no official 8-bit
artifact exists, prefer the smallest official 16-bit path before larger precision formats. Do not
invent unofficial quantized checkpoints as defaults.

On Apple hardware, prefer PyTorch MPS for standalone providers when supported. For local ACE-Step,
the `acestep` backend has an explicit CPU float32 fallback when MPS returns non-finite audio.

`minimax-music3` has no official 8-bit artifact. Its automatic precision runs the large components
in bfloat16 and the condition encoder and vocoder in float32 (an explicit `bfloat16` changes only
the large components; a half-precision vocoder is refused), refuses float16, and never encodes
non-finite audio: a non-finite value at any stage raises an error instead. On Apple silicon it
prefers MLX when installed; the MLX runtime can optionally load the language model with 8-bit
weights (`lm_bits=8`).

## Discovery Of Partially Downloaded Repositories

Some model repositories are downloaded partially by design. For `MiniMaxAI/MiniMax-Music3`,
AbstractMusic fetches only the component folders its runtimes read, so discovery checks those
folders rather than "any weights present": a half-finished download is reported by
`provider_details(...)` as not runnable, with the missing components in the reason. The provider
counts as installed when either of its runtimes is: the torch extra on any platform, or the MLX
extra on Apple silicon.
