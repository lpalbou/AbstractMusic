"""The engine table: every fact about an engine that the rest of the package reads, stated once.

An engine is a backend kind (`acestep15`, `elevenlabs`, ...). The CLI, the REPL, the web UI,
the AbstractCore plugin, the capability registry and `abstractmusic.backends` all used to carry
their own list of engine names, aliases, option ownership, import names and class names. They
read this table instead, so adding an engine is one `EngineSpec` here plus its backend module.

The module is import-light: it names backend modules and classes as strings and imports them
only through `load_backend`, so `abstractmusic --help` and the registry never import Torch.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

__all__ = [
    "ENGINES",
    "EngineSpec",
    "engine",
    "engine_for_backend_id",
    "engine_names",
    "load_backend",
    "option_owners",
    "resolve_engine_name",
]


@dataclass(frozen=True)
class EngineSpec:
    """One engine, declared once.

    `options` are the CLI destinations (`args.<dest>`) this engine reads, mapped to the field of
    its config dataclass they set; `None` means the CLI itself consumes the option (a download
    switch, a per-request extra). An option given for an engine whose `options` lack it is an
    error on the command line. `settings` are the universal generation settings (`--steps`,
    `--guidance-scale`) mapped to the engine's own field name; they are not checked per engine.
    """

    name: str
    title: str
    backend_id: str
    module: str
    backend_class: str
    config_class: str
    aliases: Tuple[str, ...] = ()
    #: Aliases that also select a checkpoint (`--backend stable-audio-3-medium`): alias -> model id.
    checkpoints: Mapping[str, str] = field(default_factory=dict)
    #: A remote service: nothing to install or download; it runs its own model only.
    remote: bool = False
    #: Runs whatever checkpoint is named (`--model-id` required; no default model).
    generic: bool = False
    #: The install extra of its runtime (None for a remote engine).
    extra: Optional[str] = None
    #: Top-level modules each extra installs; the runtime is installed when one set imports.
    runtime_imports: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    #: Credential environment variables (the only configuration read from the environment).
    credentials: Tuple[str, ...] = ()
    #: What a remote engine needs before it can be built: "api_key", "base_url".
    needs: FrozenSet[str] = frozenset()
    #: Weights: "none" (remote), "fetch" (the backend fetches what is missing), "optional"
    #: (fetched unless --no-download), "explicit" (fetched only with --download: large weights).
    downloads: str = "fetch"
    #: Where the model comes from when the command names none: "registry" (the record marked
    #: `default_for_backend`), "backend" (the backend's own rule), "none" (generic), "own" (remote).
    default_model: str = "registry"
    #: AbstractCore host config prefix: `music_<prefix>_<name>` applies to this engine only.
    #: Empty for an engine the plugin does not expose.
    config_prefix: str = ""
    options: Mapping[str, Optional[str]] = field(default_factory=dict)
    settings: Mapping[str, str] = field(default_factory=dict)
    #: Per-request extras the CLI forwards to this backend (`positive_styles`, `shift`, ...).
    request_extras: FrozenSet[str] = frozenset()
    #: The model sings the lyrics it is given (the planner does not fold them into the prompt).
    native_lyrics: bool = False
    #: A song engine (seconds to minutes of compute): the CLI states the length before generating.
    length_line: bool = False
    #: What `--print-plan` shows right before generation: the "caption" or the "tags" sent.
    sent_text: Optional[str] = None

    @property
    def local(self) -> bool:
        return not self.remote

    @property
    def in_plugin(self) -> bool:
        return bool(self.config_prefix)


_TORCH_SONG_RUNTIME = ("numpy", "torch", "safetensors", "tokenizers", "huggingface_hub")
_DIFFUSERS_RUNTIME = ("torch", "numpy", "diffusers", "transformers", "accelerate", "safetensors", "huggingface_hub")
_LOCAL_DEVICE = {"device": "device", "dtype": "torch_dtype"}

ENGINES: Tuple[EngineSpec, ...] = (
    EngineSpec(
        name="acemusic",
        title="ACE Music",
        backend_id="abstractmusic:acemusic",
        module="abstractmusic.backends.acemusic",
        backend_class="AceMusicBackend",
        config_class="AceMusicBackendConfig",
        aliases=("remote", "api", "ace-music", "ace_music", "acemusic-api", "aceapi"),
        remote=True,
        credentials=("ACEMUSIC_API_KEY",),
        needs=frozenset({"base_url"}),
        downloads="none",
        default_model="own",
        config_prefix="acemusic",
        options={"acemusic_base_url": "base_url", "acemusic_api_key": "api_key"},
        native_lyrics=True,
    ),
    EngineSpec(
        name="elevenlabs",
        title="ElevenLabs",
        backend_id="abstractmusic:elevenlabs-music",
        module="abstractmusic.backends.elevenlabs_music",
        backend_class="ElevenLabsMusicBackend",
        config_class="ElevenLabsMusicBackendConfig",
        aliases=("eleven", "11labs", "elevenlabs-music", "eleven-music", "eleven_labs", "11labs-music"),
        remote=True,
        credentials=("ELEVENLABS_API_KEY",),
        needs=frozenset({"api_key"}),
        downloads="none",
        default_model="own",
        config_prefix="elevenlabs",
        options={
            "composition_mode": "composition_mode",
            "elevenlabs_base_url": "base_url",
            "elevenlabs_api_key": "api_key",
            "elevenlabs_model": "model",
            "elevenlabs_output_format": "output_format",
        },
        native_lyrics=True,
    ),
    EngineSpec(
        name="acestep",
        title="ACE-Step XL",
        backend_id="abstractmusic:acestep",
        module="abstractmusic.backends.acestep",
        backend_class="AceStepBackend",
        config_class="AceStepBackendConfig",
        aliases=("ace", "ace-step", "xl", "ace-xl", "acestep-xl"),
        extra="acestep",
        runtime_imports={"acestep": _DIFFUSERS_RUNTIME},
        downloads="optional",
        config_prefix="acestep",
        options={
            **_LOCAL_DEVICE,
            "download": None,
            "revision": "revision",
            "allow_cpu_retry": "auto_retry_cpu_on_mps_error",
            "shift": "shift",
        },
        settings={"steps": "num_inference_steps", "guidance_scale": "guidance_scale"},
        native_lyrics=True,
    ),
    EngineSpec(
        name="diffusers",
        title="Diffusers checkpoint",
        backend_id="abstractmusic:diffusers",
        module="abstractmusic.backends.diffusers_audio",
        backend_class="DiffusersAudioBackend",
        config_class="DiffusersAudioBackendConfig",
        aliases=("hf", "generic"),
        generic=True,
        extra="diffusers",
        runtime_imports={"diffusers": _DIFFUSERS_RUNTIME},
        default_model="none",
        config_prefix="diffusers",
        options={**_LOCAL_DEVICE, "pipeline_class": "pipeline_class", "allow_cpu_retry": "auto_retry_cpu_on_mps_error"},
        settings={"steps": "num_inference_steps", "guidance_scale": "guidance_scale"},
    ),
    EngineSpec(
        name="musicgen",
        title="MusicGen",
        backend_id="abstractmusic:musicgen",
        module="abstractmusic.backends.musicgen",
        backend_class="MusicGenBackend",
        config_class="MusicGenBackendConfig",
        aliases=("musicgen-small", "facebook-musicgen-small"),
        checkpoints={"musicgen-small": "facebook/musicgen-small", "facebook-musicgen-small": "facebook/musicgen-small"},
        extra="musicgen",
        runtime_imports={"musicgen": ("torch", "transformers", "safetensors", "huggingface_hub")},
        options=dict(_LOCAL_DEVICE),
        settings={"guidance_scale": "guidance_scale"},
    ),
    EngineSpec(
        name="stable-audio",
        title="Stable Audio Open Small",
        backend_id="abstractmusic:stable-audio",
        module="abstractmusic.backends.stable_audio",
        backend_class="StableAudioBackend",
        config_class="StableAudioBackendConfig",
        aliases=("stable", "stableaudio", "stable-audio-open-small"),
        checkpoints={"stable-audio-open-small": "stabilityai/stable-audio-open-small"},
        extra="stable-audio",
        runtime_imports={
            "stable-audio": (
                "torch",
                "torchaudio",
                "numpy",
                "transformers",
                "safetensors",
                "huggingface_hub",
                "einops",
                "einops_exts",
                "alias_free_torch",
                "vector_quantize_pytorch",
                "pywt",
            )
        },
        config_prefix="stable_audio",
        options={"device": "device", "torch_compile": "torch_compile", "allow_cpu_retry": "auto_retry_cpu_on_mps_error"},
        settings={"steps": "num_inference_steps", "guidance_scale": "guidance_scale"},
    ),
    EngineSpec(
        name="stable-audio-3",
        title="Stable Audio 3",
        backend_id="abstractmusic:stable-audio-3",
        module="abstractmusic.backends.stable_audio_3",
        backend_class="StableAudio3Backend",
        config_class="StableAudio3BackendConfig",
        aliases=("sa3", "stableaudio3", "stable-audio3", "stable-audio-3-small", "stable-audio-3-small-music", "stable-audio-3-medium"),
        checkpoints={
            "stable-audio-3-small": "stabilityai/stable-audio-3-small-music",
            "stable-audio-3-small-music": "stabilityai/stable-audio-3-small-music",
            "stable-audio-3-medium": "stabilityai/stable-audio-3-medium",
        },
        extra="stable-audio-3",
        runtime_imports={"stable-audio-3": ("torch", "transformers", "safetensors", "huggingface_hub", "einops")},
        config_prefix="stable_audio_3",
        options={**_LOCAL_DEVICE, "torch_compile": "torch_compile", "allow_cpu_retry": "auto_retry_cpu_on_mps_error"},
        settings={"steps": "num_inference_steps", "guidance_scale": "guidance_scale"},
    ),
    EngineSpec(
        name="minimax-music3",
        title="MiniMax-Music3",
        backend_id="abstractmusic:minimax-music3",
        module="abstractmusic.backends.minimax_music3",
        backend_class="MiniMaxMusic3Backend",
        config_class="MiniMaxMusic3BackendConfig",
        aliases=("minimax", "music3", "minimax-music-3", "minimax_music3"),
        extra="minimax-music3",
        # One model, two runtimes: the torch extra anywhere, the MLX extra on Apple silicon.
        runtime_imports={"minimax-music3": _TORCH_SONG_RUNTIME, "minimax-music3-mlx": ("mlx", "numpy", "tokenizers", "huggingface_hub")},
        downloads="explicit",
        default_model="backend",
        config_prefix="minimax",
        options={
            "device": "device",
            "dtype": "dtype",
            "download": None,
            "revision": "revision",
            "runtime": "runtime",
            "memory_mode": "memory_mode",
            "lm_bits": "lm_bits",
            "allow_early_end": None,
            "structure_fill": None,
            "silence_after_song_end": None,
            "fade_out_s": None,
        },
        settings={"steps": "num_inference_steps", "guidance_scale": "guidance_scale"},
        request_extras=frozenset({"allow_early_end", "positive_styles", "structure_fill", "silence_after_song_end", "fade_out_s"}),
        native_lyrics=True,
        length_line=True,
        sent_text="caption",
    ),
    EngineSpec(
        name="heartmula",
        title="HeartMuLa",
        backend_id="abstractmusic:heartmula",
        module="abstractmusic.backends.heartmula",
        backend_class="HeartMuLaBackend",
        config_class="HeartMuLaBackendConfig",
        aliases=("heart", "heart-mula", "heartmula-oss", "heartmula_oss"),
        extra="heartmula",
        runtime_imports={"heartmula": _TORCH_SONG_RUNTIME},
        downloads="explicit",
        default_model="backend",
        config_prefix="heartmula",
        options={
            "device": "device",
            "dtype": "dtype",
            "download": None,
            "revision": "revision",
            "runtime": "runtime",
            "memory_mode": "memory_mode",
            "allow_early_end": None,
        },
        settings={"steps": "codec_steps", "guidance_scale": "guidance_scale"},
        request_extras=frozenset({"allow_early_end", "positive_styles"}),
        native_lyrics=True,
        length_line=True,
        sent_text="tags",
    ),
    EngineSpec(
        name="acestep15",
        title="ACE-Step 1.5",
        backend_id="abstractmusic:acestep15",
        module="abstractmusic.backends.acestep15",
        backend_class="AceStep15Backend",
        config_class="AceStep15BackendConfig",
        aliases=("ace15", "ace-15", "acestep-1.5", "acestep1.5", "ace-step-1.5", "ace-step-15"),
        extra="acestep15",
        runtime_imports={"acestep15": _TORCH_SONG_RUNTIME},
        downloads="explicit",
        default_model="backend",
        config_prefix="acestep15",
        options={
            "device": "device",
            "dtype": "dtype",
            "download": None,
            "revision": "revision",
            "runtime": "runtime",
            "shift": "shift",
        },
        settings={"steps": "steps"},
        request_extras=frozenset({"positive_styles", "shift"}),
        native_lyrics=True,
        length_line=True,
        sent_text="tags",
    ),
    EngineSpec(
        name="moss-soundeffect",
        title="MOSS-SoundEffect",
        backend_id="abstractmusic:moss-soundeffect",
        module="abstractmusic.backends.moss_soundeffect",
        backend_class="MossSoundEffectBackend",
        config_class="MossSoundEffectBackendConfig",
        aliases=("moss", "moss-sfx", "moss_soundeffect", "mosssoundeffect", "moss-sound-effect", "sfx"),
        extra="moss-soundeffect",
        runtime_imports={"moss-soundeffect": _TORCH_SONG_RUNTIME},
        downloads="explicit",
        default_model="backend",
        config_prefix="moss",
        options={
            "device": "device",
            "dtype": "dtype",
            "download": None,
            "revision": "revision",
            "runtime": "runtime",
            "shift": "shift",
        },
        settings={"steps": "steps", "guidance_scale": "guidance_scale"},
        request_extras=frozenset({"positive_styles", "shift"}),
        sent_text="caption",
    ),
)

_BY_NAME: Dict[str, EngineSpec] = {spec.name: spec for spec in ENGINES}
_BY_ALIAS: Dict[str, EngineSpec] = {alias: spec for spec in ENGINES for alias in spec.aliases}
_BY_BACKEND_ID: Dict[str, EngineSpec] = {spec.backend_id: spec for spec in ENGINES}

if len(_BY_NAME) != len(ENGINES):
    raise RuntimeError("engine table: duplicate engine name")
if len(_BY_ALIAS) != sum(len(spec.aliases) for spec in ENGINES) or set(_BY_ALIAS) & set(_BY_NAME):
    raise RuntimeError("engine table: an alias is declared twice or names an engine")
for _spec in ENGINES:
    if set(_spec.checkpoints) - set(_spec.aliases):
        raise RuntimeError(f"engine table: {_spec.name}: a checkpoint alias must also be an alias")


def engine_names() -> Tuple[str, ...]:
    """Every engine, in table order."""

    return tuple(spec.name for spec in ENGINES)


def engine(name: str) -> Optional[EngineSpec]:
    """The spec of an engine name (not an alias), or None."""

    return _BY_NAME.get(str(name or "").strip().lower())


def engine_for_backend_id(backend_id: str) -> Optional[EngineSpec]:
    return _BY_BACKEND_ID.get(str(backend_id or "").strip())


def resolve_engine_name(value: str) -> Tuple[Optional[EngineSpec], Optional[str]]:
    """(spec, checkpoint) for an engine name or alias; (None, None) when it names no engine.
    `checkpoint` is the model id a checkpoint alias selects."""

    raw = str(value or "").strip().lower()
    spec = _BY_NAME.get(raw) or _BY_ALIAS.get(raw)
    if spec is None:
        return None, None
    return spec, spec.checkpoints.get(raw)


def option_owners() -> Dict[str, FrozenSet[str]]:
    """CLI option -> the engines that read it (the inverse of every spec's `options`)."""

    owners: Dict[str, set] = {}
    for spec in ENGINES:
        for dest in spec.options:
            owners.setdefault(dest, set()).add(spec.name)
    return {dest: frozenset(names) for dest, names in owners.items()}


def load_backend(name: str) -> Tuple[Any, Any]:
    """(backend class, config class) of an engine, imported now."""

    spec = engine(name)
    if spec is None:
        raise KeyError(f"no engine named {name!r}; engines: {', '.join(engine_names())}")
    module = importlib.import_module(spec.module)
    return getattr(module, spec.backend_class), getattr(module, spec.config_class)
