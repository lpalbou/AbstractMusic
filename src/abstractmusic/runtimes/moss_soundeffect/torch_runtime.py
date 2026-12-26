"""MOSS-SoundEffect v2.0 on CUDA, Apple MPS or CPU with PyTorch.

Pipeline (see `contract` for the numbers):

1. cleaned description + duration tag -> Qwen3-1.7B -> final hidden state, zero-padded to 512
   positions; the unconditional context is 512 zero vectors; both are embedded by the
   transformer's text MLP once;
2. flow matching from Gaussian noise over the 1500-frame latent of a whole 30 s clip: `steps`
   Euler steps on the shifted schedule, the conditional and the unconditional velocity in one
   batched pass, classifier-free guidance in float32;
3. the DAC-VAE decoder renders 48 kHz mono audio (960 samples per frame) and the clip is cut to
   the requested length.

Dtype policy: the text encoder and the transformer run bfloat16 on CUDA/MPS and float32 on the
CPU unless `dtype` says otherwise (the timestep MLPs, modulation tables and layer norms stay
float32, as the reference evaluates them); the VAE decoder always runs float32. Noise is drawn
on the CPU from one `torch.Generator` seeded with `settings.seed`, so a seed reproduces on any
device of the same dtype policy.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .. import torch_common as tc
from . import contract as c
from .contract import MossSoundEffectResult, MossSoundEffectSettings, NumericalError, ProgressCallback, PromptTokens, encode_prompt
from .torch_modules import AudioDiT, AudioDiTConfig, DacDecoder, DacDecoderConfig, Qwen3Config, Qwen3Encoder
from .weights import Snapshot, load_tokenizer, missing_components, model_index, scheduler_config, text_encoder_config, transformer_config

_KNOWN_OPTIONS = ("check_finite", "tokenizer")
COMPONENTS = ("text_encoder", "dit", "vae")


def resolve_dtypes(device: torch.device, dtype: Any) -> Tuple[Dict[str, torch.dtype], Dict[str, str]]:
    """Per-component dtypes and the promotions applied to what was asked."""

    promotions: Dict[str, str] = {}
    if dtype in (None, "auto"):
        model = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    else:
        parsed = tc.parse_dtype(dtype)
        if parsed is None:
            raise ValueError(f"Unknown dtype {dtype!r}; use auto, float32, bfloat16 or float16.")
        if parsed == torch.float16:
            raise ValueError("MOSS-SoundEffect does not run in float16 here (the transformer residual stream overflows); use bfloat16 or float32.")
        if parsed == torch.bfloat16 and not tc.device_supports(device, torch.bfloat16):
            promotions["model"] = f"bfloat16 is not supported on {device}; float32 used"
            parsed = torch.float32
        model = parsed
    return {"model": model, "vae": torch.float32}, promotions


def read_vae_checkpoint(path: Any) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """The VAE checkpoint's state dict and constructor kwargs. The file is a torch archive of a
    dict `{"state_dict", "metadata": {"kwargs"}}`; it is read with weights-only unpickling (no
    code is executed), and anything else is refused."""

    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or not isinstance(obj.get("state_dict"), dict):
        raise ValueError(f"{path} is not a checkpoint with a state_dict")
    metadata = obj.get("metadata") or {}
    kwargs = dict(metadata.get("kwargs") or {}) if isinstance(metadata, dict) else {}
    return dict(obj["state_dict"]), kwargs


def dac_decoder_config(kwargs: Dict[str, Any], raw_config: Optional[Dict[str, Any]] = None) -> DacDecoderConfig:
    """The decoder's configuration from the checkpoint metadata (`decoder_dim`, `decoder_rates`,
    `latent_dim`, `sample_rate`, `continuous`)."""

    if not kwargs.get("continuous", False):
        raise ValueError("this runtime implements the continuous (VAE) DAC decoder; the checkpoint metadata says continuous is false")
    cfg = DacDecoderConfig(
        latent_dim=int(kwargs.get("latent_dim", 128)),
        channels=int(kwargs.get("decoder_dim", 1536)),
        rates=tuple(int(r) for r in kwargs.get("decoder_rates", (8, 8, 4, 2))),
        out_channels=1,
        sample_rate=int(kwargs.get("sample_rate", 44_100)),
    )
    if raw_config:
        if int(raw_config.get("latent_dim", cfg.latent_dim)) != cfg.latent_dim or int(raw_config.get("sample_rate", cfg.sample_rate)) != cfg.sample_rate:
            raise ValueError("vae/config.json disagrees with the checkpoint metadata (latent_dim or sample_rate)")
    return cfg


class TorchMossSoundEffectRuntime:
    """One MOSS-SoundEffect v2.0 instance (text encoder, diffusion transformer, VAE decoder).

    Options:
      check_finite: raise `contract.NumericalError` on NaN/Inf at any stage (default True).
      tokenizer: a preloaded `tokenizers.Tokenizer`; default: the snapshot's.
    """

    runtime_name = "torch"

    def __init__(self, snapshot: Snapshot, *, device: str = "auto", dtype: Any = "auto", **options: Any) -> None:
        unknown = sorted(set(options) - set(_KNOWN_OPTIONS))
        if unknown:
            raise TypeError(f"Unknown TorchMossSoundEffectRuntime option(s) {unknown}; known: {list(_KNOWN_OPTIONS)}")
        if not isinstance(snapshot, Snapshot):
            raise TypeError("snapshot must be a moss_soundeffect.weights.Snapshot")
        self.snapshot = snapshot
        self.device = tc.resolve_device(device)
        self.requested_dtype = dtype
        self.dtypes, self.dtype_promotions = resolve_dtypes(self.device, dtype)
        self.check_finite = bool(options.get("check_finite", True))
        self._tokenizer = options.get("tokenizer")
        self._dit_config: Optional[AudioDiTConfig] = None
        self._text_config: Optional[Qwen3Config] = None
        self._vae_config: Optional[DacDecoderConfig] = None
        self._text_encoder: Optional[Qwen3Encoder] = None
        self._dit: Optional[AudioDiT] = None
        self._vae: Optional[DacDecoder] = None
        self._load_seconds: Dict[str, float] = {}
        self._guard = threading.Lock()

    # --- lifecycle --------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._dit is not None and self._vae is not None and self._text_encoder is not None

    @contextmanager
    def _exclusive(self, call: str):
        if not self._guard.acquire(blocking=False):
            raise RuntimeError(
                f"TorchMossSoundEffectRuntime.{call}() was called while another call is running on the same instance; "
                "calls must be serialized by the caller."
            )
        try:
            yield
        finally:
            self._guard.release()

    def load(self) -> None:
        with self._exclusive("load"):
            if self.is_loaded:
                return
            missing = missing_components(self.snapshot)
            if missing:
                raise FileNotFoundError("MOSS-SoundEffect files incomplete; missing: " + ", ".join(missing))
            if self._dit_config is None:
                index = model_index(self.snapshot)
                if int(index.get("sample_rate", c.SAMPLE_RATE_HZ)) != c.SAMPLE_RATE_HZ or int(index.get("max_inference_seconds", c.FULL_SECONDS)) != c.FULL_SECONDS:
                    raise ValueError("model_index.json does not match this package's MOSS-SoundEffect contract (48 kHz, 30 s clips)")
                sched = scheduler_config(self.snapshot)
                if float(sched.get("sigma_min", 0.0)) != 0.0 or not sched.get("extra_one_step", True) or int(sched.get("num_train_timesteps", c.TRAIN_TIMESTEPS)) != c.TRAIN_TIMESTEPS:
                    raise ValueError("scheduler_config.json does not match this package's flow-matching schedule (sigma_min 0, extra_one_step, 1000 train steps)")
                self._dit_config = AudioDiTConfig.from_json(transformer_config(self.snapshot))
                self._text_config = Qwen3Config.from_json(text_encoder_config(self.snapshot))
                if self._text_config.dim != self._dit_config.text_dim:
                    raise ValueError("text encoder width does not match the transformer's text_dim")
                if self._dit_config.in_dim != c.LATENT_DIM or self._dit_config.out_dim != c.LATENT_DIM:
                    raise ValueError(f"transformer config does not match this package's contract ({c.LATENT_DIM} latent channels)")
            if self._tokenizer is None:
                self._tokenizer = load_tokenizer(self.snapshot)
            self._load_text_encoder()
            self._load_dit()
            self._load_vae()

    def unload(self) -> None:
        with self._exclusive("unload"):
            self._text_encoder = self._dit = self._vae = None
            tc.empty_cache(self.device)

    def _load_text_encoder(self) -> None:
        if self._text_encoder is not None:
            return
        assert self._text_config is not None
        t0 = time.perf_counter()
        reader = tc.SafetensorsReader(tc.safetensors_files(self.snapshot.text_encoder))
        try:
            prefix = Qwen3Encoder.reader_prefix(reader)
            module = Qwen3Encoder(self._text_config)
            tc.materialize(module, Qwen3Encoder.parameter_plan(self._text_config, prefix), reader, device=self.device, dtype=self.dtypes["model"])
        finally:
            reader.close()
        tc.synchronize(self.device)
        self._text_encoder = module
        self._load_seconds["text_encoder"] = time.perf_counter() - t0

    def _load_dit(self) -> None:
        if self._dit is not None:
            return
        cfg = self._dit_config
        assert cfg is not None
        t0 = time.perf_counter()
        reader = tc.SafetensorsReader(tc.safetensors_files(self.snapshot.transformer, stem="diffusion_pytorch_model"))
        try:
            self._dit = tc.materialize(
                AudioDiT(cfg), AudioDiT.parameter_plan(cfg), reader, device=self.device, dtype=self.dtypes["model"], float32_parameters=AudioDiT.float32_parameters(cfg)
            )
        finally:
            reader.close()
        tc.synchronize(self.device)
        self._load_seconds["dit"] = time.perf_counter() - t0

    def _load_vae(self) -> None:
        if self._vae is not None:
            return
        t0 = time.perf_counter()
        tensors, kwargs = read_vae_checkpoint(self.snapshot.vae)
        from .weights import vae_config

        cfg = dac_decoder_config(kwargs, vae_config(self.snapshot))
        if cfg.hop != c.SAMPLES_PER_LATENT or cfg.sample_rate != c.SAMPLE_RATE_HZ or cfg.latent_dim != c.LATENT_DIM:
            raise ValueError(f"vae checkpoint does not match this package's contract ({c.LATENT_DIM} latent channels, hop {c.SAMPLES_PER_LATENT}, {c.SAMPLE_RATE_HZ} Hz)")
        reader = tc.MappingReader(tensors)
        try:
            self._vae = tc.materialize(DacDecoder(cfg), DacDecoder.parameter_plan(cfg), reader, device=self.device, dtype=self.dtypes["vae"])
        finally:
            reader.close()
            del tensors
        self._vae_config = cfg
        tc.synchronize(self.device)
        self._load_seconds["vae"] = time.perf_counter() - t0

    def describe(self) -> Dict[str, Any]:
        sizes = {"text_encoder": tc.module_nbytes(self._text_encoder), "dit": tc.module_nbytes(self._dit), "vae": tc.module_nbytes(self._vae)}
        info: Dict[str, Any] = {
            "runtime": self.runtime_name,
            "device": str(self.device),
            "dtype": self._dtype_label(),
            "dtypes": {name: tc.dtype_name(value) for name, value in self.dtypes.items()},
            "dtype_requested": str(self.requested_dtype),
            "dtype_promotions": dict(self.dtype_promotions),
            "snapshots": self.snapshot.as_dict(),
            "loaded_components": [name for name in COMPONENTS if sizes[name]],
            "parameter_bytes": {k: int(v) for k, v in sizes.items()},
            "parameter_gb": {k: round(v / 1e9, 3) for k, v in sizes.items()},
            "load_seconds": {name: round(value, 2) for name, value in self._load_seconds.items()},
        }
        if self.device.type == "mps":
            for key, fn in (("mps_allocated_gb", "current_allocated_memory"), ("mps_recommended_max_gb", "recommended_max_memory")):
                if hasattr(torch.mps, fn):
                    info[key] = round(getattr(torch.mps, fn)() / 1e9, 2)
        elif self.device.type == "cuda":
            info["cuda_allocated_gb"] = round(torch.cuda.memory_allocated(self.device) / 1e9, 2)
        return info

    def _dtype_label(self) -> str:
        model, vae = tc.dtype_name(self.dtypes["model"]), tc.dtype_name(self.dtypes["vae"])
        return model if model == vae else f"{model} (vae={vae})"

    def _require_finite(self, tensor: torch.Tensor, stage: str, component: str, detail: str = "") -> None:
        if self.check_finite and not bool(torch.isfinite(tensor).all().item()):
            raise NumericalError(stage, device=str(self.device), dtype=tc.dtype_name(self.dtypes[component]), detail=detail)

    # --- generation -------------------------------------------------------------------------

    def generate(self, description: str, settings: MossSoundEffectSettings, progress: Optional[ProgressCallback] = None) -> MossSoundEffectResult:
        with self._exclusive("generate"):
            return self._generate(description, settings, progress)

    def encode_prompt(self, description: str, settings: MossSoundEffectSettings) -> PromptTokens:
        """The prompt string the model reads and its token ids (refuses over-long text)."""

        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(self.snapshot)
        return encode_prompt(self._tokenizer, description, settings.duration_s)

    def _generate(self, description: str, settings: MossSoundEffectSettings, progress: Optional[ProgressCallback]) -> MossSoundEffectResult:
        if not self.is_loaded:
            raise RuntimeError("TorchMossSoundEffectRuntime.load() must be called before generate().")
        settings.validate()
        started = time.perf_counter()
        tokens = self.encode_prompt(description, settings)
        negative_tokens: Optional[PromptTokens] = None
        if settings.negative_prompt.strip():
            if self._tokenizer is None:
                self._tokenizer = load_tokenizer(self.snapshot)
            ids = tuple(int(i) for i in self._tokenizer.encode(c.clean_text(settings.negative_prompt)).ids)
            if len(ids) > c.MAX_PROMPT_TOKENS:
                raise c.PromptTooLongError(len(ids), c.MAX_PROMPT_TOKENS)
            negative_tokens = PromptTokens(ids, c.clean_text(settings.negative_prompt))
        generator = torch.Generator(device="cpu")
        if settings.seed is not None:
            generator.manual_seed(int(settings.seed))
        else:
            generator.seed()
        seed_used = int(generator.initial_seed())
        sigmas = settings.sigmas
        guided = float(settings.guidance_scale) != 1.0

        t0 = time.perf_counter()
        with torch.inference_mode():
            context = self._encode_context(tokens, negative_tokens if guided else None, guided)
        encode_seconds = time.perf_counter() - t0
        if progress is not None:
            progress("encode", 1, 1)

        t0 = time.perf_counter()
        with torch.inference_mode():
            latents = self._denoise(sigmas, float(settings.guidance_scale), context, generator, progress)
        diffusion_seconds = time.perf_counter() - t0
        del context

        t0 = time.perf_counter()
        with torch.inference_mode():
            audio = self._decode(latents)
        vae_seconds = time.perf_counter() - t0
        if progress is not None:
            progress("vae", 1, 1)

        target = min(int(audio.shape[-1]), settings.samples)
        audio = audio[:, :target]
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        details: Dict[str, Any] = {
            "seed": seed_used,
            "prompt": tokens.prompt,
            "prompt_tokens": len(tokens.ids),
            "negative_prompt": negative_tokens.prompt if negative_tokens is not None else "",
            "negative_prompt_tokens": len(negative_tokens.ids) if negative_tokens is not None else 0,
            "context_tokens": c.CONTEXT_TOKENS,
            "frames": c.FULL_FRAMES,
            "rendered_seconds": c.FULL_SECONDS,
            "sigmas": [round(s, 6) for s in sigmas],
            "shift": settings.shift,
            "guidance_scale": float(settings.guidance_scale),
            "peak": round(peak, 4),
            "dtypes": {name: tc.dtype_name(value) for name, value in self.dtypes.items()},
            "dtype_promotions": dict(self.dtype_promotions),
        }
        return MossSoundEffectResult(
            audio=np.ascontiguousarray(audio, dtype=np.float32),
            sample_rate=c.SAMPLE_RATE_HZ,
            frames=c.FULL_FRAMES,
            runtime=self.runtime_name,
            device=str(self.device),
            dtype=self._dtype_label(),
            timings={
                "encode": round(encode_seconds, 3),
                "diffusion": round(diffusion_seconds, 3),
                "vae": round(vae_seconds, 3),
                "total": round(time.perf_counter() - started, 3),
            },
            details=details,
        )

    # --- stage 1: text context ----------------------------------------------------------------------

    def _hidden(self, tokens: Optional[PromptTokens]) -> torch.Tensor:
        """(1, CONTEXT_TOKENS, text_dim) hidden states of a prompt, zero past its length; all zeros
        for no prompt (the reference encodes the empty string as 512 pad tokens and zeroes every
        position: the same tensor, without a forward pass)."""

        text_encoder = self._text_encoder
        assert text_encoder is not None
        dtype = self.dtypes["model"]
        out = torch.zeros(1, c.CONTEXT_TOKENS, text_encoder.c.dim, device=self.device, dtype=dtype)
        if tokens is not None and tokens.ids:
            ids = torch.tensor([list(tokens.ids)], device=self.device)
            hidden = text_encoder(ids)
            self._require_finite(hidden, "text encoder", "model")
            out[:, : hidden.shape[1], :] = hidden.to(dtype)
        return out

    def _encode_context(self, tokens: PromptTokens, negative: Optional[PromptTokens], guided: bool) -> torch.Tensor:
        """The embedded cross-attention context: (1, 512, dim) without guidance, (2, 512, dim)
        [conditional; unconditional] with it."""

        dit = self._dit
        assert dit is not None
        hidden = self._hidden(tokens)
        if guided:
            hidden = torch.cat((hidden, self._hidden(negative)), dim=0)
        context = dit.embed_text(hidden)
        self._require_finite(context, "text embedding", "model")
        return context

    # --- stage 2: flow matching -----------------------------------------------------------------------

    def _denoise(self, sigmas: list, guidance_scale: float, context: torch.Tensor, generator: torch.Generator, progress: Optional[ProgressCallback]) -> torch.Tensor:
        dit = self._dit
        assert dit is not None
        device, dtype = self.device, self.dtypes["model"]
        frames = c.FULL_FRAMES
        noise = torch.randn(1, c.LATENT_DIM, frames, generator=generator, dtype=torch.float32)
        # The reference holds the initial noise in the model dtype and the trajectory in float32.
        x = noise.to(device=device, dtype=dtype).float()
        batch = context.shape[0]
        steps = len(sigmas)
        for i, sigma in enumerate(sigmas):
            t = torch.full((1,), float(sigma) * c.TRAIN_TIMESTEPS, device=device, dtype=torch.float32)
            velocity = dit(x.expand(batch, -1, -1) if batch > 1 else x, t, context)
            self._require_finite(velocity, "diffusion", "model", f"step {i}, sigma={sigma:.4f}")
            if batch > 1:
                cond, uncond = velocity[0:1], velocity[1:2]
                velocity = uncond + guidance_scale * (cond - uncond)
            next_sigma = sigmas[i + 1] if i + 1 < steps else 0.0
            x = x + velocity * (next_sigma - float(sigma))
            if progress is not None:
                progress("diffusion", i + 1, steps)
        return x

    # --- stage 3: VAE decode ----------------------------------------------------------------------------

    def _decode(self, latents: torch.Tensor) -> np.ndarray:
        vae = self._vae
        assert vae is not None
        wav = vae(latents.to(torch.float32))
        self._require_finite(wav, "vae", "vae")
        return wav[0].float().cpu().numpy()


__all__ = ["TorchMossSoundEffectRuntime", "dac_decoder_config", "read_vae_checkpoint", "resolve_dtypes"]
