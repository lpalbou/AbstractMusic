"""ACE-Step 1.5 turbo on CUDA, Apple MPS or CPU with PyTorch.

Pipeline (see `contract` for the numbers):

1. caption prompt -> Qwen3-Embedding encoder -> text projector; lyrics -> embedding lookup
   -> lyric encoder; the constant timbre token between them; condition embedder and the
   cross-attention keys/values of every DiT layer, computed once;
2. flow matching from Gaussian noise over 25 Hz latents: `steps` Euler steps on the shifted
   schedule, the velocity from the DiT given the silence latent and an all-ones chunk mask,
   the wavelet-domain differential correction after each step;
3. the Oobleck decoder renders 48 kHz stereo (tiled with overlap for long clips), the clip is
   peak-normalised to -1 dBFS and trimmed to the requested sample count.

Dtype policy: the transformer stacks (text encoder, condition encoder, DiT) run bfloat16 on
CUDA/MPS and float32 on CPU unless `dtype` says otherwise; the VAE decoder always runs
float32. Noise is drawn on the CPU from one `torch.Generator` seeded with `settings.seed`,
so a seed reproduces on any device of the same dtype policy.
"""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .. import torch_common as tc
from . import contract as c
from .contract import AceStep15Result, AceStep15Settings, NumericalError, ProgressCallback, PromptTokens, encode_texts
from .torch_modules import AceStepConfig, AceStepDiT, ConditionEncoder, OobleckConfig, OobleckDecoder, Qwen3Config, Qwen3Encoder, dcw_double
from .weights import Snapshot, dit_config, load_tokenizer, missing_components, text_encoder_config, vae_config

_KNOWN_OPTIONS = ("check_finite", "tokenizer", "vae_chunk_frames", "vae_overlap_frames")
COMPONENTS = ("text_encoder", "condition_encoder", "dit", "vae")
#: Latent frames decoded per VAE call and the frames of context on each side that are
#: decoded and discarded (the decoder's receptive field is under 16 latent frames).
VAE_CHUNK_FRAMES = 256
VAE_OVERLAP_FRAMES = 32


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
            raise ValueError("ACE-Step 1.5 does not run in float16 here (the transformer residual stream overflows); use bfloat16 or float32.")
        if parsed == torch.bfloat16 and not tc.device_supports(device, torch.bfloat16):
            promotions["model"] = f"bfloat16 is not supported on {device}; float32 used"
            parsed = torch.float32
        model = parsed
    return {"model": model, "vae": torch.float32}, promotions


class TorchAceStep15Runtime:
    """One ACE-Step 1.5 turbo instance (text encoder, condition encoder, DiT, VAE decoder).

    Options:
      check_finite: raise `contract.NumericalError` on NaN/Inf at any stage (default True).
      tokenizer: a preloaded `tokenizers.Tokenizer`; default: the snapshot's.
      vae_chunk_frames / vae_overlap_frames: tiling of the VAE decode (defaults 256 / 32).
    """

    runtime_name = "torch"

    def __init__(self, snapshot: Snapshot, *, device: str = "auto", dtype: Any = "auto", **options: Any) -> None:
        unknown = sorted(set(options) - set(_KNOWN_OPTIONS))
        if unknown:
            raise TypeError(f"Unknown TorchAceStep15Runtime option(s) {unknown}; known: {list(_KNOWN_OPTIONS)}")
        if not isinstance(snapshot, Snapshot):
            raise TypeError("snapshot must be an acestep15.weights.Snapshot")
        self.snapshot = snapshot
        self.device = tc.resolve_device(device)
        self.requested_dtype = dtype
        self.dtypes, self.dtype_promotions = resolve_dtypes(self.device, dtype)
        self.check_finite = bool(options.get("check_finite", True))
        self.vae_chunk_frames = int(options.get("vae_chunk_frames", VAE_CHUNK_FRAMES))
        self.vae_overlap_frames = int(options.get("vae_overlap_frames", VAE_OVERLAP_FRAMES))
        if self.vae_chunk_frames < 1 or self.vae_overlap_frames < 0:
            raise ValueError("vae_chunk_frames must be >= 1 and vae_overlap_frames >= 0")
        self._tokenizer = options.get("tokenizer")
        self._dit_config: Optional[AceStepConfig] = None
        self._text_config: Optional[Qwen3Config] = None
        self._vae_config: Optional[OobleckConfig] = None
        self._text_encoder: Optional[Qwen3Encoder] = None
        self._condition: Optional[ConditionEncoder] = None
        self._dit: Optional[AceStepDiT] = None
        self._vae: Optional[OobleckDecoder] = None
        self._silence: Optional[torch.Tensor] = None  # (1, frames, latent_dim) in model dtype
        self._timbre: Optional[torch.Tensor] = None  # (1, 1, dim)
        self._time_constants: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._load_seconds: Dict[str, float] = {}
        self._guard = threading.Lock()

    # --- lifecycle --------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._dit is not None and self._vae is not None and self._text_encoder is not None and self._condition is not None

    @contextmanager
    def _exclusive(self, call: str):
        if not self._guard.acquire(blocking=False):
            raise RuntimeError(
                f"TorchAceStep15Runtime.{call}() was called while another call is running on the same instance; "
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
                raise FileNotFoundError("ACE-Step 1.5 files incomplete; missing: " + ", ".join(missing))
            if self._dit_config is None:
                self._dit_config = AceStepConfig.from_json(dit_config(self.snapshot))
                self._text_config = Qwen3Config.from_json(text_encoder_config(self.snapshot))
                self._vae_config = OobleckConfig.from_json(vae_config(self.snapshot))
                if self._text_config.dim != self._dit_config.text_hidden_dim:
                    raise ValueError("text encoder width does not match the DiT's text_hidden_dim")
                if self._vae_config.input_channels != self._dit_config.latent_dim or self._vae_config.hop != c.SAMPLES_PER_LATENT:
                    raise ValueError("vae config does not match this package's ACE-Step 1.5 contract (64 latent channels, hop 1920)")
            if self._tokenizer is None:
                self._tokenizer = load_tokenizer(self.snapshot)
            self._load_text_encoder()
            self._load_dit()
            self._load_vae()

    def unload(self) -> None:
        with self._exclusive("unload"):
            self._text_encoder = self._condition = self._dit = self._vae = None
            self._silence = self._timbre = self._time_constants = None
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
        if self._dit is not None and self._condition is not None:
            return
        cfg = self._dit_config
        assert cfg is not None
        t0 = time.perf_counter()
        dtype = self.dtypes["model"]
        reader = tc.SafetensorsReader(tc.safetensors_files(self.snapshot.dit))
        try:
            condition = tc.materialize(ConditionEncoder(cfg), ConditionEncoder.parameter_plan(cfg), reader, device=self.device, dtype=dtype)
            dit = tc.materialize(AceStepDiT(cfg), AceStepDiT.parameter_plan(cfg), reader, device=self.device, dtype=dtype)
        finally:
            reader.close()
        silence = torch.load(self.snapshot.dit / "silence_latent.pt", map_location="cpu", weights_only=True)
        if not isinstance(silence, torch.Tensor) or silence.dim() != 3 or silence.shape[1] != cfg.latent_dim:
            raise ValueError(f"silence_latent.pt is not a (1, {cfg.latent_dim}, frames) tensor")
        self._silence = silence.transpose(1, 2).contiguous().to(device=self.device, dtype=dtype)  # (1, frames, 64)
        with torch.inference_mode():
            # The timbre branch sees no reference audio: it is fed the first 750 frames of the
            # silence latent, which makes its one output token a checkpoint constant.
            self._timbre = condition.timbre_token(self._silence[:, : cfg.timbre_frames, :])
            self._time_constants = dit.time_constants()
        self._require_finite(self._timbre, "timbre encoder", "model")
        # The timbre encoder is not needed again.
        condition.timbre_encoder = None  # type: ignore[assignment]
        tc.synchronize(self.device)
        self._condition, self._dit = condition, dit
        self._load_seconds["dit"] = time.perf_counter() - t0

    def _load_vae(self) -> None:
        if self._vae is not None:
            return
        assert self._vae_config is not None
        t0 = time.perf_counter()
        reader = tc.SafetensorsReader(tc.safetensors_files(self.snapshot.vae, stem="diffusion_pytorch_model"))
        try:
            self._vae = tc.materialize(OobleckDecoder(self._vae_config), OobleckDecoder.parameter_plan(self._vae_config), reader, device=self.device, dtype=self.dtypes["vae"])
        finally:
            reader.close()
        tc.synchronize(self.device)
        self._load_seconds["vae"] = time.perf_counter() - t0

    def describe(self) -> Dict[str, Any]:
        sizes = {
            "text_encoder": tc.module_nbytes(self._text_encoder),
            "condition_encoder": tc.module_nbytes(self._condition),
            "dit": tc.module_nbytes(self._dit),
            "vae": tc.module_nbytes(self._vae),
        }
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
            "vae_tiling": {"chunk_frames": self.vae_chunk_frames, "overlap_frames": self.vae_overlap_frames},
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

    def generate(self, caption: str, lyrics: Optional[str], settings: AceStep15Settings, progress: Optional[ProgressCallback] = None) -> AceStep15Result:
        with self._exclusive("generate"):
            return self._generate(caption, lyrics, settings, progress)

    def encode_prompt(self, caption: str, lyrics: Optional[str], settings: AceStep15Settings) -> PromptTokens:
        """The two prompt strings and their token ids (refuses over-long text)."""

        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(self.snapshot)
        prompt = c.build_prompt(
            caption,
            bpm=c.normalize_bpm(settings.bpm),
            timesignature=c.normalize_timesignature(settings.timesignature),
            keyscale=c.normalize_keyscale(settings.keyscale),
            duration_s=settings.duration_s,
        )
        return encode_texts(self._tokenizer, prompt, c.build_lyrics(lyrics, c.normalize_language(settings.language)))

    def _generate(self, caption: str, lyrics: Optional[str], settings: AceStep15Settings, progress: Optional[ProgressCallback]) -> AceStep15Result:
        if not self.is_loaded:
            raise RuntimeError("TorchAceStep15Runtime.load() must be called before generate().")
        settings.validate()
        started = time.perf_counter()
        tokens = self.encode_prompt(caption, lyrics, settings)
        generator = torch.Generator(device="cpu")
        if settings.seed is not None:
            generator.manual_seed(int(settings.seed))
        else:
            generator.seed()
        seed_used = int(generator.initial_seed())
        frames = settings.frames
        timesteps = settings.timesteps

        t0 = time.perf_counter()
        with torch.inference_mode():
            cross_kv, context_tokens = self._encode_condition(tokens)
        encode_seconds = time.perf_counter() - t0
        if progress is not None:
            progress("encode", 1, 1)

        t0 = time.perf_counter()
        with torch.inference_mode():
            latents = self._denoise(frames, timesteps, settings, cross_kv, generator, progress)
        diffusion_seconds = time.perf_counter() - t0
        del cross_kv

        t0 = time.perf_counter()
        with torch.inference_mode():
            audio, vae_chunks = self._decode(latents, progress)
        vae_seconds = time.perf_counter() - t0

        target = min(int(audio.shape[-1]), c.target_samples(settings.duration_s))
        audio = audio[:, :target]
        peak_raw = float(np.max(np.abs(audio))) if audio.size else 0.0
        details: Dict[str, Any] = {
            "seed": seed_used,
            "prompt": {"caption": tokens.prompt, "lyrics": tokens.lyrics, "caption_tokens": len(tokens.prompt_ids), "lyric_tokens": len(tokens.lyric_ids)},
            "context_tokens": context_tokens,
            "frames": frames,
            "timesteps": [round(t, 6) for t in timesteps],
            "shift": settings.shift,
            "dcw": {"enabled": settings.dcw, "low_scaler": settings.dcw_low_scaler, "high_scaler": settings.dcw_high_scaler},
            "vae": {"chunks": vae_chunks, "chunk_frames": self.vae_chunk_frames, "overlap_frames": self.vae_overlap_frames},
            "peak_before_normalization": round(peak_raw, 4),
            "dtypes": {name: tc.dtype_name(value) for name, value in self.dtypes.items()},
            "dtype_promotions": dict(self.dtype_promotions),
        }
        if peak_raw > 1e-6:
            # The reference peak-normalises every clip to -1 dBFS.
            gain = (10.0 ** (c.NORMALIZATION_DB / 20.0)) / peak_raw
            audio = audio * gain
            details["normalization_gain"] = round(gain, 4)
        else:
            details["normalization_gain"] = None
        return AceStep15Result(
            audio=np.ascontiguousarray(audio, dtype=np.float32),
            sample_rate=c.SAMPLE_RATE_HZ,
            frames=frames,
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

    # --- stage 1: conditioning ----------------------------------------------------------------

    def _encode_condition(self, tokens: PromptTokens) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], int]:
        text_encoder, condition, dit = self._text_encoder, self._condition, self._dit
        assert text_encoder is not None and condition is not None and dit is not None and self._timbre is not None
        device = self.device
        prompt_ids = torch.tensor([list(tokens.prompt_ids)], device=device)
        lyric_ids = torch.tensor([list(tokens.lyric_ids)], device=device)
        text_hidden = text_encoder(prompt_ids)
        self._require_finite(text_hidden, "text encoder", "model")
        text = condition.project_text(text_hidden)
        lyr = condition.lyric_encoder(text_encoder.embed(lyric_ids))
        self._require_finite(lyr, "lyric encoder", "model")
        packed = torch.cat((lyr, self._timbre.to(lyr.dtype), text), dim=1)  # [lyrics | timbre | caption]
        return dit.condition(packed), int(packed.shape[1])

    # --- stage 2: flow matching ---------------------------------------------------------------

    def _denoise(
        self,
        frames: int,
        timesteps: List[float],
        settings: AceStep15Settings,
        cross_kv: List[Tuple[torch.Tensor, torch.Tensor]],
        generator: torch.Generator,
        progress: Optional[ProgressCallback],
    ) -> torch.Tensor:
        dit = self._dit
        assert dit is not None and self._silence is not None and self._time_constants is not None
        cfg = dit.c
        device, dtype = self.device, self.dtypes["model"]
        available = self._silence.shape[1]
        if frames <= available:
            source = self._silence[:, :frames, :]
        else:
            source = self._silence.repeat(1, math.ceil(frames / available), 1)[:, :frames, :]
        context = torch.cat((source, torch.ones_like(source)), dim=-1)  # silence latent | all-ones chunk mask
        x = torch.randn(1, frames, cfg.latent_dim, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)
        steps = len(timesteps)
        for i, t in enumerate(timesteps):
            t_tensor = torch.full((1,), float(t), device=device, dtype=torch.float32)
            temb, proj = dit.timestep(t_tensor, self._time_constants)
            velocity = dit(x, context, temb.to(dtype), proj.to(dtype), cross_kv)
            self._require_finite(velocity, "diffusion", "model", f"step {i}, t={t:.4f}")
            x_before = x
            if i == steps - 1:
                x = x - velocity * t  # the final step predicts the clean sample directly
            else:
                x = x - velocity * (t - timesteps[i + 1])
            if settings.dcw and i < steps - 1:
                # On the last step the corrected and the clean estimate coincide: a no-op.
                denoised = x_before - velocity * t
                x = dcw_double(x, denoised, float(t) * settings.dcw_low_scaler, (1.0 - float(t)) * settings.dcw_high_scaler)
            if progress is not None:
                progress("diffusion", i + 1, steps)
        return x

    # --- stage 3: VAE decode --------------------------------------------------------------------

    def _decode(self, latents: torch.Tensor, progress: Optional[ProgressCallback]) -> Tuple[np.ndarray, int]:
        vae = self._vae
        assert vae is not None
        z = latents.transpose(1, 2).to(torch.float32)  # (1, 64, T)
        frames = int(z.shape[-1])
        hop = c.SAMPLES_PER_LATENT
        chunk, overlap = self.vae_chunk_frames, self.vae_overlap_frames
        if frames <= chunk:
            wav = vae(z)
            self._require_finite(wav, "vae", "vae")
            if progress is not None:
                progress("vae", 1, 1)
            return wav[0].float().cpu().numpy(), 1
        pieces: List[torch.Tensor] = []
        starts = list(range(0, frames, chunk))
        for n, start in enumerate(starts):
            end = min(start + chunk, frames)
            lo, hi = max(0, start - overlap), min(frames, end + overlap)
            wav = vae(z[:, :, lo:hi])
            self._require_finite(wav, "vae", "vae", f"chunk {n}")
            pieces.append(wav[0, :, (start - lo) * hop : (start - lo) * hop + (end - start) * hop].float().cpu())
            if progress is not None:
                progress("vae", n + 1, len(starts))
        return torch.cat(pieces, dim=-1).numpy(), len(starts)


__all__ = ["TorchAceStep15Runtime", "resolve_dtypes", "VAE_CHUNK_FRAMES", "VAE_OVERLAP_FRAMES"]
