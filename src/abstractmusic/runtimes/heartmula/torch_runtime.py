"""HeartMuLa + HeartCodec on CUDA, Apple MPS or CPU with PyTorch.

Pipeline (see `contract` for the numbers):

1. tokenize tags and lyrics, lay out the prompt frames (text slot on, audio slots off), the
   conditioning frame taking `muq_linear(0)`;
2. autoregressive loop over 12.5 Hz frames: the backbone predicts codebook 0, the depth
   decoder the other 7, with classifier-free guidance over a batch of 2 (conditional,
   unconditional) when `cfg_scale != 1`;
3. HeartCodec: 8 code streams -> 25 Hz condition -> flow matching (Euler, 10 steps, CFG 1.25)
   in 372-code windows carried through 52-code contexts -> scalar decoder -> 48 kHz stereo,
   windows joined by a linear crossfade.

Dtype policy: the language model runs bfloat16 on CUDA/MPS and float32 on CPU unless `dtype`
says otherwise; the codec always runs float32 (its authors report bf16 degrades the audio).
Randomness (top-k sampling, codec noise) is drawn on the CPU from one `torch.Generator`
seeded with `settings.seed`, so a seed reproduces on any device of the same dtype policy.
"""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .. import torch_common as tc
from . import contract as c
from .contract import (
    HeartMuLaResult,
    HeartMuLaSettings,
    NoAudioGeneratedError,
    NumericalError,
    ProgressCallback,
    PromptTokens,
    encode_prompt,
)
from .torch_modules import CodecConfig, CodecRvq, FlowEstimator, HeartMuLaConfig, HeartMuLaModel, ScalarDecoder
from .weights import Snapshots, codec_config, generation_ids, load_tokenizer, missing_components, model_config, weight_files

_KNOWN_OPTIONS = ("check_finite", "tokenizer", "memory_mode")
MEMORY_MODES = ("resident", "staged")
COMPONENTS = ("model", "codec")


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
            raise ValueError("HeartMuLa does not run in float16 (the backbone overflows); use bfloat16 or float32.")
        if parsed == torch.bfloat16 and not tc.device_supports(device, torch.bfloat16):
            promotions["model"] = f"bfloat16 is not supported on {device}; float32 used"
            parsed = torch.float32
        model = parsed
    return {"model": model, "codec": torch.float32}, promotions


class TorchHeartMuLaRuntime:
    """One HeartMuLa + HeartCodec instance.

    Options:
      memory_mode: "resident" (default: both networks stay loaded) or "staged" (the language
        model is released before the codec is loaded and both are reloaded every call).
      check_finite: raise `contract.NumericalError` on NaN/Inf at any stage (default True).
      tokenizer: a preloaded `tokenizers.Tokenizer`; default: the HeartMuLaGen snapshot's.
    """

    runtime_name = "torch"

    def __init__(self, snapshots: Snapshots, *, device: str = "auto", dtype: Any = "auto", **options: Any) -> None:
        unknown = sorted(set(options) - set(_KNOWN_OPTIONS))
        if unknown:
            raise TypeError(f"Unknown TorchHeartMuLaRuntime option(s) {unknown}; known: {list(_KNOWN_OPTIONS)}")
        if not isinstance(snapshots, Snapshots):
            raise TypeError("snapshots must be a heartmula.weights.Snapshots")
        self.snapshots = snapshots
        self.device = tc.resolve_device(device)
        self.requested_dtype = dtype
        self.dtypes, self.dtype_promotions = resolve_dtypes(self.device, dtype)
        self.memory_mode = str(options.get("memory_mode", "resident"))
        if self.memory_mode not in MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {MEMORY_MODES}, got {self.memory_mode!r}")
        self.check_finite = bool(options.get("check_finite", True))
        self._tokenizer = options.get("tokenizer")
        self._model_config: Optional[HeartMuLaConfig] = None
        self._codec_config: Optional[CodecConfig] = None
        self._model: Optional[HeartMuLaModel] = None
        self._codec: Optional[Dict[str, torch.nn.Module]] = None
        self._ready = False
        self._load_seconds: Dict[str, float] = {}
        self._guard = threading.Lock()

    # --- lifecycle --------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        if not self._ready:
            return False
        if self.memory_mode == "resident":
            return self._model is not None and self._codec is not None
        return True

    @contextmanager
    def _exclusive(self, call: str):
        if not self._guard.acquire(blocking=False):
            raise RuntimeError(
                f"TorchHeartMuLaRuntime.{call}() was called while another call is running on the same "
                "instance; calls must be serialized by the caller."
            )
        try:
            yield
        finally:
            self._guard.release()

    def load(self) -> None:
        with self._exclusive("load"):
            if self.is_loaded:
                return
            missing = missing_components(self.snapshots)
            if missing:
                raise FileNotFoundError("HeartMuLa artifacts incomplete; missing: " + ", ".join(missing))
            if self._model_config is None:
                self._model_config = HeartMuLaConfig.from_json(model_config(self.snapshots))
                self._codec_config = CodecConfig.from_json(codec_config(self.snapshots))
                ids = generation_ids(self.snapshots)
                if ids["audio_eos_id"] != c.AUDIO_EOS_ID or ids["empty_id"] != c.EMPTY_ID:
                    raise ValueError(f"gen_config.json ids {ids} differ from this package's contract")
            if self._tokenizer is None:
                self._tokenizer = load_tokenizer(self.snapshots)
            if self.memory_mode == "resident":
                self._load_model()
                self._load_codec()
            self._ready = True

    def unload(self) -> None:
        with self._exclusive("unload"):
            self._release_model()
            self._release_codec()
            self._ready = False

    def _load_model(self) -> None:
        if self._model is not None:
            return
        assert self._model_config is not None
        t0 = time.perf_counter()
        reader = tc.SafetensorsReader(weight_files(self.snapshots.model))
        try:
            module = HeartMuLaModel(self._model_config)
            tc.materialize(module, HeartMuLaModel.parameter_plan(self._model_config), reader, device=self.device, dtype=self.dtypes["model"])
        finally:
            reader.close()
        tc.synchronize(self.device)
        self._model = module
        self._load_seconds["model"] = time.perf_counter() - t0

    def _load_codec(self) -> None:
        if self._codec is not None:
            return
        assert self._codec_config is not None
        t0 = time.perf_counter()
        cfg = self._codec_config
        reader = tc.SafetensorsReader(weight_files(self.snapshots.codec))
        try:
            parts: Dict[str, torch.nn.Module] = {}
            for name, module, plan in (
                ("rvq", CodecRvq(cfg), CodecRvq.parameter_plan(cfg)),
                ("estimator", FlowEstimator(cfg), FlowEstimator.parameter_plan(cfg)),
                ("decoder", ScalarDecoder(cfg), ScalarDecoder.parameter_plan(cfg)),
            ):
                parts[name] = tc.materialize(module, plan, reader, device=self.device, dtype=self.dtypes["codec"])
        finally:
            reader.close()
        tc.synchronize(self.device)
        self._codec = parts
        self._load_seconds["codec"] = time.perf_counter() - t0

    def _release_model(self) -> None:
        self._model = None
        tc.empty_cache(self.device)

    def _release_codec(self) -> None:
        self._codec = None
        tc.empty_cache(self.device)

    def describe(self) -> Dict[str, Any]:
        codec_bytes = sum(tc.module_nbytes(m) for m in (self._codec or {}).values())
        info: Dict[str, Any] = {
            "runtime": self.runtime_name,
            "device": str(self.device),
            "dtype": self._dtype_label(),
            "dtypes": {name: tc.dtype_name(value) for name, value in self.dtypes.items()},
            "dtype_requested": str(self.requested_dtype),
            "dtype_promotions": dict(self.dtype_promotions),
            "memory_mode": self.memory_mode,
            "snapshots": self.snapshots.as_dict(),
            "loaded_components": [n for n, present in (("model", self._model is not None), ("codec", self._codec is not None)) if present],
            "parameter_bytes": {"model": int(tc.module_nbytes(self._model)), "codec": int(codec_bytes)},
            "parameter_gb": {"model": round(tc.module_nbytes(self._model) / 1e9, 3), "codec": round(codec_bytes / 1e9, 3)},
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
        model, codec = tc.dtype_name(self.dtypes["model"]), tc.dtype_name(self.dtypes["codec"])
        return model if model == codec else f"{model} (codec={codec})"

    def _require_finite(self, tensor: torch.Tensor, stage: str, component: str, detail: str = "") -> None:
        if self.check_finite and not bool(torch.isfinite(tensor).all().item()):
            raise NumericalError(stage, device=str(self.device), dtype=tc.dtype_name(self.dtypes[component]), detail=detail)

    # --- generation -------------------------------------------------------------------------

    def generate(
        self,
        tags: str,
        lyrics: Optional[str],
        settings: HeartMuLaSettings,
        progress: Optional[ProgressCallback] = None,
    ) -> HeartMuLaResult:
        with self._exclusive("generate"):
            return self._generate(tags, lyrics, settings, progress)

    def _generate(self, tags: str, lyrics: Optional[str], settings: HeartMuLaSettings, progress: Optional[ProgressCallback]) -> HeartMuLaResult:
        if not self._ready:
            raise RuntimeError("TorchHeartMuLaRuntime.load() must be called before generate().")
        settings.validate()
        started = time.perf_counter()
        prompt = encode_prompt(self._tokenizer, tags, lyrics)
        c.check_positions(prompt.length, settings.max_frames)
        generator = torch.Generator(device="cpu")
        if settings.seed is not None:
            generator.manual_seed(int(settings.seed))
        else:
            generator.seed()
        seed_used = int(generator.initial_seed())

        if self.memory_mode == "staged":
            self._release_codec()
        self._load_model()
        t0 = time.perf_counter()
        with torch.inference_mode():
            codes, ended = self._autoregress(prompt, settings, generator, progress)
        ar_seconds = time.perf_counter() - t0
        if codes.shape[1] == 0:
            raise NoAudioGeneratedError("HeartMuLa emitted its end token before the first frame; try another seed or more tags.")
        if self.memory_mode == "staged":
            self._release_model()
        self._load_codec()
        t0 = time.perf_counter()
        with torch.inference_mode():
            audio, codec_details = self._decode(codes, settings, generator, progress)
        codec_seconds = time.perf_counter() - t0
        if self.memory_mode == "staged":
            self._release_codec()

        frames = int(codes.shape[1])
        target = frames * c.SAMPLES_PER_FRAME
        if not ended:
            # The frames cover the duration; the result is exactly the requested length.
            target = min(target, c.target_samples(settings.duration_s))
        audio = audio[:, :target]
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        details: Dict[str, Any] = {
            "seed": seed_used,
            "prompt": {"tags": prompt.tags, "lyrics": prompt.lyrics, "frames": prompt.length},
            "frames": frames,
            "frames_requested": settings.max_frames,
            "guidance": {"cfg_scale": settings.cfg_scale, "top_k": settings.top_k, "temperature": settings.temperature},
            "codec": codec_details,
            "peak_before_scaling": round(peak, 4),
            "dtypes": {name: tc.dtype_name(value) for name, value in self.dtypes.items()},
            "dtype_promotions": dict(self.dtype_promotions),
        }
        if peak > 1.0:
            # The codec's output is not normalised and can exceed full scale; integer WAV would clip.
            audio = audio / peak
            details["peak_scaling"] = round(1.0 / peak, 4)
        return HeartMuLaResult(
            audio=np.ascontiguousarray(audio, dtype=np.float32),
            sample_rate=c.SAMPLE_RATE_HZ,
            frames=frames,
            ended_by_end_token=ended,
            prompt_frames=prompt.length,
            runtime=self.runtime_name,
            device=str(self.device),
            dtype=self._dtype_label(),
            timings={"ar": round(ar_seconds, 3), "codec": round(codec_seconds, 3), "total": round(time.perf_counter() - started, 3)},
            details=details,
        )

    # --- stage 1: language model --------------------------------------------------------------

    def _sample(self, logits: torch.Tensor, settings: HeartMuLaSettings, generator: torch.Generator, allow_eos: bool) -> torch.Tensor:
        """`logits` (batch, vocab) float32 on the device -> one code per guided row, (rows,) int64 CPU.
        Under guidance the two halves (conditional, unconditional) are combined first."""

        if settings.guided:
            cond, uncond = logits.chunk(2, dim=0)
            logits = uncond + float(settings.cfg_scale) * (cond - uncond)
        logits = logits / float(settings.temperature)
        banned = list(c.UNDECODABLE_AUDIO_IDS) + ([] if allow_eos else [c.AUDIO_EOS_ID])
        logits[:, banned] = float("-inf")
        kth = torch.topk(logits, int(settings.top_k), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = torch.softmax(logits, dim=-1).cpu()
        return torch.multinomial(probs, 1, generator=generator)[:, 0]

    def _autoregress(
        self, prompt: PromptTokens, settings: HeartMuLaSettings, generator: torch.Generator, progress: Optional[ProgressCallback]
    ) -> Tuple[torch.Tensor, bool]:
        """Returns `(codes (8, frames) int64 CPU, ended_by_end_token)`."""

        model = self._model
        assert model is not None
        device, dtype = self.device, self.dtypes["model"]
        batch = 2 if settings.guided else 1
        nb = model.c.codebooks
        max_frames = settings.max_frames
        capacity = prompt.length + max_frames + 1
        cache = model.backbone.new_cache(batch, capacity, device=device, dtype=dtype)
        depth_cache = model.decoder.new_cache(batch, nb, device=device, dtype=dtype)
        unconditional_rows = torch.tensor([False, True], device=device) if settings.guided else None

        # Prompt frames: text slot on, audio slots off; the conditioning row is overwritten.
        text_ids = list(prompt.tag_ids) + [c.EMPTY_ID] + list(prompt.lyric_ids)
        tokens = torch.zeros(batch, prompt.length, nb + 1, dtype=torch.int64, device=device)
        tokens[:, :, nb] = torch.tensor(text_ids, device=device)
        mask = torch.zeros(batch, prompt.length, nb + 1, dtype=torch.bool, device=device)
        mask[:, :, nb] = True
        h = model.embed_frames(tokens, mask, unconditional_rows)
        cond_vector = model.conditioning_vector(torch.zeros(model.c.muq_dim, device=device, dtype=dtype))
        h[0, prompt.conditioning_index] = cond_vector.to(h.dtype)
        if settings.guided:
            h[1, prompt.conditioning_index] = model.unconditional_text_embedding[0].to(h.dtype)
        positions = torch.arange(prompt.length, device=device)

        frame_mask = torch.ones(batch, 1, nb + 1, dtype=torch.bool, device=device)
        frame_mask[:, :, nb] = False
        frames: List[torch.Tensor] = []
        ended = False
        for step in range(max_frames):
            if step > 0:
                tokens = torch.zeros(batch, 1, nb + 1, dtype=torch.int64, device=device)
                tokens[:, 0, :nb] = frames[-1].to(device)
                h = model.embed_frames(tokens, frame_mask, None)
                positions = torch.tensor([prompt.length + step - 1], device=device)
            last = model.backbone(h, positions, cache)[:, -1]  # (batch, dim) float32
            self._require_finite(last, "backbone", "model", f"frame {step}")
            allow_eos = settings.allow_early_end and step >= settings.min_frames
            code0 = self._sample(model.codebook0_logits(last), settings, generator, allow_eos)
            if int(code0[0]) >= c.AUDIO_EOS_ID:
                ended = True
                break
            frame = [code0]
            code_dev = code0.to(device).repeat(batch)
            depth_cache.reset()
            current = torch.cat((last[:, None, :].to(dtype), model.embed_audio(code_dev, 0)[:, None, :]), dim=1)
            depth_positions = torch.arange(2, device=device)
            for codebook in range(1, nb):
                hidden = model.decoder(model.project(current), depth_positions, depth_cache)[:, -1]
                self._require_finite(hidden, "depth decoder", "model", f"frame {step}, codebook {codebook}")
                code = self._sample(model.depth_logits(hidden, codebook), settings, generator, False)
                frame.append(code)
                code_dev = code.to(device).repeat(batch)
                current = model.embed_audio(code_dev, codebook)[:, None, :]
                depth_positions = depth_positions[-1:] + 1
            frames.append(torch.cat(frame))
            if progress is not None:
                progress("ar", len(frames), max_frames)
        del cache, depth_cache
        if not frames:
            return torch.zeros(nb, 0, dtype=torch.int64), ended
        return torch.stack(frames, dim=1), ended

    # --- stage 2: codec -----------------------------------------------------------------------

    def _decode(
        self, codes: torch.Tensor, settings: HeartMuLaSettings, generator: torch.Generator, progress: Optional[ProgressCallback]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        assert self._codec is not None
        rvq: Any = self._codec["rvq"]
        estimator: Any = self._codec["estimator"]
        decoder: Any = self._codec["decoder"]
        device = self.device
        num_codes = int(codes.shape[1])
        chunks = c.plan_codec_chunks(num_codes)
        padded = c.padded_code_length(num_codes)
        if padded > num_codes:
            # The reference tiles the codes (repeats the song) rather than zero-padding.
            repeats = math.ceil(padded / num_codes)
            codes = codes.repeat(1, repeats)[:, :padded]
        codes = codes.to(device)
        steps = int(settings.codec_steps)
        guidance = float(settings.codec_guidance_scale)
        guided = guidance > 1.0
        total_steps = steps * len(chunks)
        done = 0
        latent_dim = c.CODEC_LATENT_DIM
        window_latents = c.CODEC_CHUNK_LATENTS

        output: Optional[torch.Tensor] = None
        previous_latent: Optional[torch.Tensor] = None
        fade_in = torch.linspace(0.0, 1.0, c.CODEC_OVERLAP_SAMPLES, device=device)
        for chunk in chunks:
            window = codes[:, chunk.code_start : chunk.code_start + c.CODEC_CHUNK_CODES]
            mu = rvq(window)  # (1, 744, 512)
            noise = torch.randn(1, window_latents, latent_dim, generator=generator).to(device)
            context = torch.zeros(1, window_latents, latent_dim, device=device)
            ctx_len = chunk.context_latents
            if ctx_len:
                assert previous_latent is not None
                context[:, :ctx_len] = previous_latent[:, -ctx_len:]
            x = noise.clone()
            t_span = torch.linspace(0.0, 1.0, steps + 1)
            for i in range(steps):
                t = float(t_span[i])
                dt = float(t_span[i + 1] - t_span[i])
                if ctx_len:
                    x[:, :ctx_len] = (1.0 - (1.0 - 1e-6) * t) * noise[:, :ctx_len] + t * context[:, :ctx_len]
                t_tensor = torch.full((2 if guided else 1,), t, device=device)
                if guided:
                    inputs = torch.cat(
                        (torch.cat((x, x), 0), torch.cat((context, context), 0), torch.cat((torch.zeros_like(mu), mu), 0)), dim=2
                    )
                    velocity = estimator(inputs, t_tensor)
                    uncond, cond = velocity.chunk(2, dim=0)
                    velocity = uncond + guidance * (cond - uncond)
                else:
                    velocity = estimator(torch.cat((x, context, mu), dim=2), t_tensor)
                self._require_finite(velocity, "codec flow", "codec", f"chunk {chunk.index}, step {i}")
                x = x + dt * velocity
                done += 1
                if progress is not None:
                    progress("codec", done, total_steps)
            if ctx_len:
                x[:, :ctx_len] = context[:, :ctx_len]
            previous_latent = x
            stereo = x.reshape(1, window_latents, 2, latent_dim // 2).permute(0, 2, 3, 1).reshape(2, latent_dim // 2, window_latents)
            wav = decoder(stereo)[:, 0, : c.CODEC_CHUNK_SAMPLES]  # (2, samples)
            self._require_finite(wav, "codec decoder", "codec", f"chunk {chunk.index}")
            if output is None:
                output = wav
            else:
                head = output[:, -c.CODEC_OVERLAP_SAMPLES :] * (1.0 - fade_in) + wav[:, : c.CODEC_OVERLAP_SAMPLES] * fade_in
                output = torch.cat((output[:, : -c.CODEC_OVERLAP_SAMPLES], head, wav[:, c.CODEC_OVERLAP_SAMPLES :]), dim=1)
        assert output is not None
        audio = output.float().cpu().numpy()
        details = {
            "chunks": len(chunks),
            "codes": num_codes,
            "codes_padded": padded,
            "steps": steps,
            "guidance_scale": guidance,
            "window_samples": c.CODEC_CHUNK_SAMPLES,
            "overlap_samples": c.CODEC_OVERLAP_SAMPLES,
        }
        return audio, details


__all__ = ["TorchHeartMuLaRuntime", "resolve_dtypes", "MEMORY_MODES"]
