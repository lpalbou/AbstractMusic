"""PyTorch runtime for the MiniMax Music 3 weights (CUDA, Apple MPS, CPU).

AbstractMusic-owned implementation: imports `torch`, `numpy` and `safetensors` only
(plus this package's `contract`, `weights` and `torch_modules`). It does not import
`transformers`, `diffusers` or `einops`.

Pipeline per `contract.py`: tokenize the conditional/unconditional prompt pair, sample
one semantic code per frame from the global language model with classifier-free
guidance restricted to the semantic rows, sample the 7 residual codes per frame with the
depth decoder, collect the 8 per-frame hidden states, encode them onto the latent
timeline, denoise 200-frame windows with the flow-matching transformer (Euler, guidance
against zero conditioning, overlap splice/blend/carry), vocode each window, crop and
concatenate.

Randomness, all on the CPU so a seed means the same draws on every device:

* Autoregressive stage: one `torch.Generator` seeded with the seed, consumed in the
  reference pipeline's order (per frame: the semantic draw over the full vocabulary
  width, then the 7 residual draws). Given equal logits the draws are equal, and in
  float32 the stream matches the reference pipeline. In bfloat16 or across devices the
  logits differ in the last bits and a near-tie can flip a draw early, after which the
  songs differ.
* Flow stage: window k's initial noise comes from its own generator seeded with
  `flow_window_seed(seed, k)` (first 8 bytes, little-endian, of
  SHA-256(b"MiniMaxMusic3/flow-noise/<seed>/<k>"), masked to 63 bits). The reference
  pipeline draws the noise from the autoregressive generator instead, which makes it
  depend on how many frames were sampled, i.e. on the requested duration. With per-window
  seeds a longer request with the same seed and prompt renders the same audio as the
  shorter one wherever the two share the window plan:
  - the codes of the first N frames are identical (the end token is masked in both);
  - every window that lies wholly inside the first N frames has identical conditioning,
    noise and overlap carry, hence identical latents and waveform;
  - the shorter request's last window is cut at frame N (fewer frames, so different
    conditioning and noise shape) and it keeps its tail instead of handing it to the next
    window: audio after the start of that window's kept span differs.
"""

from __future__ import annotations

import gc
import hashlib
import os
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

try:  # `import torch` does not import the MPS helpers on every version (2.0 does not)
    import torch.mps  # noqa: F401
except Exception:  # pragma: no cover - builds without MPS support
    pass

from . import contract
from .contract import (
    AUDIO_CODE_OFFSET,
    AUDIO_END_TOKEN_ID,
    SEMANTIC_VOCAB_SIZE,
    MiniMaxMusic3Result,
    NoAudioGeneratedError,
    NumericalError,
    MiniMaxMusic3Settings,
    ProgressCallback,
    carry_span,
    encode_prompt,
    expected_samples,
    plan_windows,
)
from .torch_modules import (
    ConditionEncoder,
    ConditionEncoderConfig,
    DepthDecoder,
    DepthDecoderConfig,
    FlowTransformer,
    FlowTransformerConfig,
    GlobalLanguageModel,
    LanguageModelConfig,
    Vocoder,
    VocoderConfig,
    assign_parameters,
    module_nbytes,
)
from .weights import component_config, component_weight_files, load_tokenizer, missing_components

COMPONENTS = ("language_model", "rvq_depth_decoder", "condition_encoder", "transformer", "vocoder")
AR_COMPONENTS = ("language_model", "rvq_depth_decoder")
FLOW_COMPONENTS = ("condition_encoder", "transformer", "vocoder")
MEMORY_MODES = ("resident", "staged")  # plus "auto", resolved by `resolve_memory_mode`

# Output-head rows the sampler can emit: the 16384 semantic codes, then the end token.
_HEAD_ROW_RANGES = ((AUDIO_CODE_OFFSET, AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE), (AUDIO_END_TOKEN_ID, AUDIO_END_TOKEN_ID + 1))
_END_COLUMN = SEMANTIC_VOCAB_SIZE
# Embedding rows ever looked up: prompt text/structure tokens and semantic codes.
_EMBED_ROWS = AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE

_DTYPE_NAMES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}

# Automatic dtype per device and component, measured with torch 2.12 and the published
# weights on Apple silicon (MPS):
# * language model + depth decoder bf16: finite; teacher-forced logits within 1.8% (rel L2)
#   of float32, top-50 overlap 97%.
# * transformer bf16: finite; one window's latents within 1.8% of float32 (waveform SNR
#   30.8 dB), 0.67 s per guided step vs 1.58 s in float32.
# * condition encoder and vocoder float32 always (see `_PINNED_FLOAT32`).
# CUDA uses the same per-component choice (bf16 is native there) but is untested.
# CPU: float32 everywhere (43.4 GB of weights, 51 GB peak RSS; AR 0.92 frames/s, 5.2 s per
# guided transformer step). Measured opt-in: dtype={"language_model": "bfloat16",
# "rvq_depth_decoder": "bfloat16"} runs the AR stage at 2.9 frames/s with 16.7 GB instead
# of 33.4 GB (finite; the prompt prefill upcasts to float32).
_AUTO_DTYPES: Dict[str, Dict[str, torch.dtype]] = {
    "cuda": {
        "language_model": torch.bfloat16,
        "rvq_depth_decoder": torch.bfloat16,
        "condition_encoder": torch.float32,
        "transformer": torch.bfloat16,
        "vocoder": torch.float32,
    },
    "mps": {
        "language_model": torch.bfloat16,
        "rvq_depth_decoder": torch.bfloat16,
        "condition_encoder": torch.float32,
        "transformer": torch.bfloat16,
        "vocoder": torch.float32,
    },
    "cpu": {name: torch.float32 for name in COMPONENTS},
}

# Components a single dtype name never moves off float32 (the same rule as the MLX
# runtime). Both are small and run once per window; half precision buys almost nothing:
# the bfloat16 vocoder measured 41.6 dB SNR against float32 on real latents (37.9 dB in
# the MLX runtime) and the float16 vocoder produced NaN on real latents. An explicit
# half-precision vocoder in a mapping is refused for those reasons; an explicit
# half-precision condition encoder is allowed.
_PINNED_FLOAT32 = ("condition_encoder", "vocoder")

# Component names accepted in a dtype mapping: this runtime's names and the MLX runtime's.
_COMPONENT_ALIASES = {
    "language_model": "language_model",
    "lm": "language_model",
    "rvq_depth_decoder": "rvq_depth_decoder",
    "depth": "rvq_depth_decoder",
    "condition_encoder": "condition_encoder",
    "condition": "condition_encoder",
    "transformer": "transformer",
    "dit": "transformer",
    "vocoder": "vocoder",
}

_KNOWN_OPTIONS = ("memory_mode", "tokenizer", "prefill_chunk", "batch_guidance", "check_finite")

# Run the conditional and unconditional transformer passes as one batch of 2? Measured on
# MPS (689 latents, real weights): bf16 0.674 s batched vs 0.672 s for two passes, float32
# 1.621 s vs 1.577 s; CPU float32: 4.84 s vs 4.79 s. No gain, so two passes (half the
# activation memory). CUDA: untested, two passes.
_BATCH_GUIDANCE_AUTO = {"mps": False, "cpu": False, "cuda": False}

# memory_mode="auto" thresholds. Measured resident peaks: about 22 GB allocated (26 GB
# driver) on MPS with the automatic dtypes, 51 GB process RSS on CPU in float32; staged
# about 17 GB on MPS. A float32 language model (CPU default, or MPS without bfloat16)
# doubles the language-model share, hence the 96 GiB threshold for it. CUDA: 30 GiB, so a
# nominal "32 GB" card (about 31.8 GiB reported) is resident with ~4 GiB of headroom over the
# 26 GB driver peak measured on MPS (untested on CUDA). Sizes are compared and printed in GiB.
_GIB = 1024**3
CUDA_RESIDENT_MIN_DEVICE_BYTES = 30 * _GIB
RESIDENT_MIN_SYSTEM_BYTES = 48 * _GIB
CPU_FLOAT32_RESIDENT_MIN_SYSTEM_BYTES = 96 * _GIB


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def resolve_device(device: str = "auto") -> torch.device:
    """`auto` -> CUDA, then MPS, then CPU."""

    name = str(device or "auto").strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was requested but torch reports no CUDA device.")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device='mps' was requested but torch reports MPS unavailable.")
    if dev.type not in ("cuda", "mps", "cpu"):
        raise ValueError(f"Unsupported torch device {device!r}; use auto, cuda, cuda:N, mps or cpu.")
    return dev


def _device_supports(device: torch.device, dtype: torch.dtype) -> bool:
    """Can `device` hold and multiply `dtype` tensors? (MPS bfloat16: torch >= 2.3; 2.0-2.2 refuse it.)

    The probe converts a CPU tensor: an unsupported dtype then raises a catchable TypeError.
    Allocating it directly on the device (`torch.ones(..., device="mps", dtype=bfloat16)`)
    aborts the whole process on torch 2.0.
    """

    if dtype == torch.float32 or device.type == "cpu":
        return True
    try:
        a = torch.ones(8, 8).to(device=device, dtype=dtype)
        return bool(torch.isfinite((a @ a).float()).all().item())
    except Exception:
        return False


def _parse_dtype(value: Any) -> Optional[torch.dtype]:
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        if value not in _DTYPE_NAMES.values():
            raise ValueError(f"Unsupported dtype {value}; use float32, bfloat16 or float16.")
        return value
    text = str(value).strip().lower().replace("torch.", "")
    if text == "auto":
        return None
    if text not in _DTYPE_NAMES:
        raise ValueError(f"Unknown dtype {value!r}; use auto, float32, bfloat16 or float16.")
    return _DTYPE_NAMES[text]


def resolve_dtype_plan(
    device: torch.device, dtype: Union[str, torch.dtype, Mapping[str, Any], None]
) -> Tuple[Dict[str, torch.dtype], Dict[str, str]]:
    """Per-component compute dtypes and the promotions applied to the request.

    `dtype` is "auto" (measured per device), one dtype name, or a mapping {component:
    dtype} (names as in `COMPONENTS`, or the MLX runtime's lm/depth/condition/dit/vocoder)
    whose missing components use the automatic choice. One dtype name applies to the
    language model, depth decoder and transformer; the condition encoder and vocoder stay
    float32 and each such promotion is returned as {component: "requested -> float32"}.
    A float16 or bfloat16 vocoder in a mapping raises ValueError.
    """

    auto = dict(_AUTO_DTYPES[device.type])
    if device.type != "cpu" and not _device_supports(device, torch.bfloat16):
        auto = {name: torch.float32 for name in COMPONENTS}
    promotions: Dict[str, str] = {}
    if isinstance(dtype, Mapping):
        resolved = dict(auto)
        for key, value in dtype.items():
            name = _COMPONENT_ALIASES.get(str(key))
            if name is None:
                raise ValueError(f"Unknown component {key!r} in dtype mapping; components: {COMPONENTS}")
            parsed = _parse_dtype(value)
            if parsed is None:
                continue
            if name == "vocoder" and parsed != torch.float32:
                raise ValueError(
                    f"vocoder dtype {_dtype_name(parsed)} is refused: the vocoder runs in float32. Measured on real "
                    "latents: bfloat16 is 37.9-41.6 dB SNR from float32 and float16 produces NaN; float32 costs "
                    "under a second per 8-second window."
                )
            resolved[name] = parsed
    else:
        parsed = _parse_dtype(dtype)
        if parsed is None:
            resolved = auto
        else:
            resolved = {name: parsed for name in COMPONENTS}
            for name in _PINNED_FLOAT32:
                if parsed != torch.float32:
                    resolved[name] = torch.float32
                    promotions[name] = f"{_dtype_name(parsed)} -> float32"
    for name, value in resolved.items():
        if not _device_supports(device, value):
            raise RuntimeError(f"{_dtype_name(value)} is not supported on {device} (component {name}).")
    return resolved, promotions


def resolve_dtypes(device: torch.device, dtype: Union[str, torch.dtype, Mapping[str, Any], None]) -> Dict[str, torch.dtype]:
    """Per-component compute dtypes (see `resolve_dtype_plan`)."""

    return resolve_dtype_plan(device, dtype)[0]


def system_memory_bytes() -> Optional[int]:
    """Physical RAM in bytes, or None when it cannot be read."""

    try:
        if sys.platform == "win32":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _Status()
            status.dwLength = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return int(status.ullTotalPhys)
            return None
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        return None


def _cuda_memory_bytes(device: torch.device) -> Optional[int]:
    try:
        return int(torch.cuda.get_device_properties(device).total_memory)
    except Exception:
        return None


def resolve_memory_mode(
    requested: str,
    device: torch.device,
    dtypes: Mapping[str, torch.dtype],
    *,
    device_memory: Optional[int] = None,
    system_memory: Optional[int] = None,
) -> Tuple[str, str]:
    """(memory_mode, reason). "auto" resolves to "resident" when everything fits comfortably.

    CUDA: resident when the device has at least 30 GiB (nominal 32 GB cards), else staged.
    MPS and CPU: resident when system RAM is at least 48 GiB, or 96 GiB when the language
    model runs in float32
    (CPU default; MPS without bfloat16 support), else staged. Unknown memory sizes resolve
    to staged. `device_memory` / `system_memory`
    override the detected sizes (tests).
    """

    mode = str(requested or "auto").strip().lower()
    if mode in MEMORY_MODES:
        return mode, "requested"
    if mode != "auto":
        raise ValueError(f"memory_mode must be one of auto, {', '.join(MEMORY_MODES)}; got {requested!r}")
    if device.type == "cuda":
        total = device_memory if device_memory is not None else _cuda_memory_bytes(device)
        need, what = CUDA_RESIDENT_MIN_DEVICE_BYTES, "CUDA device memory"
    else:
        total = system_memory if system_memory is not None else system_memory_bytes()
        float32_lm = dtypes.get("language_model") == torch.float32
        need = CPU_FLOAT32_RESIDENT_MIN_SYSTEM_BYTES if float32_lm else RESIDENT_MIN_SYSTEM_BYTES
        what = "system RAM" + (" (float32 language model)" if float32_lm else "")
    if total is None:
        return "staged", f"auto: {what} unknown, staged"
    verdict = "resident" if total >= need else "staged"
    relation = ">=" if verdict == "resident" else "<"
    return verdict, f"auto: {what} {total / _GIB:.1f} GiB {relation} {need / _GIB:.0f} GiB -> {verdict}"


# --- weight loading ------------------------------------------------------------------------


class _SafetensorsReader:
    """Reads checkpoint tensors on the CPU, one at a time, from (sharded) safetensors."""

    def __init__(self, files: List[Path]) -> None:
        from safetensors import safe_open  # type: ignore

        self._handles = [safe_open(os.fspath(path), framework="pt", device="cpu") for path in files]
        self._where: Dict[str, Any] = {}
        for handle in self._handles:
            for key in handle.keys():
                self._where[key] = handle

    def _handle(self, key: str) -> Any:
        try:
            return self._where[key]
        except KeyError:
            raise KeyError(f"checkpoint tensor {key!r} not found") from None

    def get(self, key: str) -> torch.Tensor:
        return self._handle(key).get_tensor(key)

    def rows(self, key: str, start: int, stop: int) -> torch.Tensor:
        return self._handle(key).get_slice(key)[start:stop]

    def close(self) -> None:
        self._handles = []
        self._where = {}


def _materialize(module: torch.nn.Module, plan: Dict[str, Any], reader: Any, *, device: torch.device, dtype: torch.dtype) -> torch.nn.Module:
    keep_float32 = set(getattr(module, "FLOAT32_PARAMETERS", ()))
    tensors: Dict[str, torch.Tensor] = {}
    for name, build in plan.items():
        tensor = build(reader)
        target = torch.float32 if name in keep_float32 else dtype
        tensors[name] = tensor.to(dtype=target).contiguous().to(device)
        del tensor
    assign_parameters(module, tensors)
    return module.eval()


def build_component(name: str, configs: Mapping[str, Dict], reader: Any, *, device: torch.device, dtype: torch.dtype) -> torch.nn.Module:
    """Build one network from its config and checkpoint reader, directly in `dtype` on `device`."""

    cfg = configs[name]
    if name == "language_model":
        c = LanguageModelConfig.from_json(cfg)
        if c.vocab_size < _EMBED_ROWS:
            raise ValueError(f"language model vocabulary {c.vocab_size} is smaller than the semantic code range")
        module = GlobalLanguageModel(c, embed_rows=_EMBED_ROWS, head_rows=SEMANTIC_VOCAB_SIZE + 1)
        plan = GlobalLanguageModel.parameter_plan(c, embed_rows=_EMBED_ROWS, head_row_ranges=_HEAD_ROW_RANGES)
    elif name == "rvq_depth_decoder":
        c = DepthDecoderConfig.from_json(cfg)
        module, plan = DepthDecoder(c), DepthDecoder.parameter_plan(c)
    elif name == "condition_encoder":
        c = ConditionEncoderConfig.from_json(cfg)
        module, plan = ConditionEncoder(c), ConditionEncoder.parameter_plan(c)
    elif name == "transformer":
        c = FlowTransformerConfig.from_json(cfg)
        module, plan = FlowTransformer(c), FlowTransformer.parameter_plan(c)
    elif name == "vocoder":
        c = VocoderConfig.from_json(cfg)
        module, plan = Vocoder(c), Vocoder.parameter_plan(c)
    else:  # pragma: no cover
        raise ValueError(name)
    return _materialize(module, plan, reader, device=device, dtype=dtype)


def _check_configs(configs: Mapping[str, Dict]) -> None:
    """Fail loudly when the checkpoint disagrees with the contract this runtime implements."""

    lm = LanguageModelConfig.from_json(configs["language_model"])
    depth = DepthDecoderConfig.from_json(configs["rvq_depth_decoder"])
    cond = ConditionEncoderConfig.from_json(configs["condition_encoder"])
    dit = FlowTransformerConfig.from_json(configs["transformer"])
    voc = VocoderConfig.from_json(configs["vocoder"])
    problems = []
    if depth.hidden_size != lm.hidden_size:
        problems.append("depth decoder hidden size != language model hidden size")
    if depth.num_codebooks != contract.NUM_CODEBOOKS or depth.num_codebooks != cond.num_condition_layers:
        problems.append("codebook count disagrees with the contract / condition encoder")
    if depth.audio_vocab_size != contract.DEPTH_VOCAB_SIZE:
        problems.append("residual codebook size != contract.DEPTH_VOCAB_SIZE")
    if cond.condition_hidden_dim != lm.hidden_size or cond.out_dim != dit.condition_dim:
        problems.append("condition encoder dimensions disagree with the language model / transformer")
    if cond.output_hop_length != contract.LATENT_HOP_SAMPLES or voc.hop_length != contract.LATENT_HOP_SAMPLES:
        problems.append("latent hop length != contract.LATENT_HOP_SAMPLES")
    if cond.output_sampling_rate != contract.SAMPLE_RATE_HZ or voc.sampling_rate != contract.SAMPLE_RATE_HZ:
        problems.append("sample rate != contract.SAMPLE_RATE_HZ")
    if cond.input_sampling_rate / cond.input_hop_length != contract.FRAME_RATE_HZ:
        problems.append("frame rate != contract.FRAME_RATE_HZ")
    if voc.latent_channels != dit.in_channels:
        problems.append("vocoder latent channels != transformer channels")
    if lm.num_heads % lm.num_kv_heads:
        problems.append("attention heads are not a multiple of KV heads")
    if problems:
        raise ValueError("MiniMax Music 3 checkpoint does not match the runtime contract: " + "; ".join(problems))


# --- sampling (CPU, float32) -----------------------------------------------------------------


def _top_k_probabilities(values: torch.Tensor, top_k: int) -> torch.Tensor:
    """Top-k (every id tied with the k-th value stays), softmax. Masked ids are -inf; NaN is an error."""

    if bool(torch.isnan(values).any()) or bool(torch.isposinf(values).any()):
        raise NumericalError("sampling", detail="NaN or +inf in the guided logits")
    k = min(int(top_k), values.shape[-1])
    kth_largest = torch.topk(values, k, dim=-1).values.amin(dim=-1, keepdim=True)
    candidates = torch.where(values >= kth_largest, values, torch.full_like(values, -float("inf")))
    probs = torch.softmax(candidates, dim=-1)
    if not bool(torch.isfinite(probs).all()) or not bool((probs.sum(dim=-1) > 0).all()):
        raise NumericalError("sampling", detail="no finite candidate left to sample")
    return probs


def guided_semantic_distribution(
    logits: torch.Tensor,
    *,
    guidance_scale: float,
    guidance_top_k: int,
    top_k: int,
    temperature: float,
    end_allowed: bool,
) -> torch.Tensor:
    """Sampling distribution over [semantic codes..., end] from (2, 16385) [cond, uncond] logits."""

    cond = logits[0:1].clone()
    uncond = logits[1:2].clone()
    if not end_allowed:
        cond[:, _END_COLUMN] = -float("inf")
        uncond[:, _END_COLUMN] = -float("inf")
    guided = uncond + (cond - uncond) * float(guidance_scale)
    k = min(int(guidance_top_k), cond.shape[-1])
    threshold = torch.topk(cond, k, dim=-1).values[..., -1:]
    guided = guided.masked_fill(cond < threshold, -float("inf"))
    if not end_allowed:
        guided[:, _END_COLUMN] = -float("inf")
    if float(temperature) != 1.0:
        guided = guided / float(temperature)
    return _top_k_probabilities(guided, top_k)


def guided_depth_distribution(logits: torch.Tensor, *, guidance_scale: float, top_k: int, temperature: float) -> torch.Tensor:
    cond, uncond = logits[0:1], logits[1:2]
    guided = uncond + (cond - uncond) * float(guidance_scale)
    if float(temperature) != 1.0:
        guided = guided / float(temperature)
    return _top_k_probabilities(guided, top_k)


END_SIGNAL_THRESHOLD = 0.5
# Test switch: False skips the extra end-token computation (recorded as NaN). The tests use it
# to show the recording changes no draw, code or sample.
_RECORD_END_SIGNAL = True


def end_signal(end_probabilities: Sequence[float]) -> Dict[str, Any]:
    """`details` entries describing where the model wanted to end the song.

    `end_token_probability[k]` is the probability the sampler would have given the end token
    at the decode step that emitted frame k (step k + 1; step 0 emits no frame), had the end
    token not been masked: the step's float32 logits for the 16384 semantic rows and the end
    token, guidance, the conditional top-k restriction, temperature, the final top-k, softmax
    (exactly the sampling distribution with the end token allowed; 0 when the end token
    falls outside the conditional top-k). `end_signal_frame` is the first frame where it is
    >= 0.5 (None if never), `end_signal_s` the same in seconds.
    """

    rounded = [round(float(p), 4) for p in end_probabilities]
    frame = next((k for k, p in enumerate(end_probabilities) if p >= END_SIGNAL_THRESHOLD), None)
    return {
        "end_token_probability": rounded,
        "end_signal_frame": frame,
        "end_signal_s": None if frame is None else frame / contract.FRAME_RATE_HZ,
    }


def flow_window_seed(seed: int, window_index: int) -> int:
    """Seed of window `window_index`'s noise generator (see the module docstring)."""

    digest = hashlib.sha256(f"MiniMaxMusic3/flow-noise/{int(seed)}/{int(window_index)}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


def flow_schedule(steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(timesteps[steps], sigmas[steps + 1]) in float32: t_i = 1 - linspace(1, 1/N, N)[i], terminal 1."""

    base = torch.from_numpy(np.linspace(1.0, 1.0 / steps, steps).astype(np.float32))
    times = 1.0 - base
    return times, torch.cat([times, torch.ones(1)])


# --- memory accounting -------------------------------------------------------------------------


class _MemoryWatch:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.peak_device = 0
        self.peak_driver = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def sample(self) -> None:
        if self.device.type == "mps":
            if hasattr(torch.mps, "driver_allocated_memory"):
                self.peak_device = max(self.peak_device, int(torch.mps.current_allocated_memory()))
                self.peak_driver = max(self.peak_driver, int(torch.mps.driver_allocated_memory()))
        elif self.device.type == "cuda":
            self.peak_device = max(self.peak_device, int(torch.cuda.max_memory_allocated(self.device)))
            self.peak_driver = max(self.peak_driver, int(torch.cuda.max_memory_reserved(self.device)))

    def report(self) -> Dict[str, Any]:
        self.sample()
        out: Dict[str, Any] = {}
        try:  # `resource` is POSIX-only (absent on Windows): the peak RSS is reported when available
            import resource

            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            out["process_max_rss_gb"] = round(int(maxrss if sys.platform == "darwin" else maxrss * 1024) / 1e9, 2)
        except Exception:
            pass
        if self.device.type == "mps":
            out["mps_peak_allocated_gb_sampled"] = round(self.peak_device / 1e9, 2)
            out["mps_peak_driver_gb_sampled"] = round(self.peak_driver / 1e9, 2)
        elif self.device.type == "cuda":
            out["cuda_peak_allocated_gb"] = round(self.peak_device / 1e9, 2)
            out["cuda_peak_reserved_gb"] = round(self.peak_driver / 1e9, 2)
        return out


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _empty_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


class _IndexStaging:
    """Persistent CPU index buffers copied to the device without blocking.

    Creating a device tensor from Python ints costs a blocking host-to-device copy per call
    (~0.2 ms on MPS, ~8 per frame). These buffers are written only after the loop has read
    logits back to the CPU, which waits for every earlier queued copy, and they outlive
    the copies, so the non-blocking transfer never reads a buffer that changed or was freed.
    """

    def __init__(self, device: torch.device, codebooks: int) -> None:
        self.device = device
        self.semantic = torch.zeros(1, dtype=torch.long)
        self.pair = torch.zeros(2, dtype=torch.long)
        self.frame = torch.zeros(2, codebooks, dtype=torch.long)

    def send(self, buffer: torch.Tensor) -> torch.Tensor:
        if self.device.type == "cpu":
            return buffer.clone()
        return buffer.to(self.device, non_blocking=True)


@dataclass
class AutoregressiveOutput:
    frame_hiddens: torch.Tensor  # (1, frames, num_codebooks * hidden) on the device
    codes: torch.Tensor  # (frames, num_codebooks) int64 on the CPU
    ended_by_end_token: bool
    prompt_tokens: int
    seconds: float
    details: Dict[str, Any] = field(default_factory=dict)


class TorchMiniMaxMusic3Runtime:
    """MiniMax Music 3 on CUDA, Apple MPS or CPU with PyTorch.

    dtype: "auto" (measured per device and component), one dtype name, or a mapping
      {component: dtype}; see `resolve_dtype_plan`. One dtype name applies to the language
      model, depth decoder and transformer; the condition encoder and vocoder stay float32
      and the promotion is reported in `describe()` and `details`. An explicit float16 or
      bfloat16 vocoder is refused at construction.

    Options:
      memory_mode: "auto" (default; see `resolve_memory_mode`), "resident" (all networks
        stay loaded; fastest for repeated calls) or "staged" (language model + depth
        decoder for the autoregressive stage, released, then condition encoder +
        transformer + vocoder; lower peak memory, reloads every call). The resolved mode
        and the reason are in `describe()` and `details`.
      prefill_chunk: prompt tokens per prefill pass (bounds attention memory; default 1024).
      batch_guidance: run the conditional and unconditional transformer passes as one batch
        of 2 ("auto": the measured faster choice per device).
      check_finite: raise `contract.NumericalError` on NaN/Inf at any stage (default True).
      tokenizer: a preloaded tokenizer (anything with `encode(text).ids`); default: the
        snapshot's `tokenizer/tokenizer.json`.
    """

    runtime_name = "torch"

    def __init__(self, snapshot_dir: Any, *, device: str = "auto", dtype: Any = "auto", **options: Any) -> None:
        unknown = sorted(set(options) - set(_KNOWN_OPTIONS))
        if unknown:
            raise TypeError(f"Unknown TorchMiniMaxMusic3Runtime option(s) {unknown}; known: {list(_KNOWN_OPTIONS)}")
        self.snapshot_dir = Path(str(snapshot_dir)).expanduser()
        self.device = resolve_device(device)
        self.requested_dtype = dtype
        self.dtypes, self.dtype_promotions = resolve_dtype_plan(self.device, dtype)
        self.requested_memory_mode = str(options.get("memory_mode", "auto"))
        self.memory_mode, self.memory_mode_reason = resolve_memory_mode(self.requested_memory_mode, self.device, self.dtypes)
        self.prefill_chunk = int(options.get("prefill_chunk", 1024))
        if self.prefill_chunk < 1:
            raise ValueError("prefill_chunk must be >= 1")
        batch_guidance = options.get("batch_guidance", "auto")
        self.batch_guidance = _BATCH_GUIDANCE_AUTO[self.device.type] if batch_guidance == "auto" else bool(batch_guidance)
        self.check_finite = bool(options.get("check_finite", True))
        self._tokenizer = options.get("tokenizer")
        self._configs: Optional[Dict[str, Dict]] = None
        self._modules: Dict[str, torch.nn.Module] = {}
        self._ready = False
        self._load_seconds: Dict[str, float] = {}
        self._guard = threading.Lock()

    # --- lifecycle --------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        if not self._ready:
            return False
        if self.memory_mode == "resident":
            return all(name in self._modules for name in COMPONENTS)
        return True

    @contextmanager
    def _exclusive(self, call: str):
        # One call at a time per instance: the depth decoder's per-frame cache, the KV cache
        # sizing and staged loading are instance state, so a second concurrent call would
        # corrupt the first. Raise instead of waiting; callers that want queueing hold a lock.
        if not self._guard.acquire(blocking=False):
            raise RuntimeError(
                f"TorchMiniMaxMusic3Runtime.{call}() was called while another call is running on the same "
                "instance; calls must be serialized by the caller (or use one instance per thread)."
            )
        try:
            yield
        finally:
            self._guard.release()

    def load(self) -> None:
        with self._exclusive("load"):
            self._load()

    def _load(self) -> None:
        if self.is_loaded:
            return
        missing = missing_components(self.snapshot_dir)
        if missing:
            raise FileNotFoundError(f"MiniMax Music 3 snapshot at {self.snapshot_dir} is incomplete; missing: {', '.join(missing)}")
        if self._configs is None:
            configs = {name: component_config(self.snapshot_dir, name) for name in COMPONENTS}
            _check_configs(configs)
            self._configs = configs
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(self.snapshot_dir)
        if self.memory_mode == "resident":
            self._load_components(COMPONENTS)
        self._ready = True

    def unload(self) -> None:
        with self._exclusive("unload"):
            self._release(tuple(self._modules))
            self._ready = False

    def _load_components(self, names: Tuple[str, ...]) -> float:
        assert self._configs is not None
        started = time.perf_counter()
        for name in names:
            if name in self._modules:
                continue
            t0 = time.perf_counter()
            reader = _SafetensorsReader(component_weight_files(self.snapshot_dir, name))
            try:
                self._modules[name] = build_component(name, self._configs, reader, device=self.device, dtype=self.dtypes[name])
            finally:
                reader.close()
            _synchronize(self.device)
            self._load_seconds[name] = time.perf_counter() - t0
        return time.perf_counter() - started

    def _release(self, names: Tuple[str, ...]) -> None:
        for name in names:
            module = self._modules.pop(name, None)
            if isinstance(module, DepthDecoder):
                module.release_cache()
            del module
        _empty_cache(self.device)

    def describe(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "runtime": self.runtime_name,
            "device": str(self.device),
            "dtype": self._dtype_label(),
            "dtypes": {name: _dtype_name(value) for name, value in self.dtypes.items()},
            "dtype_requested": str(self.requested_dtype),
            "dtype_promotions": dict(self.dtype_promotions),
            "memory_mode": self.memory_mode,
            "memory_mode_reason": self.memory_mode_reason,
            "snapshot_dir": str(self.snapshot_dir),
            "loaded_components": sorted(self._modules),
            "parameter_bytes": {name: int(module_nbytes(m)) for name, m in self._modules.items()},
            "parameter_gb": {name: round(module_nbytes(m) / 1e9, 3) for name, m in self._modules.items()},
            "load_seconds": {name: round(value, 2) for name, value in self._load_seconds.items()},
        }
        if self.device.type == "mps":
            for key, fn in (("mps_allocated_gb", "current_allocated_memory"), ("mps_recommended_max_gb", "recommended_max_memory")):
                if hasattr(torch.mps, fn):  # recommended_max_memory: torch >= 2.4
                    info[key] = round(getattr(torch.mps, fn)() / 1e9, 2)
        elif self.device.type == "cuda":
            info["cuda_allocated_gb"] = round(torch.cuda.memory_allocated(self.device) / 1e9, 2)
        return info

    def _dtype_label(self) -> str:
        values = {_dtype_name(v) for v in self.dtypes.values()}
        if len(values) == 1:
            return values.pop()
        main = _dtype_name(self.dtypes["language_model"])
        others = [f"{n}={_dtype_name(v)}" for n, v in self.dtypes.items() if _dtype_name(v) != main]
        return f"{main} ({', '.join(others)})"

    # --- checks -----------------------------------------------------------------------------

    def _require_finite(self, tensor: torch.Tensor, stage: str, component: str, detail: str = "") -> None:
        if self.check_finite and not bool(torch.isfinite(tensor).all().item()):
            raise NumericalError(stage, device=str(self.device), dtype=_dtype_name(self.dtypes[component]), detail=detail)

    # --- generation -------------------------------------------------------------------------

    def generate(
        self,
        caption: str,
        lyrics: Optional[str],
        settings: MiniMaxMusic3Settings,
        *,
        progress: Optional[ProgressCallback] = None,
    ) -> MiniMaxMusic3Result:
        with self._exclusive("generate"):
            return self._generate(caption, lyrics, settings, progress=progress)

    def _generate(
        self,
        caption: str,
        lyrics: Optional[str],
        settings: MiniMaxMusic3Settings,
        *,
        progress: Optional[ProgressCallback] = None,
    ) -> MiniMaxMusic3Result:
        settings = (settings or MiniMaxMusic3Settings()).validate()
        started = time.perf_counter()
        load_seconds = 0.0
        if not self.is_loaded:
            t0 = time.perf_counter()
            self._load()
            load_seconds += time.perf_counter() - t0
        prompt = encode_prompt(self._tokenizer, caption, lyrics)
        seed = int(settings.seed) if settings.seed is not None else int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
        generator = torch.Generator(device="cpu").manual_seed(seed)
        watch = _MemoryWatch(self.device)

        staged = self.memory_mode == "staged"
        try:
            load_seconds += self._load_components(AR_COMPONENTS)
            watch.sample()
            with torch.inference_mode():
                ar = self.autoregress(prompt, settings, generator, progress=progress, watch=watch)
        finally:
            if staged:
                self._release(AR_COMPONENTS)
        try:
            load_seconds += self._load_components(FLOW_COMPONENTS)
            watch.sample()
            with torch.inference_mode():
                latents, flow_seconds, flow_details = self.flow(ar.frame_hiddens, settings, generator, progress=progress, watch=watch)
                del ar.frame_hiddens
                audio, vocoder_seconds = self.vocode(latents, plan_windows(int(ar.codes.shape[0])), progress=progress, watch=watch)
        finally:
            if staged:
                self._release(FLOW_COMPONENTS)
        frames = int(ar.codes.shape[0])
        if audio.shape[-1] != expected_samples(frames):
            raise RuntimeError(f"stitched {audio.shape[-1]} samples, expected {expected_samples(frames)} for {frames} frames")
        total = time.perf_counter() - started
        details: Dict[str, Any] = {
            "seed": seed,
            "rng": "cpu torch.Generator(seed) for the AR draws (semantic over the full vocabulary width, then 7 residual per frame); window k noise from flow_window_seed(seed, k)",
            "memory_mode": self.memory_mode,
            "memory_mode_reason": self.memory_mode_reason,
            "dtypes": {name: _dtype_name(value) for name, value in self.dtypes.items()},
            "dtype_promotions": dict(self.dtype_promotions),
            "max_frames": settings.max_frames,
            "min_frames": settings.min_frames,
            "ar_frames_per_s": round(frames / ar.seconds, 2) if ar.seconds > 0 else None,
            "realtime_factor": round(total / (frames / contract.FRAME_RATE_HZ), 2),
            **ar.details,
            **flow_details,
            **watch.report(),
        }
        return MiniMaxMusic3Result(
            audio=audio,
            sample_rate=contract.SAMPLE_RATE_HZ,
            frames=frames,
            ended_by_end_token=ar.ended_by_end_token,
            prompt_tokens=len(prompt),
            runtime=self.runtime_name,
            device=str(self.device),
            dtype=self._dtype_label(),
            timings={
                "load": round(load_seconds, 3),
                "ar": round(ar.seconds, 3),
                "flow": round(flow_seconds, 3),
                "vocoder": round(vocoder_seconds, 3),
                "total": round(total, 3),
            },
            details=details,
        )

    # --- autoregressive stage -------------------------------------------------------------

    def autoregress(
        self,
        prompt: contract.PromptTokens,
        settings: MiniMaxMusic3Settings,
        generator: torch.Generator,
        *,
        progress: Optional[ProgressCallback] = None,
        watch: Optional[_MemoryWatch] = None,
        min_frames: Optional[int] = None,
        _forced_codes: Optional[Any] = None,
        _trace: Optional[Dict[str, List[torch.Tensor]]] = None,
    ) -> AutoregressiveOutput:
        """Autoregressive stage: frame hidden states (1, frames, 8 * hidden) on the device, codes (frames, 8) on the CPU.

        `min_frames` overrides `settings.min_frames` (the end token is masked on steps 0..m
        inclusive; 0 masks nothing). Test hooks (private, for cross-runtime tests):
        `_forced_codes` (steps x 8 ints: [semantic code or -1 for the end token, c1..c7])
        replaces every draw and consumes no randomness; `_trace` (a dict) receives per step
        `semantic_logits` (2, 16385) and `depth_logits` (7, 2, 1024), float32 on the CPU.
        """

        lm: GlobalLanguageModel = self._modules["language_model"]  # type: ignore[assignment]
        depth: DepthDecoder = self._modules["rvq_depth_decoder"]  # type: ignore[assignment]
        device = self.device
        started = time.perf_counter()
        hidden = lm.config.hidden_size
        codebooks = depth.config.num_codebooks
        max_frames = settings.max_frames
        min_frames = settings.min_frames if min_frames is None else int(min_frames)
        forced = None if _forced_codes is None else [[int(v) for v in row] for row in _forced_codes]
        if _trace is not None:
            _trace.setdefault("semantic_logits", [])
            _trace.setdefault("depth_logits", [])
        vocab = lm.config.vocab_size

        ids = torch.tensor([prompt.conditional, prompt.unconditional], dtype=torch.long).to(device)
        capacity = len(prompt) + max_frames + 1
        cache = lm.new_cache(2, capacity)
        lm.ensure_rope(capacity)
        embeds = lm.embed_ids(ids, check=True)
        last = None
        for start in range(0, embeds.shape[1], self.prefill_chunk):
            last = lm(embeds[:, start : start + self.prefill_chunk], cache)
        del embeds
        assert last is not None
        prefill_seconds = time.perf_counter() - started

        frame_hiddens = torch.empty(1, max_frames, codebooks * hidden, dtype=last.dtype, device=device)
        codes = torch.empty(max_frames, codebooks, dtype=torch.long)
        full = torch.zeros(1, vocab, dtype=torch.float32)
        semantic_slice = slice(AUDIO_CODE_OFFSET, AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE)
        depth_scale = settings.resolved_depth_guidance_scale
        depth_top_k = settings.resolved_depth_top_k
        depth_temperature = settings.resolved_depth_temperature
        norm = codebooks ** -0.5
        residual_rows = torch.arange(codebooks - 1, device=device) * depth.config.audio_vocab_size
        staging = _IndexStaging(device, codebooks)
        end_probabilities: List[float] = []  # one per emitted frame, see `end_token_probability`
        emitted = 0
        ended = False
        for frame_index in range(max_frames + 1):
            logits = lm.logits(last).float().cpu()
            if self.check_finite and not bool(torch.isfinite(logits).all()):
                raise NumericalError(
                    "ar/language_model", device=str(device), dtype=_dtype_name(self.dtypes["language_model"]), detail=f"step {frame_index}"
                )
            end_allowed = min_frames == 0 or frame_index > min_frames
            sampling = dict(
                guidance_scale=settings.ar_guidance_scale,
                guidance_top_k=settings.ar_guidance_top_k,
                top_k=settings.ar_top_k,
                temperature=settings.ar_temperature,
            )
            probs = guided_semantic_distribution(logits, end_allowed=end_allowed, **sampling)
            # What the sampler would give the end token if it were not masked (no randomness used).
            if end_allowed:
                step_end_probability = float(probs[0, _END_COLUMN])
            elif _RECORD_END_SIGNAL:
                step_end_probability = float(guided_semantic_distribution(logits, end_allowed=True, **sampling)[0, _END_COLUMN])
            else:
                step_end_probability = float("nan")
            full[0, semantic_slice] = probs[0, :SEMANTIC_VOCAB_SIZE]
            full[0, AUDIO_END_TOKEN_ID] = probs[0, _END_COLUMN]
            if _trace is not None:
                _trace["semantic_logits"].append(logits.clone())
            if forced is not None:
                row = forced[frame_index]
                token = AUDIO_END_TOKEN_ID if row[0] < 0 else AUDIO_CODE_OFFSET + row[0]
            else:
                token = int(torch.multinomial(full, 1, generator=generator))
            if token == AUDIO_END_TOKEN_ID:
                ended = True
                break
            semantic = token - AUDIO_CODE_OFFSET
            if not 0 <= semantic < SEMANTIC_VOCAB_SIZE:  # pragma: no cover - probabilities are zero elsewhere
                raise NumericalError("ar/sampling", device=str(device), detail=f"sampled id {token} is neither a semantic code nor the end token")
            frame_codes, depth_hidden = self._depth_frame(
                lm, depth, last, semantic, generator, depth_scale, depth_top_k, depth_temperature, staging,
                forced_residual=None if forced is None else forced[frame_index][1:],
                trace=_trace,
            )
            if frame_index > 0:
                frame_hiddens[0, emitted, :hidden] = last[0]
                frame_hiddens[0, emitted, hidden:] = depth_hidden
                codes[emitted] = torch.tensor(frame_codes)
                end_probabilities.append(step_end_probability)  # step s emits frame s - 1
                emitted += 1
                if progress is not None:
                    progress("ar", emitted, max_frames)
                if emitted >= max_frames:
                    break
            staging.frame[0] = staging.frame[1] = torch.tensor(frame_codes)
            code_tensor = staging.send(staging.frame)
            feedback = lm.embed_ids(code_tensor[:, :1] + AUDIO_CODE_OFFSET)
            residual = depth.audio_embeddings[code_tensor[:, 1:] + residual_rows].sum(dim=1, keepdim=True)
            feedback = (feedback + residual.to(feedback.dtype)) * norm
            last = lm(feedback, cache)
            if watch is not None and frame_index % 250 == 0:
                watch.sample()
        if emitted == 0:
            raise NoAudioGeneratedError("MiniMax Music 3 generated zero audio frames: the end token was sampled at step 0 or 1.")
        frame_hiddens = frame_hiddens[:, :emitted]
        self._require_finite(frame_hiddens, "ar/hidden_states", "language_model")
        if watch is not None:
            watch.sample()
        depth.release_cache()
        seconds = time.perf_counter() - started
        return AutoregressiveOutput(
            frame_hiddens=frame_hiddens,
            codes=codes[:emitted].clone(),
            ended_by_end_token=ended,
            prompt_tokens=len(prompt),
            seconds=seconds,
            details={
                "prefill_seconds": round(prefill_seconds, 3),
                **end_signal(end_probabilities),
                "kv_cache_gb": round(cache.nbytes / 1e9, 3),
            },
        )

    def _depth_frame(
        self,
        lm: GlobalLanguageModel,
        depth: DepthDecoder,
        last: torch.Tensor,
        semantic: int,
        generator: torch.Generator,
        guidance_scale: float,
        top_k: int,
        temperature: float,
        staging: _IndexStaging,
        forced_residual: Optional[List[int]] = None,
        trace: Optional[Dict[str, List[torch.Tensor]]] = None,
    ) -> Tuple[List[int], torch.Tensor]:
        device = self.device
        residual = depth.config.num_codebooks - 1
        depth.begin_frame(2)
        staging.semantic[0] = semantic + AUDIO_CODE_OFFSET
        semantic_embed = lm.embed_ids(staging.send(staging.semantic)).expand(2, -1)
        hidden = depth.step(depth.project(torch.stack((last, semantic_embed), dim=1)))
        codes = [semantic]
        hiddens = []
        step_logits: List[torch.Tensor] = []
        for index in range(residual):
            hiddens.append(hidden[0])
            logits = depth.head_logits(hidden, index).float().cpu()
            if self.check_finite and not bool(torch.isfinite(logits).all()):
                raise NumericalError(
                    "ar/depth_decoder", device=str(device), dtype=_dtype_name(self.dtypes["rvq_depth_decoder"]), detail=f"codebook {index + 1}"
                )
            probs = guided_depth_distribution(logits, guidance_scale=guidance_scale, top_k=top_k, temperature=temperature)
            if trace is not None:
                step_logits.append(logits)
            code = int(forced_residual[index]) if forced_residual is not None else int(torch.multinomial(probs, 1, generator=generator))
            codes.append(code)
            if index < residual - 1:
                staging.pair.fill_(code)
                embed = depth.embed_residual(staging.send(staging.pair), index)
                hidden = depth.step(depth.project(embed).unsqueeze(1))
        if trace is not None:
            trace["depth_logits"].append(torch.stack(step_logits))
        return codes, torch.cat(hiddens, dim=-1)

    # --- flow-matching stage --------------------------------------------------------------

    def flow(
        self,
        frame_hiddens: torch.Tensor,
        settings: MiniMaxMusic3Settings,
        generator: torch.Generator,
        *,
        progress: Optional[ProgressCallback] = None,
        watch: Optional[_MemoryWatch] = None,
        _noise: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[List[torch.Tensor], float, Dict[str, Any]]:
        """Flow-matching stage: per-window float32 latents (1, C, L) on the device.

        The base seed is `generator.initial_seed()`; the generator itself is not consumed:
        window k draws its noise from a generator seeded with `flow_window_seed(seed, k)`.
        Test hook: `_noise` (one float32 tensor (1, C, L) per window) replaces the drawn
        initial noise.
        """

        encoder: ConditionEncoder = self._modules["condition_encoder"]  # type: ignore[assignment]
        dit: FlowTransformer = self._modules["transformer"]  # type: ignore[assignment]
        device = self.device
        dtype = self.dtypes["transformer"]
        started = time.perf_counter()
        frames = frame_hiddens.shape[1]
        windows = plan_windows(frames)
        steps = int(settings.fm_steps)
        scale = float(settings.fm_guidance_scale)
        guided = scale != 1.0
        times, sigmas = flow_schedule(steps)
        times = times.to(device)
        deltas = (sigmas[1:] - sigmas[:-1]).to(device)
        channels = dit.config.in_channels
        base_seed = int(generator.initial_seed())
        latents_out: List[torch.Tensor] = []
        previous_latent: Optional[torch.Tensor] = None
        previous_condition: Optional[torch.Tensor] = None
        done = 0
        total_steps = steps * len(windows)
        for window in windows:
            condition = encoder(frame_hiddens[:, window.frame_start : window.frame_end]).to(dtype)
            self._require_finite(condition, "flow/condition_encoder", "condition_encoder", f"window {window.index}")
            length = condition.shape[1]
            if length != window.latent_length:  # pragma: no cover - guarded by _check_configs
                raise RuntimeError(f"window {window.index}: condition length {length} != planned {window.latent_length}")
            overlap = 0
            if previous_latent is not None:
                overlap = min(previous_latent.shape[-1], length)
                condition[:, :overlap] = previous_condition[:, :overlap]
            # Latents, noise, t and dt stay float32 (the transformer casts its inputs); the
            # reference keeps them in the compute dtype, where bf16(1/30) makes 30 steps sum to 1.0034.
            if _noise is not None:
                latents = _noise[window.index].to(device=device, dtype=torch.float32).clone()
            else:
                window_generator = torch.Generator(device="cpu").manual_seed(flow_window_seed(base_seed, window.index))
                latents = torch.randn((1, channels, length), generator=window_generator, dtype=torch.float32).to(device)
            noise_prompt = latents[..., :overlap].clone() if overlap else None
            if guided and self.batch_guidance:
                pair_condition = torch.cat((condition, torch.zeros_like(condition)), dim=0)
            elif guided:
                zero_condition = torch.zeros_like(condition)
            for i in range(steps):
                t = times[i]
                if overlap:
                    latents[..., :overlap] = (1.0 - (1.0 - 1e-6) * t) * noise_prompt + t * previous_latent[..., :overlap]
                if not guided:
                    velocity = dit(latents, t.expand(1), condition).float()
                elif self.batch_guidance:
                    pair = dit(latents.expand(2, -1, -1), t.expand(2), pair_condition).float()
                    v_cond, v_uncond = pair[0:1], pair[1:2]
                    velocity = v_uncond + scale * (v_cond - v_uncond)
                else:
                    v_cond = dit(latents, t.expand(1), condition).float()
                    v_uncond = dit(latents, t.expand(1), zero_condition).float()
                    velocity = v_uncond + scale * (v_cond - v_uncond)
                latents = latents + deltas[i] * velocity
                done += 1
                if progress is not None:
                    progress("flow", done, total_steps)
                if watch is not None and i == 0:
                    watch.sample()
            if overlap:
                latents[..., :overlap] = previous_latent[..., :overlap]
            self._require_finite(latents, "flow/transformer", "transformer", f"window {window.index}")
            a, b = carry_span(length)
            previous_latent = latents[..., a:b]
            previous_condition = condition[:, a:b]
            latents_out.append(latents)
        if device.type != "cpu":
            _synchronize(device)
        seconds = time.perf_counter() - started
        return latents_out, seconds, {"windows": len(windows), "fm_steps": steps, "flow_batch_guidance": self.batch_guidance and guided}

    def vocode(
        self,
        latents: List[torch.Tensor],
        windows: List[contract.Window],
        *,
        progress: Optional[ProgressCallback] = None,
        watch: Optional[_MemoryWatch] = None,
    ) -> Tuple[np.ndarray, float]:
        vocoder: Vocoder = self._modules["vocoder"]  # type: ignore[assignment]
        started = time.perf_counter()
        if len(windows) != len(latents):
            raise ValueError(f"{len(latents)} latent windows for a {len(windows)}-window plan")
        pieces: List[np.ndarray] = []
        for index, (window_latents, window) in enumerate(zip(latents, windows)):
            wave = vocoder(window_latents)
            self._require_finite(wave, "vocoder", "vocoder", f"window {index}")
            stop = wave.shape[-1] - window.crop_right_samples
            wave = wave[0, :, window.crop_left_samples : stop].float().clamp(-1.0, 1.0)
            pieces.append(wave.cpu().numpy())
            if progress is not None:
                progress("vocoder", index + 1, len(latents))
            if watch is not None:
                watch.sample()
        audio = np.ascontiguousarray(np.concatenate(pieces, axis=-1), dtype=np.float32)
        if self.check_finite and (audio.size == 0 or float(np.abs(audio).max()) < 1e-6):
            raise NumericalError("vocoder", device=str(self.device), dtype=_dtype_name(self.dtypes["vocoder"]), detail="flat (silent) waveform")
        return audio, time.perf_counter() - started



__all__ = [
    "COMPONENTS",
    "end_signal",
    "flow_window_seed",
    "resolve_dtype_plan",
    "resolve_memory_mode",
    "TorchMiniMaxMusic3Runtime",
    "build_component",
    "flow_schedule",
    "guided_depth_distribution",
    "guided_semantic_distribution",
    "resolve_device",
    "resolve_dtypes",
]

