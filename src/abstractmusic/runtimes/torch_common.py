"""PyTorch building blocks shared by the AbstractMusic-owned runtimes.

Imports `torch` only (plus the standard library); `safetensors` is imported where a
checkpoint is opened. Nothing here knows a model: the pieces are the transformer
primitives the published music checkpoints are built from (RMSNorm, rotary positions,
grouped-query attention, SwiGLU, snake activations, weight-norm folding) and the loading
helpers that stream safetensors tensors into parameters created on the `meta` device.

Every function states its numerics: statistics in float32, results in the input dtype,
so that two runtimes given the same weights compute the same values up to the last bits.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

# A parameter plan maps each parameter name of a network to a function that builds its
# tensor from a checkpoint reader.
ParameterPlan = Dict[str, Callable[["CheckpointReader"], torch.Tensor]]

DTYPE_NAMES: Dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def parse_dtype(value: Any) -> Optional[torch.dtype]:
    """A torch dtype from its name; None for "auto" or None."""

    if value is None:
        return None
    if isinstance(value, torch.dtype):
        if value not in DTYPE_NAMES.values():
            raise ValueError(f"Unsupported dtype {value}; use float32, bfloat16 or float16.")
        return value
    text = str(value).strip().lower().replace("torch.", "")
    if text == "auto":
        return None
    if text not in DTYPE_NAMES:
        raise ValueError(f"Unknown dtype {value!r}; use auto, float32, bfloat16 or float16.")
    return DTYPE_NAMES[text]


def resolve_device(device: str = "auto") -> torch.device:
    """`auto` -> CUDA, then MPS, then CPU; a named device must exist."""

    name = str(device or "auto").strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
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


def device_supports(device: torch.device, dtype: torch.dtype) -> bool:
    """Can `device` hold and multiply `dtype` tensors? The probe converts a CPU tensor, so an
    unsupported dtype raises a catchable error instead of aborting the process."""

    if dtype == torch.float32 or device.type == "cpu":
        return True
    try:
        a = torch.ones(8, 8).to(device=device, dtype=dtype)
        return bool(torch.isfinite((a @ a).float()).all().item())
    except Exception:
        return False


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        try:
            torch.mps.synchronize()
        except Exception:  # pragma: no cover - older torch without the helper
            pass


def empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        try:
            torch.mps.empty_cache()
        except Exception:  # pragma: no cover
            pass


# --- primitives -------------------------------------------------------------------------


def meta_parameter(*shape: int) -> nn.Parameter:
    """A parameter without storage; `assign_parameters` replaces it at load time."""

    return nn.Parameter(torch.empty(*shape, device="meta"), requires_grad=False)


def rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    """RMSNorm over the last axis: statistics in float32, result rounded to the input
    dtype, then scaled by `weight` (the Llama/Qwen order)."""

    x32 = x.float()
    normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    out = normed.to(x.dtype)
    if weight is None:
        return out
    return out * weight.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`x` is (batch, heads, positions, head_dim); `cos`/`sin` are (positions, head_dim)
    or broadcastable to `x`. Computed in float32, returned in `x`'s dtype."""

    x32 = x.float()
    while cos.dim() < x32.dim():
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    return (x32 * cos.float() + rotate_half(x32) * sin.float()).to(x.dtype)


def apply_rotary_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary embedding in the interleaved layout (pairs (x[2i], x[2i+1]) rotate together;
    the Meta Llama / torchtune convention). `x` is (batch, heads, positions, head_dim);
    `cos`/`sin` are (positions, head_dim // 2). Computed in float32."""

    x32 = x.float()
    pairs = x32.reshape(*x32.shape[:-1], -1, 2)
    c = cos.float().reshape(1, 1, cos.shape[0], -1)
    s = sin.float().reshape(1, 1, sin.shape[0], -1)
    real = pairs[..., 0] * c - pairs[..., 1] * s
    imag = pairs[..., 1] * c + pairs[..., 0] * s
    return torch.stack((real, imag), dim=-1).flatten(-2).to(x.dtype)


def rotary_inverse_frequencies(dim: int, theta: float) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))


def llama3_scaled_inverse_frequencies(
    dim: int,
    theta: float,
    *,
    scale_factor: float = 8.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    old_context_len: int = 8192,
) -> torch.Tensor:
    """The Llama 3 rotary frequency rescaling (wavelengths above the old context are
    divided by `scale_factor`, with a smooth ramp between the two factors)."""

    freqs = rotary_inverse_frequencies(dim, theta)
    low_wavelen = old_context_len / low_freq_factor
    high_wavelen = old_context_len / high_freq_factor
    wavelen = 2 * math.pi / freqs
    scaled = torch.where(wavelen > low_wavelen, freqs / scale_factor, freqs)
    smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) * scaled / scale_factor + smooth * scaled
    medium = (wavelen >= high_wavelen) & (wavelen <= low_wavelen)
    return torch.where(medium, smoothed, scaled)


def rotary_tables(
    positions: torch.Tensor, inv_freq: torch.Tensor, *, interleaved: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) of shape (len(positions), dim) for the given positions (float32)."""

    angles = positions.float()[:, None] * inv_freq.to(positions.device)[None, :]
    if interleaved:
        angles = torch.repeat_interleave(angles, 2, dim=-1)
    else:
        angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def repeat_kv(x: torch.Tensor, repeats: int) -> torch.Tensor:
    """(batch, kv_heads, positions, dim) -> (batch, kv_heads * repeats, positions, dim)."""

    if repeats == 1:
        return x
    batch, heads, positions, dim = x.shape
    return x[:, :, None, :, :].expand(batch, heads, repeats, positions, dim).reshape(batch, heads * repeats, positions, dim)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Scaled dot-product attention on (batch, heads, positions, dim) tensors. `k`/`v` may
    have fewer heads (grouped-query attention); they are repeated to match `q`. `mask` is
    a boolean tensor (True = attend) or an additive float tensor broadcastable to
    (batch, heads, q_positions, k_positions)."""

    repeats = q.shape[1] // k.shape[1]
    k = repeat_kv(k, repeats)
    v = repeat_kv(v, repeats)
    if mask is None and is_causal and q.device.type == "mps":
        # torch's MPS kernel for `is_causal=True` is wrong in bfloat16 (relative error ~0.5 against
        # the CPU, torch 2.12); an explicit boolean mask takes the correct path. Same semantics:
        # query i attends keys j <= i (top-left aligned when the lengths differ).
        mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool, device=q.device).tril()
    if mask is not None and mask.dtype == torch.bool and mask.dim() == 2:
        mask = mask[None, None, :, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal and mask is None, scale=scale)


def causal_mask(size: int, device: torch.device) -> torch.Tensor:
    return torch.ones(size, size, dtype=torch.bool, device=device).tril()


def sliding_window_mask(size: int, window: int, device: torch.device) -> torch.Tensor:
    """Bidirectional band mask: position i attends j when |i - j| < window."""

    idx = torch.arange(size, device=device)
    return (idx[:, None] - idx[None, :]).abs() < window


def silu_gated_mlp(x: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor) -> torch.Tensor:
    """SwiGLU: down(silu(gate(x)) * up(x)), weights as (out, in) matrices."""

    return F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)


def snake(x: torch.Tensor, alpha: torch.Tensor, beta: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Snake activation x + (1 / (beta + 1e-9)) * sin(alpha * x)^2 (beta = alpha when absent),
    on (batch, channels, time) tensors; computed in float32."""

    x32 = x.float()
    a = alpha.float().reshape(1, -1, 1)
    b = a if beta is None else beta.float().reshape(1, -1, 1)
    return (x32 + (1.0 / (b + 1e-9)) * torch.sin(a * x32).pow(2)).to(x.dtype)


def fold_weight_norm(g: torch.Tensor, v: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """weight = g * v / ||v|| with the norm taken over every axis except `dim`."""

    v32 = v.float()
    dims = [d for d in range(v32.dim()) if d != dim]
    norm = v32.pow(2).sum(dim=dims, keepdim=True).sqrt()
    # Returned in float32: a bfloat16 checkpoint folded and rounded back to bfloat16 would lose
    # the precision the reference keeps (it folds after upcasting). Callers cast afterwards.
    return g.float() * v32 / norm


def timestep_embedding(t: torch.Tensor, dim: int, *, max_period: float = 10000.0, flip_sin_to_cos: bool = True, scale: float = 1.0) -> torch.Tensor:
    """Sinusoidal timestep features (batch, dim) in float32; `flip_sin_to_cos` puts the
    cosine half first (the Diffusers convention)."""

    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    args = t.float()[:, None] * scale * exponent.exp()[None, :]
    emb = torch.cat((args.sin(), args.cos()), dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat((emb[:, half:], emb[:, :half]), dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


# --- KV cache -----------------------------------------------------------------------------


class KVCache:
    """Preallocated key/value storage for one attention layer stack."""

    def __init__(self, layers: int, batch: int, kv_heads: int, capacity: int, head_dim: int, *, device: torch.device, dtype: torch.dtype) -> None:
        shape = (layers, batch, kv_heads, capacity, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0
        self.capacity = capacity

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Store this layer's new keys/values at the current position; return the full
        prefix (batch, kv_heads, length + new, head_dim). The caller advances `length`
        once per step with `advance`."""

        new = k.shape[2]
        end = self.length + new
        if end > self.capacity:
            raise RuntimeError(f"KV cache capacity {self.capacity} exceeded ({end})")
        self.k[layer, :, :, self.length : end] = k
        self.v[layer, :, :, self.length : end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, new: int) -> None:
        self.length += new

    def reset(self) -> None:
        self.length = 0

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


# --- loading ------------------------------------------------------------------------------


class CheckpointReader:
    """Interface the parameter plans read from."""

    def get(self, key: str) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def rows(self, key: str, start: int, stop: int) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def has(self, key: str) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def keys(self) -> List[str]:  # pragma: no cover - interface
        raise NotImplementedError


class SafetensorsReader(CheckpointReader):
    """Reads checkpoint tensors on the CPU, one at a time, from (sharded) safetensors."""

    def __init__(self, files: Sequence[Union[str, Path]]) -> None:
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

    def has(self, key: str) -> bool:
        return key in self._where

    def keys(self) -> List[str]:
        return sorted(self._where)

    def close(self) -> None:
        self._handles = []
        self._where = {}


class MappingReader(CheckpointReader):
    """Reads checkpoint tensors from an in-memory mapping (a state dict already loaded)."""

    def __init__(self, tensors: Dict[str, torch.Tensor]) -> None:
        self._tensors = dict(tensors)

    def get(self, key: str) -> torch.Tensor:
        try:
            return self._tensors[key]
        except KeyError:
            raise KeyError(f"checkpoint tensor {key!r} not found") from None

    def rows(self, key: str, start: int, stop: int) -> torch.Tensor:
        return self.get(key)[start:stop]

    def has(self, key: str) -> bool:
        return key in self._tensors

    def keys(self) -> List[str]:
        return sorted(self._tensors)

    def close(self) -> None:
        self._tensors = {}


def safetensors_files(folder: Path, *, stem: str = "model") -> List[Path]:
    """The weight files of a component folder: the shards named by `<stem>.safetensors.index.json`,
    else the single `<stem>.safetensors`. Raises FileNotFoundError when neither exists."""

    import json

    index = folder / f"{stem}.safetensors.index.json"
    if index.is_file():
        with open(index, "r", encoding="utf-8") as fh:
            weight_map = json.load(fh).get("weight_map") or {}
        shards = sorted({str(v) for v in weight_map.values()})
        files = [folder / shard for shard in shards]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"missing weight shards: {', '.join(missing)}")
        return files
    single = folder / f"{stem}.safetensors"
    if single.is_file():
        return [single]
    raise FileNotFoundError(f"no {stem}.safetensors or {stem}.safetensors.index.json in {folder}")


def assign_parameters(module: nn.Module, tensors: Dict[str, torch.Tensor]) -> None:
    """Replace the module's meta parameters with `tensors` (exact name match, no copies)."""

    expected = {name for name, _ in module.named_parameters()}
    missing = sorted(expected - set(tensors))
    unexpected = sorted(set(tensors) - expected)
    if missing or unexpected:
        raise KeyError(f"parameter mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    for name, tensor in tensors.items():
        owner: Any = module
        *path, leaf = name.split(".")
        for part in path:
            owner = getattr(owner, part)
        current = getattr(owner, leaf)
        if tuple(current.shape) != tuple(tensor.shape):
            raise ValueError(f"{name}: checkpoint shape {tuple(tensor.shape)} != expected {tuple(current.shape)}")
        owner._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)


def materialize(
    module: nn.Module,
    plan: ParameterPlan,
    reader: CheckpointReader,
    *,
    device: torch.device,
    dtype: torch.dtype,
    float32_parameters: Sequence[str] = (),
) -> nn.Module:
    """Build every parameter of `module` from `plan`, cast to `dtype` (or float32 for the
    names in `float32_parameters`), move it to `device`, and assign it."""

    keep = set(float32_parameters)
    tensors: Dict[str, torch.Tensor] = {}
    for name, build in plan.items():
        tensor = build(reader)
        target = torch.float32 if name in keep else dtype
        tensors[name] = tensor.to(dtype=target).contiguous().to(device)
        del tensor
    assign_parameters(module, tensors)
    # Non-persistent buffers (rotary tables) were created on the CPU with the module.
    for owner in module.modules():
        for name, buffer in list(owner._buffers.items()):
            if buffer is not None and buffer.device != device:
                owner._buffers[name] = buffer.to(device)
    return module.eval()


def module_nbytes(module: Optional[nn.Module]) -> int:
    if module is None:
        return 0
    return sum(p.numel() * p.element_size() for p in module.parameters() if p.device.type != "meta")


def check_finite(name: str, *tensors: torch.Tensor) -> None:
    """Raise FloatingPointError when any tensor holds a non-finite value."""

    for tensor in tensors:
        if not bool(torch.isfinite(tensor).all().item()):
            raise FloatingPointError(f"non-finite values in {name}")


__all__ = [
    "CheckpointReader",
    "DTYPE_NAMES",
    "KVCache",
    "MappingReader",
    "ParameterPlan",
    "SafetensorsReader",
    "apply_rotary",
    "apply_rotary_interleaved",
    "assign_parameters",
    "attention",
    "causal_mask",
    "check_finite",
    "device_supports",
    "dtype_name",
    "empty_cache",
    "fold_weight_norm",
    "llama3_scaled_inverse_frequencies",
    "materialize",
    "meta_parameter",
    "module_nbytes",
    "parse_dtype",
    "repeat_kv",
    "resolve_device",
    "rms_norm",
    "rotary_inverse_frequencies",
    "rotary_tables",
    "safetensors_files",
    "silu_gated_mlp",
    "sliding_window_mask",
    "snake",
    "synchronize",
    "timestep_embedding",
]
