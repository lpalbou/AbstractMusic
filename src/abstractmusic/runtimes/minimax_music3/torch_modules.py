"""PyTorch networks for the MiniMax Music 3 weights (AbstractMusic-owned).

Written against the published checkpoint layout; imports `torch` (>= 2.0 suffices for this
module) and this package's `contract`. Parameter
tensors are created on the `meta` device and replaced by `torch_runtime` with tensors
streamed from safetensors in the target dtype and device, so a component is never held
twice. Checkpoint-to-parameter mapping lives next to each network (`*_parameter_plan`).

Networks:

* `GlobalLanguageModel`: Qwen3 decoder (pre-norm RMSNorm, grouped-query attention with
  per-head q/k RMSNorm and RoPE, SwiGLU MLP) with a preallocated KV cache. Only the
  vocabulary rows the sampler can emit are kept in the output head.
* `DepthDecoder`: 4-layer causal transformer over the 8 codebooks of one frame, with a
  per-frame incremental cache.
* `ConditionEncoder`: mixes the 8 per-frame hidden states and maps them to the latent
  timeline.
* `FlowTransformer`: the flow-matching DiT (time token prepended, partial rotary, gated
  feed-forward, 1x1 residual convs on both ends).
* `Vocoder`: DAC-style decoder; weight-norm parametrizations are folded into plain
  convolution weights when loaded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .contract import nearest_source_indices

# A parameter plan maps each parameter name of a network to a function that builds its
# tensor from a checkpoint reader: `reader(key)` -> tensor, `reader.rows(key, start, stop)`
# -> rows [start, stop) of a 2-D tensor (without reading the rest of it).
ParameterPlan = Dict[str, Callable[["CheckpointReader"], torch.Tensor]]


class CheckpointReader:
    """Interface the parameter plans read from (implemented by the runtime's loader)."""

    def get(self, key: str) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def rows(self, key: str, start: int, stop: int) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError


def _meta(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, device="meta"), requires_grad=False)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last axis: statistics and normalization in float32, rounded to the
    input dtype, then scaled by `weight` (the order the checkpoint was trained with).

    Plain tensor ops (torch >= 2.0). Bit-identical to `weight * F.rms_norm(x, ..., None, eps)`
    where that exists (torch >= 2.4).
    """

    wide = x.float()
    inverse_rms = torch.rsqrt(wide.square().mean(dim=-1, keepdim=True) + eps)
    return weight * (wide * inverse_rms).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, signed_sin: torch.Tensor) -> torch.Tensor:
    """`x * cos + rotate_half(x) * sin` with the sign folded into `signed_sin` (bit-identical, one kernel fewer)."""

    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((second, first), dim=-1) * signed_sin


def _signed_sin(sin: torch.Tensor) -> torch.Tensor:
    first, second = sin.chunk(2, dim=-1)
    return torch.cat((-first, second), dim=-1)


def rotary_tables(dim: int, positions: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) of the rotary angles, float32, shape (positions, dim), on the CPU.

    Pair i of a head (dimensions i and i + dim/2) turns by position * theta^(-2i/dim);
    both halves of the table carry the same angles. Positions are computed for any
    length (a request can reach 14000, beyond the config's max_position_embeddings).
    """

    pair = torch.arange(dim // 2, dtype=torch.float32)
    wavelength = torch.pow(torch.tensor(float(theta), dtype=torch.float32), (2.0 * pair) / dim)
    position = torch.arange(positions, dtype=torch.float32)
    angle = position[:, None] * wavelength.reciprocal()[None, :]
    angle = angle.repeat(1, 2)
    return torch.cos(angle), torch.sin(angle)


# --- global language model (Qwen3) ------------------------------------------------------


@dataclass(frozen=True)
class LanguageModelConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    rope_theta: float
    rms_eps: float
    vocab_size: int

    @classmethod
    def from_json(cls, cfg: Dict) -> "LanguageModelConfig":
        rope = cfg.get("rope_parameters") or {}
        theta = rope.get("rope_theta", cfg.get("rope_theta", 1_000_000))
        heads = int(cfg["num_attention_heads"])
        return cls(
            hidden_size=int(cfg["hidden_size"]),
            num_layers=int(cfg["num_hidden_layers"]),
            num_heads=heads,
            num_kv_heads=int(cfg.get("num_key_value_heads", heads)),
            head_dim=int(cfg.get("head_dim") or int(cfg["hidden_size"]) // heads),
            intermediate_size=int(cfg["intermediate_size"]),
            rope_theta=float(theta),
            rms_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            vocab_size=int(cfg["vocab_size"]),
        )


class KVCache:
    """Preallocated key/value storage for all layers; filled in place, never regrown."""

    def __init__(
        self,
        num_layers: int,
        batch: int,
        kv_heads: int,
        capacity: int,
        head_dim: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        shape = (num_layers, batch, kv_heads, capacity, head_dim)
        self.keys = torch.empty(shape, dtype=dtype, device=device)
        self.values = torch.empty(shape, dtype=dtype, device=device)
        self.capacity = int(capacity)
        self.length = 0

    @property
    def nbytes(self) -> int:
        return 2 * self.keys.numel() * self.keys.element_size()


def _grouped_attention(
    q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, start: int
) -> torch.Tensor:
    """Grouped-query attention without repeating keys/values.

    q: (B, H, T, D) for positions [start, start + T); keys/values: (B, KV, start + T, D).
    The H query heads are folded into KV groups of H // KV "query rows" each, so one
    attention call reads every cached key once.
    """

    batch, heads, steps, dim = q.shape
    kv_heads = keys.shape[1]
    group = heads // kv_heads
    q = q.reshape(batch, kv_heads, group * steps, dim)
    mask = None
    if steps > 1:
        total = keys.shape[2]
        query_pos = torch.arange(start, start + steps, device=q.device)
        key_pos = torch.arange(total, device=q.device)
        mask = (key_pos[None, :] <= query_pos[:, None]).repeat(group, 1)
    out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
    return out.reshape(batch, heads, steps, dim)


def _linear(x: torch.Tensor, weight: torch.Tensor, upcast: bool) -> torch.Tensor:
    if upcast:
        return F.linear(x.float(), weight.float()).to(x.dtype)
    return F.linear(x, weight)


class GlobalLanguageModel(nn.Module):
    """Qwen3 decoder; returns the final-normed hidden state of the last position.

    On the CPU with half-precision weights, multi-token passes (the prompt prefill) run their
    projections in float32 on upcast weights: CPU half-precision matrix-matrix kernels are
    ~10x slower than float32 ones, while single-token decoding is faster in half precision.
    """

    def __init__(self, config: LanguageModelConfig, *, embed_rows: int, head_rows: int) -> None:
        super().__init__()
        c = config
        self.config = c
        qkv_out = (c.num_heads + 2 * c.num_kv_heads) * c.head_dim
        self.embed = _meta(embed_rows, c.hidden_size)
        self.layers = nn.ModuleList()
        for _ in range(c.num_layers):
            layer = nn.Module()
            layer.attn_norm = _meta(c.hidden_size)
            layer.qkv = _meta(qkv_out, c.hidden_size)
            layer.qk_norm = _meta(c.num_heads + c.num_kv_heads, c.head_dim)
            layer.o = _meta(c.hidden_size, c.num_heads * c.head_dim)
            layer.mlp_norm = _meta(c.hidden_size)
            layer.gate_up = _meta(2 * c.intermediate_size, c.hidden_size)
            layer.down = _meta(c.hidden_size, c.intermediate_size)
            self.layers.append(layer)
        self.norm = _meta(c.hidden_size)
        self.head = _meta(head_rows, c.hidden_size)
        self._rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    @staticmethod
    def parameter_plan(config: LanguageModelConfig, *, embed_rows: int, head_row_ranges: Sequence[Tuple[int, int]]) -> ParameterPlan:
        plan: ParameterPlan = {
            "embed": lambda r: r.rows("model.embed_tokens.weight", 0, embed_rows),
            "norm": lambda r: r.get("model.norm.weight"),
            "head": lambda r: torch.cat([r.rows("lm_head.weight", a, b) for a, b in head_row_ranges], dim=0),
        }
        for i in range(config.num_layers):
            p = f"model.layers.{i}."
            plan.update(
                {
                    f"layers.{i}.attn_norm": lambda r, p=p: r.get(p + "input_layernorm.weight"),
                    f"layers.{i}.qkv": lambda r, p=p: torch.cat(
                        [r.get(p + f"self_attn.{n}_proj.weight") for n in ("q", "k", "v")], dim=0
                    ),
                    # q and k RMSNorm weights, one row per head, so both norms are one kernel.
                    f"layers.{i}.qk_norm": lambda r, p=p, c=config: torch.cat(
                        [
                            r.get(p + "self_attn.q_norm.weight").expand(c.num_heads, -1),
                            r.get(p + "self_attn.k_norm.weight").expand(c.num_kv_heads, -1),
                        ],
                        dim=0,
                    ),
                    f"layers.{i}.o": lambda r, p=p: r.get(p + "self_attn.o_proj.weight"),
                    f"layers.{i}.mlp_norm": lambda r, p=p: r.get(p + "post_attention_layernorm.weight"),
                    f"layers.{i}.gate_up": lambda r, p=p: torch.cat(
                        [r.get(p + "mlp.gate_proj.weight"), r.get(p + "mlp.up_proj.weight")], dim=0
                    ),
                    f"layers.{i}.down": lambda r, p=p: r.get(p + "mlp.down_proj.weight"),
                }
            )
        return plan

    def new_cache(self, batch: int, capacity: int) -> KVCache:
        c = self.config
        return KVCache(
            c.num_layers, batch, c.num_kv_heads, capacity, c.head_dim, dtype=self.embed.dtype, device=self.embed.device
        )

    def _rope_slice(self, start: int, stop: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._rope is None or self._rope[0].shape[0] < stop or self._rope[0].device != self.embed.device:
            size = max(stop, 1024 if self._rope is None else 2 * self._rope[0].shape[0])
            cos, sin = rotary_tables(self.config.head_dim, size, self.config.rope_theta)
            self._rope = (cos.to(self.embed.device, self.embed.dtype), _signed_sin(sin.to(self.embed.device, self.embed.dtype)))
        cos, sin = self._rope
        return cos[start:stop], sin[start:stop]

    def ensure_rope(self, positions: int) -> None:
        """Build the rotary tables once for the whole generation (no regrowth mid-loop)."""

        self._rope_slice(0, positions)

    def embed_ids(self, ids: torch.Tensor, *, check: bool = False) -> torch.Tensor:
        if check and int(ids.max()) >= self.embed.shape[0]:
            raise ValueError(
                f"token id {int(ids.max())} is outside the {self.embed.shape[0]} embedding rows kept for MiniMax Music 3"
            )
        return F.embedding(ids, self.embed)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.head)

    def forward(self, embeds: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """Run `embeds` (B, T, hidden) at the next cache positions; return normed last hidden (B, hidden)."""

        c = self.config
        batch, steps, _ = embeds.shape
        start = cache.length
        stop = start + steps
        if stop > cache.capacity:
            raise RuntimeError(f"KV cache capacity {cache.capacity} exceeded (needs {stop})")
        cos, sin = self._rope_slice(start, stop)
        q_dim = c.num_heads * c.head_dim
        upcast = steps > 1 and embeds.device.type == "cpu" and self.embed.dtype in (torch.bfloat16, torch.float16)
        h = embeds
        qk_heads = c.num_heads + c.num_kv_heads
        cos, sin = cos[:, None], sin[:, None]  # broadcast over heads in (B, T, heads, D)
        for index, layer in enumerate(self.layers):
            x = rms_norm(h, layer.attn_norm, c.rms_eps)
            qkv = _linear(x, layer.qkv, upcast).view(batch, steps, qk_heads + c.num_kv_heads, c.head_dim)
            # q/k per-head RMSNorm (before RoPE), then RoPE, on q and k together.
            qk = _apply_rotary(rms_norm(qkv[:, :, :qk_heads], layer.qk_norm, c.rms_eps), cos, sin)
            q = qk[:, :, : c.num_heads].transpose(1, 2)
            k = qk[:, :, c.num_heads :].transpose(1, 2)
            v = qkv[:, :, qk_heads:].transpose(1, 2)
            cache.keys[index, :, :, start:stop] = k
            cache.values[index, :, :, start:stop] = v
            attn = _grouped_attention(
                q, cache.keys[index, :, :, :stop], cache.values[index, :, :, :stop], start
            )
            attn = attn.transpose(1, 2).reshape(batch, steps, q_dim)
            h = h + _linear(attn, layer.o, upcast)
            x = rms_norm(h, layer.mlp_norm, c.rms_eps)
            gate, up = _linear(x, layer.gate_up, upcast).chunk(2, dim=-1)
            h = h + _linear(F.silu(gate) * up, layer.down, upcast)
        cache.length = stop
        return rms_norm(h[:, -1], self.norm, c.rms_eps)


# --- residual depth decoder -------------------------------------------------------------


@dataclass(frozen=True)
class DepthDecoderConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    audio_vocab_size: int
    num_codebooks: int
    max_positions: int
    rms_eps: float = 1e-6

    @classmethod
    def from_json(cls, cfg: Dict) -> "DepthDecoderConfig":
        return cls(
            hidden_size=int(cfg["hidden_size"]),
            num_layers=int(cfg["num_layers"]),
            num_heads=int(cfg["num_attention_heads"]),
            intermediate_size=int(cfg["intermediate_size"]),
            audio_vocab_size=int(cfg["audio_vocab_size"]),
            num_codebooks=int(cfg["num_codebooks"]),
            max_positions=int(cfg["max_position_embeddings"]),
        )


class DepthDecoder(nn.Module):
    """Causal transformer over one frame's codebooks with a per-frame incremental cache.

    Sequence of one frame: [proj(global hidden), proj(embed(semantic)), proj(embed(c1)), ...,
    proj(embed(c6))]; the normed hidden state at position k + 1 predicts residual code k + 1.
    """

    def __init__(self, config: DepthDecoderConfig) -> None:
        super().__init__()
        c = config
        self.config = c
        residual = c.num_codebooks - 1
        self.audio_embeddings = _meta(c.audio_vocab_size * residual, c.hidden_size)
        self.projection = _meta(c.hidden_size, c.hidden_size)
        self.positions = _meta(c.max_positions, c.hidden_size)
        self.layers = nn.ModuleList()
        for _ in range(c.num_layers):
            layer = nn.Module()
            layer.attn_norm = _meta(c.hidden_size)
            layer.qkv = _meta(3 * c.hidden_size, c.hidden_size)
            layer.o = _meta(c.hidden_size, c.hidden_size)
            layer.mlp_norm = _meta(c.hidden_size)
            layer.gate_up = _meta(2 * c.intermediate_size, c.hidden_size)
            layer.down = _meta(c.hidden_size, c.intermediate_size)
            self.layers.append(layer)
        self.norm = _meta(c.hidden_size)
        self.heads = _meta(residual, c.audio_vocab_size, c.hidden_size)
        self._keys: Optional[torch.Tensor] = None
        self._values: Optional[torch.Tensor] = None
        self._length = 0

    @staticmethod
    def parameter_plan(config: DepthDecoderConfig) -> ParameterPlan:
        plan: ParameterPlan = {
            "audio_embeddings": lambda r: r.get("audio_embeddings.weight"),
            "projection": lambda r: r.get("projection.weight"),
            "positions": lambda r: r.get("pos_embedding.weight"),
            "norm": lambda r: r.get("norm.weight"),
            "heads": lambda r: torch.stack(
                [r.get(f"audio_heads.{i}.weight") for i in range(config.num_codebooks - 1)], dim=0
            ),
        }
        for i in range(config.num_layers):
            p = f"layers.{i}."
            plan.update(
                {
                    f"layers.{i}.attn_norm": lambda r, p=p: r.get(p + "input_layernorm.weight"),
                    f"layers.{i}.qkv": lambda r, p=p: torch.cat(
                        [r.get(p + f"attn.to_{n}.weight") for n in ("q", "k", "v")], dim=0
                    ),
                    f"layers.{i}.o": lambda r, p=p: r.get(p + "attn.to_out.weight"),
                    f"layers.{i}.mlp_norm": lambda r, p=p: r.get(p + "post_attention_layernorm.weight"),
                    f"layers.{i}.gate_up": lambda r, p=p: torch.cat(
                        [r.get(p + "gate_proj.weight"), r.get(p + "up_proj.weight")], dim=0
                    ),
                    f"layers.{i}.down": lambda r, p=p: r.get(p + "down_proj.weight"),
                }
            )
        return plan

    def begin_frame(self, batch: int) -> None:
        c = self.config
        shape = (c.num_layers, batch, c.num_heads, c.num_codebooks, c.hidden_size // c.num_heads)
        if self._keys is None or tuple(self._keys.shape) != shape or self._keys.device != self.norm.device:
            self._keys = torch.empty(shape, dtype=self.norm.dtype, device=self.norm.device)
            self._values = torch.empty(shape, dtype=self.norm.dtype, device=self.norm.device)
        self._length = 0

    def release_cache(self) -> None:
        self._keys = self._values = None
        self._length = 0

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.projection)

    def embed_residual(self, codes: torch.Tensor, codebook_index: int) -> torch.Tensor:
        """Embedding rows of residual codes; `codebook_index` is 0 for c1 ... 6 for c7."""

        return F.embedding(codes + codebook_index * self.config.audio_vocab_size, self.audio_embeddings)

    def step(self, inputs: torch.Tensor) -> torch.Tensor:
        """Feed projected inputs (B, T, hidden) at the next positions; return normed last hidden (B, hidden)."""

        c = self.config
        batch, steps, hidden = inputs.shape
        start = self._length
        stop = start + steps
        heads = c.num_heads
        dim = hidden // heads
        h = inputs + self.positions[start:stop]
        for index, layer in enumerate(self.layers):
            x = rms_norm(h, layer.attn_norm, c.rms_eps)
            q, k, v = F.linear(x, layer.qkv).view(batch, steps, 3, heads, dim).unbind(2)
            self._keys[index, :, :, start:stop] = k.transpose(1, 2)
            self._values[index, :, :, start:stop] = v.transpose(1, 2)
            keys = self._keys[index, :, :, :stop]
            values = self._values[index, :, :, :stop]
            q = q.transpose(1, 2)
            if steps > 1:
                mask = torch.ones(steps, stop, dtype=torch.bool, device=q.device).tril(diagonal=start)
                attn = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            else:
                attn = F.scaled_dot_product_attention(q, keys, values)
            h = h + F.linear(attn.transpose(1, 2).reshape(batch, steps, hidden), layer.o)
            x = rms_norm(h, layer.mlp_norm, c.rms_eps)
            gate, up = F.linear(x, layer.gate_up).chunk(2, dim=-1)
            h = h + F.linear(F.silu(gate) * up, layer.down)
        self._length = stop
        return rms_norm(h[:, -1], self.norm, c.rms_eps)

    def forward_full(self, inputs: torch.Tensor) -> torch.Tensor:
        """Uncached reference: run the whole projected sequence, return all normed hidden states."""

        c = self.config
        batch, steps, hidden = inputs.shape
        heads = c.num_heads
        # Explicit mask: on torch 2.12 MPS, bfloat16 SDPA with is_causal=True is off by ~40% (measured).
        mask = torch.ones(steps, steps, dtype=torch.bool, device=inputs.device).tril()
        h = inputs + self.positions[:steps]
        for layer in self.layers:
            x = rms_norm(h, layer.attn_norm, c.rms_eps)
            q, k, v = F.linear(x, layer.qkv).view(batch, steps, 3, heads, hidden // heads).unbind(2)
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
            h = h + F.linear(attn.transpose(1, 2).reshape(batch, steps, hidden), layer.o)
            x = rms_norm(h, layer.mlp_norm, c.rms_eps)
            gate, up = F.linear(x, layer.gate_up).chunk(2, dim=-1)
            h = h + F.linear(F.silu(gate) * up, layer.down)
        return rms_norm(h, self.norm, c.rms_eps)

    def head_logits(self, hidden: torch.Tensor, codebook_index: int) -> torch.Tensor:
        return F.linear(hidden, self.heads[codebook_index])


# --- condition encoder ------------------------------------------------------------------


@dataclass(frozen=True)
class ConditionEncoderConfig:
    condition_hidden_dim: int
    num_condition_layers: int
    out_dim: int
    input_sampling_rate: int
    input_hop_length: int
    output_sampling_rate: int
    output_hop_length: int

    @classmethod
    def from_json(cls, cfg: Dict) -> "ConditionEncoderConfig":
        return cls(**{name: int(cfg[name]) for name in cls.__dataclass_fields__})

    def latent_length(self, frames: int) -> int:
        return max(
            1,
            int(frames * self.output_sampling_rate / self.input_sampling_rate * self.input_hop_length / self.output_hop_length),
        )


class ConditionEncoder(nn.Module):
    def __init__(self, config: ConditionEncoderConfig) -> None:
        super().__init__()
        c = config
        self.config = c
        self.layer_logits = _meta(c.num_condition_layers)
        self.layer_scale = _meta(1)
        self.proj_weight = _meta(c.out_dim, c.condition_hidden_dim, 3)
        self.proj_bias = _meta(c.out_dim)

    @staticmethod
    def parameter_plan(config: ConditionEncoderConfig) -> ParameterPlan:
        return {
            "layer_logits": lambda r: r.get("layer_weight_logits"),
            "layer_scale": lambda r: r.get("layer_scale"),
            "proj_weight": lambda r: r.get("proj.weight"),
            "proj_bias": lambda r: r.get("proj.bias"),
        }

    def forward(self, frame_hiddens: torch.Tensor) -> torch.Tensor:
        """(B, frames, layers * hidden) -> (B, latent_length, out_dim)."""

        c = self.config
        batch, frames, _ = frame_hiddens.shape
        x = frame_hiddens.to(self.proj_weight.dtype).transpose(1, 2)
        x = x.reshape(batch, c.num_condition_layers, c.condition_hidden_dim, frames)
        mix = torch.softmax(self.layer_logits, dim=0).to(x.dtype)
        x = (x * mix.view(1, -1, 1, 1)).sum(dim=1) * self.layer_scale.to(x.dtype)
        x = F.conv1d(x, self.proj_weight, self.proj_bias, padding=1)
        # Nearest resampling by a host-computed gather: torch MPS and CPU disagree on
        # F.interpolate(nearest) rounding at some frame counts (contract.nearest_source_indices).
        index = torch.tensor(nearest_source_indices(frames, c.latent_length(frames)), dtype=torch.long)
        x = x.index_select(2, index.to(x.device))
        return x.transpose(1, 2)


# --- flow-matching transformer ----------------------------------------------------------


@dataclass(frozen=True)
class FlowTransformerConfig:
    in_channels: int
    condition_dim: int
    num_layers: int
    num_heads: int
    head_dim: int
    ff_inner_dim: int
    rotary_dim: int
    fourier_dim: int
    rotary_theta: float = 10000.0
    norm_eps: float = 1e-5

    @classmethod
    def from_json(cls, cfg: Dict) -> "FlowTransformerConfig":
        return cls(
            in_channels=int(cfg["in_channels"]),
            condition_dim=int(cfg["condition_dim"]),
            num_layers=int(cfg["num_layers"]),
            num_heads=int(cfg["num_attention_heads"]),
            head_dim=int(cfg["attention_head_dim"]),
            ff_inner_dim=int(cfg["ff_inner_dim"]),
            rotary_dim=int(cfg["rotary_dim"]),
            fourier_dim=int(cfg["fourier_embedding_dim"]),
        )


class FlowTransformer(nn.Module):
    def __init__(self, config: FlowTransformerConfig) -> None:
        super().__init__()
        c = config
        self.config = c
        inner = c.num_heads * c.head_dim
        concat = 2 * c.in_channels + c.condition_dim
        self.time_freqs = _meta(c.fourier_dim // 2, 1)
        self.time_w1 = _meta(inner, c.fourier_dim)
        self.time_b1 = _meta(inner)
        self.time_w2 = _meta(inner, inner)
        self.time_b2 = _meta(inner)
        self.pre_conv = _meta(concat, concat)
        self.proj_in = _meta(inner, concat)
        self.blocks = nn.ModuleList()
        for _ in range(c.num_layers):
            block = nn.Module()
            block.norm1_w = _meta(inner)
            block.norm1_b = _meta(inner)
            block.qkv = _meta(3 * inner, inner)
            block.o = _meta(inner, inner)
            block.norm2_w = _meta(inner)
            block.norm2_b = _meta(inner)
            block.ff_in_w = _meta(2 * c.ff_inner_dim, inner)
            block.ff_in_b = _meta(2 * c.ff_inner_dim)
            block.ff_out_w = _meta(inner, c.ff_inner_dim)
            block.ff_out_b = _meta(inner)
            self.blocks.append(block)
        self.proj_out = _meta(c.in_channels, inner)
        self.post_conv = _meta(c.in_channels, c.in_channels)
        self._rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    @staticmethod
    def parameter_plan(config: FlowTransformerConfig) -> ParameterPlan:
        plan: ParameterPlan = {
            "time_freqs": lambda r: r.get("time_proj.weight"),
            "time_w1": lambda r: r.get("time_embed.linear_1.weight"),
            "time_b1": lambda r: r.get("time_embed.linear_1.bias"),
            "time_w2": lambda r: r.get("time_embed.linear_2.weight"),
            "time_b2": lambda r: r.get("time_embed.linear_2.bias"),
            "pre_conv": lambda r: r.get("preprocess_conv.weight")[..., 0],
            "proj_in": lambda r: r.get("proj_in.weight"),
            "proj_out": lambda r: r.get("proj_out.weight"),
            "post_conv": lambda r: r.get("postprocess_conv.weight")[..., 0],
        }
        for i in range(config.num_layers):
            p = f"transformer_blocks.{i}."
            plan.update(
                {
                    f"blocks.{i}.norm1_w": lambda r, p=p: r.get(p + "norm1.weight"),
                    f"blocks.{i}.norm1_b": lambda r, p=p: r.get(p + "norm1.bias"),
                    f"blocks.{i}.qkv": lambda r, p=p: torch.cat(
                        [r.get(p + f"attn.to_{n}.weight") for n in ("q", "k", "v")], dim=0
                    ),
                    f"blocks.{i}.o": lambda r, p=p: r.get(p + "attn.to_out.0.weight"),
                    f"blocks.{i}.norm2_w": lambda r, p=p: r.get(p + "norm2.weight"),
                    f"blocks.{i}.norm2_b": lambda r, p=p: r.get(p + "norm2.bias"),
                    f"blocks.{i}.ff_in_w": lambda r, p=p: r.get(p + "ff_in.weight"),
                    f"blocks.{i}.ff_in_b": lambda r, p=p: r.get(p + "ff_in.bias"),
                    f"blocks.{i}.ff_out_w": lambda r, p=p: r.get(p + "ff_out.weight"),
                    f"blocks.{i}.ff_out_b": lambda r, p=p: r.get(p + "ff_out.bias"),
                }
            )
        return plan

    def _rope_tables(self, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._rope is None or self._rope[0].shape[0] != length or self._rope[0].device != self.proj_in.device:
            cos, sin = rotary_tables(self.config.rotary_dim, length, self.config.rotary_theta)
            dtype = self.proj_in.dtype
            self._rope = (cos.to(self.proj_in.device, dtype)[:, None], sin.to(self.proj_in.device, dtype)[:, None])
        return self._rope

    # Parameters kept in float32 whatever the compute dtype: the time embedding (t and its
    # Fourier features lose up to 2e-3 in bfloat16, then get multiplied by 2*pi*w).
    FLOAT32_PARAMETERS = ("time_freqs", "time_w1", "time_b1", "time_w2", "time_b2")

    def forward(self, latents: torch.Tensor, timestep: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """latents (B, C, L), timestep (B,) in [0, 1] (0 = noise), condition (B, L, Dc) -> velocity (B, C, L).

        Latents and condition are cast to the compute dtype; the timestep embedding is
        computed in float32 and cast after. The velocity is returned in the compute dtype.
        """

        c = self.config
        dtype = self.proj_in.dtype
        batch, _, length = latents.shape
        latents = latents.to(dtype)
        x = torch.cat((latents, torch.zeros_like(latents), condition.to(dtype).transpose(1, 2)), dim=1).transpose(1, 2)
        x = F.linear(x, self.pre_conv) + x
        # Random Fourier features of t: angle_j = 2*pi*t*w_j, then [cos | sin].
        angles = (2.0 * math.pi * timestep.float())[:, None] * self.time_freqs.float()[:, 0][None, :]
        temb = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
        temb = F.linear(F.silu(F.linear(temb, self.time_w1.float(), self.time_b1.float())), self.time_w2.float(), self.time_b2.float())
        h = torch.cat((temb.to(dtype).unsqueeze(1), F.linear(x, self.proj_in)), dim=1)
        steps = length + 1
        cos, sin = self._rope_tables(steps)
        heads, dim, rot = c.num_heads, c.head_dim, c.rotary_dim
        inner = heads * dim
        for block in self.blocks:
            x = F.layer_norm(h, (inner,), block.norm1_w, block.norm1_b, c.norm_eps)
            q, k, v = F.linear(x, block.qkv).view(batch, steps, 3, heads, dim).unbind(2)
            q = torch.cat((q[..., :rot] * cos + _rotate_half(q[..., :rot]) * sin, q[..., rot:]), dim=-1)
            k = torch.cat((k[..., :rot] * cos + _rotate_half(k[..., :rot]) * sin, k[..., rot:]), dim=-1)
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            h = h + F.linear(attn.transpose(1, 2).reshape(batch, steps, inner), block.o)
            x = F.layer_norm(h, (inner,), block.norm2_w, block.norm2_b, c.norm_eps)
            value, gate = F.linear(x, block.ff_in_w, block.ff_in_b).chunk(2, dim=-1)
            h = h + F.linear(value * F.silu(gate), block.ff_out_w, block.ff_out_b)
        out = F.linear(h[:, 1:], self.proj_out)
        out = F.linear(out, self.post_conv) + out
        return out.transpose(1, 2)


# --- vocoder ----------------------------------------------------------------------------


@dataclass(frozen=True)
class VocoderConfig:
    latent_channels: int
    decoder_input_dim: int
    decoder_hidden_dim: int
    upsampling_ratios: Tuple[int, ...]
    sampling_rate: int

    @classmethod
    def from_json(cls, cfg: Dict) -> "VocoderConfig":
        return cls(
            latent_channels=int(cfg["latent_channels"]),
            decoder_input_dim=int(cfg["decoder_input_dim"]),
            decoder_hidden_dim=int(cfg["decoder_hidden_dim"]),
            upsampling_ratios=tuple(int(r) for r in cfg["upsampling_ratios"]),
            sampling_rate=int(cfg["sampling_rate"]),
        )

    @property
    def hop_length(self) -> int:
        return int(math.prod(self.upsampling_ratios))


def fold_weight_norm(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Plain weight equal to the weight-norm parametrization `g * v / ||v||` (norm over all dims but 0), in float32."""

    v32 = v.float()
    norm = v32.flatten(1).norm(dim=1).view(-1, *([1] * (v.dim() - 1)))
    return v32 * (g.float() / norm)


def snake(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Snake activation x + sin^2(alpha x) / alpha (alpha per channel, 1e-9 guards alpha = 0)."""

    return x + torch.sin(alpha * x).square() / (alpha + 1e-9)


_RESIDUAL_DILATIONS = (1, 3, 9)


class Vocoder(nn.Module):
    def __init__(self, config: VocoderConfig) -> None:
        super().__init__()
        c = config
        self.config = c
        half = c.latent_channels // 2
        self.in_proj_w = _meta(c.decoder_input_dim, half, 1)
        self.in_proj_b = _meta(c.decoder_input_dim)
        self.conv_in_w = _meta(c.decoder_hidden_dim, c.decoder_input_dim, 7)
        self.conv_in_b = _meta(c.decoder_hidden_dim)
        self.blocks = nn.ModuleList()
        out_dim = c.decoder_hidden_dim
        for index, stride in enumerate(c.upsampling_ratios):
            in_dim = c.decoder_hidden_dim // (2**index)
            out_dim = c.decoder_hidden_dim // (2 ** (index + 1))
            block = nn.Module()
            block.stride = stride
            block.alpha = _meta(1, in_dim, 1)
            block.up_w = _meta(in_dim, out_dim, 2 * stride)
            block.up_b = _meta(out_dim)
            for unit in range(3):
                setattr(block, f"r{unit}_alpha1", _meta(1, out_dim, 1))
                setattr(block, f"r{unit}_w1", _meta(out_dim, out_dim, 7))
                setattr(block, f"r{unit}_b1", _meta(out_dim))
                setattr(block, f"r{unit}_alpha2", _meta(1, out_dim, 1))
                setattr(block, f"r{unit}_w2", _meta(out_dim, out_dim, 1))
                setattr(block, f"r{unit}_b2", _meta(out_dim))
            self.blocks.append(block)
        self.alpha_out = _meta(1, out_dim, 1)
        self.conv_out_w = _meta(1, out_dim, 7)
        self.conv_out_b = _meta(1)

    @staticmethod
    def parameter_plan(config: VocoderConfig) -> ParameterPlan:
        def folded(prefix: str) -> Callable[[CheckpointReader], torch.Tensor]:
            return lambda r: fold_weight_norm(r.get(prefix + ".weight_g"), r.get(prefix + ".weight_v"))

        plan: ParameterPlan = {
            "in_proj_w": lambda r: r.get("dec_in_proj.weight"),
            "in_proj_b": lambda r: r.get("dec_in_proj.bias"),
            "conv_in_w": folded("conv_in"),
            "conv_in_b": lambda r: r.get("conv_in.bias"),
            "alpha_out": lambda r: r.get("snake_out.alpha"),
            "conv_out_w": folded("conv_out"),
            "conv_out_b": lambda r: r.get("conv_out.bias"),
        }
        for i in range(len(config.upsampling_ratios)):
            p = f"blocks.{i}."
            plan[f"blocks.{i}.alpha"] = lambda r, p=p: r.get(p + "snake1.alpha")
            plan[f"blocks.{i}.up_w"] = folded(p + "conv_t1")
            plan[f"blocks.{i}.up_b"] = lambda r, p=p: r.get(p + "conv_t1.bias")
            for unit in range(3):
                u = f"{p}res_unit{unit + 1}."
                plan[f"blocks.{i}.r{unit}_alpha1"] = lambda r, u=u: r.get(u + "snake1.alpha")
                plan[f"blocks.{i}.r{unit}_w1"] = folded(u + "conv1")
                plan[f"blocks.{i}.r{unit}_b1"] = lambda r, u=u: r.get(u + "conv1.bias")
                plan[f"blocks.{i}.r{unit}_alpha2"] = lambda r, u=u: r.get(u + "snake2.alpha")
                plan[f"blocks.{i}.r{unit}_w2"] = folded(u + "conv2")
                plan[f"blocks.{i}.r{unit}_b2"] = lambda r, u=u: r.get(u + "conv2.bias")
        return plan

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """(B, latent_channels, L) -> stereo waveform (B, 2, L * hop) in [-1, 1]."""

        c = self.config
        batch, _, length = latents.shape
        x = latents.to(self.in_proj_w.dtype).reshape(batch * 2, c.latent_channels // 2, length)
        x = F.conv1d(x, self.in_proj_w, self.in_proj_b)
        x = F.conv1d(x, self.conv_in_w, self.conv_in_b, padding=3)
        for block in self.blocks:
            stride = block.stride
            x = F.conv_transpose1d(
                snake(x, block.alpha), block.up_w, block.up_b, stride=stride, padding=math.ceil(stride / 2)
            )
            for unit, dilation in enumerate(_RESIDUAL_DILATIONS):
                y = snake(x, getattr(block, f"r{unit}_alpha1"))
                y = F.conv1d(y, getattr(block, f"r{unit}_w1"), getattr(block, f"r{unit}_b1"), padding=3 * dilation, dilation=dilation)
                y = snake(y, getattr(block, f"r{unit}_alpha2"))
                y = F.conv1d(y, getattr(block, f"r{unit}_w2"), getattr(block, f"r{unit}_b2"))
                x = x + y
        x = torch.tanh(F.conv1d(snake(x, self.alpha_out), self.conv_out_w, self.conv_out_b, padding=3))
        return x.reshape(batch, 2, -1)


def assign_parameters(module: nn.Module, tensors: Dict[str, torch.Tensor]) -> None:
    """Replace the module's meta parameters with `tensors` (exact name match, no copies)."""

    expected = {name for name, _ in module.named_parameters()}
    missing = sorted(expected - set(tensors))
    unexpected = sorted(set(tensors) - expected)
    if missing or unexpected:
        raise KeyError(f"parameter mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    for name, tensor in tensors.items():
        owner = module
        *path, leaf = name.split(".")
        for part in path:
            owner = getattr(owner, part)
        current = getattr(owner, leaf)
        if tuple(current.shape) != tuple(tensor.shape):
            raise ValueError(f"{name}: checkpoint shape {tuple(tensor.shape)} != expected {tuple(current.shape)}")
        owner._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)


def module_nbytes(module: Optional[nn.Module]) -> int:
    if module is None:
        return 0
    return sum(p.numel() * p.element_size() for p in module.parameters() if p.device.type != "meta")


__all__ = [
    "CheckpointReader",
    "ConditionEncoder",
    "ConditionEncoderConfig",
    "DepthDecoder",
    "DepthDecoderConfig",
    "FlowTransformer",
    "FlowTransformerConfig",
    "GlobalLanguageModel",
    "KVCache",
    "LanguageModelConfig",
    "Vocoder",
    "VocoderConfig",
    "assign_parameters",
    "fold_weight_norm",
    "module_nbytes",
    "rms_norm",
    "rotary_tables",
]
