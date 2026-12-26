"""Qwen3-style transformer pieces shared by the AbstractMusic-owned PyTorch runtimes.

The Qwen3 recipe (grouped-query attention with per-head RMSNorm on queries and keys, rotary
positions, SwiGLU) conditions two of the package's models: ACE-Step 1.5 reads captions through
Qwen3-Embedding-0.6B, MOSS-SoundEffect v2.0 through a Qwen3-1.7B. Written against the published
checkpoint layouts; imports `torch` and this package's `torch_common` only. Parameters are
created on the `meta` device and replaced by a runtime with tensors streamed from safetensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from . import torch_common as tc
from .torch_common import CheckpointReader, ParameterPlan, meta_parameter as P

class AttentionWeights(nn.Module):
    """q/k/v/o projections with per-head RMSNorm on q and k (the Qwen3 recipe, no bias)."""

    def __init__(self, dim: int, kv_dim: int, heads: int, kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.q_proj = P(heads * head_dim, dim)
        self.k_proj = P(kv_heads * head_dim, kv_dim)
        self.v_proj = P(kv_heads * head_dim, kv_dim)
        self.o_proj = P(dim, heads * head_dim)
        self.q_norm = P(head_dim)
        self.k_norm = P(head_dim)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        return {f"{prefix}.{leaf}": (lambda r, k=f"{src}.{leaf}.weight": r.get(k)) for leaf in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")}

    def queries(self, x: torch.Tensor, eps: float) -> torch.Tensor:
        b, n, _ = x.shape
        q = F.linear(x, self.q_proj).view(b, n, self.heads, self.head_dim)
        return tc.rms_norm(q, self.q_norm, eps).transpose(1, 2)

    def keys_values(self, x: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = x.shape
        k = F.linear(x, self.k_proj).view(b, n, self.kv_heads, self.head_dim)
        v = F.linear(x, self.v_proj).view(b, n, self.kv_heads, self.head_dim)
        return tc.rms_norm(k, self.k_norm, eps).transpose(1, 2), v.transpose(1, 2)

    def output(self, o: torch.Tensor) -> torch.Tensor:
        b, _, n, _ = o.shape
        return F.linear(o.transpose(1, 2).reshape(b, n, self.heads * self.head_dim), self.o_proj)


class MlpWeights(nn.Module):
    def __init__(self, dim: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = P(intermediate, dim)
        self.up_proj = P(intermediate, dim)
        self.down_proj = P(dim, intermediate)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        return {f"{prefix}.{leaf}": (lambda r, k=f"{src}.{leaf}.weight": r.get(k)) for leaf in ("gate_proj", "up_proj", "down_proj")}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tc.silu_gated_mlp(x, self.gate_proj, self.up_proj, self.down_proj)


def self_attention(
    attn: AttentionWeights, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float, mask: Optional[torch.Tensor], *, causal: bool
) -> torch.Tensor:
    q = tc.apply_rotary(attn.queries(x, eps), cos, sin)
    k, v = attn.keys_values(x, eps)
    k = tc.apply_rotary(k, cos, sin)
    return attn.output(tc.attention(q, k, v, mask=mask, is_causal=causal))


# --- Qwen3 text encoder -------------------------------------------------------------------


@dataclass(frozen=True)
class Qwen3Config:
    layers: int = 28
    dim: int = 1024
    intermediate: int = 3072
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    vocab: int = 151_669
    eps: float = 1e-6
    rope_theta: float = 1_000_000.0

    @classmethod
    def from_json(cls, raw: Dict[str, Any]) -> "Qwen3Config":
        if raw.get("model_type") not in (None, "qwen3"):
            raise ValueError(f"text encoder config model_type {raw.get('model_type')!r} is not qwen3")
        if raw.get("use_sliding_window"):
            raise ValueError("this runtime expects a Qwen3 text encoder without sliding windows")
        return cls(
            layers=int(raw["num_hidden_layers"]),
            dim=int(raw["hidden_size"]),
            intermediate=int(raw["intermediate_size"]),
            heads=int(raw["num_attention_heads"]),
            kv_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw.get("head_dim") or int(raw["hidden_size"]) // int(raw["num_attention_heads"])),
            vocab=int(raw["vocab_size"]),
            eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
        )


class Qwen3Layer(nn.Module):
    def __init__(self, c: Qwen3Config) -> None:
        super().__init__()
        self.input_layernorm = P(c.dim)
        self.post_attention_layernorm = P(c.dim)
        self.self_attn = AttentionWeights(c.dim, c.dim, c.heads, c.kv_heads, c.head_dim)
        self.mlp = MlpWeights(c.dim, c.intermediate)


class Qwen3Encoder(nn.Module):
    """Causal Qwen3 transformer; `forward` returns the final-norm hidden state."""

    def __init__(self, c: Qwen3Config) -> None:
        super().__init__()
        self.c = c
        self.embed_tokens = P(c.vocab, c.dim)
        self.layers = nn.ModuleList([Qwen3Layer(c) for _ in range(c.layers)])
        self.norm = P(c.dim)
        self.register_buffer("inv_freq", tc.rotary_inverse_frequencies(c.head_dim, c.rope_theta), persistent=False)

    @staticmethod
    def parameter_plan(c: Qwen3Config, reader_prefix: str = "") -> ParameterPlan:
        pre = reader_prefix
        plan: ParameterPlan = {"embed_tokens": lambda r: r.get(f"{pre}embed_tokens.weight"), "norm": lambda r: r.get(f"{pre}norm.weight")}
        for i in range(c.layers):
            src = f"{pre}layers.{i}"
            plan[f"layers.{i}.input_layernorm"] = (lambda r, k=f"{src}.input_layernorm.weight": r.get(k))
            plan[f"layers.{i}.post_attention_layernorm"] = (lambda r, k=f"{src}.post_attention_layernorm.weight": r.get(k))
            plan.update(AttentionWeights.plan(f"layers.{i}.self_attn", f"{src}.self_attn"))
            plan.update(MlpWeights.plan(f"layers.{i}.mlp", f"{src}.mlp"))
        return plan

    @staticmethod
    def reader_prefix(reader: CheckpointReader) -> str:
        """The published embedding model stores `embed_tokens.weight`; a `model.` prefix is
        accepted too."""

        if reader.has("embed_tokens.weight"):
            return ""
        if reader.has("model.embed_tokens.weight"):
            return "model."
        raise KeyError("text encoder checkpoint has no embed_tokens.weight")

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.embed_tokens)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        c = self.c
        x = self.embed(ids)
        positions = torch.arange(ids.shape[1], device=ids.device)
        cos, sin = tc.rotary_tables(positions, self.inv_freq)
        for layer in self.layers:
            h = tc.rms_norm(x, layer.input_layernorm, c.eps)
            x = x + self_attention(layer.self_attn, h, cos, sin, c.eps, None, causal=True)
            h = tc.rms_norm(x, layer.post_attention_layernorm, c.eps)
            x = x + layer.mlp(h)
        return tc.rms_norm(x, self.norm, c.eps)


__all__ = ["AttentionWeights", "MlpWeights", "Qwen3Config", "Qwen3Encoder", "Qwen3Layer", "self_attention"]
