"""PyTorch networks for the ACE-Step 1.5 turbo weights (AbstractMusic-owned).

Written against the published checkpoint layouts; imports `torch` and this package's
`torch_common` only. Parameters are created on the `meta` device and replaced by the
runtime with tensors streamed from safetensors, in the target dtype and device.

Networks:

* `Qwen3Encoder`: the Qwen3-Embedding-0.6B transformer (28 causal layers, grouped-query
  attention with per-head RMSNorm on queries and keys, rotary positions, SwiGLU). Its
  final hidden state conditions the caption branch; its embedding table alone feeds the
  lyric branch.
* `AceEncoder`: the bidirectional encoder stack (same layer recipe, alternating sliding
  and full attention) used twice: the lyric encoder (8 layers over 1024-d embeddings) and
  the timbre encoder (4 layers over 64-d latents).
* `ConditionEncoder`: text projector, lyric encoder and timbre encoder.
* `AceStepDiT`: the diffusion transformer (24 layers, width 2048, patch 2): two timestep
  embeddings, adaptive layer norm from a per-layer scale-shift table, sliding or full
  self-attention, cross-attention over the packed condition, SwiGLU, de-patchify.
* `OobleckDecoder`: the VAE decoder (snake activations, weight-norm convolutions folded
  at load, five transposed-convolution upsampling blocks) from 25 Hz latents to 48 kHz
  stereo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .. import torch_common as tc
from ..torch_common import CheckpointReader, ParameterPlan, meta_parameter as P

# --- shared attention / MLP --------------------------------------------------------------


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


def band_mask(size: int, radius: int, device: torch.device) -> torch.Tensor:
    """Bidirectional window: position i attends j when |i - j| <= radius (the reference's
    inclusive sliding window)."""

    idx = torch.arange(size, device=device)
    return (idx[:, None] - idx[None, :]).abs() <= radius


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


# --- ACE-Step config ------------------------------------------------------------------------


@dataclass(frozen=True)
class AceStepConfig:
    dim: int = 2048
    intermediate: int = 6144
    layers: int = 24
    layer_types: Tuple[str, ...] = tuple(["sliding_attention", "full_attention"] * 12)
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    sliding_window: int = 128
    in_channels: int = 192
    latent_dim: int = 64
    patch: int = 2
    text_hidden_dim: int = 1024
    timbre_hidden_dim: int = 64
    timbre_frames: int = 750
    lyric_layers: int = 8
    timbre_layers: int = 4
    time_channels: int = 256

    @classmethod
    def from_json(cls, raw: Dict[str, Any]) -> "AceStepConfig":
        if raw.get("model_type") not in (None, "acestep"):
            raise ValueError(f"config model_type {raw.get('model_type')!r} is not acestep")
        if not raw.get("is_turbo", False):
            raise ValueError("this runtime implements the guidance-distilled turbo checkpoint; config.json says is_turbo is false")
        types = tuple(str(t) for t in raw["layer_types"])
        if len(types) != int(raw["num_hidden_layers"]):
            raise ValueError("layer_types does not cover num_hidden_layers")
        if not raw.get("use_sliding_window", True):
            types = tuple("full_attention" for _ in types)
        return cls(
            dim=int(raw["hidden_size"]),
            intermediate=int(raw["intermediate_size"]),
            layers=int(raw["num_hidden_layers"]),
            layer_types=types,
            heads=int(raw["num_attention_heads"]),
            kv_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw.get("head_dim") or int(raw["hidden_size"]) // int(raw["num_attention_heads"])),
            eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
            sliding_window=int(raw.get("sliding_window", 128)),
            in_channels=int(raw["in_channels"]),
            latent_dim=int(raw["audio_acoustic_hidden_dim"]),
            patch=int(raw.get("patch_size", 2)),
            text_hidden_dim=int(raw.get("text_hidden_dim", 1024)),
            timbre_hidden_dim=int(raw.get("timbre_hidden_dim", 64)),
            timbre_frames=int(raw.get("timbre_fix_frame", 750)),
            lyric_layers=int(raw["num_lyric_encoder_hidden_layers"]),
            timbre_layers=int(raw["num_timbre_encoder_hidden_layers"]),
        )

    def mask_for(self, layer: int, size: int, device: torch.device) -> Optional[torch.Tensor]:
        if self.layer_types[layer] == "sliding_attention":
            return band_mask(size, self.sliding_window, device)
        return None


# --- bidirectional encoder (lyrics, timbre) ------------------------------------------------


class AceEncoderLayer(nn.Module):
    def __init__(self, c: AceStepConfig) -> None:
        super().__init__()
        self.input_layernorm = P(c.dim)
        self.post_attention_layernorm = P(c.dim)
        self.self_attn = AttentionWeights(c.dim, c.dim, c.heads, c.kv_heads, c.head_dim)
        self.mlp = MlpWeights(c.dim, c.intermediate)


class AceEncoder(nn.Module):
    """`embed_tokens` (a biased linear map from `in_dim`) -> `layers` -> `norm`."""

    def __init__(self, c: AceStepConfig, in_dim: int, layers: int) -> None:
        super().__init__()
        self.c = c
        self.n_layers = layers
        self.embed_w = P(c.dim, in_dim)
        self.embed_b = P(c.dim)
        self.layers = nn.ModuleList([AceEncoderLayer(c) for _ in range(layers)])
        self.norm = P(c.dim)
        self.register_buffer("inv_freq", tc.rotary_inverse_frequencies(c.head_dim, c.rope_theta), persistent=False)

    @staticmethod
    def parameter_plan(layers: int, src: str) -> ParameterPlan:
        plan: ParameterPlan = {
            "embed_w": lambda r: r.get(f"{src}.embed_tokens.weight"),
            "embed_b": lambda r: r.get(f"{src}.embed_tokens.bias"),
            "norm": lambda r: r.get(f"{src}.norm.weight"),
        }
        for i in range(layers):
            layer = f"{src}.layers.{i}"
            plan[f"layers.{i}.input_layernorm"] = (lambda r, k=f"{layer}.input_layernorm.weight": r.get(k))
            plan[f"layers.{i}.post_attention_layernorm"] = (lambda r, k=f"{layer}.post_attention_layernorm.weight": r.get(k))
            plan.update(AttentionWeights.plan(f"layers.{i}.self_attn", f"{layer}.self_attn"))
            plan.update(MlpWeights.plan(f"layers.{i}.mlp", f"{layer}.mlp"))
        return plan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.c
        x = F.linear(x, self.embed_w, self.embed_b)
        n = x.shape[1]
        positions = torch.arange(n, device=x.device)
        cos, sin = tc.rotary_tables(positions, self.inv_freq)
        for i, layer in enumerate(self.layers):
            mask = c.mask_for(i, n, x.device)
            h = tc.rms_norm(x, layer.input_layernorm, c.eps)
            x = x + self_attention(layer.self_attn, h, cos, sin, c.eps, mask, causal=False)
            h = tc.rms_norm(x, layer.post_attention_layernorm, c.eps)
            x = x + layer.mlp(h)
        return tc.rms_norm(x, self.norm, c.eps)


class ConditionEncoder(nn.Module):
    """Text projector (1024 -> 2048, no bias), lyric encoder and timbre encoder."""

    def __init__(self, c: AceStepConfig) -> None:
        super().__init__()
        self.c = c
        self.text_projector = P(c.dim, c.text_hidden_dim)
        self.lyric_encoder = AceEncoder(c, c.text_hidden_dim, c.lyric_layers)
        self.timbre_encoder = AceEncoder(c, c.timbre_hidden_dim, c.timbre_layers)

    @staticmethod
    def parameter_plan(c: AceStepConfig) -> ParameterPlan:
        plan: ParameterPlan = {"text_projector": lambda r: r.get("encoder.text_projector.weight")}
        for name, src in AceEncoder.parameter_plan(c.lyric_layers, "encoder.lyric_encoder").items():
            plan[f"lyric_encoder.{name}"] = src
        for name, src in AceEncoder.parameter_plan(c.timbre_layers, "encoder.timbre_encoder").items():
            plan[f"timbre_encoder.{name}"] = src
        return plan

    def project_text(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.text_projector)

    def timbre_token(self, latents: torch.Tensor) -> torch.Tensor:
        """(1, frames, 64) latents -> (1, 1, dim): the first position of the encoded sequence
        (the reference's CLS-like read-out; its `special_token` is never prepended)."""

        return self.timbre_encoder(latents)[:, :1, :]


# --- diffusion transformer ----------------------------------------------------------------------


class TimestepEmbedding(nn.Module):
    def __init__(self, c: AceStepConfig) -> None:
        super().__init__()
        self.c = c
        self.linear_1_w = P(c.dim, c.time_channels)
        self.linear_1_b = P(c.dim)
        self.linear_2_w = P(c.dim, c.dim)
        self.linear_2_b = P(c.dim)
        self.time_proj_w = P(6 * c.dim, c.dim)
        self.time_proj_b = P(6 * c.dim)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        return {
            f"{prefix}.linear_1_w": lambda r: r.get(f"{src}.linear_1.weight"),
            f"{prefix}.linear_1_b": lambda r: r.get(f"{src}.linear_1.bias"),
            f"{prefix}.linear_2_w": lambda r: r.get(f"{src}.linear_2.weight"),
            f"{prefix}.linear_2_b": lambda r: r.get(f"{src}.linear_2.bias"),
            f"{prefix}.time_proj_w": lambda r: r.get(f"{src}.time_proj.weight"),
            f"{prefix}.time_proj_b": lambda r: r.get(f"{src}.time_proj.bias"),
        }

    def forward(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`t` (batch,) in [0, 1] -> (temb (batch, dim), proj (batch, 6, dim)). The sinusoid
        uses t * 1000, cosine half first, max period 10000."""

        feats = tc.timestep_embedding(t, self.c.time_channels, scale=1000.0, flip_sin_to_cos=True).to(self.linear_1_w.dtype)
        temb = F.linear(F.silu(F.linear(feats, self.linear_1_w, self.linear_1_b)), self.linear_2_w, self.linear_2_b)
        proj = F.linear(F.silu(temb), self.time_proj_w, self.time_proj_b).view(t.shape[0], 6, self.c.dim)
        return temb, proj


class DiTLayer(nn.Module):
    def __init__(self, c: AceStepConfig) -> None:
        super().__init__()
        self.self_attn_norm = P(c.dim)
        self.self_attn = AttentionWeights(c.dim, c.dim, c.heads, c.kv_heads, c.head_dim)
        self.cross_attn_norm = P(c.dim)
        self.cross_attn = AttentionWeights(c.dim, c.dim, c.heads, c.kv_heads, c.head_dim)
        self.mlp_norm = P(c.dim)
        self.mlp = MlpWeights(c.dim, c.intermediate)
        self.scale_shift_table = P(1, 6, c.dim)


class AceStepDiT(nn.Module):
    def __init__(self, c: AceStepConfig) -> None:
        super().__init__()
        self.c = c
        self.time_embed = TimestepEmbedding(c)
        self.time_embed_r = TimestepEmbedding(c)
        self.proj_in_w = P(c.dim, c.in_channels, c.patch)
        self.proj_in_b = P(c.dim)
        self.condition_embedder_w = P(c.dim, c.dim)
        self.condition_embedder_b = P(c.dim)
        self.layers = nn.ModuleList([DiTLayer(c) for _ in range(c.layers)])
        self.norm_out = P(c.dim)
        self.proj_out_w = P(c.dim, c.latent_dim, c.patch)
        self.proj_out_b = P(c.latent_dim)
        self.scale_shift_table = P(1, 2, c.dim)
        self.register_buffer("inv_freq", tc.rotary_inverse_frequencies(c.head_dim, c.rope_theta), persistent=False)

    @staticmethod
    def parameter_plan(c: AceStepConfig) -> ParameterPlan:
        plan: ParameterPlan = {
            "proj_in_w": lambda r: r.get("decoder.proj_in.1.weight"),
            "proj_in_b": lambda r: r.get("decoder.proj_in.1.bias"),
            "condition_embedder_w": lambda r: r.get("decoder.condition_embedder.weight"),
            "condition_embedder_b": lambda r: r.get("decoder.condition_embedder.bias"),
            "norm_out": lambda r: r.get("decoder.norm_out.weight"),
            "proj_out_w": lambda r: r.get("decoder.proj_out.1.weight"),
            "proj_out_b": lambda r: r.get("decoder.proj_out.1.bias"),
            "scale_shift_table": lambda r: r.get("decoder.scale_shift_table"),
        }
        plan.update(TimestepEmbedding.plan("time_embed", "decoder.time_embed"))
        plan.update(TimestepEmbedding.plan("time_embed_r", "decoder.time_embed_r"))
        for i in range(c.layers):
            src = f"decoder.layers.{i}"
            for leaf in ("self_attn_norm", "cross_attn_norm", "mlp_norm"):
                plan[f"layers.{i}.{leaf}"] = (lambda r, k=f"{src}.{leaf}.weight": r.get(k))
            plan[f"layers.{i}.scale_shift_table"] = (lambda r, k=f"{src}.scale_shift_table": r.get(k))
            plan.update(AttentionWeights.plan(f"layers.{i}.self_attn", f"{src}.self_attn"))
            plan.update(AttentionWeights.plan(f"layers.{i}.cross_attn", f"{src}.cross_attn"))
            plan.update(MlpWeights.plan(f"layers.{i}.mlp", f"{src}.mlp"))
        return plan

    # -- conditioning computed once per generation --

    def condition(self, encoder_states: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """The packed condition (batch, L, dim) -> per-layer cross-attention keys and values."""

        cond = F.linear(encoder_states, self.condition_embedder_w, self.condition_embedder_b)
        return [layer.cross_attn.keys_values(cond, self.c.eps) for layer in self.layers]

    def time_constants(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """`time_embed_r` evaluated at 0: the reference calls it with `t - t_r` and passes
        `t_r = t` at inference, so its contribution is a checkpoint constant."""

        zero = torch.zeros(1, device=self.proj_in_b.device, dtype=torch.float32)
        return self.time_embed_r(zero)

    def timestep(self, t: torch.Tensor, constants: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        temb, proj = self.time_embed(t)
        temb_r, proj_r = constants
        return temb + temb_r, proj + proj_r

    # -- one velocity evaluation --

    def forward(
        self,
        x_t: torch.Tensor,
        context_latents: torch.Tensor,
        temb: torch.Tensor,
        timestep_proj: torch.Tensor,
        cross_kv: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """`x_t` (batch, T, latent_dim), `context_latents` (batch, T, 2 * latent_dim) ->
        velocity (batch, T, latent_dim)."""

        c = self.c
        batch, frames, _ = x_t.shape
        h = torch.cat((context_latents.to(x_t.dtype), x_t), dim=-1)
        pad = (-frames) % c.patch
        if pad:
            h = F.pad(h, (0, 0, 0, pad))
        h = F.conv1d(h.transpose(1, 2), self.proj_in_w, self.proj_in_b, stride=c.patch).transpose(1, 2)
        n = h.shape[1]
        positions = torch.arange(n, device=h.device)
        cos, sin = tc.rotary_tables(positions, self.inv_freq)
        for i, layer in enumerate(self.layers):
            mod = layer.scale_shift_table + timestep_proj  # (batch, 6, dim)
            shift_sa, scale_sa, gate_sa, shift_mlp, scale_mlp, gate_mlp = (m.unsqueeze(1) for m in mod.unbind(1))
            normed = tc.rms_norm(h, layer.self_attn_norm, c.eps) * (1 + scale_sa) + shift_sa
            h = h + self_attention(layer.self_attn, normed.to(h.dtype), cos, sin, c.eps, c.mask_for(i, n, h.device), causal=False) * gate_sa
            q = layer.cross_attn.queries(tc.rms_norm(h, layer.cross_attn_norm, c.eps), c.eps)
            k, v = cross_kv[i]
            h = h + layer.cross_attn.output(tc.attention(q, k, v))
            normed = tc.rms_norm(h, layer.mlp_norm, c.eps) * (1 + scale_mlp) + shift_mlp
            h = h + layer.mlp(normed.to(h.dtype)) * gate_mlp
        shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).unbind(1)
        h = tc.rms_norm(h, self.norm_out, c.eps) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        out = F.conv_transpose1d(h.to(x_t.dtype).transpose(1, 2), self.proj_out_w, self.proj_out_b, stride=c.patch).transpose(1, 2)
        return out[:, :frames, :]


# --- Oobleck VAE decoder --------------------------------------------------------------------------


@dataclass(frozen=True)
class OobleckConfig:
    channels: int = 128
    input_channels: int = 64
    audio_channels: int = 2
    upsampling_ratios: Tuple[int, ...] = (10, 6, 4, 4, 2)
    channel_multiples: Tuple[int, ...] = (1, 2, 4, 8, 16)
    sampling_rate: int = 48_000

    @classmethod
    def from_json(cls, raw: Dict[str, Any]) -> "OobleckConfig":
        if raw.get("_class_name") not in (None, "AutoencoderOobleck"):
            raise ValueError(f"vae config class {raw.get('_class_name')!r} is not AutoencoderOobleck")
        return cls(
            channels=int(raw["decoder_channels"]),
            input_channels=int(raw["decoder_input_channels"]),
            audio_channels=int(raw["audio_channels"]),
            upsampling_ratios=tuple(int(r) for r in reversed(raw["downsampling_ratios"])),
            channel_multiples=tuple(int(m) for m in raw["channel_multiples"]),
            sampling_rate=int(raw.get("sampling_rate", 48_000)),
        )

    @property
    def hop(self) -> int:
        return math.prod(self.upsampling_ratios)

    def widths(self) -> List[int]:
        """Channel count entering each block: channels * multiples reversed, e.g. [2048, 1024, 512, 256, 128]."""

        return [self.channels * m for m in reversed(self.channel_multiples)]


class Snake(nn.Module):
    """alpha and beta are stored exponentiated at load (the checkpoint keeps logs)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = P(1, channels, 1)
        self.beta = P(1, channels, 1)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        return {f"{prefix}.alpha": lambda r: r.get(f"{src}.alpha").float().exp(), f"{prefix}.beta": lambda r: r.get(f"{src}.beta").float().exp()}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tc.snake(x, self.alpha, self.beta)


def _folded(src: str) -> Any:
    return lambda r: tc.fold_weight_norm(r.get(f"{src}.weight_g"), r.get(f"{src}.weight_v"), dim=0)


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.dilation = dilation
        self.snake1 = Snake(channels)
        self.conv1_w = P(channels, channels, 7)
        self.conv1_b = P(channels)
        self.snake2 = Snake(channels)
        self.conv2_w = P(channels, channels, 1)
        self.conv2_b = P(channels)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        plan: ParameterPlan = {
            f"{prefix}.conv1_w": _folded(f"{src}.conv1"),
            f"{prefix}.conv1_b": lambda r: r.get(f"{src}.conv1.bias"),
            f"{prefix}.conv2_w": _folded(f"{src}.conv2"),
            f"{prefix}.conv2_b": lambda r: r.get(f"{src}.conv2.bias"),
        }
        plan.update(Snake.plan(f"{prefix}.snake1", f"{src}.snake1"))
        plan.update(Snake.plan(f"{prefix}.snake2", f"{src}.snake2"))
        return plan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv1d(self.snake1(x), self.conv1_w, self.conv1_b, padding=3 * self.dilation, dilation=self.dilation)
        y = F.conv1d(self.snake2(y), self.conv2_w, self.conv2_b)
        return x + y


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.snake1 = Snake(cin)
        self.conv_t1_w = P(cin, cout, 2 * stride)
        self.conv_t1_b = P(cout)
        self.res_unit1 = ResidualUnit(cout, 1)
        self.res_unit2 = ResidualUnit(cout, 3)
        self.res_unit3 = ResidualUnit(cout, 9)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        plan: ParameterPlan = {f"{prefix}.conv_t1_w": _folded(f"{src}.conv_t1"), f"{prefix}.conv_t1_b": lambda r: r.get(f"{src}.conv_t1.bias")}
        plan.update(Snake.plan(f"{prefix}.snake1", f"{src}.snake1"))
        for unit in ("res_unit1", "res_unit2", "res_unit3"):
            plan.update(ResidualUnit.plan(f"{prefix}.{unit}", f"{src}.{unit}"))
        return plan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.conv_transpose1d(self.snake1(x), self.conv_t1_w, self.conv_t1_b, stride=self.stride, padding=math.ceil(self.stride / 2))
        return self.res_unit3(self.res_unit2(self.res_unit1(x)))


class OobleckDecoder(nn.Module):
    """(batch, 64, T) latents -> (batch, 2, T * 1920) audio."""

    def __init__(self, c: OobleckConfig) -> None:
        super().__init__()
        self.c = c
        widths = c.widths()
        self.conv1_w = P(widths[0], c.input_channels, 7)
        self.conv1_b = P(widths[0])
        blocks = []
        for i, stride in enumerate(c.upsampling_ratios):
            cout = widths[i + 1] if i + 1 < len(widths) else c.channels
            blocks.append(DecoderBlock(widths[i], cout, stride))
        self.block = nn.ModuleList(blocks)
        self.snake1 = Snake(c.channels)
        self.conv2_w = P(c.audio_channels, c.channels, 7)

    @staticmethod
    def parameter_plan(c: OobleckConfig) -> ParameterPlan:
        plan: ParameterPlan = {"conv1_w": _folded("decoder.conv1"), "conv1_b": lambda r: r.get("decoder.conv1.bias"), "conv2_w": _folded("decoder.conv2")}
        plan.update(Snake.plan("snake1", "decoder.snake1"))
        for i in range(len(c.upsampling_ratios)):
            plan.update(DecoderBlock.plan(f"block.{i}", f"decoder.block.{i}"))
        return plan

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = F.conv1d(z, self.conv1_w, self.conv1_b, padding=3)
        for block in self.block:
            x = block(x)
        return F.conv1d(self.snake1(x), self.conv2_w, padding=3)


# --- DCW: differential correction in the wavelet domain -----------------------------------------


def haar_forward(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-level Haar DWT along the last axis (zero-padded to even length):
    low = (x[2k] + x[2k+1]) / sqrt(2), high = (x[2k] - x[2k+1]) / sqrt(2)."""

    if x.shape[-1] % 2:
        x = F.pad(x, (0, 1))
    even, odd = x[..., 0::2], x[..., 1::2]
    return (even + odd) / math.sqrt(2.0), (even - odd) / math.sqrt(2.0)


def haar_inverse(low: torch.Tensor, high: torch.Tensor, length: int) -> torch.Tensor:
    even = (low + high) / math.sqrt(2.0)
    odd = (low - high) / math.sqrt(2.0)
    return torch.stack((even, odd), dim=-1).flatten(-2)[..., :length]


def dcw_double(x_next: torch.Tensor, denoised: torch.Tensor, low_scaler: float, high_scaler: float) -> torch.Tensor:
    """`x_next`, `denoised` (batch, T, C): push the low band of x_next away from the clean
    estimate by `low_scaler` and the high band by `high_scaler` (float32 math)."""

    if low_scaler == 0.0 and high_scaler == 0.0:
        return x_next
    length = x_next.shape[1]
    xl, xh = haar_forward(x_next.float().transpose(1, 2))
    yl, yh = haar_forward(denoised.float().transpose(1, 2))
    if low_scaler != 0.0:
        xl = xl + low_scaler * (xl - yl)
    if high_scaler != 0.0:
        xh = xh + high_scaler * (xh - yh)
    return haar_inverse(xl, xh, length).transpose(1, 2).to(x_next.dtype)


__all__ = [
    "AceEncoder",
    "AceStepConfig",
    "AceStepDiT",
    "AttentionWeights",
    "ConditionEncoder",
    "DecoderBlock",
    "OobleckConfig",
    "OobleckDecoder",
    "Qwen3Config",
    "Qwen3Encoder",
    "ResidualUnit",
    "Snake",
    "TimestepEmbedding",
    "band_mask",
    "dcw_double",
    "haar_forward",
    "haar_inverse",
]
