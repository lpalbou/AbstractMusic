"""PyTorch networks for the MOSS-SoundEffect v2.0 weights (AbstractMusic-owned).

Written against the published checkpoint layouts; imports `torch` and this package's
`torch_common` / `torch_qwen3` only. Parameters are created on the `meta` device and replaced
by the runtime with tensors streamed from the checkpoint files, in the target dtype and device.

Networks:

* the text encoder is `abstractmusic.runtimes.torch_qwen3.Qwen3Encoder` (a Qwen3-1.7B: 28 causal
  layers, width 2048); its final-norm hidden state is the cross-attention context;
* `AudioDiT`: the diffusion transformer (30 layers, width 1536, 12 heads) over 128-channel
  latents: a 1x1 patch embedding, a sinusoidal timestep MLP whose projection yields six
  modulation vectors per layer, text embedding MLP, per-layer self-attention with rotary
  positions and full-width RMSNorm on queries and keys, cross-attention over the text, a GELU
  MLP, and a modulated output head;
* `DacDecoder`: the decoder half of the 48 kHz DAC-VAE (a 1x1 post-quantisation convolution,
  snake activations, weight-norm convolutions folded at load, transposed-convolution
  upsampling blocks with residual units, tanh output) from 128-channel latents to mono audio.

Numerics follow the reference run under bfloat16 autocast: matrix products in the model dtype,
layer norms, modulation, attention softmax statistics and the residual stream in float32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .. import torch_common as tc
from ..torch_common import CheckpointReader, ParameterPlan, meta_parameter as P
from ..torch_qwen3 import Qwen3Config, Qwen3Encoder  # noqa: F401 (re-exported for the runtime)

# --- diffusion transformer -------------------------------------------------------------------


@dataclass(frozen=True)
class AudioDiTConfig:
    dim: int = 1536
    ffn_dim: int = 8960
    heads: int = 12
    layers: int = 30
    in_dim: int = 128
    out_dim: int = 128
    text_dim: int = 2048
    freq_dim: int = 256
    eps: float = 1e-6
    rope_theta: float = 10_000.0

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @classmethod
    def from_json(cls, raw: Dict[str, Any]) -> "AudioDiTConfig":
        if raw.get("_class_name") not in (None, "WanAudioModel"):
            raise ValueError(f"transformer config _class_name {raw.get('_class_name')!r} is not WanAudioModel")
        patch = list(raw.get("patch_size", [1]))
        if patch != [1]:
            raise ValueError(f"this runtime implements patch_size [1]; the config says {patch}")
        if raw.get("has_image_input", False):
            raise ValueError("this runtime implements the text-only transformer; the config says has_image_input")
        if raw.get("vae_type", "dac") != "dac":
            raise ValueError(f"this runtime implements the dac latent space; the config says vae_type {raw.get('vae_type')!r}")
        dim, heads = int(raw["dim"]), int(raw["num_heads"])
        if dim % heads:
            raise ValueError("dim is not a multiple of num_heads")
        return cls(
            dim=dim,
            ffn_dim=int(raw["ffn_dim"]),
            heads=heads,
            layers=int(raw["num_layers"]),
            in_dim=int(raw["in_dim"]),
            out_dim=int(raw["out_dim"]),
            text_dim=int(raw["text_dim"]),
            freq_dim=int(raw["freq_dim"]),
            eps=float(raw.get("eps", 1e-6)),
        )


class Linear(nn.Module):
    """A weight and a bias on the meta device (the checkpoint's `nn.Linear` layout)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.weight = P(out_dim, in_dim)
        self.bias = P(out_dim)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        return {f"{prefix}.weight": (lambda r, k=f"{src}.weight": r.get(k)), f"{prefix}.bias": (lambda r, k=f"{src}.bias": r.get(k))}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.weight.dtype), self.weight, self.bias)


class Attention(nn.Module):
    """q/k/v/o projections (with bias) and RMSNorm over the full width on q and k."""

    def __init__(self, c: AudioDiTConfig) -> None:
        super().__init__()
        self.heads, self.head_dim, self.eps = c.heads, c.head_dim, c.eps
        self.q, self.k, self.v, self.o = Linear(c.dim, c.dim), Linear(c.dim, c.dim), Linear(c.dim, c.dim), Linear(c.dim, c.dim)
        self.norm_q = P(c.dim)
        self.norm_k = P(c.dim)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        plan: ParameterPlan = {}
        for ours, theirs in (("q", "to_q"), ("k", "to_k"), ("v", "to_v"), ("o", "to_out.0")):
            plan.update(Linear.plan(f"{prefix}.{ours}", f"{src}.{theirs}"))
        plan[f"{prefix}.norm_q"] = lambda r, k=f"{src}.norm_q.weight": r.get(k)
        plan[f"{prefix}.norm_k"] = lambda r, k=f"{src}.norm_k.weight": r.get(k)
        return plan

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, context: torch.Tensor, cos: torch.Tensor = None, sin: torch.Tensor = None) -> torch.Tensor:
        """`x` queries (batch, n, dim); `context` keys/values (batch, m, dim); rotary tables
        (n, head_dim // 2) rotate q and k when given (self-attention)."""

        q = self._heads(tc.rms_norm(self.q(x), self.norm_q, self.eps))
        k = self._heads(tc.rms_norm(self.k(context), self.norm_k, self.eps))
        v = self._heads(self.v(context))
        if cos is not None:
            q = tc.apply_rotary_interleaved(q, cos, sin)
            k = tc.apply_rotary_interleaved(k, cos, sin)
        out = tc.attention(q, k, v)
        b, _, n, _ = out.shape
        return self.o(out.transpose(1, 2).reshape(b, n, self.heads * self.head_dim))


class DiTBlock(nn.Module):
    def __init__(self, c: AudioDiTConfig) -> None:
        super().__init__()
        self.c = c
        self.self_attn = Attention(c)
        self.cross_attn = Attention(c)
        self.norm3_weight = P(c.dim)
        self.norm3_bias = P(c.dim)
        self.ffn_in = Linear(c.dim, c.ffn_dim)
        self.ffn_out = Linear(c.ffn_dim, c.dim)
        self.modulation = P(1, 6, c.dim)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        plan: ParameterPlan = {}
        plan.update(Attention.plan(f"{prefix}.self_attn", f"{src}.attn1"))
        plan.update(Attention.plan(f"{prefix}.cross_attn", f"{src}.attn2"))
        plan[f"{prefix}.norm3_weight"] = lambda r, k=f"{src}.norm2.weight": r.get(k)
        plan[f"{prefix}.norm3_bias"] = lambda r, k=f"{src}.norm2.bias": r.get(k)
        plan.update(Linear.plan(f"{prefix}.ffn_in", f"{src}.ffn.net.0.proj"))
        plan.update(Linear.plan(f"{prefix}.ffn_out", f"{src}.ffn.net.2"))
        plan[f"{prefix}.modulation"] = lambda r, k=f"{src}.scale_shift_table": r.get(k)
        return plan

    def forward(self, x: torch.Tensor, context: torch.Tensor, t_mod: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """`x` (batch, n, dim) float32 residual stream; `context` (batch, m, dim) embedded text;
        `t_mod` (batch, 6, dim) float32."""

        eps = self.c.eps
        shift_sa, scale_sa, gate_sa, shift_mlp, scale_mlp, gate_mlp = (self.modulation.float() + t_mod).chunk(6, dim=1)
        h = F.layer_norm(x, (x.shape[-1],), eps=eps) * (1 + scale_sa) + shift_sa
        x = x + gate_sa * self.self_attn(h, h, cos, sin).float()
        h = F.layer_norm(x, (x.shape[-1],), weight=self.norm3_weight.float(), bias=self.norm3_bias.float(), eps=eps)
        x = x + self.cross_attn(h, context).float()
        h = F.layer_norm(x, (x.shape[-1],), eps=eps) * (1 + scale_mlp) + shift_mlp
        h = self.ffn_out(F.gelu(self.ffn_in(h), approximate="tanh"))
        return x + gate_mlp * h.float()


class AudioDiT(nn.Module):
    """The MOSS-SoundEffect diffusion transformer over (batch, in_dim, frames) latents.

    `float32_parameters()` names the parameters the runtime keeps in float32 whatever the model
    dtype: the timestep MLPs and the modulation tables, which the reference evaluates in float32.
    """

    def __init__(self, c: AudioDiTConfig) -> None:
        super().__init__()
        self.c = c
        self.patch_weight = P(c.dim, c.in_dim, 1)
        self.patch_bias = P(c.dim)
        self.text_in = Linear(c.text_dim, c.dim)
        self.text_out = Linear(c.dim, c.dim)
        self.time_in = Linear(c.freq_dim, c.dim)
        self.time_out = Linear(c.dim, c.dim)
        self.time_proj = Linear(c.dim, 6 * c.dim)
        self.blocks = nn.ModuleList([DiTBlock(c) for _ in range(c.layers)])
        self.head_modulation = P(1, 2, c.dim)
        self.head = Linear(c.dim, c.out_dim)

    @staticmethod
    def parameter_plan(c: AudioDiTConfig) -> ParameterPlan:
        plan: ParameterPlan = {
            "patch_weight": lambda r: r.get("patch_embedding.weight"),
            "patch_bias": lambda r: r.get("patch_embedding.bias"),
            "head_modulation": lambda r: r.get("scale_shift_table"),
        }
        plan.update(Linear.plan("text_in", "condition_embedder.text_embedder.linear_1"))
        plan.update(Linear.plan("text_out", "condition_embedder.text_embedder.linear_2"))
        plan.update(Linear.plan("time_in", "condition_embedder.time_embedder.linear_1"))
        plan.update(Linear.plan("time_out", "condition_embedder.time_embedder.linear_2"))
        plan.update(Linear.plan("time_proj", "condition_embedder.time_proj"))
        plan.update(Linear.plan("head", "proj_out"))
        for i in range(c.layers):
            plan.update(DiTBlock.plan(f"blocks.{i}", f"blocks.{i}"))
        return plan

    @staticmethod
    def float32_parameters(c: AudioDiTConfig) -> List[str]:
        names = ["time_in.weight", "time_in.bias", "time_out.weight", "time_out.bias", "time_proj.weight", "time_proj.bias", "head_modulation"]
        names += [f"blocks.{i}.modulation" for i in range(c.layers)]
        names += [f"blocks.{i}.norm3_{leaf}" for i in range(c.layers) for leaf in ("weight", "bias")]
        return names

    def rotary(self, frames: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """(cos, sin) of shape (frames, head_dim // 2): angles in float64 as the reference
        precomputes them, rounded to float32."""

        c = self.c
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float64) / c.head_dim))
        angles = torch.arange(frames, dtype=torch.float64)[:, None] * inv[None, :]
        return angles.cos().float().to(device), angles.sin().float().to(device)

    def embed_text(self, context: torch.Tensor) -> torch.Tensor:
        """(batch, tokens, text_dim) hidden states -> (batch, tokens, dim), in the model dtype."""

        return self.text_out(F.gelu(self.text_in(context), approximate="tanh"))

    def timestep(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`t` (batch,) in the model's 0..1000 scale -> (time embedding (batch, dim), six
        modulation vectors (batch, 6, dim)), both float32."""

        emb = tc.timestep_embedding(t.float(), self.c.freq_dim)
        time = F.linear(F.silu(F.linear(emb, self.time_in.weight, self.time_in.bias)), self.time_out.weight, self.time_out.bias)
        proj = F.linear(F.silu(time), self.time_proj.weight, self.time_proj.bias)
        return time, proj.view(-1, 6, self.c.dim)

    def forward(self, latents: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Velocity (batch, out_dim, frames) in float32 for `latents` (batch, in_dim, frames),
        timesteps `t` (batch,) on the 0..1000 scale and the embedded text `context`
        (batch, tokens, dim)."""

        b, _, frames = latents.shape
        x = F.linear(latents.transpose(1, 2).to(self.patch_weight.dtype), self.patch_weight.squeeze(-1), self.patch_bias).float()
        time, t_mod = self.timestep(t)
        if t_mod.shape[0] != b:
            t_mod = t_mod.expand(b, -1, -1)
            time = time.expand(b, -1)
        cos, sin = self.rotary(frames, latents.device)
        for block in self.blocks:
            x = block(x, context, t_mod, cos, sin)
        shift, scale = (self.head_modulation.float() + time[:, None, :]).chunk(2, dim=1)
        x = F.layer_norm(x, (x.shape[-1],), eps=self.c.eps) * (1 + scale) + shift
        return self.head(x).float().transpose(1, 2)


# --- DAC-VAE decoder --------------------------------------------------------------------------


@dataclass(frozen=True)
class DacDecoderConfig:
    latent_dim: int = 128
    channels: int = 1536
    rates: Tuple[int, ...] = (8, 8, 4, 2)
    out_channels: int = 1
    sample_rate: int = 48_000

    @property
    def hop(self) -> int:
        return int(math.prod(self.rates))

    def widths(self) -> List[int]:
        return [self.channels // (2**i) for i in range(len(self.rates) + 1)]


def _folded(src: str) -> Any:
    """Weight-norm convolution weights are stored as `weight_g`/`weight_v`; fold at load (float32)."""

    return lambda r: tc.fold_weight_norm(r.get(f"{src}.weight_g"), r.get(f"{src}.weight_v"), dim=0)


class Conv(nn.Module):
    """A folded weight-norm convolution (or transposed convolution): weight and bias."""

    def __init__(self, shape: Sequence[int], out_channels: int) -> None:
        super().__init__()
        self.weight = P(*shape)
        self.bias = P(out_channels)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        return {f"{prefix}.weight": _folded(src), f"{prefix}.bias": (lambda r, k=f"{src}.bias": r.get(k))}


class Snake(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = P(1, channels, 1)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        return {f"{prefix}.alpha": (lambda r, k=f"{src}.alpha": r.get(k))}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tc.snake(x, self.alpha)


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.dilation = dilation
        self.snake1 = Snake(channels)
        self.conv1 = Conv((channels, channels, 7), channels)
        self.snake2 = Snake(channels)
        self.conv2 = Conv((channels, channels, 1), channels)

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        plan: ParameterPlan = {}
        plan.update(Snake.plan(f"{prefix}.snake1", f"{src}.block.0"))
        plan.update(Conv.plan(f"{prefix}.conv1", f"{src}.block.1"))
        plan.update(Snake.plan(f"{prefix}.snake2", f"{src}.block.2"))
        plan.update(Conv.plan(f"{prefix}.conv2", f"{src}.block.3"))
        return plan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv1d(self.snake1(x), self.conv1.weight, self.conv1.bias, dilation=self.dilation, padding=3 * self.dilation)
        y = F.conv1d(self.snake2(y), self.conv2.weight, self.conv2.bias)
        return x + y


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.snake = Snake(cin)
        self.up = Conv((cin, cout, 2 * stride), cout)
        self.units = nn.ModuleList([ResidualUnit(cout, d) for d in (1, 3, 9)])

    @staticmethod
    def plan(prefix: str, src: str) -> ParameterPlan:
        plan: ParameterPlan = {}
        plan.update(Snake.plan(f"{prefix}.snake", f"{src}.block.0"))
        plan.update(Conv.plan(f"{prefix}.up", f"{src}.block.1"))
        for j in range(3):
            plan.update(ResidualUnit.plan(f"{prefix}.units.{j}", f"{src}.block.{2 + j}"))
        return plan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stride
        x = F.conv_transpose1d(self.snake(x), self.up.weight, self.up.bias, stride=s, padding=math.ceil(s / 2), output_padding=s % 2)
        for unit in self.units:
            x = unit(x)
        return x


class DacDecoder(nn.Module):
    """(batch, latent_dim, frames) -> (batch, out_channels, frames * hop) in [-1, 1]."""

    def __init__(self, c: DacDecoderConfig) -> None:
        super().__init__()
        self.c = c
        widths = c.widths()
        self.post_quant = Conv((c.latent_dim, c.latent_dim, 1), c.latent_dim)
        self.conv_in = Conv((widths[0], c.latent_dim, 7), widths[0])
        self.blocks = nn.ModuleList([DecoderBlock(widths[i], widths[i + 1], s) for i, s in enumerate(c.rates)])
        self.snake = Snake(widths[-1])
        self.conv_out = Conv((c.out_channels, widths[-1], 7), c.out_channels)

    @staticmethod
    def parameter_plan(c: DacDecoderConfig) -> ParameterPlan:
        plan: ParameterPlan = {
            "post_quant.weight": lambda r: r.get("post_quant_conv.weight"),
            "post_quant.bias": lambda r: r.get("post_quant_conv.bias"),
        }
        plan.update(Conv.plan("conv_in", "decoder.model.0"))
        for i in range(len(c.rates)):
            plan.update(DecoderBlock.plan(f"blocks.{i}", f"decoder.model.{1 + i}"))
        n = 1 + len(c.rates)
        plan.update(Snake.plan("snake", f"decoder.model.{n}"))
        plan.update(Conv.plan("conv_out", f"decoder.model.{n + 1}"))
        return plan

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = F.conv1d(z.to(self.post_quant.weight.dtype), self.post_quant.weight, self.post_quant.bias)
        x = F.conv1d(x, self.conv_in.weight, self.conv_in.bias, padding=3)
        for block in self.blocks:
            x = block(x)
        x = F.conv1d(self.snake(x), self.conv_out.weight, self.conv_out.bias, padding=3)
        return torch.tanh(x)


__all__ = [
    "Attention",
    "AudioDiT",
    "AudioDiTConfig",
    "DacDecoder",
    "DacDecoderConfig",
    "DiTBlock",
    "Linear",
    "Qwen3Config",
    "Qwen3Encoder",
]
