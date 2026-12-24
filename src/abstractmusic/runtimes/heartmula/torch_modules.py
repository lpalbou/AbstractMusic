"""PyTorch networks for the HeartMuLa weights (AbstractMusic-owned).

Written against the published checkpoint layouts; imports `torch` and this package's
`torch_common` only. Parameters are created on the `meta` device and replaced by the
runtime with tensors streamed from safetensors, in the target dtype and device.

Networks:

* `LlamaDecoder`: a Llama-3.2-style causal transformer (pre-norm RMSNorm, grouped-query
  attention, pair-interleaved rotary positions with the Llama-3 frequency scaling, SwiGLU)
  with a preallocated KV cache. HeartMuLa's backbone (28 layers) and depth decoder
  (3 layers, head size 384) are two instances.
* `HeartMuLaModel`: the embeddings and heads around the two decoders.
* `CodecRvq`: codebook lookup and the two linear maps that turn the 8 code streams into the
  flow-matching condition.
* `FlowEstimator`: the two-stage adaLN-single transformer that predicts the flow velocity.
* `ScalarDecoder`: the convolutional waveform decoder (weight-norm folded at load).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .. import torch_common as tc
from ..torch_common import CheckpointReader, KVCache, ParameterPlan, meta_parameter as P

# --- Llama decoder ----------------------------------------------------------------------


@dataclass(frozen=True)
class LlamaConfig:
    layers: int
    dim: int
    heads: int
    kv_heads: int
    intermediate: int
    eps: float = 1e-5
    rope_base: float = 500_000.0
    rope_scale_factor: float = 32.0
    rope_old_context: int = 8192

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads


#: The two HeartMuLa flavours (heartlib's `llama3_2_3B` / `llama3_2_300M` builders).
BACKBONE_CONFIG = LlamaConfig(layers=28, dim=3072, heads=24, kv_heads=8, intermediate=8192)
DEPTH_DECODER_CONFIG = LlamaConfig(layers=3, dim=3072, heads=8, kv_heads=4, intermediate=8192)
FLAVORS = {"llama-3B": BACKBONE_CONFIG, "llama-300M": DEPTH_DECODER_CONFIG}


class LlamaLayer(nn.Module):
    def __init__(self, c: LlamaConfig) -> None:
        super().__init__()
        kv = c.kv_heads * c.head_dim
        self.sa_norm = P(c.dim)
        self.q_proj = P(c.dim, c.dim)
        self.k_proj = P(kv, c.dim)
        self.v_proj = P(kv, c.dim)
        self.o_proj = P(c.dim, c.dim)
        self.mlp_norm = P(c.dim)
        self.w1 = P(c.intermediate, c.dim)  # gate
        self.w3 = P(c.intermediate, c.dim)  # up
        self.w2 = P(c.dim, c.intermediate)  # down


class LlamaDecoder(nn.Module):
    """Returns the final-norm output in float32 (the reference's `output(h).float()`)."""

    def __init__(self, c: LlamaConfig) -> None:
        super().__init__()
        self.c = c
        self.layers = nn.ModuleList([LlamaLayer(c) for _ in range(c.layers)])
        self.norm = P(c.dim)
        self.register_buffer(
            "inv_freq",
            tc.llama3_scaled_inverse_frequencies(
                c.head_dim, c.rope_base, scale_factor=c.rope_scale_factor, old_context_len=c.rope_old_context
            ),
            persistent=False,
        )

    @staticmethod
    def parameter_plan(c: LlamaConfig, prefix: str) -> ParameterPlan:
        plan: ParameterPlan = {}
        for i in range(c.layers):
            src = f"{prefix}.layers.{i}"
            names = {
                "sa_norm": f"{src}.sa_norm.scale",
                "q_proj": f"{src}.attn.q_proj.weight",
                "k_proj": f"{src}.attn.k_proj.weight",
                "v_proj": f"{src}.attn.v_proj.weight",
                "o_proj": f"{src}.attn.output_proj.weight",
                "mlp_norm": f"{src}.mlp_norm.scale",
                "w1": f"{src}.mlp.w1.weight",
                "w3": f"{src}.mlp.w3.weight",
                "w2": f"{src}.mlp.w2.weight",
            }
            for leaf, key in names.items():
                plan[f"layers.{i}.{leaf}"] = (lambda r, k=key: r.get(k))
        plan["norm"] = lambda r: r.get(f"{prefix}.norm.scale")
        return plan

    def new_cache(self, batch: int, capacity: int, *, device: torch.device, dtype: torch.dtype) -> KVCache:
        return KVCache(self.c.layers, batch, self.c.kv_heads, capacity, self.c.head_dim, device=device, dtype=dtype)

    def rotary(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(cos, sin) of shape (len, head_dim // 2) for integer positions (float32)."""

        angles = positions.float()[:, None] * self.inv_freq[None, :]
        return angles.cos(), angles.sin()

    def forward(self, x: torch.Tensor, positions: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """`x` (batch, new, dim) at `positions` (new,), appended to `cache`; every new position
        attends the cached prefix and the new positions at or before it."""

        c = self.c
        batch, new, _ = x.shape
        cos, sin = self.rotary(positions)
        start = cache.length
        mask: Optional[torch.Tensor] = None
        if new > 1:
            keys = torch.arange(start + new, device=x.device)
            queries = torch.arange(start, start + new, device=x.device)
            mask = keys[None, :] <= queries[:, None]
        for i, layer in enumerate(self.layers):
            h = tc.rms_norm(x, layer.sa_norm, c.eps)
            q = F.linear(h, layer.q_proj).view(batch, new, c.heads, c.head_dim).transpose(1, 2)
            k = F.linear(h, layer.k_proj).view(batch, new, c.kv_heads, c.head_dim).transpose(1, 2)
            v = F.linear(h, layer.v_proj).view(batch, new, c.kv_heads, c.head_dim).transpose(1, 2)
            q = tc.apply_rotary_interleaved(q, cos, sin)
            k = tc.apply_rotary_interleaved(k, cos, sin)
            k_all, v_all = cache.append(i, k, v)
            attn = tc.attention(q, k_all, v_all, mask=mask)
            x = x + F.linear(attn.transpose(1, 2).reshape(batch, new, c.dim), layer.o_proj)
            h = tc.rms_norm(x, layer.mlp_norm, c.eps)
            x = x + tc.silu_gated_mlp(h, layer.w1, layer.w3, layer.w2)
        cache.advance(new)
        return tc.rms_norm(x, self.norm, c.eps).float()


# --- HeartMuLa --------------------------------------------------------------------------


@dataclass(frozen=True)
class HeartMuLaConfig:
    backbone: LlamaConfig
    decoder: LlamaConfig
    text_vocab: int = 128_256
    audio_vocab: int = 8197
    codebooks: int = 8
    muq_dim: int = 512

    @classmethod
    def from_json(cls, cfg: Dict) -> "HeartMuLaConfig":
        try:
            backbone = FLAVORS[str(cfg["backbone_flavor"])]
            decoder = FLAVORS[str(cfg["decoder_flavor"])]
        except KeyError as exc:
            raise ValueError(f"unknown HeartMuLa flavour in config.json: {exc}") from None
        return cls(
            backbone=backbone,
            decoder=decoder,
            text_vocab=int(cfg.get("text_vocab_size", 128_256)),
            audio_vocab=int(cfg.get("audio_vocab_size", 8197)),
            codebooks=int(cfg.get("audio_num_codebooks", 8)),
            muq_dim=int(cfg.get("muq_dim", 512)),
        )


class HeartMuLaModel(nn.Module):
    """Embeddings, the two decoders and the output heads of the HeartMuLa checkpoint."""

    def __init__(self, c: HeartMuLaConfig) -> None:
        super().__init__()
        self.c = c
        dim = c.backbone.dim
        self.backbone = LlamaDecoder(c.backbone)
        self.decoder = LlamaDecoder(c.decoder)
        self.text_embeddings = P(c.text_vocab, dim)
        self.audio_embeddings = P(c.audio_vocab * c.codebooks, dim)
        self.unconditional_text_embedding = P(1, dim)
        self.muq_linear_weight = P(dim, c.muq_dim)
        self.muq_linear_bias = P(dim)
        self.projection = P(c.decoder.dim, dim)
        self.codebook0_head = P(c.audio_vocab, dim)
        self.audio_head = P(c.codebooks - 1, c.decoder.dim, c.audio_vocab)

    @staticmethod
    def parameter_plan(c: HeartMuLaConfig) -> ParameterPlan:
        plan: ParameterPlan = {}
        for name, sub in (("backbone", c.backbone), ("decoder", c.decoder)):
            for leaf, build in LlamaDecoder.parameter_plan(sub, name).items():
                plan[f"{name}.{leaf}"] = build
        direct = {
            "text_embeddings": "text_embeddings.weight",
            "audio_embeddings": "audio_embeddings.weight",
            "unconditional_text_embedding": "unconditional_text_embedding.weight",
            "muq_linear_weight": "muq_linear.weight",
            "muq_linear_bias": "muq_linear.bias",
            "projection": "projection.weight",
            "codebook0_head": "codebook0_head.weight",
            "audio_head": "audio_head",
        }
        for leaf, key in direct.items():
            plan[leaf] = (lambda r, k=key: r.get(k))
        return plan

    @property
    def dtype(self) -> torch.dtype:
        return self.text_embeddings.dtype

    def embed_frames(self, tokens: torch.Tensor, mask: torch.Tensor, unconditional_rows: Optional[torch.Tensor]) -> torch.Tensor:
        """`tokens` (batch, frames, codebooks + 1) and `mask` (same, bool) -> (batch, frames, dim):
        the masked sum of the codebook embeddings and the text embedding of each frame. Rows of
        the batch flagged in `unconditional_rows` (bool, (batch,)) take the null text embedding
        wherever the text slot is on."""

        c = self.c
        audio = tokens[:, :, : c.codebooks] + (c.audio_vocab * torch.arange(c.codebooks, device=tokens.device))[None, None, :]
        audio_emb = F.embedding(audio, self.audio_embeddings)  # (B, F, 8, D)
        text_emb = F.embedding(tokens[:, :, c.codebooks], self.text_embeddings)  # (B, F, D)
        if unconditional_rows is not None:
            null = self.unconditional_text_embedding[0].to(text_emb.dtype)
            text_emb = torch.where(unconditional_rows[:, None, None], null, text_emb)
        audio_sum = (audio_emb * mask[:, :, : c.codebooks, None].to(audio_emb.dtype)).sum(dim=2)
        return audio_sum + text_emb * mask[:, :, c.codebooks, None].to(text_emb.dtype)

    def conditioning_vector(self, muq: torch.Tensor) -> torch.Tensor:
        """The reference-audio frame: `muq_linear(muq)`; zeros in, bias out."""

        return F.linear(muq.to(self.muq_linear_weight.dtype), self.muq_linear_weight, self.muq_linear_bias)

    def embed_audio(self, codes: torch.Tensor, codebook: int) -> torch.Tensor:
        return F.embedding(codes + codebook * self.c.audio_vocab, self.audio_embeddings)

    def codebook0_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden.to(self.codebook0_head.dtype), self.codebook0_head).float()

    def depth_logits(self, hidden: torch.Tensor, codebook: int) -> torch.Tensor:
        head = self.audio_head[codebook - 1]
        return (hidden.to(head.dtype) @ head).float()

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.projection.dtype), self.projection)


# --- HeartCodec: codes -> condition -------------------------------------------------------


@dataclass(frozen=True)
class CodecConfig:
    dim: int = 512
    codebook_size: int = 8192
    codebook_dim: int = 32
    quantizers: int = 8
    head_dim: int = 64
    heads: int = 24
    in_channels: int = 1024
    out_channels: int = 256
    layers: int = 24
    layers_2: int = 6
    sample_rate: int = 48_000
    latent_hidden_dim: int = 128
    init_channel: int = 64
    upsample_factors: Tuple[int, ...] = (5, 4, 4, 4, 3)
    upsample_kernel_sizes: Tuple[int, ...] = (10, 8, 8, 8, 6)
    default_kernel_size: int = 7
    delay_kernel_size: int = 5
    res_kernel_size: int = 7
    num_samples: int = 2
    causal: bool = True

    @classmethod
    def from_json(cls, cfg: Dict) -> "CodecConfig":
        return cls(
            dim=int(cfg.get("dim", 512)),
            codebook_size=int(cfg.get("codebook_size", 8192)),
            codebook_dim=int(cfg.get("codebook_dim", 32)),
            quantizers=int(cfg.get("num_quantizers", 8)),
            head_dim=int(cfg.get("attention_head_dim", 64)),
            heads=int(cfg.get("num_attention_heads", 24)),
            in_channels=int(cfg.get("in_channels", 1024)),
            out_channels=int(cfg.get("out_channels", 256)),
            layers=int(cfg.get("num_layers", 24)),
            layers_2=int(cfg.get("num_layers_2", 6)),
            sample_rate=int(cfg.get("sample_rate", 48_000)),
            latent_hidden_dim=int(cfg.get("latent_hidden_dim", 128)),
            init_channel=int(cfg.get("init_channel", 64)),
            upsample_factors=tuple(int(v) for v in cfg.get("upsample_factors", (5, 4, 4, 4, 3))),
            upsample_kernel_sizes=tuple(int(v) for v in cfg.get("upsample_kernel_sizes", (10, 8, 8, 8, 6))),
            default_kernel_size=int(cfg.get("default_kernel_size", 7)),
            delay_kernel_size=int(cfg.get("delay_kernel_size", 5)),
            res_kernel_size=int(cfg.get("res_kernel_size", 7)),
            num_samples=int(cfg.get("num_samples", 2)),
            causal=bool(cfg.get("causal", True)),
        )

    @property
    def inner_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def upsample_ratio(self) -> int:
        return math.prod(self.upsample_factors) * self.num_samples


class CodecRvq(nn.Module):
    """Residual codebooks (summed), `project_out` and `cond_feature_emb`."""

    def __init__(self, c: CodecConfig) -> None:
        super().__init__()
        self.c = c
        self.codebooks = P(c.quantizers, c.codebook_size, c.codebook_dim)
        self.project_out_weight = P(c.dim, c.codebook_dim)
        self.project_out_bias = P(c.dim)
        self.cond_weight = P(c.dim, c.dim)
        self.cond_bias = P(c.dim)

    @staticmethod
    def parameter_plan(c: CodecConfig) -> ParameterPlan:
        def stacked(r: CheckpointReader) -> torch.Tensor:
            return torch.stack([r.get(f"flow_matching.vq_embed.layers.{q}._codebook.embed").reshape(c.codebook_size, c.codebook_dim) for q in range(c.quantizers)])

        return {
            "codebooks": stacked,
            "project_out_weight": lambda r: r.get("flow_matching.vq_embed.project_out.weight"),
            "project_out_bias": lambda r: r.get("flow_matching.vq_embed.project_out.bias"),
            "cond_weight": lambda r: r.get("flow_matching.cond_feature_emb.weight"),
            "cond_bias": lambda r: r.get("flow_matching.cond_feature_emb.bias"),
        }

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """`codes` (quantizers, frames) int -> condition (1, 2 * frames, dim): the summed code
        vectors through both linear maps, each frame repeated twice (25 Hz)."""

        q, frames = codes.shape
        vectors = torch.stack([F.embedding(codes[i], self.codebooks[i]) for i in range(q)]).sum(dim=0)  # (frames, cd)
        e = F.linear(vectors, self.project_out_weight, self.project_out_bias)
        e = F.linear(e, self.cond_weight, self.cond_bias)
        return e.repeat_interleave(2, dim=0)[None]


# --- HeartCodec: flow estimator -----------------------------------------------------------


class ProjectLayer(nn.Module):
    """Conv1d(k=3, same padding) over time, scaled by 3^-0.5, then a linear map."""

    def __init__(self, inp: int, out: int, kernel: int = 3) -> None:
        super().__init__()
        self.kernel = kernel
        self.conv_weight = P(out, inp, kernel)
        self.conv_bias = P(out)
        self.linear_weight = P(out, out)
        self.linear_bias = P(out)

    @staticmethod
    def plan(prefix: str) -> Dict[str, str]:
        return {
            "conv_weight": f"{prefix}.ffn_1.weight",
            "conv_bias": f"{prefix}.ffn_1.bias",
            "linear_weight": f"{prefix}.ffn_2.weight",
            "linear_bias": f"{prefix}.ffn_2.bias",
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv1d(x.transpose(1, 2), self.conv_weight, self.conv_bias, padding=self.kernel // 2).transpose(1, 2)
        y = y * self.kernel**-0.5
        return F.linear(y, self.linear_weight, self.linear_bias)


class AdaLnSingle(nn.Module):
    """Sinusoidal timestep features (512, cos first, scale 1000) -> MLP -> (6 * dim modulation, embedding)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.linear_1_weight = P(dim, 512)
        self.linear_1_bias = P(dim)
        self.linear_2_weight = P(dim, dim)
        self.linear_2_bias = P(dim)
        self.mod_weight = P(6 * dim, dim)
        self.mod_bias = P(6 * dim)

    @staticmethod
    def plan(prefix: str) -> Dict[str, str]:
        return {
            "linear_1_weight": f"{prefix}.emb.timestep_embedder.linear_1.weight",
            "linear_1_bias": f"{prefix}.emb.timestep_embedder.linear_1.bias",
            "linear_2_weight": f"{prefix}.emb.timestep_embedder.linear_2.weight",
            "linear_2_bias": f"{prefix}.emb.timestep_embedder.linear_2.bias",
            "mod_weight": f"{prefix}.linear.weight",
            "mod_bias": f"{prefix}.linear.bias",
        }

    def forward(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        half = 256
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float()[:, None] * freqs[None, :] * 1000.0
        features = torch.cat((args.cos(), args.sin()), dim=-1).to(self.linear_1_weight.dtype)
        emb = F.linear(F.silu(F.linear(features, self.linear_1_weight, self.linear_1_bias)), self.linear_2_weight, self.linear_2_bias)
        return F.linear(F.silu(emb), self.mod_weight, self.mod_bias), emb


class EstimatorBlock(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, hidden: int) -> None:
        super().__init__()
        self.dim, self.heads, self.head_dim = dim, heads, head_dim
        self.attn_norm = P(dim)
        self.q_proj = P(dim, dim)
        self.k_proj = P(dim, dim)
        self.v_proj = P(dim, dim)
        self.o_proj = P(dim, dim)
        self.mlp_norm = P(dim)
        self.gate = P(hidden, dim)
        self.up = P(hidden, dim)
        self.down = P(dim, hidden)
        self.scale_shift_table = P(6, dim)

    @staticmethod
    def plan(prefix: str) -> Dict[str, str]:
        return {
            "attn_norm": f"{prefix}.attn_norm.weight",
            "q_proj": f"{prefix}.attn.q_proj.weight",
            "k_proj": f"{prefix}.attn.k_proj.weight",
            "v_proj": f"{prefix}.attn.v_proj.weight",
            "o_proj": f"{prefix}.attn.o_proj.weight",
            "mlp_norm": f"{prefix}.mlp_norm.weight",
            "gate": f"{prefix}.mlp.gate.weight",
            "up": f"{prefix}.mlp.up.weight",
            "down": f"{prefix}.mlp.down.weight",
            "scale_shift_table": f"{prefix}.scale_shift_table",
        }

    @staticmethod
    def _norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # The codec's RMSNorm: weight * (x * rsqrt(mean(x^2) + 1e-6)), in the working dtype.
        return weight * (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6))

    def forward(self, x: torch.Tensor, mod: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        table = self.scale_shift_table[None] + mod.reshape(batch, 6, self.dim)
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = table.chunk(6, dim=1)
        h = self._norm(x, self.attn_norm) * (1 + scale_a) + shift_a
        q = F.linear(h, self.q_proj).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = F.linear(h, self.k_proj).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = F.linear(h, self.v_proj).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        q = tc.apply_rotary_interleaved(q, cos, sin)
        k = tc.apply_rotary_interleaved(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, length, self.dim)
        x = x + gate_a * F.linear(attn, self.o_proj)
        h = self._norm(x, self.mlp_norm) * (1 + scale_m) + shift_m
        return x + gate_m * tc.silu_gated_mlp(h, self.gate, self.up, self.down)


class FlowEstimator(nn.Module):
    """Velocity estimator: (batch, frames, 1024) at time t -> (batch, frames, 256)."""

    def __init__(self, c: CodecConfig) -> None:
        super().__init__()
        self.c = c
        d1, d2 = c.inner_dim, c.inner_dim * 2
        self.proj_in = ProjectLayer(c.in_channels, d1)
        # SwiGLU hidden width: 8/3 of the block width (4096 and 8192 for the published config).
        self.blocks = nn.ModuleList([EstimatorBlock(d1, c.heads, c.head_dim, d1 * 8 // 3) for _ in range(c.layers)])
        self.adaln = AdaLnSingle(d1)
        self.scale_shift_table = P(2, d1)
        self.connection = ProjectLayer(c.in_channels + d1, d2)
        self.blocks_2 = nn.ModuleList([EstimatorBlock(d2, c.heads, c.head_dim * 2, d2 * 8 // 3) for _ in range(c.layers_2)])
        self.adaln_2 = AdaLnSingle(d2)
        self.scale_shift_table_2 = P(2, d2)
        self.proj_out = ProjectLayer(d2, c.out_channels)
        self.register_buffer("inv_freq_1", tc.rotary_inverse_frequencies(c.head_dim, 10000.0), persistent=False)
        self.register_buffer("inv_freq_2", tc.rotary_inverse_frequencies(c.head_dim * 2, 10000.0), persistent=False)

    @staticmethod
    def parameter_plan(c: CodecConfig) -> ParameterPlan:
        root = "flow_matching.estimator"
        names: Dict[str, str] = {}
        for leaf, key in ProjectLayer.plan(f"{root}.proj_in").items():
            names[f"proj_in.{leaf}"] = key
        for leaf, key in ProjectLayer.plan(f"{root}.connection_proj").items():
            names[f"connection.{leaf}"] = key
        for leaf, key in ProjectLayer.plan(f"{root}.proj_out").items():
            names[f"proj_out.{leaf}"] = key
        for leaf, key in AdaLnSingle.plan(f"{root}.adaln_single").items():
            names[f"adaln.{leaf}"] = key
        for leaf, key in AdaLnSingle.plan(f"{root}.adaln_single_2").items():
            names[f"adaln_2.{leaf}"] = key
        for i in range(c.layers):
            for leaf, key in EstimatorBlock.plan(f"{root}.transformer_blocks.{i}").items():
                names[f"blocks.{i}.{leaf}"] = key
        for i in range(c.layers_2):
            for leaf, key in EstimatorBlock.plan(f"{root}.transformer_blocks_2.{i}").items():
                names[f"blocks_2.{i}.{leaf}"] = key
        names["scale_shift_table"] = f"{root}.scale_shift_table"
        names["scale_shift_table_2"] = f"{root}.scale_shift_table_2"
        return {leaf: (lambda r, k=key: r.get(k)) for leaf, key in names.items()}

    def _tables(self, length: int, inv_freq: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        angles = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
        return angles.cos(), angles.sin()

    def forward(self, inputs: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        batch, length, _ = inputs.shape
        s = self.proj_in(inputs)
        mod, emb = self.adaln(t)
        cos, sin = self._tables(length, self.inv_freq_1, inputs.device)
        for block in self.blocks:
            s = block(s, mod, cos, sin)
        shift, scale = (self.scale_shift_table[None] + emb[:, None]).chunk(2, dim=1)
        s = F.layer_norm(s, (s.shape[-1],), eps=1e-6) * (1 + scale) + shift
        x = self.connection(torch.cat((inputs, s), dim=-1))
        mod2, emb2 = self.adaln_2(t)
        cos2, sin2 = self._tables(length, self.inv_freq_2, inputs.device)
        for block in self.blocks_2:
            x = block(x, mod2, cos2, sin2)
        shift2, scale2 = (self.scale_shift_table_2[None] + emb2[:, None]).chunk(2, dim=1)
        x = F.layer_norm(x, (x.shape[-1],), eps=1e-6) * (1 + scale2) + shift2
        return self.proj_out(x)


# --- HeartCodec: scalar waveform decoder ---------------------------------------------------


def _wn(prefix: str):
    """A builder that folds a weight-norm parametrization (`original0` = g, `original1` = v)."""

    return lambda r: tc.fold_weight_norm(r.get(f"{prefix}.parametrizations.weight.original0"), r.get(f"{prefix}.parametrizations.weight.original1"))


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int, kernel: int) -> None:
        super().__init__()
        self.dilation, self.kernel = dilation, kernel
        self.conv1_weight = P(channels, channels, kernel)
        self.conv1_bias = P(channels)
        self.conv2_weight = P(channels, channels, 1)
        self.conv2_bias = P(channels)
        self.act1 = P(1)
        self.act2 = P(1)

    @staticmethod
    def plan(prefix: str) -> ParameterPlan:
        return {
            "conv1_weight": _wn(f"{prefix}.conv1"),
            "conv1_bias": lambda r: r.get(f"{prefix}.conv1.bias"),
            "conv2_weight": _wn(f"{prefix}.conv2"),
            "conv2_bias": lambda r: r.get(f"{prefix}.conv2.bias"),
            "act1": lambda r: r.get(f"{prefix}.activation1.weight"),
            "act2": lambda r: r.get(f"{prefix}.activation2.weight"),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.dilation * (self.kernel - 1)
        y = F.prelu(F.conv1d(F.pad(x, (pad, 0)), self.conv1_weight, self.conv1_bias, dilation=self.dilation), self.act1)
        y = F.prelu(F.conv1d(y, self.conv2_weight, self.conv2_bias), self.act2)
        return x + y


class UpBlock(nn.Module):
    """Causal transposed convolution (kernel 2 * stride; the last `stride` samples dropped),
    then five residual units with dilations 1, 3, 5, 7, 9."""

    def __init__(self, cin: int, cout: int, stride: int, kernel: int, res_kernel: int) -> None:
        super().__init__()
        self.stride = stride
        self.up_weight = P(cin, cout, kernel)
        self.up_bias = P(cout)
        self.units = nn.ModuleList([ResidualUnit(cout, d, res_kernel) for d in (1, 3, 5, 7, 9)])

    @staticmethod
    def plan(prefix: str) -> ParameterPlan:
        plan: ParameterPlan = {"up_weight": _wn(f"{prefix}.up_conv.layer"), "up_bias": lambda r: r.get(f"{prefix}.up_conv.layer.bias")}
        for i in range(5):
            for leaf, build in ResidualUnit.plan(f"{prefix}.convs.{i}").items():
                plan[f"units.{i}.{leaf}"] = build
        return plan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.conv_transpose1d(x, self.up_weight, self.up_bias, stride=self.stride)[:, :, : -self.stride]
        for unit in self.units:
            x = unit(x)
        return x


class ScalarDecoder(nn.Module):
    """Latent (batch, 128, frames) -> waveform (batch, 1, frames * 1920)."""

    def __init__(self, c: CodecConfig) -> None:
        super().__init__()
        self.c = c
        top = c.init_channel * 2 ** len(c.upsample_factors)  # 2048
        self.delay_kernel = c.delay_kernel_size
        self.in_weight = P(top, c.latent_hidden_dim, c.delay_kernel_size)
        self.in_bias = P(top)
        blocks: List[UpBlock] = []
        for i, (factor, kernel) in enumerate(zip(c.upsample_factors, c.upsample_kernel_sizes)):
            cin = c.init_channel * 2 ** (len(c.upsample_factors) - i)
            blocks.append(UpBlock(cin, cin // 2, factor, kernel, c.res_kernel_size))
        self.blocks = nn.ModuleList(blocks)
        self.kernel = c.default_kernel_size
        self.post_weight = P(c.init_channel, c.init_channel, c.default_kernel_size)
        self.post_bias = P(c.init_channel)
        self.post_act = P(1)
        self.out_weight = P(1, c.init_channel, c.default_kernel_size)
        self.out_bias = P(1)

    @staticmethod
    def parameter_plan(c: CodecConfig) -> ParameterPlan:
        root = "scalar_model.decoder"
        n = len(c.upsample_factors)
        plan: ParameterPlan = {"in_weight": _wn(f"{root}.0"), "in_bias": lambda r: r.get(f"{root}.0.bias")}
        for i in range(n):
            for leaf, build in UpBlock.plan(f"{root}.{i + 1}").items():
                plan[f"blocks.{i}.{leaf}"] = build
        post = f"{root}.{n + 1}"
        plan["post_weight"] = lambda r: r.get(f"{post}.conv.weight")
        plan["post_bias"] = lambda r: r.get(f"{post}.conv.bias")
        plan["post_act"] = lambda r: r.get(f"{post}.activation.weight")
        plan["out_weight"] = _wn(f"{root}.{n + 2}")
        plan["out_bias"] = lambda r: r.get(f"{root}.{n + 2}.bias")
        return plan

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        x = torch.round(9.0 * latent) / 9.0
        # The "look-ahead" layer: symmetric padding, the one non-causal convolution.
        x = F.conv1d(x, self.in_weight, self.in_bias, padding=self.delay_kernel // 2)
        for block in self.blocks:
            x = block(x)
        x = x.repeat_interleave(self.c.num_samples, dim=2)
        pad = self.kernel - 1
        x = F.prelu(F.conv1d(F.pad(x, (pad, 0)), self.post_weight, self.post_bias), self.post_act)
        return F.conv1d(F.pad(x, (pad, 0)), self.out_weight, self.out_bias)


__all__ = [
    "BACKBONE_CONFIG",
    "CodecConfig",
    "CodecRvq",
    "DEPTH_DECODER_CONFIG",
    "FlowEstimator",
    "HeartMuLaConfig",
    "HeartMuLaModel",
    "LlamaConfig",
    "LlamaDecoder",
    "ScalarDecoder",
]
