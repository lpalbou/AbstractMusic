"""MLX networks for the MiniMax Music 3 weights.

Five networks, written for MLX's layouts (activations are channel-last everywhere):

* `GlobalLM`: the Qwen3-style decoder that samples one semantic code per audio frame;
* `DepthDecoder`: the 4-layer local decoder that samples the 7 residual codes of a frame;
* `ConditionEncoder`: mixes a frame's 8 hidden states and resamples them onto the latent timeline;
* `FlowTransformer`: the flow-matching transformer that predicts latent velocities;
* `Vocoder`: the DAC-style decoder from latents to a stereo waveform.

Parameter names follow the published safetensors (minus the language model's ``model.``
prefix) so that `mlx_loading` maps keys with a few explicit renames. Nothing here reads
files or decides dtypes.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .contract import nearest_source_indices
from .mlx_kernels import DecodeLinear

# --- incremental key/value storage ---------------------------------------------------


class KVBuffer:
    """Key/value storage for one attention layer, preallocated to a known capacity.

    Writing a step is a slice update into the preallocated buffer, and reading returns
    a view of the filled prefix, so a step costs O(new tokens) in copies instead of
    re-concatenating the whole history (which is O(n) per step, O(n^2) per song).
    """

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.length = 0

    def append(self, keys: mx.array, values: mx.array) -> Tuple[mx.array, mx.array]:
        batch, heads, steps, head_dim = keys.shape
        end = self.length + steps
        if end > self.capacity:
            raise RuntimeError(f"KV buffer overflow: {end} positions > capacity {self.capacity}")
        if self.keys is None:
            shape = (batch, heads, self.capacity, head_dim)
            self.keys = mx.zeros(shape, dtype=keys.dtype)
            self.values = mx.zeros((batch, heads, self.capacity, values.shape[-1]), dtype=values.dtype)
        self.keys[:, :, self.length:end, :] = keys
        self.values[:, :, self.length:end, :] = values
        self.length = end
        return self.keys[:, :, :end, :], self.values[:, :, :end, :]

    def state(self) -> List[mx.array]:
        return [a for a in (self.keys, self.values) if a is not None]


def rope(x: mx.array, dims: int, base: float, offset: int) -> mx.array:
    """Half-split rotary embedding over the first `dims` features of (batch, heads, steps, head_dim).

    MLX 0.31.2's `mx.fast.rope` rotates batch rows after the first at wrong positions
    when steps == 1 and batch > 1 (measured: errors of O(1) on row 1, exact on row 0).
    Folding the batch into the head axis sidesteps that path and is exact (rope is
    per-position, independent of batch and head).
    """

    batch, heads, steps, head_dim = x.shape
    if steps == 1 and batch > 1:
        folded = mx.fast.rope(
            x.reshape(1, batch * heads, steps, head_dim), dims, traditional=False, base=base, scale=1.0, offset=offset
        )
        return folded.reshape(batch, heads, steps, head_dim)
    return mx.fast.rope(x, dims, traditional=False, base=base, scale=1.0, offset=offset)


# --- global language model (Qwen3 layout) ------------------------------------------


class _LMAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int, eps: float, rope_theta: float):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.rope_theta = float(rope_theta)
        self.q_proj = DecodeLinear(hidden, heads * head_dim)
        self.k_proj = DecodeLinear(hidden, kv_heads * head_dim)
        self.v_proj = DecodeLinear(hidden, kv_heads * head_dim)
        self.o_proj = DecodeLinear(heads * head_dim, hidden)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps)

    def __call__(self, x: mx.array, cache: KVBuffer, mask) -> mx.array:
        batch, steps, _ = x.shape
        position = cache.length
        q = self.q_norm(self.q_proj(x).reshape(batch, steps, self.heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(batch, steps, self.kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(batch, steps, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = rope(q, self.head_dim, self.rope_theta, position)
        k = rope(k, self.head_dim, self.rope_theta, position)
        k, v = cache.append(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, steps, -1))


class _LMBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int, ffn: int, eps: float, theta: float):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.self_attn = _LMAttention(hidden, heads, kv_heads, head_dim, eps, theta)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.gate_proj = DecodeLinear(hidden, ffn)
        self.up_proj = DecodeLinear(hidden, ffn)
        self.down_proj = DecodeLinear(ffn, hidden)

    def __call__(self, x: mx.array, cache: KVBuffer, mask) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), cache, mask)
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(nn.silu(self.gate_proj(h)) * self.up_proj(h))


class GlobalLM(nn.Module):
    """Qwen3 decoder with an output head restricted to the rows that can be sampled.

    `head` holds `head_rows` rows of the checkpoint's 200000-row head (the semantic codes
    followed by the end-of-audio token), which is all the sampler ever reads.
    """

    def __init__(self, config: dict, head_rows: int):
        super().__init__()
        hidden = int(config["hidden_size"])
        heads = int(config["num_attention_heads"])
        kv_heads = int(config.get("num_key_value_heads", heads))
        head_dim = int(config.get("head_dim") or hidden // heads)
        eps = float(config.get("rms_norm_eps", 1e-6))
        rope = config.get("rope_parameters") or {}
        theta = float(rope.get("rope_theta", config.get("rope_theta", 1_000_000.0)))
        self.hidden_size = hidden
        self.embed_tokens = nn.Embedding(int(config["vocab_size"]), hidden)
        self.layers = [
            _LMBlock(hidden, heads, kv_heads, head_dim, int(config["intermediate_size"]), eps, theta)
            for _ in range(int(config["num_hidden_layers"]))
        ]
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self.head = nn.Linear(hidden, int(head_rows), bias=False)

    def new_cache(self, capacity: int) -> List[KVBuffer]:
        return [KVBuffer(capacity) for _ in self.layers]

    def __call__(self, embeds: mx.array, cache: Sequence[KVBuffer]) -> mx.array:
        """Run `embeds` (batch, steps, hidden) after what `cache` holds; returns normed hidden states."""

        mask = "causal" if embeds.shape[1] > 1 else None
        x = embeds
        for layer, layer_cache in zip(self.layers, cache):
            x = layer(x, layer_cache, mask)
        return self.norm(x)


# --- residual depth decoder -----------------------------------------------------------


class _DepthAttention(nn.Module):
    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.to_q = DecodeLinear(hidden, hidden)
        self.to_k = DecodeLinear(hidden, hidden)
        self.to_v = DecodeLinear(hidden, hidden)
        self.to_out = DecodeLinear(hidden, hidden)

    def __call__(self, x: mx.array, cache: List[mx.array]) -> mx.array:
        batch, steps, _ = x.shape

        def split(t: mx.array) -> mx.array:
            return t.reshape(batch, steps, self.heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k, v = split(self.to_q(x)), split(self.to_k(x)), split(self.to_v(x))
        if cache:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)
        cache[:] = [k, v]
        mask = "causal" if steps > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask=mask)
        return self.to_out(out.transpose(0, 2, 1, 3).reshape(batch, steps, -1))


class _DepthBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, ffn: int):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden, eps=1e-6)
        self.attn = _DepthAttention(hidden, heads)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=1e-6)
        self.gate_proj = DecodeLinear(hidden, ffn)
        self.up_proj = DecodeLinear(hidden, ffn)
        self.down_proj = DecodeLinear(ffn, hidden)

    def __call__(self, x: mx.array, cache: List[mx.array]) -> mx.array:
        x = x + self.attn(self.input_layernorm(x), cache)
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(nn.silu(self.gate_proj(h)) * self.up_proj(h))


class DepthDecoder(nn.Module):
    """Within-frame decoder over [LM hidden, semantic code, c1 .. c6] with learned positions.

    The checkpoint's attention is causal and position-only (no rotary), so caching the
    keys/values of earlier positions of the same frame is exact.
    """

    def __init__(self, config: dict):
        super().__init__()
        hidden = int(config["hidden_size"])
        self.num_codebooks = int(config["num_codebooks"])
        self.audio_vocab_size = int(config["audio_vocab_size"])
        self.audio_embeddings = nn.Embedding(self.audio_vocab_size * (self.num_codebooks - 1), hidden)
        self.projection = DecodeLinear(hidden, hidden)
        self.pos_embedding = nn.Embedding(int(config["max_position_embeddings"]), hidden)
        self.layers = [
            _DepthBlock(hidden, int(config["num_attention_heads"]), int(config["intermediate_size"]))
            for _ in range(int(config["num_layers"]))
        ]
        self.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.audio_heads = [
            DecodeLinear(hidden, self.audio_vocab_size) for _ in range(self.num_codebooks - 1)
        ]

    def new_cache(self) -> List[List[mx.array]]:
        return [[] for _ in self.layers]

    def __call__(self, projected: mx.array, start: int, cache: List[List[mx.array]]) -> mx.array:
        """`projected` (batch, steps, hidden) at positions [start, start + steps); returns normed states."""

        steps = projected.shape[1]
        x = projected + self.pos_embedding.weight[start:start + steps][None]
        for layer, layer_cache in zip(self.layers, cache):
            x = layer(x, layer_cache)
        return self.norm(x)


# --- condition encoder ------------------------------------------------------------------


def latent_length(num_frames: int, config: dict) -> int:
    return max(
        1,
        int(
            num_frames
            * float(config["output_sampling_rate"])
            / float(config["input_sampling_rate"])
            * float(config["input_hop_length"])
            / float(config["output_hop_length"])
        ),
    )


class ConditionEncoder(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = dict(config)
        self.num_layers = int(config["num_condition_layers"])
        self.hidden = int(config["condition_hidden_dim"])
        self.layer_weight_logits = mx.zeros((self.num_layers,))
        self.layer_scale = mx.ones((1,))
        self.proj = nn.Conv1d(self.hidden, int(config["out_dim"]), kernel_size=3, padding=1)

    def __call__(self, frame_hiddens: mx.array) -> mx.array:
        """(batch, frames, layers * hidden) -> (batch, latent_length, out_dim), channel-last."""

        batch, frames, _ = frame_hiddens.shape
        x = frame_hiddens.reshape(batch, frames, self.num_layers, self.hidden)
        dtype = self.proj.weight.dtype
        weights = mx.softmax(self.layer_weight_logits.astype(mx.float32)).astype(dtype)
        x = (x.astype(dtype) * weights[:, None]).sum(axis=2)
        x = self.layer_scale.astype(dtype) * x
        x = self.proj(x)
        # Host-computed indices with the reference's float32 rounding (contract.py).
        indices = nearest_source_indices(frames, latent_length(frames, self.config))
        return mx.take(x, mx.array(indices, dtype=mx.int32), axis=1)


# --- flow-matching transformer --------------------------------------------------------


class _TimeEmbedding(nn.Module):
    def __init__(self, fourier_dim: int, inner: int):
        super().__init__()
        self.fourier_weight = mx.zeros((fourier_dim // 2, 1))
        self.linear_1 = nn.Linear(fourier_dim, inner)
        self.linear_2 = nn.Linear(inner, inner)

    def __call__(self, t: mx.array) -> mx.array:
        """`t` (batch,) float32 in [0, 1] -> (batch, inner) float32."""

        angles = (2.0 * math.pi) * t[:, None].astype(mx.float32) * self.fourier_weight[:, 0].astype(mx.float32)[None]
        features = mx.concatenate([mx.cos(angles), mx.sin(angles)], axis=-1)
        h = self.linear_1(features.astype(self.linear_1.weight.dtype))
        return self.linear_2(nn.silu(h))


class _FlowAttention(nn.Module):
    def __init__(self, inner: int, heads: int, head_dim: int, rotary_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.to_q = nn.Linear(inner, heads * head_dim, bias=False)
        self.to_k = nn.Linear(inner, heads * head_dim, bias=False)
        self.to_v = nn.Linear(inner, heads * head_dim, bias=False)
        self.to_out = nn.Linear(heads * head_dim, inner, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        batch, steps, _ = x.shape

        def split(t: mx.array) -> mx.array:
            return t.reshape(batch, steps, self.heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k, v = split(self.to_q(x)), split(self.to_k(x)), split(self.to_v(x))
        # Partial rotary: the first `rotary_dim` dims of each head rotate (half-split pairing).
        q = rope(q, self.rotary_dim, 10000.0, 0)
        k = rope(k, self.rotary_dim, 10000.0, 0)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5)
        return self.to_out(out.transpose(0, 2, 1, 3).reshape(batch, steps, -1))


class _FlowBlock(nn.Module):
    def __init__(self, inner: int, heads: int, head_dim: int, ffn: int, rotary_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(inner, eps=1e-5)
        self.attn = _FlowAttention(inner, heads, head_dim, rotary_dim)
        self.norm2 = nn.LayerNorm(inner, eps=1e-5)
        self.ff_in = nn.Linear(inner, 2 * ffn)
        self.ff_out = nn.Linear(ffn, inner)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x))
        value, gate = mx.split(self.ff_in(self.norm2(x)), 2, axis=-1)
        return x + self.ff_out(value * nn.silu(gate))


class FlowTransformer(nn.Module):
    """Velocity predictor over channel-last latents (batch, length, channels)."""

    def __init__(self, config: dict):
        super().__init__()
        heads = int(config["num_attention_heads"])
        head_dim = int(config["attention_head_dim"])
        inner = heads * head_dim
        self.in_channels = int(config["in_channels"])
        self.condition_dim = int(config["condition_dim"])
        concat = 2 * self.in_channels + self.condition_dim
        self.time_embed = _TimeEmbedding(int(config["fourier_embedding_dim"]), inner)
        self.preprocess = nn.Linear(concat, concat, bias=False)  # the checkpoint's 1x1 conv
        self.proj_in = nn.Linear(concat, inner, bias=False)
        self.blocks = [
            _FlowBlock(inner, heads, head_dim, int(config["ff_inner_dim"]), int(config["rotary_dim"]))
            for _ in range(int(config["num_layers"]))
        ]
        self.proj_out = nn.Linear(inner, self.in_channels, bias=False)
        self.postprocess = nn.Linear(self.in_channels, self.in_channels, bias=False)  # 1x1 conv

    @property
    def dtype(self) -> mx.Dtype:
        return self.proj_in.weight.dtype

    def __call__(self, latents: mx.array, t: mx.array, condition: mx.array) -> mx.array:
        """latents (B, L, C), t (B,) in [0, 1] (0 = noise), condition (B, L, condition_dim)."""

        dtype = self.dtype
        latents = latents.astype(dtype)
        h = mx.concatenate([latents, mx.zeros_like(latents), condition.astype(dtype)], axis=-1)
        h = h + self.preprocess(h)
        h = self.proj_in(h)
        time_token = self.time_embed(t).astype(dtype)
        h = mx.concatenate([time_token[:, None, :], h], axis=1)
        for block in self.blocks:
            h = block(h)
        out = self.proj_out(h[:, 1:])
        return out + self.postprocess(out)


# --- vocoder --------------------------------------------------------------------------------


class _Snake(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = mx.ones((channels,))

    def __call__(self, x: mx.array) -> mx.array:
        alpha = self.alpha.astype(x.dtype)
        return x + mx.reciprocal(alpha + 1e-9) * mx.square(mx.sin(alpha * x))


class _ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.snake1 = _Snake(channels)
        self.conv1 = nn.Conv1d(channels, channels, 7, dilation=dilation, padding=3 * dilation)
        self.snake2 = _Snake(channels)
        self.conv2 = nn.Conv1d(channels, channels, 1)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.conv2(self.snake2(self.conv1(self.snake1(x))))


class _UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.snake1 = _Snake(in_channels)
        self.conv_t1 = nn.ConvTranspose1d(
            in_channels, out_channels, 2 * stride, stride=stride, padding=math.ceil(stride / 2)
        )
        self.res_unit1 = _ResidualUnit(out_channels, 1)
        self.res_unit2 = _ResidualUnit(out_channels, 3)
        self.res_unit3 = _ResidualUnit(out_channels, 9)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv_t1(self.snake1(x))
        return self.res_unit3(self.res_unit2(self.res_unit1(x)))


class Vocoder(nn.Module):
    """Latents (1, L, 128) channel-last -> stereo waveform (2, L * hop) in [-1, 1].

    The two audio channels are the two halves of the latent channels, decoded as a batch.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.latent_channels = int(config["latent_channels"])
        hidden = int(config["decoder_hidden_dim"])
        ratios = [int(r) for r in config["upsampling_ratios"]]
        self.hop = int(np.prod(ratios))
        self.dec_in_proj = nn.Conv1d(self.latent_channels // 2, int(config["decoder_input_dim"]), 1)
        self.conv_in = nn.Conv1d(int(config["decoder_input_dim"]), hidden, 7, padding=3)
        self.blocks = [
            _UpsampleBlock(hidden // 2**i, hidden // 2 ** (i + 1), stride) for i, stride in enumerate(ratios)
        ]
        out_channels = hidden // 2 ** len(ratios)
        self.snake_out = _Snake(out_channels)
        self.conv_out = nn.Conv1d(out_channels, 1, 7, padding=3)

    @property
    def dtype(self) -> mx.Dtype:
        return self.conv_in.weight.dtype

    def __call__(self, latents: mx.array) -> mx.array:
        _, length, channels = latents.shape
        half = channels // 2
        x = latents.reshape(length, 2, half).transpose(1, 0, 2).astype(self.dtype)  # (2, L, C/2)
        x = self.conv_in(self.dec_in_proj(x))
        for block in self.blocks:
            x = block(x)
        x = mx.tanh(self.conv_out(self.snake_out(x)))
        return x.reshape(2, -1)
