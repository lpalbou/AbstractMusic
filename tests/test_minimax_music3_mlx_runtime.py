"""Unit tests for the MiniMax Music 3 MLX runtime on tiny random weights.

No real weights, no torch, no upstream code: a tiny snapshot is written with the
checkpoint's tensor names and torch layouts, so the loader's renames/transposes and the
weight-norm folding are exercised exactly as on the published files.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

# `contract` is plain Python. Everything that imports mlx is bound by the module-scoped
# fixture below, so collecting this file imports no model runtime (the availability tests
# inspect sys.modules in the same pytest process).
from abstractmusic.runtimes.minimax_music3 import contract

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="mlx is not installed"),
]

mx = nn = loading = models = runtime_mod = None
MlxMiniMaxMusic3Runtime = None


@pytest.fixture(scope="module", autouse=True)
def _mlx_modules():
    global mx, nn, loading, models, runtime_mod, MlxMiniMaxMusic3Runtime
    import mlx.core as mx_
    import mlx.nn as nn_

    from abstractmusic.runtimes.minimax_music3 import mlx_loading, mlx_models, mlx_runtime

    mx, nn, loading, models, runtime_mod = mx_, nn_, mlx_loading, mlx_models, mlx_runtime
    MlxMiniMaxMusic3Runtime = mlx_runtime.MlxMiniMaxMusic3Runtime
    yield

HIDDEN = 32
LM_FFN = 64
VOCAB = contract.AUDIO_CODE_OFFSET + contract.SEMANTIC_VOCAB_SIZE + 1

LM_CONFIG = {
    "hidden_size": HIDDEN,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "intermediate_size": LM_FFN,
    "vocab_size": VOCAB,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
    "tie_word_embeddings": False,
}
DEPTH_CONFIG = {
    "hidden_size": HIDDEN,
    "num_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 24,
    "audio_vocab_size": 1024,
    "num_codebooks": 8,
    "max_position_embeddings": 16,
}
CONDITION_CONFIG = {
    "condition_hidden_dim": HIDDEN,
    "num_condition_layers": 8,
    "out_dim": 12,
    "input_sampling_rate": 24000,
    "input_hop_length": 960,
    "output_sampling_rate": 44100,
    "output_hop_length": 512,
}
DIT_CONFIG = {
    "in_channels": 128,
    "condition_dim": 12,
    "num_layers": 2,
    "num_attention_heads": 2,
    "attention_head_dim": 16,
    "ff_inner_dim": 32,
    "rotary_dim": 8,
    "fourier_embedding_dim": 16,
}
VOCODER_CONFIG = {
    "latent_channels": 128,
    "decoder_input_dim": 8,
    "decoder_hidden_dim": 32,
    "upsampling_ratios": [8, 8, 4, 2],
    "sampling_rate": 44100,
}


class _FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    """Produces the checkpoint's structure tokens around a few text ids."""

    def encode(self, text):
        # The seven template tokens in order (IM_START, CAPTION_START, CAPTION_END,
        # LYRICS_START, LYRICS_END, IM_END, AUDIO_START) around a few text ids.
        t = list(contract.TEMPLATE_TOKEN_IDS)
        body = [100 + (ord(ch) % 50) for ch in text[:10]]
        return _FakeEncoding(t[:2] + body + t[2:4] + body[:10] + t[4:])


def _rand(rng, *shape, scale=0.2):
    return mx.array((rng.standard_normal(shape) * scale).astype(np.float32))


def _lm_tensors(rng):
    t = {"model.embed_tokens.weight": _rand(rng, VOCAB, HIDDEN, scale=1.0), "model.norm.weight": _rand(rng, HIDDEN) + 1}
    t["lm_head.weight"] = _rand(rng, VOCAB, HIDDEN, scale=1.0)
    for i in range(LM_CONFIG["num_hidden_layers"]):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = _rand(rng, HIDDEN) + 1
        t[p + "post_attention_layernorm.weight"] = _rand(rng, HIDDEN) + 1
        t[p + "self_attn.q_proj.weight"] = _rand(rng, 32, HIDDEN)
        t[p + "self_attn.k_proj.weight"] = _rand(rng, 16, HIDDEN)
        t[p + "self_attn.v_proj.weight"] = _rand(rng, 16, HIDDEN)
        t[p + "self_attn.o_proj.weight"] = _rand(rng, HIDDEN, 32)
        t[p + "self_attn.q_norm.weight"] = _rand(rng, 8) + 1
        t[p + "self_attn.k_norm.weight"] = _rand(rng, 8) + 1
        t[p + "mlp.gate_proj.weight"] = _rand(rng, LM_FFN, HIDDEN)
        t[p + "mlp.up_proj.weight"] = _rand(rng, LM_FFN, HIDDEN)
        t[p + "mlp.down_proj.weight"] = _rand(rng, HIDDEN, LM_FFN)
    return {k: v.astype(mx.bfloat16) for k, v in t.items()}


def _depth_tensors(rng):
    t = {
        "audio_embeddings.weight": _rand(rng, 7 * 1024, HIDDEN, scale=1.0),
        "projection.weight": _rand(rng, HIDDEN, HIDDEN),
        "pos_embedding.weight": _rand(rng, 16, HIDDEN),
        "norm.weight": _rand(rng, HIDDEN) + 1,
    }
    for i in range(DEPTH_CONFIG["num_layers"]):
        p = f"layers.{i}."
        for name in ("to_q", "to_k", "to_v", "to_out"):
            t[p + f"attn.{name}.weight"] = _rand(rng, HIDDEN, HIDDEN)
        t[p + "input_layernorm.weight"] = _rand(rng, HIDDEN) + 1
        t[p + "post_attention_layernorm.weight"] = _rand(rng, HIDDEN) + 1
        t[p + "gate_proj.weight"] = _rand(rng, 24, HIDDEN)
        t[p + "up_proj.weight"] = _rand(rng, 24, HIDDEN)
        t[p + "down_proj.weight"] = _rand(rng, HIDDEN, 24)
    for i in range(7):
        t[f"audio_heads.{i}.weight"] = _rand(rng, 1024, HIDDEN, scale=1.0)
    return {k: v.astype(mx.bfloat16) for k, v in t.items()}


def _condition_tensors(rng):
    return {
        "layer_weight_logits": _rand(rng, 8, scale=1.0),
        "layer_scale": mx.array([1.3], dtype=mx.float32),
        "proj.weight": _rand(rng, 12, HIDDEN, 3),
        "proj.bias": _rand(rng, 12),
    }


def _dit_tensors(rng):
    c = 2 * 128 + 12
    inner = 32
    t = {
        "time_proj.weight": _rand(rng, 8, 1, scale=3.0),
        "time_embed.linear_1.weight": _rand(rng, inner, 16),
        "time_embed.linear_1.bias": _rand(rng, inner),
        "time_embed.linear_2.weight": _rand(rng, inner, inner),
        "time_embed.linear_2.bias": _rand(rng, inner),
        "preprocess_conv.weight": _rand(rng, c, c, 1, scale=0.05),
        "proj_in.weight": _rand(rng, inner, c, scale=0.05),
        "proj_out.weight": _rand(rng, 128, inner),
        "postprocess_conv.weight": _rand(rng, 128, 128, 1, scale=0.05),
    }
    for i in range(2):
        p = f"transformer_blocks.{i}."
        for name in ("to_q", "to_k", "to_v"):
            t[p + f"attn.{name}.weight"] = _rand(rng, inner, inner)
        t[p + "attn.to_out.0.weight"] = _rand(rng, inner, inner)
        t[p + "norm1.weight"] = _rand(rng, inner) + 1
        t[p + "norm1.bias"] = _rand(rng, inner)
        t[p + "norm2.weight"] = _rand(rng, inner) + 1
        t[p + "norm2.bias"] = _rand(rng, inner)
        t[p + "ff_in.weight"] = _rand(rng, 64, inner)
        t[p + "ff_in.bias"] = _rand(rng, 64)
        t[p + "ff_out.weight"] = _rand(rng, inner, 32)
        t[p + "ff_out.bias"] = _rand(rng, inner)
    return t


def _weight_norm(t, rng, name, v_shape):
    t[name + ".weight_v"] = _rand(rng, *v_shape, scale=0.3)
    t[name + ".weight_g"] = mx.abs(_rand(rng, v_shape[0], 1, 1, scale=1.0)) + 0.1


def _vocoder_tensors(rng):
    t = {"dec_in_proj.weight": _rand(rng, 8, 64, 1), "dec_in_proj.bias": _rand(rng, 8)}
    _weight_norm(t, rng, "conv_in", (32, 8, 7))
    t["conv_in.bias"] = _rand(rng, 32)
    dims = [32, 16, 8, 4, 2]
    for b, stride in enumerate([8, 8, 4, 2]):
        p = f"blocks.{b}."
        cin, cout = dims[b], dims[b + 1]
        t[p + "snake1.alpha"] = mx.abs(_rand(rng, 1, cin, 1)) + 0.5
        _weight_norm(t, rng, p + "conv_t1", (cin, cout, 2 * stride))
        t[p + "conv_t1.bias"] = _rand(rng, cout)
        for r in (1, 2, 3):
            q = p + f"res_unit{r}."
            t[q + "snake1.alpha"] = mx.abs(_rand(rng, 1, cout, 1)) + 0.5
            t[q + "snake2.alpha"] = mx.abs(_rand(rng, 1, cout, 1)) + 0.5
            _weight_norm(t, rng, q + "conv1", (cout, cout, 7))
            t[q + "conv1.bias"] = _rand(rng, cout)
            _weight_norm(t, rng, q + "conv2", (cout, cout, 1))
            t[q + "conv2.bias"] = _rand(rng, cout)
    t["snake_out.alpha"] = mx.abs(_rand(rng, 1, 2, 1)) + 0.5
    _weight_norm(t, rng, "conv_out", (1, 2, 7))
    t["conv_out.bias"] = _rand(rng, 1)
    return t


def write_tiny_snapshot(root: Path, seed: int = 0, mutate=None) -> Path:
    rng = np.random.default_rng(seed)
    parts = {
        "language_model": (LM_CONFIG, _lm_tensors(rng), "model.safetensors"),
        "rvq_depth_decoder": (DEPTH_CONFIG, _depth_tensors(rng), "diffusion_pytorch_model.safetensors"),
        "condition_encoder": (CONDITION_CONFIG, _condition_tensors(rng), "diffusion_pytorch_model.safetensors"),
        "transformer": (DIT_CONFIG, _dit_tensors(rng), "diffusion_pytorch_model.safetensors"),
        "vocoder": (VOCODER_CONFIG, _vocoder_tensors(rng), "diffusion_pytorch_model.safetensors"),
    }
    for component, (config, tensors, filename) in parts.items():
        if mutate is not None:
            mutate(component, tensors)
        folder = root / component
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(config))
        mx.save_safetensors(str(folder / filename), tensors)
    (root / "tokenizer").mkdir(exist_ok=True)
    return root


@pytest.fixture(scope="module")
def tiny_snapshot(tmp_path_factory):
    return write_tiny_snapshot(tmp_path_factory.mktemp("mm3-tiny"))


def _runtime(snapshot, **options):
    # Tests inspect the loaded networks, so they ask for resident mode: the default
    # ("auto") resolves to staged on a machine with little memory.
    options.setdefault("memory_mode", "resident")
    return MlxMiniMaxMusic3Runtime(snapshot, tokenizer=FakeTokenizer(), **options)


@pytest.fixture(scope="module")
def tiny_runtime(tiny_snapshot):
    rt = _runtime(tiny_snapshot)
    rt.load()
    return rt


def _settings(**kw):
    base = dict(duration_s=2.0, seed=11, fm_steps=2)
    base.update(kw)
    return contract.MiniMaxMusic3Settings(**base)


# --- nearest resampling ---------------------------------------------------------------

# Expected indices produced by torch.nn.functional.interpolate(mode="nearest") on CPU
# (torch 2.12, float32 input). The listed (in, out, dst) positions are ones where float64
# arithmetic gives a different index.
NEAREST_FLOAT32_SENSITIVE = {
    (32, 110): {55: 15},
    (48, 165): {55: 15, 110: 31},
    (60, 206): {103: 30},
    (64, 220): {55: 15, 110: 31},
    (80, 275): {55: 15, 110: 31, 220: 63},
    (82, 282): {141: 40},
}


def test_nearest_indices_shortcuts_and_bounds():
    nearest = contract.nearest_source_indices
    assert nearest(7, 7) == list(range(7))
    assert nearest(5, 10) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    idx = np.array(nearest(200, 689))
    assert idx[0] == 0 and idx[-1] == 199 and np.all(np.diff(idx) >= 0)
    # Every source frame is used 3 or 4 times at the 25 Hz -> 86.13 Hz ratio.
    counts = np.bincount(idx, minlength=200)
    assert set(counts.tolist()) <= {3, 4}


def test_nearest_indices_use_float32_arithmetic():
    for (size_in, size_out), expected in NEAREST_FLOAT32_SENSITIVE.items():
        got = contract.nearest_source_indices(size_in, size_out)
        for dst, src in expected.items():
            assert got[dst] == src, (size_in, size_out, dst)
    assert NEAREST_FLOAT32_SENSITIVE, "no float32-sensitive cases recorded"


# --- language model and depth decoder caches -----------------------------------------


def _tiny_lm():
    mx.random.seed(3)
    model = models.GlobalLM(LM_CONFIG, loading.HEAD_ROWS)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


# GPU float32 GEMMs run at TF32 precision by default in MLX 0.31 (MLX_ENABLE_TF32=1;
# ~7e-4 relative error measured on Apple silicon), so equivalence is checked twice: exactly on the
# CPU stream (true float32) and on the GPU with a TF32-sized tolerance. Both catch
# indexing/position bugs, which produce O(0.1-1) differences.
DEVICE_TOLERANCES = [("cpu", 1e-5), ("gpu", 5e-3)]


@pytest.mark.parametrize("device,tolerance", DEVICE_TOLERANCES)
def test_lm_incremental_cache_matches_full_pass(device, tolerance):
    with mx.stream(getattr(mx, device)):
        lm = _tiny_lm()
        embeds = mx.random.normal((2, 23, HIDDEN), key=mx.random.key(1))
        full = lm(embeds, lm.new_cache(23))

        cache = lm.new_cache(40)
        pieces = [lm(embeds[:, :9], cache)]
        for t in range(9, 23):
            pieces.append(lm(embeds[:, t:t + 1], cache))
        incremental = mx.concatenate(pieces, axis=1)
        assert cache[0].length == 23
        assert float(mx.max(mx.abs(full - incremental))) < tolerance

        # Chunked prefill (several multi-token chunks after a cached prefix) is the same too.
        cache = lm.new_cache(40)
        chunked = mx.concatenate([lm(embeds[:, a:a + 5], cache) for a in range(0, 23, 5)], axis=1)
        assert float(mx.max(mx.abs(full - chunked))) < tolerance


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_rope_single_step_batch_rows(device):
    # Guards the MLX 0.31.2 mx.fast.rope bug (batch > 1, one step): every row must match
    # the same rows rotated as part of a longer sequence.
    with mx.stream(getattr(mx, device)):
        x = mx.random.normal((3, 4, 6, 8), key=mx.random.key(7))
        full = models.rope(x, 8, 1e6, 0)
        step = models.rope(mx.contiguous(x[:, :, 5:6]), 8, 1e6, 5)
        assert float(mx.max(mx.abs(full[:, :, 5:6] - step))) < 1e-5


def test_lm_cache_actually_attends_to_history():
    # A cache that dropped history would still return finite values; this shows it does not.
    lm = _tiny_lm()
    embeds = mx.random.normal((2, 6, HIDDEN), key=mx.random.key(2))
    with_history = lm(embeds, lm.new_cache(6))[:, -1]
    alone = lm(embeds[:, -1:], lm.new_cache(1))[:, -1]
    assert float(mx.max(mx.abs(with_history - alone))) > 1e-3


def test_kv_buffer_overflow_is_loud():
    buffer = models.KVBuffer(3)
    k = mx.zeros((1, 1, 2, 4))
    buffer.append(k, k)
    with pytest.raises(RuntimeError):
        buffer.append(k, k)


@pytest.mark.parametrize("device,tolerance", DEVICE_TOLERANCES)
def test_depth_incremental_cache_matches_full_pass(device, tolerance):
    with mx.stream(getattr(mx, device)):
        mx.random.seed(4)
        depth = models.DepthDecoder(DEPTH_CONFIG)
        mx.eval(depth.parameters())
        x = mx.random.normal((2, 8, HIDDEN), key=mx.random.key(5))
        full = depth(x, 0, depth.new_cache())
        cache = depth.new_cache()
        steps = [depth(x[:, :2], 0, cache)]
        for p in range(2, 8):
            steps.append(depth(x[:, p:p + 1], p, cache))
        incremental = mx.concatenate(steps, axis=1)
        assert float(mx.max(mx.abs(full - incremental))) < tolerance
        # Positions matter: the same input at another position gives another state.
        shifted = depth(x[:, :1], 3, depth.new_cache())
        assert float(mx.max(mx.abs(shifted - full[:, :1]))) > 1e-2


# --- vocoder weights and layouts ------------------------------------------------------


def test_weight_norm_folding():
    rng = np.random.default_rng(0)
    v = rng.standard_normal((5, 3, 7)).astype(np.float32)
    g = rng.uniform(0.5, 2.0, (5, 1, 1)).astype(np.float32)
    folded = np.array(loading.fold_weight_norm(mx.array(g), mx.array(v)))
    expected = g * v / np.sqrt((v**2).sum(axis=(1, 2), keepdims=True))
    np.testing.assert_allclose(folded, expected, rtol=1e-5, atol=1e-6)
    # Each output filter has norm g (not norm(v)): the parametrization is really applied.
    np.testing.assert_allclose(np.sqrt((folded**2).sum(axis=(1, 2))), g[:, 0, 0], rtol=1e-5)


def _torch_conv_transpose1d_reference(x, w, b, stride, padding):
    """Direct numpy statement of torch ConvTranspose1d: x (C_in, L), w (C_in, C_out, K)."""

    c_in, length = x.shape
    _, c_out, k = w.shape
    full = np.zeros((c_out, (length - 1) * stride + k), dtype=np.float64)
    for i in range(length):
        full[:, i * stride:i * stride + k] += np.einsum("c,cok->ok", x[:, i], w)
    out = full[:, padding:full.shape[1] - padding]
    return out + b[:, None]


def _torch_conv1d_reference(x, w, b, padding, dilation):
    c_in, length = x.shape
    c_out, _, k = w.shape
    xp = np.pad(x, ((0, 0), (padding, padding)))
    out_len = length + 2 * padding - dilation * (k - 1)
    out = np.zeros((c_out, out_len))
    for t in range(out_len):
        taps = xp[:, t:t + dilation * (k - 1) + 1:dilation]  # (C_in, K)
        out[:, t] = np.einsum("oik,ik->o", w, taps)
    return out + b[:, None]


@pytest.mark.parametrize("stride", [8, 4, 2])
def test_transposed_conv_layout_matches_torch_semantics(stride):
    rng = np.random.default_rng(stride)
    x = rng.standard_normal((6, 11)).astype(np.float32)
    w = rng.standard_normal((6, 4, 2 * stride)).astype(np.float32)  # torch (in, out, k)
    b = rng.standard_normal(4).astype(np.float32)
    padding = int(np.ceil(stride / 2))
    expected = _torch_conv_transpose1d_reference(x, w, b, stride, padding)
    layer = nn.ConvTranspose1d(6, 4, 2 * stride, stride=stride, padding=padding)
    layer.weight = loading._conv_transpose_weight(mx.array(w))
    layer.bias = mx.array(b)
    with mx.stream(mx.cpu):  # true float32 (the GPU default is TF32, see DEVICE_TOLERANCES)
        got = np.array(layer(mx.array(x.T)[None]))[0].T
    assert got.shape == expected.shape == (4, 11 * stride)
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_dilated_conv_layout_matches_torch_semantics():
    rng = np.random.default_rng(9)
    x = rng.standard_normal((5, 40)).astype(np.float32)
    w = rng.standard_normal((3, 5, 7)).astype(np.float32)  # torch (out, in, k)
    b = rng.standard_normal(3).astype(np.float32)
    expected = _torch_conv1d_reference(x, w, b, padding=9, dilation=3)
    layer = nn.Conv1d(5, 3, 7, dilation=3, padding=9)
    layer.weight = loading._conv_weight(mx.array(w))
    layer.bias = mx.array(b)
    with mx.stream(mx.cpu):
        got = np.array(layer(mx.array(x.T)[None]))[0].T
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_vocoder_hop_and_channel_split(tiny_runtime):
    vocoder = tiny_runtime._vocoder
    assert vocoder.hop == contract.LATENT_HOP_SAMPLES
    latents = mx.random.normal((1, 9, 128), key=mx.random.key(0))
    wave = vocoder(latents)
    assert wave.shape == (2, 9 * 512)
    # Left channel depends only on latent channels 0..63.
    bumped = mx.concatenate([latents[..., :64], latents[..., 64:] + 1.0], axis=-1)
    wave2 = vocoder(bumped)
    assert float(mx.max(mx.abs(wave2[0] - wave[0]))) == 0.0
    assert float(mx.max(mx.abs(wave2[1] - wave[1]))) > 0.0


# --- loader ---------------------------------------------------------------------------


def test_loader_keeps_only_sampleable_head_rows(tiny_snapshot, tiny_runtime):
    head = tiny_runtime._lm.head.weight
    source = mx.load(str(tiny_snapshot / "language_model" / "model.safetensors"))["lm_head.weight"]
    assert head.shape == (contract.SEMANTIC_VOCAB_SIZE + 1, HIDDEN)
    off = contract.AUDIO_CODE_OFFSET
    assert mx.array_equal(head[:-1], source[off:off + contract.SEMANTIC_VOCAB_SIZE])
    assert mx.array_equal(head[-1], source[contract.AUDIO_END_TOKEN_ID])


def test_loader_fails_on_missing_tensor(tmp_path):
    def drop(component, tensors):
        if component == "transformer":
            tensors.pop("transformer_blocks.1.ff_out.bias")

    snapshot = write_tiny_snapshot(tmp_path / "broken", mutate=drop)
    with pytest.raises(ValueError):
        loading.load_flow_transformer(snapshot, mx.float32)


def test_condition_encoder_matches_numpy_statement(tiny_runtime):
    enc = tiny_runtime._condition
    rng = np.random.default_rng(1)
    frames = 32  # a length where the rational/float64 nearest rule differs from the reference's float32 one
    h = rng.standard_normal((1, frames, 8 * HIDDEN)).astype(np.float32)
    got = np.array(enc(mx.array(h)))
    weights = np.exp(np.array(enc.layer_weight_logits))
    weights = weights / weights.sum()
    mixed = (h.reshape(1, frames, 8, HIDDEN) * weights[None, None, :, None]).sum(2) * float(enc.layer_scale[0])
    w = np.array(enc.proj.weight)  # (out, k, in)
    padded = np.pad(mixed[0], ((1, 1), (0, 0)))
    conv = np.stack([np.einsum("oki,ki->o", w, padded[t:t + 3]) for t in range(frames)]) + np.array(enc.proj.bias)
    idx = contract.nearest_source_indices(frames, contract.latent_length_for_frames(frames))
    np.testing.assert_allclose(got[0], conv[idx], rtol=1e-4, atol=1e-4)


# --- generation -----------------------------------------------------------------------


def test_generate_shapes_and_result_fields(tiny_runtime):
    result = tiny_runtime.generate("calm piano", "[verse]\nla la", _settings())
    assert result.audio.dtype == np.float32
    assert result.audio.shape == (2, contract.expected_samples(50))
    assert result.frames == 50 and not result.ended_by_end_token
    assert np.isfinite(result.audio).all() and np.abs(result.audio).max() <= 1.0
    for key in ("load", "ar", "flow", "vocoder", "total"):
        assert key in result.timings
    assert result.runtime == "mlx" and result.device == "gpu" and result.sample_rate == 44100
    assert result.details["windows"] == 1 and result.details["seed"] == 11
    assert result.prompt_tokens == 27


@pytest.mark.parametrize("frames", [1, 199, 200, 201, 333])
def test_window_stitching_length(tiny_runtime, frames):
    # Mid-frame duration: contract.frames_for_duration truncates float products, and
    # 201 / 25 * 25 == 200.99999999999997 would give 200 frames.
    seconds = (frames + 0.5) / contract.FRAME_RATE_HZ
    result = tiny_runtime.generate("x", None, _settings(duration_s=seconds, fm_steps=1))
    assert result.frames == frames
    assert result.audio.shape == (2, contract.expected_samples(frames))
    assert result.details["windows"] == len(contract.plan_windows(frames))


def test_seed_determinism(tiny_runtime):
    a = tiny_runtime.generate("x", "y", _settings(seed=5))
    b = tiny_runtime.generate("x", "y", _settings(seed=5))
    c = tiny_runtime.generate("x", "y", _settings(seed=6))
    assert np.array_equal(a.audio, b.audio)
    assert not np.array_equal(a.audio, c.audio)


def test_seed_none_draws_and_reports_a_seed(tiny_runtime):
    result = tiny_runtime.generate("x", "y", _settings(seed=None, duration_s=0.4))
    assert result.details["seed_drawn"] is True
    again = tiny_runtime.generate("x", "y", _settings(seed=result.details["seed"], duration_s=0.4))
    assert np.array_equal(result.audio, again.audio)


@pytest.fixture
def flat_head_runtime(tiny_snapshot):
    """A runtime whose LM head is all zeros: every semantic/end logit ties, so the guided
    conditional top-k keeps every row and the end token is finite exactly when unmasked."""

    rt = _runtime(tiny_snapshot)
    rt.load()
    rt._lm.head.weight = mx.zeros_like(rt._lm.head.weight)
    return rt


def _scripted_sampler(monkeypatch, *, end_when_allowed: bool, log: list):
    """Semantic draws: the end token whenever it is unmasked (if asked), else code 7."""

    real = runtime_mod._sample_top_k

    def sampler(logits, top_k, key):
        if logits.shape[-1] == loading.HEAD_ROWS:
            end_allowed = bool(mx.isfinite(logits[loading.END_INDEX]).item())
            log.append(end_allowed)
            return mx.array(loading.END_INDEX if (end_allowed and end_when_allowed) else 7)
        return real(logits, top_k, key)

    monkeypatch.setattr(runtime_mod, "_sample_top_k", sampler)


def test_end_token_masked_for_the_requested_duration(flat_head_runtime, monkeypatch):
    log: list = []
    _scripted_sampler(monkeypatch, end_when_allowed=True, log=log)
    result = flat_head_runtime.generate("x", "y", _settings(duration_s=1.0))
    # The requested duration is the length: the end token is masked on every draw
    # (0..25: the non-emitted first step plus 25 frames), so the sampler never gets to end.
    assert result.ended_by_end_token is False
    assert result.frames == 25
    assert log == [False] * 26


def test_default_min_frames_keeps_the_first_frame(flat_head_runtime, monkeypatch):
    # contract: with allow_early_end, min_frames is 1, so the end token is masked on
    # decode steps 0 and 1 and the earliest possible ending leaves one frame.
    log: list = []
    _scripted_sampler(monkeypatch, end_when_allowed=True, log=log)
    result = flat_head_runtime.generate("x", "y", _settings(duration_s=1.0, allow_early_end=True))
    assert log[:3] == [False, False, True]
    assert result.ended_by_end_token and result.frames == 1


def test_max_frames_caps_generation(flat_head_runtime, monkeypatch):
    log: list = []
    _scripted_sampler(monkeypatch, end_when_allowed=False, log=log)
    result = flat_head_runtime.generate("x", "y", _settings(duration_s=1.0, allow_early_end=True))
    assert result.frames == 25 and result.ended_by_end_token is False
    assert len(log) == 26  # the non-emitted first draw + 25 frames, no speculative extra draw
    assert log[:2] == [False, False] and all(log[2:])  # default min_frames = 1 masks steps 0 and 1


def test_temperature_scales_guided_logits(tiny_runtime, monkeypatch):
    seen = {}
    real = runtime_mod._sample_top_k

    def sampler(logits, top_k, key):
        if logits.shape[-1] == loading.HEAD_ROWS and "first" not in seen:
            seen["first"] = np.array(logits)
        return real(logits, top_k, key)

    monkeypatch.setattr(runtime_mod, "_sample_top_k", sampler)
    tiny_runtime.generate("x", "y", _settings(duration_s=0.2))
    base = seen.pop("first")
    tiny_runtime.generate("x", "y", _settings(duration_s=0.2, ar_temperature=2.0))
    halved = seen.pop("first")
    finite = np.isfinite(base)
    # Guided restriction to the conditional top-50; ids tied with the 50th value stay (contract rule).
    assert contract.AR_GUIDANCE_TOP_K <= finite.sum() < 2 * contract.AR_GUIDANCE_TOP_K
    np.testing.assert_allclose(halved[finite], base[finite] / 2.0, rtol=1e-6)


def test_staged_matches_resident(tiny_snapshot, tiny_runtime):
    staged = _runtime(tiny_snapshot, memory_mode="staged")
    staged.load()
    assert staged.describe()["resident_components"] == []
    settings = _settings(seed=21, duration_s=9.0, fm_steps=2)
    a = tiny_runtime.generate("x", "y", settings)
    b = staged.generate("x", "y", settings)
    assert a.details["windows"] == 2
    assert np.array_equal(a.audio, b.audio)
    assert staged.describe()["resident_components"] == []
    assert b.timings["load"] > 0 and a.timings["load"] == 0


def test_prefill_chunking_does_not_change_output(tiny_snapshot, tiny_runtime):
    chunked = _runtime(tiny_snapshot, prefill_chunk=4)
    chunked.load()
    settings = _settings(seed=3, duration_s=0.6)
    a = tiny_runtime.generate("a caption long enough", "y", settings)
    b = chunked.generate("a caption long enough", "y", settings)
    assert np.allclose(a.audio, b.audio, atol=2e-3)


def _nan_snapshot(tmp_path, component, tensor):
    def poison(name, tensors):
        if name == component:
            value = tensors[tensor]
            tensors[tensor] = mx.full(value.shape, mx.nan, dtype=value.dtype)

    return write_tiny_snapshot(tmp_path / component, mutate=poison)


@pytest.mark.parametrize(
    "component,tensor,stage",
    [
        ("language_model", "model.layers.1.mlp.down_proj.weight", "autoregressive"),
        ("transformer", "transformer_blocks.0.ff_out.weight", "flow-matching"),
        ("vocoder", "conv_out.bias", "vocoder"),
    ],
)
def test_non_finite_values_raise_with_stage_and_dtype(tmp_path, component, tensor, stage):
    rt = _runtime(_nan_snapshot(tmp_path, component, tensor))
    with pytest.raises(contract.NumericalError, match=stage) as info:
        rt.generate("x", "y", _settings(duration_s=0.4, fm_steps=1))
    assert "dtype" in str(info.value)


def test_quantized_lm_loads_and_generates(tiny_snapshot):
    # MLX supports group sizes 32/64/128; the tiny hidden size is 32.
    rt = _runtime(tiny_snapshot, lm_bits=8, lm_group_size=32)
    rt.load()
    assert isinstance(rt._lm.layers[0].gate_proj, nn.QuantizedLinear)
    assert not isinstance(rt._lm.head, nn.QuantizedLinear)
    result = rt.generate("x", "y", _settings(duration_s=0.4, fm_steps=1))
    assert np.isfinite(result.audio).all()
    assert result.details["lm_quantization"].startswith("8-bit")


def test_options_and_dtypes_are_validated(tiny_snapshot):
    with pytest.raises(TypeError):
        MlxMiniMaxMusic3Runtime(tiny_snapshot, devise="gpu")
    with pytest.raises(ValueError):
        MlxMiniMaxMusic3Runtime(tiny_snapshot, memory_mode="lazy")
    with pytest.raises(ValueError):
        MlxMiniMaxMusic3Runtime(tiny_snapshot, dtype="int8")
    rt = MlxMiniMaxMusic3Runtime(tiny_snapshot, dtype="float32")
    assert set(rt.dtypes.values()) == {"float32"}
    assert runtime_mod.resolve_dtypes("auto") == runtime_mod.AUTO_DTYPES


def test_flow_schedule_matches_reference_grid():
    times, increments = runtime_mod.flow_schedule(30)
    assert times[0] == 0.0 and abs(times[-1] - 29 / 30) < 1e-6
    assert abs(float(times[-1] + increments[-1]) - 1.0) < 1e-7
    np.testing.assert_allclose(increments, 1 / 30, rtol=1e-4)


def test_runtime_module_imports_no_torch_stack():
    import subprocess
    import sys

    code = (
        "import sys; import abstractmusic.runtimes.minimax_music3.mlx_runtime as m; "
        "bad=[n for n in ('torch','transformers','diffusers','mlx_lm') if n in sys.modules]; print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_two_vector_gemv_kernel_matches_matmul():
    from abstractmusic.runtimes.minimax_music3 import mlx_kernels

    rng = np.random.default_rng(0)
    w = mx.array(rng.standard_normal((300, 256)).astype(np.float32) * 0.05).astype(mx.bfloat16)
    x = mx.array(rng.standard_normal((2, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
    layer = mlx_kernels.DecodeLinear(256, 300)
    layer.weight = w
    # On Apple silicon the self-test must pass and the kernel must be the path taken;
    # a kernel that silently fell back to matmul would make this test vacuous.
    assert mlx_kernels.ensure_checked() == {"enabled": True, "reason": "self-test passed"}
    assert mlx_kernels.kernel_applies(x, w)
    direct = mlx_kernels.gemv2(x.reshape(2, 256), w).astype(mx.float32)
    exact2 = (x.reshape(2, 256).astype(mx.float32) @ w.astype(mx.float32).T)
    tail_ulp = mx.maximum(mx.abs(exact2), 1e-3) * 2.0**-7
    assert bool(mx.all(mx.abs(direct - exact2) <= tail_ulp).item())  # all 300 rows, incl. the partial group
    got = layer(x).astype(mx.float32)
    exact = (x.astype(mx.float32) @ w.astype(mx.float32).T)
    assert got.shape == (2, 1, 300)
    # bf16 output rounding only (float32 accumulation): within 1 bf16 ulp of the exact value.
    ulp = mx.maximum(mx.abs(exact), 1e-3) * 2.0**-7
    assert bool(mx.all(mx.abs(got - exact) <= ulp).item())
    # The rows are not mixed up: row 1 of the output depends only on row 1 of the input.
    x2 = mx.concatenate([x[:1], x[1:] * 0], axis=0)
    assert float(mx.max(mx.abs(layer(x2)[1]))) == 0.0
    # Inputs it must not take: 1 row, other dtypes.
    assert not mlx_kernels.kernel_applies(x[:1], w)
    assert not mlx_kernels.kernel_applies(x.astype(mx.float32), w)


def test_prompt_too_long_propagates(tiny_runtime):
    class LongTokenizer(FakeTokenizer):
        def encode(self, text):
            t = list(contract.TEMPLATE_TOKEN_IDS)
            return _FakeEncoding(t[:2] + [100] * (contract.MAX_PROMPT_TOKENS + 5) + t[2:])

    tiny_runtime._tokenizer, saved = LongTokenizer(), tiny_runtime._tokenizer
    try:
        with pytest.raises(contract.PromptTooLongError):
            tiny_runtime.generate("x", "y", _settings())
    finally:
        tiny_runtime._tokenizer = saved


def test_recorded_codes_match_frames_and_feedback(tiny_snapshot, monkeypatch):
    rt = _runtime(tiny_snapshot, record_codes=True)
    rt.load()
    result = rt.generate("x", "y", _settings(duration_s=0.4, fm_steps=1))
    codes = np.array(result.details["codes"])
    assert codes.shape == (result.frames, 8)
    assert codes[:, 0].max() < contract.SEMANTIC_VOCAB_SIZE and codes[:, 1:].max() < 1024
    # Same seed without recording gives the same audio: recording does not perturb sampling.
    plain = _runtime(tiny_snapshot)
    plain.load()
    assert np.array_equal(plain.generate("x", "y", _settings(duration_s=0.4, fm_steps=1)).audio,
                          result.audio)


def _forced_end_sampler(monkeypatch, end_at_step: int, log: list):
    """Semantic draw: code 3 until decode step `end_at_step`, then the end token."""

    real = runtime_mod._sample_top_k

    def sampler(logits, top_k, key):
        if logits.shape[-1] == loading.HEAD_ROWS:
            log.append(len(log))
            return mx.array(loading.END_INDEX if len(log) - 1 == end_at_step else 3)
        return real(logits, top_k, key)

    monkeypatch.setattr(runtime_mod, "_sample_top_k", sampler)


@pytest.mark.parametrize("end_at_step", [0, 1, 2, 5])
def test_end_token_at_step_gives_step_minus_one_frames(flat_head_runtime, monkeypatch, end_at_step):
    # Step 0 emits no frame: an end token at step s leaves s - 1 frames; s in {0, 1} is no audio.
    log: list = []
    _forced_end_sampler(monkeypatch, end_at_step, log)
    settings = _settings(duration_s=2.0, allow_early_end=True)
    if end_at_step <= 1:
        with pytest.raises(contract.NoAudioGeneratedError):
            flat_head_runtime.generate("x", "y", settings)
        return
    result = flat_head_runtime.generate("x", "y", settings)
    assert result.ended_by_end_token and result.frames == end_at_step - 1


@pytest.mark.parametrize("max_frames", [1, 2, 5])
def test_max_frames_runs_max_frames_plus_one_steps(flat_head_runtime, monkeypatch, max_frames):
    log: list = []
    _forced_end_sampler(monkeypatch, 10_000, log)
    seconds = (max_frames + 0.5) / contract.FRAME_RATE_HZ
    result = flat_head_runtime.generate("x", "y", _settings(duration_s=seconds, allow_early_end=True))
    assert result.frames == max_frames and len(log) == max_frames + 1


def test_top_k_keeps_every_tied_candidate():
    logits = mx.concatenate([mx.zeros((80,)), mx.full((100,), -5.0)])
    keys = mx.random.split(mx.random.key(0), 2000)
    draws = {int(runtime_mod._sample_top_k(logits, 50, keys[i]).item()) for i in range(2000)}
    assert draws <= set(range(80)) and len(draws) > 50


class _Recorder:
    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, *args):
        self.calls.append([mx.array(a) for a in args])
        return self.inner(*args)


def test_overlap_blend_restore_and_carry(tiny_snapshot):
    rt = _runtime(tiny_snapshot)
    rt.load()
    rt._dit, rt._vocoder = _Recorder(rt._dit), _Recorder(rt._vocoder)
    steps = 3
    rt.generate("x", "y", _settings(seed=4, duration_s=12.0, fm_steps=steps))
    windows = [c[0] for c in rt._vocoder.calls]  # decoded latents per window, (1, L, 128)
    assert len(windows) == len(contract.plan_windows(300))
    ov = contract.OVERLAP_LATENTS
    times, _ = runtime_mod.flow_schedule(steps)
    for k in range(1, len(windows)):
        prev = windows[k - 1]
        start, end = contract.carry_span(prev.shape[1])
        carry = prev[:, start:end]
        # (a) the decoded window starts with exactly the previous window's carry (post-restore).
        assert mx.array_equal(windows[k][:, :ov], carry[:, :ov])
        # (b) every DiT call of window k sees the blend toward that carry on [:ov], and the
        # conditioning there is the previous window's spliced conditioning [345:517).
        calls = rt._dit.calls[k * steps:(k + 1) * steps]
        first_latents = calls[0][0][0:1]  # step 0, t = 0: pure noise prompt on [:ov]
        for i, (latents, t, cond) in enumerate(calls):
            expected = (1 - (1 - 1e-6) * float(times[i])) * first_latents[:, :ov] + float(times[i]) * carry[:, :ov]
            assert float(mx.max(mx.abs(latents[0:1, :ov] - expected))) < 1e-5
            assert float(mx.max(mx.abs(cond[1]))) == 0.0  # unconditional row: zeros of the spliced shape
        prev_cond = rt._dit.calls[(k - 1) * steps][2][0:1]
        assert mx.array_equal(calls[0][2][0:1, :ov], prev_cond[:, start:start + ov])



# --- direct semantic invariants (no second implementation needed) ----------------------


def test_semantic_guidance_direction_and_restriction():
    settings = contract.MiniMaxMusic3Settings()
    n = loading.HEAD_ROWS
    cond = np.full(n, -10.0, dtype=np.float32)
    unc = np.full(n, -10.0, dtype=np.float32)
    cond[0], unc[0] = 3.0, 0.0  # the conditional branch prefers id 0
    cond[1], unc[1] = 0.0, 4.0  # the unconditional branch prefers id 1
    guided = np.array(runtime_mod._guide_semantic(mx.array(np.stack([cond, unc])), settings, True))
    # uncond + 1.5 * (cond - uncond): id 0 -> 4.5, id 1 -> -2.0 (a swapped formula gives -1.5 and 6.0)
    assert guided[0] == pytest.approx(4.5) and guided[1] == pytest.approx(-2.0)
    assert int(np.argmax(guided)) == 0
    # The end token is masked when not allowed, even when both branches prefer it.
    cond[loading.END_INDEX] = unc[loading.END_INDEX] = 50.0
    masked = np.array(runtime_mod._guide_semantic(mx.array(np.stack([cond, unc])), settings, False))
    assert masked[loading.END_INDEX] == -np.inf and int(np.argmax(masked)) == 0
    # Ids outside the conditional top-50 are excluded even if guidance would favour them.
    cond2 = np.arange(n, dtype=np.float32) / n
    unc2 = cond2.copy()
    unc2[0] = -100.0  # guidance pushes id 0 up: 1.5 * (0 + 100) - 100 = 50
    g2 = np.array(runtime_mod._guide_semantic(mx.array(np.stack([cond2, unc2])), settings, True))
    assert g2[0] == -np.inf and np.isfinite(g2).sum() == 50


def test_depth_guidance_direction():
    head = np.zeros((2, 1024), dtype=np.float32)
    head[0, 3], head[1, 3] = 2.0, 0.0  # conditional prefers 3
    head[0, 9], head[1, 9] = 0.0, 3.0  # unconditional prefers 9
    g = np.array(runtime_mod._guide_depth(mx.array(head), 1.5, 1.0))
    assert g[3] == pytest.approx(3.0) and g[9] == pytest.approx(-1.5) and int(np.argmax(g)) == 3
    assert np.array(runtime_mod._guide_depth(mx.array(head), 1.5, 2.0))[3] == pytest.approx(1.5)


def test_flow_guidance_direction(tiny_snapshot, monkeypatch):
    rt = _runtime(tiny_snapshot)
    rt.load()
    real = rt._dit

    class StubDiT:
        in_channels, dtype = real.in_channels, real.dtype

        def __call__(self, latents, t, condition):
            # conditional row velocity 1, unconditional row velocity 0
            return mx.concatenate([mx.ones_like(latents[:1]), mx.zeros_like(latents[1:])], axis=0)

    decoded = []
    vocoder = rt._vocoder

    class Recorder:
        def __getattr__(self, name):
            return getattr(vocoder, name)

        def __call__(self, latents):
            decoded.append(np.array(latents))
            return vocoder(latents)

    rt._dit, rt._vocoder = StubDiT(), Recorder()
    monkeypatch.setattr(runtime_mod, "_window_noise", lambda key, shape: mx.zeros(shape))
    rt.generate("x", "y", _settings(duration_s=1.0, fm_steps=3))
    # v = v_uncond + 1.7 * (v_cond - v_uncond) = 1.7 per step; the increments sum to 1.
    np.testing.assert_allclose(decoded[0], 1.7, rtol=1e-6)


class _Proxy:
    """Delegates to a network and records calls."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, *args):
        out = self.inner(*args)
        mx.eval(out)
        self.calls.append(([mx.array(a) if isinstance(a, mx.array) else a for a in args], out))
        return out


def test_feedback_embedding_offsets_frame_rows_and_depth_positions(tiny_snapshot, monkeypatch):
    rt = _runtime(tiny_snapshot, record_codes=True)
    rt.load()
    lm, depth = _Proxy(rt._lm), _Proxy(rt._depth)
    rt._lm, rt._depth = lm, depth
    code = 5  # every residual codebook also draws 5: without the per-codebook offsets they collide

    def sampler(logits, top_k, key):
        return mx.array(code, dtype=mx.int32)

    monkeypatch.setattr(runtime_mod, "_sample_top_k", sampler)
    frames = 6
    hiddens, ended, info = rt._autoregressive(
        contract.encode_prompt(FakeTokenizer(), "x", "y"),
        _settings(duration_s=(frames + 0.5) / 25),
        mx.random.key(0),
        None,
    )
    assert np.array(info["codes"]).tolist() == [[code] * 8] * frames
    embed = rt._lm.inner.embed_tokens.weight
    table = rt._depth.inner.audio_embeddings.weight
    expected = (embed[code + contract.AUDIO_CODE_OFFSET] + sum(table[code + j * 1024] for j in range(7))) * 8**-0.5
    lm_calls = lm.calls  # [prefill, feedback after step 0, feedback after step 1, ...]
    assert len(lm_calls) == frames + 1
    for args, _ in lm_calls[1:]:
        fed = args[0]
        assert fed.shape == (2, 1, HIDDEN)
        assert float(mx.max(mx.abs(fed[0, 0] - expected))) < 1e-6 and float(mx.max(mx.abs(fed[1, 0] - expected))) < 1e-6
    # Frame k's first HIDDEN values: the conditional row of the LM state that predicted it.
    for k in range(frames):
        state = lm_calls[k + 1][1][:, -1]
        assert float(mx.max(mx.abs(hiddens[0, k, :HIDDEN] - state[0]))) == 0.0
        assert float(mx.max(mx.abs(hiddens[0, k, :HIDDEN] - state[1]))) > 1e-3
    # Depth decoder positions: [LM state, semantic] at 0-1, then c1..c6 at 2..7, every frame.
    starts = [args[1] for args, _ in depth.calls]
    assert starts == [0, 2, 3, 4, 5, 6, 7] * (frames + 1)
    # Its second input position is the projected LM embedding of the offset semantic code.
    first = depth.calls[0][0][0]
    semantic = rt._depth.inner.projection(embed[code + contract.AUDIO_CODE_OFFSET])
    assert float(mx.max(mx.abs(first[0, 1] - semantic))) < 1e-6


def test_crop_sides_with_asymmetric_window_content(tiny_snapshot):
    rt = _runtime(tiny_snapshot)
    rt.load()
    seen = []

    class RampVocoder:
        def __call__(self, latents):
            n = latents.shape[1] * contract.LATENT_HOP_SAMPLES
            index = len(seen)
            seen.append(n)
            ramp = mx.arange(n, dtype=mx.float32) / 1e6 + 0.5 * index  # sample position + window id
            return mx.stack([ramp, -ramp])

    rt._vocoder = RampVocoder()
    frames = 350  # windows at 0, 100, 200: the middle one is cropped on both sides
    result = rt.generate("x", "y", _settings(duration_s=(frames + 0.5) / 25, fm_steps=1))
    windows = contract.plan_windows(frames)
    pieces = []
    for w, n in zip(windows, seen):
        ramp = np.arange(n, dtype=np.float32) / np.float32(1e6) + np.float32(0.5 * w.index)
        pieces.append(ramp[w.crop_left_samples:n - w.crop_right_samples])
    expected = np.clip(np.concatenate(pieces), -1, 1)
    assert len(windows) == 3 and windows[0].crop_left_samples == 0 and windows[1].crop_left_samples != windows[1].crop_right_samples
    np.testing.assert_array_equal(result.audio[0], expected)
    np.testing.assert_array_equal(result.audio[1], -expected)


def test_vocoder_pairs_fold_transposed_conv_per_input_channel():
    rng = np.random.default_rng(5)
    v_t = rng.standard_normal((6, 4, 16)).astype(np.float32)  # ConvTranspose1d (in=6, out=4, k=16)
    g_t = rng.uniform(0.5, 2.0, (6, 1, 1)).astype(np.float32)  # one gain per INPUT channel
    v_c = rng.standard_normal((4, 3, 7)).astype(np.float32)  # Conv1d (out=4, in=3, k=7)
    g_c = rng.uniform(0.5, 2.0, (4, 1, 1)).astype(np.float32)
    pairs = dict(loading.vocoder_pairs({
        "blocks.0.conv_t1.weight_v": mx.array(v_t), "blocks.0.conv_t1.weight_g": mx.array(g_t),
        "blocks.0.res_unit1.conv1.weight_v": mx.array(v_c), "blocks.0.res_unit1.conv1.weight_g": mx.array(g_c),
    }))
    fold_t = g_t * v_t / np.sqrt((v_t**2).sum(axis=(1, 2), keepdims=True))
    fold_c = g_c * v_c / np.sqrt((v_c**2).sum(axis=(1, 2), keepdims=True))
    np.testing.assert_allclose(np.array(pairs["blocks.0.conv_t1.weight"]), fold_t.transpose(1, 2, 0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.array(pairs["blocks.0.res_unit1.conv1.weight"]), fold_c.transpose(0, 2, 1), rtol=1e-5, atol=1e-6)


def _silu(x):
    return x / (1 + np.exp(-x))


@pytest.fixture(scope="module")
def f32_runtime(tiny_snapshot):
    rt = _runtime(tiny_snapshot, dtype="float32")
    rt.load()
    return rt


def test_time_embedding_fourier_order(f32_runtime):
    emb = f32_runtime._dit.time_embed
    t = 0.3
    w = np.array(emb.fourier_weight)[:, 0].astype(np.float64)
    angles = 2 * np.pi * t * w
    features = np.concatenate([np.cos(angles), np.sin(angles)])  # cos first
    l1w, l1b = np.array(emb.linear_1.weight), np.array(emb.linear_1.bias)
    l2w, l2b = np.array(emb.linear_2.weight), np.array(emb.linear_2.bias)
    expected = l2w @ _silu(l1w @ features + l1b) + l2b
    with mx.stream(mx.cpu):
        got = np.array(emb(mx.array([t])))[0]
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


def test_flow_block_feed_forward_value_then_gate(f32_runtime):
    block = f32_runtime._dit.blocks[0]
    saved = block.attn.to_out.weight
    block.attn.to_out.weight = mx.zeros_like(saved)  # isolate the feed-forward branch
    try:
        rng = np.random.default_rng(2)
        x = rng.standard_normal((1, 5, 32)).astype(np.float32)
        with mx.stream(mx.cpu):
            got = np.array(block(mx.array(x)))
    finally:
        block.attn.to_out.weight = saved
    n2w, n2b = np.array(block.norm2.weight), np.array(block.norm2.bias)
    h = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * n2w + n2b
    proj = h @ np.array(block.ff_in.weight).T + np.array(block.ff_in.bias)
    value, gate = proj[..., :32], proj[..., 32:]  # first half is the value, second the gate
    expected = x + (value * _silu(gate)) @ np.array(block.ff_out.weight).T + np.array(block.ff_out.bias)
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


# --- dtype policy, kernel fallback, quantization, failure recovery, concurrency ----------


def test_single_dtype_keeps_condition_and_vocoder_float32(tiny_snapshot):
    rt = MlxMiniMaxMusic3Runtime(tiny_snapshot, dtype="float16")
    assert rt.dtypes == {"lm": "float16", "depth": "float16", "condition": "float32", "dit": "float16", "vocoder": "float32"}
    assert set(rt.dtype_promotions) == {"condition", "vocoder"}
    assert "dtype_promotions" in rt.describe()
    assert MlxMiniMaxMusic3Runtime(tiny_snapshot, dtype="float32").dtype_promotions == {}


@pytest.mark.parametrize("vocoder_dtype,reason", [("float16", "NaN"), ("bfloat16", "dB")])
def test_explicit_half_vocoder_is_refused_up_front(tiny_snapshot, vocoder_dtype, reason):
    with pytest.raises(ValueError, match=reason):
        MlxMiniMaxMusic3Runtime(tiny_snapshot, dtype={"vocoder": vocoder_dtype})
    ok = MlxMiniMaxMusic3Runtime(tiny_snapshot, dtype={"dit": "float16", "lm": "float32"})
    assert ok.dtypes["dit"] == "float16" and ok.dtypes["vocoder"] == "float32"


def test_lm_bits_4_is_refused_with_reason(tiny_snapshot):
    with pytest.raises(ValueError, match="21%"):
        MlxMiniMaxMusic3Runtime(tiny_snapshot, lm_bits=4)
    with pytest.raises(ValueError):
        MlxMiniMaxMusic3Runtime(tiny_snapshot, lm_bits=6)


@pytest.mark.parametrize("failure", ["unavailable", "wrong"])
def test_kernel_self_test_falls_back_to_matmul(tiny_snapshot, monkeypatch, failure):
    from abstractmusic.runtimes.minimax_music3 import mlx_kernels

    monkeypatch.setattr(mlx_kernels, "_STATUS", None)
    if failure == "unavailable":
        def broken():
            raise AttributeError("module 'mlx.core.fast' has no attribute 'metal_kernel'")
        monkeypatch.setattr(mlx_kernels, "_get_kernel", broken)
    else:
        monkeypatch.setattr(mlx_kernels, "gemv2", lambda x, w: mx.zeros((2, w.shape[0]), dtype=mx.bfloat16))
    rt = _runtime(tiny_snapshot)
    rt.load()
    status = rt.describe()["decode_kernel"]
    assert status["enabled"] is False and ("raised" in status["reason"] if failure == "unavailable" else "mismatch" in status["reason"])
    x = mx.ones((2, 1, HIDDEN), dtype=mx.bfloat16)
    assert not mlx_kernels.kernel_applies(x, rt._lm.layers[0].self_attn.q_proj.weight.astype(mx.bfloat16))
    result = rt.generate("x", "y", _settings(duration_s=0.4, fm_steps=1))
    assert np.isfinite(result.audio).all() and result.details["decode_kernel"]["enabled"] is False


class _Boom(RuntimeError):
    pass


@pytest.mark.parametrize("stage", ["ar", "flow"])
def test_staged_failure_releases_and_runtime_stays_usable(tiny_snapshot, monkeypatch, stage):
    rt = _runtime(tiny_snapshot, memory_mode="staged")
    rt.load()
    settings = _settings(seed=9, duration_s=0.4, fm_steps=1)
    with monkeypatch.context() as m:
        if stage == "ar":
            def explode(logits, top_k, key):
                raise _Boom("sampler failed")
            m.setattr(runtime_mod, "_sample_top_k", explode)
        else:
            def explode(key, shape):
                raise _Boom("noise failed")
            m.setattr(runtime_mod, "_window_noise", explode)
        with pytest.raises(_Boom):
            rt.generate("x", "y", settings)
        assert rt.describe()["resident_components"] == []
    again = rt.generate("x", "y", settings)
    fresh = _runtime(tiny_snapshot, memory_mode="staged")
    assert np.array_equal(again.audio, fresh.generate("x", "y", settings).audio)
    assert rt.describe()["resident_components"] == []


def test_resident_failure_leaves_runtime_usable(tiny_runtime, monkeypatch):
    settings = _settings(seed=9, duration_s=0.4, fm_steps=1)
    before = tiny_runtime.generate("x", "y", settings)
    with monkeypatch.context() as m:
        m.setattr(runtime_mod, "_window_noise", lambda key, shape: (_ for _ in ()).throw(_Boom("noise")))
        with pytest.raises(_Boom):
            tiny_runtime.generate("x", "y", settings)
    assert np.array_equal(tiny_runtime.generate("x", "y", settings).audio, before.audio)


def test_concurrent_calls_on_one_instance_are_refused(tiny_snapshot, monkeypatch):
    import threading

    rt = _runtime(tiny_snapshot)
    rt.load()
    entered, release = threading.Event(), threading.Event()
    real = runtime_mod._sample_top_k

    def blocking(logits, top_k, key):
        if not entered.is_set():
            entered.set()
            release.wait(30)
        return real(logits, top_k, key)

    monkeypatch.setattr(runtime_mod, "_sample_top_k", blocking)
    outcome = {}

    def worker():
        try:
            outcome["result"] = rt.generate("x", "y", _settings(duration_s=0.4, fm_steps=1))
        except BaseException as e:  # pragma: no cover - reported below
            outcome["error"] = e

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert entered.wait(30)
        for call in (lambda: rt.generate("x", "y", _settings()), rt.load, rt.unload):
            with pytest.raises(RuntimeError, match="not thread-safe"):
                call()
    finally:
        release.set()
        thread.join(60)
    assert "error" not in outcome and outcome["result"].frames == 10
    rt.generate("x", "y", _settings(duration_s=0.4, fm_steps=1))  # usable afterwards


# --- memory mode resolution -------------------------------------------------------------


@pytest.mark.parametrize(
    "gib,expected",
    [(16, "staged"), (32, "staged"), (36, "staged"), (47.9, "staged"), (48, "resident"), (64, "resident"), (128, "resident")],
)
def test_auto_memory_mode_threshold(gib, expected):
    mode, reason = runtime_mod.resolve_memory_mode("auto", int(gib * 2**30), "injected")
    assert mode == expected and reason.startswith("auto:") and "injected" in reason


def test_explicit_memory_mode_is_kept_and_unknown_memory_is_staged(monkeypatch):
    assert runtime_mod.resolve_memory_mode("resident", 8 * 2**30) == ("resident", "requested")
    assert runtime_mod.resolve_memory_mode("staged", 512 * 2**30) == ("staged", "requested")
    monkeypatch.setattr(runtime_mod, "_machine_memory_bytes", lambda: (None, "unknown"))
    mode, reason = runtime_mod.resolve_memory_mode("auto")
    assert mode == "staged" and "unknown" in reason


@pytest.mark.parametrize("gib,expected", [(32, "staged"), (96, "resident")])
def test_constructor_default_is_auto_and_reports_why(tiny_snapshot, monkeypatch, gib, expected):
    monkeypatch.setattr(runtime_mod, "_machine_memory_bytes", lambda: (gib * 2**30, "injected size"))
    # Built directly, without the helper's explicit mode: this test is about the default.
    rt = MlxMiniMaxMusic3Runtime(tiny_snapshot, tokenizer=FakeTokenizer())
    assert rt.memory_mode == expected and rt.memory_mode_requested == "auto"
    info = rt.describe()
    assert info["memory_mode"] == expected and f"{gib} GiB" in info["memory_mode_reason"]
    result = rt.generate("x", "y", _settings(duration_s=0.4, fm_steps=1))
    assert result.details["memory_mode"] == expected and result.details["memory_mode_requested"] == "auto"
    assert "injected size" in result.details["memory_mode_reason"]
    resident = rt.describe()["resident_components"]
    assert (resident == []) if expected == "staged" else (len(resident) == 5)


def test_machine_memory_falls_back_to_system_ram(monkeypatch):
    def broken():
        raise RuntimeError("no device info")

    monkeypatch.setattr(mx, "device_info", broken, raising=False)
    monkeypatch.setattr(mx.metal, "device_info", broken, raising=False)
    size, source = runtime_mod._machine_memory_bytes()
    assert size and size > 2**30 and "system RAM" in source


# --- positions beyond the config's max_position_embeddings (10240) -------------------------


@pytest.mark.parametrize("offset", [0, 10_239, 10_240, 13_999])
def test_rope_far_positions_match_closed_form(offset):
    # A legal request reaches 5,000 prompt tokens + 9,001 decode steps; rotary angles are
    # computed from the position, never read from a table sized by the config.
    rng = np.random.default_rng(offset)
    x = rng.standard_normal((2, 3, 2, 8)).astype(np.float32)
    with mx.stream(mx.cpu):
        got = np.array(models.rope(mx.array(x), 8, 1e6, offset))
    inv = 1.0 / (1e6 ** (np.arange(0, 8, 2, dtype=np.float64) / 8))
    pos = np.arange(offset, offset + 2, dtype=np.float64)
    ang = np.concatenate([np.outer(pos, inv)] * 2, axis=-1)
    rot = np.concatenate([-x[..., 4:], x[..., :4]], axis=-1)
    expected = x * np.cos(ang) + rot * np.sin(ang)
    np.testing.assert_allclose(got, expected, rtol=2e-4, atol=2e-4)


def test_cached_decode_beyond_10240_positions_matches_full_pass():
    with mx.stream(mx.cpu):
        lm = _tiny_lm()
        total = 10_260
        embeds = mx.random.normal((2, total, HIDDEN), key=mx.random.key(11)) * 0.5
        full = lm(embeds, lm.new_cache(total))[:, -20:]
        cache = lm.new_cache(total)
        lm(embeds[:, : total - 20], cache)
        steps = mx.concatenate([lm(embeds[:, t:t + 1], cache) for t in range(total - 20, total)], axis=1)
        assert cache[0].length == total
        assert float(mx.max(mx.abs(full - steps))) < 1e-4


def test_kernel_status_reports_cpu_default_device_as_not_used(tiny_runtime):
    on_metal = bool(mx.metal.is_available())
    assert tiny_runtime.describe()["decode_kernel"]["enabled"] is on_metal  # self-test passed, GPU default
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        report = tiny_runtime.describe()["decode_kernel"]
        assert report["enabled"] is False and "not used" in report["reason"] and "cpu" in report["reason"].lower()
    finally:
        mx.set_default_device(previous)
    assert tiny_runtime.describe()["decode_kernel"]["enabled"] is on_metal


# --- end-token probability trace -----------------------------------------------------------


def test_end_probability_definition():
    n = loading.HEAD_ROWS
    guided = np.full(n, -np.inf, dtype=np.float32)
    guided[:3] = [1.0, 0.0, 0.0]
    guided[loading.END_INDEX] = 1.0
    p = float(runtime_mod.end_token_probability(mx.array(guided), 50).item())
    e = np.exp([1.0, 0.0, 0.0, 1.0])
    assert p == pytest.approx(e[3] / e.sum(), rel=1e-6)
    guided[loading.END_INDEX] = -np.inf  # outside the conditional top-k: probability 0
    assert float(runtime_mod.end_token_probability(mx.array(guided), 50).item()) == 0.0
    # The final top-k applies too: the end token at the 4th place of a top-3 is out.
    guided[loading.END_INDEX] = -1.0
    assert float(runtime_mod.end_token_probability(mx.array(guided), 3).item()) == 0.0


def test_end_probability_trace_does_not_change_sampling(flat_head_runtime, monkeypatch):
    # Flat head: the end token ties with every semantic row, so sampling from the
    # "end allowed" logits instead of the masked ones would change the codes.
    settings = _settings(seed=13, duration_s=1.0, fm_steps=1)
    recorded = flat_head_runtime.generate("x", "y", settings)
    monkeypatch.setattr(runtime_mod, "_RECORD_END_PROBABILITY", False)
    plain = flat_head_runtime.generate("x", "y", settings)
    assert np.array_equal(recorded.audio, plain.audio)
    trace = recorded.details["end_token_probability"]
    assert len(trace) == recorded.frames == 25
    assert all(p == pytest.approx(1 / loading.HEAD_ROWS, abs=1e-4) for p in trace)
    assert recorded.details["end_signal_frame"] is None and recorded.details["end_signal_s"] is None


class _EndFromStep:
    """LM proxy whose head favours the end token (both rows) from decode step `step` on."""

    def __init__(self, lm, step):
        self.lm, self.step, self.calls = lm, step, 0

    def __getattr__(self, name):
        return getattr(self.lm, name)

    def __call__(self, *args):
        return self.lm(*args)

    def head(self, last):
        logits = self.lm.head(last).astype(mx.float32)
        index = self.calls
        self.calls += 1
        if index >= self.step:
            bump = mx.zeros((loading.HEAD_ROWS,)).at[loading.END_INDEX].add(20.0)
            logits = logits + bump
        return logits


@pytest.mark.parametrize("k", [0, 7, 24])
def test_end_signal_frame_is_first_dominant_frame(tiny_snapshot, k):
    rt = _runtime(tiny_snapshot)
    rt.load()
    rt._lm.head.weight = mx.zeros_like(rt._lm.head.weight)
    rt._lm = _EndFromStep(rt._lm, k + 1)  # frame k is emitted by decode step k + 1
    result = rt.generate("x", "y", _settings(duration_s=1.0, fm_steps=1))
    trace = result.details["end_token_probability"]
    assert result.frames == 25 and len(trace) == 25 and not result.ended_by_end_token  # forced length holds
    assert all(p < 0.01 for p in trace[:k]) and all(p > 0.99 for p in trace[k:])
    assert result.details["end_signal_frame"] == k
    assert result.details["end_signal_s"] == pytest.approx(k / contract.FRAME_RATE_HZ)


def test_end_trace_with_allow_early_end_stops_at_the_end(tiny_snapshot):
    rt = _runtime(tiny_snapshot)
    rt.load()
    rt._lm.head.weight = mx.zeros_like(rt._lm.head.weight)
    rt._lm = _EndFromStep(rt._lm, 9)  # end dominant from decode step 9 (would-be frame 8)
    result = rt.generate("x", "y", _settings(duration_s=1.0, fm_steps=1, allow_early_end=True))
    assert result.ended_by_end_token and result.frames == 8
    assert len(result.details["end_token_probability"]) == 8 and result.details["end_signal_frame"] is None


def test_end_signal_uses_unrounded_probabilities():
    # 0.49996 rounds to 0.5 in the recorded list, but it is below the threshold.
    assert runtime_mod.end_signal_index([0.1, 0.49996, 0.5, 0.9]) == 2
    assert runtime_mod.end_signal_index([0.49999]) is None
    assert runtime_mod.end_signal_index([]) is None


def test_lm_attention_matches_numpy_statement():
    # One Qwen3 attention layer written out in numpy: per-head RMS norm on q and k (eps 1e-6,
    # non-trivial weights) BEFORE half-split rotary over the full head dim (theta 1e6), GQA
    # where KV head j serves query heads 2j and 2j+1, causal softmax, output projection.
    rng = np.random.default_rng(21)
    attn = models._LMAttention(HIDDEN, 4, 2, 8, 1e-6, 1_000_000.0)
    params = {
        "q": rng.standard_normal((32, HIDDEN)) * 0.3, "k": rng.standard_normal((16, HIDDEN)) * 0.3,
        "v": rng.standard_normal((16, HIDDEN)) * 0.3, "o": rng.standard_normal((HIDDEN, 32)) * 0.3,
        "qn": 1.0 + 0.5 * rng.standard_normal(8), "kn": 1.0 + 0.5 * rng.standard_normal(8),
    }
    params = {k: v.astype(np.float32) for k, v in params.items()}
    attn.q_proj.weight, attn.k_proj.weight = mx.array(params["q"]), mx.array(params["k"])
    attn.v_proj.weight, attn.o_proj.weight = mx.array(params["v"]), mx.array(params["o"])
    attn.q_norm.weight, attn.k_norm.weight = mx.array(params["qn"]), mx.array(params["kn"])
    x = rng.standard_normal((2, 5, HIDDEN)).astype(np.float32)
    with mx.stream(mx.cpu):
        got = np.array(attn(mx.array(x), models.KVBuffer(5), "causal"))

    x64 = x.astype(np.float64)
    def heads(w, n):
        return (x64 @ w.T).reshape(2, 5, n, 8)
    def rms(t, w):
        return t / np.sqrt((t**2).mean(-1, keepdims=True) + 1e-6) * w
    def rotate(t):
        inv = 1.0 / (1e6 ** (np.arange(0, 8, 2) / 8))
        ang = np.concatenate([np.outer(np.arange(5), inv)] * 2, axis=-1)[None, :, None, :]
        return t * np.cos(ang) + np.concatenate([-t[..., 4:], t[..., :4]], -1) * np.sin(ang)
    q = rotate(rms(heads(params["q"], 4), params["qn"]))
    k = rotate(rms(heads(params["k"], 2), params["kn"]))
    v = heads(params["v"], 2)
    k, v = np.repeat(k, 2, axis=2), np.repeat(v, 2, axis=2)  # KV head j -> query heads 2j, 2j+1
    scores = np.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(8)
    scores = np.where(np.tril(np.ones((5, 5), bool)), scores, -np.inf)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    out = np.einsum("bhqk,bkhd->bqhd", weights, v).reshape(2, 5, 32) @ params["o"].T
    np.testing.assert_allclose(got, out, rtol=1e-4, atol=1e-5)


# --- pre-quantized packages (mlx_package) -----------------------------------------------

_TINY_RECIPE = {
    "language_model": [(r"q_proj$", 4, 32), (r"^embed_tokens$", 8, 32), (r"^layers\.", 8, 32)],
    "transformer": [(r"^blocks\.", 8, 32)],
}


@pytest.fixture(scope="module")
def tiny_package(tmp_path_factory):
    from abstractmusic.runtimes.minimax_music3 import mlx_package

    source = write_tiny_snapshot(tmp_path_factory.mktemp("mm3-pkg-source"))
    (source / "tokenizer" / "tokenizer.json").write_text("{}")
    (source / "LICENSE").write_text("licence text")
    out = tmp_path_factory.mktemp("mm3-pkg") / "package"
    report = mlx_package.save_package(source, out, _TINY_RECIPE, recipe_name="tiny-mixed", source_revision="abc")
    return source, out, report


def test_a_package_loads_the_same_parameters_as_quantizing_the_source_at_load(tiny_package):
    from mlx.utils import tree_flatten

    from abstractmusic.runtimes.minimax_music3 import mlx_loading, mlx_package

    source, out, report = tiny_package
    assert report["components"]["language_model"]["modules"] == {"4-bit group 32": 2, "8-bit group 32": 13}
    assert mlx_loading.package_info(source) is None and mlx_loading.package_info(out)["recipe"] == "tiny-mixed"
    pairs = (
        (mlx_loading.load_language_model(source, mx.bfloat16, quantize=mlx_package.rule_from("language_model", _TINY_RECIPE["language_model"])),
         mlx_loading.load_language_model(out, mx.float32)),  # the dtype argument is not read for a package
        (mlx_loading.load_flow_transformer(source, mx.bfloat16, quantize=mlx_package.rule_from("transformer", _TINY_RECIPE["transformer"])),
         mlx_loading.load_flow_transformer(out, mx.float32)),
    )
    for at_load, packaged in pairs:
        a, b = dict(tree_flatten(at_load.parameters())), dict(tree_flatten(packaged.parameters()))
        assert a.keys() == b.keys()
        for name in a:
            assert a[name].dtype == b[name].dtype and bool(mx.array_equal(a[name], b[name])), name
    lm = pairs[0][1]
    assert lm.layers[0].self_attn.q_proj.bits == 4 and lm.layers[0].gate_proj.bits == 8
    assert isinstance(lm.embed_tokens, nn.QuantizedEmbedding) and not isinstance(lm.head, nn.QuantizedLinear)
    flow = pairs[1][1]
    assert isinstance(flow.blocks[0].ff_in, nn.QuantizedLinear) and flow.dtype == mx.bfloat16
    # The other components are the published files, byte for byte.
    for name in ("rvq_depth_decoder", "condition_encoder", "vocoder"):
        file = "diffusion_pytorch_model.safetensors"
        assert (out / name / file).read_bytes() == (source / name / file).read_bytes()
    assert (out / "LICENSE").read_text() == "licence text"


def test_a_package_generates_and_reports_its_recipe(tiny_package):
    _source, out, _report = tiny_package
    rt = _runtime(out)
    result = rt.generate("x", "y", _settings(duration_s=0.4, fm_steps=1, seed=3))
    again = rt.generate("x", "y", _settings(duration_s=0.4, fm_steps=1, seed=3))
    assert np.isfinite(result.audio).all() and np.array_equal(result.audio, again.audio)
    label = result.details["lm_quantization"]
    assert label.startswith("package tiny-mixed: language model 4-bit group 32, 8-bit group 32; flow transformer 8-bit group 32")
    assert rt.describe()["lm_quantization"] == label


def test_a_package_refuses_settings_it_cannot_honour(tiny_package, tmp_path):
    from abstractmusic.runtimes.minimax_music3 import mlx_package

    source, out, _report = tiny_package
    with pytest.raises(ValueError, match="lm_bits=8 does not apply to the pre-quantized package"):
        _runtime(out, lm_bits=8)
    with pytest.raises(ValueError, match="computes in bfloat16"):
        _runtime(out, dtype="float32")
    _runtime(out, dtype="bfloat16")  # the stored dtype, named explicitly, is accepted
    with pytest.raises(ValueError, match="already a package"):
        mlx_package.save_package(out, tmp_path / "again", _TINY_RECIPE, recipe_name="x")
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "file").write_text("x")
    with pytest.raises(FileExistsError, match="nothing was written"):
        mlx_package.save_package(source, tmp_path / "busy", _TINY_RECIPE, recipe_name="x")


def test_a_package_from_another_format_or_with_unreadable_tensors_fails_by_name(tiny_package, tmp_path):
    import shutil

    from abstractmusic.runtimes.minimax_music3 import mlx_loading

    _source, out, _report = tiny_package
    broken = tmp_path / "broken"
    shutil.copytree(out, broken)
    path = broken / "language_model" / "model.safetensors"
    tensors = dict(mx.load(str(path)))
    tensors["layers.0.gate_proj.weight"] = tensors["layers.0.gate_proj.weight"][:, :7]  # 7 bits: no such width
    mx.save_safetensors(str(path), tensors)
    with pytest.raises(ValueError, match=r"tensor layers\.0\.gate_proj\.weight is not readable"):
        mlx_loading.load_language_model(broken, mx.bfloat16)
    config_path = broken / "language_model" / "config.json"
    config = json.loads(config_path.read_text())
    config[mlx_loading.PACKAGE_KEY]["format"] = 99
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="written by another version"):
        _runtime(broken)


def _held_bytes(module):
    """The bytes of a module's arrays from each array's own size and dtype."""
    from mlx.utils import tree_flatten

    return sum(int(a.size) * int(a.dtype.size) for _, a in tree_flatten(module.parameters()))


@pytest.mark.parametrize("options", [{}, {"lm_bits": 8, "lm_group_size": 32}], ids=["bf16", "lm-8bit"])
def test_describe_reports_the_bytes_of_the_weights_each_resident_component_holds(tiny_snapshot, options):
    rt = _runtime(tiny_snapshot, **options)
    rt.load()
    info = rt.describe()
    modules = dict(rt._resident_modules())
    assert set(info["parameter_bytes"]) == set(info["resident_components"]) == set(modules)
    for name, module in modules.items():
        assert info["parameter_bytes"][name] == _held_bytes(module) > 0
    if options:  # the quantized language model counts its packed weights, scales and biases
        from mlx.utils import tree_flatten

        names = {k.rsplit(".", 1)[-1] for k, _ in tree_flatten(modules["language_model"].parameters())}
        assert {"scales", "biases"} <= names
    rt.unload()
    assert rt.describe()["parameter_bytes"] == {}


def test_the_backend_tests_fake_runtime_reports_exactly_the_real_describe_keys(tiny_snapshot):
    """The fake MiniMax runtime of the backend tests cannot claim a field the real one lacks."""
    from test_minimax_music3_backend import _ResidentRuntime, contract as backend_contract  # noqa: F401

    rt = _runtime(tiny_snapshot)
    rt.load()
    fake = _ResidentRuntime(tiny_snapshot, memory_mode="resident")
    fake._loaded = True
    assert set(fake.describe()) == set(rt.describe())
