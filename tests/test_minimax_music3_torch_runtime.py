"""Unit tests for the AbstractMusic-owned MiniMax Music 3 torch runtime.

Tiny random checkpoints written in the published layout (configs + safetensors), CPU only,
no real weights and no reference-implementation import. Every check is built so that
removing the behaviour it guards makes it fail.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from abstractmusic.runtimes.minimax_music3 import contract

# torch and the runtime modules are bound by the `_runtime_modules` fixture, never at import:
# collecting this file must import no model runtime (tests/test_availability.py checks sys.modules).
torch = save_file = DepthDecoder = GlobalLanguageModel = fold_weight_norm = None
TorchMiniMaxMusic3Runtime = flow_schedule = guided_semantic_distribution = resolve_dtypes = None


@pytest.fixture(scope="module", autouse=True)
def _runtime_modules():
    global torch, save_file, DepthDecoder, GlobalLanguageModel, fold_weight_norm
    global TorchMiniMaxMusic3Runtime, flow_schedule, guided_semantic_distribution, resolve_dtypes
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from abstractmusic.runtimes.minimax_music3.torch_modules import DepthDecoder, GlobalLanguageModel, fold_weight_norm
    from abstractmusic.runtimes.minimax_music3.torch_runtime import (
        TorchMiniMaxMusic3Runtime,
        flow_schedule,
        guided_semantic_distribution,
        resolve_dtypes,
    )


def _inference(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.inference_mode():
            return fn(*args, **kwargs)

    return wrapper

H = 32
VOCAB = contract.AUDIO_CODE_OFFSET + contract.SEMANTIC_VOCAB_SIZE + 5
CONFIGS: Dict[str, Dict] = {
    "language_model": {
        "hidden_size": H,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 48,
        "rope_parameters": {"rope_theta": 1_000_000, "rope_type": "default"},
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB,
        "max_position_embeddings": 8,  # rotary positions must be computed past this
    },
    "rvq_depth_decoder": {
        "hidden_size": H,
        "num_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 40,
        "audio_vocab_size": 1024,
        "num_codebooks": 8,
        "max_position_embeddings": 16,
    },
    "condition_encoder": {
        "condition_hidden_dim": H,
        "num_condition_layers": 8,
        "out_dim": 24,
        "input_sampling_rate": 24000,
        "input_hop_length": 960,
        "output_sampling_rate": 44100,
        "output_hop_length": 512,
    },
    "transformer": {
        "in_channels": 8,
        "condition_dim": 24,
        "num_layers": 2,
        "num_attention_heads": 2,
        "attention_head_dim": 16,
        "ff_inner_dim": 40,
        "rotary_dim": 8,
        "fourier_embedding_dim": 16,
    },
    "vocoder": {
        "latent_channels": 8,
        "decoder_input_dim": 16,
        "decoder_hidden_dim": 32,
        "upsampling_ratios": [8, 8, 4, 2],
        "sampling_rate": 44100,
    },
}
PROMPT_IDS = [151644, 151671] + list(range(1000, 1020)) + [151672, 151673] + list(range(2000, 2010)) + [151674, 151645, 151669]


class FakeTokenizer:
    """Returns fixed ids carrying the checkpoint's structure tokens."""

    class _Encoding:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text):
        return self._Encoding(list(PROMPT_IDS))


def _checkpoint_tensors(seed: int = 0) -> Dict[str, Dict[str, "torch.Tensor"]]:
    """Random tensors under the published key names and shapes (the checkpoint spec)."""

    g = torch.Generator().manual_seed(seed)

    def w(*shape):
        fan_in = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        return torch.randn(*shape, generator=g) / math.sqrt(max(fan_in, 1))

    def ones(*shape):
        return 1.0 + 0.1 * torch.randn(*shape, generator=g)

    lm_cfg = CONFIGS["language_model"]
    nh, nkv, hd, inter = lm_cfg["num_attention_heads"], lm_cfg["num_key_value_heads"], lm_cfg["head_dim"], lm_cfg["intermediate_size"]
    lm = {"model.embed_tokens.weight": w(VOCAB, H), "model.norm.weight": ones(H), "lm_head.weight": w(VOCAB, H) * 4}
    for i in range(lm_cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        lm.update(
            {
                p + "input_layernorm.weight": ones(H),
                p + "post_attention_layernorm.weight": ones(H),
                p + "self_attn.q_proj.weight": w(nh * hd, H),
                p + "self_attn.k_proj.weight": w(nkv * hd, H),
                p + "self_attn.v_proj.weight": w(nkv * hd, H),
                p + "self_attn.o_proj.weight": w(H, nh * hd),
                p + "self_attn.q_norm.weight": ones(hd),
                p + "self_attn.k_norm.weight": ones(hd),
                p + "mlp.gate_proj.weight": w(inter, H),
                p + "mlp.up_proj.weight": w(inter, H),
                p + "mlp.down_proj.weight": w(H, inter),
            }
        )
    d_cfg = CONFIGS["rvq_depth_decoder"]
    di = d_cfg["intermediate_size"]
    depth = {
        "audio_embeddings.weight": w(1024 * 7, H),
        "projection.weight": w(H, H),
        "pos_embedding.weight": w(16, H),
        "norm.weight": ones(H),
    }
    depth.update({f"audio_heads.{k}.weight": w(1024, H) * 4 for k in range(7)})
    for i in range(d_cfg["num_layers"]):
        p = f"layers.{i}."
        depth.update(
            {
                p + "input_layernorm.weight": ones(H),
                p + "post_attention_layernorm.weight": ones(H),
                p + "attn.to_q.weight": w(H, H),
                p + "attn.to_k.weight": w(H, H),
                p + "attn.to_v.weight": w(H, H),
                p + "attn.to_out.weight": w(H, H),
                p + "gate_proj.weight": w(di, H),
                p + "up_proj.weight": w(di, H),
                p + "down_proj.weight": w(H, di),
            }
        )
    c_cfg = CONFIGS["condition_encoder"]
    cond = {
        "layer_weight_logits": 0.3 * torch.randn(8, generator=g),
        "layer_scale": ones(1),
        "proj.weight": w(c_cfg["out_dim"], H, 3),
        "proj.bias": 0.1 * torch.randn(c_cfg["out_dim"], generator=g),
    }
    t_cfg = CONFIGS["transformer"]
    C, inner, ff, fd = t_cfg["in_channels"], t_cfg["num_attention_heads"] * t_cfg["attention_head_dim"], t_cfg["ff_inner_dim"], t_cfg["fourier_embedding_dim"]
    cc = 2 * C + t_cfg["condition_dim"]
    dit = {
        "time_proj.weight": torch.randn(fd // 2, 1, generator=g),
        "time_embed.linear_1.weight": w(inner, fd),
        "time_embed.linear_1.bias": 0.1 * torch.randn(inner, generator=g),
        "time_embed.linear_2.weight": w(inner, inner),
        "time_embed.linear_2.bias": 0.1 * torch.randn(inner, generator=g),
        "preprocess_conv.weight": w(cc, cc, 1),
        "proj_in.weight": w(inner, cc),
        "proj_out.weight": w(C, inner),
        "postprocess_conv.weight": w(C, C, 1),
    }
    for i in range(t_cfg["num_layers"]):
        p = f"transformer_blocks.{i}."
        dit.update(
            {
                p + "norm1.weight": ones(inner),
                p + "norm1.bias": 0.1 * torch.randn(inner, generator=g),
                p + "attn.to_q.weight": w(inner, inner),
                p + "attn.to_k.weight": w(inner, inner),
                p + "attn.to_v.weight": w(inner, inner),
                p + "attn.to_out.0.weight": w(inner, inner),
                p + "norm2.weight": ones(inner),
                p + "norm2.bias": 0.1 * torch.randn(inner, generator=g),
                p + "ff_in.weight": w(2 * ff, inner),
                p + "ff_in.bias": 0.1 * torch.randn(2 * ff, generator=g),
                p + "ff_out.weight": w(inner, ff),
                p + "ff_out.bias": 0.1 * torch.randn(inner, generator=g),
            }
        )
    v_cfg = CONFIGS["vocoder"]
    din, dh = v_cfg["decoder_input_dim"], v_cfg["decoder_hidden_dim"]
    voc = {
        "dec_in_proj.weight": w(din, v_cfg["latent_channels"] // 2, 1),
        "dec_in_proj.bias": 0.1 * torch.randn(din, generator=g),
        "conv_in.weight_g": ones(dh, 1, 1),
        "conv_in.weight_v": w(dh, din, 7),
        "conv_in.bias": 0.1 * torch.randn(dh, generator=g),
    }
    out_dim = dh
    for i, stride in enumerate(v_cfg["upsampling_ratios"]):
        in_dim, out_dim = dh // 2**i, dh // 2 ** (i + 1)
        p = f"blocks.{i}."
        voc.update(
            {
                p + "snake1.alpha": ones(1, in_dim, 1),
                p + "conv_t1.weight_g": ones(in_dim, 1, 1),
                p + "conv_t1.weight_v": w(in_dim, out_dim, 2 * stride),
                p + "conv_t1.bias": 0.1 * torch.randn(out_dim, generator=g),
            }
        )
        for unit in (1, 2, 3):
            u = f"{p}res_unit{unit}."
            voc.update(
                {
                    u + "snake1.alpha": ones(1, out_dim, 1),
                    u + "conv1.weight_g": ones(out_dim, 1, 1),
                    u + "conv1.weight_v": w(out_dim, out_dim, 7),
                    u + "conv1.bias": 0.1 * torch.randn(out_dim, generator=g),
                    u + "snake2.alpha": ones(1, out_dim, 1),
                    u + "conv2.weight_g": ones(out_dim, 1, 1),
                    u + "conv2.weight_v": w(out_dim, out_dim, 1),
                    u + "conv2.bias": 0.1 * torch.randn(out_dim, generator=g),
                }
            )
    voc.update(
        {
            "snake_out.alpha": ones(1, out_dim, 1),
            "conv_out.weight_g": ones(1, 1, 1),
            "conv_out.weight_v": w(1, out_dim, 7),
            "conv_out.bias": 0.1 * torch.randn(1, generator=g),
        }
    )
    return {"language_model": lm, "rvq_depth_decoder": depth, "condition_encoder": cond, "transformer": dit, "vocoder": voc}


@pytest.fixture(scope="module")
def checkpoint():
    return _checkpoint_tensors()


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory, checkpoint) -> Path:
    root = tmp_path_factory.mktemp("minimax_music3_tiny")
    for name, tensors in checkpoint.items():
        folder = root / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(CONFIGS[name]))
        filename = "model.safetensors" if name == "language_model" else "diffusion_pytorch_model.safetensors"
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(folder / filename))
    (root / "tokenizer").mkdir()
    (root / "tokenizer" / "tokenizer.json").write_text("{}")
    return root


def _runtime(snapshot: Path, **options) -> "TorchMiniMaxMusic3Runtime":
    # Tests inspect the loaded networks, so they ask for resident mode: the default
    # ("auto") resolves to staged on a machine with little memory, such as a CI runner.
    options.setdefault("memory_mode", "resident")
    rt = TorchMiniMaxMusic3Runtime(snapshot, device="cpu", dtype="float32", tokenizer=FakeTokenizer(), **options)
    rt.load()
    return rt


@pytest.fixture(scope="module")
def runtime(snapshot) -> "TorchMiniMaxMusic3Runtime":
    return _runtime(snapshot)


def _settings(**kw) -> contract.MiniMaxMusic3Settings:
    base = dict(duration_s=2.0, seed=3, fm_steps=3)
    base.update(kw)
    return contract.MiniMaxMusic3Settings(**base)


# --- language model -------------------------------------------------------------------------


def _naive_lm_hidden(sd: Dict[str, torch.Tensor], embeds: torch.Tensor) -> torch.Tensor:
    """Independent full-sequence Qwen3 reference: explicit softmax attention, repeated KV heads."""

    cfg = CONFIGS["language_model"]
    nh, nkv, hd, eps = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["rms_norm_eps"]
    theta = cfg["rope_parameters"]["rope_theta"]

    def norm(x, weight):
        return weight * (x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps))

    B, T, _ = embeds.shape
    inv = 1.0 / theta ** (torch.arange(0, hd, 2).float() / hd)
    ang = torch.arange(T).float()[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)

    def rope(x):
        a, b = x[..., : hd // 2], x[..., hd // 2 :]
        return x * cos + torch.cat([-b, a], -1) * sin

    h = embeds
    causal = torch.ones(T, T).tril().bool()
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        x = norm(h, sd[p + "input_layernorm.weight"])
        q = (x @ sd[p + "self_attn.q_proj.weight"].T).view(B, T, nh, hd)
        k = (x @ sd[p + "self_attn.k_proj.weight"].T).view(B, T, nkv, hd)
        v = (x @ sd[p + "self_attn.v_proj.weight"].T).view(B, T, nkv, hd)
        q = rope(norm(q, sd[p + "self_attn.q_norm.weight"]).transpose(1, 2))
        k = rope(norm(k, sd[p + "self_attn.k_norm.weight"]).transpose(1, 2))
        v = v.transpose(1, 2)
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        scores = scores.masked_fill(~causal, float("-inf"))
        attn = (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, nh * hd)
        h = h + attn @ sd[p + "self_attn.o_proj.weight"].T
        x = norm(h, sd[p + "post_attention_layernorm.weight"])
        gate = x @ sd[p + "mlp.gate_proj.weight"].T
        up = x @ sd[p + "mlp.up_proj.weight"].T
        h = h + (torch.nn.functional.silu(gate) * up) @ sd[p + "mlp.down_proj.weight"].T
    return norm(h, sd["model.norm.weight"])


@_inference
def test_lm_cached_decoding_matches_full_sequence_reference(runtime, checkpoint):
    lm: GlobalLanguageModel = runtime._modules["language_model"]
    g = torch.Generator().manual_seed(1)
    embeds = torch.randn(2, 23, H, generator=g)
    reference = _naive_lm_hidden(checkpoint["language_model"], embeds)  # (2, 23, H), no cache
    cache = lm.new_cache(2, 23)
    keys_ptr = cache.keys.data_ptr()
    cached = [lm(embeds[:, :5], cache)]  # chunk prefill ...
    cached.append(lm(embeds[:, 5:12], cache))
    for t in range(12, 23):  # ... then one token at a time
        cached.append(lm(embeds[:, t : t + 1], cache))
    positions = [4, 11] + list(range(12, 23))
    for pos, hidden in zip(positions, cached):
        assert torch.allclose(hidden, reference[:, pos], atol=2e-5), pos
    assert cache.keys.data_ptr() == keys_ptr and cache.length == 23  # filled in place, never regrown
    with pytest.raises(RuntimeError, match="capacity"):
        lm(embeds[:, :1], cache)


@_inference
def test_lm_head_keeps_only_semantic_rows_and_end_token(runtime, checkpoint):
    lm: GlobalLanguageModel = runtime._modules["language_model"]
    full = checkpoint["language_model"]["lm_head.weight"]
    hidden = torch.randn(2, H)
    logits = lm.logits(hidden)
    assert logits.shape == (2, contract.SEMANTIC_VOCAB_SIZE + 1)
    off = contract.AUDIO_CODE_OFFSET
    assert torch.allclose(logits[:, :-1], hidden @ full[off : off + contract.SEMANTIC_VOCAB_SIZE].T, atol=1e-5)
    assert torch.allclose(logits[:, -1], hidden @ full[contract.AUDIO_END_TOKEN_ID], atol=1e-5)
    assert lm.embed.shape[0] == off + contract.SEMANTIC_VOCAB_SIZE < VOCAB


# --- depth decoder ---------------------------------------------------------------------------


@_inference
def test_depth_decoder_incremental_cache_matches_full_sequence(runtime):
    depth: DepthDecoder = runtime._modules["rvq_depth_decoder"]
    seq = torch.randn(2, 8, H, generator=torch.Generator().manual_seed(2))
    full = depth.forward_full(seq)
    depth.begin_frame(2)
    steps = [depth.step(seq[:, :2])] + [depth.step(seq[:, k : k + 1]) for k in range(2, 8)]
    for k, hidden in enumerate(steps, start=1):
        assert torch.allclose(hidden, full[:, k], atol=2e-5), k
    # causal: changing a later input must not change earlier outputs
    seq2 = seq.clone()
    seq2[:, 5:] += 1.0
    assert torch.allclose(depth.forward_full(seq2)[:, :5], full[:, :5], atol=1e-6)
    assert not torch.allclose(depth.forward_full(seq2)[:, 5:], full[:, 5:], atol=1e-3)


# --- weight norm folding ---------------------------------------------------------------------


@pytest.mark.parametrize("transpose", [False, True])
def test_weight_norm_folding_matches_parametrized_conv(transpose):
    import warnings

    torch.manual_seed(0)
    conv = torch.nn.ConvTranspose1d(6, 4, 8, stride=4, padding=2) if transpose else torch.nn.Conv1d(6, 4, 7, padding=3)
    # The checkpoint was saved with the original weight_g / weight_v parametrization (dim=0).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conv = torch.nn.utils.weight_norm(conv)
    with torch.no_grad():
        conv.weight_g.mul_(torch.rand_like(conv.weight_g) + 0.5)
    g = conv.weight_g.detach()
    v = conv.weight_v.detach()
    folded = fold_weight_norm(g, v)
    x = torch.randn(1, 6, 20)
    conv(x)  # recomputes conv.weight from g and v
    assert torch.allclose(folded, conv.weight.detach(), atol=1e-6)
    assert not torch.allclose(v, conv.weight.detach(), atol=1e-3)  # folding is not the identity here
    fn = torch.nn.functional.conv_transpose1d if transpose else torch.nn.functional.conv1d
    kwargs = dict(stride=4, padding=2) if transpose else dict(padding=3)
    assert torch.allclose(fn(x, folded, conv.bias, **kwargs), conv(x), atol=1e-5)


# --- sampling --------------------------------------------------------------------------------


def test_semantic_distribution_masks_end_and_keeps_top_k():
    g = torch.Generator().manual_seed(4)
    logits = torch.randn(2, contract.SEMANTIC_VOCAB_SIZE + 1, generator=g)
    logits[:, -1] = 50.0  # end token dominates both rows
    common = dict(guidance_scale=1.5, guidance_top_k=50, top_k=50, temperature=1.0)
    allowed = guided_semantic_distribution(logits, end_allowed=True, **common)
    masked = guided_semantic_distribution(logits, end_allowed=False, **common)
    assert allowed[0, -1] > 0.99
    assert masked[0, -1] == 0.0 and math.isclose(float(masked.sum()), 1.0, rel_tol=1e-5)
    assert int((masked > 0).sum()) == 50
    hot = guided_semantic_distribution(logits, end_allowed=False, **{**common, "temperature": 2.0})
    assert float(hot.max()) < float(masked.max())  # temperature flattens
    assert torch.equal(guided_semantic_distribution(logits, end_allowed=False, **common), masked)


def test_flow_schedule_matches_reference_recipe():
    times, sigmas = flow_schedule(30)
    assert times.dtype == torch.float32 and times.shape == (30,) and sigmas.shape == (31,)
    assert float(times[0]) == 0.0 and float(sigmas[-1]) == 1.0
    assert torch.allclose(times, torch.arange(30) / 30.0, atol=1e-6)


def test_dtype_rule_pins_condition_encoder_and_vocoder_to_float32():
    from abstractmusic.runtimes.minimax_music3.torch_runtime import resolve_dtype_plan

    cpu = torch.device("cpu")
    assert set(resolve_dtypes(cpu, "auto").values()) == {torch.float32}
    single, promotions = resolve_dtype_plan(cpu, "bfloat16")
    assert single["language_model"] == single["rvq_depth_decoder"] == single["transformer"] == torch.bfloat16
    assert single["condition_encoder"] == single["vocoder"] == torch.float32
    assert promotions == {"condition_encoder": "bfloat16 -> float32", "vocoder": "bfloat16 -> float32"}
    assert resolve_dtype_plan(cpu, "float32")[1] == {}
    for half in ("bfloat16", "float16"):
        with pytest.raises(ValueError, match="vocoder dtype .* is refused"):
            resolve_dtype_plan(cpu, {"vocoder": half})
    mapped, promotions = resolve_dtype_plan(cpu, {"condition": "bfloat16", "lm": "bfloat16", "dit": "float32"})
    assert mapped["condition_encoder"] == mapped["language_model"] == torch.bfloat16 and promotions == {}
    assert mapped["transformer"] == mapped["vocoder"] == torch.float32
    with pytest.raises(ValueError):
        resolve_dtypes(cpu, {"nope": "float32"})
    with pytest.raises(TypeError):
        TorchMiniMaxMusic3Runtime("/nonexistent", device="cpu", not_an_option=1)
    rt = TorchMiniMaxMusic3Runtime("/nonexistent", device="cpu", dtype="bfloat16", memory_mode="resident")
    info = rt.describe()
    assert info["dtypes"]["vocoder"] == "float32" and info["dtype_promotions"]["vocoder"] == "bfloat16 -> float32"
    with pytest.raises(ValueError, match="refused"):
        TorchMiniMaxMusic3Runtime("/nonexistent", device="cpu", dtype={"vocoder": "float16"})


@pytest.mark.parametrize(
    "device,lm_dtype,device_gb,system_gb,expected",
    [
        ("cuda", "bfloat16", 24, 256, "staged"),
        ("cuda", "bfloat16", 29.9, 256, "staged"),
        ("cuda", "bfloat16", 31.8, 16, "resident"),  # a nominal "32 GB" card
        ("cuda", "bfloat16", 32, 16, "resident"),
        ("cuda", "bfloat16", 80, None, "resident"),
        ("cuda", "bfloat16", None, None, "staged"),
        ("mps", "bfloat16", None, 36, "staged"),
        ("mps", "bfloat16", None, 48, "resident"),
        ("mps", "bfloat16", None, 128, "resident"),
        ("mps", "float32", None, 64, "staged"),
        ("cpu", "float32", None, 64, "staged"),
        ("cpu", "float32", None, 96, "resident"),
        ("cpu", "bfloat16", None, 64, "resident"),
        ("cpu", "bfloat16", None, 32, "staged"),
    ],
)
def test_memory_mode_auto_resolution(device, lm_dtype, device_gb, system_gb, expected):
    from abstractmusic.runtimes.minimax_music3.torch_runtime import resolve_memory_mode

    gib = 1024**3
    dtypes = {"language_model": getattr(torch, lm_dtype)}
    kwargs = {}
    if device_gb is not None:
        kwargs["device_memory"] = int(device_gb * gib)
    if system_gb is not None:
        kwargs["system_memory"] = system_gb * gib
    if device == "cuda" and device_gb is None:
        import abstractmusic.runtimes.minimax_music3.torch_runtime as tr

        original = tr._cuda_memory_bytes
        tr._cuda_memory_bytes = lambda _d: None
        try:
            mode, reason = resolve_memory_mode("auto", torch.device(device), dtypes, **kwargs)
        finally:
            tr._cuda_memory_bytes = original
    else:
        mode, reason = resolve_memory_mode("auto", torch.device(device), dtypes, **kwargs)
    assert mode == expected and reason.startswith("auto:") and expected in reason
    if "unknown" not in reason:  # measured value and threshold, both in GiB
        import re

        assert re.search(r"[\d.]+ GiB (>=|<) \d+ GiB", reason), reason
    assert resolve_memory_mode("staged", torch.device(device), dtypes) == ("staged", "requested")
    with pytest.raises(ValueError):
        resolve_memory_mode("sometimes", torch.device(device), dtypes)


def test_memory_mode_defaults_to_auto_and_is_reported():
    rt = TorchMiniMaxMusic3Runtime("/nonexistent", device="cpu")
    info = rt.describe()
    assert rt.requested_memory_mode == "auto" and info["memory_mode"] in ("resident", "staged")
    assert info["memory_mode_reason"].startswith("auto:")


def test_rms_norm_matches_torch_fused_kernel_and_rotary_formula():
    from abstractmusic.runtimes.minimax_music3.torch_modules import rms_norm, rotary_tables

    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 3, 256, generator=g) * 3
    w = 1 + 0.1 * torch.randn(256, generator=g)
    for dtype in (torch.float32, torch.bfloat16):
        ours = rms_norm(x.to(dtype), w.to(dtype), 1e-6)
        wide = x.to(dtype).double()
        expected = w.to(dtype).double() * (wide / torch.sqrt(wide.square().mean(-1, keepdim=True) + 1e-6))
        assert torch.allclose(ours.double(), expected, rtol=2e-2 if dtype == torch.bfloat16 else 1e-5, atol=1e-5)
        if hasattr(torch.nn.functional, "rms_norm"):  # torch >= 2.4: bit-identical to the fused kernel
            assert torch.equal(ours, w.to(dtype) * torch.nn.functional.rms_norm(x.to(dtype), (256,), None, 1e-6))
    cos, sin = rotary_tables(16, 40, 1e6)
    position, pair = 37, 3
    angle = position * 1e6 ** (-2 * pair / 16)
    assert math.isclose(float(cos[position, pair]), math.cos(angle), rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(float(sin[position, pair + 8]), math.sin(angle), rel_tol=1e-5, abs_tol=1e-6)


# --- end to end ------------------------------------------------------------------------------


def test_generate_shapes_timings_and_window_stitching(runtime):
    settings = _settings(duration_s=12.4)  # 310 frames -> 3 windows
    calls = {"ar": 0, "flow": 0, "vocoder": 0}

    def progress(stage, done, total):
        calls[stage] = done

    result = runtime.generate("caption", "lyrics", settings, progress=progress)
    assert result.frames == 310 and not result.ended_by_end_token
    assert result.audio.dtype == np.float32 and result.audio.shape[0] == 2
    windows = contract.plan_windows(310)
    assert len(windows) == 3 and result.details["windows"] == 3
    kept = sum(w.latent_length * contract.LATENT_HOP_SAMPLES - w.crop_left_samples - w.crop_right_samples for w in windows)
    assert result.audio.shape[1] == contract.expected_samples(310) == kept
    assert np.isfinite(result.audio).all() and np.abs(result.audio).max() <= 1.0
    assert result.sample_rate == 44100 and result.prompt_tokens == len(PROMPT_IDS)
    assert set(result.timings) == {"load", "ar", "flow", "vocoder", "total"}
    assert calls == {"ar": 310, "flow": 3 * 3, "vocoder": 3}
    assert result.details["seed"] == 3 and result.runtime == "torch" and result.device == "cpu"


def test_seed_determinism(runtime):
    a = runtime.generate("c", "l", _settings(seed=11))
    b = runtime.generate("c", "l", _settings(seed=11))
    c = runtime.generate("c", "l", _settings(seed=12))
    assert np.array_equal(a.audio, b.audio)
    assert not np.array_equal(a.audio[:, : min(a.audio.shape[1], c.audio.shape[1])], c.audio[:, : min(a.audio.shape[1], c.audio.shape[1])])
    fresh = runtime.generate("c", "l", _settings(seed=None))
    assert isinstance(fresh.details["seed"], int)


def test_end_token_and_min_frames(runtime, monkeypatch):
    lm = runtime._modules["language_model"]
    original = lm.logits

    def end_dominates(hidden):
        out = original(hidden).clone()
        out[:, -1] += 1e4
        return out

    monkeypatch.setattr(lm, "logits", end_dominates)
    prompt = contract.encode_prompt(FakeTokenizer(), "c", "l")
    # m = 0 masks nothing: the end token wins at step 0, zero frames.
    with pytest.raises(contract.NoAudioGeneratedError):
        runtime.autoregress(prompt, _settings(), torch.Generator().manual_seed(0), min_frames=0)
    # allow_early_end: min_frames = 1 masks steps 0..1, so the end token wins at step 2 after one frame
    result = runtime.generate("c", "l", _settings(allow_early_end=True))
    assert result.ended_by_end_token and result.frames == 1
    # default: the requested duration is the length, the end token is masked on every step
    result = runtime.generate("c", "l", _settings(duration_s=2.0))  # m = 50: steps 0..50 masked
    assert not result.ended_by_end_token and result.frames == 50
    assert result.audio.shape[1] == contract.expected_samples(50)


@_inference
def test_private_hooks_force_codes_inject_noise_and_trace(runtime):
    """The cross-runtime test drives these: forced codes, injected window noise, traced logits."""

    prompt = contract.encode_prompt(FakeTokenizer(), "c", "l")
    settings = _settings(duration_s=9.0)  # 225 frames, 2 windows
    table = torch.randint(0, 1024, (226, 8), generator=torch.Generator().manual_seed(4))
    gen = torch.Generator().manual_seed(9)
    before = gen.get_state()
    trace = {}
    ar = runtime.autoregress(prompt, settings, gen, _forced_codes=table.tolist(), _trace=trace)
    assert torch.equal(ar.codes, table[1:])
    assert len(trace["semantic_logits"]) == 226 and trace["semantic_logits"][0].shape == (2, contract.SEMANTIC_VOCAB_SIZE + 1)
    assert len(trace["depth_logits"]) == 226 and trace["depth_logits"][0].shape == (7, 2, 1024)
    noise = [torch.randn(1, 8, w.latent_length, generator=torch.Generator().manual_seed(w.index)) for w in contract.plan_windows(225)]
    a, _, _ = runtime.flow(ar.frame_hiddens, settings, gen, _noise=noise)
    b, _, _ = runtime.flow(ar.frame_hiddens, settings, gen, _noise=noise)
    assert torch.equal(gen.get_state(), before)  # forced codes and injected noise consume no randomness
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    drawn, _, _ = runtime.flow(ar.frame_hiddens, settings, gen)
    assert not torch.allclose(drawn[0], a[0])
    forced_end = table.clone()
    forced_end[3, 0] = -1
    assert runtime.autoregress(prompt, settings, gen, _forced_codes=forced_end.tolist()).codes.shape[0] == 2


def test_non_finite_weights_raise_with_stage_device_and_dtype(snapshot):
    rt = _runtime(snapshot)
    with torch.no_grad():
        rt._modules["transformer"].proj_out[0, 0] = float("nan")
    with pytest.raises(contract.NumericalError) as err:
        rt.generate("c", "l", _settings())
    assert err.value.stage == "flow/transformer" and err.value.device == "cpu" and err.value.dtype == "float32"

    rt = _runtime(snapshot)
    with torch.no_grad():
        rt._modules["language_model"].layers[0].down[0, 0] = float("inf")
    with pytest.raises(contract.NumericalError) as err:
        rt.generate("c", "l", _settings())
    assert err.value.stage.startswith("ar/")

    rt = _runtime(snapshot)
    with torch.no_grad():
        rt._modules["vocoder"].conv_out_w.zero_()
        rt._modules["vocoder"].conv_out_b.zero_()
    with pytest.raises(contract.NumericalError, match="flat"):
        rt.generate("c", "l", _settings())


def test_staged_matches_resident_and_releases_networks(snapshot, runtime):
    staged = TorchMiniMaxMusic3Runtime(snapshot, device="cpu", dtype="float32", tokenizer=FakeTokenizer(), memory_mode="staged")
    staged.load()
    assert staged.is_loaded and staged._modules == {}
    settings = _settings(duration_s=9.0)  # 225 frames -> 2 windows
    a = staged.generate("c", "l", settings)
    assert staged._modules == {}  # every network released after the call
    b = runtime.generate("c", "l", settings)
    assert a.frames == b.frames == 225
    assert np.array_equal(a.audio, b.audio)
    assert a.timings["load"] > 0


@_inference
def test_batched_guidance_matches_two_passes(snapshot, runtime):
    """Conditional + unconditional transformer passes as one batch of 2 vs two batch-1 passes."""

    settings = _settings(duration_s=9.0)
    prompt = contract.encode_prompt(FakeTokenizer(), "c", "l")
    ar = runtime.autoregress(prompt, settings, torch.Generator().manual_seed(5))
    batched, _, info_b = _runtime(snapshot, batch_guidance=True).flow(ar.frame_hiddens, settings, torch.Generator().manual_seed(6))
    sequential_rt = _runtime(snapshot, batch_guidance=False)
    sequential, _, info_s = sequential_rt.flow(ar.frame_hiddens, settings, torch.Generator().manual_seed(6))
    assert info_b["flow_batch_guidance"] is True and info_s["flow_batch_guidance"] is False
    assert len(batched) == len(sequential) == 2
    for x, y in zip(batched, sequential):
        assert torch.allclose(x, y, atol=1e-4)
    # guidance matters: with scale 1 (no unconditional pass) the latents differ
    plain, _, _ = runtime.flow(ar.frame_hiddens, _settings(duration_s=9.0, fm_guidance_scale=1.0), torch.Generator().manual_seed(6))
    assert not torch.allclose(plain[0], batched[0], atol=1e-3)


@_inference
def test_window_overlap_splice_blend_restore_and_carry(runtime):
    """Independent re-statement of the window recipe (splice, blend, restore, carry) vs `runtime.flow`."""

    settings = _settings(duration_s=12.4, fm_steps=4)  # 310 frames, 3 windows
    prompt = contract.encode_prompt(FakeTokenizer(), "c", "l")
    fh = runtime.autoregress(prompt, settings, torch.Generator().manual_seed(8)).frame_hiddens
    got, _, _ = runtime.flow(fh, settings, torch.Generator().manual_seed(9))

    enc, dit = runtime._modules["condition_encoder"], runtime._modules["transformer"]
    gen = torch.Generator().manual_seed(9)
    steps, scale, ov_len = settings.fm_steps, settings.fm_guidance_scale, contract.OVERLAP_LATENTS
    prev = prev_cond = None
    expected = []
    for window in contract.plan_windows(fh.shape[1]):
        cond = enc(fh[:, window.frame_start : window.frame_end])
        L = cond.shape[1]
        ov = 0 if prev is None else min(prev.shape[-1], L)
        if ov:
            cond[:, :ov] = prev_cond[:, :ov]
        # window k's noise: its own generator, seed = first 8 bytes (little-endian) of
        # SHA-256("MiniMaxMusic3/flow-noise/<seed>/<k>"), 63 bits
        digest = hashlib.sha256(f"MiniMaxMusic3/flow-noise/9/{window.index}".encode()).digest()
        noise = torch.randn((1, dit.config.in_channels, L), generator=torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") & (2**63 - 1)))
        x = noise.clone()
        for i in range(steps):
            t = i / steps
            if ov:
                x[..., :ov] = (1 - (1 - 1e-6) * t) * noise[..., :ov] + t * prev[..., :ov]
            tt = torch.full((1,), t)
            vc, vu = dit(x, tt, cond), dit(x, tt, torch.zeros_like(cond))
            x = x + (vu + scale * (vc - vu)) / steps
        if ov:
            x[..., :ov] = prev[..., :ov]
        start = max(0, L - 2 * ov_len)
        prev, prev_cond = x[..., start : max(start, L - ov_len)], cond[:, start : max(start, L - ov_len)]
        expected.append(x)
    assert len(got) == len(expected) == 3
    for a, b in zip(got, expected):
        assert torch.allclose(a, b, atol=1e-4)
    first_len = got[0].shape[-1]
    assert torch.equal(got[1][..., :ov_len], got[0][..., first_len - 2 * ov_len : first_len - ov_len])


def test_top_k_keeps_ties_and_nan_logits_raise():
    logits = torch.full((2, contract.SEMANTIC_VOCAB_SIZE + 1), -5.0)
    logits[:, :80] = 3.0  # an 80-way tie at the top
    probs = guided_semantic_distribution(logits, guidance_scale=1.5, guidance_top_k=50, top_k=50, temperature=1.0, end_allowed=True)
    assert int((probs > 0).sum()) == 80  # every id tied with the 50th value stays
    logits[0, 7] = float("nan")
    with pytest.raises(contract.NumericalError):
        guided_semantic_distribution(logits, guidance_scale=1.5, guidance_top_k=50, top_k=50, temperature=1.0, end_allowed=True)


def _naive_depth(sd, seq):
    """Independent causal depth-decoder reference (explicit softmax attention), all positions."""

    cfg = CONFIGS["rvq_depth_decoder"]
    heads = cfg["num_attention_heads"]
    B, T, _ = seq.shape
    dim = H // heads

    def norm(x, weight):
        return weight * (x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))

    h = seq + sd["pos_embedding.weight"][:T]
    causal = torch.ones(T, T).tril().bool()
    for i in range(cfg["num_layers"]):
        p = f"layers.{i}."
        x = norm(h, sd[p + "input_layernorm.weight"])
        q, k, v = ((x @ sd[p + f"attn.to_{n}.weight"].T).view(B, T, heads, dim).transpose(1, 2) for n in "qkv")
        scores = ((q @ k.transpose(-1, -2)) / math.sqrt(dim)).masked_fill(~causal, float("-inf"))
        h = h + (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, H) @ sd[p + "attn.to_out.weight"].T
        x = norm(h, sd[p + "post_attention_layernorm.weight"])
        h = h + (torch.nn.functional.silu(x @ sd[p + "gate_proj.weight"].T) * (x @ sd[p + "up_proj.weight"].T)) @ sd[p + "down_proj.weight"].T
    return norm(h, sd["norm.weight"])


@pytest.mark.parametrize("max_frames,end_step", [(1, None), (2, None), (5, None), (5, 2), (5, 3)])
def test_frame_hiddens_match_reference_loop_with_fixed_codes(runtime, checkpoint, monkeypatch, max_frames, end_step):
    """Frame k = [LM state that predicted step k's code, 7 depth states], k >= 1; step 0 is fed back but not emitted."""

    lm_sd, d_sd = checkpoint["language_model"], checkpoint["rvq_depth_decoder"]
    g = torch.Generator().manual_seed(21)
    table = torch.randint(0, 1024, (max_frames + 2, 8), generator=g)  # step s: semantic + 7 residual codes
    draws = []
    for step in range(max_frames + 2):
        draws.append(contract.AUDIO_END_TOKEN_ID if step == end_step else contract.AUDIO_CODE_OFFSET + int(table[step, 0]))
        draws.extend(int(c) for c in table[step, 1:])
    calls = iter(draws)
    monkeypatch.setattr(torch, "multinomial", lambda probs, n, generator=None: torch.tensor([[next(calls)]]))

    prompt = contract.encode_prompt(FakeTokenizer(), "c", "l")
    settings = contract.MiniMaxMusic3Settings(duration_s=max_frames / contract.FRAME_RATE_HZ)
    if end_step == 1:
        with pytest.raises(contract.NoAudioGeneratedError):
            runtime.autoregress(prompt, settings, torch.Generator())
        return
    with torch.inference_mode():
        got = runtime.autoregress(prompt, settings, torch.Generator())

    # reference: full recompute, no caches
    embed = lm_sd["model.embed_tokens.weight"]
    seq = embed[torch.tensor([prompt.conditional, prompt.unconditional])]
    expected = []
    for step in range(max_frames + 1):
        state = _naive_lm_hidden(lm_sd, seq)[:, -1]  # (2, H): predicts this step's semantic code
        if step == end_step:
            break
        codes = table[step]
        proj = d_sd["projection.weight"]
        depth_in = [state @ proj.T, (embed[contract.AUDIO_CODE_OFFSET + codes[0]] @ proj.T).expand(2, -1)]
        depth_in += [(d_sd["audio_embeddings.weight"][int(codes[j]) + (j - 1) * 1024] @ proj.T).expand(2, -1) for j in range(1, 7)]
        depth_states = _naive_depth(d_sd, torch.stack(depth_in, dim=1))[:, 1:]  # positions 1..7
        if step > 0:
            expected.append(torch.cat([state[0], depth_states[0].reshape(-1)]))
            if len(expected) >= max_frames:
                break
        feedback = embed[contract.AUDIO_CODE_OFFSET + codes[0]] + sum(
            d_sd["audio_embeddings.weight"][int(codes[j]) + (j - 1) * 1024] for j in range(1, 8)
        )
        seq = torch.cat([seq, (feedback * 8**-0.5).expand(2, 1, -1)], dim=1)
    expected = torch.stack(expected)[None]
    assert got.frame_hiddens.shape == expected.shape == (1, len(expected[0]), 8 * H)
    assert got.ended_by_end_token == (end_step is not None)
    assert torch.allclose(got.frame_hiddens, expected, atol=5e-5)
    assert torch.equal(got.codes, table[1 : 1 + got.codes.shape[0]])


@pytest.mark.parametrize("min_frames,expected", [(0, [True] * 6), (1, [False, False] + [True] * 4), (3, [False] * 4 + [True] * 2)])
def test_end_token_mask_covers_steps_zero_to_m_inclusive(runtime, monkeypatch, min_frames, expected):
    """Contract: `min_frames = m` masks the end token on steps 0..m inclusive; 0 masks nothing."""

    from abstractmusic.runtimes.minimax_music3 import torch_runtime

    seen = []
    original = torch_runtime.guided_semantic_distribution

    last = {"logits": None}

    def recording(logits, **kw):
        if logits is not last["logits"]:  # the sampling call; a masked step adds an unmasked one for the end signal
            seen.append(kw["end_allowed"])
            last["logits"] = logits
        return original(logits, **kw)

    monkeypatch.setattr(torch_runtime, "guided_semantic_distribution", recording)
    prompt = contract.encode_prompt(FakeTokenizer(), "c", "l")
    with torch.inference_mode():
        runtime.autoregress(prompt, _settings(duration_s=5 / 25.0), torch.Generator().manual_seed(0), min_frames=min_frames)
    assert seen[: len(expected)] == expected


def test_mps_bf16_causal_attention_is_accurate_at_real_head_layout():
    """Guard for the bug class found on real weights: torch 2.12 MPS bf16 SDPA with is_causal=True is
    off by ~40% (relative L2) at real sizes, which made the reference LM wrong on MPS. Our attention uses
    explicit masks; check it at the real layout (32 query heads, 8 KV heads, head_dim 128, 104-token
    prefill) against float32 on the CPU. Small tensors, runs in well under a second."""

    from abstractmusic.runtimes.minimax_music3.torch_runtime import _device_supports

    if not torch.backends.mps.is_available() or not _device_supports(torch.device("mps"), torch.bfloat16):
        pytest.skip("needs Apple MPS with bfloat16")
    from pathlib import Path as _Path

    from abstractmusic.runtimes.minimax_music3 import torch_modules

    import re

    assert not re.search(r"scaled_dot_product_attention\([^)]*is_causal", _Path(torch_modules.__file__).read_text())
    g = torch.Generator().manual_seed(0)
    q = torch.randn(2, 32, 104, 128, generator=g)
    k = torch.randn(2, 8, 104, 128, generator=g)
    v = torch.randn(2, 8, 104, 128, generator=g)
    ref = torch_modules._grouped_attention(q, k, v, 0)
    got = torch_modules._grouped_attention(*(x.to("mps", torch.bfloat16) for x in (q, k, v)), 0).float().cpu()
    assert float((got - ref).norm() / ref.norm()) < 0.01


@_inference
def test_flow_noise_does_not_depend_on_the_requested_duration(runtime):
    """Same seed and prompt at N and 2N frames: the first N codes are identical, and so are the
    latents (and audio) of every window that lies wholly inside the first N frames. The shorter
    request's last window is cut at frame N, so from that window on the two may differ."""

    n = 250  # windows [0, 200) and [100, 250) vs [0, 200), [100, 300), ... at 2N
    prompt = contract.encode_prompt(FakeTokenizer(), "c", "l")
    runs = {}
    for frames in (n, 2 * n):
        settings = _settings(duration_s=frames / contract.FRAME_RATE_HZ, seed=5)
        generator = torch.Generator().manual_seed(5)
        ar = runtime.autoregress(prompt, settings, generator)
        latents, _, _ = runtime.flow(ar.frame_hiddens, settings, generator)
        audio, _ = runtime.vocode(latents, contract.plan_windows(frames))
        runs[frames] = (ar.codes, latents, audio)
    short, long = runs[n], runs[2 * n]
    assert torch.equal(short[0], long[0][:n])
    plan = contract.plan_windows(n)
    inside = [w.index for w in plan if w.frame_end - w.frame_start == contract.CHUNK_FRAMES]
    assert inside == [0]
    for index in inside:
        assert torch.equal(short[1][index], long[1][index])
    assert not torch.equal(short[1][1], long[1][1][..., : short[1][1].shape[-1]])  # the cut window differs
    kept = plan[0].kept_samples
    assert np.array_equal(short[2][:, :kept], long[2][:, :kept])
    from abstractmusic.runtimes.minimax_music3.torch_runtime import flow_window_seed

    assert flow_window_seed(5, 0) != flow_window_seed(5, 1) != flow_window_seed(6, 1)


def test_concurrent_calls_on_one_instance_raise(snapshot):
    """A second generate/load/unload while one runs raises instead of sharing instance state."""

    import threading

    rt = _runtime(snapshot)
    started, release = threading.Event(), threading.Event()
    lm = rt._modules["language_model"]
    original = lm.logits

    def slow_logits(hidden):
        if not started.is_set():  # only the first call blocks, so a missing guard fails fast
            started.set()
            release.wait(timeout=30)
        return original(hidden)

    lm.logits = slow_logits
    errors = []
    worker = threading.Thread(target=lambda: errors.append(rt.generate("c", "l", _settings(duration_s=0.4))))
    worker.start()
    assert started.wait(timeout=30)
    try:
        for call in (lambda: rt.generate("c", "l", _settings()), rt.load, rt.unload):
            with pytest.raises(RuntimeError, match="another call is running"):
                call()
    finally:
        release.set()
        worker.join(timeout=60)
    lm.logits = original
    assert len(errors) == 1 and errors[0].frames == 10  # the first call completed normally
    assert rt.generate("c", "l", _settings(duration_s=0.4)).frames == 10  # and the instance is reusable


# --- direct checks that do not need the MLX runtime ---------------------------------------------


def _explicit_top_k_softmax(values, k):
    """Keep every value >= the k-th largest, softmax over them (numpy, float64)."""

    values = np.asarray(values, dtype=np.float64)
    kth = np.sort(values)[-k]
    kept = np.where(values >= kth, values, -np.inf)
    e = np.exp(kept - kept.max())
    return e / e.sum()


def test_semantic_and_depth_guidance_against_explicit_formulas():
    from abstractmusic.runtimes.minimax_music3.torch_runtime import guided_depth_distribution

    g = torch.Generator().manual_seed(12)
    logits = torch.randn(2, contract.SEMANTIC_VOCAB_SIZE + 1, generator=g) * 3
    cond, uncond = logits[0].double().numpy(), logits[1].double().numpy()
    guided = uncond + 1.5 * (cond - uncond)
    guided = np.where(cond >= np.sort(cond)[-50], guided, -np.inf)
    expected = _explicit_top_k_softmax(guided, 50)
    got = guided_semantic_distribution(logits, guidance_scale=1.5, guidance_top_k=50, top_k=50, temperature=1.0, end_allowed=True)
    assert np.allclose(got[0].double().numpy(), expected, atol=1e-6)
    depth = torch.randn(2, 1024, generator=g) * 3
    c, u = depth[0].double().numpy(), depth[1].double().numpy()
    expected = _explicit_top_k_softmax((u + 1.5 * (c - u)) / 0.8, 50)
    got = guided_depth_distribution(depth, guidance_scale=1.5, top_k=50, temperature=0.8)
    assert np.allclose(got[0].double().numpy(), expected, atol=1e-6)


def _explicit_flow_transformer(sd, latents, t, cond):
    """Plain re-statement of the DiT from its checkpoint tensors (float64)."""

    cfg = CONFIGS["transformer"]
    heads, hd, rot = cfg["num_attention_heads"], cfg["attention_head_dim"], cfg["rotary_dim"]
    p = {k: v.double() for k, v in sd.items()}
    lat, cond, t = latents.double(), cond.double(), t.double()
    B, C, L = lat.shape
    x = torch.cat([lat, torch.zeros_like(lat), cond.transpose(1, 2)], dim=1)  # (B, 2C+Dc, L)
    x = torch.einsum("oi,bil->bol", p["preprocess_conv.weight"][:, :, 0], x) + x
    angle = 2 * math.pi * t[:, None] * p["time_proj.weight"][:, 0][None, :]
    feats = torch.cat([torch.cos(angle), torch.sin(angle)], dim=-1)  # cos first
    hidden = torch.nn.functional.silu(feats @ p["time_embed.linear_1.weight"].T + p["time_embed.linear_1.bias"])
    temb = hidden @ p["time_embed.linear_2.weight"].T + p["time_embed.linear_2.bias"]
    h = torch.cat([temb[:, None], x.transpose(1, 2) @ p["proj_in.weight"].T], dim=1)  # time token first
    T = L + 1
    inv = 10000.0 ** (-torch.arange(rot // 2, dtype=torch.float64) * 2 / rot)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]  # (T, rot/2)
    cos, sin = torch.cos(ang)[:, None], torch.sin(ang)[:, None]

    def rotate(v):  # v (B, T, heads, hd): pairs (i, i + rot/2) inside the first rot dims
        a, b, rest = v[..., : rot // 2], v[..., rot // 2 : rot], v[..., rot:]
        return torch.cat([a * cos - b * sin, b * cos + a * sin, rest], dim=-1)

    def ln(z, w, b):
        mu = z.mean(-1, keepdim=True)
        var = ((z - mu) ** 2).mean(-1, keepdim=True)
        return (z - mu) / torch.sqrt(var + 1e-5) * w + b

    for i in range(cfg["num_layers"]):
        q_ = f"transformer_blocks.{i}."
        n = ln(h, p[q_ + "norm1.weight"], p[q_ + "norm1.bias"])
        q, k, v = ((n @ p[q_ + f"attn.to_{c}.weight"].T).view(B, T, heads, hd) for c in "qkv")
        q, k = rotate(q), rotate(k)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(hd)
        att = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v).reshape(B, T, heads * hd)
        h = h + att @ p[q_ + "attn.to_out.0.weight"].T
        n = ln(h, p[q_ + "norm2.weight"], p[q_ + "norm2.bias"])
        value, gate = (n @ p[q_ + "ff_in.weight"].T + p[q_ + "ff_in.bias"]).chunk(2, dim=-1)  # value first
        h = h + (value * torch.nn.functional.silu(gate)) @ p[q_ + "ff_out.weight"].T + p[q_ + "ff_out.bias"]
    out = (h[:, 1:] @ p["proj_out.weight"].T).transpose(1, 2)  # drop the time token
    return torch.einsum("oi,bil->bol", p["postprocess_conv.weight"][:, :, 0], out) + out


@_inference
def test_flow_transformer_against_explicit_formula(runtime, checkpoint):
    dit = runtime._modules["transformer"]
    g = torch.Generator().manual_seed(13)
    lat = torch.randn(2, 8, 13, generator=g)
    t = torch.tensor([0.0, 0.7])
    cond = torch.randn(2, 13, 24, generator=g)
    expected = _explicit_flow_transformer(checkpoint["transformer"], lat, t, cond)
    assert torch.allclose(dit(lat, t, cond).double(), expected, atol=1e-4)


@_inference
def test_condition_encoder_against_explicit_formula(runtime, checkpoint):
    sd = {k: v.double() for k, v in checkpoint["condition_encoder"].items()}
    enc = runtime._modules["condition_encoder"]
    frames = 37
    x = torch.randn(1, frames, 8 * H, generator=torch.Generator().manual_seed(14))
    blocks = x.double().view(1, frames, 8, H)  # block l = hidden dims [l*H, (l+1)*H)
    weights = torch.softmax(sd["layer_weight_logits"], dim=0)
    mixed = (blocks * weights[None, None, :, None]).sum(2) * sd["layer_scale"]  # (1, frames, H)
    conv = torch.nn.functional.conv1d(mixed.transpose(1, 2), sd["proj.weight"], sd["proj.bias"], padding=1)
    index = contract.nearest_source_indices(frames, contract.latent_length_for_frames(frames))
    expected = conv[:, :, index].transpose(1, 2)
    assert torch.allclose(enc(x).double(), expected, atol=1e-5)


@_inference
def test_vocoder_stereo_channels_follow_their_latent_halves(runtime):
    voc = runtime._modules["vocoder"]
    g = torch.Generator().manual_seed(15)
    lat = torch.randn(1, 8, 6, generator=g)
    base = voc(lat)
    right = lat.clone()
    right[:, 4:] += torch.randn(1, 4, 6, generator=g)  # channels [C/2, C) are the right stream
    changed = voc(right)
    assert torch.equal(changed[:, 0], base[:, 0])
    assert not torch.allclose(changed[:, 1], base[:, 1], atol=1e-4)
    left_only = torch.zeros_like(lat)
    left_only[:, :4] = lat[:, :4]
    assert torch.equal(voc(left_only)[:, 0], base[:, 0])


def test_snake_activation_formula():
    from abstractmusic.runtimes.minimax_music3.torch_modules import snake

    x = torch.tensor([[[1.0, -0.5]], [[2.0, 0.25]]]).transpose(0, 1)  # (1, 2, 2): channel-wise alpha
    alpha = torch.tensor([2.0, 0.5]).view(1, 2, 1)
    expected = x + torch.sin(alpha * x) ** 2 / alpha
    assert torch.allclose(snake(x, alpha), expected, atol=1e-6)


@_inference
def test_vocode_crops_each_window_as_planned(runtime):
    """Stub vocoder that writes (window index, sample index) into the waveform: the stitched audio
    must be exactly the planned kept span of each window, in order."""

    frames = 310
    windows = contract.plan_windows(frames)
    hop = contract.LATENT_HOP_SAMPLES

    class Marker(torch.nn.Module):
        def forward(self, latents):
            index = float(latents[0, 0, 0])
            n = latents.shape[-1] * hop
            ramp = torch.arange(n, dtype=torch.float32) / 1e6
            return torch.stack([ramp + 0.1 * index, -(ramp + 0.1 * index)])[None]

    latents = [torch.full((1, 8, w.latent_length), float(w.index)) for w in windows]
    original = runtime._modules["vocoder"]
    runtime._modules["vocoder"] = Marker()
    try:
        audio, _ = runtime.vocode(latents, windows)
    finally:
        runtime._modules["vocoder"] = original
    pieces = []
    for w in windows:
        idx = np.arange(w.crop_left_samples, w.latent_length * hop - w.crop_right_samples, dtype=np.float64)
        pieces.append(idx / 1e6 + 0.1 * w.index)
    expected = np.concatenate(pieces)
    assert audio.shape[1] == expected.size == contract.expected_samples(frames)
    assert np.allclose(audio[0], expected, atol=1e-6) and np.allclose(audio[1], -expected, atol=1e-6)


def test_non_finite_vocoder_output_raises(snapshot):
    rt = _runtime(snapshot)
    with torch.no_grad():
        rt._modules["vocoder"].conv_out_b.fill_(float("nan"))
    with pytest.raises(contract.NumericalError) as err:
        rt.generate("c", "l", _settings())
    assert err.value.stage == "vocoder" and "window" in str(err.value)


def test_end_signal_recording_changes_nothing_and_has_one_value_per_frame(runtime, monkeypatch):
    from abstractmusic.runtimes.minimax_music3 import torch_runtime

    settings = _settings(duration_s=9.0, seed=21)
    recorded = runtime.generate("c", "l", settings)
    monkeypatch.setattr(torch_runtime, "_RECORD_END_SIGNAL", False)
    plain = runtime.generate("c", "l", settings)
    assert np.array_equal(recorded.audio, plain.audio) and recorded.frames == plain.frames == 225
    probs = recorded.details["end_token_probability"]
    assert len(probs) == recorded.frames and all(0.0 <= p <= 1.0 for p in probs)
    assert all(math.isnan(p) for p in plain.details["end_token_probability"])  # the switch really skipped it
    early = runtime.generate("c", "l", _settings(duration_s=9.0, seed=21, allow_early_end=True))
    assert len(early.details["end_token_probability"]) == early.frames


@pytest.mark.parametrize("dominant_from", [None, 0, 7])
def test_end_signal_frame_marks_where_the_end_token_dominates(runtime, monkeypatch, dominant_from):
    """The end token's unmasked probability is assigned to the frame emitted at that step
    (step s emits frame s - 1); with the end token masked (default) the audio keeps its length."""

    lm = runtime._modules["language_model"]
    original = lm.logits
    step = {"n": 0}

    def scripted(hidden):
        out = original(hidden).clone()
        if dominant_from is not None and step["n"] >= dominant_from + 1:  # step s -> frame s - 1
            out[:, -1] += 1e4
        step["n"] += 1
        return out

    monkeypatch.setattr(lm, "logits", scripted)
    result = runtime.generate("c", "l", _settings(duration_s=0.8, seed=2))  # 20 frames, end token masked
    assert result.frames == 20 and not result.ended_by_end_token
    probs = result.details["end_token_probability"]
    assert len(probs) == 20
    if dominant_from is None:
        assert result.details["end_signal_frame"] is None and result.details["end_signal_s"] is None
    else:
        assert result.details["end_signal_frame"] == dominant_from
        assert result.details["end_signal_s"] == dominant_from / 25.0
        assert all(p > 0.99 for p in probs[dominant_from:]) and all(p < 0.5 for p in probs[:dominant_from])
