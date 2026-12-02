"""Cross-runtime check: the torch and MLX MiniMax Music 3 runtimes against each other.

The two runtimes are independent implementations of `contract.py`, each written against
the published weights; the torch one matched the upstream reference end to end on tiny
weights. Here both read one tiny random checkpoint (every parameter randomized, every
asymmetry of the real configs kept: KV heads < heads, rotary dims < head dim, 8
codebooks, non-square projections, transposed convs with in != out channels at strides
8/8/4/2), both are teacher-forced on the same scripted codes and the same window noise,
and everything they compute is compared in float32 on CPU (torch CPU, `mx.cpu`):

* the guided sampling distributions of every semantic and depth draw,
* the per-frame conditioning hidden states (LM state + 7 depth states),
* the denoised latents of every flow window,
* the stitched waveform.

Skips unless both torch and mlx are installed; collecting this file imports neither.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from abstractmusic.runtimes.minimax_music3 import contract

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        importlib.util.find_spec("mlx") is None or importlib.util.find_spec("torch") is None,
        reason="needs both mlx and torch",
    ),
]

H = 32  # LM / depth / condition hidden size
VOCAB = contract.AUDIO_CODE_OFFSET + contract.SEMANTIC_VOCAB_SIZE + 1
CONFIGS = {
    "language_model": {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": H, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48,
        "vocab_size": VOCAB, "rms_norm_eps": 1e-6, "max_position_embeddings": 64,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}, "tie_word_embeddings": False,
        "attention_bias": False, "hidden_act": "silu",
    },
    "rvq_depth_decoder": {
        "hidden_size": H, "num_layers": 2, "num_attention_heads": 2, "intermediate_size": 40,
        "audio_vocab_size": 1024, "num_codebooks": 8, "max_position_embeddings": 16,
    },
    "condition_encoder": {
        "condition_hidden_dim": H, "num_condition_layers": 8, "out_dim": 12, "input_sampling_rate": 24000,
        "input_hop_length": 960, "output_sampling_rate": 44100, "output_hop_length": 512,
    },
    "transformer": {
        "in_channels": 128, "condition_dim": 12, "num_layers": 2, "num_attention_heads": 2,
        "attention_head_dim": 16, "ff_inner_dim": 24, "rotary_dim": 8, "fourier_embedding_dim": 16,
    },
    "vocoder": {
        "latent_channels": 128, "decoder_input_dim": 16, "decoder_hidden_dim": 48,
        "upsampling_ratios": [8, 8, 4, 2], "sampling_rate": 44100,
    },
}
WEIGHT_FILES = {
    "language_model": "model.safetensors",
    "rvq_depth_decoder": "diffusion_pytorch_model.safetensors",
    "condition_encoder": "diffusion_pytorch_model.safetensors",
    "transformer": "diffusion_pytorch_model.safetensors",
    "vocoder": "diffusion_pytorch_model.safetensors",
}


def _tensors(rng: np.random.Generator) -> dict:
    def r(*shape, scale=None):
        fan_in = shape[1] * (shape[2] if len(shape) > 2 else 1) if len(shape) > 1 else 1
        s = scale if scale is not None else fan_in ** -0.5
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def norm(n):
        return (1.0 + 0.2 * rng.standard_normal(n)).astype(np.float32)

    def pos(*shape, lo=0.4):
        return (lo + np.abs(rng.standard_normal(shape))).astype(np.float32)

    out = {name: {} for name in CONFIGS}
    lm = out["language_model"]
    lm["model.embed_tokens.weight"] = r(VOCAB, H, scale=1.0)
    lm["lm_head.weight"] = r(VOCAB, H, scale=0.5)
    # A competitive end-token row (semantic rows damped, end row large) so the end token
    # enters the conditional top-k on some steps and the end-probability trace is non-trivial.
    lm["lm_head.weight"][contract.AUDIO_CODE_OFFSET:contract.AUDIO_CODE_OFFSET + contract.SEMANTIC_VOCAB_SIZE] *= 0.3
    lm["lm_head.weight"][contract.AUDIO_END_TOKEN_ID] = r(H, scale=1.0)
    lm["model.norm.weight"] = norm(H)
    for i in range(2):
        p = f"model.layers.{i}."
        lm[p + "input_layernorm.weight"] = norm(H)
        lm[p + "post_attention_layernorm.weight"] = norm(H)
        lm[p + "self_attn.q_proj.weight"] = r(32, H)
        lm[p + "self_attn.k_proj.weight"] = r(16, H)
        lm[p + "self_attn.v_proj.weight"] = r(16, H)
        lm[p + "self_attn.o_proj.weight"] = r(H, 32)
        lm[p + "self_attn.q_norm.weight"] = norm(8)
        lm[p + "self_attn.k_norm.weight"] = norm(8)
        lm[p + "mlp.gate_proj.weight"] = r(48, H)
        lm[p + "mlp.up_proj.weight"] = r(48, H)
        lm[p + "mlp.down_proj.weight"] = r(H, 48)
    d = out["rvq_depth_decoder"]
    d["audio_embeddings.weight"] = r(7 * 1024, H, scale=1.0)
    d["projection.weight"] = r(H, H)
    d["pos_embedding.weight"] = r(16, H, scale=1.0)
    d["norm.weight"] = norm(H)
    for i in range(2):
        p = f"layers.{i}."
        for n in ("to_q", "to_k", "to_v", "to_out"):
            d[p + f"attn.{n}.weight"] = r(H, H)
        d[p + "input_layernorm.weight"] = norm(H)
        d[p + "post_attention_layernorm.weight"] = norm(H)
        d[p + "gate_proj.weight"] = r(40, H)
        d[p + "up_proj.weight"] = r(40, H)
        d[p + "down_proj.weight"] = r(H, 40)
    for i in range(7):
        d[f"audio_heads.{i}.weight"] = r(1024, H, scale=0.5)
    c = out["condition_encoder"]
    c["layer_weight_logits"] = r(8, scale=1.0)
    c["layer_scale"] = pos(1)
    c["proj.weight"] = r(12, H, 3)
    c["proj.bias"] = r(12, scale=0.3)
    t = out["transformer"]
    cat = 2 * 128 + 12
    t["time_proj.weight"] = r(8, 1, scale=3.0)
    t["time_embed.linear_1.weight"] = r(32, 16)
    t["time_embed.linear_1.bias"] = r(32, scale=0.3)
    t["time_embed.linear_2.weight"] = r(32, 32)
    t["time_embed.linear_2.bias"] = r(32, scale=0.3)
    t["preprocess_conv.weight"] = r(cat, cat, 1)
    t["proj_in.weight"] = r(32, cat)
    t["proj_out.weight"] = r(128, 32)
    t["postprocess_conv.weight"] = r(128, 128, 1)
    for i in range(2):
        p = f"transformer_blocks.{i}."
        for n in ("to_q", "to_k", "to_v"):
            t[p + f"attn.{n}.weight"] = r(32, 32)
        t[p + "attn.to_out.0.weight"] = r(32, 32)
        for n in ("norm1", "norm2"):
            t[p + f"{n}.weight"] = norm(32)
            t[p + f"{n}.bias"] = r(32, scale=0.2)
        t[p + "ff_in.weight"] = r(48, 32)
        t[p + "ff_in.bias"] = r(48, scale=0.2)
        t[p + "ff_out.weight"] = r(32, 24)
        t[p + "ff_out.bias"] = r(32, scale=0.2)
    v = out["vocoder"]

    def wn(name, shape):
        v[name + ".weight_v"] = r(*shape, scale=1.0)
        v[name + ".weight_g"] = (0.15 + 0.1 * np.abs(rng.standard_normal((shape[0], 1, 1)))).astype(np.float32)

    v["dec_in_proj.weight"] = r(16, 64, 1)
    v["dec_in_proj.bias"] = r(16, scale=0.2)
    wn("conv_in", (48, 16, 7))
    v["conv_in.bias"] = r(48, scale=0.2)
    dims = [48, 24, 12, 6, 3]
    for b, stride in enumerate([8, 8, 4, 2]):
        p = f"blocks.{b}."
        cin, cout = dims[b], dims[b + 1]
        v[p + "snake1.alpha"] = pos(1, cin, 1)
        wn(p + "conv_t1", (cin, cout, 2 * stride))  # torch ConvTranspose1d layout (in, out, k)
        v[p + "conv_t1.bias"] = r(cout, scale=0.2)
        for u in (1, 2, 3):
            q = p + f"res_unit{u}."
            v[q + "snake1.alpha"] = pos(1, cout, 1)
            v[q + "snake2.alpha"] = pos(1, cout, 1)
            wn(q + "conv1", (cout, cout, 7))
            v[q + "conv1.bias"] = r(cout, scale=0.2)
            wn(q + "conv2", (cout, cout, 1))
            v[q + "conv2.bias"] = r(cout, scale=0.2)
    v["snake_out.alpha"] = pos(1, 3, 1)
    wn("conv_out", (1, 3, 7))
    v["conv_out.bias"] = r(1, scale=0.1)
    return out


def write_snapshot(root: Path, seed: int = 0) -> Path:
    from safetensors.numpy import save_file

    for component, tensors in _tensors(np.random.default_rng(seed)).items():
        folder = root / component
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(CONFIGS[component]))
        save_file(tensors, str(folder / WEIGHT_FILES[component]))
    (root / "tokenizer").mkdir(exist_ok=True)
    (root / "tokenizer" / "tokenizer.json").write_text("{}")  # placeholder: a tokenizer is injected
    return root


class _Encoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def encode(self, text):
        t = list(contract.TEMPLATE_TOKEN_IDS)
        body = [200 + (ord(ch) * 7) % 3000 for ch in text[:21]]
        return _Encoding(t[:2] + body[:13] + t[2:4] + body[13:] + t[4:])


FRAMES = 230  # two flow windows (starts 0 and 100), the second one shorter
STEPS = 2


def _script(seed: int = 3):
    rng = np.random.default_rng(seed)
    semantic = rng.integers(0, contract.SEMANTIC_VOCAB_SIZE, size=FRAMES + 1)
    residual = rng.integers(0, contract.DEPTH_VOCAB_SIZE, size=(FRAMES + 1, 7))
    windows = contract.plan_windows(FRAMES)
    noise = [rng.standard_normal((1, 128, w.latent_length)).astype(np.float32) for w in windows]
    return semantic, residual, noise


def _top_k_softmax(values: np.ndarray, k: int) -> np.ndarray:
    values = values.astype(np.float64)
    threshold = np.sort(values)[-min(k, values.size)]
    values = np.where(values < threshold, -np.inf, values)
    e = np.exp(values - values.max())
    return e / e.sum()


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    from abstractmusic.runtimes.minimax_music3 import mlx_runtime
    from abstractmusic.runtimes.minimax_music3.torch_runtime import TorchMiniMaxMusic3Runtime

    snapshot = write_snapshot(tmp_path_factory.mktemp("mm3-cross"))
    semantic, residual, noise = _script()
    settings = contract.MiniMaxMusic3Settings(
        duration_s=(FRAMES + 0.5) / contract.FRAME_RATE_HZ,
        fm_steps=STEPS,
        seed=1,
    )
    prompt = contract.encode_prompt(FakeTokenizer(), "acoustic pop, warm", "[verse]\nmorning light")
    windows = contract.plan_windows(FRAMES)
    patch = pytest.MonkeyPatch()
    previous_device = mx.default_device()
    try:
        # --- torch runtime, CPU float32 ---
        torch_draws = {"semantic": [], "depth": []}
        real_multinomial, real_randn = torch.multinomial, torch.randn
        noise_iter = iter(noise)

        def multinomial(probs, num_samples, *args, **kwargs):
            if probs.shape[-1] == contract.DEPTH_VOCAB_SIZE:
                step, j = divmod(len(torch_draws["depth"]), 7)
                torch_draws["depth"].append(probs.detach().reshape(-1).double().numpy().copy())
                return torch.tensor([int(residual[step, j])])
            step = len(torch_draws["semantic"])
            full = probs.detach().reshape(-1).double().numpy()
            rows = np.r_[full[contract.AUDIO_CODE_OFFSET:contract.AUDIO_CODE_OFFSET + contract.SEMANTIC_VOCAB_SIZE],
                         full[contract.AUDIO_END_TOKEN_ID]]
            torch_draws["semantic"].append(rows)
            return torch.tensor([contract.AUDIO_CODE_OFFSET + int(semantic[step])])

        def randn(*shape, **kwargs):
            size = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else tuple(shape)
            if len(size) == 3 and size[:2] == (1, 128):
                return torch.from_numpy(next(noise_iter).copy())
            return real_randn(*shape, **kwargs)

        patch.setattr(torch, "multinomial", multinomial)
        patch.setattr(torch, "randn", randn)
        trt = TorchMiniMaxMusic3Runtime(
            snapshot, device="cpu", dtype="float32", tokenizer=FakeTokenizer(), memory_mode="resident"
        )
        trt.load()
        generator = torch.Generator().manual_seed(0)
        with torch.inference_mode():
            ar = trt.autoregress(prompt, settings, generator)
            t_latents, _, _ = trt.flow(ar.frame_hiddens, settings, generator)
            t_audio, _ = trt.vocode(t_latents, windows)
        torch_out = {
            "frame_hiddens": ar.frame_hiddens.float().numpy(),
            "latents": [x.float().numpy() for x in t_latents],
            "audio": t_audio,
            "draws": torch_draws,
            "codes": ar.codes.numpy(),
            "ar_details": dict(ar.details),
        }
        patch.undo()

        # --- MLX runtime, mx.cpu float32 (exact float32; the GPU default is TF32) ---
        mx.set_default_device(mx.cpu)
        mlx_draws = {"semantic": [], "depth": []}
        noise_iter = iter(noise)

        def sample(logits, top_k, key):
            values = np.array(logits.astype(mx.float32))
            if values.shape[-1] == contract.DEPTH_VOCAB_SIZE:
                step, j = divmod(len(mlx_draws["depth"]), 7)
                mlx_draws["depth"].append(_top_k_softmax(values, top_k))
                return mx.array(int(residual[step, j]), dtype=mx.int32)
            step = len(mlx_draws["semantic"])
            mlx_draws["semantic"].append(_top_k_softmax(values, top_k))
            return mx.array(int(semantic[step]), dtype=mx.int32)

        patch.setattr(mlx_runtime, "_sample_top_k", sample)
        patch.setattr(mlx_runtime, "_window_noise", lambda key, shape: mx.array(next(noise_iter)[0].T[None]))
        mrt = mlx_runtime.MlxMiniMaxMusic3Runtime(
            snapshot, dtype="float32", tokenizer=FakeTokenizer(), record_codes=True, memory_mode="resident"
        )
        mrt.load()
        decoded = []
        vocoder = mrt._vocoder

        class Recorder:
            def __getattr__(self, name):
                return getattr(vocoder, name)

            def __call__(self, latents):
                decoded.append(np.array(latents))
                return vocoder(latents)

        mrt._vocoder = Recorder()
        hiddens, ended, info = mrt._autoregressive(prompt, settings, mx.random.key(0), None)
        m_audio, _, _, _ = mrt._flow_and_decode(hiddens, settings, mx.random.key(1), None)
        mlx_out = {
            "frame_hiddens": np.array(hiddens),
            "latents": [x.transpose(0, 2, 1) for x in decoded],
            "audio": m_audio,
            "draws": mlx_draws,
            "codes": np.array(info["codes"]),
            "ar_details": dict(info),
        }
    finally:
        patch.undo()
        mx.set_default_device(previous_device)
    return torch_out, mlx_out


def _max_diff(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b)))


def test_same_number_of_draws_and_codes(outputs):
    t, m = outputs
    assert len(t["draws"]["semantic"]) == len(m["draws"]["semantic"]) == FRAMES + 1
    assert len(t["draws"]["depth"]) == len(m["draws"]["depth"]) == 7 * (FRAMES + 1)
    assert np.array_equal(t["codes"], m["codes"])


def test_semantic_sampling_distributions_match(outputs):
    t, m = outputs
    worst = max(_max_diff(a, b) for a, b in zip(t["draws"]["semantic"], m["draws"]["semantic"]))
    assert worst < 1e-5, worst


def test_depth_sampling_distributions_match(outputs):
    t, m = outputs
    worst = max(_max_diff(a, b) for a, b in zip(t["draws"]["depth"], m["draws"]["depth"]))
    assert worst < 1e-5, worst


def test_frame_hiddens_match(outputs):
    t, m = outputs
    scale = float(np.abs(t["frame_hiddens"]).max())
    assert _max_diff(t["frame_hiddens"], m["frame_hiddens"]) < 1e-5 * max(1.0, scale)


def test_window_latents_match(outputs):
    t, m = outputs
    assert len(t["latents"]) == len(m["latents"]) == len(contract.plan_windows(FRAMES))
    for a, b in zip(t["latents"], m["latents"]):
        assert _max_diff(a, b) < 1e-5 * max(1.0, float(np.abs(a).max()))  # measured 1.3e-5 at |x| <= 15


def test_waveform_matches(outputs):
    t, m = outputs
    assert t["audio"].shape == m["audio"].shape == (2, contract.expected_samples(FRAMES))
    assert float(np.abs(t["audio"]).max()) > 1e-3  # a non-trivial waveform, not two silences
    assert _max_diff(t["audio"], m["audio"]) < 1e-5


def test_end_token_probability_traces_match(outputs):
    # Same definition in both runtimes: per emitted frame, the end token's probability in
    # that decode step's sampling distribution computed as if the end were allowed.
    t, m = outputs
    a = np.asarray(t["ar_details"]["end_token_probability"], dtype=np.float64)
    b = np.asarray(m["ar_details"]["end_token_probability"], dtype=np.float64)
    assert a.shape == b.shape == (FRAMES,)
    assert float(np.max(np.abs(a - b))) <= 1e-4 + 1e-12  # 4-decimal rounding on both sides
    assert t["ar_details"]["end_signal_frame"] == m["ar_details"]["end_signal_frame"]
    # Not a comparison of two all-zero lists: the checkpoint makes the end token compete.
    assert (b > 0).sum() >= 10 and (b < 0.5).sum() >= 10 and float(b.max()) > 0.5
