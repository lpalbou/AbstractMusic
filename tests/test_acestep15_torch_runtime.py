"""The ACE-Step 1.5 torch runtime against explicit formulas, on tiny random weights (no download)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from abstractmusic.runtimes import torch_common as tc  # noqa: E402
from abstractmusic.runtimes.acestep15 import contract  # noqa: E402
from abstractmusic.runtimes.acestep15 import torch_modules as tm  # noqa: E402
from abstractmusic.runtimes.acestep15 import weights  # noqa: E402
from abstractmusic.runtimes.acestep15.torch_runtime import TorchAceStep15Runtime, resolve_dtypes  # noqa: E402
from abstractmusic.runtimes.acestep15.weights import Snapshot  # noqa: E402

TINY_TEXT = tm.Qwen3Config(layers=1, dim=8, intermediate=16, heads=2, kv_heads=1, head_dim=4, vocab=151_700)
TINY_DIT = tm.AceStepConfig(
    dim=16, intermediate=32, layers=2, layer_types=("sliding_attention", "full_attention"), heads=2, kv_heads=1, head_dim=8,
    sliding_window=4, in_channels=12, latent_dim=4, patch=2, text_hidden_dim=8, timbre_hidden_dim=4, timbre_frames=5,
    lyric_layers=1, timbre_layers=1, time_channels=8,
)
TINY_VAE = tm.OobleckConfig(channels=2, input_channels=4, audio_channels=2, upsampling_ratios=(10, 6, 4, 4, 2), channel_multiples=(1, 2, 4, 8, 16))

#: The published configurations (config.json of each component), as the loaders read them.
PUBLISHED_DIT = {
    "model_type": "acestep", "is_turbo": True, "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 24,
    "layer_types": ["sliding_attention", "full_attention"] * 12, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
    "rms_norm_eps": 1e-6, "rope_theta": 1_000_000, "sliding_window": 128, "use_sliding_window": True, "in_channels": 192,
    "audio_acoustic_hidden_dim": 64, "patch_size": 2, "text_hidden_dim": 1024, "timbre_hidden_dim": 64, "timbre_fix_frame": 750,
    "num_lyric_encoder_hidden_layers": 8, "num_timbre_encoder_hidden_layers": 4,
}
PUBLISHED_VAE = {
    "_class_name": "AutoencoderOobleck", "audio_channels": 2, "channel_multiples": [1, 2, 4, 8, 16], "decoder_channels": 128,
    "decoder_input_channels": 64, "downsampling_ratios": [2, 4, 4, 6, 10], "encoder_hidden_size": 128, "sampling_rate": 48000,
}
PUBLISHED_TEXT = {
    "model_type": "qwen3", "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28, "num_attention_heads": 16,
    "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151_669, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000, "use_sliding_window": False,
}


def _randomize(module: torch.nn.Module, scale: float = 0.05, seed: int = 0) -> torch.nn.Module:
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, p in module.named_parameters():
        t = torch.randn(tuple(p.shape), generator=g) * scale
        leaf = name.rsplit(".", 1)[-1]
        if leaf.endswith("norm") or leaf.endswith("layernorm") or leaf in ("norm_out",):
            t = 1.0 + t
        if leaf in ("alpha", "beta"):
            t = torch.full(tuple(p.shape), 0.5)
        tensors[name] = t
    tc.assign_parameters(module, tensors)
    return module.eval()


class FakeTokenizer:
    def encode(self, text):
        class E:
            pass

        e = E()
        e.ids = [5] * len(str(text).split()) + [contract.END_OF_TEXT_ID]
        return e


@pytest.fixture
def tiny_runtime(tmp_path):
    """A loaded runtime with tiny random networks (its loaders replaced)."""

    runtime = TorchAceStep15Runtime(Snapshot(root=tmp_path), device="cpu", dtype="float32", tokenizer=FakeTokenizer(), vae_chunk_frames=64, vae_overlap_frames=16)
    runtime._dit_config, runtime._text_config, runtime._vae_config = TINY_DIT, TINY_TEXT, TINY_VAE
    runtime._text_encoder = _randomize(tm.Qwen3Encoder(TINY_TEXT), seed=1)
    condition = _randomize(tm.ConditionEncoder(TINY_DIT), seed=2)
    runtime._dit = _randomize(tm.AceStepDiT(TINY_DIT), seed=3)
    runtime._vae = _randomize(tm.OobleckDecoder(TINY_VAE), seed=4)
    g = torch.Generator().manual_seed(5)
    runtime._silence = torch.randn(1, 100, TINY_DIT.latent_dim, generator=g)  # shorter than a 10 s clip: tiled
    with torch.inference_mode():
        runtime._timbre = condition.timbre_token(runtime._silence[:, : TINY_DIT.timbre_frames, :])
        runtime._time_constants = runtime._dit.time_constants()
    condition.timbre_encoder = None
    runtime._condition = condition
    return runtime


# --------------------------------------------------------------------------- building blocks


@pytest.mark.unit
def test_parameter_plans_name_every_parameter_of_the_published_configs():
    """Each plan builds exactly the module's parameters (meta tensors: nothing is read)."""

    dit = tm.AceStepConfig.from_json(PUBLISHED_DIT)
    vae = tm.OobleckConfig.from_json(PUBLISHED_VAE)
    text = tm.Qwen3Config.from_json(PUBLISHED_TEXT)
    for module, plan in (
        (tm.AceStepDiT(dit), tm.AceStepDiT.parameter_plan(dit)),
        (tm.ConditionEncoder(dit), tm.ConditionEncoder.parameter_plan(dit)),
        (tm.OobleckDecoder(vae), tm.OobleckDecoder.parameter_plan(vae)),
        (tm.Qwen3Encoder(text), tm.Qwen3Encoder.parameter_plan(text)),
    ):
        assert set(plan) == {name for name, _ in module.named_parameters()}
    assert dit.layer_types[0] == "sliding_attention" and dit.layer_types[1] == "full_attention" and dit.sliding_window == 128
    assert vae.hop == contract.SAMPLES_PER_LATENT == 1920 and vae.widths() == [2048, 1024, 512, 256, 128]
    assert text.head_dim == 128 and text.kv_heads == 8
    with pytest.raises(ValueError, match="is_turbo"):
        tm.AceStepConfig.from_json({**PUBLISHED_DIT, "is_turbo": False})
    with pytest.raises(ValueError, match="layer_types"):
        tm.AceStepConfig.from_json({**PUBLISHED_DIT, "layer_types": ["full_attention"]})
    with pytest.raises(ValueError, match="qwen3"):
        tm.Qwen3Config.from_json({**PUBLISHED_TEXT, "model_type": "llama"})
    with pytest.raises(ValueError, match="AutoencoderOobleck"):
        tm.OobleckConfig.from_json({**PUBLISHED_VAE, "_class_name": "AutoencoderKL"})


@pytest.mark.unit
def test_sliding_masks_are_inclusive_bands_and_full_layers_have_none():
    mask = tm.band_mask(6, 2, torch.device("cpu"))
    assert mask[0].tolist() == [True, True, True, False, False, False] and mask[3].tolist() == [False, True, True, True, True, True]
    assert tm.AceStepConfig.from_json(PUBLISHED_DIT).mask_for(1, 10, torch.device("cpu")) is None
    sliding = tm.AceStepConfig.from_json(PUBLISHED_DIT).mask_for(0, 300, torch.device("cpu"))
    assert bool(sliding[0, 128]) and not bool(sliding[0, 129])  # |i - j| <= 128


@pytest.mark.unit
def test_haar_round_trip_and_differential_correction():
    g = torch.Generator().manual_seed(0)
    for length in (8, 9):
        x = torch.randn(1, 3, length, generator=g)
        low, high = tm.haar_forward(x)
        assert low.shape[-1] == math.ceil(length / 2)
        assert torch.allclose(tm.haar_inverse(low, high, length), x, atol=1e-6)
        assert torch.allclose(low[..., 0], (x[..., 0] + x[..., 1]) / math.sqrt(2.0))
    x_next = torch.randn(1, 9, 4, generator=g)
    denoised = torch.randn(1, 9, 4, generator=g)
    assert tm.dcw_double(x_next, denoised, 0.0, 0.0) is x_next
    assert torch.allclose(tm.dcw_double(x_next, x_next.clone(), 0.05, 0.02), x_next, atol=1e-6)  # nothing to push away from
    out = tm.dcw_double(x_next, denoised, 0.05, 0.02)
    xl, xh = tm.haar_forward(x_next.transpose(1, 2))
    yl, yh = tm.haar_forward(denoised.transpose(1, 2))
    expected = tm.haar_inverse(xl + 0.05 * (xl - yl), xh + 0.02 * (xh - yh), 9).transpose(1, 2)
    assert torch.allclose(out, expected, atol=1e-6) and out.shape == x_next.shape


@pytest.mark.unit
def test_schedule_matches_the_reference_tables():
    assert contract.schedule(8, 3.0) == pytest.approx([1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3])
    assert contract.schedule(8, 1.0) == pytest.approx([1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125])
    assert contract.schedule(8, 2.0) == pytest.approx(
        [1.0, 0.9333333333333333, 0.8571428571428571, 0.7692307692307693, 0.6666666666666666, 0.5454545454545454, 0.4, 0.2222222222222222]
    )
    assert contract.schedule(1, 3.0) == [1.0] and len(contract.schedule(20, 2.0)) == 20
    for steps in (0, 21, 2.5, True):
        with pytest.raises(contract.AceStep15ContractError, match="steps must be an integer from 1 to 20"):
            contract.check_steps(steps)
    with pytest.raises(contract.AceStep15ContractError, match="shift must be one of 1, 2, 3"):
        contract.check_shift(2.5)


@pytest.mark.unit
def test_prompt_strings_follow_the_reference_templates():
    prompt = contract.build_prompt("lofi beat", bpm=90, timesignature=4, keyscale="C minor", duration_s=30.7)
    assert prompt == (
        "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\nlofi beat\n\n"
        "# Metas\n- bpm: 90\n- timesignature: 4\n- keyscale: C minor\n- duration: 30 seconds\n<|endoftext|>\n"
    )
    assert "- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n" in contract.build_prompt("x", bpm=None, timesignature=None, keyscale=None, duration_s=10)
    assert contract.build_lyrics("[Verse]\r\nHello\n", "fr") == "# Languages\nfr\n\n# Lyric\n[Verse]\nHello<|endoftext|>"
    assert contract.build_lyrics(None, "en") == "# Languages\nen\n\n# Lyric\n<|endoftext|>"
    assert contract.normalize_keyscale("Am") == "A minor" and contract.normalize_keyscale("f# Minor") == "F# minor"
    assert contract.normalize_keyscale("Bb") == "Bb major" and contract.normalize_keyscale("C Major") == "C major" and contract.normalize_keyscale("  ") is None
    assert contract.normalize_keyscale("CM") == "C major" and contract.normalize_keyscale("Cm") == "C minor" and contract.normalize_keyscale("eb MIN") == "Eb minor"
    assert contract.normalize_timesignature("6/8") == 6 and contract.normalize_timesignature(4) == 4 and contract.normalize_timesignature(None) is None
    assert contract.normalize_bpm("120 bpm") == 120 and contract.normalize_bpm(90.0) == 90
    assert contract.normalize_language("French") == "fr" and contract.normalize_language("zh-CN") == "zh" and contract.normalize_language(None) == "en"
    for bad, needle in (("H minor", "Unrecognised key"), ("C dorian", "Unrecognised key")):
        with pytest.raises(contract.AceStep15ContractError, match=needle):
            contract.normalize_keyscale(bad)
    with pytest.raises(contract.AceStep15ContractError, match="Unrecognised time signature"):
        contract.normalize_timesignature("5/4")
    with pytest.raises(contract.AceStep15ContractError, match="bpm must be a whole number"):
        contract.normalize_bpm(90.5)
    tokens = contract.encode_texts(FakeTokenizer(), "a b c", "d e")
    assert tokens.prompt_ids == (5, 5, 5, contract.END_OF_TEXT_ID) and tokens.lyric_ids == (5, 5, contract.END_OF_TEXT_ID)
    with pytest.raises(contract.PromptTooLongError, match="reads at most 2048"):
        contract.encode_texts(FakeTokenizer(), "a", " ".join(["la"] * 2100))


@pytest.mark.unit
def test_durations_frames_and_samples():
    assert contract.latent_frames(10) == 250 and contract.latent_frames(30) == 750 and contract.latent_frames(10.5) == 263
    assert contract.target_samples(30) == 1_440_000 and contract.target_samples(10.5) == 504_000
    assert contract.AceStep15Settings(duration_s=600).frames == 15_000 == contract.SILENCE_LATENT_FRAMES
    for seconds in (9.99, 600.1, float("nan")):
        with pytest.raises(contract.AceStep15ContractError):
            contract.check_duration(seconds)
    with pytest.raises(contract.AceStep15ContractError, match="seed must be an integer"):
        contract.AceStep15Settings(duration_s=10, seed=2**32).validate()


@pytest.mark.unit
def test_tokenizer_fingerprint_guards_the_published_tokenizer():
    class Wrong:
        def encode(self, text):
            class E:
                ids = [1, 2, 3]

            return E()

    with pytest.raises(ValueError, match="not the Qwen3-Embedding tokenizer"):
        contract.verify_tokenizer(Wrong())
    pytest.importorskip("tokenizers")
    try:
        snapshot = weights.resolve_snapshot(local_files_only=True)
    except (FileNotFoundError, Exception):  # noqa: BLE001 - not cached here: nothing to check
        pytest.skip("ACE-Step 1.5 is not in the Hugging Face cache")
    tokenizer = weights.load_tokenizer(snapshot)
    assert tuple(tokenizer.encode(contract.build_lyrics("", "en")).ids) == contract.EMPTY_LYRICS_IDS


@pytest.mark.unit
def test_vae_decoder_renders_hop_samples_per_frame_and_tiles_exactly():
    vae = _randomize(tm.OobleckDecoder(TINY_VAE), seed=4)
    g = torch.Generator().manual_seed(0)
    for frames in (3, 7):
        z = torch.randn(1, 4, frames, generator=g)
        with torch.inference_mode():
            assert vae(z).shape == (1, 2, frames * 1920)
    z = torch.randn(1, 4, 150, generator=g)
    hop = 1920
    with torch.inference_mode():
        whole = vae(z)

        def tiled(chunk, overlap):
            pieces = []
            for start in range(0, 150, chunk):
                end = min(start + chunk, 150)
                lo, hi = max(0, start - overlap), min(150, end + overlap)
                wav = vae(z[:, :, lo:hi])
                pieces.append(wav[0, :, (start - lo) * hop : (start - lo) * hop + (end - start) * hop])
            return torch.cat(pieces, dim=-1)

        assert torch.allclose(tiled(64, 16), whole[0], atol=1e-5)  # the receptive field is under 16 frames
        assert not torch.allclose(tiled(64, 2), whole[0], atol=1e-5)  # a real check: too little context shows


@pytest.mark.unit
def test_dit_shapes_odd_lengths_and_constant_folded_time_embedding():
    dit = _randomize(tm.AceStepDiT(TINY_DIT), seed=3)
    condition = _randomize(tm.ConditionEncoder(TINY_DIT), seed=2)
    g = torch.Generator().manual_seed(0)
    with torch.inference_mode():
        packed = torch.randn(1, 11, TINY_DIT.dim, generator=g)
        cross_kv = dit.condition(packed)
        assert len(cross_kv) == 2 and cross_kv[0][0].shape == (1, 1, 11, 8) and cross_kv[0][1].shape == (1, 1, 11, 8)
        t = torch.full((1,), 0.9)
        temb, proj = dit.timestep(t, dit.time_constants())
        temb_t, proj_t = dit.time_embed(t)
        temb_r, proj_r = dit.time_embed_r(torch.zeros(1))
        assert torch.allclose(temb, temb_t + temb_r) and torch.allclose(proj, proj_t + proj_r) and proj.shape == (1, 6, 16)
        for frames in (7, 8):
            x = torch.randn(1, frames, 4, generator=g)
            context = torch.randn(1, frames, 8, generator=g)
            assert dit(x, context, temb, proj, cross_kv).shape == (1, frames, 4)
        timbre = condition.timbre_token(torch.randn(1, 5, 4, generator=g))
        assert timbre.shape == (1, 1, 16)
        text = condition.project_text(torch.randn(1, 6, 8, generator=g))
        assert text.shape == (1, 6, 16)


@pytest.mark.unit
def test_text_encoder_is_causal_and_the_lyric_encoder_is_not():
    text = _randomize(tm.Qwen3Encoder(TINY_TEXT), seed=1)
    encoder = _randomize(tm.AceEncoder(TINY_DIT, TINY_DIT.text_hidden_dim, 2), seed=6)
    ids = torch.tensor([[5, 6, 7, 8, 9, 10]])
    changed = ids.clone()
    changed[0, -1] = 11
    with torch.inference_mode():
        a, b = text(ids), text(changed)
        assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6) and not torch.allclose(a[:, -1], b[:, -1])
        emb_a, emb_b = text.embed(ids), text.embed(changed)
        c, d = encoder(emb_a), encoder(emb_b)
        assert not torch.allclose(c[:, 0], d[:, 0])  # a later token changes an earlier position: bidirectional


@pytest.mark.unit
def test_dtype_policy():
    dtypes, promotions = resolve_dtypes(torch.device("cpu"), "auto")
    assert dtypes == {"model": torch.float32, "vae": torch.float32} and promotions == {}
    dtypes, _ = resolve_dtypes(torch.device("mps"), "auto")
    assert dtypes == {"model": torch.bfloat16, "vae": torch.float32}
    dtypes, _ = resolve_dtypes(torch.device("cuda"), "float32")
    assert dtypes["model"] == torch.float32
    dtypes, _ = resolve_dtypes(torch.device("cpu"), "bfloat16")
    assert dtypes == {"model": torch.bfloat16, "vae": torch.float32}  # the VAE never leaves float32
    with pytest.raises(ValueError, match="float16"):
        resolve_dtypes(torch.device("cpu"), "float16")
    with pytest.raises(ValueError, match="Unknown dtype"):
        resolve_dtypes(torch.device("cpu"), "int8")


@pytest.mark.unit
def test_weight_norm_folding_keeps_float32_for_low_precision_checkpoints():
    g = torch.Generator().manual_seed(0)
    v = torch.randn(6, 3, 7, generator=g)
    gg = torch.rand(6, 1, 1, generator=g) + 0.5
    exact = tc.fold_weight_norm(gg, v)
    folded = tc.fold_weight_norm(gg.to(torch.bfloat16), v.to(torch.bfloat16))
    assert exact.dtype == folded.dtype == torch.float32
    assert torch.allclose(folded, tc.fold_weight_norm(gg.to(torch.bfloat16).float(), v.to(torch.bfloat16).float()))
    assert (folded - exact).abs().max() < 0.05  # the bfloat16 inputs' own rounding, not a second rounding of the fold


@pytest.mark.unit
def test_causal_attention_on_mps_matches_the_cpu_in_bfloat16():
    """torch's MPS `is_causal` kernel is wrong in bfloat16; the helper builds the mask instead."""

    if not torch.backends.mps.is_available():
        pytest.skip("no MPS device")
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 4, 70, 32, generator=g)
    k = torch.randn(1, 2, 70, 32, generator=g)
    v = torch.randn(1, 2, 70, 32, generator=g)
    reference = tc.attention(q, k, v, is_causal=True)
    out = tc.attention(q.to("mps", torch.bfloat16), k.to("mps", torch.bfloat16), v.to("mps", torch.bfloat16), is_causal=True).float().cpu()
    assert ((out - reference).norm() / reference.norm()).item() < 0.05


# --------------------------------------------------------------------------- the loop


@pytest.mark.unit
def test_tiny_generate_is_exact_seeded_normalised_and_reports(tiny_runtime):
    settings = contract.AceStep15Settings(duration_s=10.0, seed=11, steps=3, bpm=100, keyscale="A minor", timesignature=3, language="fr")
    ticks = []
    result = tiny_runtime.generate("pop, synth", "[Verse]\nla la", settings, lambda s, d, t: ticks.append((s, d, t)))
    assert result.audio.shape == (2, 480_000) and result.audio.dtype == np.float32 and result.frames == 250
    assert float(np.abs(result.audio).max()) == pytest.approx(10 ** (-1 / 20), abs=1e-4)  # -1 dBFS
    assert result.details["frames"] == 250 and len(result.details["timesteps"]) == 3 and result.details["shift"] == 3.0
    assert result.details["dcw"] == {"enabled": True, "low_scaler": 0.05, "high_scaler": 0.02}
    assert result.details["vae"] == {"chunks": 4, "chunk_frames": 64, "overlap_frames": 16}
    assert result.details["prompt"]["lyrics"] == "# Languages\nfr\n\n# Lyric\n[Verse]\nla la<|endoftext|>"
    assert "- bpm: 100\n- timesignature: 3\n- keyscale: A minor\n- duration: 10 seconds" in result.details["prompt"]["caption"]
    assert result.details["context_tokens"] == result.details["prompt"]["caption_tokens"] + 1 + result.details["prompt"]["lyric_tokens"]
    assert result.details["seed"] == 11 and result.dtype == "float32" and result.device == "cpu"
    assert set(result.timings) == {"encode", "diffusion", "vae", "total"}
    assert ticks[0] == ("encode", 1, 1) and [t for t in ticks if t[0] == "diffusion"] == [("diffusion", i, 3) for i in (1, 2, 3)]
    assert [t for t in ticks if t[0] == "vae"] == [("vae", i, 4) for i in (1, 2, 3, 4)]
    again = tiny_runtime.generate("pop, synth", "[Verse]\nla la", settings)
    assert np.array_equal(result.audio, again.audio)
    other = tiny_runtime.generate("pop, synth", "[Verse]\nla la", contract.AceStep15Settings(duration_s=10.0, seed=12, steps=3))
    assert not np.array_equal(result.audio, other.audio)
    plain = tiny_runtime.generate("pop, synth", "[Verse]\nla la", contract.AceStep15Settings(duration_s=10.0, seed=11, steps=3, dcw=False))
    assert not np.array_equal(result.audio, plain.audio) and plain.details["dcw"]["enabled"] is False


@pytest.mark.unit
def test_tiled_decode_equals_the_whole_decode(tiny_runtime):
    g = torch.Generator().manual_seed(0)
    latents = torch.randn(1, 250, 4, generator=g)
    with torch.inference_mode():
        tiled, chunks = tiny_runtime._decode(latents, None)
        tiny_runtime.vae_chunk_frames = 1000
        whole, one = tiny_runtime._decode(latents, None)
    assert chunks == 4 and one == 1 and np.allclose(tiled, whole, atol=1e-5)


@pytest.mark.unit
def test_odd_duration_is_trimmed_to_the_exact_sample_count(tiny_runtime):
    result = tiny_runtime.generate("pop", None, contract.AceStep15Settings(duration_s=10.5, seed=1, steps=1))
    assert result.audio.shape == (2, 504_000) and result.frames == 263  # 263 frames rendered, 504,000 samples kept
    assert result.details["prompt"]["lyrics"] == "# Languages\nen\n\n# Lyric\n<|endoftext|>"


@pytest.mark.unit
def test_generate_refuses_before_load_and_concurrent_calls(tmp_path):
    runtime = TorchAceStep15Runtime(Snapshot(root=tmp_path), device="cpu")
    with pytest.raises(RuntimeError, match="load\\(\\) must be called"):
        runtime.generate("pop", None, contract.AceStep15Settings(duration_s=10.0))
    with pytest.raises(TypeError, match="Unknown TorchAceStep15Runtime option"):
        TorchAceStep15Runtime(Snapshot(root=tmp_path), device="cpu", memory_mode="staged")
    with pytest.raises(TypeError, match="Snapshot"):
        TorchAceStep15Runtime(tmp_path, device="cpu")
    assert runtime.describe()["loaded_components"] == [] and runtime.is_loaded is False
    with pytest.raises(FileNotFoundError, match="acestep-v15-turbo/model.safetensors"):
        runtime.load()  # an empty directory: the missing files are named before anything is read
    runtime._guard.acquire()
    try:
        with pytest.raises(RuntimeError, match="another call is running"):
            runtime.load()
    finally:
        runtime._guard.release()


@pytest.mark.unit
def test_non_finite_activations_raise_with_stage_device_and_dtype(tiny_runtime):
    tiny_runtime._dit.norm_out = torch.nn.Parameter(torch.full_like(tiny_runtime._dit.norm_out, float("nan")), requires_grad=False)
    with pytest.raises(contract.NumericalError, match="diffusion stage on cpu in float32") as caught:
        tiny_runtime.generate("pop", None, contract.AceStep15Settings(duration_s=10.0, seed=1, steps=1))
    assert caught.value.stage == "diffusion" and "step 0" in caught.value.detail
    tiny_runtime.check_finite = False
    with pytest.raises(contract.NumericalError):
        # Without the stage checks the NaNs reach the decoder and the VAE check is the only one left.
        tiny_runtime.check_finite = True
        tiny_runtime._dit.norm_out = torch.nn.Parameter(torch.ones_like(tiny_runtime._dit.norm_out), requires_grad=False)
        tiny_runtime._vae.conv2_w = torch.nn.Parameter(torch.full_like(tiny_runtime._vae.conv2_w, float("inf")), requires_grad=False)
        tiny_runtime.generate("pop", None, contract.AceStep15Settings(duration_s=10.0, seed=1, steps=1))


@pytest.mark.unit
def test_snapshot_completeness_checks(tmp_path):
    assert weights.missing_files(tmp_path) == list(contract.REQUIRED_FILES)
    for rel in contract.REQUIRED_FILES[:-1]:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0")
    assert weights.missing_files(tmp_path) == ["Qwen3-Embedding-0.6B/tokenizer.json"]
    with pytest.raises(FileNotFoundError, match="Qwen3-Embedding-0.6B/tokenizer.json"):
        weights.resolve_snapshot(model_dir=str(tmp_path))
    (tmp_path / "Qwen3-Embedding-0.6B" / "tokenizer.json").write_bytes(b"{}")
    snapshot = weights.resolve_snapshot(model_dir=str(tmp_path))
    assert snapshot.dit == tmp_path / "acestep-v15-turbo" and snapshot.vae == tmp_path / "vae" and snapshot.text_encoder == tmp_path / "Qwen3-Embedding-0.6B"
    assert weights.REPOSITORY["size_bytes"] == 6_332_114_048 and weights.DOWNLOAD_GB == 6.33
    with pytest.raises(FileNotFoundError, match="does not exist"):
        weights.resolve_snapshot(model_dir=str(tmp_path / "nowhere"))
