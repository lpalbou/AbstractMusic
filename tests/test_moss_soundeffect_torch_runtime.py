"""The MOSS-SoundEffect v2.0 torch runtime against explicit formulas, on tiny random weights (no download)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from abstractmusic.runtimes import torch_common as tc  # noqa: E402
from abstractmusic.runtimes.moss_soundeffect import contract  # noqa: E402
from abstractmusic.runtimes.moss_soundeffect import torch_modules as tm  # noqa: E402
from abstractmusic.runtimes.moss_soundeffect import weights  # noqa: E402
from abstractmusic.runtimes.moss_soundeffect.torch_runtime import (  # noqa: E402
    TorchMossSoundEffectRuntime,
    dac_decoder_config,
    read_vae_checkpoint,
    resolve_dtypes,
)
from abstractmusic.runtimes.moss_soundeffect.weights import Snapshot  # noqa: E402

# The latent width (128 channels) and the DAC hop (960 samples) are the contract's; the networks around them are tiny.
TINY_TEXT = tm.Qwen3Config(layers=1, dim=8, intermediate=16, heads=2, kv_heads=1, head_dim=4, vocab=151_936)
TINY_DIT = tm.AudioDiTConfig(dim=16, ffn_dim=32, heads=2, layers=2, in_dim=128, out_dim=128, text_dim=8, freq_dim=8)
TINY_VAE = tm.DacDecoderConfig(latent_dim=128, channels=32, rates=(8, 5, 4, 3, 2), out_channels=1, sample_rate=48_000)

#: The published configurations, as the loaders read them.
PUBLISHED_DIT = {
    "_class_name": "WanAudioModel", "in_dim": 128, "out_dim": 128, "text_dim": 2048, "freq_dim": 256, "eps": 1e-06, "patch_size": [1],
    "has_image_input": False, "vae_type": "dac", "dim": 1536, "ffn_dim": 8960, "num_heads": 12, "num_layers": 30,
}
PUBLISHED_TEXT = {
    "model_type": "qwen3", "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 28, "num_attention_heads": 16,
    "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151_936, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000, "use_sliding_window": False,
}
#: `vae/vae_128d_48k.pth` metadata kwargs (the decoder's part) and `vae/config.json`.
PUBLISHED_VAE_KWARGS = {
    "encoder_dim": 128, "encoder_rates": [2, 3, 4, 5, 8], "latent_dim": 128, "decoder_dim": 2048, "decoder_rates": [8, 5, 4, 3, 2],
    "sample_rate": 48000, "continuous": True,
}
PUBLISHED_VAE_CONFIG = {"_class_name": "DAC", "type": "dac", "latent_dim": 128, "sample_rate": 48000}


def _randomize(module: torch.nn.Module, scale: float = 0.05, seed: int = 0) -> torch.nn.Module:
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, p in module.named_parameters():
        t = torch.randn(tuple(p.shape), generator=g) * scale
        leaf = name.rsplit(".", 1)[-1]
        if leaf.endswith("norm") or leaf.endswith("layernorm") or leaf in ("norm_q", "norm_k", "norm3_weight"):
            t = 1.0 + t
        if leaf == "alpha":
            t = torch.full(tuple(p.shape), 0.5)
        tensors[name] = t
    tc.assign_parameters(module, tensors)
    return module.eval()


class FakeTokenizer:
    """One token per whitespace-separated word."""

    def encode(self, text):
        class E:
            pass

        e = E()
        e.ids = [5] * len(str(text).split())
        return e


@pytest.fixture
def tiny_runtime(tmp_path):
    """A loaded runtime with tiny random networks (its loaders replaced)."""

    runtime = TorchMossSoundEffectRuntime(Snapshot(root=tmp_path), device="cpu", dtype="float32", tokenizer=FakeTokenizer())
    runtime._dit_config, runtime._text_config, runtime._vae_config = TINY_DIT, TINY_TEXT, TINY_VAE
    runtime._text_encoder = _randomize(tm.Qwen3Encoder(TINY_TEXT), seed=1)
    runtime._dit = _randomize(tm.AudioDiT(TINY_DIT), seed=2)
    runtime._vae = _randomize(tm.DacDecoder(TINY_VAE), seed=3)
    return runtime


# --------------------------------------------------------------------------- building blocks


@pytest.mark.unit
def test_parameter_plans_name_every_parameter_of_the_published_configs():
    """Each plan builds exactly the module's parameters (meta tensors: nothing is read)."""

    dit = tm.AudioDiTConfig.from_json(PUBLISHED_DIT)
    text = tm.Qwen3Config.from_json(PUBLISHED_TEXT)
    vae = dac_decoder_config(PUBLISHED_VAE_KWARGS, PUBLISHED_VAE_CONFIG)
    for module, plan in (
        (tm.AudioDiT(dit), tm.AudioDiT.parameter_plan(dit)),
        (tm.DacDecoder(vae), tm.DacDecoder.parameter_plan(vae)),
        (tm.Qwen3Encoder(text), tm.Qwen3Encoder.parameter_plan(text, "model.")),
    ):
        assert set(plan) == {name for name, _ in module.named_parameters()}
    assert (dit.dim, dit.heads, dit.head_dim, dit.layers, dit.ffn_dim, dit.text_dim, dit.freq_dim) == (1536, 12, 128, 30, 8960, 2048, 256)
    assert set(tm.AudioDiT.float32_parameters(dit)) <= set(tm.AudioDiT.parameter_plan(dit))
    assert len(tm.AudioDiT.float32_parameters(dit)) == 7 + 3 * 30  # the time MLPs, the head table, each block's table and cross-attention norm
    assert vae.hop == contract.SAMPLES_PER_LATENT == 960 and vae.widths() == [2048, 1024, 512, 256, 128, 64] and vae.sample_rate == 48_000
    assert text.head_dim == 128 and text.kv_heads == 8 and text.dim == dit.text_dim
    with pytest.raises(ValueError, match="patch_size"):
        tm.AudioDiTConfig.from_json({**PUBLISHED_DIT, "patch_size": [2]})
    with pytest.raises(ValueError, match="has_image_input"):
        tm.AudioDiTConfig.from_json({**PUBLISHED_DIT, "has_image_input": True})
    with pytest.raises(ValueError, match="vae_type"):
        tm.AudioDiTConfig.from_json({**PUBLISHED_DIT, "vae_type": "oobleck"})
    with pytest.raises(ValueError, match="WanAudioModel"):
        tm.AudioDiTConfig.from_json({**PUBLISHED_DIT, "_class_name": "WanModel"})
    with pytest.raises(ValueError, match="qwen3"):
        tm.Qwen3Config.from_json({**PUBLISHED_TEXT, "model_type": "llama"})
    with pytest.raises(ValueError, match="continuous"):
        dac_decoder_config({**PUBLISHED_VAE_KWARGS, "continuous": False})
    with pytest.raises(ValueError, match="disagrees"):
        dac_decoder_config(PUBLISHED_VAE_KWARGS, {**PUBLISHED_VAE_CONFIG, "sample_rate": 44_100})


@pytest.mark.unit
def test_schedule_matches_the_reference_scheduler():
    # FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step): linspace(1, 0, n + 1)[:-1], then s*t / (1 + (s - 1) t).
    assert contract.schedule(2, 5.0) == pytest.approx([1.0, 0.8333333333333334])
    assert contract.schedule(4, 5.0) == pytest.approx([1.0, 0.9375, 0.8333333333333334, 0.625])
    assert contract.schedule(4, 1.0) == pytest.approx([1.0, 0.75, 0.5, 0.25])
    assert contract.schedule(1, 5.0) == [1.0] and len(contract.schedule(100)) == 100 and contract.schedule(100)[-1] == pytest.approx(0.04807692307692308)
    assert contract.MossSoundEffectSettings(steps=3).sigmas == contract.schedule(3, 5.0)
    for steps in (0, 501, 2.5, True):
        with pytest.raises(contract.MossSoundEffectContractError, match="steps must be an integer from 1 to 500"):
            contract.check_steps(steps)
    for shift in (0.5, 21, float("inf")):
        with pytest.raises(contract.MossSoundEffectContractError, match="shift must be"):
            contract.check_shift(shift)
    for scale in (0.99, 20.1, "4"):
        with pytest.raises(contract.MossSoundEffectContractError, match="guidance_scale must be"):
            contract.check_guidance_scale(scale)


@pytest.mark.unit
def test_prompt_strings_follow_the_reference_template():
    assert contract.build_prompt("A dog barking loudly in a park.", 10) == "A dog barking loudly in a park. duration: 10.0s"
    assert contract.build_prompt("  rain \n on  glass ", 2.56) == "rain on glass duration: 2.6s"
    assert contract.build_prompt("thunder", 30) == "thunder duration: 30.0s"
    # The reference's text cleaning: entities, composed Unicode, straight quotes, narrow forms, no control characters.
    assert contract.clean_text("Tom &amp;amp; Jerry\u2019s \u201cbig\u201d day") == "Tom & Jerry's \"big\" day"
    assert contract.clean_text("\uff21\uff22\uff23\u3000\ufb01sh") == "ABC fish"
    assert contract.clean_text("e\u0301\x00\x07t\u00e9") == "\u00e9t\u00e9"
    assert contract.clean_text("\u96e8\u70b9\u6253\u5728\u7a97\u6237\u4e0a") == "\u96e8\u70b9\u6253\u5728\u7a97\u6237\u4e0a"  # Chinese passes through
    assert contract.clean_text(None) == "" and contract.clean_text("   ") == ""
    tokens = contract.encode_prompt(FakeTokenizer(), "a b c", 1.0)
    assert tokens.ids == (5,) * 5 and tokens.prompt == "a b c duration: 1.0s"
    with pytest.raises(contract.PromptTooLongError, match="reads at most 512"):
        contract.encode_prompt(FakeTokenizer(), " ".join(["la"] * 511), 1.0)


@pytest.mark.unit
def test_durations_frames_and_samples():
    assert contract.check_duration(2.56) == 2.6 and contract.check_duration(30) == 30.0 and contract.check_duration(0.1) == 0.1
    assert contract.target_samples(10) == 480_000 and contract.target_samples(0.1) == 4_800 and contract.target_samples(2.56) == 124_800
    assert contract.FULL_FRAMES == 1500 and contract.FULL_SAMPLES == 1_440_000 and contract.LATENT_RATE_HZ == 50
    assert contract.MossSoundEffectSettings(duration_s=30).samples == 1_440_000
    for seconds in (0.04, 30.06, float("nan"), "10"):
        with pytest.raises(contract.MossSoundEffectContractError):
            contract.check_duration(seconds)
    with pytest.raises(contract.MossSoundEffectContractError, match="seed must be an integer"):
        contract.MossSoundEffectSettings(seed=2**32).validate()
    with pytest.raises(contract.MossSoundEffectContractError, match="negative_prompt must be text"):
        contract.MossSoundEffectSettings(negative_prompt=["drums"]).validate()
    assert contract.MossSoundEffectSettings().validate() == contract.MossSoundEffectSettings(duration_s=10.0, seed=None, steps=100, guidance_scale=4.0, shift=5.0)


@pytest.mark.unit
def test_tokenizer_fingerprint_guards_the_published_tokenizer():
    class Wrong:
        def encode(self, text):
            class E:
                ids = [1, 2, 3]

            return E()

    with pytest.raises(ValueError, match="not the Qwen2 tokenizer"):
        contract.verify_tokenizer(Wrong())

    class Right:
        def encode(self, text):
            class E:
                ids = list(contract.FINGERPRINT_IDS)

            return E()

    contract.verify_tokenizer(Right())
    assert contract.build_prompt(*contract.FINGERPRINT_PROMPT) == "A dog barking loudly in a park. duration: 10.0s"


@pytest.mark.unit
def test_dit_shapes_timestep_and_rotary_tables():
    dit = _randomize(tm.AudioDiT(TINY_DIT), seed=2)
    g = torch.Generator().manual_seed(0)
    latents = torch.randn(2, 128, 7, generator=g)
    context = dit.embed_text(torch.randn(2, 512, 8, generator=g))
    assert context.shape == (2, 512, 16)
    t = torch.tensor([1000.0, 500.0])
    with torch.inference_mode():
        velocity = dit(latents, t, context)
    assert velocity.shape == (2, 128, 7) and velocity.dtype == torch.float32 and torch.isfinite(velocity).all()
    time, t_mod = dit.timestep(t)
    assert time.shape == (2, 16) and t_mod.shape == (2, 6, 16) and time.dtype == t_mod.dtype == torch.float32
    cos, sin = dit.rotary(7, torch.device("cpu"))
    assert cos.shape == sin.shape == (7, TINY_DIT.head_dim // 2) and torch.allclose(cos[0], torch.ones(4)) and torch.allclose(sin[0], torch.zeros(4))
    assert torch.allclose(cos[1, 0], torch.tensor(1.0).cos()) and torch.allclose(sin[1, 0], torch.tensor(1.0).sin())  # theta^0 = 1 radian per frame
    # One timestep for a batch: the shared time embedding is broadcast.
    with torch.inference_mode():
        shared = dit(latents, torch.tensor([1000.0]), context)
        alone = dit(latents[:1], torch.tensor([1000.0]), context[:1])
    assert torch.allclose(shared[:1], alone, atol=1e-5)


@pytest.mark.unit
def test_vae_decoder_renders_hop_samples_per_frame():
    vae = _randomize(tm.DacDecoder(TINY_VAE), seed=3)
    z = torch.randn(1, 128, 50, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        wav = vae(z)
    assert wav.shape == (1, 1, 50 * 960) and wav.abs().max() <= 1.0 and torch.isfinite(wav).all()  # tanh output


@pytest.mark.unit
def test_dtype_policy():
    dtypes, promotions = resolve_dtypes(torch.device("cpu"), "auto")
    assert dtypes == {"model": torch.float32, "vae": torch.float32} and promotions == {}
    dtypes, _ = resolve_dtypes(torch.device("mps"), "auto")
    assert dtypes == {"model": torch.bfloat16, "vae": torch.float32}
    dtypes, _ = resolve_dtypes(torch.device("cuda"), "auto")
    assert dtypes["model"] == torch.bfloat16
    dtypes, _ = resolve_dtypes(torch.device("cuda"), "float32")
    assert dtypes["model"] == torch.float32
    dtypes, _ = resolve_dtypes(torch.device("cpu"), "bfloat16")
    assert dtypes == {"model": torch.bfloat16, "vae": torch.float32}  # the VAE never leaves float32
    with pytest.raises(ValueError, match="float16"):
        resolve_dtypes(torch.device("cpu"), "float16")
    with pytest.raises(ValueError, match="Unknown dtype"):
        resolve_dtypes(torch.device("cpu"), "int8")


@pytest.mark.unit
def test_vae_checkpoint_reader_accepts_the_published_layout_only(tmp_path):
    good = tmp_path / "good.pth"
    torch.save({"state_dict": {"decoder.model.0.bias": torch.zeros(3)}, "metadata": {"kwargs": dict(PUBLISHED_VAE_KWARGS)}}, good)
    tensors, kwargs = read_vae_checkpoint(good)
    assert set(tensors) == {"decoder.model.0.bias"} and kwargs["decoder_rates"] == [8, 5, 4, 3, 2] and kwargs["continuous"] is True
    bare = tmp_path / "bare.pth"
    torch.save({"decoder.model.0.bias": torch.zeros(3)}, bare)
    with pytest.raises(ValueError, match="not a checkpoint with a state_dict"):
        read_vae_checkpoint(bare)
    cfg = dac_decoder_config(kwargs, PUBLISHED_VAE_CONFIG)
    assert (cfg.latent_dim, cfg.channels, cfg.rates, cfg.out_channels, cfg.sample_rate) == (128, 2048, (8, 5, 4, 3, 2), 1, 48000)


# --------------------------------------------------------------------------- generation


@pytest.mark.unit
def test_tiny_generate_is_exact_seeded_and_reports(tiny_runtime):
    ticks = []
    settings = contract.MossSoundEffectSettings(duration_s=10.0, seed=11, steps=3)
    result = tiny_runtime.generate("dog barking", settings, lambda s, d, t: ticks.append((s, d, t)))
    assert result.audio.shape == (1, 480_000) and result.audio.dtype == np.float32 and result.frames == 1500
    assert result.sample_rate == 48_000 and result.duration_s == 10.0 and np.isfinite(result.audio).all()
    assert ticks == [("encode", 1, 1), ("diffusion", 1, 3), ("diffusion", 2, 3), ("diffusion", 3, 3), ("vae", 1, 1)]
    assert set(result.timings) == {"encode", "diffusion", "vae", "total"}
    d = result.details
    assert d["seed"] == 11 and d["prompt"] == "dog barking duration: 10.0s" and d["prompt_tokens"] == 4 and d["negative_prompt_tokens"] == 0
    assert d["sigmas"] == pytest.approx([1.0, 0.909091, 0.714286], abs=1e-6) and d["guidance_scale"] == 4.0 and d["frames"] == 1500
    assert d["context_tokens"] == 512 and d["rendered_seconds"] == 30 and d["dtypes"] == {"model": "float32", "vae": "float32"}
    assert result.dtype == "float32" and result.device == "cpu" and result.runtime == "torch"
    again = tiny_runtime.generate("dog barking", settings)
    assert np.array_equal(again.audio, result.audio)  # same seed, same bytes
    other = tiny_runtime.generate("dog barking", contract.MossSoundEffectSettings(duration_s=10.0, seed=12, steps=3))
    assert not np.array_equal(other.audio, result.audio)
    unguided = tiny_runtime.generate("dog barking", contract.MossSoundEffectSettings(duration_s=10.0, seed=11, steps=3, guidance_scale=1.0))
    assert not np.array_equal(unguided.audio, result.audio) and unguided.details["guidance_scale"] == 1.0
    negative = tiny_runtime.generate("dog barking", contract.MossSoundEffectSettings(duration_s=10.0, seed=11, steps=3, negative_prompt="music, speech"))
    assert negative.details["negative_prompt"] == "music, speech" and negative.details["negative_prompt_tokens"] == 2
    assert not np.array_equal(negative.audio, result.audio)


@pytest.mark.unit
def test_the_whole_clip_is_rendered_and_cut_to_the_requested_length(tiny_runtime):
    """The latent is always 1500 frames (30 s): a shorter request is the same trajectory, cut."""

    short = tiny_runtime.generate("rain", contract.MossSoundEffectSettings(duration_s=2.56, seed=1, steps=1))
    assert short.audio.shape == (1, 124_800) and short.details["prompt"] == "rain duration: 2.6s"
    full = tiny_runtime.generate("rain", contract.MossSoundEffectSettings(duration_s=30.0, seed=1, steps=1))
    assert full.audio.shape == (1, 1_440_000)
    # The two prompts differ (the duration tag), so the audio differs; the frame count does not.
    assert short.frames == full.frames == 1500


@pytest.mark.unit
def test_random_seed_is_drawn_when_none_is_given(tiny_runtime):
    result = tiny_runtime.generate("rain", contract.MossSoundEffectSettings(duration_s=0.1, steps=1))
    assert isinstance(result.details["seed"], int) and result.audio.shape == (1, 4_800)


@pytest.mark.unit
def test_generate_refuses_before_load_and_concurrent_calls(tmp_path):
    runtime = TorchMossSoundEffectRuntime(Snapshot(root=tmp_path), device="cpu")
    with pytest.raises(RuntimeError, match="load\\(\\) must be called"):
        runtime.generate("rain", contract.MossSoundEffectSettings(duration_s=1.0))
    with pytest.raises(TypeError, match="Unknown TorchMossSoundEffectRuntime option"):
        TorchMossSoundEffectRuntime(Snapshot(root=tmp_path), device="cpu", vae_chunk_frames=64)
    with pytest.raises(TypeError, match="Snapshot"):
        TorchMossSoundEffectRuntime(tmp_path, device="cpu")
    assert runtime.describe()["loaded_components"] == [] and runtime.is_loaded is False
    with pytest.raises(FileNotFoundError, match="transformer/diffusion_pytorch_model.safetensors"):
        runtime.load()  # an empty directory: the missing files are named before anything is read
    runtime._guard.acquire()
    try:
        with pytest.raises(RuntimeError, match="another call is running"):
            runtime.load()
    finally:
        runtime._guard.release()


@pytest.mark.unit
def test_load_checks_the_repository_against_the_contract_before_reading_weights(tmp_path):
    for rel in contract.REQUIRED_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0")
    (tmp_path / "scheduler" / "scheduler_config.json").write_text(json.dumps({"shift": 5.0, "sigma_min": 0.0, "extra_one_step": True, "num_train_timesteps": 1000}))
    (tmp_path / "model_index.json").write_text(json.dumps({"sample_rate": 44100, "max_inference_seconds": 30}))
    runtime = TorchMossSoundEffectRuntime(Snapshot(root=tmp_path), device="cpu", tokenizer=FakeTokenizer())
    with pytest.raises(ValueError, match="48 kHz, 30 s clips"):
        runtime.load()
    (tmp_path / "model_index.json").write_text(json.dumps({"sample_rate": 48000, "max_inference_seconds": 30}))
    (tmp_path / "scheduler" / "scheduler_config.json").write_text(json.dumps({"shift": 5.0, "sigma_min": 0.001, "extra_one_step": True}))
    with pytest.raises(ValueError, match="flow-matching schedule"):
        runtime.load()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text(json.dumps({"shift": 5.0, "sigma_min": 0.0, "extra_one_step": True}))
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({**PUBLISHED_DIT, "text_dim": 1024}))
    (tmp_path / "text_encoder" / "config.json").write_text(json.dumps(PUBLISHED_TEXT))
    with pytest.raises(ValueError, match="text encoder width"):
        runtime.load()
    assert runtime.is_loaded is False


@pytest.mark.unit
def test_non_finite_activations_raise_with_stage_device_and_dtype(tiny_runtime):
    tiny_runtime._dit.head.weight = torch.nn.Parameter(torch.full_like(tiny_runtime._dit.head.weight, float("nan")), requires_grad=False)
    with pytest.raises(contract.NumericalError, match="diffusion stage on cpu in float32") as caught:
        tiny_runtime.generate("rain", contract.MossSoundEffectSettings(duration_s=1.0, seed=1, steps=1))
    assert caught.value.stage == "diffusion" and "step 0" in caught.value.detail
    tiny_runtime._dit.head.weight = torch.nn.Parameter(torch.zeros_like(tiny_runtime._dit.head.weight), requires_grad=False)
    tiny_runtime._vae.conv_out.bias = torch.nn.Parameter(torch.full_like(tiny_runtime._vae.conv_out.bias, float("nan")), requires_grad=False)  # tanh(inf) is finite
    with pytest.raises(contract.NumericalError, match="vae stage"):
        tiny_runtime.generate("rain", contract.MossSoundEffectSettings(duration_s=1.0, seed=1, steps=1))
    tiny_runtime.check_finite = False
    result = tiny_runtime.generate("rain", contract.MossSoundEffectSettings(duration_s=1.0, seed=1, steps=1))
    assert not np.isfinite(result.audio).all()  # without the checks the values come back as they are; the backend refuses them


@pytest.mark.unit
def test_snapshot_completeness_checks(tmp_path):
    assert weights.missing_files(tmp_path) == list(contract.REQUIRED_FILES)
    for rel in contract.REQUIRED_FILES[:-1]:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0")
    assert weights.missing_files(tmp_path) == ["vae/vae_128d_48k.pth"]
    with pytest.raises(FileNotFoundError, match="vae/vae_128d_48k.pth"):
        weights.resolve_snapshot(model_dir=str(tmp_path))
    (tmp_path / "vae" / "vae_128d_48k.pth").write_bytes(b"\0")
    snapshot = weights.resolve_snapshot(model_dir=str(tmp_path))
    assert snapshot.transformer == tmp_path / "transformer" and snapshot.vae == tmp_path / "vae" / "vae_128d_48k.pth"
    assert snapshot.text_encoder == tmp_path / "text_encoder" and snapshot.tokenizer == tmp_path / "tokenizer" / "tokenizer.json"
    assert snapshot.as_dict() == {"model": str(tmp_path)}
    assert weights.REPOSITORY == {"repo_id": contract.MODEL_ID, "allow_patterns": list(contract.ALLOW_PATTERNS), "size_bytes": 11_225_706_220}
    assert weights.DOWNLOAD_GB == 11.23 and len(contract.ALLOW_PATTERNS) == 11
    with pytest.raises(FileNotFoundError, match="does not exist"):
        weights.resolve_snapshot(model_dir=str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError):
        weights.resolve_snapshot(local_files_only=True, cache_dir=str(tmp_path / "empty-cache"))  # nothing cached, nothing fetched
