"""The HeartMuLa torch runtime against explicit formulas, on tiny random weights (no download)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from abstractmusic.runtimes import torch_common as tc  # noqa: E402
from abstractmusic.runtimes.heartmula import contract  # noqa: E402
from abstractmusic.runtimes.heartmula import torch_modules as tm  # noqa: E402
from abstractmusic.runtimes.heartmula.torch_runtime import TorchHeartMuLaRuntime, resolve_dtypes  # noqa: E402
from abstractmusic.runtimes.heartmula.weights import Snapshots  # noqa: E402

TINY_LLAMA = tm.LlamaConfig(layers=2, dim=16, heads=2, kv_heads=1, intermediate=24)
TINY_DEPTH = tm.LlamaConfig(layers=1, dim=16, heads=2, kv_heads=1, intermediate=24)
TINY_MODEL = tm.HeartMuLaConfig(backbone=TINY_LLAMA, decoder=TINY_DEPTH, muq_dim=4)
TINY_CODEC = tm.CodecConfig(dim=8, codebook_dim=4, head_dim=4, heads=2, in_channels=256 + 256 + 8, layers=1, layers_2=1, init_channel=2)


def _randomize(module: torch.nn.Module, scale: float = 0.05, seed: int = 0) -> torch.nn.Module:
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, p in module.named_parameters():
        t = torch.randn(tuple(p.shape), generator=g) * scale
        if name.endswith(("norm", "sa_norm", "mlp_norm", "attn_norm")):
            t = 1.0 + t
        if "act" in name:
            t = torch.full(tuple(p.shape), 0.25)
        tensors[name] = t
    tc.assign_parameters(module, tensors)
    return module.eval()


class FakeTokenizer:
    def encode(self, text):
        class E:
            pass

        e = E()
        e.ids = [contract.TEXT_BOS_ID] + [5] * max(1, len(str(text).split())) + [contract.TEXT_EOS_ID]
        return e

    def token_to_id(self, token):
        return {"<|begin_of_text|>": contract.TEXT_BOS_ID, "<|end_of_text|>": contract.TEXT_EOS_ID}.get(token)

    def get_vocab_size(self, with_added_tokens=True):
        return contract.TEXT_VOCAB_SIZE


@pytest.fixture
def tiny_runtime(tmp_path):
    """A loaded runtime with tiny random networks (its loaders replaced)."""

    snapshots = Snapshots(model=tmp_path, codec=tmp_path, tokenizer=tmp_path)
    runtime = TorchHeartMuLaRuntime(snapshots, device="cpu", dtype="float32", tokenizer=FakeTokenizer())
    runtime._model_config = TINY_MODEL
    runtime._codec_config = TINY_CODEC
    runtime._model = _randomize(tm.HeartMuLaModel(TINY_MODEL), seed=1)
    runtime._codec = {
        "rvq": _randomize(tm.CodecRvq(TINY_CODEC), seed=2),
        "estimator": _randomize(tm.FlowEstimator(TINY_CODEC), seed=3),
        "decoder": _randomize(tm.ScalarDecoder(TINY_CODEC), seed=4),
    }
    runtime._ready = True
    return runtime


# --------------------------------------------------------------------------- building blocks


@pytest.mark.unit
def test_parameter_plans_name_every_parameter_of_the_published_configs():
    """Each plan builds exactly the module's parameters (meta tensors: nothing is read)."""

    cfg = tm.HeartMuLaConfig.from_json({"backbone_flavor": "llama-3B", "decoder_flavor": "llama-300M"})
    codec = tm.CodecConfig.from_json({})
    for module, plan in (
        (tm.HeartMuLaModel(cfg), tm.HeartMuLaModel.parameter_plan(cfg)),
        (tm.CodecRvq(codec), tm.CodecRvq.parameter_plan(codec)),
        (tm.FlowEstimator(codec), tm.FlowEstimator.parameter_plan(codec)),
        (tm.ScalarDecoder(codec), tm.ScalarDecoder.parameter_plan(codec)),
    ):
        assert set(plan) == {name for name, _ in module.named_parameters()}
    assert cfg.backbone.head_dim == 128 and cfg.decoder.head_dim == 384
    with pytest.raises(ValueError, match="unknown HeartMuLa flavour"):
        tm.HeartMuLaConfig.from_json({"backbone_flavor": "llama-7B", "decoder_flavor": "llama-300M"})


@pytest.mark.unit
def test_interleaved_rotary_matches_the_complex_rotation():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 5, 8)
    inv = tc.rotary_inverse_frequencies(8, 10_000.0)
    pos = torch.arange(5)
    angles = pos.float()[:, None] * inv[None, :]
    out = tc.apply_rotary_interleaved(x, angles.cos(), angles.sin())
    pairs = torch.view_as_complex(x.reshape(1, 2, 5, 4, 2).contiguous())
    rot = torch.polar(torch.ones_like(angles), angles)
    expected = torch.view_as_real(pairs * rot[None, None]).reshape(1, 2, 5, 8)
    assert torch.allclose(out, expected, atol=1e-6)


@pytest.mark.unit
def test_llama_decoder_incremental_cache_matches_the_full_sequence():
    decoder = _randomize(tm.LlamaDecoder(TINY_LLAMA), seed=7)
    torch.manual_seed(1)
    x = torch.randn(2, 6, TINY_LLAMA.dim)
    full_cache = decoder.new_cache(2, 6, device=torch.device("cpu"), dtype=torch.float32)
    full = decoder(x, torch.arange(6), full_cache)
    cache = decoder.new_cache(2, 6, device=torch.device("cpu"), dtype=torch.float32)
    prefix = decoder(x[:, :4], torch.arange(4), cache)
    step5 = decoder(x[:, 4:5], torch.tensor([4]), cache)
    step6 = decoder(x[:, 5:6], torch.tensor([5]), cache)
    assert torch.allclose(full[:, :4], prefix, atol=1e-5)
    assert torch.allclose(full[:, 4], step5[:, 0], atol=1e-5)
    assert torch.allclose(full[:, 5], step6[:, 0], atol=1e-5)
    assert cache.length == 6 and full.dtype == torch.float32
    with pytest.raises(RuntimeError, match="capacity"):
        decoder(x[:, :1], torch.tensor([6]), cache)


@pytest.mark.unit
def test_frame_embedding_sums_masked_codebooks_and_substitutes_the_null_text():
    model = _randomize(tm.HeartMuLaModel(TINY_MODEL), seed=3)
    tokens = torch.tensor([[[1, 2, 3, 4, 5, 6, 7, 8, 128000]]]).repeat(2, 1, 1)
    mask = torch.ones(2, 1, 9, dtype=torch.bool)
    mask[:, :, 3] = False
    h = model.embed_frames(tokens, mask, torch.tensor([False, True]))
    expected = sum(model.audio_embeddings[tokens[0, 0, k] + k * 8197] for k in range(8) if k != 3)
    assert torch.allclose(h[0, 0], expected + model.text_embeddings[128000], atol=1e-6)
    assert torch.allclose(h[1, 0], expected + model.unconditional_text_embedding[0], atol=1e-6)
    assert torch.allclose(model.conditioning_vector(torch.zeros(4)), model.muq_linear_bias)


@pytest.mark.unit
def test_weight_norm_folding_matches_torch_parametrization():
    conv = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(3, 5, 7))
    g = conv.parametrizations.weight.original0.detach()
    v = conv.parametrizations.weight.original1.detach()
    assert torch.allclose(tc.fold_weight_norm(g, v), conv.weight.detach(), atol=1e-6)
    up = torch.nn.utils.parametrizations.weight_norm(torch.nn.ConvTranspose1d(4, 6, 8, stride=4))
    g2, v2 = up.parametrizations.weight.original0.detach(), up.parametrizations.weight.original1.detach()
    assert torch.allclose(tc.fold_weight_norm(g2, v2, dim=0 if g2.shape[0] == 4 else 1), up.weight.detach(), atol=1e-6)


@pytest.mark.unit
def test_scalar_decoder_length_and_bounded_look_ahead():
    decoder = _randomize(tm.ScalarDecoder(TINY_CODEC), seed=5)
    torch.manual_seed(2)
    latent = torch.randn(2, 128, 10)
    out = decoder(latent)
    assert out.shape == (2, 1, 10 * 1920)
    changed = latent.clone()
    changed[:, :, -1] += 1.0
    out2 = decoder(changed)
    # The first layer looks 2 latent frames ahead (kernel 5, symmetric padding); everything after it is causal.
    keep = (10 - 1 - 2) * 1920
    assert torch.allclose(out[:, :, :keep], out2[:, :, :keep], atol=1e-6)
    assert not torch.allclose(out[:, :, keep:], out2[:, :, keep:])


@pytest.mark.unit
def test_rvq_condition_is_the_summed_code_vectors_through_two_linear_maps_at_25_hz():
    rvq = _randomize(tm.CodecRvq(TINY_CODEC), seed=6)
    codes = torch.randint(0, 8192, (8, 3))
    out = rvq(codes)
    assert out.shape == (1, 6, 8)
    vectors = sum(rvq.codebooks[q][codes[q]] for q in range(8))
    e = torch.nn.functional.linear(vectors, rvq.project_out_weight, rvq.project_out_bias)
    e = torch.nn.functional.linear(e, rvq.cond_weight, rvq.cond_bias)
    assert torch.allclose(out[0, 0::2], e, atol=1e-6) and torch.allclose(out[0, 1::2], e, atol=1e-6)


@pytest.mark.unit
def test_flow_estimator_shapes_and_guidance_batch():
    estimator = _randomize(tm.FlowEstimator(TINY_CODEC), seed=8)
    inputs = torch.randn(2, 12, 520)
    out = estimator(inputs, torch.full((2,), 0.3))
    assert out.shape == (2, 12, 256) and torch.isfinite(out).all()


@pytest.mark.unit
def test_codec_chunk_plan_matches_the_reference_constants():
    assert contract.padded_code_length(100) == 372 and contract.padded_code_length(372) == 372
    assert contract.padded_code_length(1500) == 1652 and contract.padded_code_length(3000) == 3252
    chunks = contract.plan_codec_chunks(1500)
    assert [c.code_start for c in chunks] == [0, 320, 640, 960, 1280]
    assert [c.context_latents for c in chunks] == [0, 104, 104, 104, 104]
    assert len(contract.plan_codec_chunks(8)) == 1 and len(contract.plan_codec_chunks(3000)) == 10
    assert contract.CODEC_CHUNK_SAMPLES == 744 * 1920 and contract.CODEC_OVERLAP_SAMPLES == 199_680


@pytest.mark.unit
def test_prompt_encoding_contract():
    tokens = contract.encode_prompt(FakeTokenizer(), "Pop, Rock", None)
    assert tokens.tags == "<tag>pop, rock</tag>" and tokens.lyrics == "[instrumental]"
    assert tokens.tag_ids[0] == 128000 and tokens.tag_ids[-1] == 128001 and tokens.length == len(tokens.tag_ids) + 1 + len(tokens.lyric_ids)
    assert tokens.conditioning_index == len(tokens.tag_ids)
    assert contract.tags_from_prompt("Pop;  Female Vocals\nupbeat,") == "pop,female vocals,upbeat"
    assert contract.frames_for_duration(1.0) == 13 and contract.frames_for_duration(8.0) == 100 and contract.frames_for_duration(0.08) == 1
    with pytest.raises(contract.PromptTooLongError):
        contract.check_positions(2200, 6000)
    contract.check_positions(2191, 6000)
    with pytest.raises(ValueError):
        contract.encode_prompt(FakeTokenizer(), "   ", "x")


@pytest.mark.unit
def test_dtype_policy():
    dtypes, promotions = resolve_dtypes(torch.device("cpu"), "auto")
    assert dtypes == {"model": torch.float32, "codec": torch.float32} and promotions == {}
    dtypes, _ = resolve_dtypes(torch.device("mps"), "auto")
    assert dtypes == {"model": torch.bfloat16, "codec": torch.float32}
    dtypes, _ = resolve_dtypes(torch.device("cuda"), "float32")
    assert dtypes["model"] == torch.float32
    with pytest.raises(ValueError, match="float16"):
        resolve_dtypes(torch.device("cpu"), "float16")
    with pytest.raises(ValueError, match="Unknown dtype"):
        resolve_dtypes(torch.device("cpu"), "int8")


# --------------------------------------------------------------------------- sampling and the loop


@pytest.mark.unit
def test_sampling_never_returns_an_undecodable_code_and_gates_the_end_token(tiny_runtime):
    settings = contract.HeartMuLaSettings(duration_s=1.0, cfg_scale=1.0, top_k=3)
    g = torch.Generator().manual_seed(0)
    logits = torch.zeros(1, 8197)
    logits[0, [8192, 8193, 8194, 8195, 8196]] = 50.0  # the control rows dominate
    logits[0, 17] = 1.0
    for _ in range(20):
        code = int(tiny_runtime._sample(logits.clone(), settings, g, allow_eos=False))
        assert code < 8192
    assert int(tiny_runtime._sample(logits.clone(), settings, g, allow_eos=True)) == 8193
    # Guidance combines the two halves: uncond + scale * (cond - uncond).
    guided = contract.HeartMuLaSettings(duration_s=1.0, cfg_scale=3.0, top_k=1)
    cond, uncond = torch.zeros(1, 8197), torch.zeros(1, 8197)
    cond[0, 10], uncond[0, 10] = 1.0, 2.0  # guided value 2 + 3 * (1 - 2) = -1
    cond[0, 20], uncond[0, 20] = 0.5, 0.0  # guided value 1.5
    assert int(tiny_runtime._sample(torch.cat((cond, uncond)), guided, g, allow_eos=False)) == 20


@pytest.mark.unit
def test_tiny_generate_is_exact_seeded_and_reports(tiny_runtime):
    settings = contract.HeartMuLaSettings(duration_s=0.4, seed=11, codec_steps=2)
    ticks = []
    result = tiny_runtime.generate("pop, synth", "la la", settings, lambda s, d, t: ticks.append((s, d, t)))
    assert result.audio.shape == (2, 19_200) and result.audio.dtype == np.float32
    assert result.frames == 5 and result.ended_by_end_token is False and result.prompt_frames == 4 + 1 + 4
    assert result.details["codec"] == {
        "chunks": 1, "codes": 5, "codes_padded": 372, "steps": 2, "guidance_scale": 1.25,
        "window_samples": contract.CODEC_CHUNK_SAMPLES, "overlap_samples": contract.CODEC_OVERLAP_SAMPLES,
    }
    assert result.details["seed"] == 11 and result.dtype == "float32" and result.device == "cpu"
    assert [t for t in ticks if t[0] == "ar"] == [("ar", i, 5) for i in range(1, 6)]
    assert [t for t in ticks if t[0] == "codec"] == [("codec", 1, 2), ("codec", 2, 2)]
    again = tiny_runtime.generate("pop, synth", "la la", settings)
    assert np.array_equal(result.audio, again.audio)
    other = tiny_runtime.generate("pop, synth", "la la", contract.HeartMuLaSettings(duration_s=0.4, seed=12, codec_steps=2))
    assert not np.array_equal(result.audio, other.audio)


@pytest.mark.unit
def test_generate_without_guidance_runs_one_row(tiny_runtime):
    result = tiny_runtime.generate("pop", None, contract.HeartMuLaSettings(duration_s=0.16, seed=1, cfg_scale=1.0, codec_steps=1))
    assert result.frames == 2 and result.audio.shape == (2, 7_680)


@pytest.mark.unit
def test_generate_refuses_before_load_and_concurrent_calls(tmp_path):
    runtime = TorchHeartMuLaRuntime(Snapshots(model=tmp_path, codec=tmp_path, tokenizer=tmp_path), device="cpu")
    with pytest.raises(RuntimeError, match="load\\(\\) must be called"):
        runtime.generate("pop", None, contract.HeartMuLaSettings(duration_s=1.0))
    with pytest.raises(TypeError, match="Unknown TorchHeartMuLaRuntime option"):
        TorchHeartMuLaRuntime(Snapshots(model=tmp_path, codec=tmp_path, tokenizer=tmp_path), device="cpu", lm_bits=8)
    assert runtime.describe()["loaded_components"] == [] and runtime.is_loaded is False
    runtime._guard.acquire()
    try:
        with pytest.raises(RuntimeError, match="another call is running"):
            runtime.load()
    finally:
        runtime._guard.release()


@pytest.mark.unit
def test_non_finite_activations_raise_with_stage_device_and_dtype(tiny_runtime):
    bad = torch.full_like(tiny_runtime._model.codebook0_head, float("nan"))
    tiny_runtime._model.codebook0_head = torch.nn.Parameter(bad, requires_grad=False)
    with pytest.raises(contract.NumericalError, match="backbone|depth decoder|codec") as caught:
        # The backbone itself stays finite; NaN logits reach the sampler and multinomial raises.
        tiny_runtime._model.backbone.norm = torch.nn.Parameter(torch.full_like(tiny_runtime._model.backbone.norm, float("nan")), requires_grad=False)
        tiny_runtime.generate("pop", None, contract.HeartMuLaSettings(duration_s=0.16, seed=1, codec_steps=1))
    assert "device=cpu" in str(caught.value) and "float32" in str(caught.value) and "No audio was written" in str(caught.value)


@pytest.mark.unit
def test_staged_memory_mode_releases_the_language_model_before_the_codec(tiny_runtime, monkeypatch):
    tiny_runtime.memory_mode = "staged"
    model, codec = tiny_runtime._model, tiny_runtime._codec
    order = []
    monkeypatch.setattr(tiny_runtime, "_load_model", lambda: (order.append("load model"), setattr(tiny_runtime, "_model", model)))
    monkeypatch.setattr(tiny_runtime, "_load_codec", lambda: (order.append("load codec"), setattr(tiny_runtime, "_codec", codec)))
    monkeypatch.setattr(tiny_runtime, "_release_model", lambda: (order.append("release model"), setattr(tiny_runtime, "_model", None)))
    monkeypatch.setattr(tiny_runtime, "_release_codec", lambda: (order.append("release codec"), setattr(tiny_runtime, "_codec", None)))
    tiny_runtime.generate("pop", None, contract.HeartMuLaSettings(duration_s=0.16, seed=1, codec_steps=1))
    assert order == ["release codec", "load model", "release model", "load codec", "release codec"]
    assert tiny_runtime.is_loaded is True and tiny_runtime._model is None  # staged: ready, holding nothing


@pytest.mark.unit
def test_snapshots_completeness_checks(tmp_path):
    from abstractmusic.runtimes.heartmula import weights

    snaps = Snapshots(model=tmp_path / "m", codec=tmp_path / "c", tokenizer=tmp_path / "t")
    missing = weights.missing_components(snaps)
    assert any(m.startswith(contract.MODEL_ID) for m in missing) and any("tokenizer.json" in m for m in missing)
    for folder in (snaps.model, snaps.codec):
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
        (folder / "model-00001-of-00002.safetensors").write_bytes(b"\0")
    snaps.tokenizer.mkdir()
    (snaps.tokenizer / "tokenizer.json").write_text("{}")
    (snaps.tokenizer / "gen_config.json").write_text("{}")
    assert weights.missing_components(snaps) == [
        f"{contract.MODEL_ID}: model-00002-of-00002.safetensors",
        f"{contract.CODEC_MODEL_ID}: model-00002-of-00002.safetensors",
    ]
    with pytest.raises(FileNotFoundError, match="incomplete"):
        weights.resolve_snapshots(model_dir=str(snaps.model), codec_dir=str(snaps.codec), tokenizer_dir=str(snaps.tokenizer), local_files_only=True)
