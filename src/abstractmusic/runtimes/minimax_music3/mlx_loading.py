"""Load the published MiniMax Music 3 safetensors straight into the MLX networks.

No conversion step and no converted copy on disk: `mx.load` maps each tensor lazily, the
renames/transposes below are lazy MLX ops, and every network is materialized one block
at a time so the transient source tensors (float32 for the flow transformer) never pile
up. The vocoder's weight-norm parametrization (``weight_g``, ``weight_v``) is folded into
plain conv weights here.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .contract import AUDIO_CODE_OFFSET, AUDIO_END_TOKEN_ID, SEMANTIC_VOCAB_SIZE
from .mlx_models import ConditionEncoder, DepthDecoder, FlowTransformer, GlobalLM, Vocoder
from .weights import component_config, component_weight_files

# Rows of the language-model head the sampler can draw: the semantic codes, then the end
# token. Sampled index i < SEMANTIC_VOCAB_SIZE is semantic code i; index SEMANTIC_VOCAB_SIZE
# is the end of the song.
HEAD_ROWS = SEMANTIC_VOCAB_SIZE + 1
END_INDEX = SEMANTIC_VOCAB_SIZE

DTYPES: Dict[str, mx.Dtype] = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}


def dtype_name(dtype: mx.Dtype) -> str:
    for name, value in DTYPES.items():
        if value == dtype:
            return name
    return str(dtype)


def read_tensors(snapshot_dir, component: str) -> Dict[str, mx.array]:
    tensors: Dict[str, mx.array] = {}
    for path in component_weight_files(snapshot_dir, component):
        tensors.update(mx.load(str(path)))
    return tensors


def _conv_weight(torch_weight: mx.array) -> mx.array:
    """torch Conv1d (out, in, k) -> MLX (out, k, in)."""

    return torch_weight.transpose(0, 2, 1)


def _conv_transpose_weight(torch_weight: mx.array) -> mx.array:
    """torch ConvTranspose1d (in, out, k) -> MLX (out, k, in)."""

    return torch_weight.transpose(1, 2, 0)


def fold_weight_norm(weight_g: mx.array, weight_v: mx.array) -> mx.array:
    """`g * v / ||v||`, the norm taken over every axis but the first (torch `weight_norm(dim=0)`)."""

    v = weight_v.astype(mx.float32)
    norm = mx.sqrt(mx.sum(v * v, axis=tuple(range(1, v.ndim)), keepdims=True))
    return v * (weight_g.astype(mx.float32) / norm)


def _apply(
    model: nn.Module,
    pairs: List[Tuple[str, mx.array]],
    dtype: mx.Dtype,
    groups: Iterable[nn.Module],
    keep_float32: Callable[[str], bool] = lambda name: False,
    after_group: Optional[Callable[[nn.Module], None]] = None,
) -> None:
    """Load `pairs` strictly, cast, then materialize group by group.

    `pairs` is consumed (cleared): once the lazy parameters are installed, nothing but
    their own graphs references the source tensors, so evaluating a group frees that
    group's source buffers (float32 originals, pre-quantization bf16) right away and the
    peak stays near the final footprint instead of source + final.
    """

    cast = [(name, value if keep_float32(name) else value.astype(dtype)) for name, value in pairs]
    pairs.clear()
    model.load_weights(cast, strict=True)
    cast.clear()
    for group in groups:
        if after_group is not None:
            after_group(group)
        mx.eval(group.parameters())
    mx.eval(model.parameters())


def load_language_model(
    snapshot_dir,
    dtype: mx.Dtype,
    *,
    bits: Optional[int] = None,
    group_size: int = 64,
) -> GlobalLM:
    config = component_config(snapshot_dir, "language_model")
    if config.get("tie_word_embeddings"):
        raise ValueError("MiniMax Music 3 language model is expected to have an untied head")
    model = GlobalLM(config, HEAD_ROWS)
    tensors = read_tensors(snapshot_dir, "language_model")
    head = tensors.pop("lm_head.weight")
    pairs: List[Tuple[str, mx.array]] = []
    for name, value in tensors.items():
        if not name.startswith("model."):
            raise KeyError(f"unexpected language-model tensor {name!r}")
        name = name[len("model."):]
        name = re.sub(r"^(layers\.\d+\.)mlp\.", r"\1", name)
        pairs.append((name, value))
    rows = mx.concatenate(
        [head[AUDIO_CODE_OFFSET:AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE], head[AUDIO_END_TOKEN_ID:AUDIO_END_TOKEN_ID + 1]],
        axis=0,
    )
    pairs.append(("head.weight", rows))
    del tensors, head, rows

    quantize = None
    if bits is not None:
        if int(bits) != 8:
            raise ValueError(f"only 8-bit language-model quantization is supported, got {bits!r}")
        layer_ids = {id(layer) for layer in model.layers}

        def quantize(group: nn.Module) -> None:
            # Quantize the decoder blocks before they materialize, so the bf16 copy of a
            # block only ever exists transiently. Embedding, norm and head stay unquantized.
            if id(group) in layer_ids:
                nn.quantize(group, group_size=int(group_size), bits=int(bits))

    groups: List[nn.Module] = [model.embed_tokens, model.head, model.norm, *model.layers]
    _apply(model, pairs, dtype, groups, after_group=quantize)
    return model


def load_depth_decoder(snapshot_dir, dtype: mx.Dtype) -> DepthDecoder:
    config = component_config(snapshot_dir, "rvq_depth_decoder")
    model = DepthDecoder(config)
    pairs = list(read_tensors(snapshot_dir, "rvq_depth_decoder").items())
    _apply(model, pairs, dtype, [model.audio_embeddings, *model.layers, *model.audio_heads])
    return model


def load_condition_encoder(snapshot_dir, dtype: mx.Dtype) -> ConditionEncoder:
    config = component_config(snapshot_dir, "condition_encoder")
    model = ConditionEncoder(config)
    pairs = []
    for name, value in read_tensors(snapshot_dir, "condition_encoder").items():
        if name == "proj.weight":
            value = _conv_weight(value)
        pairs.append((name, value))
    # The layer-mixing logits and scale stay float32: softmax over 8 values is free.
    _apply(model, pairs, dtype, [model], keep_float32=lambda n: n in ("layer_weight_logits", "layer_scale"))
    return model


_FLOW_RENAMES = (
    (r"^time_proj\.weight$", "time_embed.fourier_weight"),
    (r"^preprocess_conv\.weight$", "preprocess.weight"),
    (r"^postprocess_conv\.weight$", "postprocess.weight"),
    (r"^transformer_blocks\.", "blocks."),
    (r"\.attn\.to_out\.0\.", ".attn.to_out."),
)


def load_flow_transformer(snapshot_dir, dtype: mx.Dtype) -> FlowTransformer:
    config = component_config(snapshot_dir, "transformer")
    model = FlowTransformer(config)
    pairs = []
    for name, value in read_tensors(snapshot_dir, "transformer").items():
        for pattern, replacement in _FLOW_RENAMES:
            name = re.sub(pattern, replacement, name)
        if name in ("preprocess.weight", "postprocess.weight"):
            value = value[:, :, 0]  # 1x1 conv == linear
        pairs.append((name, value))
    # Random Fourier projection is kept in float32: it multiplies t by up to ~100s of radians.
    _apply(
        model,
        pairs,
        dtype,
        [model.time_embed, model.preprocess, model.proj_in, *model.blocks],
        keep_float32=lambda n: n == "time_embed.fourier_weight",
    )
    return model


def vocoder_pairs(tensors: Dict[str, mx.array]) -> List[Tuple[str, mx.array]]:
    """Checkpoint tensors -> MLX vocoder parameters (weight norm folded, layouts converted)."""

    pairs: List[Tuple[str, mx.array]] = []
    for name in sorted(tensors):
        value = tensors[name]
        if name.endswith(".weight_v"):
            continue
        if name.endswith(".weight_g"):
            prefix = name[: -len(".weight_g")]
            folded = fold_weight_norm(value, tensors[prefix + ".weight_v"])
            if prefix.endswith("conv_t1"):
                pairs.append((prefix + ".weight", _conv_transpose_weight(folded)))
            else:
                pairs.append((prefix + ".weight", _conv_weight(folded)))
        elif name.endswith(".alpha"):
            pairs.append((name, value.reshape(-1)))
        elif name == "dec_in_proj.weight":
            pairs.append((name, _conv_weight(value)))
        else:
            pairs.append((name, value))
    return pairs


def load_vocoder(snapshot_dir, dtype: mx.Dtype) -> Vocoder:
    config = component_config(snapshot_dir, "vocoder")
    model = Vocoder(config)
    pairs = vocoder_pairs(read_tensors(snapshot_dir, "vocoder"))
    _apply(model, pairs, dtype, [model.conv_in, *model.blocks])
    return model
