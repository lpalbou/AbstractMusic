"""Load MiniMax Music 3 safetensors into the MLX networks.

Two layouts are read:

* the published repository: `mx.load` maps each tensor lazily, the renames/transposes
  below are lazy MLX ops, and every network is materialized one block at a time so the
  transient source tensors (float32 for the flow transformer) never pile up. The
  vocoder's weight-norm parametrization (``weight_g``, ``weight_v``) is folded into
  plain conv weights here;
* an MLX package written by `mlx_package.save_package`: a component whose `config.json`
  carries `PACKAGE_KEY` holds MLX parameter names in their final dtypes, quantized
  modules stored packed. Its widths are read from the tensor shapes, so a package with
  mixed widths needs no description beyond its own tensors.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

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

#: Key in a component's `config.json` marking weights written by `mlx_package.save_package`.
PACKAGE_KEY = "abstractmusic_mlx_package"
#: The package layout this loader reads.
PACKAGE_FORMAT = 1
#: Components a package may store quantized; the others are the published files, unchanged.
PACKAGED_COMPONENTS = ("language_model", "transformer")
#: Widths and group sizes `mx.quantize` (affine) supports.
QUANT_BITS = (2, 3, 4, 5, 6, 8)
QUANT_GROUPS = (32, 64, 128)

#: (module path, module) -> False (keep as floats) or {"bits": .., "group_size": ..}.
QuantRule = Callable[[str, nn.Module], Union[bool, Dict[str, Any]]]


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


def package_info(snapshot_dir, component: str = "language_model") -> Optional[Dict[str, Any]]:
    """The package record of one component (`config.json[PACKAGE_KEY]`), or None for published weights."""

    try:
        info = component_config(snapshot_dir, component).get(PACKAGE_KEY)
    except (OSError, ValueError):
        return None
    if info is None:
        return None
    if not isinstance(info, dict) or info.get("format") != PACKAGE_FORMAT:
        raise ValueError(
            f"{component}/config.json: {PACKAGE_KEY} must be a record with format {PACKAGE_FORMAT}, got {info!r}; "
            "this package was written by another version of abstractmusic."
        )
    return info


def _quantize(model: nn.Module, rule: QuantRule) -> None:
    """Replace the modules `rule` selects by their quantized form (lazy: nothing is computed here)."""

    def settings(path: str, module: nn.Module):
        chosen = rule(path, module) if hasattr(module, "to_quantized") else False
        if not chosen:
            return False
        bits, group = int(chosen["bits"]), int(chosen["group_size"])
        if bits not in QUANT_BITS or group not in QUANT_GROUPS:
            raise ValueError(f"{path}: bits must be one of {QUANT_BITS} and group_size one of {QUANT_GROUPS}, got {chosen!r}")
        return {"bits": bits, "group_size": group, "mode": "affine"}

    nn.quantize(model, class_predicate=settings)


def quantization_summary(model: nn.Module) -> Dict[str, int]:
    """{"8-bit group 64": number of modules, ...} over the quantized modules of `model`."""

    counts: Dict[str, int] = {}
    for _, module in model.named_modules():
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            label = f"{module.bits}-bit group {module.group_size}"
            counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _apply(
    model: nn.Module,
    pairs: List[Tuple[str, mx.array]],
    dtype: mx.Dtype,
    groups: Callable[[], Iterable[nn.Module]],
    keep_float32: Callable[[str], bool] = lambda name: False,
    quantize: Optional[QuantRule] = None,
) -> None:
    """Load `pairs` strictly, cast, then materialize group by group.

    `pairs` is consumed (cleared): once the lazy parameters are installed, nothing but
    their own graphs references the source tensors, so evaluating a group frees that
    group's source buffers (float32 originals, pre-quantization bf16) right away and the
    peak stays near the final footprint instead of source + final. `quantize` swaps the
    selected modules for quantized ones before anything materializes, so the float copy
    of a quantized module only ever exists transiently. `groups` is called after that.
    """

    cast = [(name, value if keep_float32(name) else value.astype(dtype)) for name, value in pairs]
    pairs.clear()
    model.load_weights(cast, strict=True)
    cast.clear()
    if quantize is not None:
        _quantize(model, quantize)
    for group in groups():
        mx.eval(group.parameters())
    mx.eval(model.parameters())


def _packed_settings(component: str, path: str, module: nn.Module, tensors: Dict[str, mx.array]) -> Dict[str, Any]:
    """Width and group size of one packed module, read from its tensors' shapes."""

    weight, scales = tensors.get(f"{path}.weight"), tensors[f"{path}.scales"]
    columns = int(module.weight.shape[-1])
    problem = None
    if weight is None or weight.dtype != mx.uint32 or weight.ndim != 2 or scales.ndim != 2:
        problem = "expected a packed uint32 weight beside its scales"
    else:
        bits, bits_rest = divmod(int(weight.shape[-1]) * 32, columns)
        group, group_rest = divmod(columns, int(scales.shape[-1]))
        if bits_rest or group_rest or bits not in QUANT_BITS or group not in QUANT_GROUPS:
            problem = f"shapes {tuple(weight.shape)} / {tuple(scales.shape)} fit no supported width for {columns} columns"
    if problem:
        raise ValueError(f"MiniMax Music 3 package, {component}: tensor {path}.weight is not readable: {problem}.")
    return {"bits": bits, "group_size": group}


def _load_packaged(model: nn.Module, snapshot_dir, component: str, groups: Callable[[], Iterable[nn.Module]]) -> None:
    """Load a component written by `mlx_package.save_package`: names and dtypes are final."""

    tensors = read_tensors(snapshot_dir, component)
    _quantize(
        model,
        lambda path, module: _packed_settings(component, path, module, tensors) if f"{path}.scales" in tensors else False,
    )
    try:
        model.load_weights(list(tensors.items()), strict=True)
    except ValueError as exc:
        raise ValueError(
            f"MiniMax Music 3 package at {snapshot_dir}: the {component} tensors do not match this version's "
            f"network ({exc}). Re-download the package, or use the abstractmusic version its card names."
        ) from exc
    tensors.clear()
    for group in groups():
        mx.eval(group.parameters())
    mx.eval(model.parameters())


def lm_blocks_rule(bits: int, group_size: int = 64) -> QuantRule:
    """The load-time `lm_bits` recipe: every linear of the decoder blocks; embedding, norm and head stay floats."""

    return lambda path, module: (
        {"bits": int(bits), "group_size": int(group_size)} if path.startswith("layers.") else False
    )


def load_language_model(
    snapshot_dir,
    dtype: mx.Dtype,
    *,
    bits: Optional[int] = None,
    group_size: int = 64,
    quantize: Optional[QuantRule] = None,
) -> GlobalLM:
    """`bits` is the load-time recipe (8-bit decoder blocks); `quantize` is any rule (package building)."""

    config = component_config(snapshot_dir, "language_model")
    if config.get("tie_word_embeddings"):
        raise ValueError("MiniMax Music 3 language model is expected to have an untied head")
    model = GlobalLM(config, HEAD_ROWS)

    def groups() -> List[nn.Module]:
        return [model.embed_tokens, model.head, model.norm, *model.layers]

    if config.get(PACKAGE_KEY):
        if bits is not None or quantize is not None:
            raise ValueError("this MiniMax Music 3 package is already quantized; it cannot be quantized again at load")
        _load_packaged(model, snapshot_dir, "language_model", groups)
        return model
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

    if bits is not None:
        if quantize is not None:
            raise ValueError("give bits or a quantize rule, not both")
        if int(bits) != 8:
            raise ValueError(f"only 8-bit language-model quantization is supported, got {bits!r}")
        quantize = lm_blocks_rule(int(bits), int(group_size))
    _apply(model, pairs, dtype, groups, quantize=quantize)
    return model


def load_depth_decoder(snapshot_dir, dtype: mx.Dtype) -> DepthDecoder:
    config = component_config(snapshot_dir, "rvq_depth_decoder")
    model = DepthDecoder(config)
    pairs = list(read_tensors(snapshot_dir, "rvq_depth_decoder").items())
    _apply(model, pairs, dtype, lambda: [model.audio_embeddings, *model.layers, *model.audio_heads])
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
    _apply(model, pairs, dtype, lambda: [model], keep_float32=lambda n: n in ("layer_weight_logits", "layer_scale"))
    return model


_FLOW_RENAMES = (
    (r"^time_proj\.weight$", "time_embed.fourier_weight"),
    (r"^preprocess_conv\.weight$", "preprocess.weight"),
    (r"^postprocess_conv\.weight$", "postprocess.weight"),
    (r"^transformer_blocks\.", "blocks."),
    (r"\.attn\.to_out\.0\.", ".attn.to_out."),
)


def load_flow_transformer(snapshot_dir, dtype: mx.Dtype, *, quantize: Optional[QuantRule] = None) -> FlowTransformer:
    config = component_config(snapshot_dir, "transformer")
    model = FlowTransformer(config)

    def groups() -> List[nn.Module]:
        return [model.time_embed, model.preprocess, model.proj_in, *model.blocks]

    if config.get(PACKAGE_KEY):
        if quantize is not None:
            raise ValueError("this MiniMax Music 3 package is already quantized; it cannot be quantized again at load")
        _load_packaged(model, snapshot_dir, "transformer", groups)
        return model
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
        groups,
        keep_float32=lambda n: n == "time_embed.fourier_weight",
        quantize=quantize,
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
    _apply(model, pairs, dtype, lambda: [model.conv_in, *model.blocks])
    return model
