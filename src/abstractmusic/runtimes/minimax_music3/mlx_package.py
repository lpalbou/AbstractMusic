"""Write a pre-quantized MiniMax Music 3 package for the MLX runtime.

A package is a directory laid out like the published repository. The language model and
the flow transformer are stored as MLX parameters in their final dtypes, with the modules
a recipe selects quantized and packed; the depth decoder, the condition encoder, the
vocoder and the tokenizer are the published files, copied unchanged. `mlx_loading` reads
such a directory without any setting: the widths come from the tensor shapes.

    python -m abstractmusic.runtimes.minimax_music3.mlx_package SOURCE_DIR OUT_DIR --recipe 8bit

Building loads one component at a time (peak memory near the largest quantized component).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from . import mlx_loading as loading
from .contract import MODEL_ID
from .weights import component_config, component_weight_files, missing_components

#: One rule: (regular expression over the module path, bits, group size). The first rule
#: that matches a module decides; a module no rule matches stays floats (bfloat16).
Rule = Tuple[str, int, int]

#: Modules that stay floats in every recipe, whatever its rules say: the runtime reads its
#: compute dtype from their weights (`FlowTransformer.dtype`, `_TimeEmbedding`), and the
#: language-model head is 16385 rows the sampler reads at full precision.
KEEP_FLOAT = {
    "language_model": (r"^head$",),
    "transformer": (r"^proj_in$", r"^time_embed\.", r"^preprocess$", r"^proj_out$", r"^postprocess$"),
}

#: Built-in recipes.
#: "8bit": every linear of the language-model blocks and of the flow blocks, and the token
#: embedding, at 8 bits (group 64).
#: "4bit": the language-model blocks at 4 bits (group 32); the token embedding and the flow
#: blocks stay at 8 bits (4 bits there would save 1.6 GB of a 9.4 GB package).
RECIPES: Dict[str, Dict[str, List[Rule]]] = {
    "8bit": {
        "language_model": [(r"^embed_tokens$", 8, 64), (r"^layers\.", 8, 64)],
        "transformer": [(r"^blocks\.", 8, 64)],
    },
    "4bit": {
        "language_model": [(r"^embed_tokens$", 8, 64), (r"^layers\.", 4, 32)],
        "transformer": [(r"^blocks\.", 8, 64)],
    },
}

_WEIGHT_FILE = {"language_model": "model.safetensors", "transformer": "diffusion_pytorch_model.safetensors"}
_COPIED = ("rvq_depth_decoder", "condition_encoder", "vocoder", "tokenizer")
_TOP_LEVEL = ("config.json", "LICENSE")


def rule_from(component: str, rules: Sequence[Rule]) -> loading.QuantRule:
    compiled = [(re.compile(pattern), int(bits), int(group)) for pattern, bits, group in rules]
    keep = [re.compile(pattern) for pattern in KEEP_FLOAT[component]]

    def rule(path: str, module: nn.Module):
        if any(pattern.search(path) for pattern in keep):
            return False
        for pattern, bits, group in compiled:
            if pattern.search(path):
                return {"bits": bits, "group_size": group}
        return False

    return rule


def _save_component(model: nn.Module, source_dir: Path, out_dir: Path, component: str, rules: Sequence[Rule],
                    record: Dict[str, Any]) -> Dict[str, Any]:
    folder = out_dir / component
    folder.mkdir(parents=True)
    tensors = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(folder / _WEIGHT_FILE[component]), tensors, metadata={"format": "mlx"})
    summary = loading.quantization_summary(model)
    config = component_config(source_dir, component)
    config[loading.PACKAGE_KEY] = {
        **record,
        "quantization": {
            "mode": "affine",
            "rules": [[pattern, int(bits), int(group)] for pattern, bits, group in rules],
            "kept_as_floats": list(KEEP_FLOAT[component]),
            "modules": summary,
        },
    }
    with (folder / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")
    size = (folder / _WEIGHT_FILE[component]).stat().st_size
    return {"modules": summary, "bytes": size}


def save_package(
    source_dir: Any,
    out_dir: Any,
    recipe: Dict[str, Sequence[Rule]],
    *,
    recipe_name: str,
    source_repo: str = MODEL_ID,
    source_revision: Optional[str] = None,
) -> Dict[str, Any]:
    """Write the package for `recipe` to `out_dir` (which must not exist or be empty)."""

    from ... import __version__

    source, out = Path(str(source_dir)).expanduser(), Path(str(out_dir)).expanduser()
    missing = missing_components(source)
    if missing:
        raise FileNotFoundError(f"MiniMax Music 3 snapshot at {source} is incomplete; missing: {', '.join(missing)}")
    if loading.package_info(source) is not None:
        raise ValueError(f"{source} is already a package; build from the published weights ({MODEL_ID}).")
    unknown = set(recipe) - set(loading.PACKAGED_COMPONENTS)
    if unknown:
        raise ValueError(f"A recipe covers {loading.PACKAGED_COMPONENTS}; got {sorted(unknown)}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; nothing was written.")
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "format": loading.PACKAGE_FORMAT,
        "recipe": str(recipe_name),
        "dtype": "bfloat16",
        "source": {"repo": str(source_repo), "revision": source_revision},
        "written_by": {"abstractmusic": __version__, "mlx": mx.__version__},
    }
    report: Dict[str, Any] = {"recipe": str(recipe_name), "components": {}}

    lm_rules = list(recipe.get("language_model") or [])
    lm = loading.load_language_model(source, mx.bfloat16, quantize=rule_from("language_model", lm_rules))
    report["components"]["language_model"] = _save_component(lm, source, out, "language_model", lm_rules, record)
    del lm
    mx.clear_cache()

    flow_rules = list(recipe.get("transformer") or [])
    flow = loading.load_flow_transformer(source, mx.bfloat16, quantize=rule_from("transformer", flow_rules))
    report["components"]["transformer"] = _save_component(flow, source, out, "transformer", flow_rules, record)
    del flow
    mx.clear_cache()

    for name in _COPIED:
        (out / name).mkdir()
        files = [source / name / "config.json", *component_weight_files(source, name)] if name != "tokenizer" else [
            path for path in sorted((source / name).iterdir()) if path.is_file()
        ]
        index = source / name / "diffusion_pytorch_model.safetensors.index.json"
        if index.is_file():
            files.append(index)
        for path in files:
            shutil.copy2(path, out / name / path.name)  # follows the cache's symlinks: real files
    for name in _TOP_LEVEL:
        if (source / name).is_file():
            shutil.copy2(source / name, out / name)
    report["bytes"] = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="Directory holding the published MiniMax Music 3 component folders.")
    parser.add_argument("out", help="Directory to write the package into (must not exist or be empty).")
    parser.add_argument("--recipe", required=True, help=f"One of {sorted(RECIPES)}, or a JSON file "
                        '{"language_model": [[regex, bits, group], ...], "transformer": [...]}.')
    parser.add_argument("--name", default=None, help="Recipe name recorded in the package (default: the recipe).")
    parser.add_argument("--source-revision", default=None, help="Revision of the source repository, recorded.")
    args = parser.parse_args(argv)
    if args.recipe in RECIPES:
        recipe: Dict[str, Any] = RECIPES[args.recipe]
        name = args.name or args.recipe
    else:
        with open(args.recipe, "r", encoding="utf-8") as handle:
            recipe = json.load(handle)
        name = args.name or Path(args.recipe).stem
    report = save_package(args.source, args.out, recipe, recipe_name=name, source_revision=args.source_revision)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
