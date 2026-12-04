"""Hugging Face cache layouts for tests, written where the backends look (the hermetic cache root
the autouse `hermetic_availability` fixture sets): what a real run has on disk, no real weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

#: A Diffusers pipeline index naming model and weightless components, as ACE-Step's does.
PIPELINE_INDEX = {
    "_class_name": "AceStepPipeline",
    "transformer": ["diffusers", "AceStepTransformer1DModel"],
    "vae": ["diffusers", "AutoencoderOobleck"],
    "text_encoder": ["transformers", "Qwen3Model"],
    "tokenizer": ["transformers", "Qwen2TokenizerFast"],
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
}
_COMPONENT_FILES = {
    "transformer": "diffusion_pytorch_model.safetensors",
    "vae": "diffusion_pytorch_model.safetensors",
    "text_encoder": "model.safetensors",
    "tokenizer": "tokenizer.json",
    "scheduler": "scheduler_config.json",
}


def cache_whole_pipeline(repo_id: str, *, cache_root: Optional[Path] = None) -> Path:
    """A complete Diffusers pipeline snapshot of `repo_id` (every component of its
    `model_index.json`, placeholder files; `availability.whole_repository_complete` passes), with
    `refs/main`. No `transformer/config.json`: a checkpoint's turbo flag stays unknown from the cache."""

    from abstractmusic.availability import hf_cache_root

    root = cache_root if cache_root is not None else hf_cache_root()
    repo = root / ("models--" + repo_id.replace("/", "--"))
    snapshot = repo / "snapshots" / ("c" * 40)
    (snapshot).mkdir(parents=True, exist_ok=True)
    (snapshot / "model_index.json").write_text(json.dumps(PIPELINE_INDEX))
    for component, name in _COMPONENT_FILES.items():
        (snapshot / component).mkdir(exist_ok=True)
        (snapshot / component / name).write_bytes(b"\0")
    (repo / "refs").mkdir(exist_ok=True)
    (repo / "refs" / "main").write_text("c" * 40)
    return snapshot
