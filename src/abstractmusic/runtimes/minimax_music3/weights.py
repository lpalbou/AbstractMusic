"""Locate MiniMax Music 3 weights on disk.

Runtime-neutral: this module imports neither torch nor mlx. `huggingface_hub` and
`tokenizers` are imported lazily, only when a snapshot is resolved or a tokenizer is
loaded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...errors import OptionalDependencyMissingError
from .contract import COMPONENT_FOLDERS, MODEL_ID, PACKAGE_KEY, SNAPSHOT_ALLOW_PATTERNS, verify_tokenizer

_INSTALL_HINT = (
    "Install via: pip install 'abstractmusic[minimax-music3]' (torch) "
    "or 'abstractmusic[minimax-music3-mlx]' (Apple silicon)"
)

# Weight files per component: either one safetensors file or a shard index next to shards.
_WEIGHT_CANDIDATES = {
    "language_model": ("model.safetensors.index.json", "model.safetensors"),
    "rvq_depth_decoder": ("diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model.safetensors"),
    "condition_encoder": ("diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model.safetensors"),
    "transformer": ("diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model.safetensors"),
    "vocoder": ("diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model.safetensors"),
}


def is_snapshot_dir(path: Any) -> bool:
    """True when `path` is a directory laid out like the MiniMax Music 3 repository."""

    try:
        root = Path(str(path)).expanduser()
    except Exception:
        return False
    if not root.is_dir() or not (root / "tokenizer").is_dir():
        return False
    return all((root / name / "config.json").is_file() for name in _WEIGHT_CANDIDATES)


def resolve_snapshot(
    model_id: str = MODEL_ID,
    *,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Path:
    """Return a local directory holding the component folders, downloading when allowed.

    `model_id` is a Hugging Face repository id or a local directory. Only the component
    folders this package reads are fetched (about 28.6 GB); the repository's duplicate
    legacy-format weights are skipped.
    """

    if is_snapshot_dir(model_id):
        local = Path(str(model_id)).expanduser()
        missing = missing_components(local)
        if missing:
            raise FileNotFoundError(
                f"MiniMax Music 3 directory {local} is incomplete; missing: {', '.join(missing)}."
            )
        return local
    if local_files_only:
        # Cache only: read from disk, never through the Hub library (its calls build request headers,
        # which may contact huggingface.co). The same rule discovery applies
        # (abstractmusic.availability.resolve_cached_snapshot): a complete snapshot without refs/main
        # (copied from another machine) loads.
        from ...availability import _repo_dir_name, hf_cache_root, resolve_cached_snapshot

        root = Path(str(cache_dir)).expanduser() if cache_dir else None
        if not revision:
            return resolve_cached_snapshot(
                str(model_id), check=lambda snapshot: not missing_components(snapshot), cache_root=root
            )
        # A named revision: a commit hash, or a ref (branch or tag) the cache records under refs/.
        repo_dir = (root if root is not None else hf_cache_root()) / _repo_dir_name(str(model_id))
        rev = str(revision).strip()
        commit = rev
        ref = repo_dir / "refs" / rev
        if ref.is_file():
            commit = ref.read_text(encoding="utf-8").strip()
        snapshot = repo_dir / "snapshots" / commit
        if not snapshot.is_dir():
            raise FileNotFoundError(f"MiniMax Music 3 revision {rev!r} of {model_id} is not in the cache at {repo_dir}.")
        missing = missing_components(snapshot)
        if missing:
            raise FileNotFoundError(f"MiniMax Music 3 snapshot at {snapshot} is incomplete; missing: {', '.join(missing)}.")
        return snapshot
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            f"Optional dependency missing (or failed to import): huggingface_hub. {_INSTALL_HINT}"
        ) from e
    kwargs: Dict[str, Any] = {
        "allow_patterns": list(SNAPSHOT_ALLOW_PATTERNS),
        "local_files_only": bool(local_files_only),
    }
    if cache_dir:
        kwargs["cache_dir"] = str(cache_dir)
    if revision:
        kwargs["revision"] = str(revision)
    if token:
        kwargs["token"] = str(token)
    path = Path(snapshot_download(str(model_id), **kwargs))
    missing = missing_components(path)
    if missing:
        raise FileNotFoundError(
            f"MiniMax Music 3 snapshot at {path} is incomplete; missing: {', '.join(missing)}. "
            "Re-run with downloads allowed to fetch the remaining files."
        )
    return path


def component_config(snapshot_dir: Any, component: str) -> Dict[str, Any]:
    """Read `<component>/config.json`."""

    path = Path(str(snapshot_dir)) / component / "config.json"
    with path.open("r", encoding="utf-8") as handle:
        return dict(json.load(handle))


def package_record(snapshot_dir: Any) -> Optional[Dict[str, Any]]:
    """The record of a pre-quantized MLX package (`language_model/config.json[PACKAGE_KEY]`),
    or None for the published weights. Reads one small JSON file; never raises."""

    try:
        record = component_config(snapshot_dir, "language_model").get(PACKAGE_KEY)
    except (OSError, ValueError):
        return None
    return dict(record) if isinstance(record, dict) else None


def component_weight_files(snapshot_dir: Any, component: str) -> List[Path]:
    """Safetensors files of one component, in shard order."""

    folder = Path(str(snapshot_dir)) / component
    index_name, single_name = _WEIGHT_CANDIDATES[component]
    index_path = folder / index_name
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as handle:
            weight_map = dict(json.load(handle).get("weight_map") or {})
        names = sorted({str(name) for name in weight_map.values()})
        files = [folder / name for name in names]
    else:
        files = [folder / single_name]
    absent = [str(path) for path in files if not path.is_file() or path.stat().st_size == 0]
    if absent:
        raise FileNotFoundError(f"MiniMax Music 3 weight files are missing: {', '.join(absent)}")
    return files


def missing_components(snapshot_dir: Any) -> List[str]:
    """Names of the files a runnable snapshot still lacks (empty when complete)."""

    root = Path(str(snapshot_dir))
    missing: List[str] = []
    for component in _WEIGHT_CANDIDATES:
        if not (root / component / "config.json").is_file():
            missing.append(f"{component}/config.json")
        try:
            component_weight_files(root, component)
        except FileNotFoundError:
            missing.append(f"{component} weights")
    if not (root / "tokenizer" / "tokenizer.json").is_file():
        missing.append("tokenizer/tokenizer.json")
    return missing


def load_tokenizer(snapshot_dir: Any) -> Any:
    """Load the checkpoint's BPE tokenizer with the `tokenizers` library and verify it."""

    try:
        from tokenizers import Tokenizer  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            f"Optional dependency missing (or failed to import): tokenizers. {_INSTALL_HINT}"
        ) from e
    path = Path(str(snapshot_dir)) / "tokenizer" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(os.fspath(path))
    verify_tokenizer(tokenizer)
    return tokenizer
