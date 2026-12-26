"""Locate the MOSS-SoundEffect v2.0 files on disk.

Runtime-neutral: imports neither torch nor mlx. `huggingface_hub` and `tokenizers` are
imported lazily. One repository takes part (`OpenMOSS-Team/MOSS-SoundEffect-v2.0`); only the
files in `contract.ALLOW_PATTERNS` are read.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...errors import OptionalDependencyMissingError
from . import contract

_INSTALL_HINT = "Install via: pip install 'abstractmusic[moss-soundeffect]'"

REPOSITORY: Dict[str, Any] = {
    "repo_id": contract.MODEL_ID,
    "allow_patterns": list(contract.ALLOW_PATTERNS),
    "size_bytes": contract.DOWNLOAD_BYTES,
}
DOWNLOAD_GB = round(contract.DOWNLOAD_BYTES / 1e9, 2)


@dataclass(frozen=True)
class Snapshot:
    """The local directory of the repository (its component folders inside)."""

    root: Path

    @property
    def text_encoder(self) -> Path:
        return self.root / contract.TEXT_ENCODER_DIR

    @property
    def tokenizer(self) -> Path:
        return self.root / contract.TOKENIZER_DIR / "tokenizer.json"

    @property
    def transformer(self) -> Path:
        return self.root / contract.TRANSFORMER_DIR

    @property
    def vae(self) -> Path:
        return self.root / contract.VAE_DIR / contract.VAE_FILE

    def as_dict(self) -> Dict[str, str]:
        return {"model": str(self.root)}


def missing_files(root: Path) -> List[str]:
    """The required files absent (or empty) under `root`, relative paths."""

    out: List[str] = []
    for rel in contract.REQUIRED_FILES:
        path = Path(root) / rel
        if not path.is_file() or path.stat().st_size == 0:
            out.append(rel)
    return out


def missing_components(snapshot: "Snapshot") -> List[str]:
    return [f"{contract.MODEL_ID}: {f}" for f in missing_files(snapshot.root)]


def _cached_dir(repo_id: str, *, check: Any, cache_dir: Optional[str], revision: Optional[str]) -> Path:
    from ...availability import resolve_cached_snapshot

    root = Path(str(cache_dir)).expanduser() if cache_dir else None
    if revision:
        from ...availability import _repo_dir_name, hf_cache_root

        repo_dir = (root or hf_cache_root()) / _repo_dir_name(repo_id)
        ref = repo_dir / "refs" / revision
        commit = ref.read_text(encoding="utf-8").strip() if ref.is_file() else revision
        snapshot = repo_dir / "snapshots" / commit
        if not snapshot.is_dir() or not check(snapshot):
            raise FileNotFoundError(f"{repo_id} revision {revision!r} is not complete in the Hugging Face cache ({snapshot}).")
        return snapshot
    return resolve_cached_snapshot(repo_id, check=check, cache_root=root)


def _download_dir(repo_id: str, allow_patterns: List[str], *, cache_dir: Optional[str], revision: Optional[str], token: Optional[str]) -> Path:
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except Exception as exc:  # pragma: no cover - import error path
        raise OptionalDependencyMissingError(f"Optional dependency missing: huggingface_hub. {_INSTALL_HINT}") from exc
    path = snapshot_download(repo_id=repo_id, allow_patterns=allow_patterns, cache_dir=cache_dir, revision=revision, token=token)
    return Path(path)


def resolve_snapshot(
    *,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    model_dir: Optional[str] = None,
) -> Snapshot:
    """The local directory of the repository, downloading what is allowed and missing.

    An explicit `model_dir` names a directory laid out like the repository and is used as
    given (its completeness is still checked). With `local_files_only` nothing is fetched
    and nothing contacts the Hub: a missing file raises FileNotFoundError naming it.
    """

    if model_dir:
        root = Path(str(model_dir)).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"model directory {root} does not exist.")
    elif local_files_only:
        root = _cached_dir(contract.MODEL_ID, check=lambda p: not missing_files(p), cache_dir=cache_dir, revision=revision)
    else:
        root = _download_dir(contract.MODEL_ID, list(contract.ALLOW_PATTERNS), cache_dir=cache_dir, revision=revision, token=token)
    snapshot = Snapshot(root=root)
    missing = missing_components(snapshot)
    if missing:
        raise FileNotFoundError("MOSS-SoundEffect files incomplete; missing: " + ", ".join(missing))
    return snapshot


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return data


def model_index(snapshot: Snapshot) -> Dict[str, Any]:
    return read_json(snapshot.root / "model_index.json")


def scheduler_config(snapshot: Snapshot) -> Dict[str, Any]:
    return read_json(snapshot.root / "scheduler" / "scheduler_config.json")


def transformer_config(snapshot: Snapshot) -> Dict[str, Any]:
    return read_json(snapshot.transformer / "config.json")


def text_encoder_config(snapshot: Snapshot) -> Dict[str, Any]:
    return read_json(snapshot.text_encoder / "config.json")


def vae_config(snapshot: Snapshot) -> Dict[str, Any]:
    return read_json(snapshot.root / contract.VAE_DIR / "config.json")


def load_tokenizer(snapshot: Snapshot) -> Any:
    try:
        from tokenizers import Tokenizer  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise OptionalDependencyMissingError(f"Optional dependency missing: tokenizers. {_INSTALL_HINT}") from exc
    tokenizer = Tokenizer.from_file(os.fspath(snapshot.tokenizer))
    contract.verify_tokenizer(tokenizer)
    return tokenizer


__all__ = [
    "DOWNLOAD_GB",
    "REPOSITORY",
    "Snapshot",
    "load_tokenizer",
    "missing_components",
    "missing_files",
    "model_index",
    "read_json",
    "resolve_snapshot",
    "scheduler_config",
    "text_encoder_config",
    "transformer_config",
    "vae_config",
]
