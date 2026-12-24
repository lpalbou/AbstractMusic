"""Locate the HeartMuLa artifacts on disk.

Runtime-neutral: imports neither torch nor mlx. `huggingface_hub` and `tokenizers` are
imported lazily. Three repositories take part: the language model, the codec and the
tokenizer bundle (`HeartMuLa/HeartMuLaGen`, which also carries the generation ids).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...errors import OptionalDependencyMissingError
from . import contract

_INSTALL_HINT = "Install via: pip install 'abstractmusic[heartmula]'"

#: The repositories a generation reads, with what is fetched from each.
REPOSITORIES: Dict[str, Dict[str, Any]] = {
    "model": {"repo_id": contract.MODEL_ID, "allow_patterns": list(contract.MODEL_ALLOW_PATTERNS), "size_bytes": contract.MODEL_BYTES},
    "codec": {"repo_id": contract.CODEC_MODEL_ID, "allow_patterns": list(contract.CODEC_ALLOW_PATTERNS), "size_bytes": contract.CODEC_BYTES},
    "tokenizer": {
        "repo_id": contract.TOKENIZER_REPO,
        "allow_patterns": list(contract.TOKENIZER_ALLOW_PATTERNS),
        "size_bytes": contract.TOKENIZER_BYTES,
    },
}
DOWNLOAD_GB = round((contract.MODEL_BYTES + contract.CODEC_BYTES + contract.TOKENIZER_BYTES) / 1e9, 2)


@dataclass(frozen=True)
class Snapshots:
    """Local directories of the three repositories."""

    model: Path
    codec: Path
    tokenizer: Path

    def as_dict(self) -> Dict[str, str]:
        return {"model": str(self.model), "codec": str(self.codec), "tokenizer": str(self.tokenizer)}


def _shards_present(folder: Path) -> List[str]:
    """Missing weight files of a sharded safetensors folder (empty when complete)."""

    index = folder / "model.safetensors.index.json"
    if not index.is_file():
        return ["model.safetensors.index.json"]
    try:
        with open(index, "r", encoding="utf-8") as fh:
            weight_map = json.load(fh).get("weight_map") or {}
    except Exception as exc:
        return [f"model.safetensors.index.json ({type(exc).__name__})"]
    shards = sorted({str(v) for v in weight_map.values()})
    return [shard for shard in shards if not (folder / shard).is_file() or (folder / shard).stat().st_size == 0]


def missing_model_files(folder: Path) -> List[str]:
    missing = [] if (folder / "config.json").is_file() else ["config.json"]
    return missing + _shards_present(folder)


def missing_codec_files(folder: Path) -> List[str]:
    return missing_model_files(folder)


def missing_tokenizer_files(folder: Path) -> List[str]:
    return [name for name in ("tokenizer.json", "gen_config.json") if not (folder / name).is_file()]


def missing_components(snapshots: "Snapshots") -> List[str]:
    """What is missing across the three directories, as "repo: file" strings."""

    out: List[str] = []
    out += [f"{contract.MODEL_ID}: {f}" for f in missing_model_files(snapshots.model)]
    out += [f"{contract.CODEC_MODEL_ID}: {f}" for f in missing_codec_files(snapshots.codec)]
    out += [f"{contract.TOKENIZER_REPO}: {f}" for f in missing_tokenizer_files(snapshots.tokenizer)]
    return out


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
    path = snapshot_download(
        repo_id=repo_id,
        allow_patterns=allow_patterns,
        cache_dir=cache_dir,
        revision=revision,
        token=token,
    )
    return Path(path)


def resolve_snapshots(
    *,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    codec_revision: Optional[str] = None,
    token: Optional[str] = None,
    model_dir: Optional[str] = None,
    codec_dir: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
) -> Snapshots:
    """Return the three local directories, downloading what is allowed and missing.

    An explicit `*_dir` names a local directory laid out like its repository and is used
    as given (its completeness is still checked). With `local_files_only` nothing is fetched
    and nothing contacts the Hub: a missing file raises FileNotFoundError naming it.
    """

    def one(name: str, explicit: Optional[str], check: Any, rev: Optional[str]) -> Path:
        spec = REPOSITORIES[name]
        if explicit:
            path = Path(str(explicit)).expanduser()
            if not path.is_dir():
                raise FileNotFoundError(f"{name} directory {path} does not exist.")
            return path
        if local_files_only:
            return _cached_dir(spec["repo_id"], check=check, cache_dir=cache_dir, revision=rev)
        return _download_dir(spec["repo_id"], spec["allow_patterns"], cache_dir=cache_dir, revision=rev, token=token)

    snapshots = Snapshots(
        model=one("model", model_dir, lambda p: not missing_model_files(p), revision),
        codec=one("codec", codec_dir, lambda p: not missing_codec_files(p), codec_revision),
        tokenizer=one("tokenizer", tokenizer_dir, lambda p: not missing_tokenizer_files(p), None),
    )
    missing = missing_components(snapshots)
    if missing:
        raise FileNotFoundError("HeartMuLa artifacts incomplete; missing: " + ", ".join(missing))
    return snapshots


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return data


def model_config(snapshots: Snapshots) -> Dict[str, Any]:
    return read_json(snapshots.model / "config.json")


def codec_config(snapshots: Snapshots) -> Dict[str, Any]:
    return read_json(snapshots.codec / "config.json")


def generation_ids(snapshots: Snapshots) -> Dict[str, int]:
    """The ids `gen_config.json` states, checked against the contract."""

    raw = read_json(snapshots.tokenizer / "gen_config.json")
    expected = {
        "text_bos_id": contract.TEXT_BOS_ID,
        "text_eos_id": contract.TEXT_EOS_ID,
        "audio_eos_id": contract.AUDIO_EOS_ID,
        "empty_id": contract.EMPTY_ID,
    }
    for key, want in expected.items():
        got = raw.get(key)
        if got != want:
            raise ValueError(f"gen_config.json {key}={got!r}; this package's HeartMuLa contract expects {want}.")
    return {k: int(raw[k]) for k in expected}


def load_tokenizer(snapshots: Snapshots) -> Any:
    try:
        from tokenizers import Tokenizer  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise OptionalDependencyMissingError(f"Optional dependency missing: tokenizers. {_INSTALL_HINT}") from exc
    tokenizer = Tokenizer.from_file(os.fspath(snapshots.tokenizer / "tokenizer.json"))
    contract.verify_tokenizer(tokenizer)
    return tokenizer


def weight_files(folder: Path) -> List[Path]:
    """The shards named by the folder's index, in index order."""

    index = read_json(folder / "model.safetensors.index.json")
    shards = sorted({str(v) for v in (index.get("weight_map") or {}).values()})
    files = [folder / shard for shard in shards]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError("missing weight shards: " + ", ".join(missing))
    return files


__all__ = [
    "DOWNLOAD_GB",
    "REPOSITORIES",
    "Snapshots",
    "codec_config",
    "generation_ids",
    "load_tokenizer",
    "missing_codec_files",
    "missing_components",
    "missing_model_files",
    "missing_tokenizer_files",
    "model_config",
    "resolve_snapshots",
    "weight_files",
]
