"""One error for "the weights a request needs are not on this machine" (every local backend).

Dependency-light: the registry and the cache helpers are imported when the error is built."""

from __future__ import annotations

from typing import Optional

from ..errors import ModelWeightsMissingError, explicit_download_ways


def registry_download_gb(model_id: str) -> Optional[float]:
    """The registry's download size of `model_id` in GB, or None when it has none."""

    try:
        from ..model_capabilities import default_registry

        spec = default_registry().get(model_id)
    except Exception:
        return None
    raw = spec.raw if isinstance(spec.raw, dict) else {}
    runtime = (raw.get("capabilities") or {}).get("runtime") or raw.get("runtime") or {}
    gb = runtime.get("download_gb") if isinstance(runtime, dict) else None
    return float(gb) if isinstance(gb, (int, float)) and gb > 0 else None


def weights_missing_error(
    backend: str,
    label: str,
    model_id: str,
    *,
    cause: Optional[BaseException] = None,
    missing: Optional[str] = None,
) -> ModelWeightsMissingError:
    """`ModelWeightsMissingError` for `model_id` of `backend` (its short name, `acestep`): what is
    missing (`missing`, default the model's weights), where the cache is, the size, and the
    explicit ways to download it."""

    from ..availability import hf_cache_root

    gb = registry_download_gb(model_id)
    size = f" (about {gb:g} GB)" if gb else ""
    what = missing or f"{label} weights for {model_id}"
    because = f": {cause}" if cause is not None and str(cause).strip() else ""
    return ModelWeightsMissingError(
        f"{what} are not in the Hugging Face cache on this machine, or not completely ({hf_cache_root()}){because}. "
        f"This backend reads the cache only; the weights{size} are downloaded only when asked: "
        f"{explicit_download_ways(backend, model_id)}."
    )
