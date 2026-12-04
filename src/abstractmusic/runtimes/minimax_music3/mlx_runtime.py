"""MiniMax Music 3 on Apple silicon through MLX.

AbstractMusic-owned implementation of the `MiniMaxMusic3Runtime` contract. It imports
`mlx`, `numpy` and this package's `contract`/`weights` modules only (no torch,
transformers, diffusers or mlx-lm).

Pipeline (see `contract.py` for the recipe):

1. tokenize the [conditional, unconditional] prompt pair and prefill the global LM;
2. per frame: guided top-k sampling of a semantic code over the 16384 semantic rows plus
   the end token, then 7 guided residual codes from the depth decoder; the frame's 8
   hidden states are kept and its codes are fed back to the LM;
3. per 200-frame window: condition encoder -> flow-matching Euler loop with guidance and
   overlap blending -> vocoder -> crop;
4. concatenate and clamp.

Memory modes: ``"resident"`` keeps every network loaded; ``"staged"`` loads the LM and
depth decoder for the autoregressive stage, releases them, then loads the condition
encoder, flow transformer and vocoder for the rest (lower peak, reloads per call).
"""

from __future__ import annotations

import gc
import secrets
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from .contract import (
    AUDIO_CODE_OFFSET,
    FRAME_RATE_HZ,
    NoAudioGeneratedError,
    NumericalError,
    MAX_AUDIO_FRAMES,
    NUM_CODEBOOKS,
    SAMPLE_RATE_HZ,
    MiniMaxMusic3Result,
    MiniMaxMusic3Settings,
    ProgressCallback,
    PromptTokens,
    carry_span,
    encode_prompt,
    expected_samples,
    plan_windows,
)
from . import mlx_kernels
from . import mlx_loading as loading
from .weights import load_tokenizer, missing_components

# Per-component compute dtypes chosen by `dtype="auto"`, from real-weights parity against
# the upstream modules in float32 on CPU (Apple silicon, mlx 0.31.2):
#   lm, depth: the checkpoint's bfloat16. Logits rel. error 1.6% (guided top-50 overlap
#     98.6%, KL 0.012). float32 is 4.5x slower per decode step (232 vs 52 ms) and float16
#     3.4x slower (no fast 2-row kernel) for a sampling difference within run-to-run noise.
#   condition: float32 (rel. error 1.3e-6; bf16 6e-3; one 3-tap conv per window, ~free).
#   dit: bfloat16 (velocity rel. error 2.8%; the model card runs it in bf16). float16 is
#     more accurate (0.3%) but ~11% slower, and float16 diffusion transformers are known to
#     overflow in gated MLP residuals; float32 is 1.8x slower.
#   vocoder: float32. float16 produced NaN on real latents; bfloat16 is 37.9 dB SNR.
#     (float32 with MLX's default TF32 GEMMs is 51.6 dB; MLX_ENABLE_TF32=0 gives 117 dB.)
AUTO_DTYPES: Dict[str, str] = {
    "lm": "bfloat16",
    "depth": "bfloat16",
    "condition": "float32",
    "dit": "bfloat16",
    "vocoder": "float32",
}
COMPONENTS = tuple(AUTO_DTYPES)
MEMORY_MODES = ("auto", "resident", "staged")
# "auto" keeps every network resident only on machines with at least this much memory.
# Measured peaks on real weights: resident 29.0 GB, staged 17.5 GB, so resident does not
# fit a 32 GB machine next to the OS, and a 48 GB machine holds it with room to spare.
RESIDENT_MIN_MEMORY_BYTES = 48 * 2**30


def _machine_memory_bytes() -> Tuple[Optional[int], str]:
    """(bytes, source) of the memory the GPU can use: MLX's device info, else system RAM."""

    # `mx.device_info(device)` is the current API (the GPU's entry carries the memory size even
    # when the default device is the CPU); MLX releases before 0.26 only have mx.metal.device_info.
    getters = []
    if hasattr(mx, "device_info"):
        getters.append(("mx.device_info(mx.gpu)", lambda: mx.device_info(mx.gpu)))
        getters.append(("mx.device_info()", lambda: mx.device_info()))
    elif hasattr(getattr(mx, "metal", None), "device_info"):
        getters.append(("mx.metal.device_info()", lambda: mx.metal.device_info()))
    for name, getter in getters:
        try:
            info = getter()
            size = int(info.get("memory_size") or info.get("total_memory") or 0)
        except Exception:
            continue
        if size > 0:
            return size, f"{name}['memory_size']"
    try:
        import os

        size = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        if size > 0:
            return size, "system RAM (sysconf)"
    except Exception:
        pass
    return None, "unknown"


def resolve_memory_mode(
    requested: str, memory_bytes: Optional[int] = None, source: str = "given", *, published_weights: bool = True
) -> Tuple[str, str]:
    """("resident" | "staged", reason) for a requested memory mode.

    The thresholds are those of the published weights. A pre-quantized package needs less,
    so the same rule is safe for it; its reason does not quote the published weights' peaks.
    """

    mode = str(requested or "auto").strip().lower()
    if mode not in MEMORY_MODES:
        raise ValueError(f"memory_mode must be one of {MEMORY_MODES}, got {requested!r}")
    if mode != "auto":
        return mode, "requested"
    if memory_bytes is None:
        memory_bytes, source = _machine_memory_bytes()
    threshold = RESIDENT_MIN_MEMORY_BYTES / 2**30
    if memory_bytes is None:
        peaks = ", staged keeps the peak near 17.5 GB (resident needs about 29 GB)" if published_weights else ""
        return "staged", f"auto: machine memory unknown{peaks}"
    gib = memory_bytes / 2**30
    if memory_bytes >= RESIDENT_MIN_MEMORY_BYTES:
        peaks = ", resident peak is about 29 GB" if published_weights else ""
        return "resident", f"auto: {gib:.0f} GiB of memory ({source}) >= {threshold:.0f} GiB{peaks}"
    peaks = "; staged peak is about 17.5 GB, resident about 29 GB" if published_weights else ""
    return "staged", f"auto: {gib:.0f} GiB of memory ({source}) < {threshold:.0f} GiB{peaks}"
# Fixed key-table sizes so a frame's or window's random key does not depend on the
# requested duration (same seed -> same prefix for a longer request).
_MAX_WINDOWS_KEYS = 128
# Tests switch this off to prove the end-probability trace never changes what is sampled.
_RECORD_END_PROBABILITY = True




def _sample_top_k(logits: mx.array, top_k: int, key: mx.array) -> mx.array:
    """Draw one index from softmax(logits) restricted to the `top_k` largest logits."""

    k = min(int(top_k), int(logits.shape[-1]))
    threshold = mx.min(mx.topk(logits, k, axis=-1), axis=-1, keepdims=True)
    restricted = mx.where(logits < threshold, -mx.inf, logits)
    return mx.random.categorical(restricted, axis=-1, key=key).astype(mx.int32)


def _guide_semantic(logits: mx.array, settings: MiniMaxMusic3Settings, allow_end: bool) -> mx.array:
    """(2, 16385) [conditional, unconditional] head logits -> guided logits to sample from.

    End token masked unless allowed, guidance, restriction to the ids whose conditional
    logit is >= the conditional top-k threshold (ties stay), then temperature.
    """

    if not allow_end:
        logits = mx.concatenate(
            [logits[:, : loading.END_INDEX], mx.full((logits.shape[0], 1), -mx.inf, dtype=mx.float32)], axis=1
        )
    conditional, unconditional = logits[0], logits[1]
    k_guard = min(int(settings.ar_guidance_top_k), int(conditional.shape[-1]))
    threshold = mx.min(mx.topk(conditional, k_guard))
    guided = unconditional + (conditional - unconditional) * float(settings.ar_guidance_scale)
    guided = mx.where(conditional < threshold, -mx.inf, guided)
    temperature = float(settings.ar_temperature)
    if temperature != 1.0:
        guided = guided / temperature
    return guided


def end_token_probability(guided_open: mx.array, top_k: int) -> mx.array:
    """Probability the end token gets in the step's sampling distribution, with the end allowed.

    `guided_open` is `_guide_semantic(..., allow_end=True)` for the step (guidance, the
    conditional top-k restriction with the end token competing, temperature). The final
    top-k (ties kept) and softmax follow, exactly as `_sample_top_k` draws; 0 when the end
    token is outside either restriction.
    """

    k = min(int(top_k), int(guided_open.shape[-1]))
    threshold = mx.min(mx.topk(guided_open, k, axis=-1), axis=-1, keepdims=True)
    restricted = mx.where(guided_open < threshold, -mx.inf, guided_open)
    return mx.softmax(restricted, axis=-1)[..., loading.END_INDEX]


def end_signal_index(end_probabilities) -> Optional[int]:
    """First emitted frame whose UNROUNDED end probability is >= 0.5, else None."""

    return next((i for i, p in enumerate(end_probabilities) if float(p) >= 0.5), None)


def _guide_depth(head_logits: mx.array, depth_scale: float, temperature: float) -> mx.array:
    """(2, 1024) [conditional, unconditional] depth-head logits -> guided logits."""

    guided_depth = head_logits[1] + (head_logits[0] - head_logits[1]) * depth_scale
    if temperature != 1.0:
        guided_depth = guided_depth / temperature
    return guided_depth


def _window_noise(key: mx.array, shape: Tuple[int, ...]) -> mx.array:
    return mx.random.normal(shape, dtype=mx.float32, key=key)


def flow_schedule(steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """Times t_i (0 = noise) and Euler increments, with the reference scheduler's float32 rounding."""

    sigmas = np.linspace(1.0, 1.0 / steps, steps).astype(np.float32)
    times = (np.float32(1.0) - sigmas).astype(np.float32)
    grid = np.concatenate([times, np.ones(1, dtype=np.float32)])
    return times, (grid[1:] - grid[:-1]).astype(np.float32)


# Components that always compute in float32 when one dtype is requested for "everything":
# the condition encoder (float32 is free there) and the vocoder (see REFUSED_DTYPES).
FLOAT32_PINNED = ("condition", "vocoder")
# Explicit per-component requests refused up front, with the measured reason.
REFUSED_DTYPES: Dict[Tuple[str, str], str] = {
    ("vocoder", "float16"): "the float16 vocoder produced NaN on real latents (measured with MLX 0.31.2)",
    ("vocoder", "bfloat16"): "the bfloat16 vocoder is 37.9 dB SNR against float32, under the 40 dB audibility bar",
}


def resolve_dtype_plan(dtype: Any) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Per-component dtypes and the promotions applied, for a `dtype` argument.

    * ``"auto"`` / None: `AUTO_DTYPES`.
    * one dtype name: the language model, depth decoder and flow transformer use it; the
      condition encoder and vocoder stay float32 (recorded as promotions).
    * a mapping {component: dtype} over `AUTO_DTYPES`: honoured as given, except the pairs
      in `REFUSED_DTYPES`, which raise ValueError.
    """

    if dtype is None or (isinstance(dtype, str) and dtype.strip().lower() == "auto"):
        return dict(AUTO_DTYPES), {}
    if isinstance(dtype, dict):
        unknown = set(dtype) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"Unknown MiniMax Music 3 components in dtype map: {sorted(unknown)}; use {COMPONENTS}")
        out = dict(AUTO_DTYPES)
        for name, value in dtype.items():
            if value is None or str(value).strip().lower() == "auto":
                continue
            out[name] = _dtype_name(value)
        for name, value in out.items():
            reason = REFUSED_DTYPES.get((name, value))
            if reason:
                raise ValueError(f"MiniMax Music 3 MLX runtime refuses {name}={value}: {reason}. Use float32 for it.")
        return out, {}
    name = _dtype_name(dtype)
    out = {component: (AUTO_DTYPES[component] if component in FLOAT32_PINNED else name) for component in COMPONENTS}
    promotions = {c: f"{name} -> float32" for c in FLOAT32_PINNED if name != "float32"}
    return out, promotions


def resolve_dtypes(dtype: Any) -> Dict[str, str]:
    return resolve_dtype_plan(dtype)[0]


def _dtype_name(value: Any) -> str:
    text = str(value).lower().replace("torch.", "").replace("mlx.core.", "")
    aliases = {"bf16": "bfloat16", "fp16": "float16", "half": "float16", "fp32": "float32", "float": "float32"}
    text = aliases.get(text, text)
    if text not in loading.DTYPES:
        raise ValueError(f"Unsupported MLX dtype {value!r}; use auto, bfloat16, float16 or float32.")
    return text


def _gb(nbytes: int) -> float:
    return round(nbytes / 1e9, 3)


def mlx_module_nbytes(module: Any) -> int:
    """Bytes of the arrays an MLX module holds, read from the arrays themselves (`nbytes`: size
    times dtype size), quantized weights with their scales and biases included."""
    from mlx.utils import tree_flatten

    return int(sum(int(value.nbytes) for _, value in tree_flatten(module.parameters())))


class MlxMiniMaxMusic3Runtime:
    """MiniMax Music 3 on the Apple GPU through MLX.

    Options:
      dtype: "auto" (measured per-component choice, `AUTO_DTYPES`), one dtype name, or a
        mapping {lm, depth, condition, dit, vocoder: dtype}. One dtype name applies to the
        language model, depth decoder and flow transformer; the condition encoder and the
        vocoder stay float32 and the promotion is reported in `describe()`/`details`. An
        explicit float16 or bfloat16 vocoder is refused with a ValueError at construction
        (float16: NaN on real latents; bfloat16: 37.9 dB SNR). Every other pair is allowed;
        a non-finite value at run time raises `contract.NumericalError` naming the stage.
      memory_mode: "auto" (default), "resident" or "staged" (see the module docstring).
        "auto" is "resident" on machines with at least 48 GiB of memory and "staged"
        below that; the resolved mode and the reason are in `describe()` and `details`.
      lm_bits: None or 8 (8-bit group quantization of the language-model blocks at load;
        teacher-forced logits within 2.5% of float32, as close as bf16 is). 4 is refused:
        measured 21% logit error and 75% guided top-50 overlap.
      prefill_chunk, cache_limit_gb, tokenizer, record_codes: see `__init__`.

    The 2-row decode GEMV kernel (`mlx_kernels`) is self-tested once per process at
    `load()`; when it is unavailable (no Metal, no `mx.fast.metal_kernel`) or wrong, the
    runtime falls back to MLX's matmul and reports why in `describe()["decode_kernel"]`.

    Concurrency: MLX is not thread-safe. One instance runs one call at a time; a
    `generate`/`load`/`unload` issued while another is running on the same instance raises
    `RuntimeError` immediately instead of waiting (callers that want queueing hold their
    own lock). After any exception the instance is reusable; staged mode always releases
    the stage that was loaded.
    """

    runtime_name = "mlx"

    def __init__(
        self,
        snapshot_dir: Any,
        *,
        dtype: Any = "auto",
        memory_mode: str = "auto",
        lm_bits: Optional[int] = None,
        lm_group_size: int = 64,
        prefill_chunk: int = 1024,
        cache_limit_gb: Optional[float] = None,
        tokenizer: Any = None,
        record_codes: bool = False,
        **options: Any,
    ):
        if options:
            raise TypeError(f"Unknown MlxMiniMaxMusic3Runtime options: {sorted(options)}")
        self.memory_mode_requested = str(memory_mode)
        # A pre-quantized package (written by mlx_package) fixes its own widths and dtype.
        self.snapshot_dir = Path(str(snapshot_dir)).expanduser()
        self.package = loading.package_info(self.snapshot_dir)
        resolved_mode, self.memory_mode_reason = resolve_memory_mode(memory_mode, published_weights=self.package is None)
        if lm_bits is not None and int(lm_bits) == 4:
            raise ValueError(
                "lm_bits=4 is not supported: measured 21% logit error and 75% guided top-50 overlap against "
                "float32 on the real weights (8-bit: 2.5%, 98%). Use lm_bits=8 or None."
            )
        if lm_bits is not None and int(lm_bits) != 8:
            raise ValueError(f"lm_bits must be None or 8, got {lm_bits!r}")
        self.dtypes, self.dtype_promotions = resolve_dtype_plan(dtype)
        self.requested_dtype = dtype
        self.memory_mode = resolved_mode
        self.lm_bits = None if lm_bits is None else int(lm_bits)
        self.lm_group_size = int(lm_group_size)
        if self.package is not None:
            recipe = self.package.get("recipe")
            if self.lm_bits is not None:
                raise ValueError(
                    f"lm_bits={self.lm_bits} does not apply to the pre-quantized package at {self.snapshot_dir} "
                    f"(recipe {recipe!r}): its widths are fixed. Omit lm_bits."
                )
            floats = {name: self.dtypes[name] for name in ("lm", "depth", "dit") if self.dtypes[name] != "bfloat16"}
            if floats:
                raise ValueError(
                    f"The pre-quantized package at {self.snapshot_dir} (recipe {recipe!r}) computes in bfloat16; "
                    f"got {floats}. Use dtype='auto' or 'bfloat16', or the published weights for another dtype."
                )
        self.prefill_chunk = max(1, int(prefill_chunk))
        self.cache_limit_gb = cache_limit_gb
        self._tokenizer = tokenizer
        self.record_codes = bool(record_codes)  # put the sampled codes in result.details["codes"]
        self._lm = None
        self._depth = None
        self._condition = None
        self._dit = None
        self._vocoder = None
        self._loaded = False
        self._load_stats: Dict[str, float] = {}
        self._kernel_status: Optional[Dict[str, Any]] = None
        self._guard = threading.Lock()

    # --- lifecycle ---------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _mx_dtype(self, component: str) -> mx.Dtype:
        return loading.DTYPES[self.dtypes[component]]

    @contextmanager
    def _exclusive(self, call: str):
        if not self._guard.acquire(blocking=False):
            raise RuntimeError(
                f"MlxMiniMaxMusic3Runtime.{call}() was called while another call is running on the same "
                "instance; MLX is not thread-safe, so calls must be serialized by the caller."
            )
        try:
            yield
        finally:
            self._guard.release()

    def load(self) -> None:
        with self._exclusive("load"):
            self._load()

    def _load(self) -> None:
        if self._loaded:
            return
        missing = missing_components(self.snapshot_dir)
        if self._tokenizer is not None:  # an injected tokenizer replaces tokenizer/tokenizer.json
            missing = [name for name in missing if not name.startswith("tokenizer/")]
        if missing:
            raise FileNotFoundError(
                f"MiniMax Music 3 snapshot at {self.snapshot_dir} is incomplete; missing: {', '.join(missing)}"
            )
        if self.cache_limit_gb is not None:
            mx.set_cache_limit(int(float(self.cache_limit_gb) * 1e9))
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(self.snapshot_dir)
        self._kernel_status = mlx_kernels.ensure_checked()
        if self.memory_mode == "resident":
            try:
                self._ensure_ar()
                self._ensure_flow()
            except BaseException:
                self._release_ar()
                self._release_flow()
                raise
        self._loaded = True

    def unload(self) -> None:
        with self._exclusive("unload"):
            self._release_ar()
            self._release_flow()
            self._loaded = False

    def _ensure_ar(self) -> float:
        if self._lm is not None and self._depth is not None:
            return 0.0
        started = time.perf_counter()
        self._lm = loading.load_language_model(
            self.snapshot_dir, self._mx_dtype("lm"), bits=self.lm_bits, group_size=self.lm_group_size
        )
        self._depth = loading.load_depth_decoder(self.snapshot_dir, self._mx_dtype("depth"))
        elapsed = time.perf_counter() - started
        self._load_stats["ar_load_s"] = round(elapsed, 3)
        return elapsed

    def _ensure_flow(self) -> float:
        if self._condition is not None and self._dit is not None and self._vocoder is not None:
            return 0.0
        started = time.perf_counter()
        self._condition = loading.load_condition_encoder(self.snapshot_dir, self._mx_dtype("condition"))
        self._dit = loading.load_flow_transformer(self.snapshot_dir, self._mx_dtype("dit"))
        self._vocoder = loading.load_vocoder(self.snapshot_dir, self._mx_dtype("vocoder"))
        elapsed = time.perf_counter() - started
        self._load_stats["flow_load_s"] = round(elapsed, 3)
        return elapsed

    def _release_ar(self) -> None:
        self._lm = None
        self._depth = None
        gc.collect()
        mx.clear_cache()

    def _release_flow(self) -> None:
        self._condition = None
        self._dit = None
        self._vocoder = None
        gc.collect()
        mx.clear_cache()

    def _kernel_report(self) -> Dict[str, Any]:
        """Whether the 2-row decode kernel is in use now: self-test passed AND default device is the GPU."""

        if not self._kernel_status:
            return {"enabled": False, "reason": "not checked yet (load() runs the self-test)"}
        report = dict(self._kernel_status)
        if report.get("enabled") and mx.default_device() != mx.gpu:
            report["enabled"] = False
            report["reason"] = f"{report['reason']}; not used: the MLX default device is {mx.default_device()}"
        return report

    def _quantization_label(self) -> Optional[str]:
        if self.package is not None:
            parts = []
            for component, label in (("language_model", "language model"), ("transformer", "flow transformer")):
                info = loading.package_info(self.snapshot_dir, component) or {}
                modules = (info.get("quantization") or {}).get("modules") or {}
                parts.append(f"{label} {', '.join(modules) if modules else 'not quantized'}")
            return f"package {self.package.get('recipe')}: {'; '.join(parts)}"
        return None if self.lm_bits is None else f"{self.lm_bits}-bit, group {self.lm_group_size}"

    def _dtype_label(self) -> str:
        names = set(self.dtypes.values())
        if len(names) == 1:
            return names.pop()
        return ",".join(f"{k}={v}" for k, v in self.dtypes.items())

    def _resident_modules(self) -> List[Tuple[str, Any]]:
        return [
            (name, value)
            for name, value in (
                ("language_model", self._lm),
                ("rvq_depth_decoder", self._depth),
                ("condition_encoder", self._condition),
                ("transformer", self._dit),
                ("vocoder", self._vocoder),
            )
            if value is not None
        ]

    def describe(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "runtime": self.runtime_name,
            "device": "gpu",
            "dtype": self._dtype_label(),
            "dtypes": dict(self.dtypes),
            "dtype_promotions": dict(self.dtype_promotions),
            "memory_mode": self.memory_mode,
            "memory_mode_requested": self.memory_mode_requested,
            "memory_mode_reason": self.memory_mode_reason,
            "lm_quantization": self._quantization_label(),
            "decode_kernel": self._kernel_report(),
            "snapshot_dir": str(self.snapshot_dir),
            "loaded": self._loaded,
            "resident_components": [name for name, _module in self._resident_modules()],
        }
        # The weights held, per resident component, from the loaded arrays themselves.
        info["parameter_bytes"] = {name: mlx_module_nbytes(module) for name, module in self._resident_modules()}
        info["parameter_gb"] = {name: _gb(nbytes) for name, nbytes in info["parameter_bytes"].items()}
        try:
            info["device_name"] = mx.device_info().get("device_name")
        except Exception:  # pragma: no cover
            pass
        if self._loaded:
            info["active_memory_gb"] = _gb(mx.get_active_memory())
            info["peak_memory_gb"] = _gb(mx.get_peak_memory())
        info.update(self._load_stats)
        return info

    # --- generation --------------------------------------------------------------------

    def generate(
        self,
        caption: str,
        lyrics: Optional[str],
        settings: MiniMaxMusic3Settings,
        *,
        progress: Optional[ProgressCallback] = None,
    ) -> MiniMaxMusic3Result:
        with self._exclusive("generate"):
            settings = (settings or MiniMaxMusic3Settings()).validate()
            if not self._loaded:
                self._load()
            prompt = encode_prompt(self._tokenizer, caption, lyrics)
            return self._generate(prompt, settings, progress)

    def generate_from_prompt(
        self,
        prompt: PromptTokens,
        settings: MiniMaxMusic3Settings,
        *,
        progress: Optional[ProgressCallback] = None,
    ) -> MiniMaxMusic3Result:
        with self._exclusive("generate_from_prompt"):
            settings = settings.validate()
            if not self._loaded:
                self._load()
            return self._generate(prompt, settings, progress)

    def _generate(
        self,
        prompt: PromptTokens,
        settings: MiniMaxMusic3Settings,
        progress: Optional[ProgressCallback],
    ) -> MiniMaxMusic3Result:
        started = time.perf_counter()
        seed = int(settings.seed) if settings.seed is not None else secrets.randbelow(2**31)
        root = mx.random.key(seed)
        ar_root, flow_root = mx.random.split(root, 2)
        timings: Dict[str, float] = {"load": 0.0}
        details: Dict[str, Any] = {
            "seed": seed,
            "seed_drawn": settings.seed is None,
            "memory_mode": self.memory_mode,
            "memory_mode_requested": self.memory_mode_requested,
            "memory_mode_reason": self.memory_mode_reason,
            "dtypes": dict(self.dtypes),
            "dtype_promotions": dict(self.dtype_promotions),
            "lm_quantization": self._quantization_label(),
            "decode_kernel": self._kernel_report(),
        }

        staged = self.memory_mode == "staged"
        try:
            timings["load"] += self._ensure_ar()
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            frame_hiddens, ended, ar_info = self._autoregressive(prompt, settings, ar_root, progress)
            timings["ar"] = time.perf_counter() - t0
        finally:
            if staged:
                self._release_ar()
            # The AR stage's freed buffers (KV cache, per-frame temporaries) sit in MLX's
            # buffer cache; the flow stage allocates different sizes, so hand them back.
            # Measured on a 20 s + 60 s pair in one process: active and peak memory flat,
            # cache 14.8 -> 23.3 GB carried from one call to the next without this.
            mx.clear_cache()
        details.update(ar_info)
        details["peak_memory_ar_gb"] = _gb(mx.get_peak_memory())
        num_frames = int(frame_hiddens.shape[1])

        try:
            timings["load"] += self._ensure_flow()
            mx.reset_peak_memory()
            audio, flow_info, flow_s, vocoder_s = self._flow_and_decode(frame_hiddens, settings, flow_root, progress)
        finally:
            del frame_hiddens
            if staged:
                self._release_flow()
            mx.clear_cache()
        timings["flow"] = flow_s
        timings["vocoder"] = vocoder_s
        details.update(flow_info)
        details["peak_memory_flow_gb"] = _gb(mx.get_peak_memory())

        timings["total"] = time.perf_counter() - started
        details["component_load_s"] = dict(self._load_stats)  # last load of each stage (seconds)
        details["peak_memory_gb"] = max(details["peak_memory_ar_gb"], details["peak_memory_flow_gb"])
        details["ar_frames_per_s"] = round(num_frames / timings["ar"], 3) if timings["ar"] > 0 else None
        steps_total = flow_info["windows"] * int(settings.fm_steps)
        details["flow_s_per_step"] = round(flow_s / steps_total, 4) if steps_total else None
        return MiniMaxMusic3Result(
            audio=audio,
            sample_rate=SAMPLE_RATE_HZ,
            frames=num_frames,
            ended_by_end_token=ended,
            prompt_tokens=len(prompt),
            runtime=self.runtime_name,
            device="gpu",
            dtype=self._dtype_label(),
            timings={k: round(float(v), 4) for k, v in timings.items()},
            details=details,
        )

    # --- autoregressive stage ------------------------------------------------------------

    def _prefill(self, prompt: PromptTokens, capacity: int):
        lm = self._lm
        cache = lm.new_cache(capacity)
        ids = mx.array([list(prompt.conditional), list(prompt.unconditional)], dtype=mx.int32)
        hidden = None
        for start in range(0, ids.shape[1], self.prefill_chunk):
            hidden = lm(lm.embed_tokens(ids[:, start:start + self.prefill_chunk]), cache)
            mx.eval(hidden, [s for c in cache for s in c.state()])
        return hidden[:, -1, :], cache

    def _frame(self, last: mx.array, keys: mx.array, settings: MiniMaxMusic3Settings, allow_end: bool):
        """Lazy graph of one frame: (verdict, frame_hidden, feedback, codes, end_probability).

        `verdict` is the sampled head index (END_INDEX = end of song), or -1 when the
        frame's hidden states were non-finite; `codes` is [semantic, c1 .. c7].
        """

        lm, depth = self._lm, self._depth
        logits = lm.head(last).astype(mx.float32)  # (2, 16385)
        finite_checks = [mx.all(mx.isfinite(logits))]
        guided = _guide_semantic(logits, settings, allow_end)
        # What the end token would have weighed at this step had it been allowed (recorded, never sampled).
        if _RECORD_END_PROBABILITY:
            guided_open = guided if allow_end else _guide_semantic(logits, settings, True)
            end_probability = end_token_probability(guided_open, settings.ar_top_k)
        else:
            end_probability = mx.array(float("nan"))
        token = _sample_top_k(guided, settings.ar_top_k, keys[0])
        # On the end token the frame is discarded; keep the embedding lookup in range anyway.
        code = mx.minimum(token, loading.END_INDEX - 1)
        # Indexed with one row: a quantized embedding (pre-quantized packages) dequantizes 2-D rows only.
        semantic_embed = lm.embed_tokens((code + AUDIO_CODE_OFFSET).reshape(1))[0]  # (hidden,)

        hidden_size = last.shape[-1]
        start = mx.stack([last, mx.broadcast_to(semantic_embed, last.shape).astype(last.dtype)], axis=1)
        cache = depth.new_cache()
        states = depth(depth.projection(start.astype(depth.projection.weight.dtype)), 0, cache)
        state = states[:, -1]
        depth_scale = settings.resolved_depth_guidance_scale
        depth_k = settings.resolved_depth_top_k
        depth_temperature = settings.resolved_depth_temperature
        parts = [last[0]]
        residual_embeds = []
        residual_codes = []
        for index in range(NUM_CODEBOOKS - 1):
            parts.append(state[0].astype(last.dtype))
            head_logits = depth.audio_heads[index](state).astype(mx.float32)
            finite_checks.append(mx.all(mx.isfinite(head_logits)))
            residual = _sample_top_k(_guide_depth(head_logits, depth_scale, depth_temperature), depth_k, keys[index + 1])
            residual_codes.append(residual)
            embed = depth.audio_embeddings(residual + index * depth.audio_vocab_size)
            residual_embeds.append(embed)
            if index < NUM_CODEBOOKS - 2:
                step_input = mx.broadcast_to(embed, (2, 1, hidden_size))
                state = depth(depth.projection(step_input), index + 2, cache)[:, -1]
        frame_hidden = mx.concatenate(parts, axis=-1)
        residual_sum = mx.sum(mx.stack(residual_embeds, axis=0), axis=0).astype(semantic_embed.dtype)
        feedback = (semantic_embed + residual_sum) * (NUM_CODEBOOKS**-0.5)
        feedback = mx.broadcast_to(feedback, (2, 1, hidden_size))
        finite_checks += [mx.all(mx.isfinite(frame_hidden)), mx.all(mx.isfinite(last))]
        finite = mx.all(mx.stack(finite_checks))
        # One scalar to read per frame: the token, or -1 when anything was non-finite.
        verdict = mx.where(finite, token.astype(mx.int32), mx.array(-1, dtype=mx.int32))
        codes = mx.stack([code.astype(mx.int32)] + [c.astype(mx.int32) for c in residual_codes])
        return verdict, frame_hidden, feedback, codes, end_probability

    def _autoregressive(self, prompt: PromptTokens, settings: MiniMaxMusic3Settings, ar_root, progress):
        max_frames = settings.max_frames
        min_frames = settings.min_frames
        frame_keys = mx.random.split(ar_root, (MAX_AUDIO_FRAMES + 1) * NUM_CODEBOOKS).reshape(
            MAX_AUDIO_FRAMES + 1, NUM_CODEBOOKS, 2
        )
        t0 = time.perf_counter()
        # Capacity: prompt + the non-emitted first step + max_frames + one speculative step.
        last, cache = self._prefill(prompt, len(prompt) + max_frames + 2)
        prefill_s = time.perf_counter() - t0
        lm = self._lm

        def build(index: int, previous_last: mx.array):
            emitted_before = max(0, index - 1)
            verdict, frame_hidden, feedback, codes, end_probability = self._frame(
                previous_last, frame_keys[index], settings, allow_end=emitted_before >= min_frames
            )
            final = index >= max_frames  # emitting this frame reaches max_frames: no LM step after it
            next_last = None
            outputs = [verdict, frame_hidden, end_probability] + ([codes] if self.record_codes else [])
            if not final:
                next_last = lm(feedback, cache)[:, -1, :]
                outputs.append(next_last)
            mx.async_eval(*outputs)
            return verdict, frame_hidden, next_last, codes, end_probability

        frames: List[mx.array] = []
        recorded: List[mx.array] = []
        end_trace: List[mx.array] = []
        ended = False
        index = 0
        pending = build(0, last)
        while True:
            verdict, frame_hidden, next_last, codes, end_probability = pending
            upcoming = build(index + 1, next_last) if next_last is not None else None
            value = int(verdict.item())
            if value < 0:
                raise NumericalError(
                    "autoregressive",
                    device="gpu",
                    dtype=f"lm={self.dtypes['lm']}, depth={self.dtypes['depth']}",
                    detail=f"non-finite logits or hidden states at decode step {index}",
                )
            if value > loading.END_INDEX:  # cannot happen with finite logits; never embed a stray id
                raise NumericalError("autoregressive", device="gpu", dtype=self.dtypes["lm"],
                                     detail=f"sampled index {value} is neither a semantic code nor the end token")
            if value == loading.END_INDEX:
                ended = True
                break
            if index > 0:
                frames.append(frame_hidden)
                end_trace.append(end_probability)
                if self.record_codes:
                    recorded.append(codes)
                if progress is not None:
                    progress("ar", len(frames), max_frames)
                if len(frames) >= max_frames:
                    break
            if upcoming is None:  # pragma: no cover - final implies the break above
                break
            pending = upcoming
            index += 1
        if not frames:
            raise NoAudioGeneratedError(
                f"MiniMax Music 3 ended the song at decode step {index} before emitting a frame "
                "(the end token was allowed that early only because `min_frames` was 0)."
            )
        stacked = mx.stack(frames, axis=0)[None]
        mx.eval(stacked)
        del frames, cache
        unrounded = [float(p) for p in np.array(mx.stack(end_trace).astype(mx.float32)).tolist()]
        trace = [round(p, 4) for p in unrounded]
        signal = end_signal_index(unrounded)
        info: Dict[str, Any] = {
            "prefill_s": round(prefill_s, 3),
            "frames_requested": max_frames,
            # Per emitted frame k (decode step k + 1): the end token's probability in that step's
            # sampling distribution computed as if the end were allowed (see end_token_probability).
            "end_token_probability": trace,
            "end_signal_frame": signal,
            "end_signal_s": None if signal is None else signal / FRAME_RATE_HZ,
        }
        if self.record_codes:
            info["codes"] = np.array(mx.stack(recorded)).tolist()  # (frames, 8): semantic, c1..c7
        return stacked, ended, info

    # --- flow matching and decoding ----------------------------------------------------

    def _flow_and_decode(self, frame_hiddens: mx.array, settings: MiniMaxMusic3Settings, flow_root, progress):
        condition_encoder, dit, vocoder = self._condition, self._dit, self._vocoder
        num_frames = int(frame_hiddens.shape[1])
        windows = plan_windows(num_frames)
        window_keys = mx.random.split(flow_root, _MAX_WINDOWS_KEYS)
        steps = int(settings.fm_steps)
        times, increments = flow_schedule(steps)
        scale = float(settings.fm_guidance_scale)
        total_steps = steps * len(windows)
        pieces: List[np.ndarray] = []
        previous_latent = previous_condition = None
        flow_s = vocoder_s = 0.0
        done = 0
        for window in windows:
            t0 = time.perf_counter()
            condition = condition_encoder(frame_hiddens[:, window.frame_start:window.frame_end])
            length = int(condition.shape[1])
            if length != window.latent_length:
                raise RuntimeError(
                    f"condition length {length} != planned latent length {window.latent_length} "
                    f"(window {window.index}); the condition-encoder config disagrees with contract.py"
                )
            overlap = 0
            if previous_latent is not None:
                overlap = min(int(previous_latent.shape[1]), length)
                condition = mx.concatenate([previous_condition[:, :overlap], condition[:, overlap:]], axis=1)
            key_index = window.index % _MAX_WINDOWS_KEYS
            noise = _window_noise(window_keys[key_index], (1, length, dit.in_channels))
            latents = noise
            guidance_condition = mx.concatenate([condition, mx.zeros_like(condition)], axis=0).astype(dit.dtype)
            mx.eval(guidance_condition, latents)
            for i in range(steps):
                t = float(times[i])
                if overlap:
                    blended = (1.0 - (1.0 - 1e-6) * t) * noise[:, :overlap] + t * previous_latent[:, :overlap]
                    latents = mx.concatenate([blended, latents[:, overlap:]], axis=1)
                velocity = dit(
                    mx.broadcast_to(latents, (2,) + latents.shape[1:]),
                    mx.full((2,), t, dtype=mx.float32),
                    guidance_condition,
                ).astype(mx.float32)
                guided = velocity[1:2] + scale * (velocity[0:1] - velocity[1:2])
                latents = latents + float(increments[i]) * guided
                mx.eval(latents)
                done += 1
                if progress is not None:
                    progress("flow", done, total_steps)
            if overlap:
                latents = mx.concatenate([previous_latent[:, :overlap], latents[:, overlap:]], axis=1)
            if not bool(mx.all(mx.isfinite(latents)).item()):
                raise NumericalError(
                    "flow-matching",
                    device="gpu",
                    dtype=f"dit={self.dtypes['dit']}, condition={self.dtypes['condition']}",
                    detail=f"non-finite latents in window {window.index}",
                )
            begin, end = carry_span(length)
            previous_latent = latents[:, begin:end]
            previous_condition = condition[:, begin:end]
            mx.eval(previous_latent, previous_condition)
            flow_s += time.perf_counter() - t0

            t1 = time.perf_counter()
            waveform = vocoder(latents)
            mx.eval(waveform)
            if not bool(mx.all(mx.isfinite(waveform)).item()):
                raise NumericalError(
                    "vocoder",
                    device="gpu",
                    dtype=f"vocoder={self.dtypes['vocoder']}",
                    detail=f"non-finite samples in window {window.index}",
                )
            samples = int(waveform.shape[-1])
            kept = waveform[:, window.crop_left_samples:samples - window.crop_right_samples]
            pieces.append(np.array(kept.astype(mx.float32)))
            del waveform, kept, latents
            vocoder_s += time.perf_counter() - t1
            if progress is not None:
                progress("vocoder", window.index + 1, len(windows))
        audio = np.clip(np.concatenate(pieces, axis=-1), -1.0, 1.0).astype(np.float32)
        expected = expected_samples(num_frames)
        if audio.shape != (2, expected):
            raise RuntimeError(f"stitched audio has shape {audio.shape}, expected (2, {expected})")
        return audio, {"windows": len(windows), "latent_frames": [w.latent_length for w in windows]}, flow_s, vocoder_s
