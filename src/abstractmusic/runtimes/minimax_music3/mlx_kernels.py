"""A two-vector bf16 GEMV Metal kernel for the batch-of-2 decode steps.

Every autoregressive step multiplies exactly two rows (the conditional and the
unconditional prompt) by each weight matrix. Measured with MLX 0.31.2 on Apple silicon:
a 2-row bf16 matmul takes a GEMM path that streams weights at ~130-290 GB/s, while a
1-row GEMV reaches ~400-480 GB/s. This kernel reads each weight row once for both
vectors, accumulating in float32, so the decode step runs at GEMV bandwidth instead
(language-model decode step 120 ms -> 52 ms on the real weights).

`DecodeLinear` is an `nn.Linear` that routes 2-row bf16 inputs through the kernel and
everything else (prefill, other dtypes, quantized layers) through MLX's matmul.

The kernel is used only after `ensure_checked()` has self-tested it once in this process
(against an exact float32 product on the CPU stream, on shapes with a partial row group
and a multi-pass reduction). If `mx.fast.metal_kernel` or Metal is unavailable, or the
result is wrong, the kernel stays off, MLX's matmul is used, and `status()` says why.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

_ROWS = 4  # output rows per simdgroup
_SIMDS = 8  # simdgroups per threadgroup

_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = (threadgroup_position_in_grid.x * SIMDS + sg) * ROWS;
    float a0[ROWS];
    float a1[ROWS];
    for (uint r = 0; r < ROWS; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    const device uint4* xv0 = (const device uint4*)(x);
    const device uint4* xv1 = (const device uint4*)(x + K);
    for (uint k8 = lane; k8 < K / 8; k8 += 32) {
        const uint4 p0 = xv0[k8];
        const uint4 p1 = xv1[k8];
        float u0[8];
        float u1[8];
        for (uint j = 0; j < 4; ++j) {
            u0[2 * j] = as_type<float>(p0[j] << 16);
            u0[2 * j + 1] = as_type<float>(p0[j] & 0xFFFF0000u);
            u1[2 * j] = as_type<float>(p1[j] << 16);
            u1[2 * j + 1] = as_type<float>(p1[j] & 0xFFFF0000u);
        }
        for (uint r = 0; r < ROWS; ++r) {
            const uint row = row0 + r;
            if (row < N) {
                const uint4 wp = ((const device uint4*)(w + (size_t)row * K))[k8];
                for (uint j = 0; j < 4; ++j) {
                    const float wl = as_type<float>(wp[j] << 16);
                    const float wh = as_type<float>(wp[j] & 0xFFFF0000u);
                    a0[r] += wl * u0[2 * j] + wh * u0[2 * j + 1];
                    a1[r] += wl * u1[2 * j] + wh * u1[2 * j + 1];
                }
            }
        }
    }
    for (uint r = 0; r < ROWS; ++r) {
        const float s0 = simd_sum(a0[r]);
        const float s1 = simd_sum(a1[r]);
        const uint row = row0 + r;
        if (lane == 0 && row < N) {
            y[row] = static_cast<bfloat16_t>(s0);
            y[N + row] = static_cast<bfloat16_t>(s1);
        }
    }
"""

_kernel = None
ENABLED = True  # module switch, for A/B measurements and parity checks
_STATUS = None  # self-test result: {"enabled": bool, "reason": str}
# (rows, K): 45 rows leaves a partial group of 32 rows; K=512 makes each of the 32 lanes
# reduce two 8-wide chunks; K=264 is not a multiple of 32 * 8.
_SELF_TEST_SHAPES = ((45, 512), (37, 264))


def _get_kernel():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(name="mm3_gemv2_bf16", input_names=["w", "x"], output_names=["y"], source=_SOURCE)
    return _kernel


def gemv2(x: mx.array, weight: mx.array) -> mx.array:
    """(2, K) bf16 @ (N, K).T bf16 -> (2, N) bf16, float32 accumulation."""

    n, k = weight.shape
    groups = (n + _ROWS * _SIMDS - 1) // (_ROWS * _SIMDS)
    return _get_kernel()(
        inputs=[weight, mx.contiguous(x)],
        template=[("K", k), ("N", n), ("ROWS", _ROWS), ("SIMDS", _SIMDS)],
        grid=(groups * 32 * _SIMDS, 1, 1),
        threadgroup=(32 * _SIMDS, 1, 1),
        output_shapes=[(2, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _self_test() -> dict:
    try:
        if not hasattr(mx, "fast") or not hasattr(mx.fast, "metal_kernel"):
            return {"enabled": False, "reason": "mx.fast.metal_kernel is not available in this MLX build"}
        if not mx.metal.is_available():
            return {"enabled": False, "reason": "no Metal device (MLX is not running on an Apple GPU)"}
        rng_key = mx.random.key(1234)
        for rows, k in _SELF_TEST_SHAPES:
            k1, k2, rng_key = mx.random.split(rng_key, 3)
            w = (mx.random.normal((rows, k), key=k1) * 0.05).astype(mx.bfloat16)
            x = mx.random.normal((2, k), key=k2).astype(mx.bfloat16)
            with mx.stream(mx.gpu):
                got = gemv2(x, w).astype(mx.float32)
            with mx.stream(mx.cpu):
                exact = x.astype(mx.float32) @ w.astype(mx.float32).T
            mx.eval(got, exact)
            # Float32 accumulation, one bf16 rounding of the output: within 2^-7 relative.
            bound = mx.maximum(mx.abs(exact), 1e-2) * 2.0**-7
            if got.shape != exact.shape or not bool(mx.all(mx.abs(got - exact) <= bound).item()):
                worst = float(mx.max(mx.abs(got - exact)).item()) if got.shape == exact.shape else float("nan")
                return {"enabled": False, "reason": f"self-test mismatch on shape ({rows}, {k}): max abs diff {worst:.4g}"}
        return {"enabled": True, "reason": "self-test passed"}
    except Exception as e:  # any failure means: do not use the kernel
        return {"enabled": False, "reason": f"self-test raised {type(e).__name__}: {e}"}


def ensure_checked() -> dict:
    """Run the kernel self-test once per process; returns {"enabled", "reason"}."""

    global _STATUS
    if _STATUS is None:
        _STATUS = _self_test()
    return dict(_STATUS)


def status() -> dict:
    return dict(_STATUS) if _STATUS is not None else {"enabled": False, "reason": "not checked yet"}


def kernel_applies(x: mx.array, weight: mx.array) -> bool:
    k = weight.shape[-1]
    return (
        ENABLED
        and ensure_checked()["enabled"]
        and x.dtype == mx.bfloat16
        and weight.dtype == mx.bfloat16
        and k % 8 == 0
        and x.size == 2 * k
        and mx.default_device() == mx.gpu
    )


class DecodeLinear(nn.Linear):
    """`nn.Linear` without bias whose 2-row bf16 calls use the two-vector GEMV kernel."""

    def __init__(self, input_dims: int, output_dims: int):
        super().__init__(input_dims, output_dims, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        if kernel_applies(x, self.weight):
            out = gemv2(x.reshape(2, -1), self.weight)
            return out.reshape(*x.shape[:-1], self.weight.shape[0])
        return super().__call__(x)
