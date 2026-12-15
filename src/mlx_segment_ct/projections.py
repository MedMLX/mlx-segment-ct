"""The VISTA3D 48-feature biased projections with ARM CPU accumulation order."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Protocol, cast

from medmlx_core.typing import MlxRuntime

if TYPE_CHECKING:
    from mlx.core import array

_PROJECT = """const uint ROWS = dims[0];
uint i = thread_position_in_grid.x;
if (i >= ROWS * 48) return;
uint row = i / 48, channel = i % 48;
if (LINEAR && ROWS < 12) {
    float4 total = float4(0);
    for (uint k = 0; k < 48; k += 4) {
        float4 x = float4(X[row * 48 + k], X[row * 48 + k + 1],
                          X[row * 48 + k + 2], X[row * 48 + k + 3]);
        float4 w = float4(W[channel * 48 + k], W[channel * 48 + k + 1],
                          W[channel * 48 + k + 2], W[channel * 48 + k + 3]);
        total = fma(x, w, total);
    }
    Y[i] = ((total.x + total.y) + (total.z + total.w)) + B[channel];
    return;
}
// Accelerate seeds bias in full 32-column tiles. Its transpose-layout
// pointwise GEMM also seeds the interior 64-row tiles; edge tiles add it last.
uint tail = ROWS > 16 ? ROWS - 16 : 0;
uint interior_end = 16 + (tail / 64) * 64;
bool seed_bias = channel < 32 || (!LINEAR && row >= 16 && row < interior_end);
float total = seed_bias ? B[channel] : 0.0f;
for (uint k = 0; k < 48; ++k) {
    uint offset = LINEAR ? row * 48 + k : k * ROWS + row;
    total = fma(X[offset], W[channel * 48 + k], total);
}
uint output = LINEAR ? i : channel * ROWS + row;
Y[output] = seed_bias ? total : total + B[channel];
"""


@lru_cache(maxsize=64)
def _dims_array(mx: MlxRuntime, rows: int) -> array:
    return mx.array([rows], dtype=mx.uint32)


class _Kernel(Protocol):
    def __call__(
        self,
        *,
        inputs: list[array],
        template: list[tuple[str, bool]],
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]],
        output_dtypes: list[object],
    ) -> tuple[array, ...]: ...


@lru_cache(maxsize=4)
def _project_kernel(mx: MlxRuntime) -> _Kernel:
    """Compile and cache the 48-feature ordered projection Metal kernel per runtime."""
    return cast(
        _Kernel,
        mx.fast.metal_kernel(
            name="vista_arm_projection",
            input_names=["X", "W", "B", "dims"],
            output_names=["Y"],
            source=_PROJECT,
            header="#pragma clang fp contract(off)\n",
        ),
    )


class Projections:
    """Class MLP and encoder head; the admitted encoder has at least 8192 rows.

    Both are 48-in, 48-out projections with bias. They run as a custom Metal kernel
    that reproduces the ARM CPU reference's accumulation order. With ``linear`` and
    fewer than 12 rows the kernel uses a four-lane fma reduction, matching the CPU's
    small-GEMM path; otherwise it accumulates sequentially over the 48 inputs and
    places the bias as the reference's tiling does.
    """

    def __init__(self, mx: MlxRuntime) -> None:
        """Store the native runtime and reuse the cached ordered projection kernel."""
        self.mx = mx
        self.kernel = _project_kernel(mx)

    def __call__(self, values: array, weight: array, bias: array, *, linear: bool) -> array:
        """Apply a 48-to-48 projection in float32.

        With ``linear`` true, ``values`` is ``(rows, 48)`` (class MLP) and ``weight`` is
        ``(48, 48)``. Otherwise ``values`` is channel-first ``(1, 48, D, H, W)`` (the
        encoder head, a 1x1x1 convolution) and ``weight`` is ``(48, 48, 1, 1, 1)``.
        ``bias`` is ``(48,)``. The result has the shape of ``values``. Shapes
        and dtypes are caller requirements and are not checked before dispatch.
        """
        rows = values.size // 48
        return self.kernel(
            inputs=[values, weight, bias, _dims_array(self.mx, rows)],
            template=[("LINEAR", linear)],
            grid=(values.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[tuple(values.shape)],
            output_dtypes=[self.mx.float32],
        )[0]
