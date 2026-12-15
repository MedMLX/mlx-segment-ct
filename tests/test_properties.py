"""Property-based tests for indexing, memory bounds, streaming parity, and bug fixes."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable, Iterator
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from mlx.core import array

import nibabel as nib
import numpy as np
import pytest
from fixture_inputs import AutomaticModelStand
from hypothesis import example, given, settings
from hypothesis import strategies as st
from medmlx_core.errors import ModelExecutionError
from medmlx_core.typing import MlxRuntime
from oracle_types import OracleNiftiImage, OracleNiftiRuntime
from reference_support import HostArrays, empty_weights, native

from mlx_segment_ct import AutomaticUpsample, medmlx
from mlx_segment_ct._types import (
    ArrayBoundary,
    ArrayValue,
    HostArray,
    Metrics,
    PatchCoordinates,
    RollingMetricsBuilder,
)
from mlx_segment_ct.bundle_transforms import monai_percentile
from mlx_segment_ct.correction_inferer import point_based_window_inferer
from mlx_segment_ct.instance_norm import InstanceNorm
from mlx_segment_ct.mlx_point_window import connected_components_combine
from mlx_segment_ct.projections import Projections
from mlx_segment_ct.streaming import ring_slices, stream_scores, window_starts

_FLT_MAX = float(np.finfo(np.float32).max)
_CACHE_LIMIT_BYTES = 1 << 30


class _TrackedArray(np.ndarray[tuple[int, ...], np.dtype[np.float32]]):
    """Weakref-capable float32 ndarray subclass for verifying prompt patch release."""


@pytest.mark.parametrize("width", [1, 5, 7, 8])
def test_normalized_halo_matches_explicit_padding(mx: MlxRuntime, width: int) -> None:
    """The affine writes zeros outside the activation, even with bias and residual."""
    rng = np.random.default_rng(128)
    shape = (2, 3, 9, 7, width)
    # Offset the input by one float to exercise unaligned loads and tile tails.
    raw = rng.standard_normal(1 + int(np.prod(shape)), dtype=np.float32)
    values = mx.reshape(native(mx, raw)[1:], shape)
    weight = native(mx, rng.standard_normal(3, dtype=np.float32))
    bias = native(mx, rng.standard_normal(3, dtype=np.float32))
    norm = InstanceNorm(mx)
    plain = norm(values, weight, bias, activation="leaky_relu", residual=values)
    halo = norm(values, weight, bias, activation="leaky_relu", residual=values, padded=True)
    mx.eval(plain, halo)
    reference = cast("HostArray", np.asarray(plain))
    expected = np.pad(reference, ((0, 0), (0, 0), (1, 1), (1, 1), (1, 1)))
    np.testing.assert_array_equal(np.asarray(halo).view(np.uint32), expected.view(np.uint32))


def _dense_upsample_reference(
    x: HostArray, weight: HostArray, skip: HostArray | None
) -> HostArray:
    """Reference kernel-3, stride-2, padding-1, output-padding-1 ConvTranspose3d."""
    b, _ci, d, h, w = x.shape
    _, co, _, _, _ = weight.shape
    out = np.zeros((b, co, 2 * d, 2 * h, 2 * w), dtype=np.float32)
    for kd in range(3):
        for kh in range(3):
            for kw in range(3):
                # Output coord o = 2*i + (k - 1), valid when 0 <= o < 2*dim
                for iz in range(d):
                    oz = 2 * iz + kd - 1
                    if not 0 <= oz < 2 * d:
                        continue
                    for iy in range(h):
                        oy = 2 * iy + kh - 1
                        if not 0 <= oy < 2 * h:
                            continue
                        for ix in range(w):
                            ox = 2 * ix + kw - 1
                            if not 0 <= ox < 2 * w:
                                continue
                            contrib = x[:, :, iz, iy, ix] @ weight[:, :, kd, kh, kw]
                            out[:, :, oz, oy, ox] += contrib
    if skip is not None:
        out = out + skip
    return out


@pytest.mark.parametrize("add_skip", [False, True])
@settings(max_examples=12, deadline=None)
@given(
    ci=st.integers(min_value=2, max_value=4),
    co=st.integers(min_value=2, max_value=4),
    d=st.integers(min_value=1, max_value=3),
    h=st.integers(min_value=1, max_value=3),
    w=st.integers(min_value=1, max_value=3),
)
def test_property_upsample_shape_and_skip_parity(
    mx: MlxRuntime,
    ci: int,
    co: int,
    d: int,
    h: int,
    w: int,
    add_skip: bool,
) -> None:
    """AutomaticUpsample matches ConvTranspose3d with optional skip across shapes."""
    rng = np.random.default_rng(ci * 97 + co * 31 + d * 13 + h * 7 + w)
    x = rng.standard_normal((1, ci, d, h, w), dtype=np.float32)
    weight = rng.standard_normal((ci, co, 3, 3, 3), dtype=np.float32) * np.float32(0.05)
    skip = rng.standard_normal((1, co, 2 * d, 2 * h, 2 * w), dtype=np.float32) if add_skip else None
    mod = AutomaticUpsample(native(mx, weight), mx=mx)
    actual = mod(native(mx, x), skip=None if skip is None else native(mx, skip))
    mx.eval(actual)
    expected = _dense_upsample_reference(x, weight, skip)
    assert tuple(actual.shape) == expected.shape
    np.testing.assert_allclose(
        cast("HostArray", np.asarray(actual)), expected, rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("should_fail", [False, True])
@settings(max_examples=15, deadline=None)
@given(
    caller_memory_limit=st.integers(min_value=64 << 20, max_value=16 << 30),
    caller_cache_limit=st.integers(min_value=64 << 20, max_value=16 << 30),
)
def test_property_memory_and_cache_limits_restored(
    caller_memory_limit: int,
    caller_cache_limit: int,
    should_fail: bool,
) -> None:
    """Runner keeps lower caller cache/memory limits and restores both on exit or error."""
    limits = {"memory": caller_memory_limit, "cache": caller_cache_limit}

    class _TrackingRuntime(HostArrays):
        @staticmethod
        def get_memory_limit() -> int:
            return limits["memory"]

        @staticmethod
        def set_memory_limit(limit: int) -> int:
            prev = limits["memory"]
            limits["memory"] = limit
            return prev

        @staticmethod
        def set_cache_limit(limit: int) -> int:
            prev = limits["cache"]
            limits["cache"] = limit
            return prev

    class _TrackingModel(AutomaticModelStand[HostArray, type[np.float32]]):
        def logit_blocks(self, image: HostArray) -> Iterator[HostArray]:
            assert limits["cache"] <= min(caller_cache_limit, _CACHE_LIMIT_BYTES)
            assert limits["memory"] <= caller_memory_limit
            if should_fail:
                yield cast("HostArray", image * np.float32(np.nan))
            else:
                yield from super().logit_blocks(image)

    def host_rolling(
        inputs: ArrayValue,
        predictor: Callable[[HostArray, PatchCoordinates], Iterator[HostArray]],
        class_ids: list[int],
        roi_size: tuple[int, ...],
        *,
        overlap: float = 0.25,
        finalized: Callable[[int, HostArray, HostArray], None] | None = None,
        metrics: Metrics | RollingMetricsBuilder | None = None,
    ) -> HostArray:
        labels = stream_scores(
            inputs,
            predictor,
            class_ids,
            roi_size,
            overlap=overlap,
            finalized=finalized,
            metrics=metrics,
            mx=_TrackingRuntime,
            reduce_labels=True,
        )
        assert labels is not None
        return labels

    with (
        TemporaryDirectory() as tmp_dir,
        pytest.MonkeyPatch.context() as mp,
    ):
        root = Path(tmp_dir)
        weights = root / "weights"
        weights.mkdir()
        (weights / medmlx.AUTOMATIC_WEIGHTS).touch()
        img_path = root / "ct.nii.gz"
        vol = np.ones((16, 16, 16), dtype=np.float32) * 100.0
        nifti = cast("OracleNiftiImage", nib.Nifti1Image(vol, np.eye(4)))
        cast("OracleNiftiRuntime", nib).save(nifti, str(img_path))

        mp.setattr("medmlx_core.runtime.import_mlx", lambda: _TrackingRuntime)
        mp.setattr(medmlx, "load_tensors", empty_weights)
        mp.setattr("mlx_segment_ct.mlx_network.AutomaticModel", _TrackingModel)
        mp.setattr("mlx_segment_ct.streaming.rolling_logits", host_rolling)
        mp.setattr(medmlx, "ROI_SIZE", (8, 8, 8))

        out_dir = root / "out"
        if should_fail:
            with pytest.raises(ModelExecutionError):
                medmlx.run(
                    model="mlx-segment-ct",
                    image_path=img_path,
                    weights_path=weights,
                    output_dir=out_dir,
                    classes=[1],
                    restoration="bundle",
                    overwrite=True,
                )
        else:
            medmlx.run(
                model="mlx-segment-ct",
                image_path=img_path,
                weights_path=weights,
                output_dir=out_dir,
                classes=[1],
                restoration="bundle",
                overwrite=True,
            )
    assert limits["cache"] == caller_cache_limit
    assert limits["memory"] == caller_memory_limit


@settings(max_examples=20, deadline=None)
@given(
    x=st.integers(min_value=4, max_value=10),
    y=st.integers(min_value=4, max_value=10),
    z=st.integers(min_value=4, max_value=10),
    roi_d=st.integers(min_value=2, max_value=4),
    n_classes=st.integers(min_value=1, max_value=3),
)
def test_property_streaming_releases_patch_references(
    x: int, y: int, z: int, roi_d: int, n_classes: int
) -> None:
    """stream_scores drops patch prediction references once accumulation completes."""
    rng = np.random.default_rng(x * 100 + y * 10 + z)
    image = rng.standard_normal((1, 1, x, y, z), dtype=np.float32)
    refs: list[weakref.ref[_TrackedArray]] = []

    def predict(patch: HostArray, _coords: PatchCoordinates) -> Iterator[HostArray]:
        for c in range(n_classes):
            arr = (
                (patch * np.float32(0.5 + 0.1 * c)).astype(np.float32).view(_TrackedArray)
            )
            refs.append(weakref.ref(arr))
            yield arr

    class_ids = list(range(1, n_classes + 1))
    labels = stream_scores(
        image,
        predict,
        class_ids,
        (roi_d, roi_d, roi_d),
        overlap=0.25,
        mx=HostArrays,
        reduce_labels=True,
    )
    gc.collect()
    assert labels is not None
    assert labels.shape == (1, 1, x, y, z)
    assert all(ref() is None for ref in refs)


def _assert_strip_restoration_matches_plane_ring[ArrayT: ArrayValue](
    image: HostArray,
    predict: Callable[[ArrayT, PatchCoordinates], Iterator[ArrayT]],
    class_ids: list[int],
    roi_y: int,
    overlap: float,
    runtime: ArrayBoundary[ArrayT],
) -> None:
    """Assert strip consumers match full plane-ring finalization bit-identically."""
    y = image.shape[3]
    roi = (roi_y, roi_y, roi_y)
    ring_planes: dict[int, HostArray] = {}
    stream_scores(
        image,
        predict,
        class_ids,
        roi,
        overlap=overlap,
        finalized=lambda plane, scores, _count: ring_planes.__setitem__(plane, scores.copy()),
        mx=runtime,
    )

    starts = window_starts(y, roi_y, overlap)
    edges = sorted({0, y, *(max(0, min(y, b)) for s in starts for b in (s - 1, s + roi_y))})
    strip_targets: list[tuple[slice, dict[int, HostArray]]] = [
        (slice(a, min(b + 1, y)), {}) for a, b in pairwise(edges) if a < b
    ]

    def make_consumer(store: dict[int, HostArray]) -> Callable[[int, HostArray], None]:
        def consume(plane: int, scores: HostArray) -> None:
            store[plane] = scores.copy()

        return consume

    stream_scores(
        image,
        predict,
        class_ids,
        roi,
        overlap=overlap,
        score_strips=[(region, make_consumer(store)) for region, store in strip_targets],
        mx=runtime,
    )
    for region, store in strip_targets:
        assert set(store) == set(ring_planes)
        for plane, expected in ring_planes.items():
            np.testing.assert_array_equal(store[plane], expected[:, region])


@pytest.mark.parametrize("overlap", (0.0, 0.25, 0.5))
@settings(max_examples=10, deadline=None)
@given(
    x=st.integers(min_value=5, max_value=12),
    y=st.integers(min_value=5, max_value=12),
    z=st.integers(min_value=5, max_value=12),
    roi_y=st.integers(min_value=2, max_value=4),
    n_classes=st.integers(min_value=1, max_value=4),
)
def test_property_strip_restoration_matches_plane_ring(
    x: int, y: int, z: int, roi_y: int, overlap: float, n_classes: int
) -> None:
    """Strip consumers receive bit-identical scores to full plane-ring finalization."""
    rng = np.random.default_rng(x * 31 + y * 17 + z)
    image = rng.standard_normal((1, 1, x, y, z), dtype=np.float32)

    def predict(patch: HostArray, _coords: PatchCoordinates) -> Iterator[HostArray]:
        out = np.concatenate(
            [patch * np.float32(c + 1) + np.float32(0.1 * c) for c in range(n_classes)],
            axis=1,
        )
        mid = max(1, n_classes // 2)
        yield out[:, :mid]
        if mid < n_classes:
            yield out[:, mid:]

    _assert_strip_restoration_matches_plane_ring(
        image, predict, list(range(1, n_classes + 1)), roi_y, overlap, HostArrays
    )


@settings(max_examples=10, deadline=None)
@given(
    x=st.integers(min_value=5, max_value=10),
    y=st.integers(min_value=5, max_value=10),
    z=st.integers(min_value=5, max_value=10),
    roi_y=st.integers(min_value=2, max_value=4),
    n_classes=st.integers(min_value=1, max_value=4),
)
def test_property_mlx_strip_restoration_matches_plane_ring(
    mx: MlxRuntime, x: int, y: int, z: int, roi_y: int, n_classes: int
) -> None:
    """MLX-predictor score_strips match finalized planes bit-identically."""
    rng = np.random.default_rng(x * 37 + y * 13 + z)
    image = rng.standard_normal((1, 1, x, y, z), dtype=np.float32)

    def predict(patch: array, _coords: PatchCoordinates) -> Iterator[array]:
        for c in range(n_classes):
            yield patch * float(c + 1) + 0.1 * c

    _assert_strip_restoration_matches_plane_ring(
        image,
        predict,
        list(range(1, n_classes + 1)),
        roi_y,
        0.25,
        cast("ArrayBoundary[array]", mx),
    )


@pytest.mark.parametrize("offset", (-1.2, -0.6, 0.0, 0.4, 0.6))
@settings(max_examples=10, deadline=None)
@given(
    d=st.integers(min_value=2, max_value=6),
    h=st.integers(min_value=2, max_value=6),
    w=st.integers(min_value=2, max_value=6),
)
def test_property_connected_components_clamps_boundary_coords(
    d: int, h: int, w: int, offset: float
) -> None:
    """connected_components_combine clamps rounded coords (e.g. 127.6->128) without IndexError."""
    rng = np.random.default_rng(d * 31 + h * 17 + w)
    logits = rng.standard_normal((1, 1, d, h, w), dtype=np.float32)
    logits[0, 0, 0, 0, 0] = np.nan
    point_logits = rng.standard_normal((1, 1, d, h, w), dtype=np.float32)
    coords = np.array(
        [[[d - 1 + offset, h - 1 + offset, w - 1 + offset], [offset, offset, offset]]],
        dtype=np.float32,
    )
    labels = np.array([[1, 0]], dtype=np.int64)
    out = connected_components_combine(
        logits.copy(), point_logits.copy(), coords, labels, np.array([True])
    )
    assert out.shape == (1, 1, d, h, w)
    assert np.isnan(out[0, 0, 0, 0, 0])


@pytest.mark.parametrize("center_only", [False, True])
@settings(max_examples=50, deadline=None)
@given(
    roi=st.integers(min_value=2, max_value=128),
    extra=st.integers(min_value=0, max_value=256),
    margin=st.integers(min_value=0, max_value=16),
    p=st.floats(min_value=-10.0, max_value=400.0, allow_nan=False, allow_infinity=False),
)
def test_property_point_window_inferer_stays_in_bounds(
    roi: int, extra: int, margin: int, p: float, center_only: bool
) -> None:
    """point_based_window_inferer always emits in-bounds ROI windows inside [0, size]."""
    size = roi + extra
    seen: list[tuple[int, int]] = []

    def predictor(patch: HostArray, **kwargs: object) -> HostArray:
        coords = cast("list[tuple[slice, ...]]", kwargs["patch_coords"])
        axis_slice = coords[0][2]
        assert isinstance(axis_slice.start, int) and isinstance(axis_slice.stop, int)
        seen.append((axis_slice.start, axis_slice.stop))
        return np.zeros_like(patch)

    point_based_window_inferer(
        np.zeros((1, 1, size, 2, 2), dtype=np.float32),
        (roi, 2, 2),
        predictor,
        np.array([[[p, 0.0, 0.0]]], dtype=np.float32),
        np.array([[1]], dtype=np.int64),
        center_only=center_only,
        margin=margin,
        mx=HostArrays,
    )
    assert seen
    for left, right in seen:
        assert left >= 0
        assert right <= size
        assert right - left == roi


@pytest.mark.parametrize("linear", [False, True])
@settings(max_examples=15, deadline=None)
@given(rows=st.integers(min_value=1, max_value=80))
def test_property_projections_small_rows_no_underflow(
    mx: MlxRuntime, rows: int, linear: bool
) -> None:
    """Projections handles ROWS < 16 (including 12..15) without uint32 underflow."""
    rng = np.random.default_rng(rows)
    if linear:
        x_np = rng.standard_normal((rows, 48), dtype=np.float32)
        w_np = rng.standard_normal((48, 48), dtype=np.float32) * np.float32(0.05)
    else:
        x_np = rng.standard_normal((1, 48, 1, 1, rows), dtype=np.float32)
        w_np = rng.standard_normal((48, 48, 1, 1, 1), dtype=np.float32) * np.float32(0.05)
    b_np = rng.standard_normal((48,), dtype=np.float32) * np.float32(0.1)
    proj = Projections(mx)
    out = proj(native(mx, x_np), native(mx, w_np), native(mx, b_np), linear=linear)
    mx.eval(out)
    out_np = cast("HostArray", np.asarray(out))
    assert out_np.shape == x_np.shape
    assert np.isfinite(out_np).all()
    if linear:
        expected = x_np @ w_np.T + b_np
    else:
        expected = (w_np.reshape(48, 48) @ x_np.reshape(48, rows) + b_np[:, None]).reshape(
            1, 48, 1, 1, rows
        )
    np.testing.assert_allclose(out_np, expected, rtol=1e-5, atol=1e-5)


def test_monai_percentile_rejects_empty() -> None:
    """monai_percentile rejects empty arrays instead of raising IndexError."""
    with pytest.raises(ValueError, match="non-empty"):
        monai_percentile(np.empty((0,), dtype=np.float32), 50)


@settings(max_examples=80, deadline=None)
@given(
    a=st.floats(min_value=-_FLT_MAX, max_value=_FLT_MAX, width=32, allow_nan=False),
    b=st.floats(min_value=-_FLT_MAX, max_value=_FLT_MAX, width=32, allow_nan=False),
    q=st.integers(min_value=0, max_value=100),
)
@example(a=-_FLT_MAX, b=_FLT_MAX, q=50)
@example(a=-1e38, b=1e38, q=1)
@example(a=-1.0, b=0.0, q=50)
def test_property_monai_percentile_handles_extremes_and_matches_ieee754_fma(
    a: float, b: float, q: int
) -> None:
    """monai_percentile never overflows on extreme float32 pairs and rounds FMA within 0.5 ulp."""
    lo, hi = (np.float32(a), np.float32(b)) if a <= b else (np.float32(b), np.float32(a))
    with np.errstate(over="ignore"):
        result = monai_percentile(np.array([lo, hi], dtype=np.float32), q)
        delta = np.float32(hi - lo)
    assert result.dtype == np.float32
    if not np.isfinite(delta):
        return
    assert np.isfinite(result)
    weight = np.float32(q / 100.0)
    if q == 0:
        assert result == lo
        return
    if q == 100:
        assert result == hi
        return
    if abs(weight) < 0.5:
        exact = Fraction(float(weight)) * Fraction(float(delta)) + Fraction(float(lo))
    else:
        exact = (
            Fraction(float(np.float32(weight - np.float32(1)))) * Fraction(float(delta))
            + Fraction(float(hi))
        )
    with np.errstate(over="ignore"):
        next_val = np.nextafter(result, np.float32(np.inf))
    if np.isfinite(next_val):
        half_ulp = abs(Fraction(float(next_val)) - Fraction(float(result))) / 2
    else:
        half_ulp = Fraction(1 << 103)
    assert abs(Fraction(float(result)) - exact) <= half_ulp


@settings(max_examples=50, deadline=None)
@given(
    origin=st.integers(min_value=0, max_value=500),
    length=st.integers(min_value=1, max_value=64),
    extra_depth=st.integers(min_value=0, max_value=64),
)
def test_property_ring_slices_partition_length_disjointly(
    origin: int, length: int, extra_depth: int
) -> None:
    """ring_slices partitions [0, length) onto disjoint ring slots inside [0, depth)."""
    depth = length + extra_depth
    parts = ring_slices(origin, length, depth)
    assert 1 <= len(parts) <= 2
    seen_src: list[int] = []
    seen_dst: list[int] = []
    for src, dst in parts:
        assert src.start is not None and src.stop is not None
        assert dst.start is not None and dst.stop is not None
        assert src.stop - src.start == dst.stop - dst.start
        assert 0 <= dst.start < dst.stop <= depth
        seen_src.extend(range(src.start, src.stop))
        seen_dst.extend(range(dst.start, dst.stop))
    assert seen_src == list(range(length))
    assert len(set(seen_dst)) == length


def test_strip_scores_closes_anonymous_mmaps_on_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mid-stream abort closes every anonymous mmap buffer through stream_scores cleanup."""
    from mmap import mmap as real_mmap

    from mlx_segment_ct import streaming as streaming_mod

    opened: list[real_mmap] = []

    def tracked_mmap(fileno: int, length: int) -> real_mmap:
        mapping = real_mmap(fileno, length)
        opened.append(mapping)
        return mapping

    monkeypatch.setattr(streaming_mod, "mmap", tracked_mmap)

    def abort_consumer(_plane: int, _scores: HostArray) -> None:
        raise RuntimeError("abort strip stream")

    image = np.ones((1, 1, 6, 4, 4), dtype=np.float32)

    def predict(patch: HostArray, _coords: PatchCoordinates) -> HostArray:
        return np.ones((1, 1, *patch.shape[2:]), dtype=np.float32)

    with pytest.raises(RuntimeError, match="abort strip stream"):
        stream_scores(
            image,
            predict,
            [1],
            (3, 4, 4),
            overlap=0.0,
            mx=HostArrays,
            score_strips=[(slice(0, 4), abort_consumer)],
        )
    assert opened
    assert all(mapping.closed for mapping in opened)
