"""Bounded FP32 automatic stitching in MONAI patch/reduction order."""

from __future__ import annotations

from collections import deque
from collections.abc import Buffer, Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import groupby, pairwise, product
from math import prod
from mmap import mmap
from typing import TYPE_CHECKING, cast

import numpy as np

from mlx_segment_ct._types import (
    ArrayBoundary,
    ArrayValue,
    CoordinatePredictor,
    HostArray,
    Metrics,
    RollingMetricsBuilder,
)

if TYPE_CHECKING:
    from medmlx_core.typing import IndexedUpdates, MlxRuntime
    from mlx.core import array

_METAL_SLAB_MAX_BYTES = 4 * 1024**3


def label_dtype(class_ids: Sequence[int]) -> type[np.uint8] | type[np.uint16]:
    """The narrowest label workspace: bytes for NV-Segment-CT, 16 bits past ID 255."""
    return np.uint8 if max(class_ids, default=0) <= 255 else np.uint16


def _validate_class_ids(class_ids: Sequence[int]) -> None:
    """Admit ordered, unique automatic foreground IDs."""
    if (
        not class_ids
        or len(set(class_ids)) != len(class_ids)
        or any(value <= 0 or value >= 512 for value in class_ids)
    ):
        raise ValueError("Automatic class IDs must be unique foreground IDs below 512")


def _finite_plane(scores: HostArray, rows_per_tile: int) -> bool:
    """Check all classes, including padded voxels, with bounded boolean temporaries."""
    return all(
        np.isfinite(scores[:, start : start + rows_per_tile]).all()
        for start in range(0, scores.shape[1], rows_per_tile)
    )


class LabelReducer:
    """Tile first-index max and global-ID lookup without full-volume temporaries.

    ``class_ids`` are the global label IDs of the score channels, in channel order;
    ``shape`` is the ``(Y, Z)`` size of one plane. A voxel takes the ID of its first
    maximum channel when that score is positive, otherwise background (0). Any
    non-finite score sets ``invalid``.
    """

    def __init__(self, class_ids: Sequence[int], shape: Sequence[int]):
        """Validate class IDs and initialize the streamed label reducer."""
        _validate_class_ids(class_ids)
        dtype = label_dtype(class_ids)
        self.ids = np.array(class_ids, dtype=dtype)
        self.invalid = False
        self.rows_per_tile = min(shape[0], max(1, 32768 // shape[1]))
        tile_shape = (self.rows_per_tile, shape[1])
        self.values = np.empty(tile_shape, dtype=np.float32)
        self.indices = np.empty(tile_shape, dtype=np.int64)
        self.labels = np.empty(tile_shape, dtype=dtype)
        self.background = np.empty(tile_shape, dtype=bool)

    def __call__(self, scores: HostArray, output: HostArray) -> None:
        """Reduce one ``(classes, Y, Z)`` score plane into the ``(Y, Z)`` ``output`` labels."""
        for start in range(0, scores.shape[1], self.rows_per_tile):
            end = min(scores.shape[1], start + self.rows_per_tile)
            tile = scores[:, start:end, :]
            count = end - start
            values, indices = self.values[:count], self.indices[:count]
            labels, background = self.labels[:count], self.background[:count]
            self.invalid |= not np.isfinite(tile).all()
            np.max(tile, axis=0, out=values)
            np.argmax(tile, axis=0, out=indices)
            np.take(self.ids, indices, out=labels)
            np.less_equal(values, 0, out=background)
            labels[background] = 0
            output[start:end] = labels


def bounded_labels(scores: ArrayValue, class_ids: Sequence[int]) -> HostArray:
    """Reduce one FP32 score volume, returning bundle FP32 output labels.

    ``scores`` is ``(1, len(class_ids), X, Y, Z)`` in class-ID order; the result is
    float32 ``(1, 1, X, Y, Z)`` global labels. Raises ``ValueError`` for a wrong
    shape or dtype, or non-finite scores.
    """
    scores = np.asarray(scores)
    if scores.ndim != 5 or scores.shape[:2] != (1, len(class_ids)) or scores.dtype != np.float32:
        raise ValueError("Automatic reduction requires one FP32 score tensor in class-ID order")
    reducer = LabelReducer(class_ids, scores.shape[-2:])
    output = np.empty((1, 1, *scores.shape[2:]), dtype=label_dtype(class_ids))
    for plane in range(scores.shape[2]):
        reducer(scores[0, :, plane], output[0, 0, plane])
    if reducer.invalid:
        raise ValueError("NV automatic scores contain NaN or infinity")
    return output.astype(scores.dtype)


def centered_padding(shape: Sequence[int], roi: Sequence[int]) -> list[tuple[int, int]]:
    """Per-axis (before, after) padding that centers an image smaller than its ROI."""
    return [
        (max(patch - size, 0) // 2, (max(patch - size, 0) + 1) // 2)
        for size, patch in zip(shape, roi, strict=True)
    ]


def window_starts(size: int, patch: int, overlap: float) -> list[int]:
    """Place windows on a padded axis, pulling the final window back to the edge."""
    from medmlx_core.sliding_window import dense_patch_slices

    step = patch if patch == size else max(int(patch * (1 - overlap)), 1)
    slices = dense_patch_slices((size,), (patch,), (step,), return_slice=False)
    return [bounds[0][0] for bounds in slices]


def ring_slices(start: int, length: int, depth: int) -> list[tuple[slice, slice]]:
    """Pair patch-relative and ring slices, splitting only at wraparound."""
    slot = start % depth
    first = min(length, depth - slot)
    parts = [(slice(0, first), slice(slot, slot + first))]
    if first < length:
        parts.append((slice(first, length), slice(0, length - first)))
    return parts


class _StripScores:
    """Keep a score slab until its last transverse patch and depth group have contributed."""

    def __init__(
        self,
        starts: list[list[int]],
        roi: tuple[int, ...],
        channels: int,
        depth_coverage: HostArray,
        transverse: HostArray,
        consumers: Sequence[tuple[slice, Callable[[int, HostArray], None]]],
    ) -> None:
        self.channels = channels
        self.coverage = depth_coverage
        self.transverse = transverse
        self.consumers = consumers
        # These boundaries allow the overlap to survive the next group without a copy.
        edges = sorted({v for x in starts[0] for v in (x, x + roi[0])})
        self.depths = {
            x: [(a, b) for a, b in pairwise(edges) if x <= a < x + roi[0]]
            for x in starts[0]
        }
        self.next_x = dict(zip(starts[0], [*starts[0][1:], edges[-1]], strict=True))
        self.last_y = [
            max(y for y in starts[1] if y < region.stop and y + roi[1] > region.start)
            for region, _ in consumers
        ]
        self.last_z = starts[2][-1]
        self.tiles: dict[tuple[int, int], HostArray] = {}
        self.live_bytes = 0
        self.peak_bytes = 0
        self.invalid = False

    def add(self, spatial: tuple[slice, ...], classes: slice, prediction: HostArray) -> None:
        """Accumulate a projected class block, then release any newly completed slabs."""
        x, y, z = spatial
        for i, (region, consume) in enumerate(self.consumers):
            first, end = max(y.start, region.start), min(y.stop, region.stop)
            if first >= end:
                continue
            source_rows = slice(first - y.start, end - y.start)
            target_rows = slice(first - region.start, end - region.start)
            last = (
                y.start == self.last_y[i] and z.start == self.last_z
                and classes.stop == self.channels
            )
            for lo, hi in self.depths[x.start]:
                key = (i, lo)
                tile = self.tiles.get(key)
                if tile is None:
                    shape = (
                        hi - lo, self.channels, region.stop - region.start, self.transverse.shape[1]
                    )
                    # Anonymous pages start at zero and return to the OS when
                    # the final view dies, even for differently sized slabs.
                    tile = np.ndarray(shape, dtype=np.float32, buffer=mmap(-1, 4 * prod(shape)))
                    self.tiles[key] = tile
                    self.live_bytes += tile.nbytes
                    self.peak_bytes = max(self.peak_bytes, self.live_bytes)
                fragment = prediction[0, :, lo - x.start : hi - x.start, source_rows, :]
                tile[:, classes, target_rows, z] += np.moveaxis(fragment, 0, 1)
                if last and hi <= self.next_x[x.start]:
                    self.finish(lo, tile, region, consume)
                    self.live_bytes -= tile.nbytes
                    del self.tiles[key]
                del tile

    def finish(
        self, start: int, tile: HostArray, region: slice, consume: Callable[[int, HostArray], None]
    ) -> None:
        """Normalize and restore completed planes before releasing their backing tile."""
        for plane, scores in enumerate(tile, start):
            count = np.minimum(self.coverage[plane] * self.transverse[region], 2**24)
            scores /= count.astype(np.float32)
            self.invalid |= not np.isfinite(scores).all()
            consume(plane, scores)


def _stream_scores_metal(
    raw: HostArray,
    predictor: CoordinatePredictor[array],
    class_ids: Sequence[int],
    roi: tuple[int, ...],
    padded: tuple[int, ...],
    padding: list[int],
    groups: list[tuple[int, list[tuple[slice, ...]]]],
    weights: HostArray | None,
    coverage: list[HostArray],
    transverse_coverage: HostArray,
    labels: HostArray | None,
    finalized: Callable[[int, HostArray, HostArray], None] | None,
    metrics: Metrics | RollingMetricsBuilder | None,
    mx: MlxRuntime,
    score_strips: Sequence[tuple[slice, Callable[[int, HostArray], None]]] = (),
) -> None:
    """Blend and reduce/export axis-0 ring slabs directly on Metal."""
    from medmlx_core.sliding_window import INVALID_LABEL, reduce_label_slab

    depth, channels = roi[0], len(class_ids)
    scores_mx = mx.zeros((depth, channels, *padded[1:]), dtype=mx.float32)
    counts_mx = mx.zeros((depth, *padded[1:]), dtype=mx.float32) if weights is not None else None
    if metrics is not None:
        metrics.update(
            padded_shape=list(padded),
            padding=padding,
            streaming_axis=0,
            ring_depth=depth,
            predicted_accumulator_bytes=scores_mx.nbytes,
            count_buffer_bytes=(
                counts_mx.nbytes
                if counts_mx is not None
                else transverse_coverage.nbytes + sum(axis.nbytes for axis in coverage)
            ),
            label_buffer_bytes=0 if labels is None else labels.nbytes,
            accumulator_dtype="float32",
        )
    device_raw = mx.array(raw)
    weights_mx = None if weights is None else mx.array(weights, dtype=mx.float32)
    class_ids_mx = mx.array(np.array(class_ids, dtype=np.uint16), dtype=mx.uint16)
    cov0_mx = (
        mx.array(coverage[0].astype(np.int64, copy=False), dtype=mx.int64)
        if counts_mx is None
        else None
    )
    trans_mx = (
        mx.array(transverse_coverage.astype(np.int64, copy=False), dtype=mx.int64)
        if counts_mx is None
        else None
    )
    any_invalid_mx = mx.array(False)
    zero_scalar = mx.array(0.0, dtype=mx.float32)
    mx.eval(scores_mx, device_raw, class_ids_mx, zero_scalar)
    queued: deque[Future[None]] = deque()

    def drain() -> None:
        """Finish queued host copy/callback work before reusing storage."""
        while queued:
            queued.popleft().result()

    def copy_labels(lo: int, hi: int, slab: array) -> None:
        assert labels is not None
        labels[lo:hi] = np.asarray(slab)

    def finalize_chunk(
        lo: int,
        hi: int,
        norm_slab: array,
        count_slab: array,
        lbl_slab: array | None,
    ) -> None:
        norm_host = np.asarray(norm_slab, dtype=np.float32)
        count_host = np.asarray(count_slab, dtype=np.float32)
        if lbl_slab is not None:
            assert labels is not None
            labels[lo:hi] = np.asarray(lbl_slab)
        assert finalized is not None
        for offset, plane in enumerate(range(lo, hi)):
            finalized(plane, norm_host[offset], count_host[offset])

    def emit_strips(lo: int, norm_slab: array) -> None:
        norm_host = np.asarray(norm_slab, dtype=np.float32)
        for region, consume in score_strips:
            for offset, plane in enumerate(range(lo, lo + norm_host.shape[0])):
                consume(plane, norm_host[offset, :, region, :])

    with ThreadPoolExecutor(max_workers=1) as host:
        try:
            for index, (origin, patches) in enumerate(groups):
                for spatial in patches:
                    coords = [slice(0, 1), slice(None), *spatial]
                    output = predictor(device_raw[tuple(coords)], [coords])
                    blocks = output if isinstance(output, Iterator) else iter((output,))
                    del output
                    channel = 0
                    for prediction in blocks:
                        shape = tuple(prediction.shape)
                        if (
                            len(shape) != 5
                            or shape[0] != 1
                            or shape[2:] != roi
                            or not 0 < shape[1] <= channels - channel
                        ):
                            raise ValueError(
                                "NV patch output does not match its admitted channel/spatial shape"
                            )
                        end_channel = channel + shape[1]
                        classes = slice(channel, end_channel)
                        block = prediction[0]
                        if weights_mx is not None:
                            block = block * weights_mx
                        tr = mx.transpose(block, (1, 0, 2, 3))
                        for source, target in ring_slices(origin, depth, depth):
                            scores_mx = cast("IndexedUpdates", scores_mx.at)[
                                (target, classes, *spatial[1:])
                            ].add(tr[source])
                            if (
                                counts_mx is not None
                                and weights_mx is not None
                                and classes.start == 0
                            ):
                                counts_mx = cast("IndexedUpdates", counts_mx.at)[
                                    (target, *spatial[1:])
                                ].add(weights_mx[source])
                        channel = end_channel
                        del prediction, block, tr
                    if channel != channels:
                        raise ValueError(
                            "NV patch output does not match its admitted channel/spatial shape"
                        )
                    if counts_mx is not None:
                        mx.async_eval(scores_mx, counts_mx)
                    else:
                        mx.async_eval(scores_mx)
                end = groups[index + 1][0] if index + 1 < len(groups) else padded[0]
                for src_rel, slot_slice in ring_slices(origin, end - origin, depth):
                    lo = origin + cast("int", src_rel.start)
                    hi = origin + cast("int", src_rel.stop)
                    if counts_mx is None:
                        assert cov0_mx is not None and trans_mx is not None
                        count_slab = mx.minimum(
                            cov0_mx[lo:hi, None, None] * trans_mx[None, :, :], 2**24
                        ).astype(mx.float32)
                    else:
                        count_slab = counts_mx[slot_slice]
                    scores_slice = scores_mx[slot_slice]
                    if labels is not None and finalized is None:
                        lbl_slab = reduce_label_slab(
                            scores_slice,
                            count_slab,
                            class_ids_mx,
                            positive_only=True,
                            channel_axis=1,
                        )
                        any_invalid_mx = mx.logical_or(
                            any_invalid_mx, mx.any(lbl_slab == INVALID_LABEL)
                        )
                        mx.eval(lbl_slab, any_invalid_mx)
                        drain()
                        queued.append(host.submit(copy_labels, lo, hi, lbl_slab))
                        del lbl_slab
                    elif finalized is not None:
                        norm_slab = scores_slice / count_slab[:, None, :, :]
                        if labels is not None:
                            lbl_slab = reduce_label_slab(
                                scores_slice,
                                count_slab,
                                class_ids_mx,
                                positive_only=True,
                                channel_axis=1,
                            )
                            any_invalid_mx = mx.logical_or(
                                any_invalid_mx, mx.any(lbl_slab == INVALID_LABEL)
                            )
                            mx.eval(norm_slab, count_slab, lbl_slab, any_invalid_mx)
                        else:
                            slab_bad = mx.logical_not(mx.all(mx.isfinite(norm_slab)))
                            if counts_mx is not None:
                                slab_bad = mx.logical_or(
                                    slab_bad, mx.logical_not(mx.all(count_slab > 0))
                                )
                            any_invalid_mx = mx.logical_or(any_invalid_mx, slab_bad)
                            mx.eval(norm_slab, count_slab, any_invalid_mx)
                            lbl_slab = None
                        drain()
                        queued.append(
                            host.submit(finalize_chunk, lo, hi, norm_slab, count_slab, lbl_slab)
                        )
                        del norm_slab, lbl_slab
                    elif score_strips:
                        norm_slab = scores_slice / count_slab[:, None, :, :]
                        slab_bad = mx.logical_not(mx.all(mx.isfinite(norm_slab)))
                        any_invalid_mx = mx.logical_or(any_invalid_mx, slab_bad)
                        mx.eval(norm_slab, any_invalid_mx)
                        drain()
                        queued.append(host.submit(emit_strips, lo, norm_slab))
                        del norm_slab, slab_bad
                    else:
                        norm_slab = scores_slice / count_slab[:, None, :, :]
                        slab_bad = mx.logical_not(mx.all(mx.isfinite(norm_slab)))
                        if counts_mx is not None:
                            slab_bad = mx.logical_or(
                                slab_bad, mx.logical_not(mx.all(count_slab > 0))
                            )
                        any_invalid_mx = mx.logical_or(any_invalid_mx, slab_bad)
                        mx.eval(any_invalid_mx)
                        del norm_slab, slab_bad
                    del count_slab, scores_slice
                    clear_len = min(hi - lo, padded[0] - depth - lo)
                    if clear_len > 0:
                        slot_start = cast("int", slot_slice.start)
                        clear_slice = slice(slot_start, slot_start + clear_len)
                        scores_mx[clear_slice] = zero_scalar
                        if counts_mx is not None:
                            counts_mx[clear_slice] = zero_scalar
                            mx.async_eval(scores_mx, counts_mx)
                        else:
                            mx.async_eval(scores_mx)
        finally:
            drain()
    if bool(any_invalid_mx.item()):
        raise ValueError("NV rolling logits contain nonfinite scores or missing coverage")


def rolling_logits[ArrayT: ArrayValue](
    inputs: ArrayValue,
    predictor: CoordinatePredictor[ArrayT],
    class_ids: Sequence[int],
    roi_size: Sequence[int],
    *,
    overlap: float = 0.25,
    weight: ArrayValue | None = None,
    finalized: Callable[[int, HostArray, HostArray], None] | None = None,
    metrics: Metrics | RollingMetricsBuilder | None = None,
    mx: ArrayBoundary[ArrayT] | None = None,
) -> HostArray:
    """Predict once per patch; return FP32 labels using an axis-0 score ring.

    Only the MLX predictor runs on the device. Host scores occupy
    ``classes * roi[0] * padded[1] * padded[2] * 4`` bytes, independent of
    volume depth; one more finished prediction can wait for the host. Host
    accumulation and ``finalized`` run on one worker thread, in plane order,
    while the next patch is predicted; label reduction of each finished plane
    runs on a second thread beside ``finalized``. ``finalized`` receives borrowed
    score/count plane views; copy them inside the callback if needed after
    they are recycled.
    """
    labels = stream_scores(
        inputs,
        predictor,
        class_ids,
        roi_size,
        overlap=overlap,
        weight=weight,
        finalized=finalized,
        metrics=metrics,
        mx=mx,
        reduce_labels=True,
    )
    assert labels is not None
    return labels


def stream_scores[ArrayT: ArrayValue](
    inputs: ArrayValue,
    predictor: CoordinatePredictor[ArrayT],
    class_ids: Sequence[int],
    roi_size: Sequence[int],
    *,
    overlap: float = 0.25,
    weight: ArrayValue | None = None,
    finalized: Callable[[int, HostArray, HostArray], None] | None = None,
    metrics: Metrics | RollingMetricsBuilder | None = None,
    mx: ArrayBoundary[ArrayT] | None = None,
    reduce_labels: bool = False,
    score_strips: Sequence[tuple[slice, Callable[[int, HostArray], None]]] = (),
) -> HostArray | None:
    """Stream normalized score/count planes in axis-0 order, optionally reducing labels.

    Score-only restoration replaces label reduction with a bounded finite-value
    scan, running beside ``finalized`` on the same worker as label reduction.
    Both routes reject nonfinite scores and missing coverage after all finalized
    callbacks, before a runner can publish output. Callback views are borrowed
    until the callback returns; the slot is recycled after both consumers finish.

    ``inputs`` is float32 ``(1, 1, X, Y, Z)``, edge-padded to at least ``roi_size``.
    Windows are placed with the given ``overlap`` fraction; scores are divided by
    the accumulated weight (``weight`` defaults to ones, i.e. constant blending).
    A predictor can yield contiguous class blocks in ``class_ids`` order.
    For unit weights, independent ``score_strips`` consumers accept their
    respective (possibly overlapping) rows in ascending plane order. Each
    strip is released after its final patch contribution and callback.
    With ``reduce_labels`` the result is float32 ``(1, 1, X, Y, Z)`` global labels
    cropped to the input size; otherwise ``None``. Raises ``ValueError`` for
    malformed inputs, a patch output of the wrong shape, non-finite scores, or
    voxels no window covered.
    """
    if mx is None:
        from medmlx_core.runtime import import_mlx

        mx = cast("ArrayBoundary[ArrayT]", import_mlx())
    inputs = np.asarray(inputs)
    if inputs.ndim != 5 or inputs.shape[:2] != (1, 1) or inputs.dtype != np.float32:
        raise ValueError("Rolling NV inference requires one FP32 3D image")
    roi = tuple(int(v) for v in roi_size)
    if len(roi) != 3 or any(v < 1 for v in roi) or any(v < 1 for v in inputs.shape[2:]):
        raise ValueError("Rolling NV inference requires positive 3D image/ROI sizes")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be >= 0 and < 1")
    original = tuple(inputs.shape[2:])
    padded = tuple(max(size, patch) for size, patch in zip(original, roi, strict=True))
    pairs = centered_padding(original, roi)
    padding = [value for pair in reversed(pairs) for value in pair]
    raw = np.pad(inputs, [(0, 0), (0, 0), *pairs], mode="edge") if any(padding) else inputs
    starts = [window_starts(size, patch, overlap) for size, patch in zip(padded, roi, strict=True)]
    windows = [
        tuple(slice(i, i + width) for i, width in zip(pos, roi, strict=True))
        for pos in product(*starts)
    ]
    depth, channels = roi[0], len(class_ids)
    # Finalization visits one depth slot at a time. Keep each slot contiguous.
    if score_strips and (weight is not None or reduce_labels or finalized is not None):
        raise ValueError("Strip restoration requires unit weights and a single score consumer")
    weights = None if weight is None else np.asarray(weight)
    if weights is not None and (weights.shape != roi or weights.dtype != np.float32):
        raise ValueError("Rolling weights must be an FP32 ROI map")
    _validate_class_ids(class_ids)
    # With unit weights the complete Cartesian patch grid gives separable
    # coverage. Repeated FP32 additions of one saturate at 2**24.
    coverage: list[HostArray] = []
    transverse_coverage = np.empty((0, 0), dtype=np.int64)
    if weights is None:
        for size, patch, axis_starts in zip(padded, roi, starts, strict=True):
            axis = np.zeros(size + 1, dtype=np.int64)
            for start in axis_starts:
                axis[start] += 1
                axis[start + patch] -= 1
            coverage.append(np.cumsum(axis[:-1]))
        transverse_coverage = coverage[1][:, None] * coverage[2][None, :]
    groups = [
        (int(origin), list(patches)) for origin, patches in groupby(windows, lambda s: s[0].start)
    ]
    labels = np.empty(padded, dtype=label_dtype(class_ids)) if reduce_labels else None
    if (
        hasattr(mx, "fast")
        and depth * channels * padded[1] * padded[2] * 4 <= _METAL_SLAB_MAX_BYTES
    ):
        _stream_scores_metal(
            raw,
            cast("CoordinatePredictor[array]", predictor),
            class_ids,
            roi,
            padded,
            padding,
            groups,
            weights,
            coverage,
            transverse_coverage,
            labels,
            finalized,
            metrics,
            cast("MlxRuntime", mx),
            score_strips=score_strips,
        )
        if labels is None:
            return None
        crop = tuple(
            slice(before, before + size) for (before, _), size in zip(pairs, original, strict=True)
        )
        return labels[crop][None, None].astype(inputs.dtype)
    scores = None if score_strips else np.zeros((depth, channels, *padded[1:]), dtype=np.float32)
    counts = np.zeros((depth, *padded[1:]), dtype=np.float32) if weights is not None else None
    reducer = LabelReducer(class_ids, padded[1:]) if reduce_labels else None
    rows_per_tile = min(padded[1], max(1, 32768 // padded[2]))
    invalid = False
    strips = (
        _StripScores(starts, roi, channels, coverage[0], transverse_coverage, score_strips)
        if score_strips else None
    )
    if metrics is not None:
        metrics.update(
            padded_shape=list(padded),
            padding=padding,
            streaming_axis=0,
            ring_depth=depth,
            predicted_accumulator_bytes=0 if scores is None else scores.nbytes,
            count_buffer_bytes=(
                counts.nbytes
                if counts is not None
                else transverse_coverage.nbytes + sum(axis.nbytes for axis in coverage)
            ),
            label_buffer_bytes=0 if labels is None else labels.nbytes,
            accumulator_dtype="float32",
        )

    def accumulate(
        origin: int, spatial: tuple[slice, ...], classes: slice, prediction: HostArray
    ) -> None:
        """Accumulate one class block and count each patch's blend weights once."""
        if strips is not None:
            strips.add(spatial, classes, prediction)
            return
        assert scores is not None
        if weights is not None:
            # MONAI weights in the predictor dtype before FP32 accumulation.
            prediction = np.array(prediction)
            prediction *= weights
        # The default all-ones map changes no value, so its scores come straight
        # from the device buffer without a copy or multiply.
        for source, target in ring_slices(origin, depth, depth):
            transverse = spatial[1:]
            scores[(target, classes, *transverse)] += np.moveaxis(prediction[0, :, source], 0, 1)
            if counts is not None and weights is not None and classes.start == 0:
                counts[(target, *transverse)] += weights[source]

    def finish(origin: int, end: int) -> None:
        """Finalize completed score planes and track invalid values."""
        nonlocal invalid
        assert scores is not None
        for plane in range(origin, end):
            slot = plane % depth
            if counts is None:
                count = np.minimum(coverage[0][plane] * transverse_coverage, 2**24).astype(
                    np.float32
                )
            else:
                count = counts[slot]
                invalid |= bool((count <= 0).any())
            scores_at_plane = scores[slot]
            with np.errstate(divide="ignore", invalid="ignore"):
                scores_at_plane /= count
            reduced = None
            finite = None
            if reducer is not None and labels is not None:
                # Reduction owns its finite-value state; this host worker owns
                # coverage state. Wait below before either reuses the plane.
                reduced = reduction.submit(reducer, scores_at_plane, labels[plane])
            else:
                # Preserve overlap with restoration without computing its unused
                # low-resolution labels. The host owns the returned invalid state.
                finite = reduction.submit(_finite_plane, scores_at_plane, rows_per_tile)
            if finalized is not None:
                finalized(plane, scores_at_plane, count)
            if reduced is not None:
                reduced.result()
            if finite is not None:
                invalid |= not finite.result()
            # The last use of a slot needs no clearing before the ring is released.
            if plane + depth < padded[0]:
                scores_at_plane.fill(0)
                if counts is not None:
                    count.fill(0)

    # One host thread runs every accumulation and finished plane in submission
    # order, while the device predicts the next block and MLX releases the GIL.
    queued: deque[Future[None]] = deque()

    def drain() -> None:
        """Finish queued asynchronous work before reusing its storage."""
        while queued:
            queued.popleft().result()

    with ThreadPoolExecutor(max_workers=1) as host, ThreadPoolExecutor(max_workers=1) as reduction:
        for index, (origin, patches) in enumerate(groups):
            for spatial in patches:
                coords = [slice(0, 1), slice(None), *spatial]
                output = predictor(mx.array(raw[tuple(coords)]), [coords])
                blocks = output if isinstance(output, Iterator) else iter((output,))
                del output
                channel = 0
                for prediction in blocks:
                    shape = tuple(prediction.shape)
                    if (
                        len(shape) != 5
                        or shape[0] != 1
                        or shape[2:] != roi
                        or not 0 < shape[1] <= channels - channel
                    ):
                        raise ValueError(
                            "NV patch output does not match its admitted channel/spatial shape"
                        )
                    end_channel = channel + shape[1]
                    mx.eval(prediction)
                    # The queued read-only view owns the evaluated buffer until accumulation.
                    values = np.asarray(memoryview(cast("Buffer", prediction)))
                    # Two partial blocks may overlap stitching. Keep only one
                    # queued result when the predictor emits a full window.
                    queue_limit = 2 if shape[1] < channels and strips is None else 1
                    while len(queued) >= queue_limit:
                        queued.popleft().result()
                    classes = slice(channel, end_channel)
                    queued.append(host.submit(accumulate, origin, spatial, classes, values))
                    channel = end_channel
                    del values, prediction
                if channel != channels:
                    raise ValueError(
                        "NV patch output does not match its admitted channel/spatial shape"
                    )
            end = groups[index + 1][0] if index + 1 < len(groups) else padded[0]
            if strips is None:
                queued.append(host.submit(finish, origin, end))
        drain()
    if strips is not None:
        invalid |= strips.invalid
        if metrics is not None:
            metrics.update(predicted_accumulator_bytes=strips.peak_bytes)
    if invalid or (reducer is not None and reducer.invalid):
        raise ValueError("NV rolling logits contain nonfinite scores or missing coverage")
    if labels is None:
        return None
    crop = tuple(
        slice(before, before + size) for (before, _), size in zip(pairs, original, strict=True)
    )
    return labels[crop][None, None].astype(inputs.dtype)
