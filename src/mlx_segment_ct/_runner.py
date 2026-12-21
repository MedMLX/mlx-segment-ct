"""Execution engine and reusable cohort session for VISTA-3D."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from importlib.metadata import version
from math import prod
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import publish
from medmlx_core.outputs import artifact
from medmlx_core.typing import MlxRuntime
from medmlx_core.weights import load_tensors, weights_file, weights_revision

from mlx_segment_ct._types import (
    Details,
    HostArray,
    Metrics,
    Modality,
    ModelId,
    PatchCoordinates,
    Precision,
    PublishedDetails,
    Restoration,
    RollingMetrics,
    RollingMetricsBuilder,
    RunResult,
)
from mlx_segment_ct._validation import (
    AUTOMATIC_WEIGHTS,
    CORRECTION_WEIGHTS,
    CTMR_ROI_SIZE,
    ROI_SIZE,
    SOURCE_REVISION,
    ValidatedRequest,
    bundle_settings,
    previous_logits,
    validate_checkpoint,
    validate_precision,
    validate_run_inputs,
)
from mlx_segment_ct.labels import (
    InteractivePrompt,
    Prompt,
    class_ids_for_prompt,
    label_name,
    label_rules,
)

if TYPE_CHECKING:
    from mlx.core import array

    from mlx_segment_ct.mlx_network import AutomaticModel
    from mlx_segment_ct.mlx_point import PointModel
    from mlx_segment_ct.restoration import ScoreRestorer

# Measured on an M1 Max (commit b674627): 1 GiB cut peak footprint from 15.87 to 9.35 GB
# (CT) and 22.94 to 11.98 GB (MRI) for 3.6-5.7% more wall time. MEDMLX_MLX_CACHE_LIMIT_MB
# overrides it.
_CACHE_LIMIT_BYTES = 1 << 30
_INFERENCE_LOCK = Lock()
_NETWORK_FAILURE = (
    "NV-Segment-CT MLX network failed; its ordered FP32 kernels need Apple Silicon Metal"
)


def cache_limit_bytes() -> int | None:
    """The cache cap to apply, parsed like ``medmlx_core.runtime.apply_default_cache_limit``.

    ``MEDMLX_MLX_CACHE_LIMIT_MB`` is a non-negative integer in MiB; ``off``,
    ``unlimited`` or ``none`` returns ``None`` and leaves the current limit alone.
    """
    from medmlx_core.runtime import CACHE_LIMIT_VARIABLE

    raw = os.environ.get(CACHE_LIMIT_VARIABLE)
    if raw is None or not raw.strip():
        return _CACHE_LIMIT_BYTES
    text = raw.strip().casefold()
    if text in {"off", "unlimited", "none"}:
        return None
    if not (text.isascii() and text.isdigit()):
        raise InvalidInputError(
            f"{CACHE_LIMIT_VARIABLE} must be a non-negative integer (MiB) or "
            f"'unlimited'; got {raw!r}"
        )
    return int(text) << 20


class TensorLoader(Protocol):
    """Callable matching ``medmlx_core.weights.load_tensors``."""

    def __call__(
        self,
        path: Path,
        *,
        model_id: str,
        label: str,
        shapes: Mapping[str, tuple[int, ...]],
    ) -> dict[str, array]:
        """Load and validate weights for one checkpoint file."""
        ...


class Vista3dModel:
    """Reusable VISTA-3D model keeping weights and compiled heads loaded across runs.

    Use :func:`load_model` to construct an instance or use a ``with`` block so
    cached MLX weights and compiled buffers are released on exit.
    """

    def __init__(
        self,
        *,
        model: ModelId = "mlx-segment-ct",
        weights_path: str | os.PathLike[str] | None = None,
        precision: Precision = "source-fp32",
        interactive: bool = False,
        tensor_loader: TensorLoader = load_tensors,
    ) -> None:
        """Load automatic (and optionally point-correction) weights once for repeated runs."""
        import medmlx_core.runtime as medmlx_runtime

        from mlx_segment_ct.mlx_network import required_shapes

        if not isinstance(cast("object", interactive), bool):
            raise InvalidInputError("NV-Segment-CT interactive must be true or false")
        checkpoint = validate_checkpoint(model)
        validated_precision = validate_precision(precision)
        automatic_file = weights_file(model, weights_path, AUTOMATIC_WEIGHTS)
        weights_dir = automatic_file.parent
        if interactive:
            weights_file(model, weights_path, CORRECTION_WEIGHTS)

        mx = medmlx_runtime.import_mlx()
        self.model: ModelId = model
        self._checkpoint = checkpoint
        self.weights_dir: Path = weights_dir
        self.weights_revision: str | None = weights_revision(weights_dir)
        self.precision: Precision = validated_precision
        self._mx: MlxRuntime = mx
        self._tensor_loader: TensorLoader = tensor_loader
        self._closed = False
        self._automatic_cache: dict[tuple[int, ...], AutomaticModel] = {}
        self._point_weights: dict[str, array] | None = None
        self._point_model: PointModel | None = None
        self._automatic_weights: dict[str, array] | None = tensor_loader(
            automatic_file,
            model_id=model,
            label=checkpoint,
            shapes=required_shapes(),
        )
        mx.eval(self._automatic_weights)
        if interactive:
            self._ensure_point_model()

    def _ensure_point_model(self) -> tuple[dict[str, array], PointModel]:
        """Load and merge point-correction weights on first interactive use."""
        from mlx_segment_ct.mlx_point import PointModel

        if self._point_weights is None or self._point_model is None:
            weights = _load_point_weights(
                self._mx,
                self.weights_dir,
                include_automatic=True,
                automatic_weights=self._automatic_weights,
                tensor_loader=self._tensor_loader,
            )
            self._point_weights = weights
            self._point_model = PointModel(weights, mx=self._mx, precision=self.precision)
        return self._point_weights, self._point_model

    def run(
        self,
        *,
        image_path: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        segment_all: bool = False,
        classes: str | Sequence[str] | Sequence[int] | None = None,
        previous_logits_path: str | os.PathLike[str] | None = None,
        points: Sequence[Sequence[float]] | None = None,
        point_labels: Sequence[int] | None = None,
        point_start: int = 0,
        interactive: bool = False,
        overwrite: bool = False,
        modality: Modality | None = None,
        restoration: Restoration = "scores",
    ) -> RunResult:
        """Segment one scan or perform a point correction using the loaded model weights."""
        started = time.perf_counter()
        if self._closed or self._automatic_weights is None:
            raise RuntimeError("Vista3dModel is closed")
        validated = validate_run_inputs(
            model=self.model,
            image_path=image_path,
            output_dir=output_dir,
            segment_all=segment_all,
            classes=classes,
            previous_logits_path=previous_logits_path,
            points=points,
            point_labels=point_labels,
            point_start=point_start,
            interactive=interactive,
            overwrite=overwrite,
            modality=modality,
            precision=self.precision,
            restoration=restoration,
        )
        return _infer_and_publish(
            self._mx,
            self.weights_dir,
            validated,
            point_start,
            started,
            modality,
            tensor_loader=self._tensor_loader,
            automatic_weights=self._automatic_weights,
            automatic_cache=self._automatic_cache,
            point_provider=self._ensure_point_model,
            cached_revision=self.weights_revision,
        )

    def close(self) -> None:
        """Release loaded weights, cached heads, and clear unused MLX buffers."""
        with _INFERENCE_LOCK:
            if self._closed:
                return
            self._closed = True
            self._automatic_cache.clear()
            self._point_model = None
            self._point_weights = None
            self._automatic_weights = None
            clear_cache = getattr(self._mx, "clear_cache", None)
            if callable(clear_cache):
                clear_cache()

    def __enter__(self) -> Vista3dModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Release model resources."""
        self.close()


def run_once(
    *,
    model: ModelId,
    image_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    weights_path: str | os.PathLike[str] | None,
    segment_all: bool,
    classes: str | Sequence[str] | Sequence[int] | None,
    previous_logits_path: str | os.PathLike[str] | None,
    points: Sequence[Sequence[float]] | None,
    point_labels: Sequence[int] | None,
    point_start: int,
    interactive: bool,
    overwrite: bool,
    modality: Modality | None,
    precision: Precision,
    restoration: Restoration,
    roi_size: tuple[int, int, int] = ROI_SIZE,
    ctmr_roi_size: tuple[int, int, int] = CTMR_ROI_SIZE,
    tensor_loader: TensorLoader = load_tensors,
) -> RunResult:
    """Validate arguments, resolve weights, and execute one isolated VISTA-3D run."""
    started = time.perf_counter()
    validated = validate_run_inputs(
        model=model,
        image_path=image_path,
        output_dir=output_dir,
        segment_all=segment_all,
        classes=classes,
        previous_logits_path=previous_logits_path,
        points=points,
        point_labels=point_labels,
        point_start=point_start,
        interactive=interactive,
        overwrite=overwrite,
        modality=modality,
        precision=precision,
        restoration=restoration,
    )
    import medmlx_core.runtime as medmlx_runtime

    mx = medmlx_runtime.import_mlx()
    automatic_file = weights_file(model, weights_path, AUTOMATIC_WEIGHTS)
    if isinstance(validated.plan, InteractivePrompt):
        weights_file(model, weights_path, CORRECTION_WEIGHTS)
    return _infer_and_publish(
        mx,
        automatic_file.parent,
        validated,
        point_start,
        started,
        modality,
        roi_size=roi_size,
        ctmr_roi_size=ctmr_roi_size,
        tensor_loader=tensor_loader,
    )


def _infer_and_publish(
    mx: MlxRuntime,
    weights_dir: Path,
    validated: ValidatedRequest,
    point_start: int,
    started: float,
    modality: str | None = None,
    *,
    roi_size: tuple[int, int, int] = ROI_SIZE,
    ctmr_roi_size: tuple[int, int, int] = CTMR_ROI_SIZE,
    tensor_loader: TensorLoader = load_tensors,
    automatic_weights: dict[str, array] | None = None,
    automatic_cache: dict[tuple[int, ...], AutomaticModel] | None = None,
    point_provider: Callable[[], tuple[dict[str, array], PointModel]] | None = None,
    cached_revision: str | None = None,
) -> RunResult:
    """Run the planned request on MLX and publish the mask."""
    import medmlx_core.runtime as medmlx_runtime

    plan = validated.plan
    # MLX memory limits and the peak counter are shared by requests in this process.
    with _INFERENCE_LOCK:
        mx.synchronize()
        cache_limit = cache_limit_bytes()
        previous_limit = mx.set_cache_limit(cache_limit) if cache_limit is not None else None
        try:
            if cache_limit is not None and previous_limit is not None and (
                previous_limit < cache_limit
            ):
                mx.set_cache_limit(previous_limit)
            mx.reset_peak_memory()
            if isinstance(plan, InteractivePrompt):
                details = _interactive(
                    mx,
                    weights_dir,
                    validated.image_file,
                    validated.destination,
                    plan,
                    previous_file=validated.previous_file,
                    point_start=point_start,
                    precision=validated.precision,
                    restoration=validated.restoration,
                    roi_size=roi_size,
                    ctmr_roi_size=ctmr_roi_size,
                    tensor_loader=tensor_loader,
                    automatic_weights=automatic_weights,
                    automatic_cache=automatic_cache,
                    point_provider=point_provider,
                )
            else:
                details = _segment(
                    mx,
                    weights_dir,
                    validated.image_file,
                    validated.destination,
                    plan,
                    modality,
                    precision=validated.precision,
                    restoration=validated.restoration,
                    roi_size=roi_size,
                    ctmr_roi_size=ctmr_roi_size,
                    tensor_loader=tensor_loader,
                    automatic_weights=automatic_weights,
                    automatic_cache=automatic_cache,
                )
            mx.synchronize()
            peak_memory = mx.get_peak_memory()
        finally:
            if previous_limit is not None:
                mx.set_cache_limit(previous_limit)
    revision = cached_revision if cached_revision is not None else weights_revision(weights_dir)
    details.update(
        weights_revision=revision,
        checkpoint=plan.rules.checkpoint,
        restoration=validated.restoration,
        backend="mlx",
        mlx_version=version("mlx"),
        mlx_default_device=medmlx_runtime.mlx_default_device_name(mx),
        precision=validated.precision,
        source_revision=SOURCE_REVISION,
        mlx_peak_memory_bytes=peak_memory,
        elapsed_seconds=round(time.perf_counter() - started, 6),
    )
    return {
        "outputs": {"mask": validated.destination.as_posix()},
        "artifacts": {
            "mask": artifact(
                kind="label_map",
                coordinate_space="image_physical",
                grid_of="image_path",
                # Zero-shot CTMR point classes (IDs above the 345-label vocabulary) have no
                # bundle name; the artifact says so rather than leaving the name empty.
                labels=[
                    {
                        "value": item["value"],
                        "name": item["name"] or f"unnamed label {item['value']}",
                    }
                    for item in details["output_labels"]
                ],
            )
        },
        "details": cast("PublishedDetails", details),
    }


def _get_automatic_model(
    mx: MlxRuntime,
    weights_dir: Path,
    checkpoint_model_id: ModelId,
    checkpoint_label: str,
    class_ids: Sequence[int],
    *,
    precision: Precision,
    tensor_loader: TensorLoader,
    automatic_weights: dict[str, array] | None,
    automatic_cache: dict[tuple[int, ...], AutomaticModel] | None,
) -> AutomaticModel:
    """Return a cached or freshly constructed ``AutomaticModel`` for ``class_ids``."""
    from mlx_segment_ct.mlx_network import AutomaticModel, required_shapes

    key = tuple(class_ids)
    if automatic_cache is not None and key in automatic_cache:
        return automatic_cache[key]
    weights = automatic_weights
    if weights is None:
        weights = tensor_loader(
            weights_dir / AUTOMATIC_WEIGHTS,
            model_id=checkpoint_model_id,
            label=checkpoint_label,
            shapes=required_shapes(),
        )
    model = AutomaticModel(weights, class_ids, mx=mx, precision=precision)
    if automatic_cache is not None:
        automatic_cache[key] = model
    return model


def _interactive(
    mx: MlxRuntime,
    weights_dir: Path,
    image_file: Path,
    destination: Path,
    prompt: InteractivePrompt,
    *,
    previous_file: Path | None = None,
    point_start: int = 0,
    precision: Precision = "source-fp32",
    restoration: str = "scores",
    roi_size: tuple[int, int, int] = ROI_SIZE,
    ctmr_roi_size: tuple[int, int, int] = CTMR_ROI_SIZE,
    tensor_loader: TensorLoader = load_tensors,
    automatic_weights: dict[str, array] | None = None,
    automatic_cache: dict[tuple[int, ...], AutomaticModel] | None = None,
    point_provider: Callable[[], tuple[dict[str, array], PointModel]] | None = None,
) -> Details:
    """Run click-conditioned inference and publish its restored segmentation."""
    from mlx_segment_ct.bundle_transforms import load_volume, preprocess, save_label_map
    from mlx_segment_ct.interactive import (
        interactive_labels,
        interactive_logits,
        interactive_scores,
        transform_points,
    )
    from mlx_segment_ct.mlx_point import PointModel, SharedPointAutomatic
    from mlx_segment_ct.restoration import ScoreRestorer

    tick = time.perf_counter()
    resolved_roi, intensity = bundle_settings(
        prompt.rules, roi_size=roi_size, ctmr_roi_size=ctmr_roi_size
    )
    volume, affine = load_volume(image_file)
    points, _ = prompt.arrays()
    if ((points < 0) | (points >= np.asarray(volume.shape[1:]))).any():
        raise InvalidInputError("Interactive click is outside the original CT voxel grid")
    prepared = preprocess(volume, affine, intensity=intensity)
    transformed = transform_points(prepared, prompt)
    previous = (
        None if previous_file is None else previous_logits(previous_file, prepared.image.shape)
    )
    automatic = None
    joint = None
    try:
        if point_provider is not None:
            weights, point = point_provider()
        else:
            weights = _load_point_weights(
                mx,
                weights_dir,
                include_automatic=prompt.uses_automatic,
                automatic_weights=automatic_weights,
                tensor_loader=tensor_loader,
            )
            point = PointModel(weights, mx=mx, precision=precision)
        if prompt.uses_automatic:
            if prompt.class_label is None:
                raise ModelExecutionError("Automatic interactive branch requires a class label")
            checkpoint_model_id: ModelId = (
                "mlx-segment-ctmr"
                if prompt.rules.checkpoint == "NV-Segment-CTMR"
                else "mlx-segment-ct"
            )
            automatic = _get_automatic_model(
                mx,
                weights_dir,
                checkpoint_model_id,
                prompt.rules.checkpoint,
                (prompt.class_label,),
                precision=precision,
                tensor_loader=tensor_loader,
                automatic_weights=weights if automatic_weights is None else automatic_weights,
                automatic_cache=automatic_cache,
            )
            joint = SharedPointAutomatic(point, automatic)
    except RuntimeError as exc:
        raise ModelExecutionError(f"{_NETWORK_FAILURE}: {exc}") from exc
    metrics: Metrics = {"patch_seconds": []}
    load_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    try:
        logits = interactive_logits(
            prepared.image[None],
            transformed,
            point,
            mx=mx,
            roi_size=resolved_roi,
            automatic_model=automatic,
            joint_model=joint,
            metrics=metrics,
            previous_logits=previous,
            point_start=point_start,
        )
        if restoration == "bundle":
            labels = interactive_labels(logits, transformed)
        else:
            labels = interactive_scores(logits, transformed)
    except ValueError as exc:
        raise ModelExecutionError(str(exc)) from exc
    except RuntimeError as exc:
        raise ModelExecutionError(f"{_NETWORK_FAILURE}: {exc}") from exc
    inference_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    if restoration == "bundle":
        restored, restored_affine = prepared.invert(labels)
    else:
        restorer = ScoreRestorer(prepared.restoration_grid(), [prompt.output_label])
        for index in range(labels.shape[1]):
            restorer.add_plane(index, labels[:, index])
        restored, restored_affine = restorer.finish()
    # Uncovered voxels (NaN) are written as 255, as upstream does.
    restored = np.nan_to_num(restored, nan=255.0)
    if not np.isin(restored, [0, prompt.output_label, 255]).all():
        raise ModelExecutionError("Interactive restored mask contains invalid labels")
    publish({destination: lambda path: save_label_map(path, restored, restored_affine)})
    return {
        "mode": "interactive" if previous is None else "correction",
        "label_prompt": [] if prompt.class_label is None else [prompt.class_label],
        "automatic_branch": automatic is not None,
        "point_start": point_start,
        "output_labels": [
            {"value": value, "name": name}
            for value, name in (
                (0, "background"),
                (
                    prompt.output_label,
                    label_name(prompt.output_label, prompt.rules)
                    if prompt.class_label is not None
                    else "interactive object",
                ),
                (255, "uncovered"),
            )
        ],
        "points": [list(p) for p in prompt.points],
        "point_labels": list(prompt.point_labels),
        "effective_point_labels": transformed.arrays()[1][0].tolist(),
        "preprocessed_points": [list(p) for p in transformed.points],
        "preprocessed_affine": prepared.affine.tolist(),
        "preprocessed_shape": list(prepared.image.shape),
        "output_shape": list(restored.shape[1:]),
        "output_dtype": "float32",
        "algorithm": "mlx_vista3d_interactive",
        "parameters": {
            "roi_size": list(resolved_roi),
            "center_only": True,
            "padding_mode": "constant",
            "overlap_reduction": "sum",
            "threshold": 0,
            "uncovered_label": 255,
            "positive_components": prompt.class_label is None,
        },
        "patch_count": len(metrics["patch_seconds"]),
        "load_preprocess_seconds": round(load_seconds, 6),
        "inference_stitch_seconds": round(inference_seconds, 6),
        "restore_save_seconds": round(time.perf_counter() - tick, 6),
    }


def _segment(
    mx: MlxRuntime,
    weights_dir: Path,
    image_file: Path,
    destination: Path,
    plan: Prompt,
    modality: str | None = None,
    *,
    precision: Precision = "source-fp32",
    restoration: str = "scores",
    roi_size: tuple[int, int, int] = ROI_SIZE,
    ctmr_roi_size: tuple[int, int, int] = CTMR_ROI_SIZE,
    tensor_loader: TensorLoader = load_tensors,
    automatic_weights: dict[str, array] | None = None,
    automatic_cache: dict[tuple[int, ...], AutomaticModel] | None = None,
) -> Details:
    """Bundle automatic inference with bounded FP32 accumulation."""
    from mlx_segment_ct.bundle_transforms import load_volume, preprocess, save_label_map
    from mlx_segment_ct.mlx_network import CLASS_BLOCK_SIZE, FEATURES
    from mlx_segment_ct.restoration import ScoreRestorer
    from mlx_segment_ct.streaming import (
        rolling_logits,
        stream_scores,
        uses_metal_slab,
        window_starts,
    )

    tick = time.perf_counter()
    rules = plan.rules
    resolved_roi, intensity = bundle_settings(
        rules, roi_size=roi_size, ctmr_roi_size=ctmr_roi_size
    )
    label_ids = plan.label_ids or None
    class_ids = class_ids_for_prompt(label_ids, rules, modality)
    model_id: ModelId = (
        "mlx-segment-ctmr" if rules.checkpoint == "NV-Segment-CTMR" else "mlx-segment-ct"
    )
    try:
        model = _get_automatic_model(
            mx,
            weights_dir,
            model_id,
            rules.checkpoint,
            class_ids,
            precision=precision,
            tensor_loader=tensor_loader,
            automatic_weights=automatic_weights,
            automatic_cache=automatic_cache,
        )
    except RuntimeError as exc:
        raise ModelExecutionError(f"{_NETWORK_FAILURE}: {exc}") from exc
    volume, affine = load_volume(image_file)
    prepared = preprocess(volume, affine, intensity=intensity)
    del volume
    inputs = prepared.image[None]
    metrics: RollingMetricsBuilder = {}
    patch_count = 0
    load_seconds = time.perf_counter() - tick

    def predict(patch: array, coordinates: PatchCoordinates) -> Iterator[array]:
        """Build the class projections for one patch in class-ID order."""
        nonlocal patch_count
        patch_count += 1
        return model.logit_blocks(patch)

    restorer = (
        ScoreRestorer(prepared.restoration_grid(), class_ids) if restoration == "scores" else None
    )
    padded_h = max(inputs.shape[3], resolved_roi[1])
    padded_w = max(inputs.shape[4], resolved_roi[2])
    slab_bytes = len(class_ids) * resolved_roi[0] * padded_h * padded_w * 4
    use_metal_slab = uses_metal_slab(
        mx,
        slab_bytes,
        reduce_labels=restorer is None,
        has_finalized=restorer is not None,
    )
    score_strips = (
        restorer.row_strips(window_starts(inputs.shape[3], resolved_roi[1], 0.25), resolved_roi[1])
        if restorer is not None
        and not use_metal_slab
        and len(class_ids) > CLASS_BLOCK_SIZE
        and inputs.shape[3] > resolved_roi[1]
        and all(n >= r for n, r in zip(inputs.shape[2:], resolved_roi, strict=True))
        else []
    )
    finalized = (
        _restoring(restorer, inputs.shape[2:], resolved_roi)
        if restorer is not None and not score_strips
        else None
    )
    feature_bytes = FEATURES * prod(resolved_roi) * np.dtype(np.float32).itemsize
    window_buffers = 6 if len(class_ids) > CLASS_BLOCK_SIZE and not score_strips else 4
    slab_budget = slab_bytes if use_metal_slab else 0
    caller_limit = mx.get_memory_limit()
    budget = mx.get_active_memory() + window_buffers * feature_bytes + slab_budget
    tick = time.perf_counter()
    mx.set_memory_limit(min(caller_limit, budget))
    try:
        if restorer is None:
            labels = rolling_logits(inputs, predict, class_ids, resolved_roi, metrics=metrics)
        else:
            labels = stream_scores(
                inputs,
                predict,
                class_ids,
                resolved_roi,
                metrics=metrics,
                finalized=finalized,
                score_strips=score_strips,
            )
    except ValueError as exc:
        raise ModelExecutionError(str(exc)) from exc
    except RuntimeError as exc:
        raise ModelExecutionError(f"{_NETWORK_FAILURE}: {exc}") from exc
    finally:
        mx.set_memory_limit(caller_limit)
    inference_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    if restorer is None:
        if labels is None:
            raise ModelExecutionError("Rolling inference produced no label array")
        restored, restored_affine = prepared.invert(labels[0])
    else:
        restored, restored_affine = restorer.finish()
    # Streaming raises on missing coverage, so NaN is not expected here.
    np.copyto(restored, np.float32(255), where=np.isnan(restored))
    publish({destination: lambda path: save_label_map(path, restored, restored_affine)})
    values = set(class_ids) | {0}
    rolling = cast("RollingMetrics", metrics)
    details: Details = {
        "mode": "segment_all" if label_ids is None else "class_prompt",
        "label_names": list(plan.label_names),
        "label_prompt": list(plan.label_ids),
        "class_ids": list(class_ids),
        "output_labels": [
            {"name": label_name(value, rules), "value": value} for value in sorted(values)
        ],
        "output_shape": list(restored.shape[1:]),
        "output_dtype": "float32",
        "preprocessed_shape": list(inputs.shape),
        "algorithm": "mlx_rolling_fp32_axis0",
        "roi_size": list(resolved_roi),
        "overlap": 0.25,
        "blend_mode": "constant",
        "padding_mode": "replicate",
        "padded_shape": rolling["padded_shape"],
        "predicted_accumulator_bytes": rolling["predicted_accumulator_bytes"],
        "label_reduction_path": rolling["label_reduction_path"],
        "score_slab_bytes": rolling["score_slab_bytes"],
        "device_max_buffer_bytes": rolling["device_max_buffer_bytes"],
        "patch_count": patch_count,
        "load_preprocess_seconds": round(load_seconds, 6),
        "inference_stitch_seconds": round(inference_seconds, 6),
        "restore_save_seconds": round(time.perf_counter() - tick, 6),
    }
    if label_ids is None:
        details["modality"] = rules.default_modality if modality is None else modality
    return details


def _restoring(
    restorer: ScoreRestorer, size: tuple[int, ...], roi_size: Sequence[int]
) -> Callable[[int, HostArray, HostArray], None]:
    """Pass ``rolling_logits``' finalized score planes, unpadded, to the restorer."""
    from mlx_segment_ct.streaming import centered_padding

    (before, _), (top, _), (left, _) = centered_padding(size, roi_size)

    def finalized(plane: int, scores: HostArray, _count: HostArray) -> None:
        """Send an unpadded finalized score plane to the source-grid restorer."""
        if before <= plane < before + size[0]:
            restorer.add_plane(
                plane - before, scores[:, top : top + size[1], left : left + size[2]]
            )

    return finalized


def _load_point_weights(
    mx: MlxRuntime,
    directory: Path,
    *,
    include_automatic: bool = False,
    automatic_weights: dict[str, array] | None = None,
    tensor_loader: TensorLoader = load_tensors,
) -> dict[str, array]:
    """Admit one encoder and the requested decoders, reading each checkpoint once."""
    from mlx_segment_ct.mlx_network import required_shapes
    from mlx_segment_ct.mlx_point import additional_shapes, correction_shapes

    automatic_path = directory / AUTOMATIC_WEIGHTS
    extra_path = directory / CORRECTION_WEIGHTS
    automatic = (
        automatic_weights
        if automatic_weights is not None
        else tensor_loader(
            automatic_path,
            model_id="mlx-segment-ct",
            label="NV-Segment-CT",
            shapes=required_shapes(),
        )
    )
    extra = tensor_loader(
        extra_path,
        model_id="mlx-segment-ct",
        label="NV-Segment-CT",
        shapes=additional_shapes(),
    )
    weights = {
        name: extra[name] if name in extra else automatic[name] for name in correction_shapes()
    }
    if include_automatic:
        weights.update(automatic)
    del extra
    if automatic_weights is None:
        del automatic
    mx.eval(weights)
    return weights


def load_model_for(
    *,
    model: ModelId = "mlx-segment-ct",
    weights_path: str | os.PathLike[str] | None = None,
    precision: Precision = "source-fp32",
    interactive: bool = False,
    tensor_loader: TensorLoader = load_tensors,
) -> Vista3dModel:
    """Create a reusable :class:`Vista3dModel` session for cohort or interactive runs."""
    rules = label_rules(validate_checkpoint(model))
    del rules
    return Vista3dModel(
        model=model,
        weights_path=weights_path,
        precision=precision,
        interactive=interactive,
        tensor_loader=tensor_loader,
    )
