# VISTA-3D Python API (`mlx_segment_ct`)

`mlx-segment-ct` is the MLX package for VISTA-3D (NVIDIA NV-Segment-CT and
NV-Segment-CTMR). Install it as `mlx-segment-ct` and import it as `mlx_segment_ct`.

## Segment scans

Load VISTA-3D once and segment several CT scans:

```python
from mlx_segment_ct import load_model

with load_model(model="mlx-segment-ct", precision="source-fp32") as vista:
    for name in ["ct1", "ct2"]:
        result = vista.run(
            image_path=f"{name}.nii.gz", output_dir=f"out/{name}", classes="liver, spleen"
        )
        print(result["outputs"]["mask"])
```

### `run`

```python
run(
    *,
    model: ModelId = 'mlx-segment-ct',
    image_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    weights_path: str | os.PathLike[str] | None = None,
    segment_all: bool = False,
    classes: str | Sequence[str] | Sequence[int] | None = None,
    previous_logits_path: str | os.PathLike[str] | None = None,
    points: Sequence[Sequence[float]] | None = None,
    point_labels: Sequence[int] | None = None,
    point_start: int = 0,
    interactive: bool = False,
    overwrite: bool = False,
    modality: Modality | None = None,
    precision: Precision = 'source-fp32',
    restoration: Restoration = 'scores',
) -> RunResult
```

Segment a CT or MRI NIfTI with automatic classes or one object's point prompts.

`points` and `point_labels` select interactive inference; `interactive=True` explicitly requires that mode. Coordinates are source-grid voxel indices; codes are -1 (padding), 0/1 (exclude/include), or 2/3 (special exclude/include). `classes` takes canonical bundle names or numeric IDs. Without points, coarse kidney/lung/bone labels expand to their subclasses. Use `load_model` to keep weights loaded across multiple scans or point rounds.

`previous_logits_path` accepts a float32 .npy array of shape (1, 1, X, Y, Z) on the preprocessed grid, as returned by `interactive_logits`. Corrections use the bundle branches and upstream component fusion; `point_start` selects new clicks while earlier clicks remain context. Inputs are preserved.

`model` selects the bundle: `"mlx-segment-ct"` (default) is NV-Segment-CT (CT HU window, 128^3 windows, labels 0-254) and `"mlx-segment-ctmr"` is NV-Segment-CTMR (1st-99th percentile scaling, 192x192x128 windows, labels 0-345, prompts below 512). `modality` picks the NV-Segment-CTMR all-classes set (`"CT_BODY"`, `"MRI_BODY"` default, or `"MRI_BRAIN"`) and applies only without prompts.

`restoration` selects how labels return to the source grid: `"scores"` (default) interpolates scores trilinearly before deciding labels, while `"bundle"` decides on the 1.5 mm grid and restores labels with nearest interpolation. Meter and micron NIfTI spatial headers convert to millimeters automatically; unspecified units count as millimeters. Existing outputs require `overwrite=True`.

**Arguments**

- `model`: `"mlx-segment-ct"` (default) or `"mlx-segment-ctmr"`.
- `image_path`: Single-channel CT or MRI NIfTI `.nii` or `.nii.gz` volume.
- `output_dir`: Directory for `mask.nii.gz`; run details are returned.
- `weights_path`: Optional model folder; omitted downloads `MedMLX/vista3d-ct-mlx` or `MedMLX/vista3d-ctmr-mlx`.
- `segment_all`: Request the checkpoint's all-classes set; cannot be combined with class or point prompts.
- `classes`: Canonical anatomy names (a list or comma-separated string, case insensitive) or a list of numeric foreground IDs; at most one with points. Default: None.
- `previous_logits_path`: Optional float32 `.npy` raw logits, shape (1, 1, X, Y, Z) on the preprocessed grid; requires points.
- `points`: Clicks as (x, y, z) voxel indices on the source image grid; requires matching `point_labels`. Default: None.
- `point_labels`: One code per click: -1 padding, 0/1 exclude/include, or 2/3 special exclude/include. Default: None.
- `point_start`: Index of the first new click (default 0); earlier clicks remain context.
- `interactive`: Require point-prompt mode; point inputs also select it when false (the default).
- `overwrite`: Replace an existing output mask when true (default False).
- `modality`: All-classes set without prompts (`"CT_BODY"`, `"MRI_BODY"`, or `"MRI_BRAIN"`).
- `precision`: Use `"source-fp32"` (default), `"fast-fp32"` or `"fast-fp16"`.
- `restoration`: `"scores"` (default) or `"bundle"`.

### `load_model`

```python
load_model(
    *,
    model: ModelId = 'mlx-segment-ct',
    weights_path: str | os.PathLike[str] | None = None,
    precision: Precision = 'source-fp32',
    interactive: bool = False,
) -> Vista3dModel
```

Load VISTA-3D once to segment several scans or run interactive point rounds.

Close the returned `Vista3dModel`, or use it as a context manager, to release its cached weights and MLX buffers.

**Arguments**

- `model`: `"mlx-segment-ct"` (default) or `"mlx-segment-ctmr"`.
- `weights_path`: Optional model folder; omitted downloads the weights on first use.
- `precision`: `"source-fp32"` (default), `"fast-fp32"` or `"fast-fp16"`.
- `interactive`: Load the point-prompt weights now instead of at the first point run.

**Returns:** A loaded model whose `run` takes the same arguments as `run`, except `model`, `weights_path` and `precision`.

### `Vista3dModel.run`

```python
Vista3dModel.run(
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
    restoration: Restoration = 'scores',
) -> RunResult
```

Segment one scan, or correct a point result, with the loaded weights.

Takes the same arguments as `mlx_segment_ct.run`, except `model`, `weights_path` and `precision`, which `load_model` sets.

## Point prompts on arrays

Segment the liver from one click, then keep the logits for a later correction:

```python
from pathlib import Path

import mlx.core as mx
import numpy as np
from medmlx_core.weights import weights_dir
from mlx_segment_ct import (
    AutomaticModel, InteractivePrompt, PointModel, interactive_labels, interactive_logits,
    transform_points,
)
from mlx_segment_ct.bundle_transforms import load_volume, preprocess

folder = weights_dir("mlx-segment-ct")  # downloads the weights on first use
weights = {
    **mx.load(str(folder / "automatic.safetensors")),
    **mx.load(str(folder / "correction.safetensors")),
}
LIVER = 1
prepared = preprocess(*load_volume(Path("ct1.nii.gz")))
prompt = InteractivePrompt(points=((184, 215, 65),), point_labels=(1,), class_label=LIVER)
prompt = transform_points(prepared, prompt)

logits = interactive_logits(
    prepared.image[None], prompt, PointModel(weights, mx=mx),
    automatic_model=AutomaticModel(weights, [LIVER], mx=mx),
    mx=mx, roi_size=(128, 128, 128),
)
np.save("previous.npy", logits)  # float32 (1, 1, X, Y, Z), for previous_logits_path
labels = interactive_labels(logits, prompt)  # (1, X, Y, Z) on the preprocessed grid
mask, affine = prepared.invert(labels)  # (1, X, Y, Z) on the source grid
```

`PointModel` and `AutomaticModel` take float32 `(1, 1, X, Y, Z)` windows. Each side must
be divisible by 16, with more than one voxel at the deepest level.

### `load_volume`

```python
load_volume(path: Path) -> tuple[FloatArray, DoubleArray]
```

Read a 3D NIfTI volume as MONAI's `LoadImaged` and `EnsureChannelFirstd` do.

The file is NIfTI-1 or NIfTI-2, optionally with one trailing channel. Meter and micron spatial headers convert to millimeters automatically; unspecified units count as millimeters. Returns float32 `(1, X, Y, Z)` and float64 affine.

### `preprocess`

```python
preprocess(
    image: FloatArray,
    affine: DoubleArray,
    extra: dict[str, tuple[FloatArray, DoubleArray]] | None = None,
    *,
    intensity: Intensity = 'range',
) -> Preprocessed
```

Run the pinned preprocessing on the image and optional nearest-resampled keys.

`extra` maps keys to float32 (volume, affine) pairs on the image grid for nearest resampling, followed by the image's crop and RAS orientation. `intensity` selects NV-Segment-CT's fixed range (`"range"`) or NV-Segment-CTMR's percentiles.

`image` is float32 `(1, X, Y, Z)` as `load_volume` returns it, and `affine` its voxel-to-world matrix (NIfTI RAS, assumed millimeters). Voxel values must be finite. They are scaled to [0, 1] in the usual nondegenerate case (see `scale_intensity_percentiles` for the equal-percentile case). The result is on the RAS-oriented 1.5 mm foreground crop.

**Raises**

- `InvalidInputError`: image voxels are non-finite, no voxel is above zero after resampling, or an `extra` volume does not resample onto the image grid.
- `ValueError`: unknown `intensity`.

### `InteractivePrompt`

```python
InteractivePrompt(
    points: tuple[tuple[float, float, float], ...],
    point_labels: tuple[int, ...],
    class_label: int | None = None,
    rules: LabelRules = CT_RULES,
)
```

One object's clicks and optional global class, without a mask.

`points` are (x, y, z) voxel indices on whichever grid the caller holds: the source image before `transform_points` and the preprocessed grid after it. `point_labels` are -1 (padding), 0 (exclude), 1 (include), or 2/3 (special exclude/include); for special classes `arrays` maps 0/1 to 2/3. `class_label` is a global label ID, or None for a class-free object that is written as label 1.

### `transform_points`

```python
transform_points(prepared: Preprocessed, prompt: InteractivePrompt) -> InteractivePrompt
```

Move clicks from the source image grid to the preprocessed grid.

`prompt` holds (x, y, z) voxel indices on the original image grid; the returned prompt holds float voxel coordinates on `prepared.image`'s grid (after 1.5 mm resampling, foreground crop and RAS orientation). Raises `InvalidInputError` for a click outside that grid, which can happen when it lies in the cropped-away background.

### `interactive_logits`

```python
interactive_logits(
    image: HostArray,
    prompt: InteractivePrompt,
    point_model: PointPredictor[ArrayT],
    *,
    mx: ArrayBoundary[ArrayT],
    roi_size: Sequence[int],
    automatic_model: Callable[[ArrayT], ArrayT] | None = None,
    joint_model: JointPredictor[ArrayT] | None = None,
    metrics: Metrics | None = None,
    previous_logits: HostArray | None = None,
    point_start: int = 0,
) -> HostArray
```

Run point-prompted segmentation in windows centered on the clicks.

`prompt` coordinates are on the preprocessed image grid. With active clicks, class IDs through 132 require `automatic_model` even with previous logits; unlabeled objects and IDs above 132 use only the point branch for either checkpoint. All-padding class prompts retain the automatic branch, including IDs above 132. The bundle uses center_only=True. Its overlap/gaussian arguments do not affect the point inferer: overlapping patches are summed with a binary coverage map.

**Arguments**

- `image`: preprocessed image, float32 `(1, 1, X, Y, Z)`.
- `prompt`: clicks and optional class (see `InteractivePrompt`).
- `point_model`: the point branch, called per window.
- `mx`: array boundary used to move patches to the device.
- `roi_size`: three positive window sizes; the bundle uses 128^3, or 192x192x128 for NV-Segment-CTMR.
- `automatic_model`: required exactly when `prompt.uses_automatic`.
- `joint_model`: optional shared-encoder callback for windows using both branches.
- `metrics`: receives per-window seconds in `patch_seconds`.
- `previous_logits`: raw logits from an earlier call, same shape as `image`.
- `point_start`: index of the first new click; earlier clicks stay as context.

**Returns:** Host float32 logits `(1, 1, X, Y, Z)`; voxels no window covered keep `previous_logits`, or are NaN without it.

**Raises**

- `InvalidInputError`: malformed image, ROI, clicks, `point_start`, previous logits, or a missing/unexpected automatic model.

### `interactive_labels`

```python
interactive_labels(logits: HostArray, prompt: InteractivePrompt) -> HostArray
```

Turn point-prompt logits into a label volume on the preprocessed grid.

Returns float32 `(1, X, Y, Z)` labels on the preprocessed grid: 0 for background, 1 (no class) or `prompt.class_label` for the object, and NaN for voxels no window covered.

### `PointModel`

```python
PointModel(
    weights: dict[str, array],
    *,
    mx: MlxRuntime,
    precision: Precision = 'source-fp32',
)
```

One target's point branch; previous-mask combination belongs to the inferer.

The point decoder shares the encoder with the automatic model but uses its own `up_layers` weights. Output logits are for a single object.

### `AutomaticModel`

```python
AutomaticModel(
    weights: Mapping[str, array],
    class_ids: Sequence[int],
    *,
    mx: MlxRuntime,
    precision: Precision = 'source-fp32',
)
```

The pinned SegResNetDS2 auto branch and learned class head.

`class_ids` are global label IDs whose class embeddings are evaluated once at construction and define the output channel order.

## Automatic scores on arrays

`automatic_logits` returns the full score volume. `rolling_logits` returns labels and
keeps only part of the scores in memory.

### `automatic_logits`

```python
automatic_logits(
    inputs: ArrayValue,
    predictor: Callable[..., array],
    roi_size: Sequence[int] = (128, 128, 128),
    *,
    overlap: float = 0.25,
    mode: str = 'constant',
    roi_weight_map: ArrayValue | None = None,
    with_coord: bool = False,
    **kwargs: object,
) -> HostArray
```

Return automatic class logits for one volume by sliding-window inference.

Window batch size stays one: the NV models accept one image at a time. `predictor` accepts/returns MLX arrays; optional coordinates have MONAI's slice layout. Class order belongs to the supplied `AutomaticModel`.

`inputs` is a float32 `(1, 1, X, Y, Z)` volume. Images smaller than `roi_size` are replicate-padded, and the result is cropped back to the input size.

### `rolling_logits`

```python
rolling_logits(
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
) -> HostArray
```

Predict once per patch; return FP32 labels using an axis-0 score ring.

Only the MLX predictor runs on the device. Host scores occupy `classes * roi[0] * padded[1] * padded[2] * 4` bytes, independent of volume depth; one more finished prediction can wait for the host. Host accumulation and `finalized` run on one worker thread, in plane order, while the next patch is predicted; label reduction of each finished plane runs on a second thread beside `finalized`. `finalized` receives borrowed score/count plane views; copy them inside the callback if needed after they are recycled.

### `bounded_labels`

```python
bounded_labels(scores: ArrayValue, class_ids: Sequence[int]) -> HostArray
```

Reduce one FP32 score volume, returning bundle FP32 output labels.

`scores` is `(1, len(class_ids), X, Y, Z)` in class-ID order; the result is float32 `(1, 1, X, Y, Z)` global labels. Raises `ValueError` for a wrong shape or dtype, or non-finite scores.
