"""MedMLX declarations, one-shot runner, and reusable model loaders for VISTA-3D.

Importing this module does not import MLX or NiBabel. Native automatic and
interactive inference use MONAI 1.6.0 as their reference. The MedMLX model ID
selects the NV-Segment-CT or NV-Segment-CTMR bundle configuration for the shared
vista3d132 graph.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence

from medmlx_core.declarations import EstimateImage, ModelDeclaration, physical_extent_mm
from medmlx_core.weights import load_tensors

from mlx_segment_ct._runner import Vista3dModel, load_model_for, run_once
from mlx_segment_ct._types import (
    Modality,
    ModelId,
    Precision,
    Restoration,
    RunResult,
)
from mlx_segment_ct._validation import (
    AUTOMATIC_WEIGHTS,
    CHECKPOINTS,
    CORRECTION_WEIGHTS,
    CTMR_ROI_SIZE,
    MASK_FILENAME,
    PRECISIONS,
    RESTORATIONS,
    ROI_SIZE,
    SOURCE_REVISION,
    bundle_settings,
    previous_logits,
    resolve_interactive_request,
    resolve_request,
)
from mlx_segment_ct.labels import CTMR_LABELS, LABELS

MODEL: ModelDeclaration = {
    "id": "mlx-segment-ct",
    "label": "NV-Segment-CT",
    "task": "segmentation",
    "input_requirements": [{"images": {"image_path": {"modality": "CT", "units": "HU"}}}],
    "run": "mlx_segment_ct.medmlx:run",
    "validate_arguments": "mlx_segment_ct._validation:validate_arguments",
    "estimate_peak_bytes": "mlx_segment_ct.medmlx:estimate_peak_bytes",
    "cohort": "mlx_segment_ct.medmlx:load_model",
    # Measured MLX peak for all classes of a 768x768x101 abdominal CT; larger inputs need more.
    "peak_memory_gb": 3.6,
    "summary": (
        "NVIDIA NV-Segment-CT (VISTA-3D) CT segmentation: all supported classes, "
        "class prompts by name or ID, interactive points, or correction of previous logits."
    ),
    "labels": {str(value): name for value, name in LABELS},
    "example_arguments": {
        "image_path": "ct.nii.gz",
        "output_dir": "segment_ct_out",
    },
}

CTMR_MODEL: ModelDeclaration = {
    "id": "mlx-segment-ctmr",
    "label": "NV-Segment-CTMR",
    "task": "segmentation",
    "input_requirements": [
        {
            "images": {"image_path": {"modality": "CT", "units": "HU"}},
            "arguments": {"modality": "CT_BODY"},
        },
        {
            "images": {"image_path": {"modality": "MRI"}},
            "arguments": {"modality": "MRI_BODY"},
        },
        {
            "images": {"image_path": {"modality": "MRI"}},
            "arguments": {"modality": "MRI_BRAIN"},
        },
    ],
    "run": "mlx_segment_ct.medmlx:run",
    "validate_arguments": "mlx_segment_ct._validation:validate_arguments",
    "estimate_peak_bytes": "mlx_segment_ct.medmlx:estimate_peak_bytes",
    "cohort": "mlx_segment_ct.medmlx:load_model",
    # Measured MLX peak for all classes of a 576x468x72 abdominal MRI; larger inputs need more.
    "peak_memory_gb": 5.2,
    "summary": (
        "NVIDIA NV-Segment-CTMR CT/MRI segmentation. Without prompts, set modality to "
        "CT_BODY, MRI_BODY (default) or MRI_BRAIN. NVIDIA does not support point correction."
    ),
    "labels": {str(value): name for value, name in CTMR_LABELS},
    "example_arguments": {
        "image_path": "mri.nii.gz",
        "output_dir": "segment_ctmr_out",
    },
}

__all__ = [
    "AUTOMATIC_WEIGHTS",
    "CHECKPOINTS",
    "CORRECTION_WEIGHTS",
    "CTMR_MODEL",
    "CTMR_ROI_SIZE",
    "MASK_FILENAME",
    "MODEL",
    "PRECISIONS",
    "RESTORATIONS",
    "ROI_SIZE",
    "SOURCE_REVISION",
    "Vista3dModel",
    "bundle_settings",
    "load_model",
    "load_tensors",
    "previous_logits",
    "resolve_interactive_request",
    "resolve_request",
    "run",
]


def load_model(
    *,
    model: ModelId = "mlx-segment-ct",
    weights_path: str | os.PathLike[str] | None = None,
    precision: Precision = "source-fp32",
    interactive: bool = False,
) -> Vista3dModel:
    """Load VISTA-3D once to segment several scans or run interactive point rounds.

    Close the returned :class:`Vista3dModel`, or use it as a context manager,
    to release its cached weights and MLX buffers.

    Args:
        model: ``"mlx-segment-ct"`` (default) or ``"mlx-segment-ctmr"``.
        weights_path: Optional model folder; omitted downloads the weights on first use.
        precision: ``"source-fp32"`` (default), ``"fast-fp32"`` or ``"fast-fp16"``.
        interactive: Load the point-prompt weights now instead of at the first point run.

    Returns:
        A loaded model whose ``run`` takes the same arguments as :func:`run`, except
        ``model``, ``weights_path`` and ``precision``.
    """
    return load_model_for(
        model=model,
        weights_path=weights_path,
        precision=precision,
        interactive=interactive,
        tensor_loader=load_tensors,
    )


def estimate_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Allow for VISTA's 1.5 mm working grid and restored full-size outputs."""
    if len(images) != 1 or arguments.get("weights_path") is not None:
        return None
    shape = images[0]["shape"]
    extent = physical_extent_mm(images[0])
    if extent is None:
        return None
    if arguments.get("previous_logits_path") or arguments.get("points"):
        return None
    # Use the all-class peak as a conservative tile budget for prompts too.
    baseline = 5_200_000_000 if arguments.get("model") == "mlx-segment-ctmr" else 3_600_000_000
    voxels = math.prod(math.ceil(n / 1.5) for n in extent)
    return baseline + 4 * math.prod(shape) + 8 * voxels


def run(
    *,
    model: ModelId = "mlx-segment-ct",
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
    precision: Precision = "source-fp32",
    restoration: Restoration = "scores",
) -> RunResult:
    """Segment a CT or MRI NIfTI with automatic classes or one object's point prompts.

    ``points`` and ``point_labels`` select interactive inference; ``interactive=True``
    explicitly requires that mode. Coordinates are source-grid voxel indices; codes
    are -1 (padding), 0/1 (exclude/include), or 2/3 (special exclude/include).
    ``classes`` takes canonical bundle names or numeric IDs.
    Without points, coarse kidney/lung/bone labels expand to their subclasses. Use
    :func:`load_model` to keep weights loaded across multiple scans or point rounds.

    ``previous_logits_path`` accepts a float32 .npy array of shape (1, 1, X, Y, Z)
    on the preprocessed grid, as returned by ``interactive_logits``. Corrections use
    the bundle branches and upstream component fusion; ``point_start`` selects new
    clicks while earlier clicks remain context. Inputs are preserved.

    ``model`` selects the bundle: ``"mlx-segment-ct"`` (default) is NV-Segment-CT
    (CT HU window, 128^3 windows, labels 0-254) and ``"mlx-segment-ctmr"`` is
    NV-Segment-CTMR (1st-99th percentile scaling, 192x192x128 windows, labels 0-345,
    prompts below 512). ``modality`` picks the NV-Segment-CTMR all-classes set
    (``"CT_BODY"``, ``"MRI_BODY"`` default, or ``"MRI_BRAIN"``) and applies only
    without prompts.

    ``restoration`` selects how labels return to the source grid: ``"scores"`` (default)
    interpolates scores trilinearly before deciding labels, while ``"bundle"`` decides
    on the 1.5 mm grid and restores labels with nearest interpolation. Meter and
    micron NIfTI spatial headers convert to millimeters automatically; unspecified
    units count as millimeters. Existing outputs require ``overwrite=True``.

    Args:
        model: ``"mlx-segment-ct"`` (default) or ``"mlx-segment-ctmr"``.
        image_path: Single-channel CT or MRI NIfTI ``.nii`` or ``.nii.gz`` volume.
        output_dir: Directory for ``mask.nii.gz``; run details are returned.
        weights_path: Optional model folder; omitted downloads ``MedMLX/vista3d-ct-mlx``
            or ``MedMLX/vista3d-ctmr-mlx``.
        segment_all: Request the checkpoint's all-classes set; cannot be combined
            with class or point prompts.
        classes: Canonical anatomy names (a list or comma-separated string, case
            insensitive) or a list of numeric foreground IDs; at most one with points.
            Default: None.
        previous_logits_path: Optional float32 ``.npy`` raw logits, shape (1, 1, X, Y, Z)
            on the preprocessed grid; requires points.
        points: Clicks as (x, y, z) voxel indices on the source image grid; requires
            matching ``point_labels``. Default: None.
        point_labels: One code per click: -1 padding, 0/1 exclude/include, or 2/3 special
            exclude/include. Default: None.
        point_start: Index of the first new click (default 0); earlier clicks remain
            context.
        interactive: Require point-prompt mode; point inputs also select it when false
            (the default).
        overwrite: Replace an existing output mask when true (default False).
        modality: All-classes set without prompts (``"CT_BODY"``, ``"MRI_BODY"``,
            or ``"MRI_BRAIN"``).
        precision: Use ``"source-fp32"`` (default), ``"fast-fp32"`` or ``"fast-fp16"``.
        restoration: ``"scores"`` (default) or ``"bundle"``.
    """
    return run_once(
        model=model,
        image_path=image_path,
        output_dir=output_dir,
        weights_path=weights_path,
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
        roi_size=ROI_SIZE,
        ctmr_roi_size=CTMR_ROI_SIZE,
        tensor_loader=load_tensors,
    )
