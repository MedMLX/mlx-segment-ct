"""Request parsing and validation for NV-Segment-CT and NV-Segment-CTMR."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, cast, overload

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import input_file, output_targets
from medmlx_core.precision_tiers import parse_precision
from medmlx_core.volumes import inspect_volume

from mlx_segment_ct._types import (
    Checkpoint,
    HostArray,
    Modality,
    ModelId,
    Precision,
    Restoration,
)
from mlx_segment_ct.labels import (
    CT_RULES,
    InteractivePrompt,
    LabelRules,
    Prompt,
    label_rules,
    resolve_label_name,
    split_label_names,
)

if TYPE_CHECKING:
    from mlx_segment_ct.bundle_transforms import Intensity

MASK_FILENAME = "mask.nii.gz"
# Each MedMLX model ID selects one bundle configuration of the shared graph.
CHECKPOINTS: dict[str, Checkpoint] = {
    "mlx-segment-ct": "NV-Segment-CT",
    "mlx-segment-ctmr": "NV-Segment-CTMR",
}
RESTORATIONS: tuple[Restoration, ...] = ("scores", "bundle")
PRECISIONS: tuple[Precision, ...] = ("source-fp32", "fast-fp32", "fast-fp16")
AUTOMATIC_WEIGHTS = "automatic.safetensors"
CORRECTION_WEIGHTS = "correction.safetensors"
SOURCE_REVISION = "f9f5f51b589e5dc9c23c453cf5138398e4084056"
ROI_SIZE = (128, 128, 128)
CTMR_ROI_SIZE = (192, 192, 128)


@dataclass(frozen=True, slots=True)
class ValidatedRequest:
    """Validated inputs and output destination for one VISTA-3D run."""

    model: ModelId
    image_file: Path
    previous_file: Path | None
    destination: Path
    plan: Prompt | InteractivePrompt
    precision: Precision
    restoration: Restoration


def validate_checkpoint(model: object) -> Checkpoint:
    """Return the bundle checkpoint name for a model ID or raise InvalidInputError."""
    checkpoint = CHECKPOINTS.get(model) if isinstance(model, str) else None
    if checkpoint is None:
        raise InvalidInputError(f"model must be one of {', '.join(CHECKPOINTS)}")
    return checkpoint


def validate_restoration(restoration: object) -> Restoration:
    """Validate and return a VISTA-3D restoration mode."""
    if not isinstance(restoration, str) or restoration not in RESTORATIONS:
        raise InvalidInputError(
            f"NV-Segment-CT restoration must be one of {', '.join(RESTORATIONS)}"
        )
    return restoration


def validate_arguments(
    *,
    model: ModelId,
    segment_all: bool,
    classes: str | Sequence[str] | Sequence[int] | None,
    previous_logits_path: str | os.PathLike[str] | None,
    points: Sequence[Sequence[float]] | None,
    point_labels: Sequence[int] | None,
    point_start: int,
    interactive: bool,
    modality: Modality | None,
    precision: Precision,
    restoration: Restoration,
    **_: object,
) -> tuple[Prompt | InteractivePrompt, Precision, Restoration]:
    """Check class and point prompts independently of paths and model loading."""
    for name, value in (
        ("segment_all", segment_all),
        ("interactive", interactive),
    ):
        if not isinstance(cast("object", value), bool):
            raise InvalidInputError(f"NV-Segment-CT {name} must be true or false")
    checkpoint = validate_checkpoint(model)
    prompt, label_prompt = _classes(classes)
    validated_restoration = validate_restoration(restoration)
    validated_precision: Precision = parse_precision(precision, PRECISIONS)
    rules = label_rules(checkpoint)
    if modality is not None and not isinstance(cast("object", modality), str):
        raise InvalidInputError("NV-Segment-CT modality must be a string")
    point_mode = interactive or points is not None or point_labels is not None
    if point_mode:
        if segment_all:
            raise InvalidInputError("Point prompts cannot be combined with segment_all")
        plan: Prompt | InteractivePrompt = resolve_interactive_request(
            prompt, label_prompt, points, point_labels, rules
        )
        if type(point_start) is not int or not 0 <= point_start < len(plan.points):
            raise InvalidInputError("point_start must identify at least one new click")
    else:
        if previous_logits_path is not None or point_start != 0:
            raise InvalidInputError("previous logits and point_start require point prompts")
        plan = resolve_request(
            segment_all=segment_all, prompt=prompt, label_prompt=label_prompt, rules=rules
        )
    if modality is not None:
        if not isinstance(plan, Prompt) or not plan.segment_all:
            raise InvalidInputError(
                "NV-Segment-CT modality selects the all-classes set; it cannot be combined "
                "with label or point prompts"
            )
        rules.everything_labels(modality)
    return plan, validated_precision, validated_restoration


def validate_run_inputs(
    *,
    model: ModelId,
    image_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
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
) -> ValidatedRequest:
    """Validate every runner argument before touching MLX or checkpoint weights."""
    plan, validated_precision, validated_restoration = validate_arguments(
        model=model, segment_all=segment_all, classes=classes,
        previous_logits_path=previous_logits_path, points=points, point_labels=point_labels,
        point_start=point_start, interactive=interactive, modality=modality, precision=precision,
        restoration=restoration,
    )
    image_file = _nifti_file(image_path, "image_path")
    volume = inspect_volume(image_file, allow_singleton_channel=True)
    if isinstance(plan, InteractivePrompt):
        clicks, _ = plan.arrays()
        if ((clicks < 0) | (clicks >= np.asarray(volume.shape))).any():
            raise InvalidInputError("Interactive click is outside the original CT voxel grid")
    previous_file = None
    if previous_logits_path is not None:
        previous_file = Path(previous_logits_path).expanduser().absolute()
        if not previous_file.is_file() or previous_file.suffix != ".npy":
            raise InvalidInputError("previous_logits_path must be an existing float32 .npy file")
    sources = [path for path in (image_file, previous_file) if path is not None]
    destination = output_targets(
        output_dir, {"mask": MASK_FILENAME}, overwrite=overwrite, inputs=sources
    )["mask"]
    return ValidatedRequest(
        model=model,
        image_file=image_file,
        previous_file=previous_file,
        destination=destination,
        plan=plan,
        precision=validated_precision,
        restoration=validated_restoration,
    )


def bundle_settings(
    rules: LabelRules,
    *,
    roi_size: tuple[int, int, int] = ROI_SIZE,
    ctmr_roi_size: tuple[int, int, int] = CTMR_ROI_SIZE,
) -> tuple[tuple[int, int, int], Intensity]:
    """Window size and intensity scaling of the checkpoint's own inference.json.

    NV-Segment-CT uses 128^3 windows with the fixed HU range; NV-Segment-CTMR uses
    192x192x128 windows with 1st-99th percentile scaling.
    """
    if rules.checkpoint == "NV-Segment-CTMR":
        return ctmr_roi_size, "percentiles"
    return roi_size, "range"


def previous_logits(path: Path, image_shape: tuple[int, ...]) -> HostArray:
    """Load raw previous logits from a float32 ``.npy`` of shape ``(1, *image_shape)``.

    ``image_shape`` is the preprocessed image shape ``(1, X, Y, Z)``. NaN (uncovered)
    is allowed; infinity is rejected with ``InvalidInputError``.
    """
    try:
        previous = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise InvalidInputError(f"Cannot read previous logits: {path}") from exc
    if (
        not isinstance(previous, np.ndarray)
        or cast("HostArray", previous).dtype != np.float32
        or cast("HostArray", previous).shape != (1, *image_shape)
    ):
        raise InvalidInputError(
            "Previous logits must be FP32 (1, 1, X, Y, Z) on the preprocessed grid"
        )
    previous = cast("HostArray", previous)
    if np.isinf(previous).any():
        raise InvalidInputError("Previous logits cannot contain infinity")
    return previous


def resolve_interactive_request(
    prompt: object,
    label_prompt: object,
    points: object,
    point_labels: object,
    rules: LabelRules = CT_RULES,
) -> InteractivePrompt:
    """Validate raw ``run`` arguments into an ``InteractivePrompt`` on the source grid.

    Raises ``InvalidInputError`` for names and numeric IDs given together, more than
    one class, or malformed or non-finite points and codes.
    """
    ids = _sequence(label_prompt, "label_prompt")
    if prompt is not None:
        if ids:
            raise InvalidInputError("Pass NV-Segment-CT label names or numeric label ids, not both")
        ids = tuple(
            resolve_label_name(name, rules) for name in split_label_names(_prompt_labels(prompt))
        )
    if len(ids) > 1:
        raise InvalidInputError("Interactive segmentation accepts at most one class label")
    try:
        parsed_points = tuple(_parse_point(point) for point in _sequence(points, "points"))
    except OverflowError as exc:
        raise InvalidInputError("Interactive point coordinates must be finite numbers") from exc
    return InteractivePrompt(
        parsed_points,
        cast("tuple[int, ...]", _sequence(point_labels, "point_labels")),
        cast("int", ids[0]) if ids else None,
        rules,
    )


def resolve_request(
    *,
    segment_all: bool,
    prompt: object,
    label_prompt: object,
    rules: LabelRules = CT_RULES,
) -> Prompt:
    """Validate raw ``run`` arguments for automatic segmentation into a ``Prompt``.

    Without names or IDs the request is the checkpoint's all-classes set. Raises
    ``InvalidInputError`` when names and IDs are both given or either is invalid.
    """
    names = _prompt_labels(prompt) if prompt is not None else ()
    label_values = _sequence(label_prompt, "label_prompt")
    if names and label_values:
        raise InvalidInputError("Pass NV-Segment-CT label names or numeric label ids, not both")
    if segment_all and (names or label_values):
        raise InvalidInputError("segment_all cannot be combined with label prompts")
    if not (names or label_values):
        return Prompt(segment_all=True, label_names=("all_supported_classes",), rules=rules)
    label_names = split_label_names(names)
    label_ids = (
        tuple(_parse_label_id(v) for v in label_values)
        if label_values
        else tuple(resolve_label_name(name, rules) for name in label_names)
    )
    return Prompt(label_ids=label_ids, label_names=label_names, rules=rules)


def _classes(classes: object) -> tuple[object, object]:
    """Split ``classes`` into the bundle's name prompt and numeric label prompt."""
    if classes is None or isinstance(classes, str):
        return classes, None
    if isinstance(classes, Sequence):
        items = cast("Sequence[object]", classes)
        if not items:
            raise InvalidInputError("classes must name at least one label")
        if all(isinstance(item, str) for item in items):
            return items, None
        # Booleans pass here and are refused by _parse_label_id with the ID error.
        if all(isinstance(item, Integral) for item in items):
            return None, items
    raise InvalidInputError("classes must be anatomy names or numeric label IDs, not both")


def _prompt_labels(prompt: object) -> tuple[str, ...]:
    """Parse one string or a sequence of canonical anatomy names."""
    if isinstance(prompt, str):
        labels = (prompt.strip(),) if prompt.strip() else ()
    else:
        labels = tuple(
            str(value).strip() for value in _sequence(prompt, "prompt") if str(value).strip()
        )
    if not labels:
        raise InvalidInputError("At least one prompt/label is required")
    return labels


@overload
def _sequence[ValueT](value: Sequence[ValueT] | None, name: str) -> tuple[ValueT, ...]:
    """Preserve element types when converting an optional sequence."""
    ...


@overload
def _sequence(value: object, name: str) -> tuple[object, ...]:
    """Validate and convert an untyped list-like input."""
    ...


def _sequence(value: object, name: str) -> tuple[object, ...]:
    """Convert a list-like input to a tuple, or reject unsupported values."""
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Sequence | np.ndarray):
        raise InvalidInputError(f"NV-Segment-CT {name} must be a list")
    return tuple(cast("Sequence[object]", value))


def _parse_point(point: object) -> tuple[float, float, float]:
    """Parse one numeric three-coordinate click or raise an input error."""
    if (
        isinstance(point, str)
        or not isinstance(point, Sequence | np.ndarray)
        or len(cast("Sequence[object]", point)) != 3
    ):
        raise InvalidInputError(
            f"NV-Segment-CT points must have three coordinates (x, y, z): {point!r}"
        )
    try:
        return (
            float(cast("float", point[0])),
            float(cast("float", point[1])),
            float(cast("float", point[2])),
        )
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(
            f"NV-Segment-CT point coordinates must be numeric: {point!r}"
        ) from exc


def _parse_label_id(value: object) -> int:
    """Require an integer label prompt and return its value."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise InvalidInputError(f"NV-Segment-CT label prompts must be integers: {value!r}")
    return int(value)


def _nifti_file(value: str | os.PathLike[str], name: str) -> Path:
    """Make a NIfTI input path absolute, expanding ``~`` but keeping links, and validate it."""
    path = input_file(name, value).absolute()
    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError(f"NV-Segment-CT {name} must be a NIfTI .nii or .nii.gz: {path}")
    return path
