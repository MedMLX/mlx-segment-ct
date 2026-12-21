"""Consumed native MLX and host-orchestration contracts.

The native graph uses real MLX array/Dtype identities. The orchestration boundary
is generic because the existing CPU oracle tests inject NumPy arrays there.
These partial interfaces describe the MLX and medmlx-core versions pinned in uv.lock;
they do not replace either runtime or claim complete upstream API coverage.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from os import PathLike
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, Required, TypedDict

import numpy as np
from medmlx_core.outputs import RunResult as _RunResult
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mlx.core import array

type Checkpoint = Literal["NV-Segment-CT", "NV-Segment-CTMR"]
type ModelId = Literal["mlx-segment-ct", "mlx-segment-ctmr"]
type Modality = Literal["CT_BODY", "MRI_BODY", "MRI_BRAIN"]
type Precision = Literal["source-fp32", "fast-fp32", "fast-fp16"]
type Restoration = Literal["scores", "bundle"]

type NumericScalar = (
    np.bool_
    | np.int8
    | np.int16
    | np.int32
    | np.int64
    | np.uint8
    | np.uint16
    | np.uint32
    | np.uint64
    | np.float16
    | np.float32
    | np.float64
)
HostArray = NDArray[NumericScalar]
FloatArray = NDArray[np.float32]
DoubleArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
type ArrayValue = array | HostArray
type NumericInput = bool | int | float | ArrayValue | Sequence[NumericInput]
type PatchCoordinates = Sequence[Sequence[slice]]


class ArrayBoundary[ArrayT](Protocol):
    @property
    def array(self) -> Callable[..., ArrayT]:
        """Return the array constructor for the injected runtime."""
        ...

    def eval(self, *args: ArrayT | Sequence[ArrayT] | Mapping[str, ArrayT]) -> None:
        """Evaluate arrays and collections on the injected runtime."""
        ...

    def synchronize(self) -> None:
        """Wait for outstanding work on the injected runtime."""
        ...


class PointPredictor[ArrayT](Protocol):
    def __call__(self, image: ArrayT, positions: ArrayT, codes: ArrayT, target: int) -> ArrayT:
        """Run point-conditioned prediction for an image and target class."""
        ...


class JointPredictor[ArrayT](Protocol):
    def __call__(
        self, image: ArrayT, positions: ArrayT, codes: ArrayT, target: int
    ) -> tuple[ArrayT, ArrayT]:
        """Return automatic and point logits from one shared image encoder."""
        ...


class CoordinatePredictor[ArrayT](Protocol):
    def __call__(
        self, image: ArrayT, coordinates: PatchCoordinates, /
    ) -> ArrayT | Iterator[ArrayT]:
        """Predict one window as a score tensor or successive class blocks."""
        ...


class Metrics(TypedDict):
    patch_seconds: list[float]
    padded_shape: NotRequired[list[int]]
    padding: NotRequired[list[int]]
    streaming_axis: NotRequired[int]
    ring_depth: NotRequired[int]
    predicted_accumulator_bytes: NotRequired[int]
    count_buffer_bytes: NotRequired[int]
    label_buffer_bytes: NotRequired[int]
    accumulator_dtype: NotRequired[str]
    label_reduction_path: NotRequired[str]
    score_slab_bytes: NotRequired[int]
    device_max_buffer_bytes: NotRequired[int | None]


class OutputLabel(TypedDict):
    value: int
    name: str | None


class InteractiveParameters(TypedDict):
    roi_size: list[int]
    center_only: bool
    padding_mode: str
    overlap_reduction: str
    threshold: int
    uncovered_label: int
    positive_components: bool


class Details(TypedDict, total=False):
    weights_revision: str | None
    mode: Required[str]
    label_prompt: list[int]
    label_names: list[str]
    automatic_branch: bool
    point_start: int
    output_labels: Required[list[OutputLabel]]
    points: list[list[float]]
    point_labels: list[int]
    effective_point_labels: list[int]
    preprocessed_points: list[list[float]]
    preprocessed_affine: list[list[float]]
    preprocessed_shape: Required[list[int]]
    output_shape: Required[list[int]]
    output_dtype: Required[str]
    algorithm: Required[str]
    parameters: InteractiveParameters
    patch_count: Required[int]
    load_preprocess_seconds: Required[float]
    inference_stitch_seconds: Required[float]
    restore_save_seconds: Required[float]
    class_ids: list[int]
    roi_size: list[int]
    overlap: float
    blend_mode: str
    padding_mode: str
    padded_shape: list[int]
    predicted_accumulator_bytes: int
    label_reduction_path: str
    score_slab_bytes: int
    device_max_buffer_bytes: int | None
    modality: str
    checkpoint: str
    restoration: str
    backend: str
    mlx_version: str
    mlx_default_device: str
    precision: str
    source_revision: str
    mlx_peak_memory_bytes: int | None
    elapsed_seconds: float


class PublishedDetails(TypedDict, total=False):
    weights_revision: str | None
    mode: Required[str]
    label_prompt: list[int]
    label_names: list[str]
    automatic_branch: bool
    point_start: int
    output_labels: Required[list[OutputLabel]]
    points: list[list[float]]
    point_labels: list[int]
    effective_point_labels: list[int]
    preprocessed_points: list[list[float]]
    preprocessed_affine: list[list[float]]
    preprocessed_shape: Required[list[int]]
    output_shape: Required[list[int]]
    output_dtype: Required[str]
    algorithm: Required[str]
    parameters: InteractiveParameters
    patch_count: Required[int]
    load_preprocess_seconds: Required[float]
    inference_stitch_seconds: Required[float]
    restore_save_seconds: Required[float]
    class_ids: list[int]
    roi_size: list[int]
    overlap: float
    blend_mode: str
    padding_mode: str
    padded_shape: list[int]
    modality: str
    checkpoint: Required[str]
    restoration: Required[str]
    backend: Required[str]
    mlx_version: Required[str]
    mlx_default_device: Required[str]
    precision: Required[str]
    source_revision: Required[str]
    mlx_peak_memory_bytes: Required[int | None]
    elapsed_seconds: Required[float]


class Outputs(TypedDict):
    mask: str


type RunResult = _RunResult[PublishedDetails, Outputs]


class RunArguments(TypedDict, total=False):
    model: ModelId
    image_path: str | PathLike[str]
    weights_path: str | PathLike[str]
    output_dir: str | PathLike[str]
    segment_all: bool
    classes: str | Sequence[str] | Sequence[int] | None
    previous_logits_path: str | PathLike[str] | None
    points: Sequence[Sequence[float]] | None
    point_labels: Sequence[int] | None
    point_start: int
    interactive: bool
    overwrite: bool
    modality: Modality | None
    precision: Precision
    restoration: Restoration


class RollingMetrics(TypedDict):
    patch_seconds: list[float]
    padded_shape: list[int]
    padding: list[int]
    streaming_axis: int
    ring_depth: int
    predicted_accumulator_bytes: int
    count_buffer_bytes: int
    label_buffer_bytes: int
    accumulator_dtype: str
    label_reduction_path: str
    score_slab_bytes: int
    device_max_buffer_bytes: int | None


class SlidingWindowCall(Protocol):
    def __call__(
        self,
        inputs: ArrayValue,
        roi_size: Sequence[int],
        sw_batch_size: int,
        predictor: Callable[..., array],
        *,
        overlap: float,
        mode: str,
        padding_mode: str,
        roi_weight_map: ArrayValue | None,
        with_coord: bool,
        **kwargs: object,
    ) -> HostArray:
        """Run overlapping window inference and return combined host scores."""
        ...


class SlidingWindowNamespace(Protocol):
    @property
    def sliding_window_inference(self) -> SlidingWindowCall:
        """Return the sliding-window inference callable."""
        ...


class RollingMetricsBuilder(TypedDict):
    patch_seconds: NotRequired[list[float]]
    padded_shape: NotRequired[list[int]]
    padding: NotRequired[list[int]]
    streaming_axis: NotRequired[int]
    ring_depth: NotRequired[int]
    predicted_accumulator_bytes: NotRequired[int]
    count_buffer_bytes: NotRequired[int]
    label_buffer_bytes: NotRequired[int]
    accumulator_dtype: NotRequired[str]
    label_reduction_path: NotRequired[str]
    score_slab_bytes: NotRequired[int]
    device_max_buffer_bytes: NotRequired[int | None]
