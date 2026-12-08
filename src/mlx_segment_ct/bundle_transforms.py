# Copyright (c) MONAI Consortium
# Portions derived from MONAI, licensed under Apache-2.0; see THIRD_PARTY_NOTICES.md.
"""NumPy port of the pinned NVIDIA VISTA3D bundle transforms.

NV-Segment-CTMR f9f5f51 configs/inference.json uses MONAI 1.6.0:

* ``LoadImaged`` (NibabelReader, float32) and ``EnsureChannelFirstd``;
* ``Spacingd`` to 1.5 mm, bilinear (``nearest`` for a correction mask), border
  padding, ``align_corners=False``, float64 resampling;
* ``CropForegroundd`` on voxels above zero, margin 10, ``allow_smaller=True``;
* ``ScaleIntensityRanged`` from [-963.82, 1053.68] to [0, 1] with clipping, or for
  NV-Segment-CTMR ``ScaleIntensityRangePercentilesd`` from the 1st/99th percentiles to
  [0, 1] with clipping;
* ``Orientationd`` to RAS and ``CastToTyped`` float32;
* ``Invertd`` with nearest interpolation, then ``SaveImaged`` (float32 NIfTI).

``preprocess`` runs ``Spacingd``, the foreground box, the fixed intensity range and
``Orientationd`` through ``medmlx_core.transforms``; ``invert`` reorients through it.
The shared affine plan supplies the same border-clipped voxel coordinates to
nearest label inversion on Metal and to coverage-aware score restoration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Literal, cast

import nibabel as nib
import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.geometry import linspace_from_neg_one
from medmlx_core.metal_resample import sample_volume
from medmlx_core.transforms import (
    ResamplePlan,
    axis_codes,
    foreground_box,
    orient,
    resample_plan,
    scale_intensity_range,
    spacing,
)
from medmlx_core.volumes import save_nifti
from nibabel import orientations
from nibabel.filebasedimages import ImageFileError
from nibabel.spatialimages import HeaderDataError

from mlx_segment_ct._types import (
    DoubleArray,
    FloatArray,
    HostArray,
    IntArray,
    NiftiHeader,
    NiftiImage,
    NiftiRuntime,
    OrientationRuntime,
)

nifti_api = cast("NiftiRuntime", nib)
orientation_api = cast("OrientationRuntime", orientations)

AFFINE_TOL = 1e-3
RESAMPLE_SPACING = (1.5, 1.5, 1.5)
INTENSITY_RANGE = (-963.8247715525971, 1053.678477684517)
INTENSITY_PERCENTILES = (1, 99)
# MONAI ``percentile`` uses np.percentile above this many voxels (pytorch#64947),
# torch.quantile otherwise.
NUMPY_PERCENTILE_VOXELS = 1_000_000
type Intensity = Literal["range", "percentiles"]
CROP_MARGIN = 10


@dataclass(frozen=True, slots=True)
class _Resampled:
    """One ``SpatialResample`` call: its source affine and spatial shape."""

    source_affine: DoubleArray
    source_shape: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class _Cropped:
    """One ``CropForeground`` call: the box in the resampled grid and that grid's shape."""

    start: tuple[int, int, int]
    end: tuple[int, int, int]
    source_shape: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Preprocessed:
    """A preprocessed volume with the trace that ``Invertd`` replays."""

    image: HostArray  # (1, X, Y, Z) float32 in the preprocessed grid
    affine: DoubleArray  # float64 4x4 after Orientationd
    original_affine: DoubleArray  # float64 4x4 as loaded
    resampled: _Resampled
    cropped: _Cropped
    oriented_from: DoubleArray  # the affine Orientationd received
    extra: dict[str, HostArray]  # further keys (correction mask), same grid

    def invert(self, volume: HostArray) -> tuple[HostArray, DoubleArray]:
        """``Invertd(nearest_interp=True)``: restore a (C, X, Y, Z) field to the source grid.

        Returns the float32 field and the affine MONAI records for it.
        """
        data, affine = orient(volume, self.affine, axis_codes(self.oriented_from))
        # CropForeground.inverse: the zero padding is undone by a full-extent crop
        # (identity translation), then Crop.inverse pads back what was cropped.
        start, end, shape = self.cropped.start, self.cropped.end, self.cropped.source_shape
        pads = [(begin, size - stop) for begin, stop, size in zip(start, end, shape, strict=True)]
        if any(value for pair in pads for value in pair):
            data = np.pad(data, [(0, 0), *pads])
            affine = affine @ _translate([-begin for begin, _ in pads])
        plan = resample_plan(
            affine, self.resampled.source_affine, _shape(data), self.resampled.source_shape,
            arithmetic="unfused-paired",
        )
        values = data.astype(np.float32, copy=False)
        if plan is None:
            return values.copy(), affine.copy()
        return sample_volume(values, plan, mode="nearest"), plan.affine

    def restoration_grid(self) -> RestorationGrid:
        """The source-voxel to preprocessed-voxel map that ``invert`` samples through."""
        # Orientation is a signed axis permutation with an integer offset.
        to_preprocessed = np.rint(np.linalg.solve(self.affine, self.oriented_from))
        start = _translate([-value for value in self.cropped.start])
        # The affine ``invert`` resamples from: oriented back, then uncropped.
        _, resampled_affine = _orientation(
            self.affine, _shape(self.image), nifti_api.aff2axcodes(self.oriented_from)
        )
        if any(self.cropped.start) or self.cropped.end != self.cropped.source_shape:
            resampled_affine = resampled_affine @ start
        plan = resample_plan(
            resampled_affine,
            self.resampled.source_affine,
            self.cropped.source_shape,
            self.resampled.source_shape,
            arithmetic="unfused-paired",
        )
        return RestorationGrid(
            source_shape=self.resampled.source_shape,
            affine=resampled_affine.copy() if plan is None else plan.affine,
            preprocessed_shape=_shape(self.image),
            resampled_shape=self.cropped.source_shape,
            theta=None if plan is None else plan.theta,
            to_preprocessed=to_preprocessed @ start,
            axis_indices=plan.axis_indices() if plan is not None and plan.separable else None,
        )


@dataclass(frozen=True, slots=True)
class RestorationGrid:
    """Where ``Invertd`` samples the preprocessed grid for each source voxel.

    ``coordinates`` returns the continuous preprocessed indices that nearest
    restoration rounds, through the same Torch ``affine_grid`` and border-clipped
    ``grid_sample`` source indices.
    """

    source_shape: tuple[int, int, int]
    affine: DoubleArray  # the restored label map's affine, as ``invert`` returns it
    preprocessed_shape: tuple[int, int, int]
    resampled_shape: tuple[int, int, int]
    theta: DoubleArray | None  # None when MONAI skips resampling (identity grid)
    to_preprocessed: DoubleArray  # resampled index -> preprocessed index
    # Resampled (iz, iy, ix) per source d, h, w index when each depends on one axis.
    axis_indices: tuple[HostArray, HostArray, HostArray] | None = None

    def coordinates(
        self, d: IntArray, h: IntArray, w: IntArray
    ) -> tuple[HostArray, HostArray, HostArray]:
        """Preprocessed-grid indices for source voxels at array indices ``(d, h, w)``.

        ``d``, ``h`` and ``w`` index the source array's first, second and third
        spatial axes. Returns float indices along the preprocessed array's three
        axes; the caller rounds them (half to even) for nearest restoration.
        """
        resampled: tuple[HostArray, HostArray, HostArray]
        if self.axis_indices is not None:
            iz, iy, ix = self.axis_indices
            resampled = (iz[d], iy[h], ix[w])
        elif self.theta is None:
            resampled = (d.astype(np.float64), h.astype(np.float64), w.astype(np.float64))
        else:
            plan = ResamplePlan(
                self.theta, self.affine, self.resampled_shape, self.source_shape, "unfused-paired"
            )
            resampled = plan.source_indices(d, h, w)
        m = self.to_preprocessed
        p0, p1, p2 = (
            resampled[0] * m[row, 0] + resampled[1] * m[row, 1] + resampled[2] * m[row, 2]
            + m[row, 3]
            for row in range(3)
        )
        return p0, p1, p2


def load_volume(path: Path) -> tuple[FloatArray, DoubleArray]:
    """``LoadImaged(image_only=True)`` and ``EnsureChannelFirstd`` via NibabelReader.

    Accepts a 3D NIfTI-1/2 image or a 4D image with one trailing channel.
    Returns the float32 (1, X, Y, Z) array and the float64 affine. Header
    spatial units must be millimeters or unknown, with unknown assumed to mean
    millimeters. Explicit meter or micron units are rejected rather than rescaled.
    The affine is checked for finiteness and invertibility, but image voxel values
    are not checked for finiteness here.
    """
    try:
        image = nifti_api.load(str(path))
    except (OSError, EOFError, ValueError, ImageFileError, HeaderDataError) as exc:
        raise InvalidInputError(f"NV-Segment-CT cannot read NIfTI {path}: {exc}") from exc
    if not isinstance(image, nib.Nifti1Image | nib.Nifti2Image):
        raise InvalidInputError(f"NV-Segment-CT requires a NIfTI image: {path}")
    image = _correct_nifti_header_if_necessary(cast("NiftiImage", image))
    try:
        spatial_units, _ = image.header.get_xyzt_units()
    except KeyError as exc:
        raise InvalidInputError(f"NV-Segment-CT has an invalid NIfTI unit code: {path}") from exc
    if spatial_units not in ("mm", "unknown"):
        raise InvalidInputError(
            f"NV-Segment-CT spatial units are {spatial_units!r}; convert the affine "
            "and header to millimeters before inference"
        )
    affine = np.array(image.affine, copy=True)
    header = image.header.as_byteswapped("<") if _swappable(image.header) else image.header
    dim = header["dim"]
    spatial_shape = list(dim[1:])[: max(min(int(dim[0]), 3), 1)]
    data = np.asanyarray(image.dataobj).astype(np.float32)
    if len(spatial_shape) != 3 or data.ndim not in (3, 4):
        raise InvalidInputError(f"NV-Segment-CT requires a 3D CT volume: {path} {data.shape}")
    # EnsureChannelFirst: no channel axis for 3D data, channel-last otherwise.
    data = data[None] if data.ndim == len(spatial_shape) else np.moveaxis(data, -1, 0)
    if data.shape[0] != 1:
        raise InvalidInputError(f"NV-Segment-CT requires one image channel: {path} {data.shape}")
    if not np.isfinite(affine).all() or np.linalg.det(affine[:3, :3]) == 0:
        raise InvalidInputError(f"NV-Segment-CT requires an invertible finite affine: {path}")
    return data, affine


def preprocess(
    image: FloatArray,
    affine: DoubleArray,
    extra: dict[str, tuple[FloatArray, DoubleArray]] | None = None,
    *,
    intensity: Intensity = "range",
) -> Preprocessed:
    """Run the pinned preprocessing on the image and optional nearest-resampled keys.

    ``extra`` maps keys to float32 (volume, affine) pairs for nearest resampling, followed by
    the image's crop and RAS orientation. ``intensity`` selects
    NV-Segment-CT's fixed range (``"range"``) or NV-Segment-CTMR's percentiles.

    ``image`` is float32 ``(1, X, Y, Z)`` as ``load_volume`` returns it, and ``affine``
    its voxel-to-world matrix (NIfTI RAS, assumed millimeters). Voxel values must
    be finite. They are scaled to [0, 1] in the usual nondegenerate case (see
    ``scale_intensity_percentiles`` for the equal-percentile case). The result is
    on the RAS-oriented 1.5 mm foreground crop.

    Raises:
        InvalidInputError: image voxels are non-finite, no voxel is above zero after
            resampling, or an ``extra`` volume does not resample onto the image grid.
        ValueError: unknown ``intensity``.
    """
    if not np.isfinite(image).all():
        raise InvalidInputError("NV-Segment-CT image contains non-finite voxel intensities")
    resampled_image, image_affine = spacing(
        image, affine, RESAMPLE_SPACING, mode="bilinear", backend="metal"
    )
    resampled = _Resampled(affine, _shape(image))
    start, end = foreground_box(resampled_image, CROP_MARGIN)
    if any(stop <= begin for begin, stop in zip(start, end, strict=True)):
        raise InvalidInputError(
            "NV-Segment-CT found no voxel above 0 after resampling; the CT foreground crop is empty"
        )
    cropped = _Cropped(start, end, _shape(resampled_image))
    window = (slice(None), *(slice(begin, stop) for begin, stop in zip(start, end, strict=True)))
    data = resampled_image[window]
    image_affine = image_affine @ _translate(start)
    if intensity == "range":
        data = scale_intensity_range(data, *INTENSITY_RANGE, 0.0, 1.0)
    elif intensity == "percentiles":
        data = scale_intensity_percentiles(data)
    else:
        raise ValueError(f"Unknown NV intensity scaling: {intensity!r}")
    oriented_from = image_affine
    data, image_affine = orient(data, image_affine, "RAS")
    outputs: dict[str, HostArray] = {}
    for key, (volume, volume_affine) in (extra or {}).items():
        values, values_affine = spacing(
            volume, volume_affine, RESAMPLE_SPACING, mode="nearest", backend="metal"
        )
        if _shape(values) != cropped.source_shape:
            raise InvalidInputError(f"NV-Segment-CT {key} resamples to a different grid")
        values = values[window]
        values_affine = values_affine @ _translate(start)
        outputs[key] = orient(values, values_affine, "RAS")[0].astype(np.float32)
    return Preprocessed(
        image=data.astype(np.float32),
        affine=image_affine,
        original_affine=np.array(affine, dtype=np.float64, copy=True),
        resampled=resampled,
        cropped=cropped,
        oriented_from=oriented_from,
        extra=outputs,
    )


def scale_intensity_percentiles(image: HostArray) -> HostArray:
    """``ScaleIntensityRangePercentilesd(lower=1, upper=99, b_min=0, b_max=1, clip=True)``.

    Percentiles of the whole float32 tensor follow MONAI's ``percentile``; scaling
    then repeats ``ScaleIntensityRange`` with float32 bounds, including its unclipped
    ``img - a_min + b_min`` result when both percentiles are equal.
    """
    values = np.asarray(image, dtype=np.float32)
    lower, upper = INTENSITY_PERCENTILES
    a_min, a_max = monai_percentile(values, lower), monai_percentile(values, upper)
    span = np.float32(a_max - a_min)
    if span == 0:
        return (values - a_min + np.float32(0)).astype(np.float32)
    scaled = (values - a_min) / span
    scaled = scaled * np.float32(1) + np.float32(0)
    return np.clip(scaled, np.float32(0), np.float32(1)).astype(np.float32)


def monai_percentile(values: HostArray, q: int) -> np.float32:
    """MONAI 1.6.0 ``percentile`` of a float32 Torch tensor, as a float32 value.

    Above ``NUMPY_PERCENTILE_VOXELS`` MONAI calls ``np.percentile`` and casts the
    float64 result back to float32. Smaller tensors use ``torch.quantile``: the float32
    ``q / 100`` times ``n - 1`` as a float64 rank, a float32 weight, then ATen's linear
    lerp, whose CPU kernel rounds ``weight * (end - start) + base`` once (a fused
    multiply-add).
    """
    flat = np.asarray(values, dtype=np.float32).ravel()
    if flat.size > NUMPY_PERCENTILE_VOXELS:
        return np.float32(np.percentile(flat, q))
    ordered = np.sort(flat)
    if np.isnan(ordered[-1]):
        return np.float32(np.nan)
    rank = float(np.float32(q / 100.0)) * (ordered.size - 1)
    below, above = int(rank), math.ceil(rank)
    weight = np.float32(rank - below)
    start, end = np.float32(ordered[below]), np.float32(ordered[above])
    delta = np.float32(end - start)
    if abs(weight) < 0.5:
        return _fused_multiply_add(weight, delta, start)
    return _fused_multiply_add(np.float32(weight - np.float32(1)), delta, end)


def _fused_multiply_add(a: np.float32, b: np.float32, c: np.float32) -> np.float32:
    """Float32 ``a * b + c`` rounded once to nearest, ties to even."""
    if not np.isfinite([a, b, c]).all():
        return np.float32(a * b + c)
    exact = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
    nearest = np.float32(float(exact))  # at most one float32 step from the exact result
    candidates = (
        np.nextafter(nearest, np.float32(-np.inf)),
        nearest,
        np.nextafter(nearest, np.float32(np.inf)),
    )
    return min(
        candidates,
        key=lambda value: (abs(Fraction(float(value)) - exact), int(value.view(np.int32)) & 1),
    )


def save_label_map(path: Path, labels: HostArray, affine: DoubleArray) -> None:
    """Save float32 labels and the supplied affine in a new NIfTI-1 header.

    The source header, including its unit code, is not copied. The sform uses
    the supplied affine and qform uses NiBabel's shear-stripped representation;
    both have code 1.
    """
    data = np.asarray(labels)
    data = data[0] if data.ndim == 4 and data.shape[0] == 1 else data
    image = nifti_api.Nifti1Image(data.astype(np.float32, copy=False), affine)
    image.set_sform(affine, code=1)
    image.set_qform(affine, code=1)
    save_nifti(image, path)


@lru_cache(maxsize=64)
def base_axis(size: int) -> HostArray:
    """Read-only ATen affine-grid coordinates for this output axis."""
    result = linspace_from_neg_one(size)
    result.setflags(write=False)
    return result


def _orientation(
    affine: DoubleArray, shape: tuple[int, int, int], axcodes: tuple[str | None, ...]
) -> tuple[HostArray, DoubleArray]:
    # Returns the nibabel orientation transform (per axis: source axis, flip) and the affine
    # of the reoriented volume.
    """Compute the voxel-axis reorientation and its updated affine."""
    affine_ = _to_affine_nd(affine)
    source = nifti_api.io_orientation(affine_)
    target = orientation_api.axcodes2ornt(axcodes[:3], labels=None)
    ornt = orientation_api.ornt_transform(source, target)
    xform = orientation_api.inv_ornt_aff(ornt, shape)
    return ornt, np.asarray(affine, dtype=np.float64) @ xform


def _translate(shift: list[int] | tuple[int, ...]) -> DoubleArray:
    """Build a homogeneous affine for a voxel translation."""
    result = np.eye(4)
    result[:3, 3] = shift
    return result


def _shape(volume: HostArray) -> tuple[int, int, int]:
    """Return the three spatial dimensions of a channels-first volume."""
    return (int(volume.shape[1]), int(volume.shape[2]), int(volume.shape[3]))


def _to_affine_nd(affine: DoubleArray) -> DoubleArray:
    # Embed the leading rotation/zoom block and translation in a 4x4 identity.
    """Embed spatial rotation and translation in a 4x4 affine."""
    matrix = np.array(affine, dtype=np.float64, copy=True)
    result = np.eye(4, dtype=np.float64)
    size = max(min(3, len(matrix) - 1), 1)
    result[:size, :size] = matrix[:size, :size]
    if size > 1:
        result[:size, -1] = matrix[:size, -1]
    return result


def _affine_to_spacing(affine: DoubleArray, rank: int = 3) -> DoubleArray:
    """Compute per-axis voxel spacing from an affine."""
    block = np.asarray(affine[:rank, :rank], dtype=float)
    spacing = np.sqrt(np.sum(block * block, axis=0))
    spacing[spacing == 0] = 1.0
    return spacing


def _swappable(header: NiftiHeader) -> bool:
    """Return whether the NIfTI header can be converted to little endian."""
    try:
        header.as_byteswapped("<")
    except ValueError:
        return False
    return True


def _correct_nifti_header_if_necessary(image: NiftiImage) -> NiftiImage:
    """MONAI's reader fix-up: make pixdim agree with the affine, preferring a matching form."""
    if image.header.get("dim") is None:
        return image
    dim = image.header["dim"][0]
    if dim >= 5:
        return image
    pixdim = np.asarray(image.header.get_zooms())[:dim]
    if np.allclose(pixdim, _affine_to_spacing(image.affine, dim)):
        return image
    return _rectify_header_sform_qform(image)


def _rectify_header_sform_qform(image: NiftiImage) -> NiftiImage:
    # Keep the sform (then qform) if its voxel sizes match pixdim; else copy the other form
    # over it when that one matches; otherwise reset pixdim from the affine.
    """Make header forms and spacing consistent, preferring matching forms."""
    d = image.header["dim"][0]
    pixdim = np.asarray(image.header.get_zooms())[:d]
    sform, qform = image.get_sform(), image.get_qform()
    sform_mismatch = not np.allclose(_affine_to_spacing(sform, d), pixdim)
    qform_mismatch = not np.allclose(_affine_to_spacing(qform, d), pixdim)
    if image.header["sform_code"] != 0:
        if not sform_mismatch:
            return image
        if not qform_mismatch:
            image.set_sform(image.get_qform())
            return image
    if image.header["qform_code"] != 0:
        if not qform_mismatch:
            return image
        if not sform_mismatch:
            image.set_qform(image.get_sform())
            return image
    image.header.set_zooms(_affine_to_spacing(image.affine, d))
    return image
