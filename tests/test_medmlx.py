"""MedMLX runner contracts and recorded upstream bundle parity."""

from __future__ import annotations

import gzip
import os
from collections.abc import Callable, Iterator, Sequence
from itertools import permutations, product
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, cast

import medmlx_core.weights as core_weights
import nibabel as nib
import numpy as np
import pytest
from fixture_inputs import AutomaticModelStand
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.geometry import linspace_from_neg_one
from medmlx_core.outputs import validate_outputs
from medmlx_core.typing import MlxRuntime
from reference_support import (
    HostArrays,
    assert_restored,
    dense_restoration,
    empty_weights,
    load_fixture,
    load_nifti,
    seeded_weights,
)
from scipy import ndimage

from mlx_segment_ct import additional_shapes, medmlx, required_shapes
from mlx_segment_ct._types import (
    ArrayValue,
    CoordinatePredictor,
    HostArray,
    RollingMetrics,
)
from mlx_segment_ct.bundle_transforms import (
    load_volume,
    preprocess,
    save_label_map,
    scale_intensity_percentiles,
)
from mlx_segment_ct.labels import (
    CTMR_LABELS,
    CTMR_RULES,
    LABELS,
    class_ids_for_prompt,
    effective_point_labels,
    resolve_label_name,
)
from mlx_segment_ct.restoration import ScoreRestorer

if TYPE_CHECKING:
    from medmlx_core.volumes import NiftiHeader
    from mlx.core import array
    from oracle_types import (
        CasesMetadata,
        CtmrMetadata,
        CtmrSegmentMetadata,
        GridMetadata,
        NumericFixtures,
        OracleNiftiImage,
        OracleNiftiRuntime,
        RawRunner,
        RequestsMetadata,
        SegmentMetadata,
        StandInRuntime,
    )

GEOMETRIES = (
    "ras_ties",
    "lps",
    "sagittal",
    "iso15",
    "near15",
    "qform_only",
    "pixdim_mismatch",
    "oblique",
    "long",
)


def write_nifti(path: Path, raw: HostArray) -> Path:
    """Write compressed NIfTI bytes for a recorded fixture."""
    path.write_bytes(gzip.compress(raw.tobytes(), mtime=0))
    return path


def save_volume(path: Path, data: HostArray, affine: HostArray, *, coded: bool = True) -> Path:
    """Create and save an image with the supplied data and affine."""
    image = cast("OracleNiftiImage", nib.Nifti1Image(data, affine))
    image.set_qform(affine, code=1 if coded else 0)
    image.set_sform(affine, code=1 if coded else 0)
    cast("OracleNiftiRuntime", nib).save(image, str(path))
    return path


def assert_saved(path: Path, data: NumericFixtures, prefix: str) -> None:
    """Compare saved output data and geometry with recorded values."""
    saved = load_nifti(str(path))
    values = np.asanyarray(saved.dataobj)
    expected = data[f"{prefix}_data"]
    assert values.dtype == expected.dtype, f"{prefix}: dtype changed"
    assert np.array_equal(values, expected), f"{prefix}: mask differs from MONAI"
    header = np.frombuffer(saved.header.binaryblock, dtype=np.uint8)
    assert np.array_equal(header, data[f"{prefix}_header"]), f"{prefix}: NIfTI header differs"


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    """Create a fixture directory containing the expected weight filenames."""
    directory = tmp_path / "weights"
    directory.mkdir()
    for name in (medmlx.AUTOMATIC_WEIGHTS, medmlx.CORRECTION_WEIGHTS):
        (directory / name).touch()
    return directory


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace model boundaries with deterministic host stand-ins."""
    monkeypatch.setattr("medmlx_core.runtime.import_mlx", lambda: HostArrays)
    monkeypatch.setattr(medmlx, "load_tensors", empty_weights)
    monkeypatch.setattr("mlx_segment_ct.mlx_network.AutomaticModel", AutomaticModelStand)
    from mlx_segment_ct.streaming import rolling_logits

    def host_rolling(
        inputs: ArrayValue,
        predictor: CoordinatePredictor[HostArray],
        class_ids: list[int],
        roi_size: tuple[int, ...],
        *,
        overlap: float = 0.25,
        finalized: Callable[[int, HostArray, HostArray], None] | None = None,
        metrics: RollingMetrics | None = None,
    ) -> HostArray:
        return rolling_logits(
            inputs,
            predictor,
            class_ids,
            roi_size,
            overlap=overlap,
            finalized=finalized,
            metrics=metrics,
            mx=HostArrays,
        )

    monkeypatch.setattr("mlx_segment_ct.streaming.rolling_logits", host_rolling)


def test_prompt_resolution_matches_upstream() -> None:
    """Compare the label vocabulary and request prompt resolution with source recordings."""
    assert [value for value, _ in LABELS] == list(range(255))
    data, info = load_fixture("medmlx_requests")
    for i, request in enumerate(cast("RequestsMetadata", info)["requests"]):
        expected = tuple(dict.fromkeys(data[f"labels_{i}"].tolist()))
        if any(isinstance(value, str) for value in request):
            if resolve_label_name(cast("str", request[0])) > 132:
                plan = medmlx.resolve_interactive_request(request, None, [[1, 2, 3]], [1])
                assert plan.class_label == expected[0]
            else:
                plan = medmlx.resolve_request(segment_all=False, prompt=request, label_prompt=None)
                assert expected == class_ids_for_prompt(plan.label_ids)
        elif cast("list[int]", request)[0] <= 132:
            assert class_ids_for_prompt(cast("list[int]", request)) == expected
        if len(request) == 1 and isinstance(request[0], int):
            codes = effective_point_labels(request[0], [0, 1, -1, 2, 3])
            assert codes == data[f"codes_{i}"][0].tolist()


@pytest.mark.parametrize("classes", [[], ()])
def test_empty_classes_are_refused(classes: list[str] | tuple[str, ...], tmp_path: Path) -> None:
    """An empty class list is an error, not the all-classes request."""
    with pytest.raises(InvalidInputError, match="at least one label"):
        medmlx.run(
            model="mlx-segment-ct",
            image_path=tmp_path / "ct.nii.gz",
            output_dir=tmp_path / "out",
            classes=classes,
        )


def test_ctmr_vocabulary_requests_and_modalities_match_pinned_bundle() -> None:
    """Compare CTMR labels, requests, and modality mapping with the bundle."""
    assert [value for value, _ in CTMR_LABELS] == list(range(346))
    data, info = load_fixture("medmlx_ctmr")
    metadata = cast("CtmrMetadata", info)
    for modality in metadata["modalities"]:
        expected = tuple(data[f"everything::{modality}"].tolist())
        assert class_ids_for_prompt(None, CTMR_RULES, modality) == expected
    assert CTMR_RULES.everything_labels() == CTMR_RULES.everything_labels("MRI_BODY")
    for i, request in enumerate(metadata["requests"]):
        expected = tuple(data[f"request::{i}"].tolist())
        if isinstance(request[0], str):
            assert (resolve_label_name(request[0], CTMR_RULES),) == expected
        else:
            assert class_ids_for_prompt(cast("list[int]", request), CTMR_RULES) == expected


@pytest.mark.parametrize("name", ["normal", "integers", "constant", "pair", "skewed", "large"])
def test_ctmr_percentile_scaling_matches_monai(name: str) -> None:
    """Compare CTMR percentile scaling with the MONAI recording."""
    data, _ = load_fixture("medmlx_ctmr")
    if name == "large":
        # Above one million voxels MONAI's percentile switches to np.percentile.
        scaled = scale_intensity_percentiles(data["percentile::large::input"])
        assert list(scaled.shape) == data["percentile::large::shape"].tolist()
        assert np.array_equal(scaled, data["percentile::large::output"])
        return
    scaled = scale_intensity_percentiles(data[f"percentile::{name}::input"])
    expected = data[f"percentile::{name}::output"]
    assert scaled.dtype == expected.dtype
    assert np.array_equal(scaled, expected)


@pytest.mark.parametrize("name", ["lps", "sagittal", "oblique", "large"])
def test_ctmr_preprocessing_matches_upstream(name: str, tmp_path: Path) -> None:
    """Compare CTMR preprocessing with source recordings."""
    data, _ = load_fixture("medmlx_ctmr")
    raw = data[f"{name}::nifti"]
    volume, affine = load_volume(write_nifti(tmp_path / "ct.nii.gz", raw))
    prepared = preprocess(volume, affine, intensity="percentiles")
    assert prepared.image.dtype == np.float32
    if name == "large":
        assert list(prepared.image.shape) == data["large::shape"].tolist()
    assert np.array_equal(prepared.image, data[f"{name}::image"])
    assert np.array_equal(prepared.affine, data[f"{name}::affine"])


def test_singleton_trailing_channel_preserves_ct_grid(tmp_path: Path) -> None:
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    affine = np.diag([1.5, -2.0, 3.0, 1.0])
    source = save_volume(tmp_path / "ct.nii.gz", data[..., None], affine)
    volume, grid = load_volume(source)
    np.testing.assert_array_equal(volume, data[None])
    np.testing.assert_array_equal(grid, affine)


def test_affine_grid_base_matches_torch() -> None:
    """Compare normalized base grid coordinates with Torch recordings."""
    # Torch's linspace rounds each element once (a fused multiply-add); a plain
    # NumPy linspace differs by one ulp at some elements.
    data, info = load_fixture("medmlx_grid")
    for size in cast("GridMetadata", info)["sizes"]:
        expected = data[f"base_{size}"]
        assert np.array_equal(linspace_from_neg_one(size), expected), size
        assert linspace_from_neg_one(size).dtype == expected.dtype == np.float64


@pytest.mark.parametrize("name", GEOMETRIES)
def test_preprocessing_and_restoration_match_upstream(name: str, tmp_path: Path) -> None:
    """Compare geometry preprocessing and restoration with source recordings."""
    data, _ = load_fixture("medmlx_geometry")
    source = write_nifti(tmp_path / f"{name}.nii.gz", data[f"{name}::nifti"])
    volume, affine = load_volume(source)
    prepared = preprocess(volume, affine)
    image = data[f"{name}::image"]
    assert prepared.image.dtype == image.dtype
    assert np.array_equal(prepared.image, image), "preprocessed image differs from MONAI"
    # All nine recorded upstream CPU affines agree bitwise on this host,
    # including oblique geometry; no BLAS tolerance is needed for these inputs.
    assert np.array_equal(prepared.affine, data[f"{name}::affine"])
    labels = data[f"{name}::labels"]
    original = labels.copy()
    restored, restored_affine = prepared.invert(labels)
    assert np.array_equal(labels, original), "Labels must be preserved"
    restored = np.nan_to_num(restored, nan=255.0)
    assert np.isfinite(restored).all()
    saved = tmp_path / "restored.nii.gz"
    save_label_map(saved, restored, restored_affine)
    assert_saved(saved, data, f"{name}::restored")
    assert load_nifti(str(saved)).shape == load_nifti(str(source)).shape


def test_labels_return_to_their_voxels_at_45_degrees_of_obliquity() -> None:
    """Two voxel axes are equally close to R, so rounding picks the scan's axis codes."""
    turn, tilt = np.deg2rad(45), np.deg2rad(20)
    directions = np.array(
        [[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]
    ) @ np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    source = np.random.default_rng(3).integers(1, 5, (3, 4, 5)).astype(np.float32)
    for order in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            affine = np.eye(4)
            affine[:3, :3] = directions[:, order] * signs * 1.5
            affine[:3, 3] = (-50.0, 30.0, -700.0)
            turned = affine.copy()
            turned[:3, :3] += np.sign(affine[:3, :3]) * [[1e-7], [-1e-7], [0]]
            prepared = preprocess(source[None], affine, {"labels": (source[None], turned)})
            labels = prepared.extra["labels"]
            case = f"{order} {signs}"
            restored, grid = prepared.invert(labels)
            np.testing.assert_array_equal(restored[0], source, err_msg=case)
            np.testing.assert_allclose(grid, affine, rtol=0, atol=1e-6, err_msg=case)
            restorer = ScoreRestorer(prepared.restoration_grid(), [1, 2, 3, 4])
            for index, plane in enumerate(labels[0]):
                scores = np.where(np.arange(1, 5)[:, None, None] == plane, 1, -1)
                restorer.add_plane(index, scores.astype(np.float32))
            scored, grid = restorer.finish()
            np.testing.assert_array_equal(scored[0], source, err_msg=case)
            np.testing.assert_allclose(grid, affine, rtol=0, atol=1e-6, err_msg=case)


def test_paired_volume_must_share_the_image_grid() -> None:
    """A mirrored volume has the image's shape, so only its affine tells them apart."""
    data = np.arange(1, 61, dtype=np.float32).reshape(1, 3, 4, 5)
    affine = np.diag([1.5, 1.5, 1.5, 1.0])
    mirrored = np.diag([-1.5, 1.5, 1.5, 1.0])
    mirrored[0, 3] = 3.0
    with pytest.raises(InvalidInputError, match="labels resamples to a different grid"):
        preprocess(data, affine, {"labels": (data[:, ::-1], mirrored)})


def test_sheared_mask_does_not_code_a_conflicting_qform(tmp_path: Path) -> None:
    """A qform drops shear, so coding one would give the mask two different grids."""
    affine = np.diag([1.5, 1.5, 3.0, 1.0])
    affine[0, 2] = 0.6
    path = tmp_path / "mask.nii.gz"
    save_label_map(path, np.zeros((1, 3, 4, 5), dtype=np.float32), affine)
    header = cast("NiftiHeader", load_nifti(str(path)).header)
    np.testing.assert_allclose(header.get_best_affine(), affine, rtol=0, atol=1e-6)
    assert (int(header["sform_code"]), int(header["qform_code"])) == (1, 0)


@pytest.mark.parametrize("name", GEOMETRIES)
def test_score_restoration_interpolates_scores_at_source_voxels(name: str, tmp_path: Path) -> None:
    """Verify score interpolation at original source-grid voxels."""
    data, _ = load_fixture("medmlx_geometry")
    source = write_nifti(tmp_path / f"{name}.nii.gz", data[f"{name}::nifti"])
    volume, affine = load_volume(source)
    prepared = preprocess(volume, affine)
    class_ids = [3, 1, 26]
    noise = np.random.default_rng(7).normal(size=(len(class_ids), *prepared.image.shape[1:]))
    scores = (ndimage.gaussian_filter(noise, (0, 1.5, 1.5, 1.5)) * 6).astype(np.float32)
    restorer = ScoreRestorer(prepared.restoration_grid(), class_ids)
    for index in range(scores.shape[1]):
        restorer.add_plane(index, scores[:, index])
    restored, restored_affine = restorer.finish()

    labels = np.asarray(class_ids, dtype=np.float32)[np.argmax(scores, axis=0)]
    bundle, bundle_affine = prepared.invert((labels * (scores.max(axis=0) > 0))[None])
    assert np.array_equal(restored_affine, bundle_affine)
    expected = dense_restoration(scores, prepared.affine, affine, volume.shape[1:], class_ids)
    assert_restored(restored[0], expected, name)
    # Source cells straddling strips need the neighboring row on flipped and resampled grids.
    from mlx_segment_ct.streaming import window_starts

    strips = ScoreRestorer(prepared.restoration_grid(), class_ids)
    rows = scores.shape[2]
    patch = min(4, rows)
    consumers = strips.row_strips(window_starts(rows, patch, 0.25), patch)
    if consumers:
        for region, consume in consumers:
            for index in range(scores.shape[1]):
                consume(index, scores[:, index, region])
        np.testing.assert_array_equal(strips.finish()[0], restored)
    # Voxels that nearest restoration places outside the foreground crop stay background.
    crop, _ = prepared.invert(np.ones((1, *scores.shape[1:]), dtype=np.float32))
    assert not restored[crop == 0].any()
    if name == "iso15":  # a 1.5 mm source grid is not resampled
        assert np.array_equal(restored, bundle)


@pytest.mark.parametrize("name", ["ras_ties", "sagittal", "oblique", "long"])
def test_segment_matches_upstream_worker(
    name: str, tmp_path: Path, weights_dir: Path, stand_ins: None
) -> None:
    """Compare automatic runner output with the source worker recording."""
    data, info = load_fixture("medmlx_segment")
    case = cast("SegmentMetadata", cast("CasesMetadata", info)["cases"][name])
    source = write_nifti(tmp_path / f"{name}.nii.gz", data[f"{name}::nifti"])
    result = medmlx.run(
        model="mlx-segment-ct",
        image_path=str(source),
        weights_path=str(weights_dir),
        output_dir=str(tmp_path / "out"),
        classes=case["label_prompt"],
        restoration="bundle",
    )
    assert_saved(Path(result["outputs"]["mask"]), data, f"{name}::mask")
    labels = validate_outputs(result).artifacts["mask"].get("labels")
    assert labels is not None and labels[0] == {"value": 0, "name": "background"}
    class_ids = result["details"].get("class_ids")
    assert class_ids is not None
    assert {item["value"] for item in labels} == {0, *class_ids}


@pytest.mark.parametrize("name", ["lps", "oblique", "sagittal"])
def test_segment_ctmr_matches_upstream_worker(
    name: str,
    tmp_path: Path,
    weights_dir: Path,
    stand_ins: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare CTMR runner output with the source worker recording."""
    data, info = load_fixture("medmlx_ctmr_segment")
    case = cast("CtmrSegmentMetadata", cast("CasesMetadata", info)["cases"][name])
    # The sagittal case runs MRI_BODY's 50 classes in a smaller window.
    monkeypatch.setattr(medmlx, "CTMR_ROI_SIZE", tuple(case["roi"]))
    source = write_nifti(tmp_path / f"{name}.nii.gz", data[f"{name}::nifti"])
    result = medmlx.run(
        model="mlx-segment-ctmr",
        image_path=str(source),
        weights_path=str(weights_dir),
        output_dir=str(tmp_path / "out"),
        classes=case["label_prompt"],
        restoration="bundle",
    )
    assert_saved(Path(result["outputs"]["mask"]), data, f"{name}::mask")


def ct_volume(shape: tuple[int, ...] = (24, 20, 12)) -> HostArray:
    """Crop the HCC-TACE-Seg contrast CT for runner tests."""
    source = Path(
        os.environ.get(
            "MEDMLX_TEST_CT", str(Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz")
        )
    )
    if not source.is_file():
        pytest.skip(f"Missing CT test fixture: {source}")
    image = load_nifti(source)
    data = np.asarray(image.dataobj, dtype=np.float32)
    crop = data[200 : 200 + shape[0], 200 : 200 + shape[1], 40 : 40 + shape[2]]
    if crop.shape != shape:
        raise ValueError(f"CT crop {crop.shape} does not match requested shape {shape}")
    return crop


REJECTIONS = {
    "bad-suffix": {"image_path": "not_nifti"},
    "out-of-range": {"classes": [512]},
    "non-boolean": {"overwrite": "yes"},
    "bad-precision": {"precision": "fp16"},
    "existing-output": {"output_dir": "existing"},
    "before-download": {"weights_path": None, "classes": [512]},
}


@pytest.mark.parametrize(
    ("model", "change"),
    [
        pytest.param(model, change, id=f"{model}-{name}")
        for model in medmlx.CHECKPOINTS
        for name, change in REJECTIONS.items()
    ],
)
def test_segment_rejects_invalid_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, change: dict[str, object]
) -> None:
    """Reject each category of malformed input before weights download or load."""

    def download(model_id: str, **options: object) -> NoReturn:
        raise AssertionError("arguments must be checked before any weight download")

    monkeypatch.setattr(core_weights, "weights_dir", download)
    image = save_volume(tmp_path / "ct.nii.gz", ct_volume(), np.eye(4))
    (tmp_path / "not_nifti").write_bytes(b"not nifti")
    (tmp_path / "existing").mkdir()
    (tmp_path / "existing" / medmlx.MASK_FILENAME).write_bytes(b"existing")
    kwargs: dict[str, object] = {
        "model": model,
        "image_path": image,
        "weights_path": tmp_path / "no-weights",
        "output_dir": tmp_path / "out",
    }
    for key, value in change.items():
        if key.endswith(("_path", "_dir")) and isinstance(value, str):
            value = tmp_path / value
        kwargs[key] = value
    with pytest.raises(InvalidInputError):
        cast("RawRunner", medmlx.run)(**kwargs)


def test_loading_rejects_mismatched_and_corrupt_weights(tmp_path: Path, mx: MlxRuntime) -> None:
    """Reject missing, misshapen, wrongly typed, unexpected and corrupt checkpoint tensors."""
    weights = tmp_path / "automatic.safetensors"
    mx.save_safetensors(
        str(weights), {"image_encoder.encoder.conv_init.weight": mx.zeros((48, 1, 3, 3, 3))}
    )
    with pytest.raises(AssetNotReadyError):
        medmlx.load_tensors(
            weights, model_id="mlx-segment-ct", label="NV-Segment-CT", shapes=required_shapes()
        )
    mx.save_safetensors(str(weights), {"class_head.mlp.0.bias": mx.zeros((47,))})
    with pytest.raises(AssetNotReadyError):
        medmlx.load_tensors(
            weights, model_id="mlx-segment-ct", label="NV-Segment-CT",
            shapes={"class_head.mlp.0.bias": (48,)},
        )
    mx.save_safetensors(str(weights), {"class_head.mlp.0.bias": mx.zeros((48,), dtype=mx.float16)})
    with pytest.raises(AssetNotReadyError):
        medmlx.load_tensors(
            weights, model_id="mlx-segment-ct", label="NV-Segment-CT",
            shapes={"class_head.mlp.0.bias": (48,)},
        )
    with pytest.raises(AssetNotReadyError):
        medmlx.load_tensors(
            weights, model_id="mlx-segment-ct", label="NV-Segment-CT", shapes={}
        )
    weights.write_bytes(b"corrupt")
    with pytest.raises(AssetNotReadyError):
        medmlx.load_tensors(
            weights, model_id="mlx-segment-ct", label="NV-Segment-CT", shapes={}
        )


@pytest.mark.parametrize("caller_limit", [256 << 20, 3 << 30], ids=["below_1gib", "above_1gib"])
def test_run_preserves_caller_memory_limits_after_failed_prediction(
    tmp_path: Path,
    weights_dir: Path,
    mx: MlxRuntime,
    caller_limit: int,
    stand_ins: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Respect a smaller working set and restore both process limits on failure."""

    def nonfinite(_model: object, patch: array) -> Iterator[array]:
        assert mx.get_memory_limit() <= caller_limit
        yield patch * float("nan")

    monkeypatch.setattr("medmlx_core.runtime.import_mlx", lambda: mx)
    monkeypatch.setattr(AutomaticModelStand, "logit_blocks", nonfinite)
    source = save_volume(tmp_path / "ct.nii.gz", ct_volume(), np.eye(4))
    previous_memory = mx.set_memory_limit(caller_limit)
    previous_cache = mx.set_cache_limit(caller_limit)
    try:
        with pytest.raises(ModelExecutionError, match="nonfinite scores"):
            medmlx.run(
                model="mlx-segment-ct",
                image_path=source,
                weights_path=weights_dir,
                output_dir=tmp_path / "out",
                classes=[1],
            )
        assert mx.get_memory_limit() == caller_limit
        assert mx.set_cache_limit(caller_limit) == caller_limit
    finally:
        mx.set_memory_limit(previous_memory)
        mx.set_cache_limit(previous_cache)


def test_segment_full_networks_end_to_end_on_metal(
    tmp_path: Path, mx: MlxRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run both registered runners through the full native networks on Metal."""
    weights = tmp_path / "weights"
    weights.mkdir()
    for name, shapes, seed in (
        (medmlx.AUTOMATIC_WEIGHTS, required_shapes(), 501),
        (medmlx.CORRECTION_WEIGHTS, additional_shapes(), 502),
    ):
        mx.save_safetensors(str(weights / name), seeded_weights(shapes, seed, mx))
    monkeypatch.setattr(medmlx, "ROI_SIZE", (32, 32, 32))
    monkeypatch.setattr(medmlx, "CTMR_ROI_SIZE", (32, 32, 32))
    affine = np.diag([0.9, 0.9, 2.5, 1.0])
    source = save_volume(tmp_path / "ct.nii.gz", ct_volume((40, 36, 16)), affine)
    interactive = {"classes": [1], "points": [[20, 18, 8]], "point_labels": [1]}
    caller_limit = mx.get_memory_limit()
    for index, (model, request, labels) in enumerate(
        (
            ("mlx-segment-ct", {"classes": [3, 1]}, {0, 1, 3}),
            ("mlx-segment-ct", interactive, {0, 1, 255}),
            ("mlx-segment-ctmr", {"classes": [300, 3]}, {0, 3, 300}),
        )
    ):
        result = cast("RawRunner", medmlx.run)(
            model=model,
            image_path=source, weights_path=weights, output_dir=tmp_path / f"out{index}", **request
        )
        assert mx.get_memory_limit() == caller_limit
        paths, artifacts = validate_outputs(result)
        mask = artifacts["mask"]
        assert (mask["kind"], mask.get("grid_of")) == ("label_map", "image_path")
        mask_labels = mask.get("labels")
        assert mask_labels is not None
        assert {item["value"] for item in mask_labels} == labels
        assert all(item["name"] for item in mask_labels)
        saved = load_nifti(paths["mask"])
        assert saved.shape == (40, 36, 16)
        assert np.allclose(saved.affine, affine, rtol=0, atol=1e-5)
        assert saved.get_data_dtype() == np.float32
        assert set(np.unique(np.asanyarray(saved.dataobj)).tolist()) <= labels
    fast = cast("RawRunner", medmlx.run)(
        model="mlx-segment-ct",
        image_path=source,
        weights_path=weights,
        output_dir=tmp_path / "out_fast_fp16",
        classes=[3, 1],
        precision="fast-fp16",
    )
    assert fast["details"]["precision"] == "fast-fp16"
    validate_outputs(fast)


def test_segment_restoration_selects_strips_or_metal_slab(
    tmp_path: Path,
    weights_dir: Path,
    mx: MlxRuntime,
    stand_ins: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Score restoration streams host strips without a Metal slab budget; bundle uses Metal."""
    from mlx_segment_ct import streaming as streaming_mod
    from mlx_segment_ct._types import ArrayBoundary
    from mlx_segment_ct.mlx_network import FEATURES

    monkeypatch.setattr("medmlx_core.runtime.import_mlx", lambda: mx)
    monkeypatch.setattr(medmlx, "ROI_SIZE", (8, 8, 8))
    source = save_volume(
        tmp_path / "ct.nii.gz", ct_volume((24, 24, 16)), np.diag([1.5, 1.5, 1.5, 1.0])
    )
    seen: list[tuple[str, int, int, int]] = []
    orig_stream = streaming_mod.stream_scores

    def spy_stream(
        inputs: ArrayValue,
        predictor: CoordinatePredictor[array],
        class_ids: Sequence[int],
        roi_size: Sequence[int],
        *,
        overlap: float = 0.25,
        weight: ArrayValue | None = None,
        finalized: Callable[[int, HostArray, HostArray], None] | None = None,
        metrics: RollingMetrics | None = None,
        mx: ArrayBoundary[array] | None = None,
        reduce_labels: bool = False,
        score_strips: Sequence[tuple[slice, Callable[[int, HostArray], None]]] = (),
    ) -> HostArray | None:
        from medmlx_core.runtime import import_mlx

        mlx_rt = import_mlx()
        seen.append(
            (
                "bundle" if reduce_labels else "scores",
                len(score_strips),
                mlx_rt.get_memory_limit(),
                mlx_rt.get_active_memory(),
            )
        )
        return orig_stream(
            inputs,
            predictor,
            class_ids,
            roi_size,
            overlap=overlap,
            weight=weight,
            finalized=finalized,
            metrics=metrics,
            mx=mx,
            reduce_labels=reduce_labels,
            score_strips=score_strips,
        )

    monkeypatch.setattr(streaming_mod, "stream_scores", spy_stream)
    for idx, restoration in enumerate(("scores", "bundle")):
        medmlx.run(
            model="mlx-segment-ct",
            image_path=source,
            weights_path=weights_dir,
            output_dir=tmp_path / f"out_{idx}",
            restoration=restoration,
        )
    assert len(seen) == 2
    assert seen[0][0] == "scores" and seen[0][1] > 0
    assert seen[1][0] == "bundle" and seen[1][1] == 0
    feature_bytes = FEATURES * 8 * 8 * 8 * 4
    assert seen[0][2] - seen[0][3] <= 6 * feature_bytes
    assert seen[1][2] - seen[1][3] >= 6 * feature_bytes + 117 * 8 * 24 * 16 * 4 - (1 << 20)


def test_streamed_score_labels_preserve_coverage_ties_and_small_positive_scores() -> None:
    """Two planes with a half-depth target exercise coverage and source-order rounding."""
    from mlx_segment_ct.bundle_transforms import RestorationGrid

    rng = np.random.default_rng(19)
    ids = np.array([8, 2, 61, 7, 3, 11], dtype=np.float32)
    scores = rng.standard_normal((ids.size, 2, 88, 88), dtype=np.float32)
    scores[2, 1, 8:12] = np.nan
    scores[:, :, 14] = 0
    scores[3, 0, 14] = np.nextafter(np.float32(0), np.float32(1))
    scores[:, :, 20] = 1
    axes = (np.array([0, 0.5, 1]), np.arange(88), np.arange(88))
    grid = RestorationGrid((3, 88, 88), np.eye(4), (2, 88, 88), np.eye(4), axes)
    restorer = ScoreRestorer(grid, ids.astype(int).tolist())
    restorer.add_plane(0, scores[:, 0])
    restorer.add_plane(1, scores[:, 1])
    actual, _ = restorer.finish()

    covered = np.isfinite(scores[:, 1]).all(axis=0)
    middle = scores[:, 0] * np.float32(0.5) + scores[:, 1] * np.float32(0.5)
    middle[:, ~covered] = scores[:, 0, ~covered]
    samples = np.stack((scores[:, 0], middle, scores[:, 1]), axis=1)
    expected = np.where(samples.max(axis=0) > 0, ids[samples.argmax(axis=0)], np.float32(0))
    expected[2, ~covered] = np.nan
    np.testing.assert_array_equal(actual[0], expected)


def test_load_volume_converts_meter_and_micron_headers(tmp_path: Path) -> None:
    """Meter and micron NIfTI headers scale affines to millimeters."""
    data = np.ones((4, 4, 4), dtype=np.float32)
    base_affine = np.diag([2.0, 3.0, 4.0, 1.0])
    for unit_name, factor in (("meter", 1000.0), ("micron", 0.001)):
        path = tmp_path / f"{unit_name}.nii.gz"
        image = cast("OracleNiftiImage", nib.Nifti1Image(data, base_affine))
        cast("NiftiHeader", image.header).set_xyzt_units(unit_name)
        cast("OracleNiftiRuntime", nib).save(image, str(path))
        loaded, affine = load_volume(path)
        assert loaded.shape == (1, 4, 4, 4)
        np.testing.assert_allclose(affine[:3], base_affine[:3] * factor, rtol=0, atol=1e-9)


def test_default_model_precision_and_session_reuse(
    tmp_path: Path,
    weights_dir: Path,
    stand_ins: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run() defaults to mlx-segment-ct / source-fp32, and load_model() reuses weights."""
    assert medmlx.MODEL.get("peak_memory_gb") == 3.6
    assert medmlx.CTMR_MODEL.get("peak_memory_gb") == 5.2
    assert medmlx.MODEL.get("cohort") == "mlx_segment_ct.medmlx:load_model"
    assert medmlx.CTMR_MODEL.get("cohort") == "mlx_segment_ct.medmlx:load_model"

    built: list[tuple[int, ...]] = []

    class CountedModel(AutomaticModelStand[HostArray, type[np.float32]]):
        def __init__(
            self, weights: object, class_ids: Sequence[int], *,
            mx: StandInRuntime[HostArray, type[np.float32]], **kwargs: object,
        ) -> None:
            built.append(tuple(class_ids))
            super().__init__(weights, class_ids, mx=mx)

    monkeypatch.setattr("mlx_segment_ct.mlx_network.AutomaticModel", CountedModel)
    load_calls = 0

    def counting_loader(path: Path, **kwargs: object) -> dict[str, HostArray]:
        nonlocal load_calls
        load_calls += 1
        return empty_weights(path, **kwargs)

    monkeypatch.setattr(medmlx, "load_tensors", counting_loader)
    data, info = load_fixture("medmlx_segment")
    case = cast("SegmentMetadata", cast("CasesMetadata", info)["cases"]["ras_ties"])
    source = write_nifti(tmp_path / "ras_ties.nii.gz", data["ras_ties::nifti"])

    one_shot = medmlx.run(
        image_path=str(source),
        weights_path=str(weights_dir),
        output_dir=str(tmp_path / "one_shot"),
        classes=case["label_prompt"],
        restoration="bundle",
    )
    assert one_shot["details"]["checkpoint"] == "NV-Segment-CT"
    assert one_shot["details"]["precision"] == "source-fp32"
    assert_saved(Path(one_shot["outputs"]["mask"]), data, "ras_ties::mask")
    assert load_calls == 1

    with pytest.raises(InvalidInputError, match="precision"):
        cast("RawRunner", medmlx.run)(
            image_path=str(source),
            weights_path=str(weights_dir),
            output_dir=str(tmp_path / "bad_prec"),
            precision="float32",
        )

    with medmlx.load_model(weights_path=weights_dir) as session:
        assert load_calls == 2
        first = session.run(
            image_path=str(source),
            output_dir=str(tmp_path / "cohort_1"),
            classes=case["label_prompt"],
            restoration="bundle",
        )
        changed = session.run(
            image_path=source, output_dir=tmp_path / "changed", classes=[3], restoration="bundle"
        )
        assert changed["details"].get("label_prompt") == [3]
        second = session.run(
            image_path=str(source),
            output_dir=str(tmp_path / "cohort_2"),
            classes=case["label_prompt"],
            restoration="bundle",
        )
    assert load_calls == 2
    assert len(built) == 2  # One one-shot model and one across all session prompts.
    assert_saved(Path(first["outputs"]["mask"]), data, "ras_ties::mask")
    assert_saved(Path(second["outputs"]["mask"]), data, "ras_ties::mask")
    with pytest.raises(RuntimeError, match="closed"):
        session.run(image_path=str(source), output_dir=str(tmp_path / "closed"))


def test_cli_labels_outputs_bundle_vocabularies(capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI prints JSON label tables for both bundles."""
    import json

    from mlx_segment_ct.cli import main

    assert main(["labels"]) == 0
    ct_labels = json.loads(capsys.readouterr().out)
    assert ct_labels["0"] == "background"
    assert ct_labels["1"] == "liver"
    assert len(ct_labels) == len(LABELS)

    assert main(["labels", "--model", "mlx-segment-ctmr"]) == 0
    ctmr_labels = json.loads(capsys.readouterr().out)
    assert ctmr_labels["0"] == "background"
    assert ctmr_labels["255"] == "Left-AnG---angular-gyrus"
    assert len(ctmr_labels) == len(CTMR_LABELS)


@pytest.mark.parametrize("case", ["corrupt", "nonfinite", "4d"])
def test_invalid_image_rejection_precedes_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "empty"))
    image = tmp_path / "invalid.nii.gz"
    if case == "corrupt":
        image.write_bytes(b"broken")
    elif case == "nonfinite":
        save_volume(image, np.full((5, 6, 7), np.nan, np.float32), np.eye(4))
    else:
        save_volume(image, np.ones((5, 6, 7, 2), np.float32), np.eye(4))

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("Invalid images must fail before weight resolution")

    monkeypatch.setattr("mlx_segment_ct._runner.weights_file", unexpected)
    with pytest.raises(InvalidInputError):
        medmlx.run(image_path=image, output_dir=tmp_path / "out")


def test_ctmr_correction_error_identifies_requested_checkpoint(
    weights_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject_correction(path: Path, **kwargs: object) -> dict[str, HostArray]:
        if path.name == medmlx.CORRECTION_WEIGHTS:
            raise AssetNotReadyError(f"{kwargs['label']} setup {kwargs['model_id']}")
        return {}

    monkeypatch.setattr("medmlx_core.runtime.import_mlx", lambda: HostArrays)
    monkeypatch.setattr(medmlx, "load_tensors", reject_correction)
    with pytest.raises(AssetNotReadyError, match="NV-Segment-CTMR setup mlx-segment-ctmr"):
        medmlx.load_model(model="mlx-segment-ctmr", weights_path=weights_dir, interactive=True)
