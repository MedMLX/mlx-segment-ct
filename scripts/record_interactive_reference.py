"""Record interactive VISTA3D runners on the HCC-TACE geometry references.

MONAI owns point windows, class/point fusion, label postprocessing and inverse
geometry. Lightweight deterministic Torch heads replace learned model weights;
their outputs are recorded for replay by the native runner tests.
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np
import scipy
import torch
from _reference_env import (
    TorchTensorLike,
    encode_json,
    monai_transforms,
    monai_version_string,
    nibabel_api,
    point_inferer_fn,
    save_archive,
    skimage_version_string,
    torch_api,
    vista_transforms,
)
from monai.networks.nets.vista3d import VISTA3D
from numpy.typing import ArrayLike, NDArray


class Encoder(torch.nn.Module):
    """Pass the source patch to each requested head."""

    def forward(self, image: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        return image, image


class AutomaticHead(torch.nn.Module):
    """Record deterministic automatic logits for replay."""

    def __init__(self, records: dict[str, NDArray[np.float32] | NDArray[np.int64]]) -> None:
        super().__init__()
        self.records = records
        self.calls = 0

    def forward(self, image: torch.Tensor, classes: torch.Tensor) -> tuple[torch.Tensor, None]:
        del classes
        output = image * 0.5 - 0.25
        self.records[f"auto_output_{self.calls}"] = (
            cast(TorchTensorLike, output).detach().cpu().numpy().copy()
        )
        self.calls += 1
        return output, None


class PointHead(torch.nn.Module):
    """Record point-head inputs and deterministic image-dependent logits."""

    last_supported = 132

    def __init__(self, records: dict[str, NDArray[np.float32] | NDArray[np.int64]]) -> None:
        super().__init__()
        self.records = records
        self.calls = 0

    def forward(
        self,
        image: torch.Tensor,
        points: torch.Tensor,
        codes: torch.Tensor,
        class_vector: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del class_vector
        torch_rt = torch_api()
        shape = torch_rt.tensor(tuple(image.shape[2:]), dtype=points.dtype)
        normalized = ((cast(TorchTensorLike, points) + 0.5) / shape).float()
        output = cast(TorchTensorLike, image) * 0.75 - 0.35 + (normalized.mean() - 0.5) * 0.125
        self.records[f"normalized_{self.calls}"] = normalized.detach().cpu().numpy().copy()
        self.records[f"patch_codes_{self.calls}"] = cast(
            NDArray[np.int64],
            cast(TorchTensorLike, codes).detach().cpu().numpy().copy(),
        )
        self.records[f"point_output_{self.calls}"] = output.detach().cpu().numpy().copy()
        self.calls += 1
        return cast(torch.Tensor, output)


def main() -> None:
    """Record all interactive runner cases and retain only prompt data in Git."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=Path("work/real-reference"))
    args = parser.parse_args()
    monai_version = monai_version_string()
    if monai_version != "1.6.1":
        raise RuntimeError(f"Expected MONAI 1.6.1, got {monai_version}")
    torch_rt = torch_api()
    nib = nibabel_api()
    mt = monai_transforms()
    vt = vista_transforms()
    infer_points = point_inferer_fn()
    torch_rt.set_num_threads(4)
    with np.load(args.references / "medmlx_geometry.npz", allow_pickle=False) as archive:
        geometry = dict(archive)
    fixture_root = Path(__file__).resolve().parents[1] / "tests/fixtures/darwin-arm64-cpu"
    metadata = {
        "source": "HCC-TACE-Seg HCC_063 contrast CT",
        "bundle_revision": "f9f5f51b589e5dc9c23c453cf5138398e4084056",
        "reference_backend": f"{platform.system().lower()}-{platform.machine()}-cpu",
        "monai_version": monai_version,
        "torch_version": torch_rt.__version__,
        "numpy_version": np.__version__,
        "nibabel_version": nib.__version__,
        "scipy_version": scipy.__version__,
        "scikit_image_version": skimage_version_string(),
    }
    pre_tf = vt.VistaPreTransformd(keys="image", subclass=None, labels_dict=None)
    post_tf = vt.VistaPostTransformd(keys="pred")
    with TemporaryDirectory(prefix="medmlx-interactive-") as temporary:
        root = Path(temporary)
        for suffix in ("runner", "ctmr_runner", "correction_runner"):
            name = f"interactive_{suffix}"
            path = fixture_root / f"{name}.npz"
            with np.load(path, allow_pickle=False) as archive:
                old = dict(archive)
            info = cast(dict[str, object], json.loads(str(old["metadata"])))
            info.update(
                reference="MONAI 1.6.1 VISTA3D with deterministic model boundary",
                monai_version=monai_version,
                torch_version=torch_rt.__version__,
                numpy_version=np.__version__,
                nibabel_version=nib.__version__,
            )
            retained: dict[str, ArrayLike] = {"metadata": encode_json(info)}
            arrays: dict[str, ArrayLike] = {"real_metadata": encode_json(metadata)}
            intensity = (
                mt.ScaleIntensityRangePercentilesd(
                    keys="image", lower=1, upper=99, b_min=0, b_max=1, clip=True
                )
                if suffix == "ctmr_runner"
                else mt.ScaleIntensityRanged(
                    keys="image",
                    a_min=-963.8247715525971,
                    a_max=1053.678477684517,
                    b_min=0,
                    b_max=1,
                    clip=True,
                )
            )
            transform = mt.Compose(
                [
                    mt.LoadImaged(keys="image", image_only=True),
                    mt.EnsureChannelFirstd(keys="image"),
                    mt.EnsureTyped(keys="image", device="cpu", track_meta=True),
                    mt.Spacingd(keys="image", pixdim=(1.5, 1.5, 1.5), mode="bilinear"),
                    mt.CropForegroundd(
                        keys="image", source_key="image", allow_smaller=True, margin=10
                    ),
                    intensity,
                    mt.Orientationd(keys="image", axcodes="RAS"),
                ]
            )
            invert_tf = mt.Invertd(
                keys="pred", transform=transform, orig_keys="image", nearest_interp=True
            )
            cases = cast(dict[str, dict[str, object]], info["cases"])
            for case_name, case in cases.items():
                prefix = f"{case_name}::"
                source_points, codes = (old[prefix + key] for key in ("source_points", "codes"))
                retained[prefix + "source_points"] = source_points
                retained[prefix + "codes"] = codes
                raw = geometry[prefix + "nifti"]
                source = root / f"{name}-{case_name}.nii.gz"
                source.write_bytes(gzip.compress(raw.tobytes(), mtime=0))
                data = dict[str, object](transform({"image": str(source)}))
                image = cast(TorchTensorLike, data["image"])
                old_affine = nib.load(source).affine
                affine = image.affine.numpy()
                homogeneous = np.concatenate(
                    [source_points[0], np.ones((source_points.shape[1], 1))], axis=1
                )
                points = (np.linalg.inv(affine) @ old_affine @ homogeneous.T).T[None, :, :3]
                target = cast(int | None, case["target"])
                prompt = pre_tf(
                    {
                        "label_prompt": None if target is None else [target],
                        "point_labels": codes[0].tolist(),
                    }
                )
                effective = np.asarray([prompt["point_labels"]], dtype=np.int64)
                positions = torch_rt.from_numpy(points)
                point_codes = torch_rt.from_numpy(effective)
                prompt_class = None if target is None else torch_rt.tensor([[target]])
                class_vector = prompt_class if target is not None and target <= 132 else None
                previous = None
                if suffix == "correction_runner":
                    previous = image[None].as_tensor() * 2 - 1
                records: dict[str, NDArray[np.float32] | NDArray[np.int64]] = {}
                model = VISTA3D(Encoder(), AutomaticHead(records), PointHead(records)).eval()
                with torch_rt.no_grad():
                    logits = infer_points(
                        inputs=image[None],
                        roi_size=case["roi"],
                        predictor=model,
                        point_coords=positions,
                        point_labels=point_codes,
                        class_vector=class_vector,
                        prompt_class=prompt_class,
                        prev_mask=previous,
                        point_start=case.get("point_start", 0),
                        transpose=True,
                    )
                arrays.update({prefix + key: value for key, value in records.items()})
                arrays.update(
                    {
                        prefix + "nifti": raw,
                        prefix + "image": image[None].as_tensor().numpy(),
                        prefix + "points": points,
                        prefix + "logits": logits.as_tensor().numpy().copy(),
                    }
                )
                if previous is not None:
                    arrays[prefix + "previous"] = previous.numpy().copy()
                data.update(
                    pred=logits[0],
                    points=positions,
                    point_labels=point_codes,
                    label_prompt=None if target is None else torch_rt.tensor([target]),
                )
                data = dict[str, object](post_tf(data))
                data = dict[str, object](invert_tf(data))
                data["pred"] = torch_rt.nan_to_num(cast(TorchTensorLike, data["pred"]), nan=255.0)
                out = root / f"output-{name}-{case_name}"
                mt.SaveImaged(
                    keys="pred",
                    output_dir=str(out),
                    output_postfix="mask",
                    output_ext=".nii.gz",
                    separate_folder=False,
                    resample=False,
                    output_dtype=np.float32,
                    print_log=False,
                )(data)
                saved = nib.load(out / f"{name}-{case_name}_mask.nii.gz")
                arrays[prefix + "mask"] = np.asarray(saved.dataobj)
                arrays[prefix + "mask_affine"] = saved.affine
            save_archive(args.references / f"{name}.npz", arrays)
            save_archive(path, retained)


if __name__ == "__main__":
    main()
