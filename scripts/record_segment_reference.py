"""Record the pinned VISTA3D automatic runner on real HCC-TACE CT crops.

The network boundary uses the deterministic stand-in from the runner tests;
MONAI performs the upstream preprocessing, sliding windows and restoration.
Run after record_geometry_reference.py with MONAI 1.6.1 and Torch on CPU.
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np
from _reference_env import (
    TorchTensorLike,
    encode_json,
    monai_transforms,
    monai_version_string,
    nibabel_api,
    save_archive,
    torch_api,
    vista_transforms,
)
from numpy.typing import ArrayLike


def main() -> None:
    """Run source transforms and MONAI window inference for each runner case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=Path("work/real-reference"))
    parser.add_argument("--ctmr", action="store_true", help="Record the CTMR bundle runner")
    args = parser.parse_args()
    monai_version = monai_version_string()
    if monai_version != "1.6.1":
        raise RuntimeError(f"Expected MONAI 1.6.1, got {monai_version}")
    torch = torch_api()
    nib = nibabel_api()
    mt = monai_transforms()
    vt = vista_transforms()
    inferer_cls = cast(
        Callable[..., Callable[[TorchTensorLike, Callable[..., TorchTensorLike]], TorchTensorLike]],
        import_module("monai.inferers").SlidingWindowInfererAdapt,
    )
    torch.set_num_threads(4)
    name = "medmlx_ctmr_segment" if args.ctmr else "medmlx_segment"
    fixture_path = (
        Path(__file__).resolve().parents[1] / "tests/fixtures/darwin-arm64-cpu" / f"{name}.npz"
    )
    with np.load(fixture_path, allow_pickle=False) as archive:
        info = cast(dict[str, object], json.loads(str(archive["metadata"])))
    info.update(
        reference="MONAI 1.6.1 VISTA3D with deterministic model boundary",
        monai_version=monai_version,
        torch_version=torch.__version__,
        numpy_version=np.__version__,
        nibabel_version=nib.__version__,
    )
    inputs = "medmlx_ctmr" if args.ctmr else "medmlx_geometry"
    with np.load(args.references / f"{inputs}.npz", allow_pickle=False) as archive:
        geometry = dict(archive)
    arrays: dict[str, ArrayLike] = {
        "real_metadata": encode_json(
            {
                "source": "HCC-TACE-Seg HCC_063 contrast CT",
                "bundle_revision": "f9f5f51b589e5dc9c23c453cf5138398e4084056",
                "reference_backend": f"{platform.system().lower()}-{platform.machine()}-cpu",
                "monai_version": monai_version,
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "nibabel_version": nib.__version__,
            }
        )
    }
    intensity = (
        mt.ScaleIntensityRangePercentilesd(
            keys="image", lower=1, upper=99, b_min=0, b_max=1, clip=True
        )
        if args.ctmr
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
            mt.CropForegroundd(keys="image", source_key="image", allow_smaller=True, margin=10),
            intensity,
            mt.Orientationd(keys="image", axcodes="RAS"),
        ]
    )
    invert_tf = mt.Invertd(
        keys="pred", transform=transform, orig_keys="image", nearest_interp=True
    )
    post_tf = vt.VistaPostTransformd(keys="pred")
    cases = cast(dict[str, dict[str, object]], info["cases"])
    with TemporaryDirectory(prefix="medmlx-segment-") as temporary:
        root = Path(temporary)
        for case_name, case in cases.items():
            roi = cast(list[int], case["roi"]) if args.ctmr else [128, 128, 128]
            inferer = inferer_cls(
                roi_size=roi, sw_batch_size=1, with_coord=True, padding_mode="replicate"
            )
            image_path = root / f"{case_name}.nii.gz"
            raw = geometry[f"{case_name}::nifti"]
            image_path.write_bytes(gzip.compress(raw.tobytes(), mtime=0))
            data = dict[str, object](transform({"image": str(image_path)}))
            class_ids = np.asarray(case["class_ids"], dtype=np.int64)
            ids_t = torch.from_numpy(class_ids)
            shape = (1, len(class_ids), 1, 1, 1)
            scale = torch.from_numpy(
                (2.0 ** -(class_ids % 3) / 4).astype(np.float32).reshape(shape)
            )
            bias = torch.from_numpy(
                ((class_ids % 5) / 16 - 0.25).astype(np.float32).reshape(shape)
            )
            slope = torch.from_numpy(
                (((class_ids % 4) - 1.5) / 4).astype(np.float32).reshape(shape)
            )

            def predictor(
                image: TorchTensorLike,
                coordinates: object,
                *,
                scale: TorchTensorLike = scale,
                slope: TorchTensorLike = slope,
                bias: TorchTensorLike = bias,
            ) -> TorchTensorLike:
                """Mirror the deterministic test model at the upstream window boundary."""
                del coordinates
                depth, height, width = image.shape[2:]
                d = torch.arange(depth, dtype=torch.float32).reshape((depth, 1, 1))
                h = torch.arange(height, dtype=torch.float32).reshape((1, height, 1))
                w = torch.arange(width, dtype=torch.float32).reshape((1, 1, width))
                ramp = (d / 2 + h - w - depth // 4) / 4
                return image * scale + ramp.reshape((1, 1, depth, height, width)) * slope + bias

            img_tensor = cast(TorchTensorLike, data["image"])
            with torch.no_grad():
                logits = inferer(img_tensor[None], predictor)
            data["pred"] = logits[0]
            data["label_prompt"] = ids_t
            data = dict[str, object](post_tf(data))
            data = dict[str, object](invert_tf(data))
            data["pred"] = torch.nan_to_num(cast(TorchTensorLike, data["pred"]), nan=255.0)
            output = root / case_name
            mt.SaveImaged(
                keys="pred",
                output_dir=str(output),
                output_postfix="mask",
                output_ext=".nii.gz",
                separate_folder=False,
                resample=False,
                output_dtype=np.float32,
                print_log=False,
            )(data)
            saved = nib.load(output / f"{case_name}_mask.nii.gz")
            arrays.update(
                {
                    f"{case_name}::nifti": raw,
                    f"{case_name}::mask_data": np.asarray(saved.dataobj),
                    f"{case_name}::mask_affine": saved.affine,
                    f"{case_name}::mask_codes": np.asarray(
                        [saved.header["qform_code"], saved.header["sform_code"]]
                    ),
                    f"{case_name}::mask_header": np.frombuffer(
                        saved.header.binaryblock, dtype=np.uint8
                    ),
                }
            )
            case["preprocessed_shape"] = list(img_tensor[None].shape)
            case["padded_shape"] = [
                max(size, width) for size, width in zip(img_tensor.shape[1:], roi, strict=True)
            ]
            case["patch_count"] = 2 if case["padded_shape"][0] > roi[0] else 1
    output_name = "medmlx_ctmr_segment" if args.ctmr else "medmlx_segment"
    save_archive(args.references / f"{output_name}.npz", arrays)
    save_archive(fixture_path, {"metadata": encode_json(info)})


if __name__ == "__main__":
    main()
