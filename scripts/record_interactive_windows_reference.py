"""Record MONAI point-window cases using HCC-TACE CT crops.

The point windows and component operations come from the pinned MONAI VISTA3D;
deterministic Torch heads expose model-boundary inputs and outputs for replay.
"""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import scipy
import torch
from _reference_env import (
    MonaiImagePredictor,
    TorchTensorLike,
    default_ct_path,
    encode_json,
    monai_version_string,
    nibabel_api,
    point_inferer_fn,
    save_archive,
    skimage_version_string,
    torch_api,
    vista_transforms,
)
from numpy.typing import ArrayLike, NDArray
from record_interactive_reference import AutomaticHead, Encoder, PointHead


class RecordedVista(torch.nn.Module):
    """Capture image patches and bounds as MONAI sends them to the model."""

    def __init__(self, records: dict[str, NDArray[np.float32] | NDArray[np.int64]]) -> None:
        super().__init__()
        vista3d = cast(
            Callable[[object, object, object], MonaiImagePredictor],
            import_module("monai.networks.nets.vista3d").VISTA3D,
        )
        self.inner = vista3d(Encoder(), AutomaticHead(records), PointHead(records))
        self.records = records
        self.calls = 0

    def forward(self, input_images: torch.Tensor, **kwargs: object) -> torch.Tensor:
        patch_coords = cast(list[list[slice]], kwargs["patch_coords"])
        windows = patch_coords[0][-3:]
        self.records[f"patch_{self.calls}"] = (
            cast(TorchTensorLike, input_images).detach().cpu().numpy().copy()
        )
        self.records[f"windows_{self.calls}"] = np.asarray(
            [[s.start, s.stop] for s in windows], dtype=np.int64
        )
        self.calls += 1
        return cast(
            torch.Tensor,
            self.inner(cast(TorchTensorLike, input_images), **kwargs),
        )


def main() -> None:
    """Regenerate the interactive window archive and preserve its prompts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct", type=Path, default=default_ct_path())
    parser.add_argument("--references", type=Path, default=Path("work/real-reference"))
    args = parser.parse_args()
    monai_version = monai_version_string()
    if monai_version != "1.6.1":
        raise RuntimeError(f"Expected MONAI 1.6.1, got {monai_version}")
    torch_rt = torch_api()
    nib = nibabel_api()
    vt = vista_transforms()
    infer_points = point_inferer_fn()
    torch_rt.set_num_threads(4)
    ct = np.asarray(nib.load(args.ct).dataobj, dtype=np.float32)
    path = (
        Path(__file__).resolve().parents[1]
        / "tests/fixtures/darwin-arm64-cpu/interactive_windows.npz"
    )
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
    arrays: dict[str, ArrayLike] = {
        "real_metadata": encode_json(
            {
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
        )
    }
    pre_tf = vt.VistaPreTransformd(keys="image", subclass=None, labels_dict=None)
    post_tf = vt.VistaPostTransformd(keys="pred")
    cases = cast(dict[str, dict[str, object]], info["cases"])
    for name, case in cases.items():
        prefix = f"{name}::"
        shape_key = prefix + "image_shape"
        shape = tuple(old[shape_key].tolist()) if shape_key in old else old[prefix + "image"].shape
        retained[shape_key] = np.asarray(shape)
        points, codes = (old[prefix + key] for key in ("points", "codes"))
        retained[prefix + "points"], retained[prefix + "codes"] = points, codes
        spatial = shape[2:]
        crop = ct[100 : 100 + spatial[0], 210 : 210 + spatial[1], 55 : 55 + spatial[2]]
        if crop.shape != spatial:
            raise ValueError(f"CT crop {crop.shape} does not match {spatial}")
        image = np.clip(
            (crop + np.float32(963.8247715525971))
            / np.float32(1053.678477684517 + 963.8247715525971),
            0,
            1,
        )[None, None]
        target = cast(int | None, case["target"])
        prompt = pre_tf(
            {
                "label_prompt": None if target is None else [target],
                "point_labels": codes[0].tolist(),
            }
        )
        effective = np.asarray([prompt["point_labels"]], dtype=np.int64)
        positions, point_codes = torch_rt.from_numpy(points), torch_rt.from_numpy(effective)
        prompt_class = None if target is None else torch_rt.tensor([[target]])
        class_vector = (
            prompt_class
            if target is not None and (target <= 132 or (effective == -1).all())
            else None
        )
        records: dict[str, NDArray[np.float32] | NDArray[np.int64]] = {}
        model = RecordedVista(records).eval()
        with torch_rt.no_grad():
            logits = infer_points(
                inputs=torch_rt.from_numpy(image),
                roi_size=case["roi"],
                predictor=model,
                point_coords=positions,
                point_labels=point_codes,
                class_vector=class_vector,
                prompt_class=prompt_class,
                transpose=True,
            )
        arrays.update({prefix + key: value for key, value in records.items()})
        arrays.update(
            {
                prefix + "image": image,
                prefix + "effective_codes": effective,
                prefix + "logits": logits.as_tensor().numpy().copy(),
            }
        )
        post = {
            "pred": logits[0].clone(),
            "points": positions,
            "point_labels": point_codes,
            "label_prompt": None if target is None else torch_rt.tensor([target]),
        }
        arrays[prefix + "labels"] = post_tf(post)["pred"].as_tensor().numpy().copy()
    args.references.mkdir(parents=True, exist_ok=True)
    save_archive(args.references / "interactive_windows.npz", arrays)
    save_archive(path, retained)


if __name__ == "__main__":
    main()
