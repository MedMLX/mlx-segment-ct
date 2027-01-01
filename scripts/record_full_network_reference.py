"""Record seeded full MONAI VISTA3D graphs on an HCC-TACE CT crop."""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
from _reference_env import (
    MonaiImagePredictor,
    TorchTensorLike,
    default_ct_path,
    encode_json,
    monai_version_string,
    nibabel_api,
    torch_api,
)


def seeded_model(shapes: dict[str, list[int]], seed: int) -> MonaiImagePredictor:
    """Load the same reproducible parameter sequence as the native graph tests."""
    torch = torch_api()
    vista3d132 = cast(
        Callable[[], MonaiImagePredictor],
        import_module("monai.networks.nets.vista3d").vista3d132,
    )
    rng = np.random.default_rng(seed)
    model = vista3d132().eval()
    upstream = model.state_dict()
    weights: dict[str, TorchTensorLike] = {}
    for key, shape in shapes.items():
        if key not in upstream or list(upstream[key].shape) != shape:
            raise ValueError(f"Upstream parameter contract differs: {key}")
        value = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.02)
        if ".norm" in key and key.endswith(".weight"):
            value += np.float32(1)
        weights[key] = torch.from_numpy(value)
    model.load_state_dict(weights, strict=False)
    return model


def main() -> None:
    """Run the upstream encoder and automatic and point heads on real CT."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct", type=Path, default=default_ct_path())
    parser.add_argument("--references", type=Path, default=Path("work/real-reference"))
    args = parser.parse_args()
    monai_version = monai_version_string()
    if monai_version != "1.6.1":
        raise RuntimeError(f"Expected MONAI 1.6.1, got {monai_version}")
    torch = torch_api()
    nib = nibabel_api()
    torch.set_num_threads(4)
    ct = np.asarray(nib.load(args.ct).dataobj, dtype=np.float32)
    crop = ct[100:116, 210:226, 55:87]
    if crop.shape != (16, 16, 32):
        raise ValueError(f"Unexpected CT crop shape {crop.shape}")
    image = np.clip(
        (crop + np.float32(963.8247715525971))
        / np.float32(1053.678477684517 + 963.8247715525971),
        0,
        1,
    )[None, None]
    fixtures = Path(__file__).resolve().parents[1] / "tests/fixtures/darwin-arm64-cpu"
    args.references.mkdir(parents=True, exist_ok=True)
    for kind in ("feature", "automatic", "point"):
        name = f"full_{kind}"
        path = fixtures / f"{name}.npz"
        with np.load(path, allow_pickle=False) as archive:
            original = dict(archive)
        info = cast(dict[str, object], json.loads(str(original["metadata"])))
        info.pop("output_parts", None)
        info.update(
            monai_version=monai_version,
            torch_version=torch.__version__,
            numpy_version=np.__version__,
            nibabel_version=nib.__version__,
        )
        weight_shapes = cast(dict[str, list[int]], info["weight_shapes"])
        model = seeded_model(weight_shapes, int(original["weight_seed"]))
        with torch.no_grad():
            if kind == "point":
                features, _ = model.image_encoder(
                    torch.from_numpy(image), with_point=True, with_label=False
                )
                positions = torch.from_numpy(original["positions"])
                points = positions * torch.tensor(image.shape[2:], dtype=torch.float32) - 0.5
                output = model.point_head(
                    features,
                    points,
                    torch.from_numpy(original["codes"]),
                    class_vector=torch.tensor([[int(original["target"])]]),
                ).numpy()
            else:
                _, features = model.image_encoder(
                    torch.from_numpy(image), with_point=False, with_label=True
                )
                output = (
                    features.numpy()
                    if kind == "feature"
                    else model.class_head(
                        features, torch.from_numpy(original["class_ids"])[:, None]
                    )[0]
                    .transpose(0, 1)
                    .numpy()
                )
        meta = {
            "source": "HCC-TACE-Seg HCC_063 contrast CT",
            "bundle_revision": "f9f5f51b589e5dc9c23c453cf5138398e4084056",
            "reference_backend": f"{platform.system().lower()}-{platform.machine()}-cpu",
            "monai_version": monai_version,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "nibabel_version": nib.__version__,
        }
        np.savez_compressed(
            args.references / f"{name}.npz",
            image=image,
            output=output,
            real_metadata=encode_json(meta),
        )
        retained = {
            key: value
            for key, value in original.items()
            if key not in {"metadata", "image", "output"}
        }
        retained["metadata"] = encode_json(info)
        np.savez_compressed(path, **retained)


if __name__ == "__main__":
    main()
