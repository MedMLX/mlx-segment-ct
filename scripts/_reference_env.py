"""Typed module boundaries for reference recording scripts."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

type HostArray = NDArray[np.generic]


class NiftiHeaderApi(Protocol):
    binaryblock: bytes

    def __getitem__(self, key: str) -> object: ...
    def get_data_shape(self) -> tuple[int, ...]: ...


class NiftiImageApi(Protocol):
    shape: tuple[int, ...]
    dataobj: object
    affine: NDArray[np.float64]
    header: NiftiHeaderApi

    def set_qform(self, affine: NDArray[np.float64], code: int = ...) -> None: ...
    def set_sform(self, affine: NDArray[np.float64], code: int = ...) -> None: ...
    def set_data_dtype(self, dtype: object) -> None: ...
    def to_bytes(self) -> bytes: ...


class NiftiHeaderClass(Protocol):
    def from_fileobj(self, fileobj: object) -> NiftiHeaderApi: ...


class NiftiImageClass(Protocol):
    def __call__(
        self,
        dataobj: object,
        affine: NDArray[np.float64] | None,
        header: NiftiHeaderApi | None = ...,
    ) -> NiftiImageApi: ...
    def from_bytes(self, byte_string: bytes) -> NiftiImageApi: ...


class NibabelApi(Protocol):
    __version__: str
    Nifti1Header: NiftiHeaderClass
    Nifti1Image: NiftiImageClass

    def load(self, filename: Path | str) -> NiftiImageApi: ...
    def save(self, img: NiftiImageApi, filename: Path | str) -> None: ...


class TorchTensorLike(Protocol):
    shape: tuple[int, ...]
    dtype: object
    affine: TorchTensorLike

    def as_tensor(self) -> TorchTensorLike: ...
    def detach(self) -> TorchTensorLike: ...
    def cpu(self) -> TorchTensorLike: ...
    def clone(self) -> TorchTensorLike: ...
    def numpy(self) -> NDArray[np.float32]: ...
    def float(self) -> TorchTensorLike: ...
    def reshape(self, shape: tuple[int, ...]) -> TorchTensorLike: ...
    def transpose(self, dim0: int, dim1: int) -> TorchTensorLike: ...
    def item(self) -> float: ...
    def sum(self) -> TorchTensorLike: ...
    def mean(self) -> TorchTensorLike: ...
    def __getitem__(self, key: object) -> TorchTensorLike: ...
    def __add__(self, other: object) -> TorchTensorLike: ...
    def __sub__(self, other: object) -> TorchTensorLike: ...
    def __mul__(self, other: object) -> TorchTensorLike: ...
    def __truediv__(self, other: object) -> TorchTensorLike: ...


class TorchApi(Protocol):
    __version__: str
    float32: object

    def set_num_threads(self, threads: int) -> None: ...
    def no_grad(self) -> AbstractContextManager[None]: ...
    def from_numpy(self, ndarray: object) -> TorchTensorLike: ...
    def tensor(self, data: object, *, dtype: object = ...) -> TorchTensorLike: ...
    def arange(self, end: int, *, dtype: object = ...) -> TorchTensorLike: ...
    def meshgrid(
        self, *tensors: TorchTensorLike, indexing: str = ...
    ) -> tuple[TorchTensorLike, ...]: ...
    def nan_to_num(self, input: TorchTensorLike, *, nan: float = ...) -> TorchTensorLike: ...


class MonaiImagePredictor(Protocol):
    def eval(self) -> MonaiImagePredictor: ...
    def state_dict(self) -> Mapping[str, TorchTensorLike]: ...
    def load_state_dict(
        self, state_dict: Mapping[str, TorchTensorLike], *, strict: bool = ...
    ) -> object: ...
    def image_encoder(
        self, image: TorchTensorLike, *, with_point: bool, with_label: bool
    ) -> tuple[TorchTensorLike, TorchTensorLike]: ...
    def class_head(
        self, features: TorchTensorLike, class_vector: TorchTensorLike
    ) -> list[TorchTensorLike]: ...
    def point_head(
        self,
        features: TorchTensorLike,
        points: TorchTensorLike,
        codes: TorchTensorLike,
        *,
        class_vector: TorchTensorLike,
    ) -> TorchTensorLike: ...
    def __call__(self, image: TorchTensorLike, **kwargs: object) -> TorchTensorLike: ...


class MonaiTransformsApi(Protocol):
    Compose: Callable[[list[object]], Callable[[dict[str, object]], dict[str, TorchTensorLike]]]
    CropForegroundd: Callable[..., object]
    EnsureChannelFirstd: Callable[..., object]
    EnsureTyped: Callable[..., object]
    Invertd: Callable[..., Callable[[dict[str, object]], dict[str, TorchTensorLike]]]
    LoadImaged: Callable[..., object]
    Orientationd: Callable[..., object]
    SaveImaged: Callable[..., Callable[[dict[str, object]], object]]
    ScaleIntensityRangePercentiles: Callable[..., Callable[[TorchTensorLike], TorchTensorLike]]
    ScaleIntensityRangePercentilesd: Callable[..., object]
    ScaleIntensityRanged: Callable[..., object]
    Spacingd: Callable[..., object]


class VistaTransformsApi(Protocol):
    VistaPostTransformd: Callable[..., Callable[[Mapping[str, object]], dict[str, TorchTensorLike]]]
    VistaPreTransformd: Callable[..., Callable[[Mapping[str, object]], dict[str, list[int]]]]


def nibabel_api() -> NibabelApi:
    return cast(NibabelApi, import_module("nibabel"))


def torch_api() -> TorchApi:
    return cast(TorchApi, import_module("torch"))


def monai_transforms() -> MonaiTransformsApi:
    return cast(MonaiTransformsApi, import_module("monai.transforms"))


def vista_transforms() -> VistaTransformsApi:
    return cast(VistaTransformsApi, import_module("monai.apps.vista3d.transforms"))


def monai_version_string() -> str:
    """Return MONAI's version after checking Torch, whose quantile rounding changed in 2.14."""
    torch_version = cast(str, import_module("torch").__version__).partition("+")[0]
    if torch_version != "2.14.1":
        raise RuntimeError(f"Expected Torch 2.14.1, got {torch_version}")
    return cast(str, import_module("monai").__version__)


def skimage_version_string() -> str:
    return cast(str, import_module("skimage").__version__)


def point_inferer_fn() -> Callable[..., TorchTensorLike]:
    return cast(
        Callable[..., TorchTensorLike],
        import_module("monai.apps.vista3d.inferer").point_based_window_inferer,
    )


def default_ct_path() -> Path:
    default = Path.home() / ".cache" / "medmlx" / "test-data" / "hcc_063_ct.nii.gz"
    return Path(os.environ.get("MEDMLX_TEST_CT", str(default)))


def default_test_data_path(env_var: str, filename: str) -> Path:
    default = Path.home() / ".cache" / "medmlx" / "test-data" / filename
    return Path(os.environ.get(env_var, str(default)))


def encode_json(payload: object) -> NDArray[np.str_]:
    return np.asarray(json.dumps(payload, allow_nan=False))


def save_archive(path: Path, arrays: Mapping[str, ArrayLike]) -> None:
    cast(Callable[..., None], np.savez_compressed)(path, **arrays)
