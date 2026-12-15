"""FP32 VISTA3D automatic encoder and class head in MLX, with NCDHW tensors."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from math import prod
from typing import TYPE_CHECKING, Literal, cast

from medmlx_core.group_norm import group_norm_affine, native_group_norm, native_group_norm_eligible
from medmlx_core.nax_conv import (
    PackActivation,
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
    nax_eligible,
)
from medmlx_core.precision import Float32Operators
from medmlx_core.small_channel_conv import small_channel_conv3d, small_channel_conv3d_eligible
from medmlx_core.typing import MlxRuntime

from mlx_segment_ct._types import ArrayValue, Precision

if TYPE_CHECKING:
    from mlx.core import array

    from mlx_segment_ct._types import ArrayBoundary

from mlx_segment_ct.activations import Gelu
from mlx_segment_ct.instance_norm import InstanceNorm
from mlx_segment_ct.mlx_upsample import AutomaticUpsample
from mlx_segment_ct.projections import Projections

BLOCKS_DOWN = (1, 2, 2, 4, 4)
FEATURES = 48
CLASS_BLOCK_SIZE = 64


class FeatureModel:
    """Shared SegResNetDS2 encoder with one explicitly selected decoder branch.

    Tensors are float32 NCDHW. ``branch`` is ``up_layers_auto`` for the automatic
    decoder or ``up_layers`` for the point decoder.
    """

    def __init__(
        self,
        weights: Mapping[str, array],
        *,
        mx: MlxRuntime,
        branch: str,
        precision: Precision = "source-fp32",
    ):
        """Initialize the native shared feature graph and its selected branch."""
        if precision not in ("source-fp32", "fast-fp32", "fast-fp16"):
            raise ValueError(f"Unknown VISTA3D precision {precision!r}")
        self.weights = weights
        self.mx = mx
        self.branch = branch
        self.precision: Precision = precision
        self._use_nax = precision != "source-fp32" and nax_available(mx)
        self._packed_cache = PackedWeightCache()
        self._ones: dict[int, array] = {}
        self._zero_biases: dict[int, array] = {}
        self.upsamples = {
            stage: AutomaticUpsample(
                weights[f"image_encoder.{branch}.{stage}.upsample.deconv.weight"], mx=mx
            )
            for stage in range(4)
        }
        self.operators = Float32Operators(mx, 1, 1e-5)
        self.instance_norm = InstanceNorm(mx)
        self.gelu = Gelu(mx)
        self.projections = Projections(mx)

    def _ones_weight(self, channels: int) -> array:
        weight = self._ones.get(channels)
        if weight is None:
            weight = self.mx.ones((channels,), dtype=self.mx.float32)
            self._ones[channels] = weight
        return weight

    def _zero_bias(self, channels: int) -> array:
        bias = self._zero_biases.get(channels)
        if bias is None:
            bias = self.mx.zeros((channels,), dtype=self.mx.float32)
            self._zero_biases[channels] = bias
        return bias

    def _nax_conv(
        self,
        x: array,
        prefix: str,
        *,
        stride: int = 1,
        affine: array | None = None,
        activation: PackActivation = "none",
        leaky_slope: float = 0.01,
        residual: array | None = None,
        cast_output_fp32: bool = True,
    ) -> array:
        weight = self.weights[f"{prefix}.weight"]
        bias = self.weights.get(f"{prefix}.bias")
        if bias is None:
            bias = self._zero_bias(int(weight.shape[0]))
        if self.precision == "fast-fp16":
            x_in = x if x.dtype == self.mx.float16 else x.astype(self.mx.float16)
            res_in = (
                None
                if residual is None
                else (
                    residual
                    if residual.dtype == self.mx.float16
                    else residual.astype(self.mx.float16)
                )
            )
            packed = self._packed_cache.get(
                weight, layout="ncdhw", dtype=self.mx.float16, mx=self.mx
            )
            out = nax_conv3d(
                x_in,
                packed,
                bias,
                layout="ncdhw",
                stride=stride,
                affine=affine,
                activation=activation,
                leaky_slope=leaky_slope,
                residual=res_in,
                mx=self.mx,
            )
            return out.astype(self.mx.float32) if cast_output_fp32 else out
        packed = self._packed_cache.get(weight, layout="ncdhw", mx=self.mx)
        return nax_conv3d(
            x,
            packed,
            bias,
            layout="ncdhw",
            stride=stride,
            affine=affine,
            activation=activation,
            leaky_slope=leaky_slope,
            residual=residual,
            mx=self.mx,
        )

    def validate_image(self, image: ArrayValue) -> None:
        """Raise ``ValueError`` unless ``image`` is one float32 ``(1, 1, D, H, W)`` volume.

        Every spatial size must be divisible by 16 (four stride-2 stages), and the
        deepest level must hold more than one voxel because InstanceNorm needs it.
        """
        if (
            image.ndim != 5
            or image.shape[:2] != (1, 1)
            or image.dtype != self.mx.float32
            or any(size % 16 for size in image.shape[2:])
        ):
            raise ValueError("NV MLX requires one FP32 NCDHW image divisible by 16")
        if prod(size // 16 for size in image.shape[2:]) <= 1:
            raise ValueError("VISTA3D InstanceNorm requires more than one deepest spatial voxel")

    def encode(self, image: array) -> array:
        """Run encoder and selected decoder; returns ``(1, 48, D, H, W)`` features."""
        return self.decode_features(self.trunk(image))

    def trunk(self, image: array) -> tuple[array, ...]:
        """Return four encoder skips and its deepest feature map in source axis order."""
        self.validate_image(image)
        x = self.conv(image, "image_encoder.encoder.conv_init")
        keep_fp16 = self._use_nax and self.precision == "fast-fp16"
        if keep_fp16:
            x = x.astype(self.mx.float16)
        skips: list[array] = []
        for stage, count in enumerate(BLOCKS_DOWN):
            prefix = f"image_encoder.encoder.layers.{stage}"
            for block in range(count):
                x = self.residual(
                    x, f"{prefix}.blocks.{block}", cast_output_fp32=not keep_fp16
                )
                # Start evaluating each block so the lazy graph stays short.
                self.mx.async_eval(x)
            if stage < 4:
                skips.append(x)
                x = self.conv(
                    x, f"{prefix}.downsample", stride=2, cast_output_fp32=not keep_fp16
                )
        return (*skips, x)

    def decode_features(self, pyramid: tuple[array, ...]) -> array:
        """Decode a shared trunk pyramid using this model's own upsampling branch."""
        x = pyramid[-1]
        if x.dtype != self.mx.float32:
            x = x.astype(self.mx.float32)
        skips = list(pyramid[:-1])
        # Standalone calls can release consumed skips; joint inference retains
        # its own pyramid only until the second branch has consumed it.
        del pyramid
        for stage in range(4):
            prefix = f"image_encoder.{self.branch}.{stage}"
            skip = skips.pop()
            if skip.dtype != self.mx.float32:
                skip = skip.astype(self.mx.float32)
            x = self.upsamples[stage](x, skip=skip)
            del skip
            x = self.residual(x, f"{prefix}.blocks.0")
            if stage >= 2:
                self.mx.eval(x)
        prefix = f"image_encoder.{self.branch}.3.head"
        return self.projections(
            x, self.weights[f"{prefix}.weight"], self.weights[f"{prefix}.bias"], linear=False
        )

    def residual(self, x: array, prefix: str, *, cast_output_fp32: bool = True) -> array:
        """Pre-activation residual block: (InstanceNorm, ReLU, conv) twice, added to ``x``."""
        if self._use_nax:
            channels = int(x.shape[1])
            spatial = (int(x.shape[2]), int(x.shape[3]), int(x.shape[4]))
            dtype_bits = 16 if self.precision == "fast-fp16" else 32
            if native_group_norm_eligible(x, channels) and nax_conv3d_beneficial(
                spatial, channels, channels, fused=True, dtype_bits=dtype_bits
            ):
                x_in = (
                    x if x.dtype == self.mx.float16 else x.astype(self.mx.float16)
                ) if self.precision == "fast-fp16" else x
                x_contig = self.mx.contiguous(x_in)
                affine1 = group_norm_affine(
                    x_contig,
                    self.weights[f"{prefix}.norm1.weight"],
                    self.weights[f"{prefix}.norm1.bias"],
                    groups=channels,
                    eps=1e-5,
                    mx=self.mx,
                )
                y = self._nax_conv(
                    x_contig,
                    f"{prefix}.conv1",
                    affine=affine1,
                    activation="relu",
                    cast_output_fp32=False,
                )
                affine2 = group_norm_affine(
                    y,
                    self.weights[f"{prefix}.norm2.weight"],
                    self.weights[f"{prefix}.norm2.bias"],
                    groups=channels,
                    eps=1e-5,
                    mx=self.mx,
                )
                return self._nax_conv(
                    y,
                    f"{prefix}.conv2",
                    affine=affine2,
                    activation="relu",
                    residual=x_contig,
                    cast_output_fp32=cast_output_fp32,
                )
        x_fp32 = x if x.dtype == self.mx.float32 else x.astype(self.mx.float32)
        # Let the affine write the halo once instead of checking bounds at
        # every convolution tap. Keep the NAX convolution's own padding.
        padded = not self._use_nax
        padding = 0 if padded else 1
        y = self.norm(x_fp32, f"{prefix}.norm1", activation="relu", padded=padded)
        y = self.conv(y, f"{prefix}.conv1", padding=padding)
        y = self.norm(y, f"{prefix}.norm2", activation="relu", padded=padded)
        y = self.conv(y, f"{prefix}.conv2", padding=padding)
        out = x_fp32 + y
        return (
            out.astype(self.mx.float16)
            if not cast_output_fp32 and self.precision == "fast-fp16"
            else out
        )

    def image_mapping(self, x: array, prefix: str, *, cast_output_fp32: bool = True) -> array:
        """Two convs, each followed by a parameter-free InstanceNorm and leaky ReLU; ``x`` is
        added after the second norm and before its activation."""
        if self._use_nax:
            channels = int(x.shape[1])
            spatial = (int(x.shape[2]), int(x.shape[3]), int(x.shape[4]))
            dtype_bits = 16 if self.precision == "fast-fp16" else 32
            if native_group_norm_eligible(x, channels) and nax_conv3d_beneficial(
                spatial, channels, channels, fused=True, dtype_bits=dtype_bits
            ):
                x_in = (
                    (x if x.dtype == self.mx.float16 else x.astype(self.mx.float16))
                    if self.precision == "fast-fp16"
                    else x
                )
                x_contig = self.mx.contiguous(x_in)
                ones = self._ones_weight(channels)
                zeros = self._zero_bias(channels)
                y = self._nax_conv(x_contig, f"{prefix}.conv1.conv", cast_output_fp32=False)
                affine1 = group_norm_affine(y, ones, zeros, groups=channels, eps=1e-5, mx=self.mx)
                z = self._nax_conv(
                    y,
                    f"{prefix}.conv2.conv",
                    affine=affine1,
                    activation="leaky_relu",
                    leaky_slope=0.01,
                    cast_output_fp32=False,
                )
                out_dtype = self.mx.float32 if cast_output_fp32 else x_contig.dtype
                return native_group_norm(
                    z,
                    ones,
                    zeros,
                    groups=channels,
                    eps=1e-5,
                    activation="leaky_relu",
                    leaky_slope=0.01,
                    residual=x_contig,
                    output_dtype=out_dtype,
                    mx=self.mx,
                )
            if nax_conv3d_beneficial(
                spatial, channels, channels, fused=False, dtype_bits=dtype_bits
            ):
                y = self.norm(
                    self._nax_conv(self.mx.contiguous(x), f"{prefix}.conv1.conv"),
                    None,
                    activation="leaky_relu",
                )
                out = self.norm(
                    self._nax_conv(self.mx.contiguous(y), f"{prefix}.conv2.conv"),
                    None,
                    activation="leaky_relu",
                    residual=x,
                )
                return (
                    out.astype(self.mx.float16)
                    if not cast_output_fp32 and self.precision == "fast-fp16"
                    else out
                )
        x_fp32 = x if x.dtype == self.mx.float32 else x.astype(self.mx.float32)
        padded = not self._use_nax
        y = self.norm(
            self.conv(x_fp32, f"{prefix}.conv1.conv"), None, activation="leaky_relu", padded=padded
        )
        out = self.norm(
            self.conv(y, f"{prefix}.conv2.conv", padding=0 if padded else 1),
            None,
            activation="leaky_relu",
            residual=x_fp32,
        )
        return (
            out.astype(self.mx.float16)
            if not cast_output_fp32 and self.precision == "fast-fp16"
            else out
        )

    def norm(
        self,
        x: array,
        prefix: str | None,
        *,
        activation: Literal["none", "relu", "leaky_relu"] = "none",
        residual: array | None = None,
        padded: bool = False,
    ) -> array:
        """Normalize NCDHW values and fuse the caller's ordered affine epilogue."""
        channels = x.shape[1]
        weight = self.weights[f"{prefix}.weight"] if prefix else self._ones_weight(channels)
        bias = self.weights[f"{prefix}.bias"] if prefix else self._zero_bias(channels)
        return self.instance_norm(
            x, weight, bias, activation=activation, residual=residual, padded=padded
        )

    def conv(
        self,
        x: array,
        prefix: str,
        *,
        padding: int = 1,
        stride: int = 1,
        cast_output_fp32: bool = True,
    ) -> array:
        """Apply a named convolution using the selected native operators."""
        weight = self.weights[f"{prefix}.weight"]
        bias = self.weights.get(f"{prefix}.bias")
        if small_channel_conv3d_eligible(x, weight, layout="ncdhw", padding=padding, stride=stride):
            out = small_channel_conv3d(x, weight, bias, layout="ncdhw", mx=self.mx)
            return (
                out.astype(self.mx.float16)
                if not cast_output_fp32 and self.precision == "fast-fp16"
                else out
            )
        if self._use_nax and padding == 1 and nax_eligible(weight, layout="ncdhw"):
            spatial = (int(x.shape[2]), int(x.shape[3]), int(x.shape[4]))
            in_channels, out_channels = int(weight.shape[1]), int(weight.shape[0])
            dtype_bits = 16 if self.precision == "fast-fp16" else 32
            if stride == 2 or nax_conv3d_beneficial(
                spatial,
                in_channels,
                out_channels,
                stride=stride,
                fused=False,
                dtype_bits=dtype_bits,
            ):
                return self._nax_conv(
                    x, prefix, stride=stride, cast_output_fp32=cast_output_fp32
                )
        x_fp32 = x if x.dtype == self.mx.float32 else x.astype(self.mx.float32)
        out = self.operators.conv(x_fp32, weight, bias, padding=padding, stride=stride)
        return (
            out.astype(self.mx.float16)
            if not cast_output_fp32 and self.precision == "fast-fp16"
            else out
        )

    def linear(self, x: array, prefix: str) -> array:
        """Apply a named dense layer and its bias."""
        return self.mx.addmm(self.weights[f"{prefix}.bias"], x, self.weights[f"{prefix}.weight"].T)


class AutomaticModel(FeatureModel):
    """The pinned SegResNetDS2 auto branch and learned class head.

    ``class_ids`` are global label IDs whose class embeddings are evaluated once at
    construction and define the output channel order.
    """

    def __init__(
        self,
        weights: Mapping[str, array],
        class_ids: Sequence[int],
        *,
        mx: MlxRuntime,
        precision: Precision = "source-fp32",
    ):
        """Initialize the automatic segmentation head for selected class IDs."""
        super().__init__(weights, mx=mx, branch="up_layers_auto", precision=precision)
        self.embedding = self.embed_classes(class_ids)
        mx.eval(self.embedding)

    def embed_classes(self, class_ids: Sequence[int]) -> array:
        """Evaluate the learned class-prompt path, including normalization and GELU."""
        embedding = self.weights["class_head.class_embeddings.weight"][
            cast("ArrayBoundary[array]", self.mx).array(class_ids)
        ]
        embedding = self.linear(embedding, "class_head.mlp.0")
        embedding = self.mx.reshape(
            self.norm(embedding[:, None, :, None, None], None), (-1, FEATURES)
        )
        embedding = self.gelu(embedding)
        return self.linear(embedding, "class_head.mlp.3")

    def linear(self, x: array, prefix: str) -> array:
        """Apply the automatic head projection for a named layer."""
        return self.projections(
            x, self.weights[f"{prefix}.weight"], self.weights[f"{prefix}.bias"], linear=True
        )

    def __call__(self, image: array, class_ids: Sequence[int] | None = None) -> array:
        """Return logits; explicit class IDs recompute prompts on this invocation.

        Omitting IDs uses the fixed prompts evaluated at construction. Comparisons
        with a runtime that accepts prompts per call must pass them here as well.

        ``image`` is float32 ``(1, 1, D, H, W)``. Class IDs index the 512-row class
        embedding table. Returns raw (pre-sigmoid) logits ``(1, len(class_ids), D, H, W)``,
        one channel per class in prompt order.
        """
        features = self.encode(image)
        return self.class_logits(features, class_ids)

    def class_logits(self, features: array, class_ids: Sequence[int] | None = None) -> array:
        """Apply the automatic class head to decoded features on their native spatial grid."""
        features = self._class_features(features)
        embedding = self.embedding if class_ids is None else self.embed_classes(class_ids)
        return self._project_classes(features, embedding)

    def logit_blocks(self, image: array) -> Iterator[array]:
        """Emit successive class blocks so stitching can release each buffer after use."""
        features = self._class_features(self.encode(image))
        # Bound the projection output while retaining every class's full FP32 contraction.
        for start in range(0, self.embedding.shape[0], CLASS_BLOCK_SIZE):
            yield self._project_classes(features, self.embedding[start : start + CLASS_BLOCK_SIZE])

    def _class_features(self, features: array) -> array:
        """Compute the two post-mapping blocks once for all class projections."""
        keep_fp16 = self._use_nax and self.precision == "fast-fp16"
        for index in range(2):
            features = self.image_mapping(
                features,
                f"class_head.image_post_mapping.{index}.layer",
                cast_output_fp32=(index == 1) or not keep_fp16,
            )
            if index == 0:
                self.mx.eval(features)
            else:
                self.mx.async_eval(features)
        return features

    def _project_classes(self, features: array, embedding: array) -> array:
        """Project a contiguous run of class embeddings over the mapped window."""
        logits = embedding @ self.mx.reshape(features, (1, FEATURES, -1))
        return self.mx.reshape(logits, (1, embedding.shape[0], *features.shape[2:]))


def required_shapes() -> dict[str, tuple[int, ...]]:
    """Checkpoint keys for exactly the automatic graph, in source tensor layouts.

    Convolution weights are Torch ``(out, in, kD, kH, kW)``; transposed-convolution
    weights are Torch ``(in, out, kD, kH, kW)``.
    """
    shapes: dict[str, tuple[int, ...]] = {
        "image_encoder.encoder.conv_init.weight": (FEATURES, 1, 3, 3, 3)
    }
    for stage, count in enumerate(BLOCKS_DOWN):
        channels = FEATURES * 2**stage
        prefix = f"image_encoder.encoder.layers.{stage}"
        for block in range(count):
            shapes.update(_residual_shapes(f"{prefix}.blocks.{block}", channels))
        if stage < 4:
            shapes[f"{prefix}.downsample.weight"] = (channels * 2, channels, 3, 3, 3)
    for stage in range(4):
        channels = FEATURES * 2 ** (3 - stage)
        prefix = f"image_encoder.up_layers_auto.{stage}"
        shapes[f"{prefix}.upsample.deconv.weight"] = (channels * 2, channels, 3, 3, 3)
        shapes.update(_residual_shapes(f"{prefix}.blocks.0", channels))
    shapes["image_encoder.up_layers_auto.3.head.weight"] = (FEATURES, FEATURES, 1, 1, 1)
    shapes["image_encoder.up_layers_auto.3.head.bias"] = (FEATURES,)
    for index in range(2):
        for conv in (1, 2):
            shapes[f"class_head.image_post_mapping.{index}.layer.conv{conv}.conv.weight"] = (
                FEATURES,
                FEATURES,
                3,
                3,
                3,
            )
    shapes["class_head.class_embeddings.weight"] = (512, FEATURES)
    for index in (0, 3):
        shapes[f"class_head.mlp.{index}.weight"] = (FEATURES, FEATURES)
        shapes[f"class_head.mlp.{index}.bias"] = (FEATURES,)
    return shapes


def _residual_shapes(prefix: str, channels: int) -> dict[str, tuple[int, ...]]:
    """Return the required tensor shapes for one residual block."""
    return {
        f"{prefix}.{name}.{kind}": shape
        for index in (1, 2)
        for name, kind, shape in (
            (f"conv{index}", "weight", (channels, channels, 3, 3, 3)),
            (f"norm{index}", "weight", (channels,)),
            (f"norm{index}", "bias", (channels,)),
        )
    }
