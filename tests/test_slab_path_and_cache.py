"""Ring-reduction path choice, its reporting, and the MLX cache-limit override."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError

from mlx_segment_ct import _runner, streaming

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from medmlx_core.typing import MlxRuntime
    from mlx.core import array

    from mlx_segment_ct._types import CoordinatePredictor, RollingMetricsBuilder

GIB = 1024**3


def fake_device(max_buffer: object, *, fast: bool = True) -> object:
    """A stand-in runtime exposing only what the decision reads."""
    attrs: dict[str, object] = {"device_info": lambda: {"max_buffer_length": max_buffer}}
    if fast:
        attrs["fast"] = object()
    return SimpleNamespace(**attrs)


@pytest.mark.parametrize(
    ("slab_bytes", "limit", "expected"),
    [
        (4 * GIB, 80 * GIB, (True, "metal")),
        (4 * GIB + 1, 80 * GIB, (True, "metal")),
        (60 * GIB, 80 * GIB, (True, "metal")),
        (80 * GIB, 80 * GIB, (True, "metal")),
        (80 * GIB + 1, 80 * GIB, (False, "host:slab_exceeds_device_buffer")),
        (GIB, GIB // 2, (False, "host:slab_exceeds_device_buffer")),
        (GIB, None, (False, "host:device_buffer_limit_unavailable")),
        (GIB, 0, (False, "host:device_buffer_limit_unavailable")),
    ],
)
def test_slab_decision_follows_device_buffer_limit_not_4_gib(
    slab_bytes: int, limit: int | None, expected: tuple[bool, str]
) -> None:
    """Slabs above 4 GiB keep the Metal path while one buffer can hold them."""
    assert streaming.metal_slab_decision(fake_device(limit), slab_bytes) == expected
    assert streaming.uses_metal_slab(fake_device(limit), slab_bytes) is expected[0]


def test_slab_decision_names_every_host_reason() -> None:
    """Each non-Metal route reports why."""
    mx = fake_device(80 * GIB)
    assert streaming.metal_slab_decision(mx, 1, reduce_labels=False)[1] == "host:labels_not_reduced"
    assert streaming.metal_slab_decision(mx, 1, has_finalized=True)[1] == "host:finalized_scores"
    assert streaming.metal_slab_decision(mx, 1, has_strips=True)[1] == "host:score_strips"
    no_fast = fake_device(1, fast=False)
    assert streaming.metal_slab_decision(no_fast, 1)[1] == "host:no_metal_kernels"


def synthetic_scores(roi: Sequence[int], channels: int) -> Callable[[array, object], array]:
    """Deterministic patch predictor with distinct per-channel ramps."""
    import mlx.core as mx

    ramp = np.linspace(-0.4, 1.0, channels, dtype=np.float32)
    factors = mx.array(ramp)[None, :, None, None, None]

    def predict(patch: array, _coordinates: object) -> array:
        return mx.broadcast_to(patch, (1, channels, *roi)) * factors + patch * patch * 0.25

    return predict


def run_stream(
    mx: MlxRuntime, monkeypatch: pytest.MonkeyPatch, limit: int | None
) -> tuple[np.ndarray, RollingMetricsBuilder]:
    if limit is not None:
        monkeypatch.setattr(mx, "device_info", lambda: {"max_buffer_length": limit}, raising=False)
    rng = np.random.default_rng(3)
    inputs = rng.standard_normal((1, 1, 14, 12, 12), dtype=np.float32)
    metrics: RollingMetricsBuilder = {}
    labels = streaming.stream_scores(
        inputs,
        cast("CoordinatePredictor[array]", synthetic_scores((8, 8, 8), 4)),
        [1, 2, 3, 4],
        (8, 8, 8),
        metrics=metrics,
        mx=mx,  # type: ignore[arg-type]
        reduce_labels=True,
    )
    assert labels is not None
    return np.asarray(labels), metrics


def test_metal_and_host_paths_agree_and_report_their_path(
    mx: MlxRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same synthetic volume reduces to identical labels on both paths."""
    metal, metal_metrics = run_stream(mx, monkeypatch, None)
    assert metal_metrics.get("label_reduction_path") == "metal"
    slab = metal_metrics.get("score_slab_bytes")
    assert slab == 8 * 4 * 12 * 12 * 4
    assert metal_metrics.get("device_max_buffer_bytes") == mx.device_info()["max_buffer_length"]
    with pytest.warns(RuntimeWarning, match="exceeds the device's largest buffer"):
        host, host_metrics = run_stream(mx, monkeypatch, slab - 1)
    assert host_metrics.get("label_reduction_path") == "host:slab_exceeds_device_buffer"
    assert host_metrics.get("device_max_buffer_bytes") == slab - 1
    assert np.array_equal(metal, host)
    assert metal.dtype == host.dtype


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, 1 << 30),
        ("", 1 << 30),
        ("  ", 1 << 30),
        ("512", 512 << 20),
        ("0", 0),
        (" 2048 ", 2048 << 20),
        ("off", None),
        ("Unlimited", None),
        ("NONE", None),
    ],
)
def test_cache_limit_honors_environment(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: int | None
) -> None:
    """Parse MEDMLX_MLX_CACHE_LIMIT_MB the way medmlx_core does."""
    if value is None:
        monkeypatch.delenv("MEDMLX_MLX_CACHE_LIMIT_MB", raising=False)
    else:
        monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", value)
    assert _runner.cache_limit_bytes() == expected


@pytest.mark.parametrize("value", ["-1", "1.5", "1GiB", "١٢"])
def test_cache_limit_rejects_malformed_values(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """Invalid values fail loudly instead of falling back to the default."""
    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", value)
    with pytest.raises(InvalidInputError, match="MEDMLX_MLX_CACHE_LIMIT_MB"):
        _runner.cache_limit_bytes()
