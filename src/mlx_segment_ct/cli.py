"""Command-line entry point: ``predict`` is generated from ``run``, ``labels`` is hand-written."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from importlib.metadata import version

from medmlx_core.cli import add_options, call, execute

from mlx_segment_ct.labels import CTMR_LABELS, LABELS
from mlx_segment_ct.medmlx import run

_PROG = "mlx-segment-ct"


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``predict`` or ``labels`` and return the exit status.

    ``predict`` exposes one option per ``run`` argument and prints the JSON run
    result; ``labels`` prints the released label ID-to-name table as JSON.
    """
    parser = argparse.ArgumentParser(
        prog=_PROG, description="Native VISTA-3D 3D CT and MRI segmentation on Metal"
    )
    parser.add_argument("--version", action="version", version=version(_PROG))
    subparsers = parser.add_subparsers(dest="command", required=True)
    predict = subparsers.add_parser(
        "predict", help="Segment a NIfTI CT or MRI on its original grid"
    )
    add_options(predict, run)
    labels_parser = subparsers.add_parser("labels", help="Print released global label IDs as JSON")
    labels_parser.add_argument(
        "--model",
        choices=("mlx-segment-ct", "mlx-segment-ctmr"),
        default="mlx-segment-ct",
        help="Bundle vocabulary to print (default: mlx-segment-ct)",
    )
    arguments = parser.parse_args(argv)
    if arguments.command == "labels":
        table = CTMR_LABELS if arguments.model == "mlx-segment-ctmr" else LABELS
        return execute(_PROG, lambda: dict(table))
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    return execute(_PROG, lambda: call(run, arguments))
