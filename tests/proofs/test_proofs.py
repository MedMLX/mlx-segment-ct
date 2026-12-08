"""Verify Z3 SMT-LIB2 invariant proofs for upsampling, streaming, and point windows."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).parent
PROOF_FILES = sorted(PROOFS_DIR.glob("*.smt2"))


@pytest.mark.parametrize("proof_path", PROOF_FILES, ids=lambda path: path.stem)
def test_z3_proof_is_unsat(proof_path: Path) -> None:
    """Every negated invariant in the SMT-LIB2 proof must return unsat."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not found on PATH")
    result = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, f"z3 failed on {proof_path.name}: {result.stderr}"
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert lines, f"z3 produced no check-sat output for {proof_path.name}"
    assert all(line == "unsat" for line in lines), (
        f"{proof_path.name} returned non-unsat result: {lines}"
    )
