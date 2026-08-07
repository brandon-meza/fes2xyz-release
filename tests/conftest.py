"""Shared synthetic fixtures for the fes2xyz test-suite (all deterministic, tiny)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make the repo root importable without installation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _write_grid(path: Path, xs, ys, func) -> Path:
    rows = []
    for x in xs:
        for y in ys:
            rows.append((x, y, func(x, y)))
    np.savetxt(path, np.array(rows), fmt="%.8g")
    return path


@pytest.fixture
def double_well_fes(tmp_path) -> Path:
    """f(x,y) = (x^2 - 1)^2 + y^2. Minima (-1,0),(1,0) E=0; saddle (0,0) E=1."""
    xs = np.linspace(-1.6, 1.6, 33)  # includes -1, 0, 1
    ys = np.linspace(-1.2, 1.2, 25)  # includes 0
    return _write_grid(tmp_path / "double_well.dat", xs, ys, lambda x, y: (x * x - 1) ** 2 + y * y)


@pytest.fixture
def three_well_fes(tmp_path) -> Path:
    """g(x)=(x^3-4x)^2 has minima at x=-2,0,2; two barriers between. Add y^2."""
    xs = np.linspace(-3.0, 3.0, 61)  # includes -2, 0, 2
    ys = np.linspace(-1.0, 1.0, 21)  # includes 0
    return _write_grid(
        tmp_path / "three_well.dat", xs, ys, lambda x, y: (x**3 - 4 * x) ** 2 + y * y
    )


@pytest.fixture
def colvar_and_traj(tmp_path):
    """A COLVAR (#! FIELDS time q6 coord energy) + a matching 3-atom xyz trajectory.

    Frame i sits at cv=(0.1*i, i) with energy = -i (so lower i = lower energy). The xyz frame i
    embeds the frame index in the comment and atom coords so byte-for-byte slicing is checkable.
    """
    n = 6
    colvar = tmp_path / "COLVAR"
    lines = ["#! FIELDS time q6 coord energy\n"]
    for i in range(n):
        lines.append(f"{float(i):.4f} {0.1 * i:.4f} {float(i):.4f} {float(-i):.4f}\n")
    colvar.write_text("".join(lines))

    traj = tmp_path / "traj.xyz"
    tlines = []
    for i in range(n):
        tlines.append("3\n")
        tlines.append(f"frame {i}\n")
        tlines.append(f"Au {float(i):.6f} 0.000000 0.000000\n")
        tlines.append(f"Au {float(i) + 0.1:.6f} 0.000000 0.000000\n")
        tlines.append(f"Au {float(i) + 0.2:.6f} 0.000000 0.000000\n")
    traj.write_text("".join(tlines))
    return colvar, traj, n
