"""Low-level readers/writers: whitespace tables (incl. PLUMED headers) and xyz frame slicing.

Nothing here mutates raw inputs; files are opened read-only for reading.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np


def parse_plumed_fields(path: str | os.PathLike[str]) -> list[str] | None:
    """Return PLUMED column names from a ``#! FIELDS a b c`` header, or None if absent.

    PLUMED COLVAR/fes files start with e.g. ``#! FIELDS time cv1 cv2 ...``.  We read only
    the first such line.  Returns the field names (without the ``#! FIELDS`` tokens).
    """
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#! FIELDS"):
                return s.split()[2:]
            if not s.startswith("#"):
                # data began without a FIELDS header
                return None
    return None


def read_whitespace_table(path: str | os.PathLike[str], *, comment: str = "#") -> np.ndarray:
    """Read a whitespace-delimited numeric table, skipping comment/blank lines.

    Handles PLUMED files (``#! FIELDS ...`` and ``#`` comment lines) and plain
    ``sum_hills`` grids.  Returns a 2-D float64 array.  Raises ``ValueError`` if the file
    has no numeric rows or ragged rows.
    """
    rows: list[list[float]] = []
    width: int | None = None
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s or s.startswith(comment):
                continue
            parts = s.split()
            try:
                vals = [float(p) for p in parts]
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: non-numeric row: {s!r}") from exc
            if width is None:
                width = len(vals)
            elif len(vals) != width:
                raise ValueError(
                    f"{path}:{lineno}: ragged row (got {len(vals)} cols, expected {width})"
                )
            rows.append(vals)
    if not rows:
        raise ValueError(f"{path}: no numeric data rows found.")
    return np.asarray(rows, dtype=np.float64)


def write_grid_for_mepsand(
    coords: np.ndarray, energy: np.ndarray, path: str | os.PathLike[str]
) -> Path:
    """Write a coords+energy grid as a whitespace table MEPSAnd's ``surface_handler`` can read.

    ``coords`` is (N, ndim); ``energy`` is (N,).  No header, no error column.
    """
    coords = np.atleast_2d(coords)
    out = np.column_stack([coords, np.asarray(energy).reshape(-1, 1)])
    np.savetxt(path, out, fmt="%.10g")
    return Path(path)


def count_xyz_frames(path: str | os.PathLike[str], n_atoms: int) -> int:
    """Count frames in a plain XYZ trajectory of fixed ``n_atoms`` (block = n_atoms+2 lines).

    Validates that the total line count is an exact multiple of the block size.
    """
    block = n_atoms + 2
    n_lines = 0
    with open(path) as fh:
        for _ in fh:
            n_lines += 1
    if n_lines % block != 0:
        raise ValueError(
            f"{path}: {n_lines} lines is not a multiple of block size {block} "
            f"(n_atoms+2 with n_atoms={n_atoms}); is n_atoms correct / file complete?"
        )
    return n_lines // block


def read_xyz_frame(path: str | os.PathLike[str], block_index: int, n_atoms: int) -> str:
    """Return the verbatim text (including trailing newline) of one XYZ frame.

    ``block_index`` is 0-based.  Validates the atom-count line equals ``n_atoms`` to guard
    against concatenated or variable-atom files.  Coordinates are copied byte-for-byte;
    nothing is reformatted.
    """
    block = n_atoms + 2
    start = block_index * block
    lines: list[str] = []
    with open(path) as fh:
        for i, line in enumerate(fh):
            if i < start:
                continue
            if i >= start + block:
                break
            lines.append(line)
    if len(lines) != block:
        raise IndexError(
            f"{path}: frame block {block_index} out of range "
            f"(only {len(lines)} of {block} lines available)."
        )
    try:
        declared = int(lines[0].strip().split()[0])
    except (ValueError, IndexError) as exc:
        raise ValueError(
            f"{path}: frame {block_index} first line is not an atom count: {lines[0]!r}"
        ) from exc
    if declared != n_atoms:
        raise ValueError(
            f"{path}: frame {block_index} declares {declared} atoms, expected {n_atoms}."
        )
    text = "".join(lines)
    if not text.endswith("\n"):
        text += "\n"
    return text


# key=value tokens in an extxyz comment line, e.g.  E=-5.612  time=10.0  i=10
_EXTXYZ_KV = re.compile(r"(\w+)\s*=\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?)")


def read_extxyz_frame_metadata(path: str | os.PathLike[str], n_atoms: int) -> dict[str, np.ndarray]:
    """Parse per-frame scalars from the comment (2nd) line of each extxyz frame.

    Streams only the comment line of every ``(n_atoms+2)``-line block and extracts numeric
    ``key=value`` tokens (e.g. CP2K's ``i=<step> time=<t> E=<energy_eV>``).  Returns a dict of
    equal-length arrays, one per key seen on the *first* frame (``frame_index`` always included).
    Missing values on a later frame are filled with NaN.  Does not interpret units.
    """
    block = n_atoms + 2
    keys: list[str] | None = None
    records: list[dict[str, float]] = []
    with open(path) as fh:
        for i, line in enumerate(fh):
            if i % block != 1:  # comment line is the 2nd line of each block
                continue
            found = {k: float(v) for k, v in _EXTXYZ_KV.findall(line)}
            if keys is None:
                keys = list(found.keys())
            records.append(found)
    out: dict[str, np.ndarray] = {"frame_index": np.arange(len(records), dtype=np.int64)}
    for k in keys or []:
        out[k] = np.array([rec.get(k, np.nan) for rec in records], dtype=np.float64)
    return out
