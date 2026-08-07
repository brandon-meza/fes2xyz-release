"""Stage B — map FES points of interest to trajectory frames and extract structures.

The bridge from a saddle's (CV1, CV2, ...) to an atomic structure is a per-frame CV time series
(a PLUMED ``COLVAR``-like file) whose printing stride aligns with the trajectory dump.  We match
each :class:`~fes2xyz.path.pathways.SaddleRecord` to the nearest sampled frame(s) in CV space, then
copy those exact frames out of the CP2K ``.xyz`` trajectory verbatim.

Data integrity: a saddle with no frame within ``max_distance`` is *flagged*, never dropped and
never imputed.  Coordinates are copied byte-for-byte; nothing is reconstructed.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import io as au_io
from .path.pathways import SaddleRecord
from .utils import sha256_file


@dataclass(frozen=True)
class ColvarSeries:
    """Per-frame CV time series (the CV -> frame bridge)."""

    frame: np.ndarray  # (n_frames,) int  (row index, 0-based)
    time: np.ndarray  # (n_frames,) float
    cv: np.ndarray  # (n_frames, ndim) float
    walker_id: np.ndarray  # (n_frames,) int
    source_path: Path
    source_sha256: str
    energy: np.ndarray | None = None  # optional per-frame potential energy

    @property
    def ndim(self) -> int:
        return self.cv.shape[1]


def load_colvar(
    path: str | os.PathLike[str],
    *,
    cv_columns: Sequence[int | str],
    time_column: int | str | None = "time",
    energy_column: int | str | None = None,
    walker_id: int = 0,
    walker_size: int | None = None,
) -> ColvarSeries:
    """Read a COLVAR-like table.

    Columns may be given by 0-based integer index or, for PLUMED files carrying a
    ``#! FIELDS`` header, by field name.  ``time_column`` / ``energy_column`` may be None.

    If ``walker_size`` is given (e.g. 2500 for a multi-walker file that concatenates
    fixed-length per-walker blocks), each row is tagged ``walker_id = row // walker_size``;
    otherwise all rows get the scalar ``walker_id``.
    """
    fields = au_io.parse_plumed_fields(path)
    table = au_io.read_whitespace_table(path)

    def resolve(col: int | str) -> int:
        if isinstance(col, int):
            return col
        if fields is None:
            raise ValueError(
                f"{path}: column {col!r} requested by name but file has no '#! FIELDS' header."
            )
        if col not in fields:
            raise ValueError(f"{path}: field {col!r} not in FIELDS {fields}.")
        return fields.index(col)

    cv_idx = [resolve(c) for c in cv_columns]
    cv = table[:, cv_idx].astype(np.float64)
    n = cv.shape[0]

    if time_column is not None:
        time = table[:, resolve(time_column)].astype(np.float64)
    else:
        time = np.arange(n, dtype=np.float64)

    energy = (
        table[:, resolve(energy_column)].astype(np.float64) if energy_column is not None else None
    )

    if walker_size is not None:
        if walker_size <= 0:
            raise ValueError("walker_size must be a positive integer.")
        if n % walker_size != 0:
            raise ValueError(
                f"{path}: {n} rows is not a multiple of walker_size {walker_size}; "
                "check the per-walker block length."
            )
        walkers = np.arange(n, dtype=np.int64) // walker_size
    else:
        walkers = np.full(n, int(walker_id), dtype=np.int64)

    return ColvarSeries(
        frame=np.arange(n, dtype=np.int64),
        time=time,
        cv=cv,
        walker_id=walkers,
        source_path=Path(path),
        source_sha256=sha256_file(path),
        energy=energy,
    )


@dataclass(frozen=True)
class FrameMatch:
    """One matched (saddle, frame) pair with honest CV-space distance."""

    saddle_id: str
    frame: int
    time: float
    walker_id: int
    matched_cv: tuple[float, ...]
    cv_distance: float
    rank: int
    matched_energy: float | None
    flagged: bool


def _scaled_periodic_deltas(
    frame_cv: np.ndarray, target: np.ndarray, sigma, periodicity
) -> np.ndarray:
    """(n_frames, ndim) weighted, minimum-image deltas for a single target point."""
    delta = frame_cv - target[None, :]
    if periodicity is not None:
        per = np.asarray(periodicity, dtype=np.float64)
        for d in range(delta.shape[1]):
            if d < per.shape[0] and per[d] > 0:
                delta[:, d] -= np.round(delta[:, d] / per[d]) * per[d]
    if sigma is not None:
        w = 1.0 / np.asarray(sigma, dtype=np.float64)
        delta = delta * w[None, :]
    return delta


def match_frames(
    records: list[SaddleRecord],
    series: ColvarSeries,
    *,
    method: str = "nearest",
    k: int = 1,
    sigma: Sequence[float] | None = None,
    periodicity: Sequence[float] | None = None,
    neighborhood: float | None = None,
    max_distance: float | None = None,
) -> list[FrameMatch]:
    """Match each record to trajectory frame(s) via scaled/periodic CV-space distance.

    ``method``:
      - ``nearest``   : the single closest frame.
      - ``knn``       : the ``k`` closest frames (ranked).
      - ``min_energy``: among frames with ``cv_distance <= neighborhood``, the one with the
                        lowest per-frame potential energy (requires ``series.energy``).

    A match with ``cv_distance > max_distance`` is returned with ``flagged=True`` (never dropped).
    """
    if records and series.cv.shape[1] != len(records[0].cv):
        raise ValueError(
            f"COLVAR has {series.cv.shape[1]} CVs but records have {len(records[0].cv)}."
        )
    out: list[FrameMatch] = []
    for r in records:
        target = np.asarray(r.cv, dtype=np.float64)
        deltas = _scaled_periodic_deltas(series.cv, target, sigma, periodicity)
        dist = np.linalg.norm(deltas, axis=1)

        if method == "nearest":
            chosen = [int(np.argmin(dist))]
        elif method == "knn":
            chosen = [int(i) for i in np.argsort(dist)[: max(1, k)]]
        elif method == "min_energy":
            if series.energy is None:
                raise ValueError("method='min_energy' requires an energy column in the COLVAR.")
            if neighborhood is None:
                raise ValueError(
                    "method='min_energy' requires 'neighborhood' (CV-distance radius)."
                )
            in_ball = np.argwhere(dist <= neighborhood).flatten()
            if in_ball.size == 0:
                chosen = [int(np.argmin(dist))]  # fall back to nearest; will likely be flagged
            else:
                chosen = [int(in_ball[int(np.argmin(series.energy[in_ball]))])]
        else:
            raise ValueError(f"unknown method {method!r}; use nearest|knn|min_energy.")

        for rank, fi in enumerate(chosen):
            d = float(dist[fi])
            out.append(
                FrameMatch(
                    saddle_id=r.id,
                    frame=int(series.frame[fi]),
                    time=float(series.time[fi]),
                    walker_id=int(series.walker_id[fi]),
                    matched_cv=tuple(float(x) for x in series.cv[fi]),
                    cv_distance=d,
                    rank=rank,
                    matched_energy=(
                        float(series.energy[fi]) if series.energy is not None else None
                    ),
                    flagged=(max_distance is not None and d > max_distance),
                )
            )
    return out


def colvar_row_to_block(colvar_frame: int, *, stride: int = 1, frame0_offset: int = 0) -> int:
    """Map a COLVAR row index to a 0-based trajectory block index.

    ``block = (colvar_frame - frame0_offset) / stride`` and must be a non-negative integer.
    """
    num = colvar_frame - frame0_offset
    if num < 0 or num % stride != 0:
        raise ValueError(
            f"COLVAR frame {colvar_frame} does not align to a trajectory block "
            f"(stride={stride}, frame0_offset={frame0_offset}); computed index {num / stride}."
        )
    return num // stride


def extract_structures(
    matches: list[FrameMatch],
    traj_path: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    n_atoms: int,
    stride: int = 1,
    frame0_offset: int = 0,
    only_rank0: bool = True,
    n_colvar_rows: int | None = None,
    extxyz_metadata: bool = True,
) -> pd.DataFrame:
    """Slice matched frames out of the CP2K ``.xyz`` and write one file per match.

    Returns a manifest dataframe.  ``only_rank0`` writes just the best match per saddle (set
    False to write all knn ranks).  Files never overwrite raw inputs; ``out_dir`` is created.

    ``n_colvar_rows``: if given, assert the trajectory frame count matches it under the chosen
    ``stride``/``frame0_offset`` (guards the COLVAR-row<->frame alignment for concatenated
    multi-walker files).  ``extxyz_metadata``: also record per-frame ``i``/``time``/``E`` parsed
    from the extxyz comment line (``frame_*`` columns) when present.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_blocks = au_io.count_xyz_frames(traj_path, n_atoms)

    if n_colvar_rows is not None:
        expected = (n_colvar_rows - frame0_offset + stride - 1) // stride
        if n_blocks != expected:
            raise ValueError(
                f"Alignment guard failed: trajectory has {n_blocks} frames but COLVAR implies "
                f"{expected} (rows={n_colvar_rows}, stride={stride}, frame0_offset={frame0_offset}). "
                "COLVAR and trajectory are not 1:1 — do not trust row->frame mapping."
            )

    meta = None
    if extxyz_metadata:
        meta = au_io.read_extxyz_frame_metadata(traj_path, n_atoms)

    rows = []
    for mmatch in matches:
        if only_rank0 and mmatch.rank != 0:
            continue
        block = colvar_row_to_block(mmatch.frame, stride=stride, frame0_offset=frame0_offset)
        if block >= n_blocks:
            raise IndexError(
                f"{mmatch.saddle_id}: trajectory block {block} >= {n_blocks} available frames."
            )
        text = au_io.read_xyz_frame(traj_path, block, n_atoms)
        fname = f"{mmatch.saddle_id}_rank{mmatch.rank}.xyz"
        (out_dir / fname).write_text(text)
        row = {
            "saddle_id": mmatch.saddle_id,
            "rank": mmatch.rank,
            "colvar_frame": mmatch.frame,
            "traj_block": block,
            "time": mmatch.time,
            "walker_id": mmatch.walker_id,
            "cv_distance": mmatch.cv_distance,
            "matched_energy": mmatch.matched_energy,
            "flagged": mmatch.flagged,
            "structure_file": str(out_dir / fname),
            "traj_source": str(traj_path),
        }
        for i, val in enumerate(mmatch.matched_cv):
            row[f"matched_CV{i + 1}"] = val
        if meta is not None:
            for key, arr in meta.items():
                if key == "frame_index":
                    continue
                row[f"frame_{key}"] = float(arr[block]) if block < arr.shape[0] else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def write_manifest(manifest: pd.DataFrame, path: str | os.PathLike[str]) -> Path:
    """Write the extraction manifest CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)
    return Path(path)
