"""FES loading and the MEPSAnd-backed network wrapper.

``load_fes`` reads a PLUMED ``sum_hills``-style grid (``CV1 ... CVn energy [error]``), strips an
optional trailing error column *before* MEPSAnd sees it, validates it, and records provenance.

``FESNetwork`` wraps MEPSAnd's ``surface_handler`` + ``propagation_handler``.  Because the
high-level ``surface_handler`` convenience methods have fragile type guards (e.g.
``select_origin_by_range`` compares a type to the string ``'numpy.ndarray'`` and is a no-op), we
load through ``surface_handler`` but drive ``surface_handler.propagation`` directly.
"""

from __future__ import annotations

import contextlib
import io as _io
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import io as au_io
from ._mepsand_loader import load_mepsand
from .utils import sha256_file


@dataclass(frozen=True)
class FESGrid:
    """A parsed free-energy surface grid."""

    coords: np.ndarray  # (N, ndim) float64
    energy: np.ndarray  # (N,) float64  (possibly shifted so min == 0)
    cv_names: tuple[str, ...]
    source_path: Path
    source_sha256: str
    error: np.ndarray | None = None  # optional per-point error column, kept separate
    energy_shift: float = 0.0  # value subtracted from raw energy (for provenance)

    @property
    def ndim(self) -> int:
        return self.coords.shape[1]

    @property
    def n_points(self) -> int:
        return self.coords.shape[0]


def load_fes(
    path: str | os.PathLike[str],
    *,
    cv_names: list[str] | tuple[str, ...] | None = None,
    has_error_column: bool = False,
    energy_offset: str | float = "min",
    coarsen: int = 1,
) -> FESGrid:
    """Read a sum_hills grid file into an :class:`FESGrid`.

    Columns are ``CV1 ... CVn energy`` and, if ``has_error_column``, a trailing error column
    that is split off and stored separately (never handed to MEPSAnd, which would treat it as
    an extra coordinate).  Validates numeric/finite values and no duplicate coordinate rows.

    ``energy_offset``: ``"min"`` shifts so the minimum energy is 0; ``"none"`` leaves as-is; a
    float subtracts that constant.

    ``coarsen`` > 1 keeps every ``coarsen``-th unique value along each CV axis (a speed/memory
    fallback for very large grids).  The full-resolution axis endpoints are always retained.
    """
    path = Path(path)
    table = au_io.read_whitespace_table(path)
    if has_error_column:
        if table.shape[1] < 3:
            raise ValueError(f"{path}: has_error_column set but only {table.shape[1]} columns.")
        error = table[:, -1].copy()
        table = table[:, :-1]
    else:
        error = None

    if table.shape[1] < 2:
        raise ValueError(f"{path}: need at least 1 CV column + energy (got {table.shape[1]}).")
    coords = table[:, :-1].astype(np.float64)
    energy = table[:, -1].astype(np.float64)

    if not np.all(np.isfinite(coords)) or not np.all(np.isfinite(energy)):
        raise ValueError(f"{path}: FES contains non-finite (NaN/inf) values.")

    if coarsen and coarsen > 1:
        keep = np.ones(coords.shape[0], dtype=bool)
        for d in range(coords.shape[1]):
            axis = np.unique(coords[:, d])
            kept_vals = set(axis[::coarsen].tolist()) | {axis[-1]}
            keep &= np.isin(coords[:, d], list(kept_vals))
        coords = coords[keep]
        energy = energy[keep]
        if error is not None:
            error = error[keep]

    _, counts = np.unique(coords, axis=0, return_counts=True)
    if np.any(counts > 1):
        n_dup = int(np.sum(counts > 1))
        raise ValueError(
            f"{path}: {n_dup} duplicate coordinate row(s); MEPSAnd requires unique grid points."
        )

    ndim = coords.shape[1]
    if cv_names is None:
        cv_names = tuple(f"CV{i + 1}" for i in range(ndim))
    else:
        cv_names = tuple(cv_names)
    if len(cv_names) != ndim:
        raise ValueError(f"{path}: {len(cv_names)} cv_names for {ndim} coordinate columns.")

    shift = 0.0
    if energy_offset == "min":
        shift = float(np.min(energy))
    elif energy_offset in ("none", None):
        shift = 0.0
    else:
        shift = float(energy_offset)
    energy = energy - shift

    return FESGrid(
        coords=coords,
        energy=energy,
        cv_names=cv_names,
        source_path=path,
        source_sha256=sha256_file(path),
        error=error,
        energy_shift=shift,
    )


@dataclass
class FESNetwork:
    """MEPSAnd network built from an :class:`FESGrid`.

    Loads via ``surface_handler`` (checking ``.good``) and exposes ``.propagation`` plus tidy
    accessors.  Set ``periodicity`` (one value per CV, 0 = non-periodic) to enable periodic CVs.
    """

    grid: FESGrid
    diagonals: bool = False
    assume_grid: bool = True
    periodicity: tuple[float, ...] | None = None
    _sh: object = field(default=None, repr=False, init=False)

    def __post_init__(self) -> None:
        m = load_mepsand()
        # MEPSAnd reads from a file; write coords+energy (no error col) to a scratch file.
        tmp = tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False)
        tmp.close()
        try:
            au_io.write_grid_for_mepsand(self.grid.coords, self.grid.energy, tmp.name)
            buf = _io.StringIO()
            with contextlib.redirect_stdout(buf):
                sh = m.surface_handler(
                    tmp.name, diagonals=self.diagonals, assume_grid=self.assume_grid
                )
        finally:
            os.unlink(tmp.name)
        if not getattr(sh, "good", False):
            raise ValueError(
                "MEPSAnd rejected the surface (parse error or coordinate redundancy). "
                "Check that the grid is a complete, regular Cartesian product with unique rows."
            )
        if self.periodicity is not None:
            per = np.asarray(self.periodicity, dtype=np.float64)
            if per.shape[0] != self.grid.ndim:
                raise ValueError(
                    f"periodicity has {per.shape[0]} entries for {self.grid.ndim} CVs."
                )
            sh.connectivity.periodicity = per
        self._sh = sh
        self._build_network()

    def _build_network(self) -> None:
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.propagation.get_gnw()

    @property
    def surface(self):
        return self._sh

    @property
    def propagation(self):
        return self._sh.propagation

    # --- tidy accessors -------------------------------------------------------------
    def _cluster_rows(self, cluster_indices) -> pd.DataFrame:
        prop = self.propagation
        recs = []
        for ci in cluster_indices:
            gp = int(prop.select_point_by_minimum_id(int(ci)))
            row = {"cluster_id": int(ci), "grid_index": gp}
            for d, name in enumerate(self.grid.cv_names):
                row[name] = float(prop.coords[gp][d])
            row["energy"] = float(prop.energy[gp])
            recs.append(row)
        return pd.DataFrame(recs)

    def minima(self) -> pd.DataFrame:
        return self._cluster_rows(self.propagation.gnw_minimum_clusters_indices)

    def barriers(self) -> pd.DataFrame:
        """All inter-basin saddle/barrier clusters (global), one representative point each."""
        return self._cluster_rows(self.propagation.gnw_barrier_clusters_indices)

    def nearest_minimum_id(self, cv_point) -> int:
        """Cluster id of the minimum whose representative point is nearest ``cv_point``.

        Uses periodic minimum-image distance when periodicity is set.
        """
        prop = self.propagation
        cv = np.asarray(cv_point, dtype=np.float64)
        if cv.shape[0] != self.grid.ndim:
            raise ValueError(f"cv_point has {cv.shape[0]} dims for {self.grid.ndim}-D FES.")
        per = getattr(prop.connectivity, "periodicity", None)
        best_id, best_d = -1, np.inf
        for ci in prop.gnw_minimum_clusters_indices:
            gp = int(prop.select_point_by_minimum_id(int(ci)))
            d = _cv_distance(prop.coords[gp], cv, per)
            if d < best_d:
                best_d, best_id = d, int(ci)
        return best_id

    def select_basin(
        self,
        *,
        min_id: int | None = None,
        cv_point=None,
        cv_box=None,
    ) -> int:
        """Resolve a basin spec to a minimum cluster id.

        Exactly one of ``min_id`` / ``cv_point`` / ``cv_box`` must be given.  ``cv_box`` is a
        ``(ndim, 2)`` [low, high] range; the lowest-energy minimum inside it is chosen.
        """
        given = [x is not None for x in (min_id, cv_point, cv_box)]
        if sum(given) != 1:
            raise ValueError("select_basin: give exactly one of min_id / cv_point / cv_box.")
        if min_id is not None:
            valid = set(int(i) for i in self.propagation.gnw_minimum_clusters_indices)
            if int(min_id) not in valid:
                raise ValueError(
                    f"min_id {min_id} is not a minimum cluster id; valid: {sorted(valid)}"
                )
            return int(min_id)
        if cv_point is not None:
            return self.nearest_minimum_id(cv_point)
        box = np.asarray(cv_box, dtype=np.float64)
        if box.shape != (self.grid.ndim, 2):
            raise ValueError(f"cv_box must be shape ({self.grid.ndim}, 2), got {box.shape}.")
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            gp = int(self.propagation.select_minima_in_range(box))
        if gp < 0:
            raise ValueError(f"No minimum found inside cv_box {box.tolist()}.")
        return int(self.propagation.gnw_minimum_clusters_location[gp])


def _cv_distance(a, b, periodicity=None) -> float:
    """Euclidean CV distance with optional per-dim minimum-image wrapping."""
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if periodicity is not None:
        per = np.asarray(periodicity, dtype=np.float64)
        for d in range(delta.shape[0]):
            if d < per.shape[0] and per[d] > 0:
                delta[d] -= np.round(delta[d] / per[d]) * per[d]
    return float(np.linalg.norm(delta))
