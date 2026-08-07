"""Committor / TS-validation analysis of exported shot trajectories (ASE-free, pure NumPy).

Given a set of short unbiased "shot" trajectories launched from a candidate transition state, this
classifies each shot's final structure into basin A or B and reports the committor p_B, its Wilson
confidence interval, and a quality score.  Two engine-independent classifiers are provided:

* **RMSD-to-reference** (``classify_by_rmsd``) — Kabsch-aligned RMSD of the final frame to reference
  minimum structures (e.g. min0 / min4 ``.xyz``).  Needs only structures; assumes preserved atom order
  (true for an MD trajectory of a fixed cluster).
* **CV-space** (``classify_by_cv``) — nearest reference minimum in collective-variable space, if the
  collaborator also exports the shot's final CV values (a COLVAR); optional periodic minimum image.

Nothing here runs a potential or MD.  Coordinates are read verbatim via :mod:`fes2xyz.io`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..io import count_xyz_frames, read_xyz_frame


# --------------------------------------------------------------------------------------------------
# XYZ parsing (final frame coordinates)
# --------------------------------------------------------------------------------------------------
def parse_xyz_frame_coords(text: str) -> tuple[list[str], np.ndarray]:
    """Parse one XYZ frame's text (as returned by :func:`fes2xyz.io.read_xyz_frame`).

    Returns ``(species, coords)`` with ``coords`` shape ``(n_atoms, 3)`` float64.
    """
    lines = text.splitlines()
    n = int(lines[0].split()[0])
    species: list[str] = []
    coords = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        parts = lines[2 + i].split()
        species.append(parts[0])
        coords[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return species, coords


def final_frame_coords(path: str | os.PathLike[str], n_atoms: int) -> np.ndarray:
    """Coordinates of the last frame of an xyz trajectory (shape ``(n_atoms, 3)``)."""
    n_frames = count_xyz_frames(path, n_atoms)
    _, coords = parse_xyz_frame_coords(read_xyz_frame(path, n_frames - 1, n_atoms))
    return coords


# --------------------------------------------------------------------------------------------------
# Kabsch RMSD (translation + optimal rotation removed)
# --------------------------------------------------------------------------------------------------
def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """Minimal RMSD between two point sets (same atom order) after optimal translation+rotation.

    Uses the Kabsch algorithm.  Inputs are ``(N, 3)`` arrays; returns the RMSD in the input length
    unit.  Does **not** solve atom-permutation — trajectory frames keep atom order, so none is needed.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {q.shape}")
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    h = qc.T @ pc  # covariance for rotating q onto p
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    qc_rot = qc @ rot.T
    diff = pc - qc_rot
    return float(np.sqrt((diff * diff).sum() / p.shape[0]))


# --------------------------------------------------------------------------------------------------
# Basin classification
# --------------------------------------------------------------------------------------------------
def classify_by_rmsd(
    coords: np.ndarray,
    references: dict[str, np.ndarray],
    *,
    max_rmsd: float | None = None,
    ambiguous_ratio: float = 0.9,
) -> tuple[str, dict[str, float]]:
    """Assign a structure to the nearest reference by Kabsch RMSD.

    ``references`` maps basin label -> reference coords.  Returns ``(label, rmsds)``.  Label is
    ``"unclassified"`` if the best RMSD exceeds ``max_rmsd``, or if the two best are within
    ``ambiguous_ratio`` of each other (can't tell which basin).
    """
    rmsds = {lbl: kabsch_rmsd(coords, ref) for lbl, ref in references.items()}
    order = sorted(rmsds, key=rmsds.get)
    best = order[0]
    if max_rmsd is not None and rmsds[best] > max_rmsd:
        return "unclassified", rmsds
    if len(order) > 1 and rmsds[order[1]] > 0 and rmsds[best] / rmsds[order[1]] > ambiguous_ratio:
        return "unclassified", rmsds
    return best, rmsds


def _cv_distance(a, b, periodicity=None) -> float:
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if periodicity is not None:
        per = np.asarray(periodicity, dtype=np.float64)
        for d in range(delta.shape[0]):
            if d < per.shape[0] and per[d] > 0:
                delta[d] -= np.round(delta[d] / per[d]) * per[d]
    return float(np.linalg.norm(delta))


def classify_by_cv(
    cv: np.ndarray,
    references: dict[str, np.ndarray],
    *,
    sigma=None,
    periodicity=None,
    max_distance: float | None = None,
) -> tuple[str, dict[str, float]]:
    """Assign a final CV point to the nearest reference basin CV (scaled/periodic distance)."""
    w = None if sigma is None else 1.0 / np.asarray(sigma, dtype=np.float64)

    def dist(ref):
        delta = np.asarray(cv, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
        if periodicity is not None:
            per = np.asarray(periodicity, dtype=np.float64)
            for d in range(delta.shape[0]):
                if d < per.shape[0] and per[d] > 0:
                    delta[d] -= np.round(delta[d] / per[d]) * per[d]
        if w is not None:
            delta = delta * w
        return float(np.linalg.norm(delta))

    dists = {lbl: dist(ref) for lbl, ref in references.items()}
    best = min(dists, key=dists.get)
    if max_distance is not None and dists[best] > max_distance:
        return "unclassified", dists
    return best, dists


# --------------------------------------------------------------------------------------------------
# Committor statistics
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ShotResult:
    shot_id: str
    basin: str
    detail: dict[str, float]  # per-reference rmsd or cv-distance


@dataclass(frozen=True)
class Committor:
    """Committor result for one shooting point (B = 'product' basin)."""

    basin_a: str
    basin_b: str
    n_a: int
    n_b: int
    n_unclassified: int
    p_b: float  # n_b / (n_a + n_b); NaN if none classified
    ci_low: float
    ci_high: float
    quality: float  # 1 - 2*|p_b - 0.5|  (1 = perfect TS at 0.5, 0 = fully committed)

    @property
    def n_committed(self) -> int:
        return self.n_a + self.n_b


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion k/n (default 95%)."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def committor(results: list[ShotResult], basin_a: str, basin_b: str) -> Committor:
    """Aggregate per-shot basin assignments into a committor p_B + Wilson CI + quality."""
    n_a = sum(1 for r in results if r.basin == basin_a)
    n_b = sum(1 for r in results if r.basin == basin_b)
    n_u = sum(1 for r in results if r.basin not in (basin_a, basin_b))
    n = n_a + n_b
    if n == 0:
        return Committor(
            basin_a, basin_b, n_a, n_b, n_u, float("nan"), float("nan"), float("nan"), float("nan")
        )
    p_b = n_b / n
    lo, hi = wilson_interval(n_b, n)
    quality = 1.0 - 2.0 * abs(p_b - 0.5)
    return Committor(basin_a, basin_b, n_a, n_b, n_u, p_b, lo, hi, quality)


def committor_histogram(p_values, bins: int = 11) -> dict[str, object]:
    """Histogram of committor p_B over many shooting points — the RC-quality diagnostic.

    A histogram peaked at 0.5 ⇒ the CVs are a good reaction coordinate; a **bimodal** histogram
    (peaks at 0 and 1) ⇒ the committor is not a function of the CVs (poor reaction coordinate).
    Returns the histogram plus a simple ``bimodality`` fraction (mass in the outer 0–0.2 / 0.8–1.0 bins).
    """
    p = np.asarray([v for v in p_values if not math.isnan(v)], dtype=np.float64)
    hist, edges = np.histogram(p, bins=bins, range=(0.0, 1.0))
    if p.size:
        outer = float(np.mean((p <= 0.2) | (p >= 0.8)))
    else:
        outer = float("nan")
    return {"hist": hist, "edges": edges, "n": int(p.size), "bimodality": outer}


# --------------------------------------------------------------------------------------------------
# Bisection candidates (to locate the true dividing structure)
# --------------------------------------------------------------------------------------------------
def bisection_candidates(
    coords_a: np.ndarray, coords_b: np.ndarray, fractions=(0.5,)
) -> list[np.ndarray]:
    """Linear Cartesian interpolations between two bracketing structures (after Kabsch alignment).

    A→committed-to-A structure and B→committed-to-B structure bracket the dividing surface; the
    collaborator shoots from these candidates to bisect toward p_B ≈ ½.  Returns interpolated
    coordinate arrays (B is rotated/translated onto A first so the interpolation is meaningful).
    """
    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    ac = a - a.mean(axis=0)
    bc = b - b.mean(axis=0)
    h = bc.T @ ac
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    b_on_a = bc @ rot.T
    return [(1.0 - f) * ac + f * b_on_a for f in fractions]


def write_xyz(
    coords: np.ndarray, species: list[str], path: str | os.PathLike[str], comment: str = ""
) -> Path:
    """Write a single-frame xyz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(f"{len(species)}\n{comment}\n")
        for s, (x, y, z) in zip(species, coords, strict=True):
            fh.write(f"{s} {x:.8f} {y:.8f} {z:.8f}\n")
    return path
