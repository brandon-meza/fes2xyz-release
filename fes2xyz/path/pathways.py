"""Stage A — minimum-energy pathway and saddle/barrier/TS extraction.

The public records produced here (:class:`SaddleRecord`) feed Stage B (structure extraction).

Saddle extraction is done without decoding MEPSAnd's internal path node encoding: for a path,
we take its ordered grid points (``gnw_paths[n][7]`` = ``unique_step_trace``) and label as
saddles the points MEPSAnd itself assigns to a barrier cluster
(``gnw_barrier_clusters_location[p] != -1``).  Consecutive points of the same barrier cluster are
collapsed to one representative point (``select_point_by_minimum_id``), preserving path order.
This matches MEPSAnd's own barrier definition (the lowest-energy ridge point between two basins).
"""

from __future__ import annotations

import contextlib
import io as _io
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..fes import FESNetwork, _cv_distance


@dataclass(frozen=True)
class SaddleRecord:
    """A point of interest on the FES to (later) map to a structure.

    ``type`` is one of ``saddle`` (barrier maximum / TS along a path), ``barrier`` (a global
    inter-basin barrier cluster, not tied to a chosen path), ``min`` (a minimum along a path),
    or ``poi`` (an arbitrary user-requested CV point).
    """

    id: str
    type: str
    cv: tuple[float, ...]
    energy: float
    source_grid_index: int
    path_index: int | None = None
    order: int | None = None
    from_min: int | None = None
    to_min: int | None = None
    cluster_id: int | None = None
    requested_cv: tuple[float, ...] | None = None
    grid_distance: float | None = None
    warning: str = ""


def _ordered_path_points(prop, n: int) -> np.ndarray:
    """Grid-point indices along path ``n``, ordered origin->target via unique_step_trace."""
    trace = prop.gnw_paths[n][7]
    pts = np.argwhere(trace != 0).flatten()
    order = np.argsort(trace[pts])
    return pts[order]


def extract_mep_saddles(
    net: FESNetwork,
    origin: int,
    target: int,
    *,
    n_alt_paths: int = 0,
    include_minima: bool = False,
) -> list[SaddleRecord]:
    """Extract saddle points along the minimum-energy path(s) between two minima.

    ``origin`` / ``target`` are minimum cluster ids (see :meth:`FESNetwork.select_basin`).
    ``n_alt_paths`` > 0 additionally returns alternative paths (path index 1..n).  Records are
    ordered by ``(path_index, order)``.  Raises ``ValueError`` if origin == target or no path
    connects them.
    """
    prop = net.propagation
    if int(origin) == int(target):
        raise ValueError("origin and target basins are identical.")

    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        prop.select_origin_by_minimum_id(int(origin))
        prop.select_target_by_minimum_id(int(target))
        prop.get_npaths(int(n_alt_paths))
    stdout = buf.getvalue()
    warn = "selecting one arbitrarily" if "arbitrarily" in stdout.lower() else ""

    if len(prop.gnw_paths) == 0:
        raise ValueError(
            f"No path found between minima {origin} and {target} "
            "(they may lie in disconnected regions of the FES)."
        )

    records: list[SaddleRecord] = []
    for p in range(len(prop.gnw_paths)):
        ordered = _ordered_path_points(prop, p)
        if ordered.size == 0:
            continue
        order_counter = 0
        prev_bar = None
        for gp in ordered:
            bar = int(prop.gnw_barrier_clusters_location[gp])
            is_min = int(prop.gnw_minimum_clusters_location[gp]) != -1
            if bar != -1:
                if bar == prev_bar:
                    continue  # same barrier cluster, already recorded
                prev_bar = bar
                rep = int(prop.select_point_by_minimum_id(bar))
                cv = tuple(float(x) for x in prop.coords[rep])
                records.append(
                    SaddleRecord(
                        id=f"mep{p}_s{order_counter}",
                        type="saddle",
                        cv=cv,
                        energy=float(prop.energy[rep]),
                        source_grid_index=rep,
                        path_index=p,
                        order=order_counter,
                        cluster_id=bar,
                        warning=warn,
                    )
                )
                order_counter += 1
            else:
                prev_bar = None
                if include_minima and is_min:
                    mid = int(prop.gnw_minimum_clusters_location[gp])
                    records.append(
                        SaddleRecord(
                            id=f"mep{p}_m{order_counter}",
                            type="min",
                            cv=tuple(float(x) for x in prop.coords[gp]),
                            energy=float(prop.energy[gp]),
                            source_grid_index=int(gp),
                            path_index=p,
                            order=order_counter,
                            cluster_id=mid,
                        )
                    )
                    order_counter += 1
    return records


def extract_all_barriers(net: FESNetwork) -> list[SaddleRecord]:
    """All inter-basin saddle/barrier clusters on the whole FES (path-independent)."""
    prop = net.propagation
    records: list[SaddleRecord] = []
    for ci in prop.gnw_barrier_clusters_indices:
        rep = int(prop.select_point_by_minimum_id(int(ci)))
        records.append(
            SaddleRecord(
                id=f"bar{int(ci)}",
                type="barrier",
                cv=tuple(float(x) for x in prop.coords[rep]),
                energy=float(prop.energy[rep]),
                source_grid_index=rep,
                cluster_id=int(ci),
            )
        )
    return records


def extract_all_minima(net: FESNetwork) -> list[SaddleRecord]:
    """All minimum clusters on the whole FES (path-independent inventory)."""
    prop = net.propagation
    records: list[SaddleRecord] = []
    for ci in prop.gnw_minimum_clusters_indices:
        rep = int(prop.select_point_by_minimum_id(int(ci)))
        records.append(
            SaddleRecord(
                id=f"min{int(ci)}",
                type="min",
                cv=tuple(float(x) for x in prop.coords[rep]),
                energy=float(prop.energy[rep]),
                source_grid_index=rep,
                cluster_id=int(ci),
            )
        )
    return records


def extract_all_maxima(net: FESNetwork) -> list[SaddleRecord]:
    """Strict local maxima of a 2-D FES grid (energy greater than every finite neighbour).

    Uses 8-connectivity on the regular grid and skips boundary cells.  Strictness means flat
    high plateaus (e.g. the unsampled sum_hills edge) yield no maxima — only genuine interior
    peaks are reported.  Returns an empty list for non-2-D surfaces.
    """
    prop = net.propagation
    if net.grid.ndim != 2:
        return []
    coords = prop.coords
    energy = prop.energy
    xs = np.unique(coords[:, 0])
    ys = np.unique(coords[:, 1])
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    nx, ny = len(xs), len(ys)
    z = np.full((nx, ny), np.nan)
    idx = np.full((nx, ny), -1, dtype=np.int64)
    for gi in range(coords.shape[0]):
        ix, iy = xi[coords[gi, 0]], yi[coords[gi, 1]]
        z[ix, iy] = energy[gi]
        idx[ix, iy] = gi
    neigh = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    records: list[SaddleRecord] = []
    k = 0
    for ix in range(1, nx - 1):
        for iy in range(1, ny - 1):
            e0 = z[ix, iy]
            if not np.isfinite(e0):
                continue
            is_max = True
            for dx, dy in neigh:
                en = z[ix + dx, iy + dy]
                if np.isfinite(en) and en >= e0:
                    is_max = False
                    break
            if is_max:
                gi = int(idx[ix, iy])
                records.append(
                    SaddleRecord(
                        id=f"max{k}",
                        type="max",
                        cv=tuple(float(v) for v in coords[gi]),
                        energy=float(energy[gi]),
                        source_grid_index=gi,
                    )
                )
                k += 1
    return records


def resolve_pois(net: FESNetwork, poi_points: Sequence[Sequence[float]]) -> list[SaddleRecord]:
    """Map arbitrary user CV points to their nearest grid point on the FES.

    Reports the nearest grid point's coords/energy and the CV-space ``grid_distance`` so the
    caller knows how far the requested point was from an actual grid node.
    """
    prop = net.propagation
    per = getattr(prop.connectivity, "periodicity", None)
    coords = prop.coords
    records: list[SaddleRecord] = []
    for k, pt in enumerate(poi_points):
        cv = np.asarray(pt, dtype=np.float64)
        if cv.shape[0] != net.grid.ndim:
            raise ValueError(f"POI {k} has {cv.shape[0]} dims for {net.grid.ndim}-D FES.")
        dists = np.array([_cv_distance(coords[i], cv, per) for i in range(coords.shape[0])])
        gp = int(np.argmin(dists))
        records.append(
            SaddleRecord(
                id=f"poi{k}",
                type="poi",
                cv=tuple(float(x) for x in coords[gp]),
                energy=float(prop.energy[gp]),
                source_grid_index=gp,
                requested_cv=tuple(float(x) for x in cv),
                grid_distance=float(dists[gp]),
            )
        )
    return records


_CSV_COLUMNS = [
    "id",
    "type",
    "path_index",
    "order",
    "energy",
    "source_grid_index",
    "cluster_id",
    "from_min",
    "to_min",
    "grid_distance",
    "warning",
]


def records_to_dataframe(records: list[SaddleRecord], cv_names: Sequence[str]) -> pd.DataFrame:
    """Tidy dataframe: id, type, one column per CV, energy, provenance columns."""
    rows = []
    for r in records:
        row: dict[str, object] = {"id": r.id, "type": r.type}
        for name, val in zip(cv_names, r.cv, strict=True):
            row[name] = val
        if r.requested_cv is not None:
            for name, val in zip(cv_names, r.requested_cv, strict=True):
                row[f"requested_{name}"] = val
        row.update(
            {
                "energy": r.energy,
                "source_grid_index": r.source_grid_index,
                "path_index": r.path_index,
                "order": r.order,
                "cluster_id": r.cluster_id,
                "from_min": r.from_min,
                "to_min": r.to_min,
                "grid_distance": r.grid_distance,
                "warning": r.warning,
            }
        )
        rows.append(row)
    df = pd.DataFrame(rows)
    # stable column order: id, type, CVs, requested_CVs, then the rest
    cv_cols = list(cv_names)
    req_cols = [f"requested_{n}" for n in cv_names if f"requested_{n}" in df.columns]
    tail = [c for c in _CSV_COLUMNS if c in df.columns and c not in ("id", "type")]
    ordered = ["id", "type", *cv_cols, *req_cols, *tail]
    ordered += [c for c in df.columns if c not in ordered]
    return df[ordered]


def to_tidy_csv(
    records: list[SaddleRecord], path: str | os.PathLike[str], cv_names: Sequence[str]
) -> Path:
    """Write the records as a tidy CSV and return the path."""
    df = records_to_dataframe(records, cv_names)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return Path(path)


# --------------------------------------------------------------------------------------
# Multi-waypoint reaction pathway
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Waypoint:
    """A resolved pathway waypoint."""

    label: str  # e.g. "min3" or "wp1"
    grid_index: int
    kind: str  # "minimum" | "point"
    cluster_id: int | None
    cv: tuple[float, ...]
    energy: float


@dataclass
class Pathway:
    """A chained minimum-energy path through an ordered list of waypoints."""

    waypoints: list[Waypoint]
    grid_indices: np.ndarray  # ordered grid points along the whole path
    reaction_coord: np.ndarray  # cumulative CV(-scaled) arc length
    reaction_coord_norm: np.ndarray  # normalized 0..1
    energy: np.ndarray  # energy along the path
    segment: np.ndarray  # segment id per path point (0..n_wp-2)
    cv: np.ndarray  # (n_path, ndim) CV coordinates along the path
    records: list[SaddleRecord]  # waypoint minima + saddles (feed Stage B)
    cv_names: tuple[str, ...]

    def profile_dataframe(self) -> pd.DataFrame:
        cols = {
            "reaction_coord": self.reaction_coord,
            "reaction_coord_norm": self.reaction_coord_norm,
        }
        for d, name in enumerate(self.cv_names):
            cols[name] = self.cv[:, d]
        cols["energy"] = self.energy
        cols["segment"] = self.segment
        cols["grid_index"] = self.grid_indices
        return pd.DataFrame(cols)


def resolve_waypoint(net: FESNetwork, spec: dict, *, index: int) -> Waypoint:
    """Resolve a waypoint spec to a grid point.

    Spec forms: ``{min_id: N}``; ``{cv_point: [..]}`` (snaps to the nearest *minimum* by default);
    ``{cv_point: [..], snap: false}`` (nearest grid point, not necessarily a minimum).
    """
    prop = net.propagation
    if "min_id" in spec:
        cid = int(spec["min_id"])
        valid = {int(i) for i in prop.gnw_minimum_clusters_indices}
        if cid not in valid:
            raise ValueError(
                f"waypoint {index}: min_id {cid} not a minimum cluster; valid {sorted(valid)}"
            )
        gp = int(prop.select_point_by_minimum_id(cid))
        return Waypoint(
            f"min{cid}",
            gp,
            "minimum",
            cid,
            tuple(float(x) for x in prop.coords[gp]),
            float(prop.energy[gp]),
        )
    if "cv_point" in spec:
        cv = np.asarray(spec["cv_point"], dtype=np.float64)
        if cv.shape[0] != net.grid.ndim:
            raise ValueError(
                f"waypoint {index}: cv_point has {cv.shape[0]} dims for {net.grid.ndim}-D FES."
            )
        snap = spec.get("snap", True)
        if snap:
            cid = net.nearest_minimum_id(cv)
            gp = int(prop.select_point_by_minimum_id(cid))
            return Waypoint(
                f"min{cid}",
                gp,
                "minimum",
                cid,
                tuple(float(x) for x in prop.coords[gp]),
                float(prop.energy[gp]),
            )
        per = getattr(prop.connectivity, "periodicity", None)
        dists = np.array(
            [_cv_distance(prop.coords[i], cv, per) for i in range(prop.coords.shape[0])]
        )
        gp = int(np.argmin(dists))
        return Waypoint(
            f"wp{index}",
            gp,
            "point",
            None,
            tuple(float(x) for x in prop.coords[gp]),
            float(prop.energy[gp]),
        )
    raise ValueError(f"waypoint {index}: spec must have 'min_id' or 'cv_point'; got {spec}")


def _interpolate_segment(net: FESNetwork, a: int, b: int, coord_to_index: dict) -> np.ndarray:
    """Straight-line CV-space connector between two grid points, snapped to grid nodes.

    Used when MEPSAnd finds no minimax path between the two endpoints (they drain to the same
    basin — e.g. an arbitrary within-basin waypoint).  Samples the straight segment densely enough
    to hit each intervening grid node, snaps each sample to the nearest axis values, and dedups.
    """
    coords = net.propagation.coords
    axes = [np.unique(coords[:, d]) for d in range(coords.shape[1])]
    ca, cb = coords[a], coords[b]
    # sample count ~ number of grid steps spanned on the coarsest axis
    n = 2
    for d in range(coords.shape[1]):
        step = np.min(np.diff(axes[d])) if axes[d].size > 1 else 1.0
        n = max(n, int(abs(cb[d] - ca[d]) / step) + 2)
    n = min(n, 2000)
    out: list[int] = []
    for t in np.linspace(0.0, 1.0, n):
        p = ca + t * (cb - ca)
        snapped = tuple(
            float(axes[d][int(np.argmin(np.abs(axes[d] - p[d])))]) for d in range(len(axes))
        )
        gi = coord_to_index.get(snapped)
        if gi is not None and (not out or out[-1] != gi):
            out.append(gi)
    if not out or out[0] != a:
        out.insert(0, a)
    if out[-1] != b:
        out.append(b)
    return np.asarray(out, dtype=np.int64)


def _segment_points(
    net: FESNetwork, a: int, b: int, coord_to_index: dict
) -> tuple[np.ndarray, str]:
    """Ordered grid points of the MEP between two grid indices a->b (via MEPSAnd).

    Falls back to a straight-line grid interpolation (with a warning) when MEPSAnd finds no path
    (the endpoints drain to the same basin, i.e. no barrier separates them).
    """
    prop = net.propagation
    if a == b:
        return np.array([a], dtype=np.int64), ""
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        prop.set_OT([int(a), int(b)])
        prop.get_npaths(0)
    warn = "selecting one arbitrarily" if "arbitrarily" in buf.getvalue().lower() else ""
    if len(prop.gnw_paths) == 0:
        return _interpolate_segment(net, a, b, coord_to_index), (
            "no barrier between endpoints (same basin) — used straight-line connector"
        )
    ordered = _ordered_path_points(prop, 0)
    if ordered.size == 0:
        return _interpolate_segment(net, a, b, coord_to_index), (
            "empty MEP — used straight-line connector"
        )
    # Orient origin->target: unique_step_trace is ordered from origin (a); ensure endpoints match.
    if ordered[0] != a and ordered[-1] == a:
        ordered = ordered[::-1]
    return ordered, warn


def build_pathway(net: FESNetwork, waypoint_specs: Sequence[dict], *, sigma=None) -> Pathway:
    """Chain a minimum-energy path through an ordered list of waypoint specs.

    Each consecutive pair is connected by MEPSAnd's minimax MEP; segments are concatenated with the
    shared joint dropped.  The reaction coordinate is the cumulative CV-space arc length between
    consecutive path points (optionally scaled by ``sigma`` per CV).  Saddles along the path are the
    points MEPSAnd assigns to a barrier cluster; each waypoint is emitted as a ``min`` record.
    """
    if len(waypoint_specs) < 2:
        raise ValueError("A pathway needs at least 2 waypoints.")
    prop = net.propagation
    per = getattr(prop.connectivity, "periodicity", None)
    wps = [resolve_waypoint(net, s, index=i) for i, s in enumerate(waypoint_specs)]
    coord_to_index = {
        tuple(float(x) for x in prop.coords[i]): i for i in range(prop.coords.shape[0])
    }

    ordered_all: list[int] = []
    segment_ids: list[int] = []
    warnings: list[str] = []
    for seg, (wa, wb) in enumerate(zip(wps[:-1], wps[1:], strict=True)):
        pts, warn = _segment_points(net, wa.grid_index, wb.grid_index, coord_to_index)
        if warn:
            warnings.append(f"segment {seg} ({wa.label}->{wb.label}): {warn}")
        pts_list = pts.tolist()
        if ordered_all and pts_list and ordered_all[-1] == pts_list[0]:
            pts_list = pts_list[1:]  # drop shared joint
        ordered_all.extend(pts_list)
        segment_ids.extend([seg] * len(pts_list))

    grid_indices = np.asarray(ordered_all, dtype=np.int64)
    segment = np.asarray(segment_ids, dtype=np.int64)
    cv = prop.coords[grid_indices]
    energy = prop.energy[grid_indices].astype(np.float64)

    # Reaction coordinate = cumulative (optionally sigma-scaled) CV distance between consecutive pts.
    w = None if sigma is None else 1.0 / np.asarray(sigma, dtype=np.float64)
    steps = np.zeros(grid_indices.shape[0], dtype=np.float64)
    for i in range(1, grid_indices.shape[0]):
        a = cv[i - 1].copy()
        b = cv[i].copy()
        if w is not None:
            d = _weighted_distance(a, b, w, per)
        else:
            d = _cv_distance(a, b, per)
        steps[i] = d
    reaction_coord = np.cumsum(steps)
    total = reaction_coord[-1] if reaction_coord[-1] > 0 else 1.0
    reaction_coord_norm = reaction_coord / total

    warn_str = "; ".join(warnings)
    records: list[SaddleRecord] = []
    # Waypoint minima records (in path order).
    for order_i, wp in enumerate(wps):
        records.append(
            SaddleRecord(
                id=f"wp{order_i}_{wp.label}",
                type="min" if wp.kind == "minimum" else "poi",
                cv=wp.cv,
                energy=wp.energy,
                source_grid_index=wp.grid_index,
                order=order_i,
                cluster_id=wp.cluster_id,
                warning=warn_str,
            )
        )
    # Saddle records along the path: barrier-cluster points, consecutive same-cluster collapsed.
    prev_bar = None
    s_counter = 0
    for pos in range(grid_indices.shape[0]):
        gp = int(grid_indices[pos])
        bar = int(prop.gnw_barrier_clusters_location[gp])
        if bar == -1:
            prev_bar = None
            continue
        if bar == prev_bar:
            continue
        prev_bar = bar
        rep = int(prop.select_point_by_minimum_id(bar))
        seg_id = int(segment[pos])
        records.append(
            SaddleRecord(
                id=f"path_s{s_counter}",
                type="saddle",
                cv=tuple(float(x) for x in prop.coords[rep]),
                energy=float(prop.energy[rep]),
                source_grid_index=rep,
                order=s_counter,
                cluster_id=bar,
                from_min=int(wps[seg_id].cluster_id)
                if wps[seg_id].cluster_id is not None
                else None,
                to_min=int(wps[seg_id + 1].cluster_id)
                if wps[seg_id + 1].cluster_id is not None
                else None,
                warning=warn_str,
            )
        )
        s_counter += 1

    return Pathway(
        waypoints=wps,
        grid_indices=grid_indices,
        reaction_coord=reaction_coord,
        reaction_coord_norm=reaction_coord_norm,
        energy=energy,
        segment=segment,
        cv=cv,
        records=records,
        cv_names=tuple(net.grid.cv_names),
    )


def _weighted_distance(a, b, w, periodicity=None) -> float:
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if periodicity is not None:
        per = np.asarray(periodicity, dtype=np.float64)
        for d in range(delta.shape[0]):
            if d < per.shape[0] and per[d] > 0:
                delta[d] -= np.round(delta[d] / per[d]) * per[d]
    return float(np.linalg.norm(delta * w))


def pathway_profile_to_csv(pathway: Pathway, path: str | os.PathLike[str]) -> Path:
    """Write the full-resolution reaction-coordinate profile to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathway.profile_dataframe().to_csv(path, index=False)
    return Path(path)
