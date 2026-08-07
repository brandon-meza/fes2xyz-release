#!/usr/bin/env python3
"""Stage A2, part 1: build ideal reference structures and fingerprint them with PLUMED.

WHY BUILD THEM AT ALL
    Classifying motifs normally starts from QUENCHED structures, which we cannot produce -- the
    DeePMD model is not on disk. What we can do is anchor the descriptor space: place the ideal
    motifs in the same (qbar4, qbar6) plane the trajectory data lives in, and then measure how far
    the real data sits from each. "How far from ideal" is a defensible statement without a quench,
    and it is the question Garzon's result makes interesting for gold.

WHY PLUMED AND NOT A NUMPY STEINHARDT
    The per-atom qbar4/qbar6 in newcv_*.npz came from `plumed driver` with a specific switching
    function (D_0=5.5, r_0=1) and the Lechner-Dellago LOCAL_AVERAGE on top. A numpy reimplementation
    would use a different convention and the reference points would land in the wrong place -- a
    silent, plausible-looking error. The references therefore go through the SAME plumed input.

STRUCTURES
    ico55   Mackay icosahedron, 1 + 12 + (12 vertices + 30 edge atoms) = 55
    fcc55   fcc cuboctahedron, generated as the 55 lattice sites nearest a site (55 is a magic
            number for the cuboctahedron as well, so this is exact rather than a truncation)
    dec55   Ino decahedron, attempted from the 5-fold twin construction

GATES (a wrong reference is worse than no reference -- it looks plausible)
    geometry : nearest-neighbour distance within 1% of Au's 2.88 A; the expected shell counts;
               and for dec55, genuine 5-fold symmetry about its axis
    textbook : the constructed centres must reproduce the PUBLISHED raw Steinhardt values
               (Steinhardt et al., PRB 28, 784): ico q6 = 0.663 / q4 = 0.000, fcc 0.575 / 0.191.
               This is absolute rather than relative, so a wrong geometry cannot satisfy it.
               It is applied to RAW q_l -- see the RAW vs AVERAGED note below for why the
               locally averaged value is the wrong thing to gate on even though it is the
               right thing to classify on.
    A structure failing its geometry gate is EXCLUDED and reported, never shipped. dec55 currently
    fails (the wedge construction leaves atoms at 1.49 A) and is therefore absent from the
    reference set; icosahedral and fcc are the two anchors.

Outputs
    analysis_outputs/npz/reference_structures.npz
    analysis_outputs/csv/reference_structures.csv  (+ provenance)

Usage
    .venv/bin/python scripts/reference_structures.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts._dataset import OUTDIR, git_provenance, write_csv  # noqa: E402
from scripts.compute_new_cvs import INPUT, PLUMED, BOX_A  # noqa: E402

NPZDIR = REPO / "analysis_outputs" / "npz"
AU_NN = 2.88          # Au nearest-neighbour distance, A (same value melting_c1 keys its shell to)
NN_TOL = 0.01         # 1 % on the nearest-neighbour distance
CORE_CN = 10          # an atom with >= this many neighbours within 3.6 A is "core", not surface

# TWO CONVENTIONS, AND WHY BOTH ARE NEEDED
#
# The production CV (plumed.in line 23) is `Q6 SPECIES=group D_0=5.5 r_0=1`. With Au shells at
# 2.88 / 4.07 / 4.99 / 5.76 A, a switching function that is flat out to 5.5 A counts essentially
# EVERY atom of a 55-atom cluster as a neighbour. That is not a local order parameter. Measured on
# the ideal references it inverts the textbook ordering outright:
#
#            production (D_0=5.5)      first-shell        textbook (raw q_l)
#   ico55       q6 = 0.019             q6 = 0.6746        0.6633
#   fcc55       q6 = 0.135             q6 = 0.5705        0.5745
#
# Under the production convention an icosahedron looks LESS 6-fold ordered than fcc, because
# summing over a near-complete shell cancels the harmonics. So:
#   * PRODUCTION is kept because it is the space the existing trajectory data and the biased CV
#     live in -- needed to interpret what has already been computed.
#   * LOCAL is what a motif classifier has to use, and it reproduces the textbook values, which is
#     the independent check that these constructed geometries are right.
LOCAL_INPUT = """UNITS LENGTH=A ENERGY=eV
group: GROUP ATOMS=@mdatoms
coord: COORDINATIONNUMBER SPECIES=group SWITCH={{GAUSSIAN D_0=2.88 R_0=0.45}}
q6: Q6 SPECIES=group SWITCH={{GAUSSIAN D_0=2.88 R_0=0.45}}
lq6: LOCAL_AVERAGE SPECIES=q6 SWITCH={{GAUSSIAN D_0=2.88 R_0=0.45}} MEAN
q4: Q4 SPECIES=group SWITCH={{GAUSSIAN D_0=2.88 R_0=0.45}}
lq4: LOCAL_AVERAGE SPECIES=q4 SWITCH={{GAUSSIAN D_0=2.88 R_0=0.45}} MEAN
PRINT ARG=coord,lq6,lq4,q6,q4 FILE=PA.out STRIDE={stride}
"""

# RAW vs AVERAGED, and which one the textbook gate applies to.
#   The published Steinhardt values are for RAW q_l on a perfect environment. In a 55-atom
#   icosahedron the centre is the ONLY truly icosahedral site -- its twelve neighbours sit on the
#   surface of the inner shell and are not icosahedrally coordinated -- so LOCAL_AVERAGE drags the
#   centre from 0.675 down to 0.343 by averaging it with them. fcc is barely affected (0.5746 vs a
#   textbook 0.5745) because there the neighbours share the environment.
#   So: the geometry gate uses RAW q_l, and the classifier uses the averaged qbar_l, which is the
#   right feature at finite temperature (Lechner-Dellago) even though it is the wrong one to gate on.

# Textbook raw Steinhardt values for perfect environments (Steinhardt et al., PRB 28, 784).
TEXTBOOK = {"ico55": (0.6633, 0.0000), "fcc55": (0.5745, 0.1909)}
TEXTBOOK_TOL = 0.05


# --------------------------------------------------------------------------- builders

def icosahedron_vertices() -> np.ndarray:
    """The 12 unit vertices of a regular icosahedron."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    v = []
    for s1 in (+1, -1):
        for s2 in (+1, -1):
            v += [(0, s1 * 1, s2 * phi), (s1 * 1, s2 * phi, 0), (s2 * phi, 0, s1 * 1)]
    v = np.array(v, float)
    return v / np.linalg.norm(v[0])


def mackay_icosahedron(n_shells: int = 2) -> np.ndarray:
    """Mackay icosahedron: vertices at k*V, plus atoms interpolated along each edge."""
    V = icosahedron_vertices()
    # edges = vertex pairs at the minimum inter-vertex separation
    d = np.linalg.norm(V[:, None, :] - V[None, :, :], axis=-1)
    dmin = d[d > 1e-9].min()
    edges = [(i, j) for i in range(12) for j in range(i + 1, 12)
             if abs(d[i, j] - dmin) < 1e-6]

    pts = [np.zeros(3)]
    for k in range(1, n_shells + 1):
        pts += [k * V[i] for i in range(12)]
        for (i, j) in edges:                     # k-1 atoms along each edge of shell k
            for t in range(1, k):
                pts.append(t * V[i] + (k - t) * V[j])
    P = np.array(pts)
    # scale so the shortest interatomic distance is the Au nearest-neighbour distance
    dd = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    return P * (AU_NN / dd[dd > 1e-9].min())


def fcc_cuboctahedron(n_atoms: int = 55) -> np.ndarray:
    """The n_atoms fcc lattice sites nearest a site. 55 is a cuboctahedral magic number."""
    a = AU_NN * np.sqrt(2.0)                     # fcc cubic lattice constant from the NN distance
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]) * a
    rng = range(-3, 4)
    pts = np.array([b + a * np.array([i, j, k]) for i in rng for j in rng for k in rng
                    for b in basis])
    r = np.linalg.norm(pts, axis=1)
    return pts[np.argsort(r)[:n_atoms]]


def ino_decahedron() -> np.ndarray:
    """Ino decahedron: five fcc tetrahedral wedges sharing the 5-fold axis.

    Built by rotating one wedge of an fcc lattice five times about z. The 7.35 degree solid-angle
    deficit means a real decahedron is strained; the ideal construction below is therefore
    approximate, which is exactly why it carries a 5-fold symmetry gate.
    """
    a = AU_NN * np.sqrt(2.0)
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]) * a
    rng = range(-3, 4)
    lat = np.array([b + a * np.array([i, j, k]) for i in rng for j in rng for k in rng
                    for b in basis])
    # one wedge: within 36 degrees of the +x axis in the xy-plane, and near the origin
    ang = np.arctan2(lat[:, 1], lat[:, 0])
    keep = (np.abs(ang) < np.deg2rad(36)) & (np.linalg.norm(lat, axis=1) < 2.2 * AU_NN)
    wedge = lat[keep]
    pts = [np.zeros(3)]
    for m in range(5):
        t = 2 * np.pi * m / 5
        R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        pts.append(wedge @ R.T)
    P = np.vstack(pts)
    # de-duplicate points that coincide on the twin planes
    keep_idx = []
    for i, p in enumerate(P):
        if not any(np.linalg.norm(p - P[j]) < 0.5 * AU_NN for j in keep_idx):
            keep_idx.append(i)
    return P[keep_idx]


# --------------------------------------------------------------------------- gates

def geometry_report(P: np.ndarray) -> dict:
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    off = d[d > 1e-9]
    cn = ((d < 3.6) & (d > 1e-9)).sum(axis=1)
    return {"n_atoms": len(P), "nn_A": float(off.min()),
            "n_core": int((cn >= CORE_CN).sum()), "cn_max": int(cn.max())}


def five_fold_ok(P: np.ndarray, tol: float = 0.35) -> bool:
    """Every atom must map onto another atom under a 72 degree rotation about z."""
    t = 2 * np.pi / 5
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    Q = P @ R.T
    d = np.linalg.norm(Q[:, None, :] - P[None, :, :], axis=-1).min(axis=1)
    return bool(d.max() < tol)


# --------------------------------------------------------------------------- plumed

def plumed_fingerprint(P: np.ndarray, tag: str,
                       template: str = INPUT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run a plumed input on one structure; return (coord, qbar6, qbar4).

    `template` selects the convention: INPUT reproduces the production CV exactly, LOCAL_INPUT
    uses a first-shell switching function. Both emit PA.out with the same column layout.
    """
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        xyz = td / f"{tag}.xyz"
        with open(xyz, "w") as fh:                     # two identical frames: plumed needs >= 1
            for _ in range(2):
                fh.write(f"{len(P)}\nProperties=species:S:1:pos:R:3 pbc=\"F F F\"\n")
                for p in P:
                    fh.write(f"Au {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        (td / "plumed.dat").write_text(template.format(stride=1))
        r = subprocess.run(
            [str(PLUMED), "driver", "--plumed", "plumed.dat", "--ixyz", xyz.name,
             "--length-units", "A", "--box", f"{BOX_A},{BOX_A},{BOX_A}"],
            cwd=td, capture_output=True, text=True)
        pa = td / "PA.out"
        if not pa.exists():
            raise RuntimeError(f"plumed produced no PA.out for {tag}:\n{r.stderr[-1500:]}")
        d = np.loadtxt(pa)
        n = len(P)
        row = d[0]                                     # first frame; columns: time + k*n values
        cols = [row[1 + i * n:1 + (i + 1) * n] for i in range((len(row) - 1) // n)]
        # INPUT prints coord,lq6,lq4 ; LOCAL_INPUT prints coord,lq6,lq4,q6,q4
        return tuple(cols)


def main() -> int:
    builders = {"ico55": mackay_icosahedron, "fcc55": fcc_cuboctahedron,
                "dec55": ino_decahedron}
    rows, store, excluded = [], {}, []

    for tag, fn in builders.items():
        P = fn()
        g = geometry_report(P)
        ok_nn = abs(g["nn_A"] - AU_NN) / AU_NN < NN_TOL
        ok_5f = five_fold_ok(P) if tag == "dec55" else True
        if not (ok_nn and ok_5f):
            excluded.append(f"{tag}: nn={g['nn_A']:.3f} A (ok={ok_nn}), five_fold={ok_5f}, "
                            f"n_atoms={g['n_atoms']}")
            continue

        coord, lq6, lq4 = plumed_fingerprint(P, tag, INPUT)          # production (D_0=5.5)
        _, llq6, llq4, rq6, rq4 = plumed_fingerprint(P, tag, LOCAL_INPUT)   # first shell
        core = coord >= CORE_CN
        ctr = int(np.argmax(coord))
        store[f"{tag}_pos"] = P
        store[f"{tag}_prod_lq6"], store[f"{tag}_prod_lq4"] = lq6, lq4
        store[f"{tag}_local_lq6"], store[f"{tag}_local_lq4"] = llq6, llq4
        store[f"{tag}_core"] = core
        rows.append({
            "structure": tag, "n_atoms": g["n_atoms"], "nn_A": round(g["nn_A"], 4),
            "n_core": int(core.sum()),
            "prod_q6_centre": round(float(lq6[ctr]), 5),
            "prod_q4_centre": round(float(lq4[ctr]), 5),
            "raw_q6_centre": round(float(rq6[ctr]), 5),
            "raw_q4_centre": round(float(rq4[ctr]), 5),
            "local_q6_centre": round(float(llq6[ctr]), 5),
            "local_q4_centre": round(float(llq4[ctr]), 5),
            "local_q6_core_mean": round(float(llq6[core].mean()), 5) if core.any() else np.nan,
            "local_q4_core_mean": round(float(llq4[core].mean()), 5) if core.any() else np.nan,
        })

    by = {r["structure"]: r for r in rows}
    gates = []
    # The gate is on the LOCAL convention, and it is absolute rather than relative: the constructed
    # centres must reproduce the published Steinhardt values. That is an independent check on the
    # geometry -- it cannot be satisfied by a wrong structure.
    for tag, (q6_ref, q4_ref) in TEXTBOOK.items():
        if tag not in by:
            continue
        d6 = abs(by[tag]["raw_q6_centre"] - q6_ref)
        d4 = abs(by[tag]["raw_q4_centre"] - q4_ref)
        gates.append((f"{tag} RAW q6 centre = textbook {q6_ref:.4f}", d6 < TEXTBOOK_TOL,
                      f"got {by[tag]['raw_q6_centre']:.4f}, |d|={d6:.4f}"))
        gates.append((f"{tag} RAW q4 centre = textbook {q4_ref:.4f}", d4 < TEXTBOOK_TOL,
                      f"got {by[tag]['raw_q4_centre']:.4f}, |d|={d4:.4f}"))
    if "ico55" in by and "fcc55" in by:
        g6 = by["ico55"]["raw_q6_centre"] > by["fcc55"]["raw_q6_centre"]
        gates.append(("first-shell RAW: ico q6 > fcc q6", g6,
                      f"{by['ico55']['raw_q6_centre']:.4f} vs "
                      f"{by['fcc55']['raw_q6_centre']:.4f}"))
        # Recorded, NOT gated: under the production convention the ordering inverts. That is the
        # finding, not a failure -- see the module header.
        gates.append(("production convention INVERTS this ordering (recorded, not a gate)", True,
                      f"ico {by['ico55']['prod_q6_centre']:.4f} < "
                      f"fcc {by['fcc55']['prod_q6_centre']:.4f}"))

    np.savez_compressed(NPZDIR / "reference_structures.npz", **store)
    write_csv(OUTDIR / "reference_structures.csv", rows, order=list(rows[0]))
    with open(OUTDIR / "reference_structures.provenance.json", "w", encoding="utf-8") as fh:
        json.dump({"git": git_provenance(), "stage": "A2 part 1 - ideal references",
                   "plumed_input": "identical to scripts/compute_new_cvs.py INPUT",
                   "au_nn_A": AU_NN, "core_cn": CORE_CN,
                   "excluded": excluded,
                   "gates": [{"name": n, "pass": bool(p), "evidence": e} for n, p, e in gates]},
                  fh, indent=2)

    print(f"{'structure':<9}{'N':>5}{'nn(A)':>8}{'core':>6}"
          f"{'prod q6':>9}{'prod q4':>9}{'loc q6':>9}{'loc q4':>9}")
    for r in rows:
        print(f"{r['structure']:<9}{r['n_atoms']:>5}{r['nn_A']:>8.3f}{r['n_core']:>6}"
              f"{r['prod_q6_centre']:>9.4f}{r['prod_q4_centre']:>9.4f}"
              f"{r['local_q6_centre']:>9.4f}{r['local_q4_centre']:>9.4f}")
    for e in excluded:
        print(f"  [EXCLUDED] {e}")
    print()
    bad = [n for n, p, _ in gates if not p]
    for n, p, e in gates:
        print(f"  [{'OK' if p else 'FAIL'}] {n}   ({e})")
    if bad:
        print("\n[FAIL] reference ordering gate failed -- construction or fingerprinting is wrong",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
