"""Committor / transition-state *analysis* (ASE-free).

Consumes the short shot trajectories a collaborator exports (CP2K ``.xyz`` / extxyz, optionally a
per-shot COLVAR) and computes basin assignment, the committor p_B + Wilson CI + quality, a committor
histogram (reaction-coordinate quality diagnostic), and interpolated bisection candidates between two
bracketing structures.  It does **not** run any potential or MD — that stays on the collaborator's
engine (CP2K/DeePMD).
"""

from .committor_analysis import (
    Committor,
    ShotResult,
    bisection_candidates,
    classify_by_cv,
    classify_by_rmsd,
    committor,
    committor_histogram,
    kabsch_rmsd,
)

__all__ = [
    "Committor",
    "ShotResult",
    "bisection_candidates",
    "classify_by_cv",
    "classify_by_rmsd",
    "committor",
    "committor_histogram",
    "kabsch_rmsd",
]
