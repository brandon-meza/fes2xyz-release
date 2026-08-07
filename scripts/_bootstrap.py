"""Make ``fes2xyz`` importable when a script is run directly (``python scripts/foo.py``).

If the package is pip-installed this is a no-op; otherwise the repo root is prepended to
``sys.path`` so ``import fes2xyz`` works without installation.
"""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_fes2xyz_importable() -> None:
    try:
        import fes2xyz  # noqa: F401
    except ModuleNotFoundError:
        root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(root))
