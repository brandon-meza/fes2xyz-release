"""Headless import shim for the vendored MEPSAnd GUI script.

``MEPSAnd-v1.7/MEPSAnd.py`` is a loose (non-importable) Tkinter application that, *at import
time*, runs ``matplotlib.use("TkAgg")`` and ``import tkinter``/``from tkinter import ...``.
On a headless machine (no ``$DISPLAY``) loading the TkAgg backend raises, which would make the
whole module unimportable even though the logic classes we need
(``surface_handler``/``connectivity_handler``/``propagation_handler``) never touch the GUI.

``load_mepsand()`` loads the script by file path with the GUI neutralised:

1. Force the matplotlib Agg backend and no-op any later ``matplotlib.use`` call.
2. Temporarily inject a stub ``tkinter`` into ``sys.modules`` so the module-level tkinter
   imports succeed with no display, then restore the real module afterwards.
3. Execute the file via ``importlib`` and cache the resulting module (idempotent).

We only ever call the analysis classes, none of which require Tk once import has succeeded.
Fallback for the rare case a real Tk is unavoidable: run under ``xvfb-run`` (not needed here).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
import warnings
from pathlib import Path
from types import ModuleType

# MEPSAnd-v1.7/MEPSAnd.py sits next to the repo root (two levels up from this file).
DEFAULT_MEPSAND_PATH = Path(__file__).resolve().parent.parent / "MEPSAnd-v1.7" / "MEPSAnd.py"

# Names MEPSAnd pulls in via ``from tkinter import ...`` at module top.
_TK_CONSTANTS = {
    "FALSE": "false",
    "TRUE": "true",
    "N": "n",
    "S": "s",
    "W": "w",
    "E": "e",
    "END": "end",
}
_TK_SUBMODULES = ("filedialog", "simpledialog", "messagebox", "constants", "font", "ttk")

_CACHE: dict[str, ModuleType] = {}


def _build_tkinter_stub() -> ModuleType:
    """A minimal fake ``tkinter`` package sufficient for MEPSAnd's import-time statements."""
    stub = ModuleType("tkinter")
    for name, value in _TK_CONSTANTS.items():
        setattr(stub, name, value)
    for sub in _TK_SUBMODULES:
        submod = ModuleType(f"tkinter.{sub}")
        setattr(stub, sub, submod)
    # A permissive placeholder for any attribute accessed at import time we did not foresee.
    stub.__getattr__ = lambda name: ModuleType(f"tkinter.{name}")  # type: ignore[attr-defined]
    return stub


def load_mepsand(path: str | os.PathLike[str] = DEFAULT_MEPSAND_PATH) -> ModuleType:
    """Import ``MEPSAnd.py`` headlessly and return the module object.

    Idempotent: repeated calls with the same path return the cached module.
    Raises ``FileNotFoundError`` if the script is missing.
    """
    key = str(Path(path).resolve())
    if key in _CACHE:
        return _CACHE[key]

    script = Path(path)
    if not script.is_file():
        raise FileNotFoundError(f"MEPSAnd script not found: {script}")

    # (1) Force Agg and neutralise any later matplotlib.use call (MEPSAnd asks for TkAgg).
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib as mpl

    mpl.use("Agg", force=True)
    _orig_use = mpl.use
    mpl.use = lambda *a, **k: None  # type: ignore[assignment]

    # (2) Swap in a stub tkinter for the duration of the exec, remembering any real one.
    saved = {
        name: sys.modules.get(name)
        for name in ("tkinter", *(f"tkinter.{s}" for s in _TK_SUBMODULES))
    }
    stub = _build_tkinter_stub()
    sys.modules["tkinter"] = stub
    for sub in _TK_SUBMODULES:
        sys.modules[f"tkinter.{sub}"] = getattr(stub, sub)

    try:
        spec = importlib.util.spec_from_file_location("fes2xyz._mepsand_vendored", script)
        if spec is None or spec.loader is None:  # pragma: no cover - defensive
            raise ImportError(f"Could not create import spec for {script}")
        module = importlib.util.module_from_spec(spec)
        # Register before exec so any internal self-reference resolves.
        sys.modules["fes2xyz._mepsand_vendored"] = module
        # MEPSAnd prints a license banner and emits SyntaxWarnings (r-string) at
        # import time; swallow both so our CLI output stays clean.
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            spec.loader.exec_module(module)
    finally:
        # (3) Restore matplotlib.use and the real tkinter modules.
        mpl.use = _orig_use  # type: ignore[assignment]
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod

    _CACHE[key] = module
    return module
