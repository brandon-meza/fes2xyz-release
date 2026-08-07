"""The headless MEPSAnd loader must work with no display and force the Agg backend."""

from __future__ import annotations

import matplotlib

from fes2xyz._mepsand_loader import load_mepsand


def test_load_mepsand_headless(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    m = load_mepsand()
    assert matplotlib.get_backend().lower() == "agg"
    assert hasattr(m, "surface_handler")
    assert hasattr(m, "propagation_handler")
    assert hasattr(m, "connectivity_handler")


def test_load_mepsand_cached():
    assert load_mepsand() is load_mepsand()


def test_real_tkinter_restored():
    load_mepsand()
    import tkinter

    # After loading, the real tkinter (with Tk) is back in sys.modules, not our stub.
    assert hasattr(tkinter, "Tk")
