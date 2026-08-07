"""fes2xyz — reproducible WTMetaD/MLIP analysis framework for the test system nanoclusters.

First deliverable modules:
    _mepsand_loader : headless import shim for the vendored MEPSAnd GUI script.
    io              : FES / COLVAR / xyz readers, tidy CSV + provenance writers.
    fes             : FESGrid + FESNetwork (wraps MEPSAnd surface/propagation handlers).
    path.pathways   : minimum-energy pathway + saddle/barrier extraction (Stage A).
    structure_extraction : CV->frame matching + xyz slicing (Stage B).
    plotting        : FES contour + path/saddle overlays (Agg backend).
    utils           : config loading, seeding, hashing/provenance.
"""

__version__ = "0.1.0"
