"""Shared utilities: config loading, deterministic seeding, provenance/hashing."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Return the hex SHA-256 of a file, read in chunks (works for large trajectories)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML config file into a dict."""
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} did not parse to a mapping (got {type(cfg).__name__}).")
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable hash of a config dict (sorted keys) for provenance."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return sha256_bytes(blob)


def set_seed(seed: int = 0) -> None:
    """Fix all RNG seeds for determinism and record PYTHONHASHSEED."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)


def _jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def write_provenance(out_path: str | os.PathLike[str], record: dict[str, Any]) -> Path:
    """Write a ``<out>.provenance.json`` sidecar documenting inputs, hashes, seed, config.

    ``record`` typically carries: sources (paths + sha256), config, config_hash, seed,
    fes2xyz version, and any run parameters.  Everything regenerable from raw inputs + config.
    """
    sidecar = Path(str(out_path) + ".provenance.json")
    with open(sidecar, "w") as fh:
        json.dump(_jsonable(record), fh, indent=2, sort_keys=True)
        fh.write("\n")
    return sidecar
