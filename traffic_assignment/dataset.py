"""OD perturbation and dataset I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np


def perturb_od_matrix(
    base_od: np.ndarray,
    rng: np.random.Generator,
    scale_low: float = 0.7,
    scale_high: float = 1.3,
) -> np.ndarray:
    """Random multiplicative perturbation on positive OD entries."""
    od = base_od.copy()
    mask = od > 0
    factors = rng.uniform(scale_low, scale_high, size=int(mask.sum()))
    od[mask] *= factors
    return od


def od_to_vector(od: np.ndarray) -> np.ndarray:
    """Flatten upper triangle including diagonal for zone-structured OD."""
    n = od.shape[0]
    idx = np.triu_indices(n)
    return od[idx].astype(np.float32)


def vector_to_od(vec: np.ndarray, n_zones: int) -> np.ndarray:
    od = np.zeros((n_zones, n_zones), dtype=np.float64)
    idx = np.triu_indices(n_zones)
    od[idx] = vec
    # mirror for destination-from-origin symmetry not needed; keep upper only for model
    return od


def save_split(
    path: Path,
    od_vectors: np.ndarray,
    flows: np.ndarray,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, od=od_vectors, flow=flows)


def load_split(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["od"], data["flow"]
