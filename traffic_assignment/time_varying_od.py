"""Time-varying OD matrix generator for quasi-dynamic sequential UE."""

from __future__ import annotations

import numpy as np

# Normalized 5-period morning peak demand profile
DEFAULT_PROFILE = np.array([0.10, 0.15, 0.35, 0.25, 0.15])


def generate_tv_od(
    base_od: np.ndarray,
    rng: np.random.Generator,
    T: int = 5,
    profile: np.ndarray | None = None,
    scale_low: float = 0.7,
    scale_high: float = 1.3,
    shared_perturbation: bool = True,
) -> np.ndarray:
    """Generate time-varying OD matrices for T periods.

    q^(t) = p_t * base_od * eta

    Args:
        base_od: (n_zones, n_zones) base daily OD matrix.
        rng: numpy random generator.
        T: number of time periods.
        profile: normalized demand proportions p_t, shape (T,). Defaults to morning peak.
        scale_low/high: multiplicative perturbation range for eta.
        shared_perturbation: if True, one eta per OD pair shared across all periods;
            if False, each period gets an independent perturbation.

    Returns:
        od_tv: (T, n_zones, n_zones) array of time-varying OD matrices.
    """
    if profile is None:
        profile = DEFAULT_PROFILE[:T] / DEFAULT_PROFILE[:T].sum()
    assert len(profile) == T, f"profile length {len(profile)} != T={T}"
    assert abs(profile.sum() - 1.0) < 1e-6, "profile must sum to 1"

    mask = base_od > 0

    if shared_perturbation:
        eta = np.ones_like(base_od)
        eta[mask] = rng.uniform(scale_low, scale_high, size=int(mask.sum()))
        od_tv = np.stack([p * base_od * eta for p in profile], axis=0)
    else:
        od_tv = []
        for p in profile:
            eta = np.ones_like(base_od)
            eta[mask] = rng.uniform(scale_low, scale_high, size=int(mask.sum()))
            od_tv.append(p * base_od * eta)
        od_tv = np.stack(od_tv, axis=0)

    return od_tv.astype(np.float64)


def make_profile(T: int, shape: str = "morning_peak") -> np.ndarray:
    """Return a normalized demand profile for T periods.

    shape options:
        'morning_peak': asymmetric ramp-up with sharp peak at period ceil(T/3)
        'flat': uniform demand across all periods
        'two_peaks': AM and PM peaks
    """
    if shape == "flat":
        p = np.ones(T)
    elif shape == "morning_peak":
        # Use DEFAULT_PROFILE interpolated to T periods
        base = np.array([0.10, 0.15, 0.35, 0.25, 0.15])
        xs = np.linspace(0, 1, len(base))
        xi = np.linspace(0, 1, T)
        p = np.interp(xi, xs, base)
    elif shape == "two_peaks":
        # Two peaks at roughly 1/3 and 2/3 of the day
        x = np.linspace(0, 2 * np.pi, T)
        p = 1.0 + 0.6 * np.sin(x) + 0.3 * np.sin(2 * x)
        p = np.clip(p, 0.05, None)
    else:
        raise ValueError(f"Unknown profile shape: {shape}")
    return (p / p.sum()).astype(np.float64)


def reconstruct_tv_od_split(
    base_od: np.ndarray,
    profile: np.ndarray,
    split: str,
    split_counts: dict[str, int],
    *,
    seed: int = 123,
    scale_low: float = 0.7,
    scale_high: float = 1.3,
    shared_perturbation: bool = True,
) -> np.ndarray:
    """Replay synthetic TV OD generation and return full OD matrices for one split.

    The dataset files store compact OD vectors, but physical diagnostics and
    conservation losses need the full OD matrices used by the FW teacher.
    """
    if split not in split_counts:
        raise KeyError(f"Unknown split {split!r}; available={list(split_counts)}")
    rng = np.random.default_rng(seed)
    T = len(profile)
    result = []
    for name, count in split_counts.items():
        generated = [
            generate_tv_od(
                base_od,
                rng,
                T=T,
                profile=profile,
                scale_low=scale_low,
                scale_high=scale_high,
                shared_perturbation=shared_perturbation,
            )
            for _ in range(count)
        ]
        if name == split:
            result = generated
            break
    return np.stack(result, axis=0).astype(np.float64)
