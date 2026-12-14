from __future__ import annotations

import time

import numpy as np
from scipy.stats import ks_2samp


def psi(reference: np.ndarray, recent: np.ndarray, bins: int = 10) -> float:
    reference = reference.astype(np.float64).ravel()
    recent = recent.astype(np.float64).ravel()
    breakpoints = np.quantile(reference, np.linspace(0.0, 1.0, bins + 1))
    breakpoints = np.unique(breakpoints)
    if breakpoints.size < 2:
        return 0.0
    ref_counts, _ = np.histogram(reference, bins=breakpoints)
    recent_counts, _ = np.histogram(recent, bins=breakpoints)
    ref_ratios = (ref_counts + 1e-6) / (ref_counts.sum() + 1e-6 * len(ref_counts))
    recent_ratios = (recent_counts + 1e-6) / (
        recent_counts.sum() + 1e-6 * len(recent_counts)
    )
    return float(
        np.sum((recent_ratios - ref_ratios) * np.log(recent_ratios / ref_ratios))
    )


def evaluate_drift(reference: np.ndarray, recent: np.ndarray) -> dict:
    statistic, p_value = ks_2samp(reference.ravel(), recent.ravel())
    psi_value = psi(reference, recent)
    return {
        "time": time.time(),
        "ks_statistic": float(statistic),
        "p_value": float(p_value),
        "psi": psi_value,
        "alert": bool(p_value < 0.01 or psi_value > 0.2),
    }
