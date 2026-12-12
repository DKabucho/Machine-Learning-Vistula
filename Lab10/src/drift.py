from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from service import ALERT_LOG, psi


def shifted_reference(reference: np.ndarray, shift: float) -> np.ndarray:
    return np.clip(reference + shift, 0.0, 1.0)


def evaluate_drift(
    reference: np.ndarray,
    recent: np.ndarray,
) -> dict:
    statistic, p_value = ks_2samp(reference.ravel(), recent.ravel())
    psi_value = psi(reference, recent)
    alert = bool(p_value < 0.01 or psi_value > 0.2)
    return {
        "time": time.time(),
        "ks_statistic": float(statistic),
        "p_value": float(p_value),
        "psi": psi_value,
        "alert": alert,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shift", type=float, default=0.35)
    args = parser.parse_args()

    reference = np.linspace(0.0, 1.0, 5000, dtype=np.float32)
    recent = shifted_reference(reference, args.shift)
    result = evaluate_drift(reference, recent)
    ALERT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ALERT_LOG.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
