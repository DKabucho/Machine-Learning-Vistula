from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from torchvision import datasets

from .monitoring import evaluate_drift

LAB_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = LAB_ROOT.parent
DATA_DIR = REPOSITORY_ROOT / "Lab03" / "data"
REFERENCE_PATH = LAB_ROOT / "results" / "training_reference.npy"
ALERT_LOG = LAB_ROOT / "logs" / "alerts.jsonl"


def shifted_reference(reference: np.ndarray, shift: float) -> np.ndarray:
    return np.clip(reference + shift, 0.0, 1.0)


def build_reference() -> np.ndarray:
    training_data = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=True,
        download=False,
    )
    pixels = training_data.data.numpy().reshape(-1)
    sample = np.random.default_rng(42).choice(pixels, size=20_000, replace=False)
    return sample.astype(np.float32) / np.float32(255.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shift", type=float, default=0.35)
    parser.add_argument("--build-reference", action="store_true")
    args = parser.parse_args()

    if args.build_reference:
        REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.save(REFERENCE_PATH, build_reference())

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"Training reference not found; build it with --build-reference: {REFERENCE_PATH}"
        )
    reference = np.load(REFERENCE_PATH, allow_pickle=False)
    recent = shifted_reference(reference, args.shift)
    result = evaluate_drift(reference, recent)
    ALERT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ALERT_LOG.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
