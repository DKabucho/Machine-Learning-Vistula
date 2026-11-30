import sys
from pathlib import Path

import torch


LAB_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_ROOT / "src"))

from train import (  # noqa: E402
    BaselineCNN,
    StudentCNN,
    parameter_count,
    prune_magnitude,
    prune_structured,
)


def test_models_reach_requested_parameter_scale() -> None:
    baseline = BaselineCNN()
    student = StudentCNN()
    assert 900_000 <= parameter_count(baseline) <= 1_300_000
    assert 90_000 <= parameter_count(student) <= 130_000


def test_magnitude_masks_keep_requested_sparsity() -> None:
    model = StudentCNN()
    masks = prune_magnitude(model, 0.5, global_pruning=True)
    zero_fraction = sum(
        (mask == 0).sum().item() for mask in masks.values()
    ) / sum(mask.numel() for mask in masks.values())
    assert 0.49 <= zero_fraction <= 0.51


def test_structured_pruning_changes_architecture() -> None:
    teacher = BaselineCNN()
    compact = prune_structured(teacher, 0.25)
    assert compact.features[0].out_channels == 48
    assert compact.features[3].in_channels == 48
    assert compact.features[3].out_channels == 96
    assert compact.features[6].out_channels == 96
    assert parameter_count(compact) < parameter_count(teacher)

