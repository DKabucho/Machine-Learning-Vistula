import sys
from pathlib import Path

import torch

LAB_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_ROOT / "src"))

from train import (  # noqa: E402
    BaselineCNN,
    StudentCNN,
    mse,
    per_channel_quantize,
    quantize_symmetric,
)


def test_symmetric_quantization_reconstructs_with_finite_error() -> None:
    values = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    quantized, scale, reconstructed = quantize_symmetric(values, 8)
    assert quantized.dtype == torch.float32
    assert scale > 0
    assert mse(values, reconstructed) >= 0
    assert mse(values, reconstructed) < mse(values, torch.zeros_like(values))


def test_low_precision_mse_increases_for_reduced_width() -> None:
    values = torch.linspace(-1, 1, 100)
    _, _, reconstructed_8 = quantize_symmetric(values, 8)
    _, _, reconstructed_4 = quantize_symmetric(values, 4)
    _, _, reconstructed_2 = quantize_symmetric(values, 2)
    assert mse(values, reconstructed_8) <= mse(values, reconstructed_4)
    assert mse(values, reconstructed_4) <= mse(values, reconstructed_2)


def test_per_channel_quantization_shapes_match_input() -> None:
    values = torch.arange(48, dtype=torch.float32).reshape(3, 4, 4)
    quantized, scales, reconstructed = per_channel_quantize(values, 4)
    assert quantized.shape == values.shape
    assert reconstructed.shape == values.shape
    assert scales.shape == (3,)


def test_models_accept_expected_image_shape() -> None:
    image = torch.randn(2, 1, 28, 28)
    assert BaselineCNN()(image).shape == (2, 10)
    assert StudentCNN()(image).shape == (2, 10)
