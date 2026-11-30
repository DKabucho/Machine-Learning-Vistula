# Lab 8 - Quantization and export

## Reproducible run

Run from the repository root:

```powershell
& '.\.venv\Scripts\python.exe' '.\Lab08\src\train.py' --quick
& '.\.venv\Scripts\python.exe' -m pytest '.\Lab08\tests' -q
```

The quick run is a smoke test. For the full experiment, omit `--quick`.

## Generated evidence

- `results/manual_quantization.json`
- `results/variant_comparison.csv`
- `results/lab08_results.json`
- `results/baseline.onnx`
- `results/accuracy_vs_latency.png`
- `results/accuracy_vs_size.png`

## Quantization results

The script quantizes a deterministic weight tensor at 8, 4, and 2 signed bits
using symmetric zero-point zero quantization. It also reports per-channel 4-bit
error. Per-channel scaling is preferable when output-channel weight distributions
have different magnitudes because a single tensor scale would over-quantize
small channels.

Dynamic and static post-training quantization are recorded for the `fbgemm`
backend. This environment's PyTorch build lacks native quantized Linear/Conv2d
CPU kernels, so the script uses symmetric INT8 weight reconstruction and
records static activation scales. Static post-training quantization calibrates at most 500 random
training images. Calibration must represent the real data distribution: static
scale and zero-point parameters observe activation ranges during calibration,
so missing classes, brightness ranges, or intensity patterns can cause clipping
or unnecessarily wide ranges in deployment.

## ONNX validation

`torch.onnx.export` exports the float baseline to `baseline.onnx`.
ONNX Runtime evaluates the same samples and reports maximum absolute
torch/ONNX disagreement and median batch-1 latency. The exported result passes
only if the measured maximum error is no greater than `1e-4`.

## Deployment selection

Use the generated table and plots, not fixed assumptions, for the final
deployment decision. The expected trade-off is:

- **Cloud:** baseline or quantized variant when accuracy is preserved and CPU
  throughput or memory matters.
- **Edge:** structured pruning plus quantization or static quantization.
- **Mobile:** distilled/compact quantized models for smaller RAM and storage.
- **TinyML:** the smallest compact variant that meets separately measured memory
  and hardware-operator constraints.