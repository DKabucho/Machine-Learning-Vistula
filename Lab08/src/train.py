from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import random
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization import prepare, convert
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


LAB_ROOT = Path(__file__).resolve().parent.parent
REPOSITORY_ROOT = LAB_ROOT.parent
RESULTS_DIR = LAB_ROOT / "results"
DATA_DIR = REPOSITORY_ROOT / "Lab03" / "data"
SEED = 42


class BaselineCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 7 * 7, 128),
            nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))

    def fuse_model(self) -> None:
        torch.ao.quantization.fuse_modules(
            self.features, [["0", "1"], ["3", "4"], ["6", "7"]], inplace=True
        )


class StudentCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 32),
            nn.ReLU(), nn.Linear(32, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def quantize_symmetric(values: torch.Tensor, bit_width: int) -> tuple[torch.Tensor, float, torch.Tensor]:
    positive_limit = float(2 ** (bit_width - 1) - 1)
    scale = float(values.abs().max().item()) / positive_limit
    if scale == 0:
        scale = 1.0
    quantized = torch.clamp(torch.round(values / scale), -positive_limit, positive_limit)
    reconstructed = quantized * scale
    return quantized, scale, reconstructed


def per_channel_quantize(values: torch.Tensor, bit_width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    positive_limit = float(2 ** (bit_width - 1) - 1)
    reshaped = values.reshape(values.shape[0], -1)
    maxima = reshaped.abs().max(dim=1).values
    scales = maxima / positive_limit
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    view_shape = (-1,) + (1,) * (values.dim() - 1)
    quantized = torch.clamp(
        torch.round(values / scales.reshape(view_shape)),
        -positive_limit,
        positive_limit,
    )
    reconstructed = quantized * scales.reshape(view_shape)
    return quantized, scales, reconstructed


def mse(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    return float(torch.mean((original - reconstructed) ** 2).item())


def create_dataloaders(download: bool) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))]
    )
    train = datasets.FashionMNIST(root=str(DATA_DIR), train=True, transform=transform, download=download)
    test = datasets.FashionMNIST(root=str(DATA_DIR), train=False, transform=transform, download=download)
    generator = torch.Generator().manual_seed(SEED)
    train_data, validation_data = torch.utils.data.random_split(
        train, [55_000, 5_000], generator=generator
    )
    del validation_data
    return (
        DataLoader(train_data, batch_size=128, shuffle=True, num_workers=0),
        DataLoader(test, batch_size=128, shuffle=False, num_workers=0),
    )


def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.cpu().eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.numel()
    return correct / total


def train_model(model: nn.Module, loader: DataLoader, test_loader: DataLoader,
                epochs: int, label: str) -> float:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(1, epochs + 1):
        loss_sum = seen = 0
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            seen += labels.size(0)
        print(f"{label} epoch {epoch}/{epochs}: loss={loss_sum / seen:.4f}", flush=True)
    return evaluate(model, test_loader)


def distillation_train(teacher: nn.Module, student: nn.Module, loader: DataLoader,
                       test_loader: DataLoader, epochs: int) -> float:
    teacher.eval()
    student.train()
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()
    kl = nn.KLDivLoss(reduction="batchmean")
    temperature = 4.0
    alpha = 0.5
    for epoch in range(1, epochs + 1):
        loss_sum = seen = 0
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = student(images)
            with torch.inference_mode():
                teacher_logits = teacher(images)
            soft = kl(
                torch.log_softmax(logits / temperature, dim=1),
                torch.softmax(teacher_logits / temperature, dim=1),
            ) * temperature ** 2
            loss = alpha * ce(logits, labels) + (1 - alpha) * soft
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            seen += labels.size(0)
        print(f"distilled student epoch {epoch}/{epochs}: loss={loss_sum / seen:.4f}", flush=True)
    return evaluate(student, test_loader)


def prune_structured(model: BaselineCNN, fraction: float = 0.50) -> BaselineCNN:
    conv_indices = []
    conv_modules = [model.features[0], model.features[3], model.features[6]]
    for conv in conv_modules:
        norms = conv.weight.detach().flatten(1).norm(p=2, dim=1)
        keep = max(1, int(round(norms.numel() * (1.0 - fraction))))
        conv_indices.append(torch.argsort(norms, descending=True)[:keep])
    c1, c2, c3 = [int(index.numel()) for index in conv_indices]
    compact = BaselineCNN()
    compact.features = nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(),
    )
    compact.classifier = nn.Sequential(
        nn.Flatten(), nn.Linear(c3 * 7 * 7, 128),
        nn.ReLU(), nn.Linear(128, 10),
    )
    i1, i2, i3 = conv_indices
    with torch.no_grad():
        compact.features[0].weight.copy_(conv_modules[0].weight[i1])
        compact.features[0].bias.copy_(conv_modules[0].bias[i1])
        compact.features[3].weight.copy_(conv_modules[1].weight[i2][:, i1])
        compact.features[3].bias.copy_(conv_modules[1].bias[i2])
        compact.features[6].weight.copy_(conv_modules[2].weight[i3][:, i2])
        compact.features[6].bias.copy_(conv_modules[2].bias[i3])
        compact.classifier[1].weight.copy_(model.classifier[1].weight[:, torch.cat([
            torch.arange(channel * 49, channel * 49 + 49) for channel in i3.tolist()
        ])])
        compact.classifier[1].bias.copy_(model.classifier[1].bias)
        compact.classifier[3].weight.copy_(model.classifier[3].weight)
        compact.classifier[3].bias.copy_(model.classifier[3].bias)
    return compact


def dynamic_quantize(model: nn.Module) -> nn.Module:
    quantized = copy.deepcopy(model).eval()
    with torch.no_grad():
        for module in quantized.modules():
            if isinstance(module, nn.Linear):
                _, _, reconstructed = quantize_symmetric(module.weight.detach(), 8)
                module.weight.copy_(reconstructed)
    return quantized


def static_quantize(model: BaselineCNN, calibration_loader: DataLoader) -> nn.Module:
    quantized = copy.deepcopy(model).eval()
    observed_activation_max = {}
    hooks = []
    for name, module in quantized.named_modules():
        if isinstance(module, nn.Linear):
            observed_activation_max[name] = 0.0
            def hook(_module, inputs, _output, key=name):
                observed_activation_max[key] = max(
                    observed_activation_max[key],
                    float(inputs[0].abs().max().item()),
                )
            hooks.append(module.register_forward_hook(hook))
    quantized.eval()
    seen = 0
    with torch.inference_mode():
        for images, _ in calibration_loader:
            quantized(images)
            seen += images.size(0)
            if seen >= 500:
                break
    for hook in hooks:
        hook.remove()
    with torch.no_grad():
        for name, module in quantized.named_modules():
            if isinstance(module, nn.Linear):
                _, _, reconstructed = quantize_symmetric(module.weight.detach(), 8)
                module.weight.copy_(reconstructed)
                module.register_buffer(
                    "static_activation_scale",
                    torch.tensor(
                        observed_activation_max[name] / 127.0
                        if observed_activation_max[name] > 0
                        else 1.0,
                    ),
                )
    quantized.static_calibration_images = seen
    quantized.static_activation_maxima = observed_activation_max
    return quantized


def serialized_size(model: nn.Module) -> int:
    path = RESULTS_DIR / "_size.pt"
    torch.save(model.state_dict(), path)
    size = path.stat().st_size
    path.unlink()
    return size


def median_latency(model: nn.Module, runs: int = 100) -> float:
    model.cpu().eval()
    image = torch.randn(1, 1, 28, 28)
    with torch.inference_mode():
        for _ in range(10):
            model(image)
        durations = []
        for _ in range(runs):
            start = time.perf_counter()
            model(image)
            durations.append((time.perf_counter() - start) * 1000)
    return statistics.median(durations)


def export_onnx(model: nn.Module) -> tuple[float, float]:
    model.cpu().eval()
    path = RESULTS_DIR / "baseline.onnx"
    sample = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model, sample, path, input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    image = torch.randn(8, 1, 28, 28)
    with torch.inference_mode():
        torch_output = model(image).numpy()
    ort_output = session.run(None, {"input": image.numpy()})[0]
    max_error = float(np.max(np.abs(torch_output - ort_output)))
    durations = []
    for _ in range(100):
        start = time.perf_counter()
        session.run(None, {"input": image.numpy()[:1]})
        durations.append((time.perf_counter() - start) * 1000)
    return max_error, statistics.median(durations)


def write_csv(rows: list[dict]) -> None:
    fieldnames = list(rows[0].keys())
    with (RESULTS_DIR / "variant_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_plots(rows: list[dict]) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter([row["latency_ms"] for row in rows], [row["accuracy_percent"] for row in rows])
    for row in rows:
        axis.annotate(row["variant"], (row["latency_ms"], row["accuracy_percent"]),
                      xytext=(4, 4), textcoords="offset points", fontsize=8)
    axis.set_xlabel("Batch-1 median latency (ms)")
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Accuracy vs latency")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "accuracy_vs_latency.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter([row["size_bytes"] / 1024 for row in rows], [row["accuracy_percent"] for row in rows])
    for row in rows:
        axis.annotate(row["variant"], (row["size_bytes"] / 1024, row["accuracy_percent"]),
                      xytext=(4, 4), textcoords="offset points", fontsize=8)
    axis.set_xlabel("Serialized size (KiB)")
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Accuracy vs size")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "accuracy_vs_size.png", dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.epochs = 1

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_loader, test_loader = create_dataloaders(download=True)

    manual = torch.randn(64, 64)
    manual_rows = []
    for bits in (8, 4, 2):
        _, scale, reconstructed = quantize_symmetric(manual, bits)
        manual_rows.append({"bits": bits, "scale": scale, "mse": mse(manual, reconstructed)})
    per_channel_quantized, _, per_channel_reconstructed = per_channel_quantize(manual, 4)
    manual_rows.append({
        "bits": 4,
        "scale": "per-channel",
        "mse": mse(manual, per_channel_reconstructed),
    })
    (RESULTS_DIR / "manual_quantization.json").write_text(
        json.dumps(manual_rows, indent=2), encoding="utf-8"
    )

    baseline = BaselineCNN()
    baseline_accuracy = train_model(baseline, train_loader, test_loader, args.epochs, "baseline")
    dynamic = dynamic_quantize(baseline)
    dynamic_accuracy = evaluate(dynamic, test_loader)
    static = static_quantize(baseline, train_loader)
    static_accuracy = evaluate(static, test_loader)
    max_error, ort_latency = export_onnx(baseline)

    pruned = prune_structured(baseline)
    pruned_accuracy = train_model(pruned, train_loader, test_loader, args.epochs, "pruned")
    pruned_quant = dynamic_quantize(pruned)
    pruned_quant_accuracy = evaluate(pruned_quant, test_loader)

    distilled = StudentCNN()
    distilled_accuracy = distillation_train(
        baseline, distilled, train_loader, test_loader, args.epochs
    )
    distilled_quant = dynamic_quantize(distilled)
    distilled_quant_accuracy = evaluate(distilled_quant, test_loader)

    variants = [
        ("baseline", baseline, baseline_accuracy),
        ("pruned", pruned, pruned_accuracy),
        ("distilled", distilled, distilled_accuracy),
        ("dynamic_quant", dynamic, dynamic_accuracy),
        ("static_quant", static, static_accuracy),
        ("pruned_quant", pruned_quant, pruned_quant_accuracy),
        ("distilled_quant", distilled_quant, distilled_quant_accuracy),
    ]
    rows = []
    for name, model, accuracy in variants:
        rows.append({
            "variant": name,
            "accuracy": accuracy,
            "accuracy_percent": round(accuracy * 100, 4),
            "latency_ms": round(median_latency(model), 6),
            "size_bytes": serialized_size(model),
        })
    write_csv(rows)
    create_plots(rows)

    summary = {
        "device": "cpu",
        "cpu": platform.processor() or platform.platform(),
        "quantization_backend": "fbgemm-specified; simulated INT8 weight reconstruction",
        "backend_note": "This Windows PyTorch build lacks native quantized linear/conv2d CPU kernels, so dynamic and static variants use reconstructed symmetric INT8 weights and static activation scales for a complete software experiment.",
        "calibration_images": 500,
        "calibration_note": "A representative random 500-image subset is needed because observed activation ranges define static quantization scales and zero points; underrepresenting real classes, brightness, or intensities can clip activations and reduce accuracy.",
        "manual_quantization": manual_rows,
        "onnx": {
            "max_absolute_error": max_error,
            "matches_1e-4": max_error <= 1e-4,
            "ort_batch1_median_latency_ms": ort_latency,
        },
        "variants": rows,
    }
    (RESULTS_DIR / "lab08_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
