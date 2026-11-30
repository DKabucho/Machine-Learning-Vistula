from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


LAB_ROOT = Path(__file__).resolve().parent.parent
REPOSITORY_ROOT = LAB_ROOT.parent
RESULTS_DIR = LAB_ROOT / "results"
DATA_DIR = REPOSITORY_ROOT / "Lab03" / "data"
SEED = 42
BATCH_SIZE = 128
SPARSITIES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
STRUCTURED_RATES = [0.10, 0.25, 0.50]


class BaselineCNN(nn.Module):
    def __init__(
        self,
        channels: tuple[int, int, int] = (64, 128, 128),
        hidden: int = 128,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 7 * 7, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


class StudentCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def create_dataloaders(download: bool) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))]
    )
    train = datasets.FashionMNIST(
        root=str(DATA_DIR), train=True, transform=transform, download=download
    )
    test = datasets.FashionMNIST(
        root=str(DATA_DIR), train=False, transform=transform, download=download
    )
    generator = torch.Generator().manual_seed(SEED)
    train_data, validation_data = torch.utils.data.random_split(
        train, [55_000, 5_000], generator=generator
    )
    del validation_data
    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(test, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, test_loader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.numel()
    return correct / total


def train_model(
    model: nn.Module,
    loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    label: str,
    masks: dict[str, torch.Tensor] | None = None,
) -> float:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            if masks:
                for name, parameter in model.named_parameters():
                    if name in masks and parameter.grad is not None:
                        parameter.grad.mul_(masks[name].to(device))
            optimizer.step()
            if masks:
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if name in masks:
                            parameter.mul_(masks[name].to(device))
            loss_sum += loss.item() * labels.size(0)
            seen += labels.size(0)
        print(
            f"{label} epoch {epoch}/{epochs}: "
            f"loss={loss_sum / seen:.4f}",
            flush=True,
        )
    return evaluate(model, test_loader, device)


def prune_magnitude(
    model: nn.Module, sparsity: float, global_pruning: bool
) -> dict[str, torch.Tensor]:
    masks: dict[str, torch.Tensor] = {}
    weight_pairs = [
        (name, parameter.detach().cpu())
        for name, parameter in model.named_parameters()
        if "weight" in name and parameter.dim() >= 2
    ]
    if global_pruning:
        all_values = torch.cat([weight.flatten() for _, weight in weight_pairs])
        threshold = torch.quantile(all_values.abs(), sparsity)
        for name, weight in weight_pairs:
            masks[name] = (weight.abs() > threshold).to(torch.float32)
    else:
        for name, weight in weight_pairs:
            threshold = torch.quantile(weight.abs().flatten(), sparsity)
            masks[name] = (weight.abs() > threshold).to(torch.float32)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in masks:
                parameter.mul_(masks[name].to(parameter.device))
    return masks


def prune_structured(
    model: BaselineCNN, fraction: float
) -> BaselineCNN:
    with torch.no_grad():
        conv_indices: list[torch.Tensor] = []
        conv_modules = [
            model.features[0],
            model.features[3],
            model.features[6],
        ]
        for conv in conv_modules:
            norms = conv.weight.detach().flatten(1).norm(p=2, dim=1)
            keep = max(1, int(round(norms.numel() * (1.0 - fraction))))
            indices = torch.argsort(norms, descending=True)[:keep]
            conv_indices.append(indices)

        c1, c2, c3 = [int(indices.numel()) for indices in conv_indices]
        compact = BaselineCNN(channels=(c1, c2, c3)).to(
            model.classifier[1].weight.device
        )
        old_convs = conv_modules
        new_convs = [compact.features[0], compact.features[3], compact.features[6]]

        i1 = conv_indices[0]
        new_convs[0].weight.copy_(old_convs[0].weight[i1])
        new_convs[0].bias.copy_(old_convs[0].bias[i1])

        i2 = conv_indices[1]
        new_convs[1].weight.copy_(old_convs[1].weight[i2][:, i1])
        new_convs[1].bias.copy_(old_convs[1].bias[i2])

        i3 = conv_indices[2]
        new_convs[2].weight.copy_(old_convs[2].weight[i3][:, i2])
        new_convs[2].bias.copy_(old_convs[2].bias[i3])

        old_linear = model.classifier[3]
        new_linear = compact.classifier[3]
        selected_columns = []
        for spatial_channel, channel_index in enumerate(i3):
            start = int(channel_index) * 49
            selected_columns.append(torch.arange(start, start + 49))
        selected_columns_tensor = torch.cat(selected_columns)
        old_hidden = model.classifier[1]
        new_hidden = compact.classifier[1]
        new_hidden.weight.copy_(old_hidden.weight[:, selected_columns_tensor])
        new_hidden.bias.copy_(old_hidden.bias)
        new_linear.weight.copy_(old_linear.weight)
        new_linear.bias.copy_(old_linear.bias)
    return compact


def masked_model_copy(model: nn.Module) -> nn.Module:
    import copy

    return copy.deepcopy(model)


def distillation_train(
    teacher: nn.Module,
    student: nn.Module,
    loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    temperature: float,
    alpha: float,
) -> float:
    teacher.eval()
    student.to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()
    kl = nn.KLDivLoss(reduction="batchmean")
    for epoch in range(1, epochs + 1):
        student.train()
        loss_sum = 0.0
        seen = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            student_logits = student(images)
            with torch.no_grad():
                teacher_logits = teacher(images)
            soft_loss = kl(
                torch.log_softmax(student_logits / temperature, dim=1),
                torch.softmax(teacher_logits / temperature, dim=1),
            ) * (temperature**2)
            loss = alpha * ce(student_logits, labels) + (1 - alpha) * soft_loss
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            seen += labels.size(0)
        print(
            f"distilled student epoch {epoch}/{epochs}: "
            f"loss={loss_sum / seen:.4f}",
            flush=True,
        )
    return evaluate(student, test_loader, device)


def median_latency_ms(model: nn.Module, runs: int = 100) -> float:
    model = model.to("cpu").eval()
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


def estimated_macs(model: nn.Module) -> int:
    total = 0
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            output_elements = (
                module.out_channels
                * ((28 + 2 * module.padding[0] - module.kernel_size[0]) // module.stride[0] + 1)
            )
            total += (
                2
                * module.in_channels
                * module.out_channels
                * module.kernel_size[0]
                * module.kernel_size[1]
                * output_elements
            )
        elif isinstance(module, nn.Linear):
            total += 2 * module.in_features * module.out_features
    return total


def dense_and_sparse_bytes(model: nn.Module) -> tuple[int, int]:
    dense_path = RESULTS_DIR / "dense_model.pt"
    torch.save(model.state_dict(), dense_path)
    dense_bytes = dense_path.stat().st_size

    values = []
    indices = []
    indptr = [0]
    for parameter in model.parameters():
        flat = parameter.detach().cpu().numpy().ravel()
        nz = np.flatnonzero(flat)
        values.append(flat[nz])
        indices.append(nz)
        indptr.append(indptr[-1] + len(nz))
    sparse_path = RESULTS_DIR / "sparse_model.npz"
    np.savez_compressed(
        sparse_path,
        values=np.concatenate(values),
        indices=np.concatenate(indices),
        indptr=np.asarray(indptr, dtype=np.int64),
    )
    return dense_bytes, sparse_path.stat().st_size


def csv_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_sparsity_plot(
    global_rows: list[dict], layer_rows: list[dict], structured_rows: list[dict]
) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        [row["sparsity"] for row in global_rows],
        [row["accuracy_percent"] for row in global_rows],
        marker="o",
        label="Global magnitude",
    )
    axis.plot(
        [row["sparsity"] for row in layer_rows],
        [row["accuracy_percent"] for row in layer_rows],
        marker="o",
        label="Per-layer magnitude",
    )
    axis.plot(
        [row["structured_fraction"] for row in structured_rows],
        [row["accuracy_percent"] for row in structured_rows],
        marker="o",
        label="Structured filter pruning",
    )
    axis.set_xlabel("Removed weights / filters")
    axis.set_ylabel("Official test accuracy (%)")
    axis.set_title("Fashion-MNIST pruning comparison")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "sparsity_accuracy.png", dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-epochs", type=int, default=5)
    parser.add_argument("--prune-epochs", type=int, default=3)
    parser.add_argument("--distill-epochs", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.baseline_epochs = 2
        args.prune_epochs = 1
        args.distill_epochs = 2

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_loader, test_loader = create_dataloaders(download=True)

    teacher = BaselineCNN()
    print(
        f"Baseline parameters: {parameter_count(teacher):,}; "
        f"target is approximately 1M",
        flush=True,
    )
    baseline_start = time.perf_counter()
    baseline_accuracy = train_model(
        teacher,
        train_loader,
        test_loader,
        device,
        args.baseline_epochs,
        "baseline",
    )
    baseline_seconds = time.perf_counter() - baseline_start
    baseline_parameters = parameter_count(teacher)
    baseline_macs = estimated_macs(teacher)
    baseline_latency = median_latency_ms(teacher)
    dense_bytes, sparse_bytes = dense_and_sparse_bytes(teacher)

    model_rows: list[dict] = [
        {
            "model": "oversized_teacher",
            "parameters": baseline_parameters,
            "accuracy": baseline_accuracy,
            "accuracy_percent": round(baseline_accuracy * 100, 4),
            "dense_bytes": dense_bytes,
            "latency_ms_batch1": round(baseline_latency, 6),
            "macs_per_image": baseline_macs,
            "wall_seconds_training": round(baseline_seconds, 3),
        }
    ]

    global_rows = []
    layer_rows = []
    sparsities = [0.0] if args.quick else SPARSITIES
    for sparsity in sparsities:
        for pruning_name, global_pruning, destination in (
            ("global", True, global_rows),
            ("layer", False, layer_rows),
        ):
            model = masked_model_copy(teacher)
            masks = prune_magnitude(model, sparsity, global_pruning)
            accuracy = (
                baseline_accuracy
                if sparsity == 0.0
                else train_model(
                    model,
                    train_loader,
                    test_loader,
                    device,
                    args.prune_epochs,
                    f"{pruning_name} sparsity {sparsity}",
                    masks,
                )
            )
            destination.append(
                {
                    "method": pruning_name,
                    "sparsity": sparsity,
                    "accuracy": accuracy,
                    "accuracy_percent": round(accuracy * 100, 4),
                    "parameters": parameter_count(model),
                    "latency_ms_batch1": round(median_latency_ms(model), 6),
                }
            )

    structured_rows = []
    structured_rates = [0.10] if args.quick else STRUCTURED_RATES
    for fraction in structured_rates:
        compact = prune_structured(teacher, fraction)
        accuracy = train_model(
            compact,
            train_loader,
            test_loader,
            device,
            args.prune_epochs,
            f"structured removal {fraction}",
        )
        compact_latency = median_latency_ms(compact)
        row = {
            "method": "structured",
            "structured_fraction": fraction,
            "accuracy": accuracy,
            "accuracy_percent": round(accuracy * 100, 4),
            "parameters": parameter_count(compact),
            "latency_ms_batch1": round(compact_latency, 6),
            "macs_per_image": estimated_macs(compact),
        }
        structured_rows.append(row)
        model_rows.append(
            {
                "model": f"structured_{int(fraction * 100)}",
                **row,
                "dense_bytes": dense_and_sparse_bytes(compact)[0],
                "wall_seconds_training": 0,
            }
        )

    create_sparsity_plot(global_rows, layer_rows, structured_rows)
    for name, rows in (
        ("global_pruning.csv", global_rows),
        ("layer_pruning.csv", layer_rows),
        ("structured_pruning.csv", structured_rows),
    ):
        fieldnames = list(rows[0].keys())
        csv_rows(RESULTS_DIR / name, fieldnames, rows)

    plain_student = StudentCNN()
    plain_accuracy = train_model(
        plain_student,
        train_loader,
        test_loader,
        device,
        args.distill_epochs,
        "plain student",
    )
    plain_parameters = parameter_count(plain_student)
    plain_latency = median_latency_ms(plain_student)
    plain_dense_bytes = dense_and_sparse_bytes(plain_student)[0]

    distilled_student = StudentCNN()
    distilled_accuracy = distillation_train(
        teacher,
        distilled_student,
        train_loader,
        test_loader,
        device,
        args.distill_epochs,
        temperature=4.0,
        alpha=0.5,
    )
    distilled_parameters = parameter_count(distilled_student)
    distilled_latency = median_latency_ms(distilled_student)
    distilled_dense_bytes = dense_and_sparse_bytes(distilled_student)[0]

    model_rows.extend(
        [
            {
                "model": "plain_student",
                "parameters": plain_parameters,
                "accuracy": plain_accuracy,
                "accuracy_percent": round(plain_accuracy * 100, 4),
                "dense_bytes": plain_dense_bytes,
                "latency_ms_batch1": round(plain_latency, 6),
                "macs_per_image": estimated_macs(plain_student),
                "wall_seconds_training": 0,
            },
            {
                "model": "distilled_student",
                "parameters": distilled_parameters,
                "accuracy": distilled_accuracy,
                "accuracy_percent": round(distilled_accuracy * 100, 4),
                "dense_bytes": distilled_dense_bytes,
                "latency_ms_batch1": round(distilled_latency, 6),
                "macs_per_image": estimated_macs(distilled_student),
                "wall_seconds_training": 0,
            },
        ]
    )

    model_fields = list(
        dict.fromkeys(key for row in model_rows for key in row.keys())
    )
    csv_rows(RESULTS_DIR / "model_comparison.csv", model_fields, model_rows)
    summary = {
        "device": str(device),
        "seed": SEED,
        "baseline_parameters": baseline_parameters,
        "baseline_accuracy": baseline_accuracy,
        "baseline_dense_bytes": dense_bytes,
        "baseline_sparse_bytes": sparse_bytes,
        "plain_student": {
            "parameters": plain_parameters,
            "accuracy": plain_accuracy,
            "latency_ms_batch1": plain_latency,
        },
        "distilled_student": {
            "parameters": distilled_parameters,
            "accuracy": distilled_accuracy,
            "latency_ms_batch1": distilled_latency,
        },
    }
    (RESULTS_DIR / "lab07_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
