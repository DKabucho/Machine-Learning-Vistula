from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path
import importlib.metadata

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


LAB_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = LAB_ROOT.parent
DATA_DIR = REPOSITORY_ROOT / "Lab03" / "data"
RESULTS_DIR = LAB_ROOT / "results"
SEED = 42
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
THREAD_COUNTS = [1, 2, 4, 8]
MATRIX_SIZES = [128, 256, 512, 1024, 2048]


class FashionCNN(nn.Module):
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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def percentile(values: list[float], percentile_value: float) -> float:
    return float(np.percentile(np.asarray(values), percentile_value))


def median_seconds(samples: list[float]) -> float:
    return statistics.median(samples)


def get_cpu_peak_gflops(cpu_name: str) -> tuple[float, str]:
    """Estimate peak CPU throughput; an exact published value must be checked for the CPU model."""
    max_threads = os.cpu_count() or 1
    base_gflops = 0.0
    cpu_lower = cpu_name.lower()
    if "model 158" in cpu_lower:
        # Intel Core i7-7700HQ: 4 cores, 2.8 GHz base, AVX2 32 FP32 FLOP/cycle.
        base_gflops = 358.4
    known_peaks = {
        "intel": 100.0,
        "amd": 100.0,
        "apple": 100.0,
        "ryzen": 100.0,
    }
    if base_gflops == 0.0:
        for key, peak in known_peaks.items():
            if key in cpu_lower:
                base_gflops = peak
                break
    if base_gflops == 0.0:
        base_gflops = 50.0
    if "model 158" in cpu_lower:
        peak = base_gflops
    else:
        peak = base_gflops * min(max_threads, 16) / 16.0
    return peak, "estimated from CPU model family and available logical CPUs; verify with CPU vendor data"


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
    train_loader = DataLoader(
        train, batch_size=128, shuffle=True, num_workers=0, generator=generator
    )
    test_loader = DataLoader(test, batch_size=128, shuffle=False, num_workers=0)
    return train_loader, test_loader


def benchmark_latency(model: nn.Module, image: torch.Tensor) -> dict:
    model.eval()
    with torch.inference_mode():
        cold_start = time.perf_counter()
        model(image)
        cold_ms = (time.perf_counter() - cold_start) * 1000.0

        warmup_durations = []
        for _ in range(10):
            start = time.perf_counter()
            model(image)
            warmup_durations.append((time.perf_counter() - start) * 1000.0)

        durations = []
        for _ in range(100):
            start = time.perf_counter()
            model(image)
            durations.append((time.perf_counter() - start) * 1000.0)

    warmup_median = statistics.median(warmup_durations)
    return {
        "cold_start_ms": cold_ms,
        "warmup_median_ms": warmup_median,
        "p50_ms": percentile(durations, 50),
        "p95_ms": percentile(durations, 95),
        "p99_ms": percentile(durations, 99),
        "mean_ms": statistics.mean(durations),
        "durations_ms": durations,
    }


def benchmark_throughput(model: nn.Module) -> list[dict]:
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch_size in BATCH_SIZES:
            image = torch.randn(batch_size, 1, 28, 28)
            for _ in range(10):
                model(image)
            durations = []
            for _ in range(20):
                start = time.perf_counter()
                model(image)
                durations.append(time.perf_counter() - start)
            mean_seconds = statistics.mean(durations)
            rows.append({
                "batch_size": batch_size,
                "mean_seconds": mean_seconds,
                "samples_per_second": batch_size / mean_seconds,
            })
    return rows


def benchmark_thread_scaling(model: nn.Module) -> list[dict]:
    model.eval()
    image = torch.randn(1, 1, 28, 28)
    available_threads = os.cpu_count() or 1
    thread_counts = THREAD_COUNTS + [available_threads]
    thread_counts = sorted(set(value for value in thread_counts if value <= available_threads))
    baseline = None
    rows = []
    with torch.inference_mode():
        for thread_count in thread_counts:
            torch.set_num_threads(thread_count)
            for _ in range(10):
                model(image)
            durations = []
            for _ in range(50):
                start = time.perf_counter()
                model(image)
                durations.append((time.perf_counter() - start) * 1000.0)
            median_ms = statistics.median(durations)
            if baseline is None:
                baseline = median_ms
            rows.append({
                "threads": thread_count,
                "median_latency_ms": median_ms,
                "speedup": baseline / median_ms,
                "ideal_speedup": thread_count / thread_counts[0],
            })
    return rows


def benchmark_roofline() -> tuple[list[dict], list[dict]]:
    matrix_rows = []
    for size in MATRIX_SIZES:
        left = torch.randn(size, size)
        right = torch.randn(size, size)
        with torch.inference_mode():
            for _ in range(3):
                torch.matmul(left, right)
            durations = []
            repetitions = 3 if size >= 1024 else 10
            for _ in range(repetitions):
                start = time.perf_counter()
                torch.matmul(left, right)
                durations.append(time.perf_counter() - start)
        elapsed = statistics.median(durations)
        flops = 2.0 * size ** 3
        matrix_rows.append({
            "size": size,
            "time_seconds": elapsed,
            "achieved_gflops": flops / elapsed / 1e9,
            "arithmetic_intensity_flop_per_byte": size / 6.0,
        })

    element_rows = []
    for size in [1_048_576, 4_194_304, 16_777_216]:
        first = torch.randn(size)
        second = torch.randn(size)
        for _ in range(3):
            torch.add(first, second)
        durations = []
        for _ in range(20):
            start = time.perf_counter()
            torch.add(first, second)
            durations.append(time.perf_counter() - start)
        elapsed = statistics.median(durations)
        bytes_moved = 3 * 4 * size
        element_rows.append({
            "size": size,
            "time_seconds": elapsed,
            "achieved_gbps": bytes_moved / elapsed / 1e9,
        })
    return matrix_rows, element_rows


def emissions_for_training_and_inference(
    train_loader: DataLoader, model: nn.Module
) -> dict:
    try:
        from codecarbon import EmissionsTracker
    except Exception as exc:
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    emissions = {"available": True}
    training_tracker = EmissionsTracker(
        project_name="lab09_training",
        output_dir=str(RESULTS_DIR),
        log_level="error",
    )
    training_tracker.start()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    images, labels = next(iter(train_loader))
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(images), labels)
    loss.backward()
    optimizer.step()
    training_emissions_kg = training_tracker.stop()
    emissions["training_emissions_kg"] = (
        float(training_emissions_kg) if training_emissions_kg is not None else None
    )

    tracker = EmissionsTracker(
        project_name="lab09_inference",
        output_dir=str(RESULTS_DIR),
        log_level="error",
    )
    tracker.start()
    model.eval()
    inference_image = torch.randn(1, 1, 28, 28)
    with torch.inference_mode():
        for _ in range(100):
            model(inference_image)
    inference_emissions_kg = tracker.stop()
    emissions["inference_emissions_kg"] = (
        float(inference_emissions_kg) if inference_emissions_kg is not None else None
    )
    emissions["note"] = (
        "CodeCarbon estimates are affected by missing RAPL power counters, "
        "regional carbon-intensity data, device type, and tracker overhead."
    )
    return emissions


def benchmark_pytorch_vs_onnx(model: nn.Module, image: torch.Tensor) -> dict:
    model.cpu().eval()
    onnx_path = RESULTS_DIR / "fashion_cnn.onnx"
    try:
        torch.onnx.export(
            model,
            image,
            onnx_path,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = torch.get_num_threads()
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        input_numpy = image.numpy()
        with torch.inference_mode():
            torch_latencies = []
            for _ in range(10):
                model(image)
            for _ in range(100):
                start = time.perf_counter()
                model(image)
                torch_latencies.append((time.perf_counter() - start) * 1000.0)

            ort_latencies = []
            for _ in range(10):
                session.run(None, {"input": input_numpy})
            for _ in range(100):
                start = time.perf_counter()
                session.run(None, {"input": input_numpy})
                ort_latencies.append((time.perf_counter() - start) * 1000.0)

        return {
            "pytorch_median_ms": statistics.median(torch_latencies),
            "pytorch_p95_ms": percentile(torch_latencies, 95),
            "ort_median_ms": statistics.median(ort_latencies),
            "ort_p95_ms": percentile(ort_latencies, 95),
            "median_difference_ms": statistics.median(torch_latencies)
            - statistics.median(ort_latencies),
            "run_to_run_median_variation_ms": (
                np.percentile(torch_latencies, 95)
                - np.percentile(torch_latencies, 5)
            ),
        }
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def save_latency_plot(durations: list[float], latency: dict) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.hist(durations, bins=30, edgecolor="black", alpha=0.75)
    for name, value in [("p50", latency["p50_ms"]), ("p95", latency["p95_ms"]), ("p99", latency["p99_ms"])]:
        axis.axvline(value, linestyle="--", label=f"{name}: {value:.3f} ms")
    axis.set_xlabel("Single-sample latency (ms)")
    axis.set_ylabel("Frequency")
    axis.set_title("Fashion-MNIST CNN latency histogram")
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "latency_histogram.png", dpi=150)
    plt.close(figure)


def save_scaling_plots(throughput: list[dict], thread_rows: list[dict]) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(
        [row["batch_size"] for row in throughput],
        [row["samples_per_second"] for row in throughput],
        marker="o",
    )
    axis.set_xlabel("Batch size")
    axis.set_ylabel("Throughput (samples/s)")
    axis.set_title("Throughput scaling")
    axis.set_xscale("log", base=2)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "throughput_vs_batch.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(
        [row["threads"] for row in thread_rows],
        [row["speedup"] for row in thread_rows],
        marker="o",
        label="Measured",
    )
    axis.plot(
        [row["threads"] for row in thread_rows],
        [row["ideal_speedup"] for row in thread_rows],
        linestyle="--",
        label="Ideal linear",
    )
    axis.set_xlabel("CPU threads")
    axis.set_ylabel("Speedup relative to 1 thread")
    axis.set_title("CPU thread scaling")
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "thread_speedup.png", dpi=150)
    plt.close(figure)


def save_roofline_plot(matrix_rows: list[dict], element_rows: list[dict], peak_gflops: float) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    sizes = [row["size"] for row in matrix_rows]
    intensities = [row["arithmetic_intensity_flop_per_byte"] for row in matrix_rows]
    achieved = [row["achieved_gflops"] for row in matrix_rows]
    axis.plot(intensities, achieved, marker="o", label="Matrix multiplication")
    axis.scatter([1.0] * len(element_rows), [row["achieved_gbps"] / 1_000.0 for row in element_rows],
                 marker="x", label="Element-wise add")
    axis.axhline(peak_gflops, linestyle="--", label=f"Estimated peak {peak_gflops:.1f} GFLOP/s")
    axis.set_xlabel("Arithmetic intensity (FLOP/byte)")
    axis.set_ylabel("Achieved (GFLOP/s, add: GB/s = GFLOP/s proxy)")
    axis.set_title("Roofline-style evidence")
    axis.set_xscale("log")
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "roofline.png", dpi=150)
    plt.close(figure)


def write_csv(name: str, fieldnames: list[str], rows: list[dict]) -> None:
    with (RESULTS_DIR / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(os.cpu_count() or 1)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = create_dataloaders(download=args.download)
    model = FashionCNN()
    model.cpu().eval()
    test_image = next(iter(test_loader))[0][:1]

    protocol = {
        "workload": "single-sample Fashion-MNIST CNN inference",
        "model": "32/64-channel 2-convolution CNN",
        "dataset": "FashionMNIST test set",
        "metric": "latency percentiles (ms) and throughput (samples/s)",
        "warmup_repetitions": 10,
        "measurement_repetitions": 100,
        "seed": SEED,
        "controlled_conditions": [
            "Close unnecessary applications before benchmarking",
            "Connect laptop to AC power",
            "Run from the same Python environment and repository",
            "Use CPU only",
        ],
    }
    (RESULTS_DIR / "benchmark_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    latency = benchmark_latency(model, test_image)
    throughput = benchmark_throughput(model)
    thread_rows = benchmark_thread_scaling(model)
    matrix_rows, element_rows = benchmark_roofline()
    cpu_name = platform.processor() or platform.platform()
    peak_gflops, peak_note = get_cpu_peak_gflops(cpu_name)

    for row in matrix_rows:
        row["classification"] = (
            "compute-bound" if row["achieved_gflops"] > 0.4 * peak_gflops
            else "memory-bound"
        )
    for row in element_rows:
        row["classification"] = (
            "memory-bound" if row["achieved_gbps"] < peak_gflops
            else "compute-bound"
        )

    emissions = emissions_for_training_and_inference(train_loader, model)
    runtime_comparison = benchmark_pytorch_vs_onnx(model, test_image)

    save_latency_plot(latency["durations_ms"], latency)
    save_scaling_plots(throughput, thread_rows)
    save_roofline_plot(matrix_rows, element_rows, peak_gflops)

    write_csv(
        "throughput.csv",
        ["batch_size", "mean_seconds", "samples_per_second"],
        throughput,
    )
    write_csv(
        "thread_scaling.csv",
        ["threads", "median_latency_ms", "speedup", "ideal_speedup"],
        thread_rows,
    )
    write_csv(
        "matrix_roofline.csv",
        ["size", "time_seconds", "achieved_gflops", "arithmetic_intensity_flop_per_byte", "classification"],
        matrix_rows,
    )
    write_csv(
        "element_roofline.csv",
        ["size", "time_seconds", "achieved_gbps", "classification"],
        element_rows,
    )

    summary = {
        "environment": {
            "python": sys.version.split()[0],
            "torch": importlib.metadata.version("torch"),
            "platform": platform.platform(),
            "cpu": cpu_name,
            "logical_cpus": os.cpu_count(),
            "seed": SEED,
        },
        "protocol": protocol,
        "latency": {key: value for key, value in latency.items() if key != "durations_ms"},
        "throughput": throughput,
        "thread_scaling": thread_rows,
        "roofline": {
            "peak_gflops": peak_gflops,
            "peak_note": peak_note,
            "matrix_multiplications": matrix_rows,
            "element_wise_add": element_rows,
        },
        "emissions": emissions,
        "runtime_comparison": runtime_comparison,
    }
    (RESULTS_DIR / "lab09_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
