# Lab 9: Benchmarking and Acceleration Concepts

Run `python Lab09/src/benchmark.py --download` to reproduce the benchmark.
The benchmark writes machine-readable and plot evidence into `Lab09/results/`.

## 1. Benchmark protocol

The protocol is `Lab09/results/benchmark_protocol.json`. It fixes the workload,
Fashion-MNIST CNN, seed 42, warm-up 10, 100 repetitions, percentiles, and throughput
metric before measurements. Conditions include closing unnecessary applications and
using AC power.

## 2. Single-sample latency

Measured on Windows, Intel64 Family 6 Model 158, with PyTorch 2.3.1:

- Cold start: 10.609 ms
- Warm p50: 0.632 ms
- Warm p95: 1.868 ms
- Warm p99: 4.012 ms

The histogram is `latency_histogram.png`. The first inference is about 16.9 times
slower than the warmed p50, so this run shows a clear cold-start effect.

## 3. Throughput scaling

See `throughput_vs_batch.png` and `throughput.csv`. Throughput rises from
1,440 samples/s at batch 1 to 5,097 samples/s at batch 128, with no stable plateau.
Within the required batch range, no saturation batch was reached.

## 4. CPU thread scaling

See `thread_speedup.png` and `thread_scaling.csv`. Measured speedups are 1.00x,
1.37x, 1.60x, 1.77x, and 1.55x for 1, 2, 4, 8, and 12 threads. Performance peaks
at 8 threads, while 12 threads is slower. Scaling is far below ideal linear scaling
and shows diminishing returns plus oversubscription at 12 threads.

## 5. Roofline-style classification

See `roofline.png`, `matrix_roofline.csv`, and `element_roofline.csv`. The script
uses:

- Matrix multiply: achieved FLOP/s = `2*n^3/time`
- Element-wise add: achieved bandwidth = `3*4*N/time`
- The CPU peak is a 358.4 GFLOP/s FP32 base-frequency estimate for an Intel family
  6 model 158 CPU; exact published vendor data for the installed model is required
  for a definitive roofline.

| n | Achieved GFLOP/s | Classification |
|---|---:|---|
| 128 | 103.31 | Memory-bound |
| 256 | 218.88 | Compute-bound |
| 512 | 268.60 | Compute-bound |
| 1024 | 273.30 | Compute-bound |
| 2048 | 344.76 | Compute-bound |

Element-wise add achieved 29.86, 17.57, and 15.93 GB/s for 1 Mi, 4 Mi, and 16 Mi
elements and is classified memory-bound.

## 6. Energy and carbon

CodeCarbon estimated 8.261e-7 kg CO2e for one training batch and 8.527e-7 kg CO2e
for 100 inference passes (0.826 and 0.853 mg CO2e). These estimates are not
metering-grade measurements: unsupported RAPL counters, missing GPU/region data,
device estimation, package overhead, and grid carbon intensity can affect them.

## 7. PyTorch versus ONNX Runtime

PyTorch median/p95 were 0.623/1.062 ms; ONNX Runtime median/p95 were 0.082/0.132 ms.
The median difference was 0.541 ms, slightly above the 0.502 ms observed PyTorch
spread. Because this is only one run and the margin is small, the result remains
provisional until repeated runs confirm it.