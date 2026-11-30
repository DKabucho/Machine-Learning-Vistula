# Lab 7 - Compression: pruning and distillation

## Reproducible run

Run from the repository root with the repository virtual environment:

```powershell
..\.venv\Scripts\python.exe Lab07/src/train.py
..\.venv\Scripts\python.exe -m pytest Lab07/tests/test_train.py -q
```

Use `Lab07/src/train.py --quick` for a short end-to-end smoke run. The full
results use seed 42, Fashion-MNIST, Adam at learning rate 0.001, batch size
128, five baseline epochs, three pruning fine-tuning epochs, and five epochs
for each student. The experiment ran on CPU-only hardware.

Generated evidence is in [`results/`](./results/):

- [`sparsity_accuracy.png`](./results/sparsity_accuracy.png)
- [`global_pruning.csv`](./results/global_pruning.csv)
- [`layer_pruning.csv`](./results/layer_pruning.csv)
- [`structured_pruning.csv`](./results/structured_pruning.csv)
- [`model_comparison.csv`](./results/model_comparison.csv)
- [`lab07_results.json`](./results/lab07_results.json)

## Oversized baseline

The teacher has 1,026,314 parameters and is therefore close to 1M parameters.
After five epochs it reached 91.74% test accuracy. The dense
`state_dict` serialization is 4,109,296 bytes (3.92 MiB). CPU batch-1 median
latency was 1.0991 ms in the model-comparison benchmark and 1.79365 ms in the
baseline row of the global pruning benchmark; repeated benchmark conditions
produce slightly different medians, so trends should not be interpreted from
sub-millisecond differences.

## Magnitude pruning

### Global and per-layer sparsity

| Sparsity | Global accuracy | Per-layer accuracy |
|---:|---:|---:|
| 0% | 91.74% | 91.74% |
| 25% | 91.95% | 91.65% |
| 50% | 92.30% | 92.32% |
| 75% | 92.28% | 92.31% |
| 90% | 92.36% | 90.93% |
| 95% | 92.35% | 88.62% |

![Accuracy against pruning sparsity](./results/sparsity_accuracy.png)

For this already well-trained network and a short fine-tuning budget, moderate
global pruning did not reduce accuracy; 95% global sparsity retained 92.35%.
Per-layer pruning remained close through 75%, then fell more sharply at 90%
and 95%. Three epochs of fine-tuning are not sufficient to prove that a
method is inherently superior, but they do show that global ranking is more
robust than equal-budget per-layer ranking in this run.

### Structured filter pruning

| Filter removal | Parameters | Accuracy | Batch-1 CPU latency | Approx. MACs/image |
|---:|---:|---:|---:|---:|
| 10% | 902,563 | 92.51% | 1.0976 ms | 1,156,254,776 |
| 25% | 728,618 | 92.17% | 0.86525 ms | 671,228,416 |
| 50% | 458,570 | 91.91% | 0.67985 ms | 199,502,336 |

Structured pruning is genuine architecture reduction: filters and connected
channels are removed, so parameter count and approximate compute fall. Its
accuracy remained above 91.9% at 50% filter removal. This is more promising
for deployment than unstructured zero masks because dense kernels can actually
execute a smaller weight tensor.

## Latency and storage

The 95%-masked dense model still has 1,026,314 parameters and the same dense
tensor shape. It therefore should not be expected to run faster on ordinary
CPU dense convolution or matrix kernels. The measured median latency is near
the baseline and can vary with CPU cache and thread scheduling.

The teacher's dense PyTorch serialization is 4,109,296 bytes. The custom sparse
NumPy export is 5,367,133 bytes for the unpruned teacher. The sparse format is
larger here because it stores indices and `.npz` metadata and is not a
compressed sparse-tensor runtime format. This demonstrates that sparsity does
not guarantee smaller on-disk size: sparse indices and format overhead can
outweigh the saved weights unless specialized compression is used. At 95%
sparsity, an index-free compressed format would need less than the dense size,
but the CSR-like export used here does not realize that advantage for this
small, non-optimized serialized example.

Unstructured sparsity rarely speeds dense CPU kernels because:

1. Weight-zeroing does not change matrix or convolution dimensions.
2. Dense kernels still perform multiply-add work and do not exploit arbitrary
   zero positions.
3. Sparse kernels require index lookup or irregular memory access.
4. Zero removal can cost more due to branch or indirection overhead.

## Distillation

The plain student has 119,530 parameters. In the full run it reached 90.47%
test accuracy and 0.60605 ms batch-1 median CPU latency. The distilled student
used `T=4`, `alpha=0.5`, and the same 119,530-parameter architecture. It reached
89.80% accuracy and 0.56725 ms median CPU latency.

The distilled result did not improve test accuracy over the plain student in
this run; the plain student led by 0.67 percentage points. The distilled
student was slightly faster in the measured median, but the difference is
small and is not evidence of a guaranteed latency gain. Distillation is
successful here as a defined comparison with a compact student, but this
teacher/student setup did not produce the intended accuracy win.

Both students serialize to 481,584 bytes and use an approximate 66.8M MACs per
image. They are about 88.4% smaller in parameters than the teacher:

\[
1-\frac{119530}{1026314}\approx 88.4\%.
\]

## Chapter 9 efficiency-pillars summary

| Pillar | Observation | Evidence / conclusion |
|---|---|---|
| Data | The final data effort is unchanged: a normalized Fashion-MNIST 55,000/5,000 train/validation split and the official test set. | Distillation transfers teacher information; the number of training examples is not reduced. |
| Model | Global 95% pruning retained 92.35% accuracy. Per-layer 95% pruning fell to 88.62%. Structured 50% filter removal retained 91.91% with 458,570 parameters. | Structured pruning gives a real smaller dense model and should be preferred for deployment when throughput is the target. |
| Compute | Approximate MACs fell from 1.589B/image for the teacher to 199.5M/image at 50% structured removal, and to 66.8M/image for the students. | MAC reduction is only a hardware-independent proxy; the 50%-structured model had 0.67985 ms median CPU latency. |
| Energy | Direct joule/metre measurements were not available from this CPU-only environment; no energy claim is fabricated. Wall training time for the baseline was 383.176 s, and lower MACs/parameter counts indicate lower likely inference energy. | Report reduced MACs and wall measurements separately; measure joules on the target deployment device before claiming energy savings. |

## Conclusion

The experiment shows that compression is not a single trade-off. Moderate
global magnitude pruning preserved accuracy and is a good storage/quality
experiment, but zero-masked weights need sparse runtime support to produce
real speed gains. Structured pruning created a smaller dense architecture:
50% filter removal reduced parameters from 1,026,314 to 458,570 and retained
91.91% accuracy. The 119,530-parameter plain student reached 90.47%, much closer
to the 91.74% teacher than its parameter count alone suggests. Distillation
produced a student with nearly identical size and slightly lower latency in
this run, but did not improve accuracy over plain training. A production
choice should use structured pruning or a compact architecture when CPU latency
and compute matter, and distillation only after a validated teacher/student
configuration improves or preserves the plain-student target.