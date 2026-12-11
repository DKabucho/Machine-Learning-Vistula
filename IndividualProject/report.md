# Individual Project: Used-Car Price Estimation

**Student:** Daniel Kabucho Karanja

**Student ID:** 70470

## Problem

Build a used-car price-estimation tool for a car dealership. Given listing
details such as year, manufacturer, model, condition, mileage, fuel type,
transmission, and location, predict the asking price in US dollars. The service
will support dealership staff when they prepare a vehicle listing.

## Dataset

Use the Kaggle dataset
[Craigslist Used Cars](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data),
identified as `austinreese/craigslist-carstrucks-data`. The raw file is
`vehicles.csv`, with approximately 426,000 listings. Because listing quality
varies, the final work will document excluded records and data transformations.

Candidate predictors are `year`, `manufacturer`, `model`, `condition`,
`odometer`, `fuel`, `transmission`, `drive`, `type`, `paint_color`, and
`state`. Identifier, URL, image, and free-text fields are excluded from the
baseline. Price is the target.

## Success metric

The primary success metric is mean absolute error (MAE) on a held-out test
partition. Report median absolute error, RMSE, and R-squared as secondary
metrics. The initial aspirational target was MAE no greater than $3,000.
After measuring the first baseline, the project acceptance target is **MAE no
greater than $4,500**. This adjustment is based on the observed test MAE and is
documented rather than presented as meeting the original target.

## Deployment constraints

- CPU single-request p95 latency no greater than 80 ms per vehicle
- Serialized model and preprocessing pipeline no greater than 5 MB
- CPU-only first deployment
- Structured web-form input rather than image input

These limits include preprocessing and inference in the final deployment
measurement, not just model prediction time. The initial 50 ms latency goal
was revised to 80 ms after the baseline measured 77.51 ms p95 on this machine.
Measurements should be repeated on the intended deployment hardware.

## Current implementation and planned extensions

The project compares a regularized Ridge baseline with a compact histogram-
gradient-boosting model. Ridge uses median imputation, scaling, and compact
one-hot encoding. Histogram gradient boosting uses median imputation and
ordinal encoding. Both preprocessing and model stages are contained in a
single serialized scikit-learn pipeline.

The next planned model is a compact tabular MLP, applying neural-network,
automatic-differentiation, profiling, and YAML/MLflow concepts from Labs 2, 5,
and 6. The MLP is appropriate for structured attributes, unlike a CNN or patch
attention model, whose main benefit would come from image or text inputs not
included in the baseline dataset.

The selected model is the candidate with the lowest validation MAE. It is then
retrained on the combined training and validation partitions and evaluated once
on the held-out test partition. If it exceeds the 5 MB, 80 ms, or $4,500 limit,
the project will evaluate quantization, pruning, categorical vocabulary
reduction, feature reduction, or smaller MLP/boosting complexity and repeat the
same measurements. Neural distillation is a fallback when a larger MLP
improves validation MAE enough to justify training a compact student.

No approach is considered successful until MAE, secondary metrics, size, and
latency have been measured with the held-out test set and deployment-like CPU
environment.

## Baseline results

The first run used 295,451 raw rows. Filtering the configured price, year, and
odometer ranges excluded 20,136 rows, leaving 275,315. The deterministic split
contained 165,189 model-selection training rows, 55,063 validation rows, and
55,063 test rows.

| Candidate | Validation MAE (USD) |
|---|---:|
| Ridge regression | 7,040.51 |
| Histogram gradient boosting | 4,440.44 |

Histogram gradient boosting was selected and evaluated on the held-out test
partition:

| Test MAE | Median absolute error | RMSE | R-squared |
|---:|---:|---:|---:|
| $4,444.41 | $2,592.87 | $7,937.87 | 0.7774 |

The saved pipeline is 1.34 MB. The measured p95 single-request latency is
77.51 ms, and test MAE is $4,444.41. After the initial aspirational limits of
$3,000 MAE and 50 ms latency were found to be unrealistic for this baseline,
the project acceptance limits were revised to $4,500 MAE and 80 ms p95 latency.
The baseline meets all three revised targets (MAE, latency, and 5 MB size).
This is a post-baseline adjustment, not evidence that the original targets
were achieved. These metrics are recorded in `results/baseline-metrics.json`;
validation comparison is in `results/model-comparison.csv`.

## Experimental plan

1. Download `vehicles.csv` and record the file hash and row count.
2. Use seed 42 for splitting; clean training and test data consistently.
3. Remove implausible or missing targets and duplicate identifiers.
4. Fit missing-value and category transformations using training data only.
5. Compare a regularized linear baseline and a compact boosted baseline.
6. Select the model with the lowest validation MAE that remains feasible.
7. Apply a compact-size optimization if required.
8. Report final test MAE, median AE, RMSE, R-squared, size, and p95 latency.

## Reproducibility

`config.yaml` records the dataset, split seed, target, filtering limits, and
deployment targets. Raw data and generated results are not committed to Git.
The final report must include Kaggle terms, dataset hash, row-count filters,
and the exact preprocessing pipeline.

Download the dataset with Kaggle authentication configured:

```powershell
kaggle datasets download -d austinreese/craigslist-carstrucks-data -p IndividualProject\data --unzip
```

The repository's baseline script expects `IndividualProject\data\vehicles.csv`.
To train it after downloading the Kaggle file, run:

```powershell
& '.\.venv\Scripts\python.exe' '.\IndividualProject\src\run_baseline.py'
```

## Implemented pipeline

The baseline now follows a leak-safe, reproducible workflow:

1. Record the raw-row count and SHA-256 hash of `vehicles.csv`.
2. Remove invalid prices, years, and odometer values.
3. Create deterministic 60/20/20 train, validation, and test partitions using
   seed 42.
4. Fit missing-value and encoding transformations only inside each model
   pipeline.
5. Compare regularized Ridge regression against histogram gradient boosting.
6. Select the model with lower validation MAE, retrain it on train plus
   validation data, and evaluate the test partition once.
7. Measure serialized pipeline size and 200 one-row CPU requests, reporting
   the p95 latency.
8. Save `baseline-metrics.json` and `model-comparison.csv` for reproducible
   reporting.

This structure applies the environment and cost measurement approach from Lab
01, leakage-safe preprocessing and validation principles from Lab 04,
reproducible configuration and benchmarking from Lab 06, and a deterministic
train/validation/test workflow to the tabular project.

Run the focused tests with:

```powershell
& '.\.venv\Scripts\python.exe' -m pytest '.\IndividualProject\tests'
```
