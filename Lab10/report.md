# Lab 10: Deployment and MLOps

## 1. Final model and schema

The selected artifact is `Lab08/results/baseline.onnx`. Lab 8 reported 87.54%
test accuracy, with exported float32 ONNX behavior agreeing with PyTorch within
the required error bound. The deployment threshold is therefore:

`0.8754 - 0.02 = 0.8554`

The REST input is a JSON object containing `image`: exactly 28 rows by 28 columns
of finite float32 values in `[0, 1]`. The service normalizes the input with
Fashion-MNIST mean 0.2860 and standard deviation 0.3530 before ONNX inference.
The output contains class 0-9 probabilities, the predicted class, and confidence.
Invalid shape or range returns HTTP 400 with a clear schema error.

## 2. API and tests

`Lab10/src/service.py` loads `baseline.onnx` once during FastAPI startup and exposes:

- `GET /health`
- `POST /predict`

Run:

```powershell
& '.\.venv\Scripts\python.exe' -m uvicorn Lab10.src.service:app --host 127.0.0.1 --port 8000
& '.\.venv\Scripts\python.exe' -m pytest '.\Lab10\tests' -q
```

The passing local run produced `9 passed`. Tests cover preprocessing, model
shape, health, prediction, invalid shape/range, drift, and a fixed first 1000
Fashion-MNIST test images. The regression accuracy test requires at least
85.54%.

## 3. Online load test

The service was started locally on Windows and tested with Locust for 12 seconds
at each required concurrency. A batch-1 raw Fashion-MNIST image was submitted to
`/predict`.

| Concurrency | p50 (ms) | p95 (ms) | p99 (ms) | Requests | Failures | Req/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 6 | 8 | 250 | 0 | 23.24 |
| 10 | 10 | 21 | 30 | 2463 | 0 | 224.48 |
| 50 | 89 | 120 | 210 | 4501 | 0 | 398.56 |
| 100 | 210 | 260 | 430 | 4576 | 0 | 402.53 |

Complete Locust CSV evidence is in `Lab10/results/`. Compared with Lab 9,
offline batch-1 latency was 0.632 ms p50, 1.868 ms p95, and 4.012 ms p99.
The online p50/p95/p99 at concurrency 1 were 4/6/8 ms. This includes HTTP,
serialization, FastAPI, and ONNX Runtime overhead, and therefore is materially
higher than the direct in-process Lab 9 measurements. Latency rises sharply
under 50 and 100 concurrent users because the local service is queueing work,
while throughput approaches 400 req/s rather than continuing to scale.

Reproduce:

```powershell
& '.\.venv\Scripts\python.exe' -m locust -f '.\Lab10\locustfile.py' --headless --host 'http://127.0.0.1:8000' --users 100 --spawn-rate 100 --run-time 12s --csv '.\Lab10\results\locust_100'
```

## 4. Continuous integration

`.github/workflows/lab10.yml` installs `requirements.txt` and runs
`python -m pytest Lab10/tests -q` on every push and pull request. The final
passing local CI-equivalent run was `9 passed`.

Before the final fix, a deliberately invalid NaN payload was added and exposed
the non-JSON-serializable validation-response failure. That run failed and
was then fixed with a custom HTTP 400 validation handler. To demonstrate
a failing GitHub run on demand, temporarily change a test threshold to an
impossible value or run `python -m pytest Lab10/tests -q -k test_predict_never_exists`;
restore the source afterward. The reported passing workflow run is the
repository's normal test state.

## 5. Monitoring and drift

Every `/predict` call appends JSON Lines to `Lab10/logs/requests.jsonl` with
timestamp, SHA-256 input hash, prediction, confidence, and latency.

`Lab10/src/drift.py` compares a recent pixel distribution with a reference using
KS and PSI. It writes to `Lab10/logs/alerts.jsonl`. A simulated +0.35 input shift
produced:

- KS statistic: `0.35`
- p-value: `4.055626775111564e-272`
- PSI: `6.570120031630949`
- Alert: `true`

The demonstration is reproducible with:

```powershell
& '.\.venv\Scripts\python.exe' '.\Lab10\src\drift.py' --shift 0.35
```

## 6. Retraining trigger policy

Trigger retraining if either condition occurs:

1. A drift alert (`p < 0.01` or `PSI > 0.2`) is observed on three consecutive
   calendar days.
2. Rolling labeled accuracy drops by more than 5 percentage points from the
   approved baseline.

Before retraining, freeze the triggering window, validate label and input
quality, train in a reproducible environment, require fixed-1000 accuracy at
least 85.54%, run the full API suite, and promote only after a staged canary.

## 7. Hidden technical debt

1. **Reference and monitoring fragmentation:** the in-memory pixel reference is
   synthetic in this lab, while production should use a versioned immutable
   training reference. Drift logs also do not currently aggregate a daily alert
   state or accuracy feedback.
2. **Model/config coupling:** preprocessing constants, model path, accuracy
   threshold, and deployment settings are spread across source and report files.
   This makes silent model/preprocessing mismatch or accidental threshold drift
   likely; they should become a versioned model card/configuration artifact.