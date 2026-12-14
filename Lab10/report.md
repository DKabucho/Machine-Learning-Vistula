# Lab 10: Deployment and MLOps

## 1. Final model and schema

The selected artifact is `Lab08/results/baseline.onnx`. Lab 8 reported 87.54%
test accuracy, with exported float32 ONNX behavior agreeing with PyTorch within
the required error bound. The deployment threshold is therefore:

`0.8754 - 0.02 = 0.8554`

The REST input is a JSON object containing `image`: exactly 28 rows by 28 columns
of finite float32 grayscale pixels scaled to `[0, 1]`. The service applies the
Fashion-MNIST mean 0.2860 and standard deviation 0.3530 before ONNX inference,
producing the model's normalized float32 tensor.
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

The passing local run produced `11 passed`. Tests cover preprocessing, health,
prediction, HTTP 400 input validation, online drift logging, and a fixed first
1000 Fashion-MNIST test images. The regression accuracy test requires at least
85.54%.

## 3. Online load test

The service was started locally on Windows and tested with Locust for 12 seconds
at each required concurrency. A batch-1 raw Fashion-MNIST image was submitted to
`/predict`.

| Concurrency | p50 (ms) | p95 (ms) | p99 (ms) | Requests | Failures | Req/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 10 | 11 | 252 | 0 | 23.28 |
| 10 | 11 | 26 | 43 | 2189 | 0 | 218.03 |
| 50 | 100 | 140 | 220 | 3906 | 0 | 354.27 |
| 100 | 250 | 300 | 550 | 3793 | 0 | 343.92 |

Complete Locust CSV evidence is in `Lab10/results/`. Compared with Lab 9,
offline batch-1 latency was 0.632 ms p50, 1.868 ms p95, and 4.012 ms p99.
The online p50/p95/p99 at concurrency 1 were 5/10/11 ms. This includes HTTP,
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
`python -m pytest Lab10/tests -q` on every push and pull request. GitHub Actions
run [#2](https://github.com/DKabucho/Machine-Learning-Vistula/actions/runs/49294702247)
passed on `main` for commit `82d4c9a`; dependency installation and the test job
both succeeded.

The earlier GitHub Actions
[run #1](https://github.com/DKabucho/Machine-Learning-Vistula/actions/runs/49023798867)
failed because the regression test requested Fashion-MNIST with
`download=False`, and the hosted runner had no cached dataset. The test now uses
`download=True`, and the subsequent run passed.

**Deliberate-failure evidence is still outstanding.** Run #1 was an unintended
environment failure, not a deliberately induced failure. During development,
a local invalid-NaN request exposed an error in the validation response; that
was fixed and is now covered by the passing HTTP 400 test. It does not count as
a deliberately failing GitHub Actions run.

## 5. Monitoring and drift

Every `/predict` call appends JSON Lines to `Lab10/logs/requests.jsonl` with
timestamp, SHA-256 input hash, prediction, confidence, and latency.

`Lab10/results/training_reference.npy` is a deterministic sample of 20,000
pixels from the Fashion-MNIST training set. The API compares each full recent
5,000-pixel window to that training reference using KS and PSI and appends the
result to `Lab10/logs/alerts.jsonl`. Build the reference from the locally cached
training data with `& '.\.venv\Scripts\python.exe' -m Lab10.src.drift --build-reference`.

The drift simulation shifts actual sampled training-reference pixels by +0.35.
Its alert evidence is:

- KS statistic: `0.6257`
- p-value: `0.0` (below floating-point representable range)
- PSI: `14.769271672577128`
- Alert: `true`

The demonstration is reproducible with:

```powershell
& '.\.venv\Scripts\python.exe' -m Lab10.src.drift --shift 0.35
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

1. **Monitoring operations:** the service logs per-window alerts but does not
   aggregate daily alert state or ingest labeled accuracy feedback; the
   three-day and accuracy-drop triggers still need an operational scheduler.
2. **Model/config coupling:** preprocessing constants, model path, accuracy
   threshold, and deployment settings are spread across source and report files.
   This makes silent model/preprocessing mismatch or accidental threshold drift
   likely; they should become a versioned model card/configuration artifact.