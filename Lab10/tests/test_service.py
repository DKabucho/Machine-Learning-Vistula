import json
from pathlib import Path

import numpy as np
import pytest
import onnxruntime as ort
from torchvision import datasets, transforms
from fastapi.testclient import TestClient

LAB_ROOT = Path(__file__).resolve().parents[1]

from Lab10.src.drift import evaluate_drift
from Lab10.src import service
from Lab10.src.service import RECENT_PIXEL_WINDOW, app, preprocess


@pytest.fixture()
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_preprocessing_shape_and_normalization() -> None:
    image = np.zeros((28, 28), dtype=np.float32).tolist()
    result = preprocess(image)
    assert result.shape == (1, 1, 28, 28)
    assert result.dtype == np.float32
    assert abs(float(result[0, 0, 0, 0]) - ((0.0 - 0.2860) / 0.3530)) < 1e-6


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict(client: TestClient) -> None:
    response = client.post("/predict", json={"image": np.zeros((28, 28)).tolist()})
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["prediction"] <= 9
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-5


@pytest.mark.parametrize(
    "payload",
    [
        {"image": np.zeros((27, 28)).tolist()},
        {"image": np.zeros((28, 27)).tolist()},
        {"image": np.full((28, 28), 1.5).tolist()},
        {"image": np.full((28, 28), float("nan")).tolist()},
    ],
)
def test_invalid_shapes_and_ranges_return_400(client: TestClient, payload: dict) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "28" in response.json()["detail"]


def test_drift_alert_on_shift() -> None:
    reference = np.linspace(0.0, 1.0, 5000)
    recent = np.clip(reference + 0.35, 0.0, 1.0)
    result = evaluate_drift(reference, recent)
    assert result["p_value"] < 0.01
    assert result["psi"] > 0.2
    assert result["alert"]


def test_drift_no_alert_for_same_distribution() -> None:
    rng = np.random.default_rng(42)
    reference = rng.random(5000)
    recent = rng.random(5000)
    result = evaluate_drift(reference, recent)
    assert not result["alert"]


def test_api_compares_recent_inputs_with_training_reference(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    alert_log = tmp_path / "alerts.jsonl"
    monkeypatch.setattr(service, "ALERT_LOG", alert_log)
    image = np.full((28, 28), 0.9, dtype=np.float32).tolist()
    for _ in range(7):
        response = client.post("/predict", json={"image": image})
        assert response.status_code == 200
    assert len(app.state.recent_pixels) == RECENT_PIXEL_WINDOW
    drift_result = json.loads(alert_log.read_text(encoding="utf-8").splitlines()[-1])
    assert drift_result["alert"]


def test_fixed_1000_image_regression_accuracy() -> None:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    data_dir = LAB_ROOT.parent / "Lab03" / "data"
    test_data = datasets.FashionMNIST(
        root=str(data_dir),
        train=False,
        download=True,
        transform=transform,
    )
    images = np.stack([test_data[index][0].numpy() for index in range(1000)])
    labels = np.asarray([test_data[index][1] for index in range(1000)])

    model_path = LAB_ROOT.parent / "Lab08" / "results" / "baseline.onnx"
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    logits = session.run(None, {session.get_inputs()[0].name: images.astype(np.float32)})[0]
    accuracy = float(np.mean(logits.argmax(axis=1) == labels))
    assert accuracy >= 0.8754 - 0.02
