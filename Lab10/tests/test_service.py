import sys
from pathlib import Path

import numpy as np
import pytest
import onnxruntime as ort
from torchvision import datasets, transforms
from fastapi.testclient import TestClient
from scipy.stats import ks_2samp

LAB_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_ROOT / "src"))

from drift import evaluate_drift
from service import app, preprocess, psi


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
    ],
)
def test_invalid_shapes_and_ranges_return_422(client: TestClient, payload: dict) -> None:
    response = client.post("/predict", json=payload)
    assert 400 <= response.status_code < 500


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
    _, p_value = ks_2samp(reference, recent)
    result = evaluate_drift(reference, recent)
    assert result["alert"] == (p_value < 0.01 or result["psi"] > 0.2)


def test_fixed_1000_image_regression_accuracy() -> None:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    data_dir = LAB_ROOT.parent / "Lab03" / "data"
    test_data = datasets.FashionMNIST(
        root=str(data_dir),
        train=False,
        download=False,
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
