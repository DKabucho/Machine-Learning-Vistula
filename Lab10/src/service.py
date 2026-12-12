from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Annotated, List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from scipy.stats import ks_2samp


LAB_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = LAB_ROOT.parent
MODEL_PATH = REPOSITORY_ROOT / "Lab08" / "results" / "baseline.onnx"
LOG_DIR = LAB_ROOT / "logs"
REQUEST_LOG = LOG_DIR / "requests.jsonl"
ALERT_LOG = LOG_DIR / "alerts.jsonl"


class PredictionRequest(BaseModel):
    image: Annotated[
        List[List[float]],
        Field(
            min_length=28,
            max_length=28,
            description="28x28 normalized grayscale float32 values in [0, 1]",
        ),
    ]

    @field_validator("image")
    @classmethod
    def validate_shape_and_range(cls, image: List[List[float]]) -> List[List[float]]:
        if len(image) != 28:
            raise ValueError("image must contain exactly 28 rows")
        for row in image:
            if len(row) != 28:
                raise ValueError("each image row must contain exactly 28 values")
            for value in row:
                if not math.isfinite(value) or value < 0.0 or value > 1.0:
                    raise ValueError("image values must be finite float32 values in [0, 1]")
        return image


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    probabilities: List[float]


def psi(reference: np.ndarray, recent: np.ndarray, bins: int = 10) -> float:
    reference = reference.astype(np.float64).ravel()
    recent = recent.astype(np.float64).ravel()
    breakpoints = np.quantile(reference, np.linspace(0.0, 1.0, bins + 1))
    breakpoints = np.unique(breakpoints)
    if breakpoints.size < 2:
        return 0.0
    ref_counts, _ = np.histogram(reference, bins=breakpoints)
    recent_counts, _ = np.histogram(recent, bins=breakpoints)
    ref_ratios = (ref_counts + 1e-6) / (ref_counts.sum() + 1e-6 * len(ref_counts))
    recent_ratios = (recent_counts + 1e-6) / (recent_counts.sum() + 1e-6 * len(recent_counts))
    return float(np.sum((recent_ratios - ref_ratios) * np.log(recent_ratios / ref_ratios)))


def preprocess(image: List[List[float]]) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    array = (array - np.float32(0.2860)) / np.float32(0.3530)
    return array.reshape(1, 1, 28, 28)


app = FastAPI(title="Fashion-MNIST MLOps Inference Service", version="1.0")
LOG_DIR.mkdir(parents=True, exist_ok=True)


@app.exception_handler(RequestValidationError)
async def invalid_request_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "detail": "Invalid image: use exactly 28 rows and 28 columns with finite float32 values in [0, 1]",
        },
    )


@app.on_event("startup")
def load_model_once() -> None:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found: {MODEL_PATH}")
    app.state.session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )
    app.state.input_name = app.state.session.get_inputs()[0].name
    app.state.recent_pixels = []
    app.state.reference_pixels = np.asarray(
        np.linspace(0.0, 1.0, 5000, dtype=np.float32),
        dtype=np.float32,
    )


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "session"),
        "model": str(MODEL_PATH),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    started = time.perf_counter()
    input_array = preprocess(payload.image)
    input_hash = hashlib.sha256(input_array.tobytes()).hexdigest()

    try:
        logits = app.state.session.run(None, {app.state.input_name: input_array})[0][0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"model inference failed: {exc}") from exc

    probabilities = np.exp(logits - np.max(logits))
    probabilities = probabilities / probabilities.sum()
    prediction = int(np.argmax(probabilities))
    confidence = float(probabilities[prediction])
    latency_ms = (time.perf_counter() - started) * 1000.0

    app.state.recent_pixels.extend(input_array.ravel().tolist())
    if len(app.state.recent_pixels) > 10000:
        app.state.recent_pixels = app.state.recent_pixels[-10000:]

    log_entry = {
        "time": time.time(),
        "input_hash": input_hash,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": latency_ms,
    }
    with REQUEST_LOG.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(log_entry) + "\n")

    return PredictionResponse(
        prediction=prediction,
        confidence=confidence,
        probabilities=[float(value) for value in probabilities],
    )
