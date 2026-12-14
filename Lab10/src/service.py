from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path
from threading import Lock
from typing import Annotated, List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .monitoring import evaluate_drift

LAB_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = LAB_ROOT.parent
MODEL_PATH = REPOSITORY_ROOT / "Lab08" / "results" / "baseline.onnx"
LOG_DIR = LAB_ROOT / "logs"
REQUEST_LOG = LOG_DIR / "requests.jsonl"
ALERT_LOG = LOG_DIR / "alerts.jsonl"
REFERENCE_PATH = LAB_ROOT / "results" / "training_reference.npy"
RECENT_PIXEL_WINDOW = 5000


class PredictionRequest(BaseModel):
    image: Annotated[
        List[List[float]],
        Field(
            min_length=28,
            max_length=28,
            description="28x28 grayscale pixels normalized to float32 values in [0, 1]",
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
                    raise ValueError(
                        "image values must be finite grayscale float32 values in [0, 1]"
                    )
        return image


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    probabilities: List[float]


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
            "detail": "Invalid image: use exactly 28 rows and 28 columns with finite grayscale float32 values in [0, 1]",
        },
    )


@app.on_event("startup")
def load_model_once() -> None:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found: {MODEL_PATH}")
    if not REFERENCE_PATH.exists():
        raise RuntimeError(f"Training reference not found: {REFERENCE_PATH}")
    app.state.session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )
    app.state.input_name = app.state.session.get_inputs()[0].name
    app.state.recent_pixels = deque(maxlen=RECENT_PIXEL_WINDOW)
    app.state.pixels_since_drift_check = 0
    app.state.monitor_lock = Lock()
    app.state.reference_pixels = np.load(REFERENCE_PATH, allow_pickle=False)
    if app.state.reference_pixels.ndim != 1 or app.state.reference_pixels.size < 100:
        raise RuntimeError(f"Training reference is invalid: {REFERENCE_PATH}")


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

    raw_pixels = np.asarray(payload.image, dtype=np.float32).ravel()
    recent_window = None
    with app.state.monitor_lock:
        app.state.recent_pixels.extend(raw_pixels.tolist())
        app.state.pixels_since_drift_check += raw_pixels.size
        if len(app.state.recent_pixels) == RECENT_PIXEL_WINDOW:
            if app.state.pixels_since_drift_check >= RECENT_PIXEL_WINDOW:
                recent_window = np.asarray(
                    app.state.recent_pixels,
                    dtype=np.float32,
                )
                app.state.pixels_since_drift_check = 0
    if recent_window is not None:
        drift_result = evaluate_drift(
            app.state.reference_pixels,
            recent_window,
        )
        with ALERT_LOG.open("a", encoding="utf-8") as alert_file:
            alert_file.write(json.dumps(drift_result) + "\n")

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
