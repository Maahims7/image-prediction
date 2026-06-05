"""
Unit and integration tests for Image Prediction API
Run: pytest tests/ -v
"""
import io
import sys
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.main import app

client = TestClient(app)


def make_image_bytes(color=(100, 149, 237), size=(64, 64)) -> bytes:
    """Generate an in-memory PNG image."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Health                                                                        #
# --------------------------------------------------------------------------- #

def test_health_check():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model" in body
    assert "timestamp" in body


# --------------------------------------------------------------------------- #
# /api/v1/predict                                                               #
# --------------------------------------------------------------------------- #

def test_predict_valid_image():
    img_bytes = make_image_bytes()
    r = client.post(
        "/api/v1/predict",
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert r.status_code == 200
    body = r.json()
    assert "predictions" in body
    assert len(body["predictions"]) == 5  # default top_k
    assert body["predictions"][0]["rank"] == 1
    assert 0.0 <= body["predictions"][0]["confidence"] <= 1.0


def test_predict_top_k():
    img_bytes = make_image_bytes()
    r = client.post(
        "/api/v1/predict?top_k=3",
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 3


def test_predict_returns_confidence_pct():
    img_bytes = make_image_bytes()
    r = client.post(
        "/api/v1/predict",
        files={"file": ("test.png", img_bytes, "image/png")},
    )
    pred = r.json()["predictions"][0]
    assert "%" in pred["confidence_pct"]


def test_predict_unsupported_file_type():
    r = client.post(
        "/api/v1/predict",
        files={"file": ("test.txt", b"hello world", "text/plain")},
    )
    assert r.status_code == 415


def test_predict_inference_time_present():
    img_bytes = make_image_bytes()
    r = client.post(
        "/api/v1/predict",
        files={"file": ("img.png", img_bytes, "image/png")},
    )
    assert "inference_time_ms" in r.json()
    assert r.json()["inference_time_ms"] >= 0


def test_predict_model_field():
    img_bytes = make_image_bytes()
    r = client.post(
        "/api/v1/predict",
        files={"file": ("img.png", img_bytes, "image/png")},
    )
    assert r.json()["model"] == "MobileNetV2"


# --------------------------------------------------------------------------- #
# /api/v1/predict/batch                                                         #
# --------------------------------------------------------------------------- #

def test_batch_predict():
    files = [
        ("files", ("img1.png", make_image_bytes((255, 0, 0)), "image/png")),
        ("files", ("img2.png", make_image_bytes((0, 255, 0)), "image/png")),
        ("files", ("img3.png", make_image_bytes((0, 0, 255)), "image/png")),
    ]
    r = client.post("/api/v1/predict/batch?top_k=3", files=files)
    assert r.status_code == 200
    body = r.json()
    assert body["total_images"] == 3
    assert len(body["results"]) == 3
    assert "total_inference_time_ms" in body


def test_batch_predict_too_many_images():
    files = [
        ("files", (f"img{i}.png", make_image_bytes(), "image/png"))
        for i in range(11)
    ]
    r = client.post("/api/v1/predict/batch", files=files)
    assert r.status_code == 400


def test_predict_deterministic():
    """Same image → same top prediction."""
    img_bytes = make_image_bytes(color=(42, 42, 42))
    r1 = client.post("/api/v1/predict", files={"file": ("a.png", img_bytes, "image/png")})
    r2 = client.post("/api/v1/predict", files={"file": ("a.png", img_bytes, "image/png")})
    assert r1.json()["predictions"][0]["label"] == r2.json()["predictions"][0]["label"]
