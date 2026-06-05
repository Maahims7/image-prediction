from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from typing import Optional
import time

from app.utils.predictor import predict_image
from app.models.schemas import PredictionResponse, BatchPredictionResponse

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, BMP, WEBP)"),
    top_k: int = Query(default=5, ge=1, le=10, description="Number of top predictions"),
):
    """
    Predict the class of an uploaded image using MobileNetV2 pretrained on ImageNet.

    - **file**: Image file to classify
    - **top_k**: Number of top predictions to return (1–10)
    """
    allowed_types = ["image/jpeg", "image/png", "image/bmp", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {allowed_types}",
        )

    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:  # 10 MB limit
        raise HTTPException(status_code=413, detail="File too large. Max size is 10MB.")

    start = time.time()
    predictions = predict_image(contents, top_k=top_k)
    elapsed_ms = round((time.time() - start) * 1000, 2)

    return PredictionResponse(
        filename=file.filename,
        predictions=predictions,
        top_k=top_k,
        inference_time_ms=elapsed_ms,
        model="MobileNetV2",
    )


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    files: list[UploadFile] = File(..., description="Multiple image files"),
    top_k: int = Query(default=3, ge=1, le=10),
):
    """
    Predict classes for multiple images in a single request (max 10 images).
    """
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images per batch.")

    results = []
    total_start = time.time()

    for file in files:
        contents = await file.read()
        start = time.time()
        predictions = predict_image(contents, top_k=top_k)
        elapsed_ms = round((time.time() - start) * 1000, 2)
        results.append(
            PredictionResponse(
                filename=file.filename,
                predictions=predictions,
                top_k=top_k,
                inference_time_ms=elapsed_ms,
                model="MobileNetV2",
            )
        )

    total_ms = round((time.time() - total_start) * 1000, 2)

    return BatchPredictionResponse(
        total_images=len(files),
        results=results,
        total_inference_time_ms=total_ms,
    )
