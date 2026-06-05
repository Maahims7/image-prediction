from pydantic import BaseModel
from typing import List


class Prediction(BaseModel):
    rank: int
    class_id: int
    label: str
    confidence: float  # 0.0 – 1.0
    confidence_pct: str  # e.g. "92.34%"


class PredictionResponse(BaseModel):
    filename: str
    predictions: List[Prediction]
    top_k: int
    inference_time_ms: float
    model: str


class BatchPredictionResponse(BaseModel):
    total_images: int
    results: List[PredictionResponse]
    total_inference_time_ms: float
