"""
Image Prediction API
Author: Thummisetty V N Naga Mahendra Varma (SKYHI)
GitHub: Maahims7
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

from app.routes import predict, health

app = FastAPI(
    title="Image Prediction API",
    description="AI-powered image classification using MobileNetV2 (ImageNet-1000 classes). Built for AI/ML internship review.",
    version="1.0.0",
    contact={
        "name": "Mahendra Varma (SKYHI)",
        "url": "https://github.com/Maahims7",
    },
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static frontend
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

app.include_router(health.router, tags=["Health"])
app.include_router(predict.router, prefix="/api/v1", tags=["Prediction"])


@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse(os.path.join(frontend_path, "index.html"))
