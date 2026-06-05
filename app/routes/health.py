from fastapi import APIRouter
from datetime import datetime

router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "model": "MobileNetV2 (ImageNet-1000)",
        "version": "1.0.0",
    }
