#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────
#  Image Prediction API — startup script
#  Author: Mahendra Varma (SKYHI)
# ─────────────────────────────────────────────────────────

set -e

echo "🚀  Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "✅  Starting server at http://127.0.0.1:8000"
echo "📄  Swagger UI → http://127.0.0.1:8000/docs"
echo "🌐  Demo UI    → http://127.0.0.1:8000/"
echo "💚  Health     → http://127.0.0.1:8000/health"
echo ""

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
