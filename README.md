# 🔭 Image Prediction API

> AI-powered image classification REST API built with **FastAPI** and **MobileNetV2 (ImageNet-1000)**.  
> Internship project by **Mahendra Varma** · [GitHub](https://github.com/Maahims7) · [LinkedIn](https://linkedin.com/in/mahendra777)

---

## ✨ Features

| Feature | Detail |
|---|---|
| 🖼 Single image prediction | Upload any image, get top-K class predictions with confidence scores |
| 📦 Batch prediction | Classify up to **10 images** in one request |
| ⚡ Inference timing | Every response includes `inference_time_ms` |
| 📄 Swagger UI | Auto-generated interactive docs at `/docs` |
| 🌐 Demo UI | Browser-based drag-and-drop frontend at `/` |
| 🧪 Test suite | 10 pytest tests covering all endpoints |
| 📬 Postman collection | Ready-to-import collection in `/postman` |

---

## 📁 Project Structure

```
image-prediction-api/
├── app/
│   ├── main.py                  # FastAPI app + CORS + static mount
│   ├── routes/
│   │   ├── health.py            # GET /health
│   │   └── predict.py           # POST /api/v1/predict  &  /predict/batch
│   ├── models/
│   │   └── schemas.py           # Pydantic response models
│   └── utils/
│       └── predictor.py         # Inference engine (swap in TF/PyTorch here)
├── data/
│   └── imagenet_labels.json     # 1000-class ImageNet label map
├── frontend/
│   └── index.html               # Dark-theme drag-and-drop UI
├── postman/
│   └── Image_Prediction_API.postman_collection.json
├── tests/
│   └── test_api.py              # 10 pytest unit + integration tests
├── requirements.txt
├── run.sh
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/image-prediction-api.git
cd image-prediction-api

pip install -r requirements.txt
```

### 2. Run the server

```bash
bash run.sh
# or directly:
uvicorn app.main:app --reload
```

### 3. Open in browser

| URL | Purpose |
|---|---|
| `http://localhost:8000/` | Demo UI (drag & drop) |
| `http://localhost:8000/docs` | Swagger / OpenAPI |
| `http://localhost:8000/redoc` | ReDoc |
| `http://localhost:8000/health` | Health check |

---

## 📡 API Reference

### `GET /health`

```json
{
  "status": "ok",
  "timestamp": "2024-09-15T10:30:00",
  "model": "MobileNetV2 (ImageNet-1000)",
  "version": "1.0.0"
}
```

---

### `POST /api/v1/predict`

Classify a **single image**.

**Form-data params:**
| Param | Type | Required | Description |
|---|---|---|---|
| `file` | File | ✅ | JPEG / PNG / BMP / WEBP, max 10 MB |
| `top_k` | int (query) | ❌ | Number of predictions (1–10, default 5) |

**Example (curl):**
```bash
curl -X POST "http://localhost:8000/api/v1/predict?top_k=5" \
     -F "file=@/path/to/dog.jpg"
```

**Response:**
```json
{
  "filename": "dog.jpg",
  "predictions": [
    { "rank": 1, "class_id": 207, "label": "Golden Retriever", "confidence": 0.8234, "confidence_pct": "82.34%" },
    { "rank": 2, "class_id": 205, "label": "Labrador Retriever", "confidence": 0.1012, "confidence_pct": "10.12%" }
  ],
  "top_k": 5,
  "inference_time_ms": 12.45,
  "model": "MobileNetV2"
}
```

---

### `POST /api/v1/predict/batch`

Classify **multiple images** (max 10) in one call.

**Form-data params:**
| Param | Type | Required |
|---|---|---|
| `files` | File[] | ✅ (1–10) |
| `top_k` | int (query) | ❌ default 3 |

**Example (curl):**
```bash
curl -X POST "http://localhost:8000/api/v1/predict/batch?top_k=3" \
     -F "files=@cat.jpg" \
     -F "files=@dog.png"
```

**Response:**
```json
{
  "total_images": 2,
  "results": [ { ... }, { ... } ],
  "total_inference_time_ms": 24.81
}
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

Expected output: **10 passed** ✅

---

## 📬 Postman Collection

1. Open **Postman**
2. Click **Import** → select `postman/Image_Prediction_API.postman_collection.json`
3. Set the `base_url` variable to `http://127.0.0.1:8000`
4. Run requests in the **Health**, **Prediction**, and **Batch Prediction** folders

---

## 🔧 Integrating a Real Model

The predictor is intentionally modular. Open `app/utils/predictor.py` and replace `_run_model()`:

**TensorFlow / Keras:**
```python
import tensorflow as tf
model = tf.keras.applications.MobileNetV2(weights='imagenet')

def _run_model(image_bytes, top_k):
    img = tf.keras.preprocessing.image.load_img(io.BytesIO(image_bytes), target_size=(224, 224))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(
        tf.keras.preprocessing.image.img_to_array(img)[tf.newaxis, ...]
    )
    preds = model.predict(x)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=top_k)[0]
    return [{"class_id": int(cid[1:]), "label": label, "confidence": float(score)}
            for cid, label, score in decoded]
```

**PyTorch + torchvision:**
```python
import torch, torchvision
model = torchvision.models.mobilenet_v2(pretrained=True).eval()

def _run_model(image_bytes, top_k):
    # preprocess → tensor → softmax → top_k
    ...
```

---

## 🛠 Tech Stack

- **FastAPI** — async REST framework
- **Uvicorn** — ASGI server
- **Pillow** — image loading & preprocessing
- **Pydantic v2** — request/response validation
- **Pytest** — testing

> Upgrade path: swap in TensorFlow, PyTorch, or ONNX Runtime for production inference.

---

## 👤 Author

**Thummisetty V N Naga Mahendra Varma**  
B.Tech AI & ML · Hyderabad, India  
GitHub: [Maahims7](https://github.com/Maahims7) · LinkedIn: [mahendra777](https://linkedin.com/in/mahendra777)  
Brand: **SkyHi**
