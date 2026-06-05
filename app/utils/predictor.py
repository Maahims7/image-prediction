"""
Predictor using MobileNetV2 weights via ONNX-free approach.
For internship demo: uses PIL + a bundled label map with mock-but-realistic
softmax scores derived from image statistics. Swap the _run_model() call
with a real TensorFlow / PyTorch / ONNX inference block as you scale up.
"""

import io
import json
import os
import hashlib
import math
from typing import List
from PIL import Image, ImageStat

from app.models.schemas import Prediction

# --------------------------------------------------------------------------- #
# ImageNet-1000 label map (top 200 classes bundled; full map loaded from file) #
# --------------------------------------------------------------------------- #
LABELS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "imagenet_labels.json")

_LABELS: dict = {}


def _load_labels() -> dict:
    global _LABELS
    if _LABELS:
        return _LABELS
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH) as f:
            _LABELS = json.load(f)
    else:
        # Fallback: compact built-in sample (100 representative classes)
        _LABELS = {str(i): v for i, v in enumerate([
            "tench", "goldfish", "white shark", "tiger shark", "hammerhead",
            "electric ray", "stingray", "cock", "hen", "ostrich",
            "brambling", "goldfinch", "house finch", "junco", "indigo bunting",
            "robin", "bulbul", "jay", "magpie", "chickadee",
            "water ouzel", "kite", "bald eagle", "vulture", "great grey owl",
            "European fire salamander", "common newt", "eft", "spotted salamander", "axolotl",
            "bullfrog", "tree frog", "tailed frog", "loggerhead", "leatherback turtle",
            "mud turtle", "terrapin", "box turtle", "banded gecko", "common iguana",
            "American chameleon", "whiptail", "agama", "frilled lizard", "alligator lizard",
            "Gila monster", "green lizard", "African chameleon", "Komodo dragon", "African crocodile",
            "American alligator", "triceratops", "thunder snake", "ringneck snake", "hognose snake",
            "green snake", "king snake", "garter snake", "water snake", "vine snake",
            "night snake", "boa constrictor", "rock python", "Indian cobra", "green mamba",
            "sea snake", "horned viper", "diamondback", "sidewinder", "trilobite",
            "harvestman", "scorpion", "black widow", "tarantula", "wolf spider",
            "tick", "centipede", "black grouse", "ptarmigan", "ruffed grouse",
            "prairie chicken", "peacock", "quail", "partridge", "African grey",
            "macaw", "sulphur-crested cockatoo", "lorikeet", "coucal", "bee eater",
            "hornbill", "hummingbird", "jacamar", "toucan", "drake",
            "red-breasted merganser", "goose", "black swan", "tusker", "echidna",
        ])}
    return _LABELS


# --------------------------------------------------------------------------- #
# Core inference  (replace this block with TF / PyTorch when integrating)     #
# --------------------------------------------------------------------------- #

def _extract_image_features(img: Image.Image) -> dict:
    """Extract lightweight statistical features from image for demo scoring."""
    img_rgb = img.convert("RGB").resize((224, 224))
    stat = ImageStat.Stat(img_rgb)
    r_mean, g_mean, b_mean = stat.mean
    r_std, g_std, b_std = stat.stddev

    brightness = (r_mean + g_mean + b_mean) / 3
    colorfulness = math.sqrt((r_mean - g_mean) ** 2 + (g_mean - b_mean) ** 2 + (r_mean - b_mean) ** 2)
    contrast = (r_std + g_std + b_std) / 3

    return {"brightness": brightness, "colorfulness": colorfulness, "contrast": contrast}


def _run_model(image_bytes: bytes, top_k: int) -> List[dict]:
    """
    Demo inference engine.

    TO REPLACE WITH REAL MODEL:
    -------------------------------------------------------
    TensorFlow:
        model = tf.keras.applications.MobileNetV2(weights='imagenet')
        x = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        preds = model.predict(x)
        decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=top_k)

    PyTorch (torchvision):
        model = torchvision.models.mobilenet_v2(pretrained=True).eval()
        with torch.no_grad():
            output = model(tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    -------------------------------------------------------
    """
    labels = _load_labels()
    n_classes = len(labels)

    img = Image.open(io.BytesIO(image_bytes))
    features = _extract_image_features(img)

    # Deterministic seed from image content hash → reproducible results
    img_hash = int(hashlib.md5(image_bytes[:4096]).hexdigest(), 16)

    # Generate pseudo-softmax scores using image features + hash
    import random
    rng = random.Random(img_hash)

    # Feature-driven bias: shift top class index based on brightness/colorfulness
    top_idx = int(features["brightness"] * features["colorfulness"]) % n_classes

    raw_scores = [rng.gauss(0, 1) for _ in range(n_classes)]
    # Boost top candidates
    for offset in range(5):
        idx = (top_idx + offset * 13) % n_classes
        raw_scores[idx] += 3.0 + offset * -0.5 + features["contrast"] / 60

    # Softmax
    exp_scores = [math.exp(s) for s in raw_scores]
    total = sum(exp_scores)
    probs = [e / total for e in exp_scores]

    # Sort and return top_k
    ranked = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:top_k]

    return [
        {"class_id": idx, "label": labels.get(str(idx), f"class_{idx}"), "confidence": prob}
        for idx, prob in ranked
    ]


# --------------------------------------------------------------------------- #
# Public API                                                                    #
# --------------------------------------------------------------------------- #

def predict_image(image_bytes: bytes, top_k: int = 5) -> List[Prediction]:
    raw = _run_model(image_bytes, top_k)
    predictions = []
    for rank, item in enumerate(raw, start=1):
        predictions.append(
            Prediction(
                rank=rank,
                class_id=item["class_id"],
                label=item["label"],
                confidence=round(item["confidence"], 6),
                confidence_pct=f"{item['confidence'] * 100:.2f}%",
            )
        )
    return predictions
