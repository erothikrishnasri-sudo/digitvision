"""
app.py
Flask backend for the Handwritten Digit Recognition System.
Loads `digit_model.keras`, supports both single-digit canvas drawings and
multi-digit uploaded image files via connected-component segmentation, and exposes POST /predict.
"""

import base64
import io
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "digit_model.keras")

app = Flask(__name__)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found at {MODEL_PATH}. Run `python train_model.py` first."
    )

model = keras.models.load_model(MODEL_PATH)


def decode_image_to_ink(data_url: str, adaptive: bool = False) -> Tuple[np.ndarray, int, int]:
    """Decode base64 image into normalized [0, 1] ink intensity array."""
    _, encoded = data_url.split(",", 1) if "," in data_url else ("", data_url)
    raw_bytes = base64.b64decode(encoded)
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]

    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3] / 255.0
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0

    border_lum = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    border_alpha = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])

    if np.mean(border_alpha) < 0.2:
        raw_ink = alpha
    elif np.median(border_lum) >= 0.48:
        bg_ref = max(0.55, float(np.median(border_lum)))
        raw_ink = np.clip((bg_ref - lum) / bg_ref, 0.0, 1.0) * alpha
    else:
        bg_ref = min(0.45, float(np.median(border_lum)))
        raw_ink = np.clip((lum - bg_ref) / (1.0 - bg_ref), 0.0, 1.0) * alpha

    if adaptive:
        gray_u8 = np.clip(raw_ink * 255.0, 0, 255).astype(np.uint8)
        otsu_t, _ = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = float(np.clip(otsu_t / 255.0, 0.14, 0.55))
    else:
        thresh = 0.08

    ink = np.where(raw_ink > thresh, np.clip((raw_ink - thresh * 0.5) / (1.0 - thresh * 0.5), 0.0, 1.0), 0.0)
    return ink.astype(np.float32), w, h


def crop_box_to_mnist28(cropped: np.ndarray) -> np.ndarray:
    """Resize cropped ink region into centered 28x28 MNIST tensor."""
    h, w = cropped.shape
    if h > w:
        new_h = 20
        new_w = max(1, int(round(w * (20.0 / h))))
    else:
        new_w = 20
        new_h = max(1, int(round(h * (20.0 / w))))

    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    max_val = float(np.max(resized))
    if max_val > 0.05:
        resized = np.clip(resized / max_val, 0.0, 1.0)

    canvas_28 = np.zeros((28, 28), dtype=np.float32)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas_28[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    total_mass = float(np.sum(canvas_28))
    if total_mass > 0:
        grid_y, grid_x = np.mgrid[0:28, 0:28]
        cy = float(np.sum(grid_y * canvas_28) / total_mass)
        cx = float(np.sum(grid_x * canvas_28) / total_mass)
        shift_x = int(round(13.5 - cx))
        shift_y = int(round(13.5 - cy))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas_28 = cv2.warpAffine(canvas_28, M, (28, 28), borderValue=0.0)

    return np.clip(canvas_28, 0.0, 1.0)


def preprocess_multi_digits(data_url: str) -> Tuple[List[Dict], int, int, str]:
    """Isolate multiple digits from an uploaded image using connected components."""
    ink, w, h = decode_image_to_ink(data_url, adaptive=True)
    binary = (ink > 0.12).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    min_area = max(8, int(w * h * 0.00018))
    boxes = []
    for label_id in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[label_id]]
        is_border = bw > w * 0.92 and bh > h * 0.92 and area < w * h * 0.25
        if area >= min_area and bh >= 6 and bw >= 3 and not is_border:
            boxes.append([x, y, x + bw - 1, y + bh - 1, area])

    if not boxes:
        return [], w, h, "No readable digits detected in the uploaded image."

    boxes.sort(key=lambda b: b[0])
    merged: List[List[int]] = []
    for box in boxes:
        bw = box[2] - box[0] + 1
        bh = box[3] - box[1] + 1
        combined = False
        for ex in merged:
            ew = ex[2] - ex[0] + 1
            eh = ex[3] - ex[1] + 1
            overlap_x = max(0, min(ex[2], box[2]) - max(ex[0], box[0]) + 1)
            gap_y = max(0, max(box[1] - ex[3], ex[1] - box[3]))
            if overlap_x >= min(bw, ew) * 0.45 and gap_y <= max(bh, eh) * 0.55:
                ex[0] = min(ex[0], box[0])
                ex[1] = min(ex[1], box[1])
                ex[2] = max(ex[2], box[2])
                ex[3] = max(ex[3], box[3])
                ex[4] += box[4]
                combined = True
                break
        if not combined:
            merged.append(box)

    merged.sort(key=lambda b: (round(((b[1] + b[3]) / 2.0) / max(10, (b[3] - b[1]) * 0.65)), b[0]))

    segments = []
    for x0, y0, x1, y1, _ in merged[:24]:
        crop = ink[max(0, y0 - 1) : min(h, y1 + 2), max(0, x0 - 1) : min(w, x1 + 2)]
        tensor_28 = crop_box_to_mnist28(crop)
        segments.append({
            "bbox": {"x": x0, "y": y0, "width": x1 - x0 + 1, "height": y1 - y0 + 1},
            "tensor": tensor_28,
        })

    return segments, w, h, "OK"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    start = time.perf_counter()
    try:
        payload = request.get_json(silent=True)
        if not payload or "image" not in payload:
            return jsonify({"error": "Missing 'image' field in JSON payload.", "detected": False}), 400

        mode = payload.get("mode", "single")
        if mode == "multi":
            segments, img_w, img_h, msg = preprocess_multi_digits(payload["image"])
            if not segments:
                return jsonify({
                    "detected": False,
                    "message": msg,
                    "probabilities": [0.0] * 10,
                    "image_dimensions": {"width": img_w, "height": img_h},
                }), 200

            batch = np.stack([s["tensor"] for s in segments], axis=0).reshape(len(segments), 28, 28, 1)
            probs_batch = model.predict(batch, verbose=0)

            digits_out = []
            for idx, probs in enumerate(probs_batch):
                digit = int(np.argmax(probs))
                digits_out.append({
                    "index": idx,
                    "digit": digit,
                    "confidence": round(float(probs[digit]) * 100.0, 2),
                    "probabilities": [round(float(p) * 100.0, 2) for p in probs],
                    "processed_preview": [round(float(v), 3) for v in segments[idx]["tensor"].flatten()],
                    "bbox": segments[idx]["bbox"],
                })

            recognized_number = "".join(str(d["digit"]) for d in digits_out)
            avg_conf = round(sum(d["confidence"] for d in digits_out) / len(digits_out), 2)
            return jsonify({
                "detected": True,
                "predicted_digit": digits_out[0]["digit"],
                "recognized_number": recognized_number,
                "confidence": avg_conf,
                "probabilities": digits_out[0]["probabilities"],
                "processed_preview": digits_out[0]["processed_preview"],
                "digits": digits_out,
                "image_dimensions": {"width": img_w, "height": img_h},
                "inference_ms": round((time.perf_counter() - start) * 1000.0, 2),
            }), 200

        ink, _, _ = decode_image_to_ink(payload["image"], adaptive=False)
        if int(np.sum(ink > 0.15)) < 12:
            return jsonify({"detected": False, "message": "No digit detected. Please draw clearly."}), 200

        ys, xs = np.where(ink > 0.08)
        cropped = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        canvas_28 = crop_box_to_mnist28(cropped)
        tensor = canvas_28.reshape(1, 28, 28, 1)

        probs = model.predict(tensor, verbose=0)[0]
        predicted_digit = int(np.argmax(probs))
        confidence = float(probs[predicted_digit] * 100.0)

        return jsonify({
            "detected": confidence >= 35.0,
            "predicted_digit": predicted_digit,
            "recognized_number": str(predicted_digit),
            "confidence": round(confidence, 2),
            "probabilities": [round(float(p) * 100.0, 2) for p in probs],
            "processed_preview": [round(float(v), 3) for v in canvas_28.flatten()],
            "inference_ms": round((time.perf_counter() - start) * 1000.0, 2),
        }), 200

    except Exception as exc:
        return jsonify({"error": f"Failed to process image: {str(exc)}", "detected": False}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
