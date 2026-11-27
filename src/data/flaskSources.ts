export const FOLDER_STRUCTURE = `handwritten-digit-recognition/
├── flask_backend/
│   ├── app.py                # Flask REST API (/predict) & model inference
│   ├── train_model.py        # MNIST CNN training script -> digit_model.keras
│   ├── digit_model.keras     # Trained Keras CNN saved after training
│   ├── requirements.txt      # Flask, TensorFlow, NumPy, Pillow, OpenCV
│   └── README.md             # Local installation and run commands
├── model/
│   └── digit_cnn_model.json  # Live runtime CNN weights trained on MNIST
├── scripts/
│   └── train_cnn.ts          # Training pipeline for live preview inference
├── src/
│   ├── components/           # Modular React + Tailwind UI components
│   └── App.tsx               # Main application shell & theme controller
├── server.ts                 # Live Express server exposing POST /predict
└── package.json`;

export const REQUIREMENTS_TXT = `flask==3.1.0
tensorflow==2.18.0
numpy==2.0.2
pillow==11.0.0
opencv-python==4.10.0.84`;

export const TRAIN_MODEL_PY = `import os
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model() -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dropout(0.25),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)

    y_train_cat = keras.utils.to_categorical(y_train, 10)
    y_test_cat = keras.utils.to_categorical(y_test, 10)

    model = build_cnn_model()
    model.fit(
        x_train,
        y_train_cat,
        batch_size=128,
        epochs=12,
        validation_split=0.1,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=3, restore_best_weights=True
            )
        ],
    )

    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    model.save(os.path.join(os.path.dirname(__file__), "digit_model.keras"))


if __name__ == "__main__":
    main()`;

export const FLASK_APP_PY = `import base64
import io
import os
import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = keras.models.load_model(os.path.join(BASE_DIR, "digit_model.keras"))
app = Flask(__name__)


def decode_image_to_ink(data_url: str, adaptive: bool = False):
    _, encoded = data_url.split(",", 1) if "," in data_url else ("", data_url)
    arr = np.array(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    rgb, alpha = arr[:, :, :3], arr[:, :, 3] / 255.0
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    raw_ink = np.clip((max(0.55, np.median(border)) - lum) / max(0.55, np.median(border)), 0, 1) * alpha
    thresh = 0.08
    if adaptive:
        otsu_t, _ = cv2.threshold((raw_ink * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = float(np.clip(otsu_t / 255.0, 0.14, 0.55))
    return np.where(raw_ink > thresh, raw_ink, 0.0).astype(np.float32), w, h


def crop_to_mnist28(cropped: np.ndarray):
    h, w = cropped.shape
    new_h, new_w = (20, max(1, round(w * 20 / h))) if h > w else (max(1, round(h * 20 / w)), 20)
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas_28 = np.zeros((28, 28), dtype=np.float32)
    canvas_28[(28 - new_h) // 2:(28 - new_h) // 2 + new_h,
              (28 - new_w) // 2:(28 - new_w) // 2 + new_w] = resized
    mass = float(np.sum(canvas_28))
    if mass > 0:
        gy, gx = np.mgrid[0:28, 0:28]
        sx, sy = int(round(13.5 - np.sum(gx * canvas_28) / mass)), int(round(13.5 - np.sum(gy * canvas_28) / mass))
        canvas_28 = cv2.warpAffine(canvas_28, np.float32([[1, 0, sx], [0, 1, sy]]), (28, 28))
    return canvas_28


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    if "image" not in payload:
        return jsonify({"error": "Missing image payload", "detected": False}), 400

    mode = payload.get("mode", "single")
    ink, w, h = decode_image_to_ink(payload["image"], adaptive=(mode == "multi"))
    if mode == "multi":
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats((ink > 0.12).astype(np.uint8))
        boxes = sorted([stats[i][:4] for i in range(1, num_labels) if stats[i][4] >= 8], key=lambda b: b[0])
        if not boxes:
            return jsonify({"detected": False, "message": "No digits detected in uploaded image."}), 200
        batch = np.stack([crop_to_mnist28(ink[y:y+bh, x:x+bw]) for x, y, bw, bh in boxes]).reshape(-1, 28, 28, 1)
        probs_batch = model.predict(batch, verbose=0)
        digits = [{"digit": int(np.argmax(p)), "confidence": round(float(np.max(p)) * 100, 2)} for p in probs_batch]
        return jsonify({"detected": True, "recognized_number": "".join(str(d["digit"]) for d in digits), "digits": digits})

    if int(np.sum(ink > 0.15)) < 12:
        return jsonify({"detected": False, "message": "No digit detected. Please draw clearly."}), 200
    ys, xs = np.where(ink > 0.08)
    probs = model.predict(crop_to_mnist28(ink[ys.min():ys.max()+1, xs.min():xs.max()+1]).reshape(1, 28, 28, 1), verbose=0)[0]
    digit = int(np.argmax(probs))
    return jsonify({"detected": True, "predicted_digit": digit, "recognized_number": str(digit),
                    "confidence": round(float(probs[digit]) * 100, 2), "probabilities": [round(float(p) * 100, 2) for p in probs]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)`;

export const LOCAL_COMMANDS = `# 1. Navigate to the Flask backend directory
cd flask_backend

# 2. Create and activate a Python virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\\Scripts\\activate       # Windows

# 3. Install required Python libraries
pip install -r requirements.txt

# 4. Train the CNN on MNIST and generate digit_model.keras
python train_model.py

# 5. Launch the Flask prediction API server
python app.py

# 6. Optional: Run the React + Vite frontend locally
cd ..
npm install
npm run dev`;
