# Handwritten Digit Recognition System — Local Python & Flask Setup

## Project Folder Structure

```text
handwritten-digit-recognition/
├── flask_backend/
│   ├── app.py                # Flask REST API (/predict) & model inference
│   ├── train_model.py        # MNIST CNN training script (outputs digit_model.keras)
│   ├── digit_model.keras     # Generated after running train_model.py
│   ├── requirements.txt      # Python ML & web dependencies
│   └── README.md             # Local installation and run guide
├── src/                      # Interactive React + Tailwind CSS frontend
├── server.ts                 # Node/Express runtime server for cloud preview
└── package.json              # Frontend build scripts
```

## Installation Instructions (Local Python + Flask)

1. **Create and activate a virtual environment**
   ```bash
   cd flask_backend
   python -m venv venv
   # On macOS / Linux:
   source venv/bin/activate
   # On Windows:
   venv\Scripts\activate
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the CNN on the MNIST dataset**
   ```bash
   python train_model.py
   ```
   This downloads the 70,000-sample MNIST dataset, trains the 2-stage Conv2D + MaxPooling2D + Dropout + Dense CNN, evaluates test accuracy (~99%), and saves `digit_model.keras`.

4. **Start the Flask backend server**
   ```bash
   python app.py
   ```
   The Flask server listens on `http://127.0.0.1:5000` and exposes `POST /predict`.
