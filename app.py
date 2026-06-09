import os
import io
import sys
import json
import base64
import uuid
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename

# Add model directory to path
sys.path.insert(0, str(Path(__file__).parent / "model"))
from model import build_model, DISEASE_CLASSES, CLASS_DESCRIPTIONS, get_treatment

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB
app.config["UPLOAD_FOLDER"] = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ── Model Setup ──────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = Path(__file__).parent / "model" / "plant_disease_model.pth"

model = build_model(num_classes=38, pretrained=False)

if MODEL_PATH.exists():
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print(f"✅ Model loaded from {MODEL_PATH}")
else:
    print("⚠️  No trained weights found. Using random weights (run generate_weights.py or train.py).")

model.to(DEVICE)
model.eval()

# ── Image Transform ───────────────────────────────────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(img: Image.Image):
    tensor = TRANSFORM(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    top5_probs, top5_idx = torch.topk(probs, 5)
    top5 = [
        {
            "class": DISEASE_CLASSES[i],
            "label": CLASS_DESCRIPTIONS[DISEASE_CLASSES[i]][0],
            "confidence": round(top5_probs[k].item() * 100, 2),
        }
        for k, i in enumerate(top5_idx.tolist())
    ]

    best_class = DISEASE_CLASSES[top5_idx[0].item()]
    display_name, description = CLASS_DESCRIPTIONS[best_class]
    is_healthy = "healthy" in best_class.lower()

    return {
        "class": best_class,
        "display_name": display_name,
        "description": description,
        "confidence": top5[0]["confidence"],
        "is_healthy": is_healthy,
        "treatment": get_treatment(best_class),
        "top5": top5,
        "plant": best_class.split("___")[0].replace("_", " ").title(),
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Use PNG, JPG, JPEG, or WEBP."}), 400

    try:
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))

        # Save for display
        filename = f"{uuid.uuid4().hex}.jpg"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        img.convert("RGB").save(save_path, "JPEG", quality=85)

        result = predict_image(img)
        result["image_url"] = f"/static/uploads/{filename}"
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/predict_base64", methods=["POST"])
def predict_base64():
    """Accept base64-encoded image (for drag & drop / clipboard paste)."""
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image data"}), 400

    try:
        b64 = data["image"].split(",")[-1]
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes))

        filename = f"{uuid.uuid4().hex}.jpg"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        img.convert("RGB").save(save_path, "JPEG", quality=85)

        result = predict_image(img)
        result["image_url"] = f"/static/uploads/{filename}"
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/classes")
def list_classes():
    classes = [
        {"class": c, "label": CLASS_DESCRIPTIONS[c][0]}
        for c in DISEASE_CLASSES
    ]
    return jsonify(classes)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
