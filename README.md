# 🌿 LeafScan AI — Plant Disease Detection

A deep learning web application that classifies plant leaf images into 38 disease categories across 14 crop species using a CNN (ResNet-18) built with PyTorch, served via Flask.

---

## 📸 Features

- **38 disease classes** from the PlantVillage dataset
- **14 crop species**: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato
- **Drag & Drop** or click-to-upload interface
- **Clipboard paste** support (Ctrl+V)
- **Top-5 predictions** with confidence scores
- **Treatment recommendations** per disease type
- **Responsive** dark botanical UI

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up model weights

**Option A — Demo mode (random weights):**
```bash
cd model
python generate_weights.py
cd ..
```

**Option B — Train on real data:**
```bash
# Download PlantVillage dataset from Kaggle first
python train.py --data_dir /path/to/PlantVillage --epochs 20
```

### 3. Run the app

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000)

---

## 🏗️ Project Structure

```
plant-disease-detection/
├── app.py                    # Flask application & prediction routes
├── train.py                  # CNN training script
├── requirements.txt
├── model/
│   ├── model.py              # ResNet-18 architecture & class definitions
│   ├── generate_weights.py   # Generate dummy weights for demo
│   └── plant_disease_model.pth  # Trained weights (generated/trained)
├── static/
│   ├── css/style.css         # Stylesheet
│   ├── js/app.js             # Frontend logic
│   └── uploads/             # Temporary image storage
└── templates/
    └── index.html            # Main UI template
```

---

## 🧠 Model Architecture

- **Backbone**: ResNet-18 (pretrained on ImageNet)
- **Classifier head**: Dropout → Linear(512→256) → ReLU → Dropout → Linear(256→38)
- **Input size**: 224 × 224 RGB
- **Normalization**: ImageNet mean/std

### Training Details
| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Epochs | 20 |
| LR Scheduler | StepLR (step=7, gamma=0.1) |
| Augmentations | HFlip, VFlip, Rotation, ColorJitter |

---

## 🌿 Supported Classes

| Plant | Diseases |
|-------|---------|
| Apple | Apple Scab, Black Rot, Cedar Rust, Healthy |
| Cherry | Powdery Mildew, Healthy |
| Corn | Gray Leaf Spot, Common Rust, Northern Blight, Healthy |
| Grape | Black Rot, Esca, Leaf Blight, Healthy |
| Peach | Bacterial Spot, Healthy |
| Pepper | Bacterial Spot, Healthy |
| Potato | Early Blight, Late Blight, Healthy |
| Tomato | 9 diseases + Healthy |
| + more | Blueberry, Orange, Raspberry, Soybean, Squash, Strawberry |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main web interface |
| POST | `/predict` | Upload image file, returns JSON result |
| POST | `/predict_base64` | Base64 image input |
| GET | `/classes` | List all 38 disease classes |

### Example `/predict` Response
```json
{
  "class": "Tomato___Early_blight",
  "display_name": "Tomato Early Blight",
  "description": "Fungal disease producing target-like concentric ring lesions.",
  "confidence": 87.3,
  "is_healthy": false,
  "treatment": "🍄 Apply appropriate fungicide. Remove infected leaves...",
  "plant": "Tomato",
  "top5": [
    {"class": "Tomato___Early_blight", "label": "Tomato Early Blight", "confidence": 87.3},
    ...
  ],
  "image_url": "/static/uploads/abc123.jpg"
}
```

---

## 📦 Dataset

[PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)

- 87,000+ images
- 38 classes
- RGB leaf images on plain background

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Deep Learning | PyTorch, torchvision |
| Model | ResNet-18 CNN |
| Backend | Flask (Python) |
| Frontend | HTML5, CSS3, Vanilla JS |
| Image Processing | Pillow |

---

## 📄 License

MIT License — free to use and modify.
