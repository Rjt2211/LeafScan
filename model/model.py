import torch
import torch.nn as nn
import torchvision.models as models

# 38 disease classes from PlantVillage dataset
DISEASE_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

CLASS_DESCRIPTIONS = {
    "Apple___Apple_scab": ("Apple Scab", "Fungal disease causing dark, scabby lesions on leaves and fruit."),
    "Apple___Black_rot": ("Apple Black Rot", "Fungal infection causing brown rot on fruit and cankers on branches."),
    "Apple___Cedar_apple_rust": ("Cedar Apple Rust", "Fungal disease producing orange spots on leaves."),
    "Apple___healthy": ("Healthy Apple", "No disease detected. The plant appears healthy."),
    "Blueberry___healthy": ("Healthy Blueberry", "No disease detected. The plant appears healthy."),
    "Cherry_(including_sour)___Powdery_mildew": ("Cherry Powdery Mildew", "Fungal disease leaving white powdery coating on leaves."),
    "Cherry_(including_sour)___healthy": ("Healthy Cherry", "No disease detected. The plant appears healthy."),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": ("Gray Leaf Spot", "Fungal disease producing rectangular grey lesions on corn leaves."),
    "Corn_(maize)___Common_rust_": ("Common Rust", "Fungal disease with reddish-brown pustules on corn leaves."),
    "Corn_(maize)___Northern_Leaf_Blight": ("Northern Leaf Blight", "Fungal disease causing long, cigar-shaped lesions on leaves."),
    "Corn_(maize)___healthy": ("Healthy Corn", "No disease detected. The plant appears healthy."),
    "Grape___Black_rot": ("Grape Black Rot", "Fungal disease producing black, shriveled berries."),
    "Grape___Esca_(Black_Measles)": ("Esca (Black Measles)", "Complex fungal disease causing streaking and dieback in grapes."),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": ("Leaf Blight", "Fungal disease causing dark spots and blighting of grape leaves."),
    "Grape___healthy": ("Healthy Grape", "No disease detected. The plant appears healthy."),
    "Orange___Haunglongbing_(Citrus_greening)": ("Citrus Greening", "Bacterial disease causing yellowing and misshapen citrus fruit."),
    "Peach___Bacterial_spot": ("Peach Bacterial Spot", "Bacterial infection causing spots on leaves and lesions on fruit."),
    "Peach___healthy": ("Healthy Peach", "No disease detected. The plant appears healthy."),
    "Pepper,_bell___Bacterial_spot": ("Pepper Bacterial Spot", "Bacterial disease causing water-soaked spots on pepper leaves."),
    "Pepper,_bell___healthy": ("Healthy Pepper", "No disease detected. The plant appears healthy."),
    "Potato___Early_blight": ("Potato Early Blight", "Fungal disease causing dark concentric ring spots on leaves."),
    "Potato___Late_blight": ("Potato Late Blight", "Deadly fungal disease causing water-soaked lesions and rapid decay."),
    "Potato___healthy": ("Healthy Potato", "No disease detected. The plant appears healthy."),
    "Raspberry___healthy": ("Healthy Raspberry", "No disease detected. The plant appears healthy."),
    "Soybean___healthy": ("Healthy Soybean", "No disease detected. The plant appears healthy."),
    "Squash___Powdery_mildew": ("Squash Powdery Mildew", "Fungal disease causing white powdery patches on squash leaves."),
    "Strawberry___Leaf_scorch": ("Strawberry Leaf Scorch", "Fungal disease causing purple to brown spots on strawberry leaves."),
    "Strawberry___healthy": ("Healthy Strawberry", "No disease detected. The plant appears healthy."),
    "Tomato___Bacterial_spot": ("Tomato Bacterial Spot", "Bacterial disease causing small, water-soaked spots on leaves."),
    "Tomato___Early_blight": ("Tomato Early Blight", "Fungal disease producing target-like concentric ring lesions."),
    "Tomato___Late_blight": ("Tomato Late Blight", "Aggressive fungal disease causing dark blotches and fruit rot."),
    "Tomato___Leaf_Mold": ("Tomato Leaf Mold", "Fungal disease causing yellow patches and olive-green mold on leaves."),
    "Tomato___Septoria_leaf_spot": ("Septoria Leaf Spot", "Fungal disease with many small circular spots with dark borders."),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("Spider Mites", "Tiny pests causing stippled, yellow or bronze discoloration."),
    "Tomato___Target_Spot": ("Target Spot", "Fungal disease causing brown lesions with concentric ring pattern."),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Yellow Leaf Curl Virus", "Viral disease causing yellowing, upward curling of tomato leaves."),
    "Tomato___Tomato_mosaic_virus": ("Tomato Mosaic Virus", "Viral disease causing mottled green-yellow mosaic pattern on leaves."),
    "Tomato___healthy": ("Healthy Tomato", "No disease detected. The plant appears healthy."),
}

TREATMENT_TIPS = {
    "healthy": "✅ Your plant is healthy! Maintain regular watering, proper sunlight, and balanced fertilization.",
    "fungal": "🍄 Apply appropriate fungicide. Remove infected leaves. Ensure good air circulation and avoid overhead watering.",
    "bacterial": "🦠 Use copper-based bactericide. Remove infected plant parts. Avoid working with wet plants.",
    "viral": "⚠️ No cure exists. Remove infected plants to prevent spread. Control insect vectors.",
    "pest": "🐛 Apply miticide or insecticidal soap. Increase humidity. Introduce natural predators.",
}

def get_treatment(class_name):
    name_lower = class_name.lower()
    if "healthy" in name_lower:
        return TREATMENT_TIPS["healthy"]
    elif "virus" in name_lower or "mosaic" in name_lower or "curl" in name_lower:
        return TREATMENT_TIPS["viral"]
    elif "bacterial" in name_lower or "spot" in name_lower and "bacterial" in name_lower:
        return TREATMENT_TIPS["bacterial"]
    elif "mite" in name_lower or "spider" in name_lower:
        return TREATMENT_TIPS["pest"]
    else:
        return TREATMENT_TIPS["fungal"]


def build_model(num_classes=38, pretrained=False):
    """Build ResNet18-based CNN for plant disease classification."""
    model = models.resnet18(pretrained=pretrained)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes)
    )
    return model
