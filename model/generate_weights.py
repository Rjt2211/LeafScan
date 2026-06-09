"""
Script to generate a dummy model weights file for demonstration.
In production, replace this with your actual trained model weights.

To train a real model:
1. Download PlantVillage dataset from Kaggle
2. Run: python train.py
"""

import torch
from model import build_model

def generate_dummy_weights():
    print("Generating dummy model weights for demonstration...")
    model = build_model(num_classes=38, pretrained=False)
    model.eval()
    torch.save(model.state_dict(), "plant_disease_model.pth")
    print("✅ Saved: plant_disease_model.pth")
    print("\nNOTE: These are random weights. For real predictions, train the model using train.py")

if __name__ == "__main__":
    generate_dummy_weights()
