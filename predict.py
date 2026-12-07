import json
import os
import zipfile
from pathlib import Path

import requests
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "plant_disease_model.pth"

# This is the public GitHub Release asset you uploaded.
MODEL_ARCHIVE_URL = (
    "https://github.com/pragadeeswarik583-stack/plant-care/"
    "releases/download/v1.0/PlantCare_AI.zip"
)

with open(BASE_DIR / "class_names.json", "r", encoding="utf-8") as file:
    CLASS_NAMES = json.load(file)

@st.cache_resource
def load_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        archive_path = BASE_DIR / "PlantCare_AI_download.zip"
        response = requests.get(MODEL_ARCHIVE_URL, stream=True, timeout=(30, 300))
        response.raise_for_status()

        with open(archive_path, "wb") as archive_file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    archive_file.write(chunk)

        with zipfile.ZipFile(archive_path, "r") as archive:
            member = "PlantCare_AI/models/plant_disease_model.pth"
            if member not in archive.namelist():
                raise FileNotFoundError(f"Model file {member} was not found in the downloaded ZIP.")
            with archive.open(member) as source, open(MODEL_PATH, "wb") as destination:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    destination.write(chunk)

        archive_path.unlink(missing_ok=True)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

def predict_image(image: Image.Image):
    model = load_model()
    tensor = TRANSFORM(image.convert("RGB")).unsqueeze(0)

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)
        top_prob, top_indices = torch.topk(probabilities, min(3, len(CLASS_NAMES)), dim=1)

    results = []
    for probability, index in zip(top_prob[0], top_indices[0]):
        results.append({
            "disease": CLASS_NAMES[index.item()],
            "confidence": probability.item() * 100
        })
    return results
