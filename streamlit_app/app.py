import os
import json
import numpy as np
import streamlit as st
from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# Konfiguracja ścieżek
APP_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = APP_DIR.parent

MODEL_PATH = PROJECT_ROOT / "runs" / "final_100x" / "final_optuna_model.pt"
PREPROC_CONFIG_PATH = PROJECT_ROOT / "data" / "processed_100x" / "preprocessing_config_100x.json"

# Ustawienia strony
st.set_page_config(page_title="BreaKHis 100X Classifier", page_icon="🔬", layout="wide")

@st.cache_resource
def load_config():
    with open(PREPROC_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    return config

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    
    # Inicjalizacja architektury (zgodnie z naszym treningiem)
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    
    # Ładowanie wag Optuny
    if MODEL_PATH.exists():
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
    else:
        st.error(f"Nie znaleziono pliku modelu: {MODEL_PATH}")
        st.stop()
        
    model = model.to(device)
    model.eval()
    return model, device

@st.cache_resource
def get_transforms(config):
    rgb_mean = config["rgb_mean_train"]
    rgb_std = config["rgb_std_train"]
    
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=rgb_mean, std=rgb_std),
    ])
    return eval_tf

def generate_gradcam(model, input_tensor, original_image):
    target_layers = [model.layer4[-1]]
    
    # Używamy try-except na wypadek problemów z pakietem
    try:
        # Tworzenie obiektu GradCAM
        cam = GradCAM(model=model, target_layers=target_layers)
        
        # Wyliczenie mapy
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)
        grayscale_cam = grayscale_cam[0, :]
        
        # Przygotowanie obrazu RGB do nałożenia mapy (wartości 0-1)
        rgb_img = np.array(original_image.resize((224, 224))) / 255.0
        
        # Nałożenie
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        return visualization
    except Exception as e:
        st.warning(f"Błąd podczas generowania Grad-CAM: {e}")
        return None

# --- APLIKACJA UI ---

st.title("🔬 Histopatologiczny Klasyfikator Nowotworu Piersi (BreaKHis 100X)")
st.markdown("Aplikacja wykorzystuje model **ResNet18** (zoptymalizowany przez Optunę) do klasyfikacji binarnej tkanek na podstawie zdjęć histopatologicznych powiększonych 100-krotnie.")

st.sidebar.header("Ustawienia modelu")
threshold = st.sidebar.slider("Próg decyzyjny (Decision Threshold)", min_value=0.0, max_value=1.0, value=0.40, step=0.01, 
                              help="Zgodnie z naszym raportem medycznym, próg na poziomie 0.3 - 0.4 maksymalizuje Czułość (Recall) kosztem Specyficzności.")

config = load_config()
model, device = load_model()
transform = get_transforms(config)

uploaded_file = st.file_uploader("Wgraj zdjęcie histopatologiczne (PNG/JPG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Wczytanie obrazka
    image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Wgrane zdjęcie")
        st.image(image, use_container_width=True)
        
    with st.spinner("Analiza przez sztuczną inteligencję..."):
        # Preprocessing
        input_tensor = transform(image).unsqueeze(0).to(device)
        
        # Inferencja
        with torch.no_grad():
            logit = model(input_tensor).squeeze(1)
            probability = torch.sigmoid(logit).item()
            
        # Generowanie Grad-CAM
        heatmap_img = generate_gradcam(model, input_tensor, image)
            
    with col2:
        st.subheader("Wynik Diagnozy")
        
        if probability >= threshold:
            st.error(f"⚠️ **ZŁOŚLIWY (Malignant)**")
        else:
            st.success(f"✅ **ŁAGODNY (Benign)**")
            
        st.progress(probability)
        st.markdown(f"**Prawdopodobieństwo złośliwości:** `{probability * 100:.2f}%`")
        
        if heatmap_img is not None:
            st.markdown("---")
            st.subheader("Wyjaśnialność (Grad-CAM)")
            st.markdown("Mapa cieplna wskazuje obszary komórkowe (np. gęste jądra), które miały największy wpływ na decyzję modelu w kierunku klasy Złośliwej.")
            st.image(heatmap_img, use_container_width=True, caption="Grad-CAM Heatmap (Im bardziej czerwone, tym większy wpływ)")

st.markdown("---")
st.caption("Projekt zrealizowany w ramach przedmiotu UMWDM. Zbudowane za pomocą Streamlit i PyTorch.")
