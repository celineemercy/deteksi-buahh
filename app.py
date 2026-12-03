"""Simple local UI for single-image fruit freshness classification."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


ROOT = Path(__file__).parent
MODEL = ROOT / "models" / "buah_4kelas.pt"
DETECTOR = ROOT / "models" / "buah_detector.pt"
LABELS = {
    "alpukat_segar": ("Alpukat", "Segar"),
    "alpukat_busuk": ("Alpukat", "Busuk"),
    "pepaya_segar": ("Pepaya", "Segar"),
    "pepaya_busuk": ("Pepaya", "Busuk"),
}


@st.cache_resource
def load_model(path: str) -> YOLO:
    return YOLO(path)


st.set_page_config(page_title="Deteksi Kesegaran Buah", page_icon="🥑")
st.title("Deteksi Kesegaran Buah")
st.caption("Empat kelas: alpukat dan pepaya, segar atau busuk.")
if not MODEL.exists() and not DETECTOR.exists():
    st.error("Model belum tersedia. Jalankan prepare_dataset.py lalu train.py terlebih dahulu.")
    st.stop()

mode = st.radio("Mode", (["Deteksi tiap buah", "Klasifikasi foto"] if DETECTOR.exists()
                         else ["Klasifikasi foto"]), horizontal=True)
source = st.radio("Sumber gambar", ["Unggah foto", "Kamera"], horizontal=True)
file = st.file_uploader("Pilih JPG atau PNG", type=["jpg", "jpeg", "png"]) if source == "Unggah foto" else st.camera_input("Ambil foto buah")
threshold = st.slider("Ambang keyakinan", 0.0, 1.0, 0.55, 0.05)
if file is not None:
    image = Image.open(file).convert("RGB")
    if mode == "Deteksi tiap buah":
        result = load_model(str(DETECTOR)).predict(image, conf=threshold, verbose=False)[0]
        shown = image.copy()
        draw = ImageDraw.Draw(shown)
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label = result.names[int(box.cls[0])]
            score = float(box.conf[0])
            fruit, condition = LABELS.get(label, (label, ""))
            color = "#d32f2f" if condition == "Busuk" else "#00a044"
            draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, image.width // 180))
            draw.text((x1, max(0, y1 - 16)), f"{fruit} {condition} {score:.0%}",
                      fill=color, font=ImageFont.load_default())
            detections.append((fruit, condition, score))
        st.image(shown, caption="Deteksi per buah", use_container_width=True)
        if detections:
            for fruit, condition, score in detections:
                st.write(f"{fruit} — {condition} ({score:.1%})")
        else:
            st.warning("Tidak ada buah yang terdeteksi di atas ambang keyakinan.")
    else:
        st.image(image, caption="Gambar masukan", use_container_width=True)
        result = load_model(str(MODEL)).predict(image, verbose=False)[0]
        scores = result.probs.data.cpu().tolist()
        ranked = sorted(((result.names[i], score) for i, score in enumerate(scores)), key=lambda item: item[1], reverse=True)
        name, confidence = ranked[0]
        if confidence < threshold:
            st.warning(f"Belum yakin ({confidence:.1%}). Coba foto lebih jelas dengan satu buah dominan.")
        else:
            fruit, condition = LABELS.get(name, (name, ""))
            st.success(f"{fruit} — {condition} ({confidence:.1%})")
        st.subheader("Skor semua kelas")
        for label, score in ranked:
            fruit, condition = LABELS.get(label, (label, ""))
            st.write(f"{fruit} {condition}: {score:.1%}")
            st.progress(float(score))
