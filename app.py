import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
from ultralytics import YOLO

# 🔹 Import your model
from Model import FaceMaskModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "checkpoints/best_model.pth"
CLASS_NAMES = ["Mask", "No Mask", "Incorrect Mask"]

# Preprocessing for mask classifier
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

@st.cache_resource
def load_models():
    # Load mask classifier
    mask_model = FaceMaskModel()
    mask_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    mask_model.to(DEVICE).eval()
    
    # Load YOLO face detector
    face_detector = YOLO("yolov12l-face.pt")  # pretrained face detector
    
    return mask_model, face_detector

mask_model, face_detector = load_models()

st.title("😷 Real-Time Mask Detection (Webcam)")

# Persistent session state
if "run_webcam" not in st.session_state:
    st.session_state.run_webcam = False

# Buttons to control webcam
col1, col2 = st.columns(2)
with col1:
    if st.button("▶️ Start Webcam"):
        st.session_state.run_webcam = True
with col2:
    if st.button("⏹ Stop Webcam"):
        st.session_state.run_webcam = False

FRAME_WINDOW = st.empty()

if st.session_state.run_webcam:
    cap = cv2.VideoCapture(0)

    while st.session_state.run_webcam and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.write("⚠️ Failed to access webcam")
            break

        img_cv2 = frame.copy()

        # Run YOLO detection
        results = face_detector(img_cv2)
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)

        for (x1, y1, x2, y2) in boxes:
            # Crop face
            face = img_cv2[y1:y2, x1:x2]
            if face.size == 0:
                continue

            face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
            input_tensor = transform(face_pil).unsqueeze(0).to(DEVICE)

            # Mask classification
            with torch.no_grad():
                output = mask_model(input_tensor)
                probs = F.softmax(output, dim=1)
                pred_class = torch.argmax(probs, dim=1).item()

            # Draw box + label
            label = f"{CLASS_NAMES[pred_class]} ({probs[0][pred_class]:.2f})"
            color = (0, 255, 0) if pred_class == 0 else (0, 0, 255) if pred_class == 1 else (0, 255, 255)

            cv2.rectangle(img_cv2, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img_cv2, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Show frame in Streamlit
        output_img = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(output_img, channels="RGB")

    cap.release()
