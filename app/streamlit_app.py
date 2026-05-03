"""
PPE Detection — Streamlit Demo (Low-Resource Edition)
Run: streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
"""
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
import tempfile
import os
import time

st.set_page_config(page_title="PPE Detection", page_icon="⛑️", layout="wide")

# ---------- HEADER ----------
st.title("⛑️ PPE Detection — Workplace Safety Monitor")
st.markdown(
    "Real-time PPE detection (helmet, safety vest, mask) using YOLOv8n. "
    "Built for construction site safety compliance."
)

# ---------- SIDEBAR ----------
st.sidebar.header("⚙️ Configuration")

DEFAULT_WEIGHTS = "C:/Users/luqman_Arif/nothing/DockerProjects/PytorchGPU/Code/ppe-detection/runs/train/ppe_yolov8n_main/weights/best.pt"
weights_path = st.sidebar.text_input(
    "Model weights path",
    value=DEFAULT_WEIGHTS,
    help="Path ke trained .pt file"
)

conf_threshold = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.4, 0.05)
iou_threshold  = st.sidebar.slider("IoU threshold (NMS)", 0.0, 1.0, 0.45, 0.05)
imgsz          = st.sidebar.selectbox("Inference size", [320, 480, 640], index=1)

st.sidebar.markdown("---")
input_mode = st.sidebar.radio(
    "Input source",
    ["📷 Image upload", "🎬 Video upload", "📹 Webcam (snapshot)"]
)

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        return None
    return YOLO(path)

if not os.path.exists(weights_path):
    st.error(f"❌ Model file tidak ditemukan: `{weights_path}`")
    st.info(
        "Edit path weights di sidebar, atau jalankan training dulu di "
        "`notebooks/01_ppe_detection_full_pipeline.ipynb`."
    )
    st.stop()

model = load_model(weights_path)
class_names = model.names if hasattr(model, 'names') else {}

with st.sidebar.expander("📋 Detected classes"):
    for idx, name in class_names.items():
        st.write(f"- {idx}: {name}")

# ---------- HELPERS ----------
def run_image(image_np):
    start = time.time()
    results = model(image_np, conf=conf_threshold, iou=iou_threshold,
                    imgsz=imgsz, verbose=False)
    elapsed = (time.time() - start) * 1000
    return results[0], elapsed

def summarize_detections(result):
    counts = {}
    if result.boxes is None or len(result.boxes) == 0:
        return counts
    for cls_id in result.boxes.cls.cpu().numpy().astype(int):
        name = class_names.get(int(cls_id), f"class_{cls_id}")
        counts[name] = counts.get(name, 0) + 1
    return counts

def safety_compliance_check(counts):
    violations = []
    if counts.get('NO-Hardhat', 0) > 0:
        violations.append(f"❌ {counts['NO-Hardhat']} orang tidak pakai helm")
    if counts.get('NO-Safety Vest', 0) > 0:
        violations.append(f"❌ {counts['NO-Safety Vest']} orang tidak pakai safety vest")
    if counts.get('NO-Mask', 0) > 0:
        violations.append(f"⚠️ {counts['NO-Mask']} orang tidak pakai masker")
    return violations

# ---------- MAIN ----------
if input_mode == "📷 Image upload":
    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        img_np = np.array(img)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(img, use_column_width=True)
        with col2:
            st.subheader("Detection Result")
            result, elapsed_ms = run_image(img_np)
            annotated = result.plot()
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)

        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        col1.metric("⏱️ Inference time", f"{elapsed_ms:.1f} ms")
        col2.metric("📊 FPS", f"{1000/elapsed_ms:.1f}")
        col3.metric("🎯 Detections", len(result.boxes) if result.boxes is not None else 0)

        counts = summarize_detections(result)
        if counts:
            st.subheader("📈 Detected Objects")
            cols = st.columns(min(len(counts), 5))
            for col, (name, cnt) in zip(cols, counts.items()):
                col.metric(name, cnt)

        violations = safety_compliance_check(counts)
        if violations:
            st.subheader("⚠️ Safety Compliance Issues")
            for v in violations:
                st.warning(v)
        elif counts:
            st.success("✅ All workers wearing required PPE")

elif input_mode == "🎬 Video upload":
    uploaded = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded.read())
        tfile.close()
        st.video(tfile.name)

        if st.button("🚀 Run Detection on Video"):
            cap = cv2.VideoCapture(tfile.name)
            fps_in = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))

            progress = st.progress(0)
            status = st.empty()
            frame_idx = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                results = model(frame, conf=conf_threshold, iou=iou_threshold,
                                imgsz=imgsz, verbose=False)
                annotated = results[0].plot()
                out.write(annotated)
                frame_idx += 1
                if frame_idx % 5 == 0:
                    progress.progress(min(frame_idx / total_frames, 1.0))
                    status.text(f"Frame {frame_idx}/{total_frames}")

            cap.release()
            out.release()
            progress.progress(1.0)
            status.text("✅ Done!")

            with open(output_path, 'rb') as f:
                st.download_button(
                    "📥 Download annotated video",
                    f, file_name="ppe_detection_output.mp4", mime="video/mp4"
                )

elif input_mode == "📹 Webcam (snapshot)":
    img_file_buffer = st.camera_input("Take a picture")
    if img_file_buffer is not None:
        img = Image.open(img_file_buffer).convert("RGB")
        img_np = np.array(img)

        result, elapsed_ms = run_image(img_np)
        annotated = result.plot()
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)

        counts = summarize_detections(result)
        if counts:
            cols = st.columns(min(len(counts), 5))
            for col, (name, cnt) in zip(cols, counts.items()):
                col.metric(name, cnt)

        violations = safety_compliance_check(counts)
        if violations:
            for v in violations:
                st.warning(v)
        elif counts:
            st.success("✅ All workers wearing required PPE")

# ---------- FOOTER ----------
st.markdown("---")
st.markdown(
    "Built with [YOLOv8](https://github.com/ultralytics/ultralytics) + [Streamlit](https://streamlit.io). "
    "Trained on [Construction Site Safety dataset](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)."
)
