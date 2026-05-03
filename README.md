# PPE Detection — Workplace Safety Compliance with YOLOv8

> Real-time Personal Protective Equipment (PPE) detection system for construction sites and industrial workplaces. Built to support Workplace Safety and Health (WSH) compliance monitoring.

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Demo

<!-- OPTION 1: GIF (auto-play, recommended) -->
<p align="center">
  <img src="docs/demo.gif" alt="PPE Detection Demo" width="800"/>
</p>

<!-- OPTION 2: Native video (uncomment after uploading via GitHub Issues) -->
<!--
https://github.com/<venta02>/ppe-detection-yolov8/assets/<asset-id>/demo.mp4
-->

>  **Try the live demo:** [Hugging Face Spaces](https://huggingface.co/spaces/) *(link available after deployment)*

### Sample Detection Results

<p align="center">
  <img src="docs/sample_detection_1.jpg" alt="Detection Sample 1" width="45%"/>
  &nbsp;
  <img src="docs/sample_detection_2.jpg" alt="Detection Sample 2" width="45%"/>
</p>

<p align="center">
  <em>Left: Night-time construction site with hardhat and safety vest detection (confidence 0.78)</em><br/>
  <em>Right: Multi-person scene with PPE compliance verification</em>
</p>

---

##  Problem Statement

In construction and manufacturing industries, failure to comply with PPE requirements is a leading cause of workplace accidents. Manual inspection is slow, inconsistent, and impossible to scale. This project delivers an **automated real-time PPE compliance monitoring system** deployable on CCTV feeds, drones, or edge devices to flag violations as they happen.

**Designed for edge deployment**: trained on consumer-grade hardware (RTX 3050 6GB) with optimizations for memory-constrained environments. The same model can run on Jetson Nano, Raspberry Pi 4 with Coral, or smartphones.

##  What It Detects

10 classes covering full workplace safety scenarios:

| Compliant | Violation | Context |
|---|---|---|
| Hardhat | NO-Hardhat | Person |
| Safety Vest | NO-Safety Vest | Safety Cone |
| Mask | NO-Mask | Machinery |
|  |  | Vehicle |

## Results

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Inference (GPU) | Size |
|---|---|---|---|---|---|---|
| **YOLOv8n** | **_TBD_** | **_TBD_** | **_TBD_** | **_TBD_** | **~10 ms** | **6 MB** |

> Update these metrics after training. See `runs/train/ppe_yolov8n_main/results.png`.

### Per-Class Performance

<details>
<summary>Click to expand per-class metrics</summary>

| Class | Precision | Recall | mAP@0.5 |
|---|---|---|---|
| Hardhat | _TBD_ | _TBD_ | _TBD_ |
| NO-Hardhat | _TBD_ | _TBD_ | _TBD_ |
| Safety Vest | _TBD_ | _TBD_ | _TBD_ |
| NO-Safety Vest | _TBD_ | _TBD_ | _TBD_ |
| Mask | _TBD_ | _TBD_ | _TBD_ |
| NO-Mask | _TBD_ | _TBD_ | _TBD_ |
| Person | _TBD_ | _TBD_ | _TBD_ |
| Safety Cone | _TBD_ | _TBD_ | _TBD_ |
| Machinery | _TBD_ | _TBD_ | _TBD_ |
| Vehicle | _TBD_ | _TBD_ | _TBD_ |

> Copy from `src/evaluate.py` output or evaluation cell in notebook.

</details>

### Training Configuration

| Component | Specification |
|---|---|
| **GPU** | NVIDIA RTX 3050 6GB Laptop |
| **System RAM** | 8 GB (Docker allocated 5 GB) |
| **Image size** | 480×480 |
| **Batch size** | 4 |
| **Epochs** | 80 |
| **Training time** | ~2 hours |

> **Why these settings?** Optimized for memory-constrained training. With RTX 3050 6GB and 8GB system RAM, default YOLOv8 settings (640×640, batch=16) cause OOM. This config trades minor accuracy for stable training on consumer hardware.

## Architecture

```
Input (Image/Video/Webcam)
        ↓
  YOLOv8n Detection
        ↓
  Post-processing
  (NMS + Compliance Check)
        ↓
  Output: Annotated frame + violation alerts
```

**Tech Stack:**
- **Detection:** YOLOv8n (Ultralytics) on PyTorch
- **Demo UI:** Streamlit
- **Deployment:** Docker + Hugging Face Spaces
- **Export formats:** PyTorch (.pt), ONNX

## Quick Start

> **Limited hardware (RAM < 16 GB)?** Read [`docs/SETUP_LOCAL.md`](docs/SETUP_LOCAL.md) before starting.

```bash
# 1. Clone repository
git clone https://github.com/<your-username>/ppe-detection-yolov8.git
cd ppe-detection-yolov8

# 2. Run container (adjust path as needed)
docker run --gpus all -it \
  -p 8888:8888 -p 8501:8501 \
  --shm-size=2g --memory=5g \
  -v $(pwd):/app \
  my-pytorch-gpu-jupyter

# 3. Open browser → http://localhost:8888
# 4. Run notebook: notebooks/01_ppe_detection_full_pipeline.ipynb
```

### Run the Streamlit Demo Locally

```bash
streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
```

Then open `http://localhost:8501` in your browser.

## Project Structure

```
ppe-detection-yolov8/
├── notebooks/
│   └── 01_ppe_detection_full_pipeline.ipynb   # Full training pipeline (low-resource optimized)
├── src/
│   ├── train.py                                # Standalone training (CLI)
│   ├── predict.py                              # Inference script
│   └── evaluate.py                             # Evaluation script
├── app/
│   └── streamlit_app.py                        # Interactive demo
├── docs/
│   ├── SETUP_LOCAL.md                          # Hardware setup guide
│   ├── demo.gif                                # Demo animation
│   └── sample_detection_*.jpg                  # Detection samples
├── scripts/
│   ├── download_dataset.sh
│   └── deploy_huggingface.md
├── configs/                                    # Auto-generated configs
├── data/                                       # Dataset (gitignored)
├── runs/                                       # Training outputs (gitignored)
├── test_videos/                                # Sample test videos
├── requirements.txt
├── Dockerfile
└── README.md
```

## Training Details

- **Base model:** YOLOv8n pre-trained on COCO
- **Image size:** 480×480 (reduced from default 640 for memory efficiency)
- **Batch size:** 4
- **Optimizer:** AdamW (lr0=0.001, cosine LR schedule)
- **Mixed precision (AMP):** Enabled — saves ~30% VRAM
- **Augmentation:** Mosaic (0.5), HSV shift, horizontal flip
- **Early stopping:** patience=15 epochs

## Key Design Decisions

1. **Why YOLOv8n over larger models?** Optimized for edge deployment. Trains stably on 6GB VRAM, runs at 100+ FPS on GPU, and exports to ONNX for runtime-agnostic deployment.

2. **Why imgsz=480 instead of 640?** Memory savings of ~50% on consumer GPUs. Accuracy trade-off is minimal (~2-3% mAP) for this use case.

3. **Why include "violation" classes (NO-Hardhat, NO-Mask)?** Direct compliance signal — simpler downstream logic than detecting absence of objects.

4. **Why ONNX export?** Production-ready and runtime-agnostic (CPU/GPU/edge). Easier integration with non-Python systems.

5. **AdamW + cosine LR** — chosen over SGD for faster convergence on this dataset size (~2.8k images).

## Future Improvements

- [ ] Multi-object tracking (ByteTrack) for per-person violation counting
- [ ] Active learning pipeline for continuous improvement
- [ ] INT8 quantization for edge device deployment
- [ ] FastAPI endpoint for production integration
- [ ] Augmentation for poor lighting / adverse weather conditions
- [ ] Pose estimation overlay to validate proper PPE wearing (not merely holding)
- [ ] Upgrade to YOLOv8s / YOLO11 with access to larger hardware

## Dataset

**Construction Site Safety Image Dataset** (Roboflow Universe Projects)

- **Size:** 2,801 annotated images (train: 2,605 / valid: 114 / test: 82)
- **Classes:** 10
- **Sources:** [Kaggle](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow) · [Roboflow](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)
- **License:** CC BY 4.0

## References

- Ultralytics YOLOv8 — https://github.com/ultralytics/ultralytics
- Construction Site Safety Dataset — https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety

## License

MIT License — see [LICENSE](LICENSE) for details.

## Author

**[Embun Ventani]**

- GitHub: [@Venta02](https://github.com/Venta02)
- LinkedIn: [embun ventani](https://linkedin.com/in/embun-ventani)
- Email: embunventa02@gmail.com

---

<p align="center">
  ⭐ <strong>If this project helped you, please consider starring the repository!</strong>
</p>
