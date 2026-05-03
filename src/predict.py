"""
Inference script.

Usage:
    python src/predict.py --weights runs/train/ppe_yolov8n_main/weights/best.pt --source path/to/image.jpg
    python src/predict.py --weights ... --source path/to/video.mp4
"""
import argparse
import os
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="PPE Detection Inference")
    p.add_argument('--weights', type=str, required=True)
    p.add_argument('--source', type=str, required=True)
    p.add_argument('--conf', type=float, default=0.4)
    p.add_argument('--iou', type=float, default=0.45)
    p.add_argument('--imgsz', type=int, default=480)
    p.add_argument('--project', type=str, default='/app/Code/ppe-detection/runs/predict')
    p.add_argument('--name', type=str, default='inference')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Weights tidak ditemukan: {args.weights}")

    print(f"🔍 Loading {args.weights}")
    model = YOLO(args.weights)

    print(f"📷 Source: {args.source}")
    print(f"⚙️  conf={args.conf}, iou={args.iou}, imgsz={args.imgsz}\n")

    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
        verbose=True
    )

    if isinstance(results, list):
        total = sum(len(r.boxes) if r.boxes is not None else 0 for r in results)
        print(f"\n✅ Processed {len(results)} item(s), total detections: {total}")
    print(f"📁 Output: {args.project}/{args.name}/")


if __name__ == '__main__':
    main()
