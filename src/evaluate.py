"""
Evaluate trained model.

Usage:
    python src/evaluate.py --weights runs/train/ppe_yolov8n_main/weights/best.pt
"""
import argparse
import os
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate PPE detection model")
    p.add_argument('--weights', type=str, required=True)
    p.add_argument('--data', type=str, default='/app/Code/ppe-detection/configs/data_fixed.yaml')
    p.add_argument('--split', type=str, default='test', choices=['val', 'test'])
    p.add_argument('--imgsz', type=int, default=480)
    p.add_argument('--batch', type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()

    print(f"🔍 Loading {args.weights}")
    model = YOLO(args.weights)

    print(f"📊 Evaluating on {args.split} split...\n")
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        plots=True,
        verbose=True
    )

    print("\n" + "="*60)
    print(f"📈 Overall Metrics ({args.split} set)")
    print("="*60)
    print(f"  mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"  Precision    : {metrics.box.mp:.4f}")
    print(f"  Recall       : {metrics.box.mr:.4f}")

    print("\n" + "-"*60)
    print("📊 Per-class mAP@0.5")
    print("-"*60)
    class_names = model.names
    for i, ap in enumerate(metrics.box.maps):
        name = class_names.get(i, f"class_{i}") if isinstance(class_names, dict) else class_names[i]
        print(f"  {name:<20s}: {ap:.4f}")
    print("="*60)


if __name__ == '__main__':
    main()
