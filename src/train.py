"""
Standalone training script — Low-Resource Edition.
Pakai ini kalau Jupyter terlalu makan RAM.

Usage:
    cd /app/Code/ppe-detection
    python src/train.py

    # Custom args
    python src/train.py --epochs 50 --imgsz 320 --batch 2
"""
import argparse
import os
import gc
import torch
import yaml
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLOv8n for PPE Detection (low-resource)")
    p.add_argument('--data', type=str, default='/app/Code/ppe-detection/configs/data_fixed.yaml')
    p.add_argument('--model', type=str, default='yolov8n',
                   choices=['yolov8n', 'yolov8s'])
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--imgsz', type=int, default=480, help='480 default; turunkan ke 320 kalau OOM')
    p.add_argument('--batch', type=int, default=4, help='4 default; turunkan ke 2 kalau OOM')
    p.add_argument('--workers', type=int, default=0, help='0 = no multiprocessing (paling aman)')
    p.add_argument('--name', type=str, default='ppe_yolov8n_main')
    p.add_argument('--project', type=str, default='/app/Code/ppe-detection/runs/train')
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--lr0', type=float, default=0.001)
    p.add_argument('--mosaic', type=float, default=0.5)
    p.add_argument('--resume', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data config tidak ditemukan: {args.data}\n"
                                "Run notebook dulu untuk generate data_fixed.yaml")

    # Memory cleanup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Info
    with open(args.data) as f:
        cfg = yaml.safe_load(f)
    print(f"📊 Dataset: {cfg.get('path', '?')}")
    print(f"📊 Classes: {len(cfg.get('names', []))}")

    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"   VRAM: {vram_gb:.1f} GB")

    print(f"\n{'='*60}")
    print(f"Training: {args.model}, epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}")
    print(f"{'='*60}\n")

    model = YOLO(f"{args.model}.pt")

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=False,
        amp=True,
        name=args.name,
        project=args.project,
        patience=args.patience,
        save=True,
        save_period=20,
        device=device,
        optimizer='AdamW',
        lr0=args.lr0,
        lrf=0.01,
        cos_lr=True,
        augment=True,
        mosaic=args.mosaic,
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        close_mosaic=10,
        plots=True,
        verbose=True,
        exist_ok=True,
        resume=args.resume
    )

    print("\n" + "="*60)
    print("✅ Training complete!")
    print(f"📁 Best weights: {args.project}/{args.name}/weights/best.pt")
    print("="*60)


if __name__ == '__main__':
    main()
