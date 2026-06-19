"""
Train YOLOv8 instance segmentation on AlphaDent dataset.

Quick baseline:  python scripts/train.py --model yolov8n-seg --epochs 50
Better run:      python scripts/train.py --model yolov8m-seg --epochs 100 --imgsz 1280
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
DATA_YAML = ROOT / "data" / "dataset.yaml"
RUNS_DIR = ROOT / "runs"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolov8n-seg.pt", help="Starting checkpoint")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="mps", help="mps | cpu | 0 (CUDA)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--name", default=None, help="Run name under runs/")
    p.add_argument("--resume", action="store_true", help="Resume last run")
    return p.parse_args()


def main():
    args = parse_args()

    run_name = args.name or f"{args.model.replace('.pt', '')}_{args.imgsz}px"

    model = YOLO(args.model)

    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(RUNS_DIR),
        name=run_name,
        resume=args.resume,
        # augmentation
        mosaic=1.0,
        degrees=10.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        # saves best + last
        save=True,
        save_period=-1,
        # logging
        verbose=True,
        plots=True,
    )

    print(f"\nBest weights: {RUNS_DIR / run_name / 'weights' / 'best.pt'}")
    return results


if __name__ == "__main__":
    main()
