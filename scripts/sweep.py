"""
Hyperparameter sweep — train each config for N epochs and compare results.

Usage:
    python scripts/sweep.py
    python scripts/sweep.py --epochs 10 --model yolov8n-seg
"""
import argparse
import csv
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
DATA_YAML = ROOT / "data" / "dataset.yaml"
RUNS_DIR = ROOT / "runs" / "sweep"

# ── Define configs to compare ──────────────────────────────────────────────
# Each dict is one training run. Add/remove/edit freely.
# Keys must match valid ultralytics train() parameter names.
CONFIGS = [
    {
        "name": "lr_low",
        "lr0": 0.001,
        "imgsz": 640,
        "mosaic": 1.0,
        "degrees": 10.0,
    },
    {
        "name": "lr_default",
        "lr0": 0.01,
        "imgsz": 640,
        "mosaic": 1.0,
        "degrees": 10.0,
    },
    {
        "name": "lr_high",
        "lr0": 0.05,
        "imgsz": 640,
        "mosaic": 1.0,
        "degrees": 10.0,
    },
    {
        "name": "large_img",
        "lr0": 0.01,
        "imgsz": 1024,
        "mosaic": 1.0,
        "degrees": 10.0,
    },
    {
        "name": "no_mosaic",
        "lr0": 0.01,
        "imgsz": 640,
        "mosaic": 0.0,
        "degrees": 10.0,
    },
    {
        "name": "no_rotation",
        "lr0": 0.01,
        "imgsz": 640,
        "mosaic": 1.0,
        "degrees": 0.0,
    },
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--model", default="yolov8n-seg.pt")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="mps")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def run_config(cfg: dict, args) -> dict:
    name = cfg.pop("name")
    print(f"\n{'='*60}")
    print(f"Running config: {name}  |  {cfg}")
    print(f"{'='*60}")

    model = YOLO(args.model)
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(RUNS_DIR),
        name=name,
        verbose=False,
        plots=False,   # skip plots to save time during sweep
        save=True,
        # fixed augmentation defaults (overridden by cfg below)
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        **cfg,         # apply this config's hyperparams
    )

    # read the last row of results.csv = metrics at final epoch
    results_csv = RUNS_DIR / name / "results.csv"
    with open(results_csv) as f:
        rows = list(csv.DictReader(f))
    last = rows[-1]

    return {
        "name": name,
        **cfg,
        "mAP50(M)":    round(float(last["metrics/mAP50(M)"]), 4),
        "mAP50-95(M)": round(float(last["metrics/mAP50-95(M)"]), 4),
        "mAP50(B)":    round(float(last["metrics/mAP50(B)"]), 4),
        "seg_loss":    round(float(last["val/seg_loss"]), 4),
    }


def main():
    args = parse_args()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    summary = []
    for cfg in CONFIGS:
        result = run_config(dict(cfg), args)  # copy so CONFIGS stays intact
        summary.append(result)
        print(f"\n  → mAP@50(mask): {result['mAP50(M)']:.4f}  |  mAP@50-95(mask): {result['mAP50-95(M)']:.4f}")

    # print comparison table
    print(f"\n{'='*60}")
    print(f"{'SWEEP RESULTS':^60}")
    print(f"{'='*60}")
    header = f"{'name':<14} {'lr0':>6} {'imgsz':>6} {'mosaic':>7} {'deg':>5} {'mAP50':>7} {'mAP50-95':>9}"
    print(header)
    print("-" * 60)

    summary.sort(key=lambda r: r["mAP50(M)"], reverse=True)
    for r in summary:
        print(
            f"{r['name']:<14}"
            f" {r.get('lr0', '-'):>6}"
            f" {r.get('imgsz', '-'):>6}"
            f" {r.get('mosaic', '-'):>7}"
            f" {r.get('degrees', '-'):>5}"
            f" {r['mAP50(M)']:>7.4f}"
            f" {r['mAP50-95(M)']:>9.4f}"
        )

    print(f"\nBest config: {summary[0]['name']}  (mAP@50 mask = {summary[0]['mAP50(M)']:.4f})")
    print(f"Weights at:  {RUNS_DIR / summary[0]['name'] / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
