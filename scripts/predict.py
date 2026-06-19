"""
Run inference on test set and generate submission CSV.

Usage:
    python scripts/predict.py --weights runs/yolov8n-seg_1024px/weights/best.pt
    python scripts/predict.py --weights runs/yolov8m-seg_1024px/weights/best.pt --conf 0.25
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
TEST_DIR = Path("/Users/egormaksimov/Downloads/alpha-dent/AlphaDent/images/test")
SUBMIT_DIR = ROOT / "runs"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="Path to best.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--device", default="mps")
    p.add_argument("--out", default=None, help="Output CSV path")
    return p.parse_args()


def poly_to_str(xy_pairs) -> str:
    """Flatten [[x,y], ...] → 'x y x y ...' with 6 decimal places."""
    tokens = []
    for x, y in xy_pairs:
        tokens.append(f"{x:.6f}")
        tokens.append(f"{y:.6f}")
    return " ".join(tokens)


def main():
    args = parse_args()

    weights = Path(args.weights)
    out_path = Path(args.out) if args.out else weights.parent.parent / "submission.csv"

    model = YOLO(str(weights))

    images = sorted(TEST_DIR.glob("*.jpg"))
    print(f"Running inference on {len(images)} test images...")

    rows = []
    row_id = 0

    for img_path in images:
        patient_id = img_path.stem  # e.g. test_000

        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )

        result = results[0]

        if result.masks is None or len(result.masks) == 0:
            continue

        for mask, cls, conf in zip(
            result.masks.xyn,       # normalised polygon coords list-of-arrays
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
        ):
            poly_str = poly_to_str(mask)
            rows.append({
                "id": row_id,
                "patient_id": patient_id,
                "class_id": int(cls),
                "confidence": round(float(conf), 10),
                "poly": poly_str,
            })
            row_id += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "patient_id", "class_id", "confidence", "poly"],
                                quoting=csv.QUOTE_NONNUMERIC)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} predictions → {out_path}")


if __name__ == "__main__":
    main()
