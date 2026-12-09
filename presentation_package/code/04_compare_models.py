from pathlib import Path
import time
import pandas as pd
import torch
from ultralytics import YOLO


def evaluate_model(weights_path: str, data_yaml: str, imgsz: int, device):
    model = YOLO(weights_path)
    start = time.perf_counter()
    metrics = model.val(data=data_yaml, imgsz=imgsz, device=device, verbose=False)
    elapsed = time.perf_counter() - start

    return {
        "model": weights_path,
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "val_time_sec": round(elapsed, 2),
    }


def main():
    data_yaml = "configs/mot17_yolo.yaml"
    imgsz = 640
    device = 0 if torch.cuda.is_available() else "cpu"

    candidates = [
        "yolo11n.pt",
        "outputs/training/best.pt",
    ]

    rows = []
    for w in candidates:
        if Path(w).exists():
            rows.append(evaluate_model(w, data_yaml, imgsz, device))
        else:
            print(f"Skipping missing weight: {w}")

    if rows:
        df = pd.DataFrame(rows)
        out_csv = Path("outputs/training/comparison.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        print("\n=== Model Comparison ===")
        print(df.to_string(index=False))
        print(f"\nSaved comparison to: {out_csv}")


if __name__ == "__main__":
    main()