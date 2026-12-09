import argparse
from pathlib import Path
import shutil
import torch
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="configs/mot17_yolo.yaml")
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", type=str, default="mot17_yolo11n")
    parser.add_argument("--project", type=str, default="outputs/training")
    return parser.parse_args()


def main():
    args = parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    run_dir = Path(results.save_dir)
    best_weight = run_dir / "weights" / "best.pt"
    exported_best = Path(args.project) / "best.pt"

    if best_weight.exists():
        shutil.copy2(best_weight, exported_best)
        print(f"Saved best weights to: {exported_best}")

    csv_path = run_dir / "results.csv"
    print(f"Training logs & loss curves saved in: {run_dir}")
    print(f"Results CSV path: {csv_path}")


if __name__ == "__main__":
    main()