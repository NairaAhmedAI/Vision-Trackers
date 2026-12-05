"""
Person 7 - MOT17 Detection & Appearance Feature Extraction
==========================================================
Runs up to three pedestrian detectors on the 7 MOT17-FRCNN training sequences:
  1. `yolo11n`      : Pretrained COCO YOLO11n (`yolo11n.pt`, person class 0)
  2. `finetuned`    : MOT17 fine-tuned YOLO11n (`outputs/training/best.pt`)
  3. `public_frcnn` : Official MOT17 public FRCNN detections (`det/det.txt`)

For every (detector, sequence) pair, extracts Person 6's HSV upper/lower-body
appearance descriptors (`extract_appearances`) and caches:
  - `outputs/eval_cache/<detector>/<seq>.npz`  (frames, dets [N,5], feats [N,D])
  - `outputs/eval_cache/<detector>/<seq>_det.txt` (MOT-format detections)

Usage:
  python -m src.detection.detect_mot --detectors yolo11n finetuned public_frcnn
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.tracking.association import FEATURE_DIM, extract_appearances


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOT17_TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "MOT17" / "train"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "outputs" / "eval_cache"

MOT17_SEQUENCES = [
    "MOT17-02-FRCNN",
    "MOT17-04-FRCNN",
    "MOT17-05-FRCNN",
    "MOT17-09-FRCNN",
    "MOT17-10-FRCNN",
    "MOT17-11-FRCNN",
    "MOT17-13-FRCNN",
]

DETECTOR_WEIGHTS = {
    "yolo11n": PROJECT_ROOT / "yolo11n.pt",
    "finetuned": PROJECT_ROOT / "outputs" / "training" / "best.pt",
}


def get_sequence_images(seq_dir: Path) -> list[Path]:
    img_dir = seq_dir / "img1"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing img1 directory in {seq_dir}")
    return sorted(img_dir.glob("*.jpg"), key=lambda p: int(p.stem))


def load_public_frcnn_dets(det_path: Path, min_conf: float = 0.0) -> dict[int, np.ndarray]:
    """Load MOT17 public det/det.txt into {frame_id: Nx5 [x1, y1, x2, y2, score]}."""
    if not det_path.exists():
        raise FileNotFoundError(f"Public det.txt not found: {det_path}")
    data = np.loadtxt(str(det_path), delimiter=",")
    if data.size == 0:
        return {}
    if data.ndim == 1:
        data = data.reshape(1, -1)
    by_frame: dict[int, list[list[float]]] = {}
    for row in data:
        score = float(row[6])
        if score < min_conf:
            continue
        f = int(row[0])
        x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
        if w <= 1.0 or h <= 1.0:
            continue
        by_frame.setdefault(f, []).append([x, y, x + w, y + h, score])
    return {k: np.asarray(v, dtype=np.float32) for k, v in by_frame.items()}


def save_detection_cache(
    cache_dir: Path,
    detector: str,
    seq_name: str,
    frame_ids: np.ndarray,
    dets: np.ndarray,
    feats: np.ndarray,
) -> Path:
    out_dir = cache_dir / detector
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{seq_name}.npz"
    np.savez_compressed(
        str(npz_path),
        frame_ids=frame_ids.astype(np.int32),
        dets=dets.astype(np.float32),
        feats=feats.astype(np.float32),
    )

    # Also write MOT-format det.txt for interoperability with run_tracking.py
    txt_path = out_dir / f"{seq_name}_det.txt"
    lines = []
    for fid, box in zip(frame_ids, dets):
        x1, y1, x2, y2, score = box
        lines.append(
            f"{int(fid)},-1,{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{score:.4f},-1,-1,-1"
        )
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    return npz_path


def load_detection_cache(
    npz_path: Path,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """
    Load cached detections + appearance features.
    Returns (dets_by_frame, feats_by_frame) where:
      dets_by_frame[f]  : Nx5 float32 [x1, y1, x2, y2, score]
      feats_by_frame[f] : NxD float32 appearance descriptors
    """
    data = np.load(str(npz_path))
    fids = data["frame_ids"]
    dets = data["dets"]
    feats = data["feats"]

    dets_by_frame: dict[int, np.ndarray] = {}
    feats_by_frame: dict[int, np.ndarray] = {}
    if len(fids) == 0:
        return dets_by_frame, feats_by_frame

    # Group contiguous frame slices efficiently
    order = np.argsort(fids, kind="stable")
    fids = fids[order]
    dets = dets[order]
    feats = feats[order]
    unique_fids, idx = np.unique(fids, return_index=True)
    ends = np.append(idx[1:], len(fids))
    for f, s, e in zip(unique_fids, idx, ends):
        dets_by_frame[int(f)] = dets[s:e]
        feats_by_frame[int(f)] = feats[s:e]
    return dets_by_frame, feats_by_frame


def run_public_frcnn_sequence(
    seq_dir: Path,
    cache_dir: Path,
    min_conf: float = 0.05,
    skip_existing: bool = True,
) -> Path:
    seq_name = seq_dir.name
    npz_path = cache_dir / "public_frcnn" / f"{seq_name}.npz"
    if skip_existing and npz_path.exists():
        print(f"[skip] public_frcnn / {seq_name} (cached)")
        return npz_path

    img_paths = get_sequence_images(seq_dir)
    by_frame = load_public_frcnn_dets(seq_dir / "det" / "det.txt", min_conf=min_conf)

    all_fids, all_dets, all_feats = [], [], []
    for f_idx, img_path in enumerate(
        tqdm(img_paths, desc=f"public_frcnn {seq_name}", leave=False), start=1
    ):
        frame_dets = by_frame.get(f_idx)
        if frame_dets is None or len(frame_dets) == 0:
            continue
        frame = cv2.imread(str(img_path))
        feats = extract_appearances(frame, frame_dets[:, :4])
        all_fids.append(np.full(len(frame_dets), f_idx, dtype=np.int32))
        all_dets.append(frame_dets)
        all_feats.append(feats)

    if all_dets:
        fids_arr = np.concatenate(all_fids)
        dets_arr = np.concatenate(all_dets, axis=0)
        feats_arr = np.concatenate(all_feats, axis=0)
    else:
        fids_arr = np.zeros((0,), dtype=np.int32)
        dets_arr = np.zeros((0, 5), dtype=np.float32)
        feats_arr = np.zeros((0, FEATURE_DIM), dtype=np.float32)

    return save_detection_cache(cache_dir, "public_frcnn", seq_name, fids_arr, dets_arr, feats_arr)


def run_yolo_sequence(
    detector_name: str,
    model,
    seq_dir: Path,
    cache_dir: Path,
    conf: float = 0.10,
    imgsz: int = 640,
    device: str | None = None,
    batch_size: int = 8,
    skip_existing: bool = True,
) -> Path:
    seq_name = seq_dir.name
    npz_path = cache_dir / detector_name / f"{seq_name}.npz"
    if skip_existing and npz_path.exists():
        print(f"[skip] {detector_name} / {seq_name} (cached)")
        return npz_path

    img_paths = get_sequence_images(seq_dir)
    all_fids, all_dets, all_feats = [], [], []

    pbar = tqdm(total=len(img_paths), desc=f"{detector_name} {seq_name}", leave=False)
    for start in range(0, len(img_paths), batch_size):
        batch_paths = img_paths[start : start + batch_size]
        results = model.predict(
            source=[str(p) for p in batch_paths],
            classes=[0],
            conf=conf,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        for offset, res in enumerate(results):
            f_idx = start + offset + 1
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                scores = res.boxes.conf.cpu().numpy().astype(np.float32)[:, None]
                frame_dets = np.concatenate([xyxy, scores], axis=1)
                frame = res.orig_img
                feats = extract_appearances(frame, xyxy)
                all_fids.append(np.full(len(frame_dets), f_idx, dtype=np.int32))
                all_dets.append(frame_dets)
                all_feats.append(feats)
            pbar.update(1)
    pbar.close()

    if all_dets:
        fids_arr = np.concatenate(all_fids)
        dets_arr = np.concatenate(all_dets, axis=0)
        feats_arr = np.concatenate(all_feats, axis=0)
    else:
        fids_arr = np.zeros((0,), dtype=np.int32)
        dets_arr = np.zeros((0, 5), dtype=np.float32)
        feats_arr = np.zeros((0, FEATURE_DIM), dtype=np.float32)

    return save_detection_cache(cache_dir, detector_name, seq_name, fids_arr, dets_arr, feats_arr)


def run_all_detectors(
    mot17_train_dir: Path = MOT17_TRAIN_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    detectors: list[str] | None = None,
    sequences: list[str] | None = None,
    conf: float = 0.10,
    imgsz: int = 640,
    device: str | None = None,
    batch_size: int = 8,
    skip_existing: bool = True,
) -> dict[str, dict[str, Path]]:
    detectors = detectors or ["public_frcnn", "yolo11n", "finetuned"]
    sequences = sequences or MOT17_SEQUENCES

    outputs: dict[str, dict[str, Path]] = {}
    for det_name in detectors:
        t0 = time.time()
        outputs[det_name] = {}
        print(f"\n=== Running detector: {det_name} ===")
        if det_name == "public_frcnn":
            for seq in sequences:
                seq_dir = mot17_train_dir / seq
                if not seq_dir.is_dir():
                    raise FileNotFoundError(f"Sequence not found: {seq_dir}")
                outputs[det_name][seq] = run_public_frcnn_sequence(
                    seq_dir, cache_dir, min_conf=0.05, skip_existing=skip_existing
                )
        else:
            from ultralytics import YOLO

            weights = DETECTOR_WEIGHTS.get(det_name, Path(det_name))
            if not weights.exists():
                raise FileNotFoundError(f"YOLO weights not found: {weights}")
            model = YOLO(str(weights))
            for seq in sequences:
                seq_dir = mot17_train_dir / seq
                if not seq_dir.is_dir():
                    raise FileNotFoundError(f"Sequence not found: {seq_dir}")
                outputs[det_name][seq] = run_yolo_sequence(
                    det_name,
                    model,
                    seq_dir,
                    cache_dir,
                    conf=conf,
                    imgsz=imgsz,
                    device=device,
                    batch_size=batch_size,
                    skip_existing=skip_existing,
                )
        print(f"Finished {det_name} in {time.time() - t0:.1f}s")
    return outputs


def main():
    ap = argparse.ArgumentParser(
        description="Run YOLO11n, fine-tuned best.pt, and public MOT17 FRCNN on MOT17 with appearance features."
    )
    ap.add_argument("--mot17-dir", type=Path, default=MOT17_TRAIN_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument(
        "--detectors",
        nargs="+",
        default=["public_frcnn", "yolo11n", "finetuned"],
        choices=["public_frcnn", "yolo11n", "finetuned"],
    )
    ap.add_argument("--sequences", nargs="+", default=MOT17_SEQUENCES)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    run_all_detectors(
        mot17_train_dir=args.mot17_dir,
        cache_dir=args.cache_dir,
        detectors=args.detectors,
        sequences=args.sequences,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        batch_size=args.batch_size,
        skip_existing=not args.overwrite,
    )


if __name__ == "__main__":
    main()
