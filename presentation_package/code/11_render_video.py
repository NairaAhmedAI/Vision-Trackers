"""
Person 8 - Tracking Visualization & Comparison Video Renderer
=============================================================
Renders:
  1. Single-tracker demo video: `demo_<seq>.mp4`
     (bounding boxes, filled ID badges, smooth trajectory trails, HUD overlay)
  2. Side-by-side comparison video: `compare_<seq>.mp4`
     (Person 5 IoU-only vs. Person 6 Fused + Re-ID with live active/unique ID stats)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.detection.detect_mot import (
    DEFAULT_CACHE_DIR,
    MOT17_TRAIN_DIR,
    get_sequence_images,
    load_detection_cache,
)
from tracker import TRACKER_VARIANTS, build_tracker


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIDEO_DIR = PROJECT_ROOT / "outputs" / "videos"


def _track_color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.RandomState(int(track_id) * 19 + 7)
    return tuple(int(c) for c in rng.randint(60, 245, size=3))


def _draw_tracks_on_frame(
    frame: np.ndarray,
    tracks: np.ndarray,
    trails: dict[int, list[tuple[int, int]]],
    header_left: str,
    header_right: str,
    trail_len: int = 25,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    for row in tracks:
        x1, y1, x2, y2, tid = row
        tid_i = int(tid)
        c = _track_color(tid_i)
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)

        cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), c, 2)

        label = f"ID {tid_i}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        by1 = max(0, iy1 - th - 8)
        by2 = by1 + th + 6
        bx2 = min(w, ix1 + tw + 8)
        cv2.rectangle(canvas, (ix1, by1), (bx2, by2), c, -1)
        cv2.putText(
            canvas, label, (ix1 + 4, by2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2, cv2.LINE_AA,
        )

        cx = int(0.5 * (x1 + x2))
        cy = int(y2)
        trails.setdefault(tid_i, []).append((cx, cy))
        pts = trails[tid_i][-trail_len:]
        for p1, p2 in zip(pts[:-1], pts[1:]):
            cv2.line(canvas, p1, p2, c, 2, cv2.LINE_AA)

    # Semi-transparent HUD banner
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    cv2.putText(
        canvas, header_left, (14, 31),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA,
    )
    (rw, _), _ = cv2.getTextSize(header_right, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    cv2.putText(
        canvas, header_right, (max(14, w - rw - 14), 31),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (110, 245, 180), 2, cv2.LINE_AA,
    )
    return canvas


def render_demo_video(
    seq_name: str = "MOT17-09-FRCNN",
    detector: str = "yolo11n",
    variant: str = "person6",
    mot17_train_dir: Path = MOT17_TRAIN_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Path = DEFAULT_VIDEO_DIR,
    fps: int = 25,
    max_frames: int | None = None,
) -> Path:
    """Render demo_<seq_name>.mp4 using a single tracker variant."""
    seq_dir = mot17_train_dir / seq_name
    img_paths = get_sequence_images(seq_dir)
    if max_frames is not None:
        img_paths = img_paths[:max_frames]

    npz_path = cache_dir / detector / f"{seq_name}.npz"
    dets_by_frame, feats_by_frame = load_detection_cache(npz_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"demo_{seq_name}.mp4"

    first = cv2.imread(str(img_paths[0]))
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
    )

    tr = build_tracker(variant)
    trails: dict[int, list[tuple[int, int]]] = {}
    empty_dets = np.zeros((0, 5), dtype=np.float32)

    for f_idx, img_path in enumerate(
        tqdm(img_paths, desc=f"Demo {seq_name} [{variant}]"), start=1
    ):
        frame = cv2.imread(str(img_path))
        dets = dets_by_frame.get(f_idx, empty_dets)
        feats = feats_by_frame.get(f_idx, None)
        tracks = tr.update(dets, frame=frame, feats=feats)

        vis = _draw_tracks_on_frame(
            frame,
            tracks,
            trails,
            header_left=f"{seq_name} | {detector} + {variant}",
            header_right=f"Frame {f_idx}/{len(img_paths)} | Active: {len(tracks)} | Unique IDs: {len(trails)}",
        )
        writer.write(vis)

    writer.release()
    print(f"Saved demo video: {out_path} ({len(img_paths)} frames, {len(trails)} unique IDs)")
    return out_path


def render_comparison_video(
    seq_name: str = "MOT17-09-FRCNN",
    detector: str = "yolo11n",
    left_variant: str = "person5",
    right_variant: str = "person6",
    mot17_train_dir: Path = MOT17_TRAIN_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Path = DEFAULT_VIDEO_DIR,
    fps: int = 25,
    max_frames: int | None = None,
    panel_width: int = 960,
) -> Path:
    """Render side-by-side compare_<seq_name>.mp4 (left: Person 5, right: Person 6)."""
    seq_dir = mot17_train_dir / seq_name
    img_paths = get_sequence_images(seq_dir)
    if max_frames is not None:
        img_paths = img_paths[:max_frames]

    npz_path = cache_dir / detector / f"{seq_name}.npz"
    dets_by_frame, feats_by_frame = load_detection_cache(npz_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"compare_{seq_name}.mp4"

    first = cv2.imread(str(img_paths[0]))
    orig_h, orig_w = first.shape[:2]
    scale = panel_width / float(orig_w)
    panel_h = int(round(orig_h * scale))
    divider_w = 6
    out_w = panel_width * 2 + divider_w

    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (out_w, panel_h)
    )

    tr_left = build_tracker(left_variant)
    tr_right = build_tracker(right_variant)
    trails_left: dict[int, list[tuple[int, int]]] = {}
    trails_right: dict[int, list[tuple[int, int]]] = {}
    empty_dets = np.zeros((0, 5), dtype=np.float32)

    for f_idx, img_path in enumerate(
        tqdm(img_paths, desc=f"Compare {seq_name} [{left_variant} vs {right_variant}]"), start=1
    ):
        frame = cv2.imread(str(img_path))
        dets = dets_by_frame.get(f_idx, empty_dets)
        feats = feats_by_frame.get(f_idx, None)

        t_left = tr_left.update(dets, frame=frame, feats=feats)
        t_right = tr_right.update(dets, frame=frame, feats=feats)

        vis_left = _draw_tracks_on_frame(
            frame,
            t_left,
            trails_left,
            header_left=f"LEFT: {left_variant} (Baseline IoU)",
            header_right=f"F{f_idx} | Active: {len(t_left)} | IDs: {len(trails_left)}",
        )
        vis_right = _draw_tracks_on_frame(
            frame,
            t_right,
            trails_right,
            header_left=f"RIGHT: {right_variant} (Fused + Re-ID)",
            header_right=f"F{f_idx} | Active: {len(t_right)} | IDs: {len(trails_right)}",
        )

        p_left = cv2.resize(vis_left, (panel_width, panel_h), interpolation=cv2.INTER_AREA)
        p_right = cv2.resize(vis_right, (panel_width, panel_h), interpolation=cv2.INTER_AREA)
        divider = np.full((panel_h, divider_w, 3), 240, dtype=np.uint8)
        combined = np.hstack([p_left, divider, p_right])
        writer.write(combined)

    writer.release()
    print(
        f"Saved comparison video: {out_path} "
        f"({left_variant} IDs={len(trails_left)} vs {right_variant} IDs={len(trails_right)})"
    )
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Render Vision-Trackers demo and comparison videos.")
    ap.add_argument("--seq", default="MOT17-09-FRCNN")
    ap.add_argument("--detector", default="yolo11n", choices=["public_frcnn", "yolo11n", "finetuned"])
    ap.add_argument("--variant", default="person6", choices=list(TRACKER_VARIANTS))
    ap.add_argument("--mot17-dir", type=Path, default=MOT17_TRAIN_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--mode", default="both", choices=["demo", "compare", "both"])
    args = ap.parse_args()

    if args.mode in ("demo", "both"):
        render_demo_video(
            seq_name=args.seq,
            detector=args.detector,
            variant=args.variant,
            mot17_train_dir=args.mot17_dir,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            fps=args.fps,
            max_frames=args.max_frames,
        )
    if args.mode in ("compare", "both"):
        render_comparison_video(
            seq_name=args.seq,
            detector=args.detector,
            left_variant="person5",
            right_variant="person6",
            mot17_train_dir=args.mot17_dir,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            fps=args.fps,
            max_frames=args.max_frames,
        )


if __name__ == "__main__":
    main()
