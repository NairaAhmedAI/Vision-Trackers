"""
Person 8 - End-to-End Vision-Trackers Pipeline
==============================================
Runs the complete multi-object tracking workflow in a single command:
  1. Unit & synthetic tracker verification (test_synthetic.py + test_association.py)
  2. MOT17 detection + HSV appearance feature extraction (src/detection/detect_mot.py)
  3. Full detection & tracking evaluation, 7 plots, CSVs, and outputs/RESULTS.md (src/evaluation/plots.py)
  4. Demo & side-by-side comparison video rendering (src/visualization/render.py)

Usage:
  python pipeline.py
  python pipeline.py --detectors yolo11n finetuned public_frcnn --demo-seq MOT17-09-FRCNN
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from src.detection.detect_mot import (
    DEFAULT_CACHE_DIR,
    MOT17_SEQUENCES,
    MOT17_TRAIN_DIR,
    run_all_detectors,
)
from src.evaluation.plots import EVAL_OUT_DIR, RESULTS_MD_PATH, run_full_evaluation
from src.visualization.render import (
    DEFAULT_VIDEO_DIR,
    render_comparison_video,
    render_demo_video,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def run_tests() -> None:
    print("\n" + "=" * 60)
    print("STEP 1/4: Running Synthetic & Association Tests")
    print("=" * 60)
    for script in ("test_synthetic.py", "test_association.py"):
        print(f"\n>>> python {script}")
        subprocess.run([sys.executable, str(PROJECT_ROOT / script)], check=True)


def main():
    ap = argparse.ArgumentParser(
        description="End-to-end Vision-Trackers MOT17 pipeline (Persons 6, 7, and 8)."
    )
    ap.add_argument("--mot17-dir", type=Path, default=MOT17_TRAIN_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--eval-dir", type=Path, default=EVAL_OUT_DIR)
    ap.add_argument("--results-md", type=Path, default=RESULTS_MD_PATH)
    ap.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    ap.add_argument(
        "--detectors",
        nargs="+",
        default=["public_frcnn", "yolo11n", "finetuned"],
        choices=["public_frcnn", "yolo11n", "finetuned"],
    )
    ap.add_argument("--sequences", nargs="+", default=MOT17_SEQUENCES)
    ap.add_argument("--primary-detector", default="yolo11n")
    ap.add_argument("--demo-seq", default="MOT17-09-FRCNN")
    ap.add_argument("--demo-detector", default="yolo11n")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--max-video-frames", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-detect", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()

    t_start = time.time()

    if not args.skip_tests:
        run_tests()

    if not args.skip_detect:
        print("\n" + "=" * 60)
        print("STEP 2/4: MOT17 Detection & Appearance Feature Extraction")
        print("=" * 60)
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

    if not args.skip_eval:
        print("\n" + "=" * 60)
        print("STEP 3/4: MOT17 Detection & Tracking Evaluation + 7 Plots")
        print("=" * 60)
        run_full_evaluation(
            mot17_train_dir=args.mot17_dir,
            cache_dir=args.cache_dir,
            eval_out_dir=args.eval_dir,
            results_md_path=args.results_md,
            detectors=args.detectors,
            sequences=args.sequences,
            primary_detector=args.primary_detector,
        )

    if not args.skip_video:
        print("\n" + "=" * 60)
        print("STEP 4/4: Rendering Demo & Side-by-Side Comparison Videos")
        print("=" * 60)
        render_demo_video(
            seq_name=args.demo_seq,
            detector=args.demo_detector,
            variant="person6",
            mot17_train_dir=args.mot17_dir,
            cache_dir=args.cache_dir,
            out_dir=args.video_dir,
            fps=args.fps,
            max_frames=args.max_video_frames,
        )
        render_comparison_video(
            seq_name=args.demo_seq,
            detector=args.demo_detector,
            left_variant="person5",
            right_variant="person6",
            mot17_train_dir=args.mot17_dir,
            cache_dir=args.cache_dir,
            out_dir=args.video_dir,
            fps=args.fps,
            max_frames=args.max_video_frames,
        )

    elapsed = time.time() - t_start
    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETED SUCCESSFULLY in {elapsed:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
