# Vision-Trackers — Multi-Object Pedestrian Detection & Tracking on MOT17

End-to-end pedestrian detection, appearance-aware data association, multi-object tracking, benchmarking, and visualization pipeline on the **MOT17** benchmark (7 FRCNN sequences, 5,316 frames, 112,297 pedestrian annotations).

## Architecture Overview

| Stage | Module | Description |
| --- | --- | --- |
| **1. Preprocessing** | `src/preprocessing/mot17_preprocessing.py` | MOT17 download, integrity checks, pedestrian filtering (`class == 1`, `conf == 1`), YOLO label conversion |
| **2. Detection & Training** | `src/detection/yolo_detection.py`, `src/training/train_yolo.py`, `src/training/compare_models.py` | Pretrained `yolo11n.pt` inference & MOT17 fine-tuning (`outputs/training/best.pt`) |
| **3. Core Tracking (Person 5)** | `tracker.py` (`PersonTracker`) | Constant-velocity Kalman filter, two-stage ByteTrack-style IoU matching, tentative/confirmed/lost lifecycle |
| **4. Data Association & Re-ID (Person 6)** | `src/tracking/association.py`, `tracker.py` (`AssociationTracker`, `build_tracker`) | 112-D HSV upper/lower-body appearance descriptor, `associate_fused` (score-weighted IoU + cosine appearance distance), `associate_reid` (time-growing distance gate + size ratio + `reid_app_thr=0.25`) |
| **5. Evaluation & Metrics (Person 7)** | `src/detection/detect_mot.py`, `src/evaluation/metrics.py`, `src/evaluation/plots.py` | MOT17 distractor-filtered detection metrics (`AP@0.5`, Precision, Recall, F1, Recall vs Visibility) and tracking metrics (`HOTA`, `DetA`, `AssA`, `MOTA`, `MOTP`, `IDF1`, `IDSW`, `Frag`, `MT/PT/ML`), 7 plots, `outputs/RESULTS.md` |
| **6. Integration & Visualization (Person 8)** | `src/visualization/render.py`, `pipeline.py`, `REPORT.md` | Single-command pipeline, demo video (`demo_MOT17-09-FRCNN.mp4`), side-by-side Person 5 vs Person 6 comparison video (`compare_MOT17-09-FRCNN.mp4`), final report |

## Tracker Variants (`build_tracker`)

| Variant | Stage 1 Matching | Stage 2 Low-Score | Stage 3 Lost-Track Re-ID |
| --- | --- | --- | --- |
| `person5` | IoU + Hungarian | IoU (`iou_thr_low=0.5`) | — |
| `fused` | `associate_fused` (Score-Weighted IoU + HSV Cosine) | IoU (`iou_thr_low=0.5`) | — |
| `reid` | IoU + Hungarian | IoU (`iou_thr_low=0.5`) | `associate_reid` (`reid_app_thr=0.25`) |
| `person6` | `associate_fused` (Score-Weighted IoU + HSV Cosine) | IoU (`iou_thr_low=0.5`) | `associate_reid` (`reid_app_thr=0.25`) |

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Verify Tracking & Association Tests (No Dataset Needed)
```bash
python test_synthetic.py
python test_association.py
```

### 3. Download MOT17 (if not already present in `data/raw/MOT17`)
```bash
python src/preprocessing/mot17_preprocessing.py
```

### 4. Run the Full End-to-End Pipeline (Single Command)
```bash
python pipeline.py
```
This runs:
1. Synthetic & association verification tests (`test_synthetic.py`, `test_association.py`)
2. MOT17 detection + HSV appearance feature caching for `public_frcnn`, `yolo11n`, and `finetuned` (`outputs/training/best.pt`)
3. Full MOT17 detection & tracking evaluation across all 3 detectors × 4 tracker variants × 7 sequences, generating 7 charts in `outputs/evaluation/plots/`, CSV tables in `outputs/evaluation/`, and `outputs/RESULTS.md`
4. Demo and side-by-side comparison videos in `outputs/videos/` (`demo_MOT17-09-FRCNN.mp4` and `compare_MOT17-09-FRCNN.mp4`)

### 5. Run Standalone Tracking on Any Sequence
```bash
python run_tracking.py \
  --seq data/raw/MOT17/train/MOT17-09-FRCNN \
  --det data/raw/MOT17/train/MOT17-09-FRCNN/det/det.txt \
  --tracker person6 \
  --out out/
```

## Key Outputs & Reports
- **[`REPORT.md`](REPORT.md)** — Full technical report, ablation analysis, findings, and limitations.
- **[`outputs/RESULTS.md`](outputs/RESULTS.md)** — Complete MOT17 detection & tracking tables and embedded plots.
- **`outputs/evaluation/plots/`** — 7 evaluation figures (`01_detector_pr_curves.png` through `07_track_quality_mt_ml.png`).
- **`outputs/videos/`** — Rendered demo and comparison MP4 videos (ignored by git).
