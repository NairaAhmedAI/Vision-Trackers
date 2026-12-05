# MOT17 Evaluation Results (Person 7)

Comprehensive detection and multi-object tracking evaluation on all 7 MOT17-FRCNN training sequences (`MOT17-02`, `04`, `05`, `09`, `10`, `11`, `13`) with official MOT17 distractor/ignore-region filtering.

## 1. Detection Evaluation (IoU = 0.5, Operating Threshold = 0.5)

| Detector | AP@0.5 (%) | Precision (%) | Recall (%) | F1 (%) | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MOT17 Public FRCNN | 53.43 | 97.06 | 51.92 | 67.65 | 58302 | 1769 | 53995 |
| YOLO11n (Pretrained) | 44.03 | 93.85 | 28.01 | 43.14 | 31456 | 2063 | 80841 |
| YOLO11n (Fine-tuned best.pt) | 69.19 | 92.46 | 61.09 | 73.57 | 68604 | 5597 | 43693 |

### Detection Recall vs. Pedestrian Visibility

| Detector | Vis 0.0-0.2 (%) | Vis 0.2-0.4 (%) | Vis 0.4-0.6 (%) | Vis 0.6-0.8 (%) | Vis 0.8-1.0 (%) |
| --- | --- | --- | --- | --- | --- |
| MOT17 Public FRCNN | 2.08 | 1.81 | 12.44 | 91.28 | 95.73 |
| YOLO11n (Pretrained) | 3.37 | 5.76 | 17.9 | 30.79 | 50.98 |
| YOLO11n (Fine-tuned best.pt) | 17.19 | 48.27 | 60.18 | 76.43 | 83.41 |

## 2. Tracking Evaluation (All Detectors x All Tracker Variants)

| Detector | Tracker | HOTA | DetA | AssA | MOTA | MOTP | IDF1 | IDSW | Frag | MT | PT | ML |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| public_frcnn | person5 | 46.82 | 44.35 | 49.78 | 49.2 | 86.68 | 54.96 | 673 | 985 | 98 | 268 | 180 |
| public_frcnn | fused | 47.02 | 44.38 | 50.15 | 49.35 | 86.64 | 55.19 | 569 | 956 | 101 | 267 | 178 |
| public_frcnn | reid | 46.57 | 44.63 | 48.97 | 49.46 | 86.53 | 54.48 | 631 | 1060 | 105 | 269 | 172 |
| public_frcnn | person6 | 46.91 | 44.63 | 49.66 | 49.55 | 86.54 | 55.0 | 540 | 1040 | 107 | 268 | 171 |
| yolo11n | person5 | 34.24 | 25.0 | 47.24 | 28.19 | 80.34 | 38.96 | 219 | 603 | 66 | 179 | 301 |
| yolo11n | fused | 34.48 | 25.03 | 47.84 | 28.23 | 80.28 | 39.36 | 215 | 602 | 67 | 179 | 300 |
| yolo11n | reid | 34.06 | 25.47 | 45.86 | 28.75 | 80.25 | 37.52 | 178 | 636 | 80 | 175 | 291 |
| yolo11n | person6 | 34.24 | 25.46 | 46.36 | 28.73 | 80.23 | 38.08 | 176 | 624 | 78 | 176 | 292 |
| finetuned | person5 | 53.02 | 51.41 | 55.44 | 55.99 | 82.3 | 61.88 | 556 | 1318 | 148 | 212 | 186 |
| finetuned | fused | 52.05 | 51.38 | 53.43 | 56.03 | 82.25 | 61.05 | 568 | 1315 | 148 | 210 | 188 |
| finetuned | reid | 52.83 | 51.71 | 54.76 | 56.45 | 82.18 | 61.62 | 543 | 1362 | 157 | 211 | 178 |
| finetuned | person6 | 51.54 | 51.53 | 52.27 | 56.24 | 82.19 | 60.06 | 540 | 1352 | 159 | 205 | 182 |

## 3. Per-Sequence Breakdown (`yolo11n` — Person 5 vs Person 6)

| Sequence | Tracker | HOTA | DetA | AssA | MOTA | MOTP | IDF1 | IDSW | Frag | MT | ML |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOT17-02-FRCNN | person5 | 26.58 | 15.68 | 45.11 | 18.11 | 81.92 | 26.1 | 17 | 54 | 6 | 46 |
| MOT17-04-FRCNN | person5 | 34.58 | 20.98 | 57.16 | 22.79 | 82.82 | 37.66 | 7 | 79 | 6 | 55 |
| MOT17-05-FRCNN | person5 | 42.77 | 40.88 | 44.98 | 47.51 | 74.87 | 59.17 | 67 | 116 | 15 | 45 |
| MOT17-09-FRCNN | person5 | 45.29 | 49.99 | 41.19 | 58.82 | 79.76 | 58.99 | 45 | 97 | 9 | 4 |
| MOT17-10-FRCNN | person5 | 28.88 | 27.0 | 31.02 | 31.55 | 76.58 | 36.27 | 40 | 137 | 9 | 33 |
| MOT17-11-FRCNN | person5 | 45.23 | 46.55 | 44.23 | 52.26 | 82.44 | 51.1 | 32 | 42 | 15 | 40 |
| MOT17-13-FRCNN | person5 | 23.74 | 14.43 | 39.4 | 17.61 | 77.36 | 26.08 | 11 | 78 | 6 | 78 |
| MOT17-02-FRCNN | person6 | 26.36 | 15.84 | 43.94 | 18.33 | 81.83 | 25.57 | 10 | 54 | 7 | 46 |
| MOT17-04-FRCNN | person6 | 33.67 | 21.35 | 53.27 | 23.28 | 82.72 | 34.91 | 9 | 79 | 6 | 55 |
| MOT17-05-FRCNN | person6 | 39.12 | 42.53 | 36.16 | 49.49 | 74.78 | 50.39 | 52 | 133 | 24 | 40 |
| MOT17-09-FRCNN | person6 | 46.18 | 50.3 | 42.57 | 59.25 | 79.77 | 62.56 | 42 | 92 | 9 | 4 |
| MOT17-10-FRCNN | person6 | 30.47 | 27.1 | 34.38 | 31.73 | 76.53 | 38.33 | 30 | 136 | 9 | 33 |
| MOT17-11-FRCNN | person6 | 48.49 | 46.83 | 50.46 | 52.13 | 82.28 | 55.16 | 24 | 41 | 15 | 39 |
| MOT17-13-FRCNN | person6 | 24.91 | 15.55 | 40.21 | 19.09 | 77.25 | 26.91 | 9 | 89 | 8 | 75 |

## 4. Generated Evaluation Plots

- `evaluation/plots/01_detector_pr_curves.png`
  ![01_detector_pr_curves](evaluation/plots/01_detector_pr_curves.png)
- `evaluation/plots/02_recall_vs_visibility.png`
  ![02_recall_vs_visibility](evaluation/plots/02_recall_vs_visibility.png)
- `evaluation/plots/03_tracker_ablation.png`
  ![03_tracker_ablation](evaluation/plots/03_tracker_ablation.png)
- `evaluation/plots/04_idsw_frag_comparison.png`
  ![04_idsw_frag_comparison](evaluation/plots/04_idsw_frag_comparison.png)
- `evaluation/plots/05_per_sequence_hota_mota.png`
  ![05_per_sequence_hota_mota](evaluation/plots/05_per_sequence_hota_mota.png)
- `evaluation/plots/06_detector_x_tracker_heatmap.png`
  ![06_detector_x_tracker_heatmap](evaluation/plots/06_detector_x_tracker_heatmap.png)
- `evaluation/plots/07_track_quality_mt_ml.png`
  ![07_track_quality_mt_ml](evaluation/plots/07_track_quality_mt_ml.png)
