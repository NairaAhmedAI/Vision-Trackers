"""
Person 7 - Evaluation Runner, Charts (7 Plots), and outputs/RESULTS.md Generator
================================================================================
Evaluates:
  - Detection quality (AP@0.5, Precision, Recall, F1, Recall vs Visibility) for
    `yolo11n`, `finetuned` (outputs/training/best.pt), and `public_frcnn`.
  - Tracking quality (HOTA, DetA, AssA, MOTA, MOTP, IDF1, IDSW, Frag, MT/ML)
    across all 3 detectors x 4 tracker variants (`person5`, `fused`, `reid`, `person6`)
    on the 7 MOT17-FRCNN sequences with MOT17 distractor filtering.

Generates:
  - 7 publication-ready charts in `outputs/evaluation/plots/`
  - CSV tables in `outputs/evaluation/`
  - Summary report `outputs/RESULTS.md`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.detection.detect_mot import (
    DEFAULT_CACHE_DIR,
    MOT17_SEQUENCES,
    MOT17_TRAIN_DIR,
    load_detection_cache,
)
from src.evaluation.metrics import (
    VISIBILITY_BINS,
    aggregate_tracking_results,
    evaluate_detections,
    evaluate_tracking,
    load_mot17_gt,
    run_tracker_on_cached_sequence,
)
from tracker import TRACKER_VARIANTS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_OUT_DIR = PROJECT_ROOT / "outputs" / "evaluation"
PLOTS_DIR = EVAL_OUT_DIR / "plots"
RESULTS_MD_PATH = PROJECT_ROOT / "outputs" / "RESULTS.md"

DETECTOR_LABELS = {
    "yolo11n": "YOLO11n (Pretrained)",
    "finetuned": "YOLO11n (Fine-tuned best.pt)",
    "public_frcnn": "MOT17 Public FRCNN",
}

TRACKER_LABELS = {
    "person5": "Person 5 (IoU)",
    "fused": "Fused (IoU+App)",
    "reid": "IoU + Re-ID",
    "person6": "Person 6 (Full)",
}

PALETTE = ["#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED"]


def _setup_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


# ------------------------------------------------------------------ 7 Plots
def plot_01_pr_curves(det_results: dict[str, dict], out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for idx, (det_name, res) in enumerate(det_results.items()):
        label = f"{DETECTOR_LABELS.get(det_name, det_name)} (AP@0.5 = {res['AP50']:.2f}%)"
        ax.plot(
            res["pr_recalls"] * 100.0,
            res["pr_precisions"] * 100.0,
            linewidth=2.3,
            color=PALETTE[idx % len(PALETTE)],
            label=label,
        )
    ax.set_xlabel("Recall (%)")
    ax.set_ylabel("Precision (%)")
    ax.set_title("MOT17 Pedestrian Detection: Precision-Recall Curves (IoU = 0.5)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.legend(loc="lower left", frameon=True, facecolor="white")
    fig.tight_layout()
    path = out_dir / "01_detector_pr_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_02_recall_vs_visibility(det_results: dict[str, dict], out_dir: Path) -> Path:
    bin_labels = [lbl for _, _, lbl in VISIBILITY_BINS]
    x = np.arange(len(bin_labels))
    n = len(det_results)
    width = 0.78 / max(n, 1)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    for idx, (det_name, res) in enumerate(det_results.items()):
        vals = [res["recall_by_visibility"].get(lbl, 0.0) for lbl in bin_labels]
        offset = (idx - (n - 1) / 2.0) * width
        bars = ax.bar(
            x + offset, vals, width=width * 0.92,
            color=PALETTE[idx % len(PALETTE)],
            label=DETECTOR_LABELS.get(det_name, det_name),
        )
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels)
    ax.set_xlabel("Ground-Truth Pedestrian Visibility Ratio")
    ax.set_ylabel("Detection Recall (%) at conf >= 0.5")
    ax.set_title("Detection Recall vs. Pedestrian Visibility (Occlusion Analysis)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    path = out_dir / "02_recall_vs_visibility.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_03_tracker_ablation(
    trk_df: pd.DataFrame, primary_detector: str, out_dir: Path
) -> Path:
    sub = trk_df[trk_df["Detector"] == primary_detector].copy()
    metrics = ["HOTA", "DetA", "AssA", "MOTA", "IDF1"]
    x = np.arange(len(metrics))
    variants = [v for v in TRACKER_VARIANTS if v in sub["Tracker"].values]
    width = 0.78 / max(len(variants), 1)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for idx, v in enumerate(variants):
        row = sub[sub["Tracker"] == v].iloc[0]
        vals = [float(row[m]) for m in metrics]
        offset = (idx - (len(variants) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset, vals, width=width * 0.92,
            color=PALETTE[idx % len(PALETTE)],
            label=TRACKER_LABELS.get(v, v),
        )
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        f"Tracker Ablation on MOT17 ({DETECTOR_LABELS.get(primary_detector, primary_detector)})"
    )
    ax.set_ylim(0, max(100, sub[metrics].max().max() + 12))
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    fig.tight_layout()
    path = out_dir / "03_tracker_ablation.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_04_idsw_frag(
    trk_df: pd.DataFrame, primary_detector: str, out_dir: Path
) -> Path:
    sub = trk_df[trk_df["Detector"] == primary_detector].copy()
    variants = [v for v in TRACKER_VARIANTS if v in sub["Tracker"].values]
    labels = [TRACKER_LABELS.get(v, v) for v in variants]
    idsw_vals = [int(sub[sub["Tracker"] == v].iloc[0]["IDSW"]) for v in variants]
    frag_vals = [int(sub[sub["Tracker"] == v].iloc[0]["Frag"]) for v in variants]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    b1 = ax1.bar(labels, idsw_vals, color=PALETTE[: len(variants)], width=0.55)
    ax1.set_title("Identity Switches (IDSW) - Lower is Better")
    ax1.set_ylabel("Count")
    ax1.tick_params(axis="x", rotation=15)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + max(idsw_vals) * 0.02,
                 f"{int(b.get_height())}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    b2 = ax2.bar(labels, frag_vals, color=PALETTE[: len(variants)], width=0.55)
    ax2.set_title("Track Fragmentations (Frag) - Lower is Better")
    ax2.set_ylabel("Count")
    ax2.tick_params(axis="x", rotation=15)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + max(frag_vals) * 0.02,
                 f"{int(b.get_height())}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle(
        f"Identity Continuity Across Tracker Variants ({DETECTOR_LABELS.get(primary_detector, primary_detector)})",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    path = out_dir / "04_idsw_frag_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_05_per_sequence(
    per_seq_df: pd.DataFrame, primary_detector: str, out_dir: Path
) -> Path:
    sub = per_seq_df[
        (per_seq_df["Detector"] == primary_detector)
        & (per_seq_df["Tracker"].isin(["person5", "person6"]))
    ].copy()
    seqs = [s for s in MOT17_SEQUENCES if s in sub["Sequence"].values]
    short_seqs = [s.replace("-FRCNN", "") for s in seqs]
    x = np.arange(len(seqs))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, metric in [(ax1, "HOTA"), (ax2, "MOTA")]:
        p5 = [float(sub[(sub["Sequence"] == s) & (sub["Tracker"] == "person5")].iloc[0][metric]) for s in seqs]
        p6 = [float(sub[(sub["Sequence"] == s) & (sub["Tracker"] == "person6")].iloc[0][metric]) for s in seqs]
        ax.bar(x - w / 2, p5, width=w, color=PALETTE[0], label="Person 5 (IoU)")
        ax.bar(x + w / 2, p6, width=w, color=PALETTE[2], label="Person 6 (Full)")
        ax.set_xticks(x)
        ax.set_xticklabels(short_seqs, rotation=20)
        ax.set_ylabel(f"{metric} (%)")
        ax.set_title(f"Per-Sequence {metric}: Person 5 vs Person 6")
        ax.legend(frameon=True, facecolor="white")

    fig.suptitle(
        f"Per-Sequence Performance ({DETECTOR_LABELS.get(primary_detector, primary_detector)})",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    path = out_dir / "05_per_sequence_hota_mota.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_06_detector_tracker_heatmap(trk_df: pd.DataFrame, out_dir: Path) -> Path:
    detectors = list(trk_df["Detector"].unique())
    variants = [v for v in TRACKER_VARIANTS if v in trk_df["Tracker"].values]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, metric, cmap in [(ax1, "HOTA", "YlGnBu"), (ax2, "IDF1", "YlOrRd")]:
        mat = np.zeros((len(detectors), len(variants)), dtype=float)
        for i, d in enumerate(detectors):
            for j, v in enumerate(variants):
                m = trk_df[(trk_df["Detector"] == d) & (trk_df["Tracker"] == v)]
                mat[i, j] = float(m.iloc[0][metric]) if not m.empty else np.nan

        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(np.arange(len(variants)))
        ax.set_xticklabels([TRACKER_LABELS.get(v, v) for v in variants], rotation=18)
        ax.set_yticks(np.arange(len(detectors)))
        ax.set_yticklabels([DETECTOR_LABELS.get(d, d) for d in detectors])
        ax.set_title(f"{metric} (%) - Detector x Tracker")
        for i in range(len(detectors)):
            for j in range(len(variants)):
                val = mat[i, j]
                txt_color = "white" if val > np.nanmean(mat) else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        color=txt_color, fontweight="bold", fontsize=9.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    path = out_dir / "06_detector_x_tracker_heatmap.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_07_track_quality(
    trk_df: pd.DataFrame, primary_detector: str, out_dir: Path
) -> Path:
    sub = trk_df[trk_df["Detector"] == primary_detector].copy()
    variants = [v for v in TRACKER_VARIANTS if v in sub["Tracker"].values]
    labels = [TRACKER_LABELS.get(v, v) for v in variants]

    mt = np.array([int(sub[sub["Tracker"] == v].iloc[0]["MT"]) for v in variants])
    pt = np.array([int(sub[sub["Tracker"] == v].iloc[0]["PT"]) for v in variants])
    ml = np.array([int(sub[sub["Tracker"] == v].iloc[0]["ML"]) for v in variants])

    x = np.arange(len(variants))
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.bar(x, mt, width=0.52, color="#10B981", label="Mostly Tracked (>=80%)")
    ax.bar(x, pt, bottom=mt, width=0.52, color="#F59E0B", label="Partially Tracked (20-80%)")
    ax.bar(x, ml, bottom=mt + pt, width=0.52, color="#EF4444", label="Mostly Lost (<20%)")

    for i in range(len(variants)):
        ax.text(i, mt[i] / 2, str(mt[i]), ha="center", va="center", color="white", fontweight="bold")
        ax.text(i, mt[i] + pt[i] / 2, str(pt[i]), ha="center", va="center", color="white", fontweight="bold")
        ax.text(i, mt[i] + pt[i] + ml[i] / 2, str(ml[i]), ha="center", va="center", color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of Ground-Truth Pedestrian Tracks")
    ax.set_title(
        f"Track Completeness (MT / PT / ML) ({DETECTOR_LABELS.get(primary_detector, primary_detector)})"
    )
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    fig.tight_layout()
    path = out_dir / "07_track_quality_mt_ml.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in df.columns]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


# ------------------------------------------------------------------ RESULTS.md
def write_results_markdown(
    det_df: pd.DataFrame,
    vis_df: pd.DataFrame,
    trk_df: pd.DataFrame,
    per_seq_df: pd.DataFrame,
    primary_detector: str,
    plot_paths: list[Path],
    out_path: Path,
) -> None:
    lines = [
        "# MOT17 Evaluation Results (Person 7)",
        "",
        "Comprehensive detection and multi-object tracking evaluation on all 7 MOT17-FRCNN training sequences "
        "(`MOT17-02`, `04`, `05`, `09`, `10`, `11`, `13`) with official MOT17 distractor/ignore-region filtering.",
        "",
        "## 1. Detection Evaluation (IoU = 0.5, Operating Threshold = 0.5)",
        "",
        _df_to_markdown(det_df),
        "",
        "### Detection Recall vs. Pedestrian Visibility",
        "",
        _df_to_markdown(vis_df),
        "",
        "## 2. Tracking Evaluation (All Detectors x All Tracker Variants)",
        "",
        _df_to_markdown(trk_df[[
            "Detector", "Tracker", "HOTA", "DetA", "AssA",
            "MOTA", "MOTP", "IDF1", "IDSW", "Frag", "MT", "PT", "ML",
        ]]),
        "",
        f"## 3. Per-Sequence Breakdown (`{primary_detector}` — Person 5 vs Person 6)",
        "",
        _df_to_markdown(per_seq_df[
            (per_seq_df["Detector"] == primary_detector)
            & (per_seq_df["Tracker"].isin(["person5", "person6"]))
        ][[
            "Sequence", "Tracker", "HOTA", "DetA", "AssA",
            "MOTA", "MOTP", "IDF1", "IDSW", "Frag", "MT", "ML",
        ]]),
        "",
        "## 4. Generated Evaluation Plots",
        "",
    ]
    for p in plot_paths:
        rel = p.relative_to(out_path.parent)
        lines.append(f"- `{rel}`")
        lines.append(f"  ![{p.stem}]({rel})")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ Main Runner
def run_full_evaluation(
    mot17_train_dir: Path = MOT17_TRAIN_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    eval_out_dir: Path = EVAL_OUT_DIR,
    results_md_path: Path = RESULTS_MD_PATH,
    detectors: list[str] | None = None,
    sequences: list[str] | None = None,
    variants: tuple[str, ...] = TRACKER_VARIANTS,
    primary_detector: str = "yolo11n",
) -> dict:
    _setup_style()
    detectors = detectors or ["public_frcnn", "yolo11n", "finetuned"]
    sequences = sequences or MOT17_SEQUENCES

    eval_out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = eval_out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load MOT17 Ground Truth for all sequences
    print("Loading MOT17 ground truth...")
    gt_by_seq = {}
    seq_lengths = {}
    for seq in sequences:
        gt_path = mot17_train_dir / seq / "gt" / "gt.txt"
        gt_by_seq[seq] = load_mot17_gt(gt_path)
        seq_lengths[seq] = max(gt_by_seq[seq].keys())

    # 2. Load cached detections + evaluate detection metrics
    det_results = {}
    det_rows = []
    vis_rows = []
    cached_data: dict[str, dict[str, tuple]] = {}

    for det_name in detectors:
        cached_data[det_name] = {}
        dets_by_seq = {}
        for seq in sequences:
            npz_path = cache_dir / det_name / f"{seq}.npz"
            if not npz_path.exists():
                raise FileNotFoundError(
                    f"Missing detection cache {npz_path}. Run src/detection/detect_mot.py first."
                )
            d_map, f_map = load_detection_cache(npz_path)
            cached_data[det_name][seq] = (d_map, f_map)
            dets_by_seq[seq] = d_map

        print(f"Evaluating detections: {det_name}...")
        res = evaluate_detections(gt_by_seq, dets_by_seq, iou_thr=0.5, op_conf=0.5)
        det_results[det_name] = res
        det_rows.append({
            "Detector": DETECTOR_LABELS.get(det_name, det_name),
            "AP@0.5 (%)": res["AP50"],
            "Precision (%)": res["Precision"],
            "Recall (%)": res["Recall"],
            "F1 (%)": res["F1"],
            "TP": res["TP"],
            "FP": res["FP"],
            "FN": res["FN"],
        })
        vrow = {"Detector": DETECTOR_LABELS.get(det_name, det_name)}
        vrow.update({f"Vis {k} (%)": v for k, v in res["recall_by_visibility"].items()})
        vis_rows.append(vrow)

    det_df = pd.DataFrame(det_rows)
    vis_df = pd.DataFrame(vis_rows)

    # 3. Evaluate all detectors x all tracker variants across all sequences
    trk_rows = []
    per_seq_rows = []

    for det_name in detectors:
        for variant in variants:
            print(f"Evaluating tracker: {det_name} + {variant}...")
            seq_evals = []
            for seq in sequences:
                d_map, f_map = cached_data[det_name][seq]
                trk_frames = run_tracker_on_cached_sequence(
                    variant, d_map, f_map, num_frames=seq_lengths[seq]
                )
                s_res = evaluate_tracking(gt_by_seq[seq], trk_frames, iou_thr=0.5)
                seq_evals.append(s_res)
                row_clean = {k: v for k, v in s_res.items() if k != "_accum"}
                row_clean["Detector"] = det_name
                row_clean["Tracker"] = variant
                row_clean["Sequence"] = seq
                per_seq_rows.append(row_clean)

            agg = aggregate_tracking_results(seq_evals)
            agg["Detector"] = det_name
            agg["Tracker"] = variant
            trk_rows.append(agg)

    trk_df = pd.DataFrame(trk_rows)
    per_seq_df = pd.DataFrame(per_seq_rows)

    # Save CSV tables
    det_df.to_csv(eval_out_dir / "detection_metrics.csv", index=False)
    vis_df.to_csv(eval_out_dir / "visibility_recall.csv", index=False)
    trk_df.to_csv(eval_out_dir / "tracking_metrics.csv", index=False)
    per_seq_df.to_csv(eval_out_dir / "per_sequence_metrics.csv", index=False)

    if primary_detector not in detectors:
        primary_detector = detectors[0]

    # 4. Generate all 7 plots
    print("Generating 7 evaluation plots...")
    plot_paths = [
        plot_01_pr_curves(det_results, plots_dir),
        plot_02_recall_vs_visibility(det_results, plots_dir),
        plot_03_tracker_ablation(trk_df, primary_detector, plots_dir),
        plot_04_idsw_frag(trk_df, primary_detector, plots_dir),
        plot_05_per_sequence(per_seq_df, primary_detector, plots_dir),
        plot_06_detector_tracker_heatmap(trk_df, plots_dir),
        plot_07_track_quality(trk_df, primary_detector, plots_dir),
    ]

    # 5. Write outputs/RESULTS.md
    write_results_markdown(
        det_df, vis_df, trk_df, per_seq_df, primary_detector, plot_paths, results_md_path
    )
    print(f"Saved evaluation results to {results_md_path} and {len(plot_paths)} plots in {plots_dir}")

    return {
        "det_df": det_df,
        "vis_df": vis_df,
        "trk_df": trk_df,
        "per_seq_df": per_seq_df,
        "plot_paths": plot_paths,
    }


def main():
    ap = argparse.ArgumentParser(description="Run MOT17 evaluation and generate 7 charts + outputs/RESULTS.md")
    ap.add_argument("--mot17-dir", type=Path, default=MOT17_TRAIN_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=EVAL_OUT_DIR)
    ap.add_argument("--results-md", type=Path, default=RESULTS_MD_PATH)
    ap.add_argument("--detectors", nargs="+", default=["public_frcnn", "yolo11n", "finetuned"])
    ap.add_argument("--sequences", nargs="+", default=MOT17_SEQUENCES)
    ap.add_argument("--primary-detector", default="yolo11n")
    args = ap.parse_args()

    run_full_evaluation(
        mot17_train_dir=args.mot17_dir,
        cache_dir=args.cache_dir,
        eval_out_dir=args.out_dir,
        results_md_path=args.results_md,
        detectors=args.detectors,
        sequences=args.sequences,
        primary_detector=args.primary_detector,
    )


if __name__ == "__main__":
    main()
