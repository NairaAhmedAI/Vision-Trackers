"""
Person 7 - MOT17 Detection & Tracking Evaluation Metrics
========================================================
Implements standard MOTChallenge / TrackEval metrics in pure NumPy + SciPy:
  - MOT17 distractor & ignore-region filtering (classes {2, 7, 8, 12} or conf == 0)
  - Detection metrics: AP@0.5, Precision, Recall, F1, Recall vs Visibility bins
  - Tracking metrics: HOTA, DetA, AssA (19 alpha thresholds 0.05..0.95),
    MOTA, MOTP, IDF1 (IDP, IDR), IDSW, Frag, MT, PT, ML
  - Exact global aggregation across multiple MOT17 sequences
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.tracking.association import iou_matrix
from tracker import build_tracker


# MOT17 classes:
#   1: Pedestrian (evaluated)
#   2: Person on vehicle, 7: Static person, 8: Distractor, 12: Reflection (ignored/filtered)
MOT17_DISTRACTOR_CLASSES = {2, 7, 8, 12}

VISIBILITY_BINS = [
    (0.0, 0.2, "0.0-0.2"),
    (0.2, 0.4, "0.2-0.4"),
    (0.4, 0.6, "0.4-0.6"),
    (0.6, 0.8, "0.6-0.8"),
    (0.8, 1.01, "0.8-1.0"),
]

HOTA_ALPHAS = np.linspace(0.05, 0.95, 19)


# ------------------------------------------------------------------ GT Loading
def load_mot17_gt(gt_path: Path) -> dict[int, dict[str, np.ndarray]]:
    """
    Parse MOT17 gt/gt.txt into per-frame dictionaries:
      frame -> {
          'boxes'   : (G, 4) float64 [x1, y1, x2, y2] for valid pedestrians (conf==1, class==1)
          'ids'     : (G,)   int64 GT track IDs
          'vis'     : (G,)   float64 visibility ratios in [0, 1]
          'ignore'  : (I, 4) float64 [x1, y1, x2, y2] for distractor / ignore regions
      }
    """
    data = np.loadtxt(str(gt_path), delimiter=",")
    if data.size == 0:
        return {}
    if data.ndim == 1:
        data = data.reshape(1, -1)

    frames_valid: dict[int, list] = defaultdict(list)
    frames_ignore: dict[int, list] = defaultdict(list)
    all_frames: set[int] = set()

    for row in data:
        f = int(row[0])
        tid = int(row[1])
        x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
        conf = int(round(row[6]))
        cls = int(round(row[7]))
        vis = float(row[8]) if len(row) > 8 else 1.0
        box = [x, y, x + w, y + h]
        all_frames.add(f)

        if conf == 1 and cls == 1:
            frames_valid[f].append((box, tid, vis))
        elif conf == 0 or cls in MOT17_DISTRACTOR_CLASSES:
            frames_ignore[f].append(box)

    out: dict[int, dict[str, np.ndarray]] = {}
    for f in sorted(all_frames):
        v = frames_valid.get(f, [])
        ig = frames_ignore.get(f, [])
        out[f] = {
            "boxes": np.array([item[0] for item in v], dtype=np.float64).reshape(-1, 4),
            "ids": np.array([item[1] for item in v], dtype=np.int64),
            "vis": np.array([item[2] for item in v], dtype=np.float64),
            "ignore": np.array(ig, dtype=np.float64).reshape(-1, 4),
        }
    return out


def _filter_distractors(
    unmatched_pred_boxes: np.ndarray,
    ignore_boxes: np.ndarray,
    iou_thr: float = 0.5,
) -> np.ndarray:
    """
    Return boolean mask of length len(unmatched_pred_boxes):
    True  => keep as genuine False Positive
    False => filtered out because it overlaps a MOT17 distractor/ignore region
    """
    n = len(unmatched_pred_boxes)
    if n == 0 or len(ignore_boxes) == 0:
        return np.ones(n, dtype=bool)
    iou = iou_matrix(unmatched_pred_boxes, ignore_boxes)
    # Also check intersection over prediction area (standard MOT17 ignore overlap rule)
    a = unmatched_pred_boxes[:, None, :]
    b = ignore_boxes[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
    pred_area = np.maximum((a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]), 1e-9)
    iop = inter / pred_area
    is_distractor = (iou.max(axis=1) >= iou_thr) | (iop.max(axis=1) >= iou_thr)
    return ~is_distractor


def _match_frame_hungarian(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_thr: float = 0.5,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Optimal 1-to-1 frame matching via Hungarian algorithm on IoU >= iou_thr."""
    ng, np_ = len(gt_boxes), len(pred_boxes)
    if ng == 0 or np_ == 0:
        return [], list(range(ng)), list(range(np_))
    iou = iou_matrix(gt_boxes, pred_boxes)
    LARGE = 1e6
    cost = np.where(iou >= iou_thr, 1.0 - iou, LARGE)
    rows, cols = linear_sum_assignment(cost)
    matches = []
    ug = set(range(ng))
    up = set(range(np_))
    for i, j in zip(rows, cols):
        if iou[i, j] >= iou_thr:
            matches.append((int(i), int(j), float(iou[i, j])))
            ug.discard(int(i))
            up.discard(int(j))
    return matches, sorted(ug), sorted(up)


# ------------------------------------------------------------------ Detection Metrics
def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """All-point interpolated Average Precision (VOC 2010+ / COCO style)."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(
    gt_by_seq: dict[str, dict[int, dict[str, np.ndarray]]],
    dets_by_seq: dict[str, dict[int, np.ndarray]],
    iou_thr: float = 0.5,
    op_conf: float = 0.5,
) -> dict:
    """
    Evaluate detections across one or more MOT17 sequences with distractor filtering.

    Returns dict with:
      - AP50, Precision, Recall, F1 (percentages 0..100)
      - TP, FP, FN, Total_GT
      - recall_by_visibility: {bin_label: recall_pct}
      - pr_recalls, pr_precisions (downsampled arrays for plotting)
    """
    all_scores: list[float] = []
    all_tp: list[int] = []
    total_gt = 0

    # Operating-point counters (score >= op_conf)
    op_tp = 0
    op_fp = 0
    op_fn = 0
    vis_gt_counts = {label: 0 for _, _, label in VISIBILITY_BINS}
    vis_tp_counts = {label: 0 for _, _, label in VISIBILITY_BINS}

    for seq_name, gt_frames in gt_by_seq.items():
        det_frames = dets_by_seq.get(seq_name, {})
        all_fids = sorted(set(gt_frames.keys()) | set(det_frames.keys()))

        for f in all_fids:
            g = gt_frames.get(f)
            gt_boxes = g["boxes"] if g is not None else np.zeros((0, 4))
            gt_vis = g["vis"] if g is not None else np.zeros((0,))
            ig_boxes = g["ignore"] if g is not None else np.zeros((0, 4))
            dets = det_frames.get(f, np.zeros((0, 5)))
            if len(dets) > 0:
                dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)

            ng = len(gt_boxes)
            total_gt += ng

            # Count GT per visibility bin
            for lo, hi, label in VISIBILITY_BINS:
                vis_gt_counts[label] += int(np.sum((gt_vis >= lo) & (gt_vis < hi)))

            # --- 1) AP@0.5: greedy high-to-low score matching per frame (standard COCO/MOT) ---
            if len(dets) > 0:
                order = np.argsort(-dets[:, 4])
                dets_sorted = dets[order]
                matched_gt = np.zeros(ng, dtype=bool)
                iou_gt = iou_matrix(dets_sorted[:, :4], gt_boxes) if ng > 0 else np.zeros((len(dets_sorted), 0))

                unmatched_det_indices = []
                det_is_tp = np.zeros(len(dets_sorted), dtype=bool)
                for di in range(len(dets_sorted)):
                    if ng > 0:
                        ious = iou_gt[di]
                        best_gi = int(np.argmax(ious))
                        if ious[best_gi] >= iou_thr and not matched_gt[best_gi]:
                            matched_gt[best_gi] = True
                            det_is_tp[di] = True
                            continue
                    unmatched_det_indices.append(di)

                # Filter distractors among unmatched detections
                if unmatched_det_indices:
                    unm_boxes = dets_sorted[unmatched_det_indices, :4]
                    keep_fp = _filter_distractors(unm_boxes, ig_boxes, iou_thr=iou_thr)
                    fp_set = {unmatched_det_indices[k] for k, keep in enumerate(keep_fp) if keep}
                else:
                    fp_set = set()

                for di in range(len(dets_sorted)):
                    if det_is_tp[di]:
                        all_scores.append(float(dets_sorted[di, 4]))
                        all_tp.append(1)
                    elif di in fp_set:
                        all_scores.append(float(dets_sorted[di, 4]))
                        all_tp.append(0)

            # --- 2) Operating point (score >= op_conf): Hungarian matching + visibility recall ---
            op_dets = dets[dets[:, 4] >= op_conf] if len(dets) > 0 else np.zeros((0, 5))
            matches, ug, up = _match_frame_hungarian(gt_boxes, op_dets[:, :4], iou_thr=iou_thr)
            op_tp += len(matches)
            op_fn += len(ug)
            if up:
                keep_fp = _filter_distractors(op_dets[up, :4], ig_boxes, iou_thr=iou_thr)
                op_fp += int(np.sum(keep_fp))

            for gi, _, _ in matches:
                v = gt_vis[gi]
                for lo, hi, label in VISIBILITY_BINS:
                    if lo <= v < hi:
                        vis_tp_counts[label] += 1
                        break

    # Compute AP@0.5 and PR curve
    if all_scores and total_gt > 0:
        order = np.argsort(-np.asarray(all_scores))
        tp_arr = np.asarray(all_tp, dtype=np.float64)[order]
        fp_arr = 1.0 - tp_arr
        cum_tp = np.cumsum(tp_arr)
        cum_fp = np.cumsum(fp_arr)
        recalls = cum_tp / max(total_gt, 1)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        ap50 = _compute_ap(recalls, precisions) * 100.0

        # Downsample PR curve to ~200 points for compact plotting
        step = max(1, len(recalls) // 200)
        pr_rec = recalls[::step]
        pr_pre = precisions[::step]
        if len(recalls) > 0 and pr_rec[-1] != recalls[-1]:
            pr_rec = np.append(pr_rec, recalls[-1])
            pr_pre = np.append(pr_pre, precisions[-1])
    else:
        ap50 = 0.0
        pr_rec = np.array([0.0])
        pr_pre = np.array([0.0])

    precision = 100.0 * op_tp / max(op_tp + op_fp, 1)
    recall = 100.0 * op_tp / max(op_tp + op_fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-9)

    recall_by_vis = {
        label: (100.0 * vis_tp_counts[label] / vis_gt_counts[label])
        if vis_gt_counts[label] > 0 else 0.0
        for _, _, label in VISIBILITY_BINS
    }

    return {
        "AP50": round(ap50, 2),
        "Precision": round(precision, 2),
        "Recall": round(recall, 2),
        "F1": round(f1, 2),
        "TP": int(op_tp),
        "FP": int(op_fp),
        "FN": int(op_fn),
        "Total_GT": int(total_gt),
        "recall_by_visibility": {k: round(v, 2) for k, v in recall_by_vis.items()},
        "pr_recalls": pr_rec,
        "pr_precisions": pr_pre,
    }


# ------------------------------------------------------------------ Tracking Runner
def run_tracker_on_cached_sequence(
    variant: str,
    dets_by_frame: dict[int, np.ndarray],
    feats_by_frame: dict[int, np.ndarray],
    num_frames: int,
    **tracker_kwargs,
) -> dict[int, np.ndarray]:
    """
    Run a tracker variant on a cached sequence (no image I/O needed).
    Returns {frame_id: Mx5 [x1, y1, x2, y2, track_id]}.
    """
    tr = build_tracker(variant, **tracker_kwargs)
    tracks_by_frame: dict[int, np.ndarray] = {}
    empty_dets = np.zeros((0, 5), dtype=np.float32)

    for f in range(1, num_frames + 1):
        dets = dets_by_frame.get(f, empty_dets)
        feats = feats_by_frame.get(f, None)
        out = tr.update(dets, feats=feats)
        if len(out) > 0:
            tracks_by_frame[f] = out
    return tracks_by_frame


# ------------------------------------------------------------------ Tracking Metrics
def evaluate_tracking(
    gt_frames: dict[int, dict[str, np.ndarray]],
    trk_frames: dict[int, np.ndarray],
    iou_thr: float = 0.5,
) -> dict:
    """
    Evaluate a single sequence's tracking output against MOT17 GT with distractor filtering.

    Computes:
      - CLEAR MOT: MOTA, MOTP, TP, FP, FN, IDSW, Frag, MT, PT, ML
      - Identity:  IDF1, IDP, IDR (global optimal ID matching)
      - HOTA:      HOTA, DetA, AssA across 19 alpha thresholds (0.05..0.95)
    Also returns internal accumulators (`_accum`) so `aggregate_tracking_results`
    can compute exact dataset-wide HOTA/IDF1/MOTA across all 7 MOT17 sequences.
    """
    all_fids = sorted(set(gt_frames.keys()) | set(trk_frames.keys()))

    # CLEAR MOT accumulators
    tp = 0
    fp = 0
    fn = 0
    idsw = 0
    frag = 0
    iou_sum = 0.0
    total_gt = 0

    last_matched_trk_for_gt: dict[int, int] = {}
    gt_last_seen_tracked: dict[int, bool] = {}
    gt_total_frames: dict[int, int] = defaultdict(int)
    gt_tracked_frames: dict[int, int] = defaultdict(int)

    # IDF1 accumulators (at iou_thr=0.5)
    id_gt_counts: dict[int, int] = defaultdict(int)
    id_trk_counts: dict[int, int] = defaultdict(int)
    id_pair_counts: dict[tuple[int, int], int] = defaultdict(int)

    # HOTA accumulators per alpha (19 thresholds)
    n_alphas = len(HOTA_ALPHAS)
    hota_tp = np.zeros(n_alphas, dtype=np.int64)
    hota_fp = np.zeros(n_alphas, dtype=np.int64)
    hota_fn = np.zeros(n_alphas, dtype=np.int64)
    hota_gt_counts = [defaultdict(int) for _ in range(n_alphas)]
    hota_trk_counts = [defaultdict(int) for _ in range(n_alphas)]
    hota_pair_counts = [defaultdict(int) for _ in range(n_alphas)]

    for f in all_fids:
        g = gt_frames.get(f)
        gt_boxes = g["boxes"] if g is not None else np.zeros((0, 4))
        gt_ids = g["ids"] if g is not None else np.zeros((0,), dtype=np.int64)
        ig_boxes = g["ignore"] if g is not None else np.zeros((0, 4))

        trks = trk_frames.get(f, np.zeros((0, 5)))
        if len(trks) > 0:
            trks = np.asarray(trks, dtype=np.float64).reshape(-1, 5)
            trk_boxes = trks[:, :4]
            trk_ids = trks[:, 4].astype(np.int64)
        else:
            trk_boxes = np.zeros((0, 4))
            trk_ids = np.zeros((0,), dtype=np.int64)

        ng = len(gt_boxes)
        nt = len(trk_boxes)
        total_gt += ng

        for gid in gt_ids:
            gid_i = int(gid)
            gt_total_frames[gid_i] += 1
            id_gt_counts[gid_i] += 1

        # Precompute IoU matrix once per frame
        iou_mat = iou_matrix(gt_boxes, trk_boxes) if (ng > 0 and nt > 0) else np.zeros((ng, nt))

        # --- CLEAR MOT & IDF1 matching at iou_thr=0.5 ---
        if ng > 0 and nt > 0:
            LARGE = 1e6
            cost = np.where(iou_mat >= iou_thr, 1.0 - iou_mat, LARGE)
            rows, cols = linear_sum_assignment(cost)
            matches = [
                (int(r), int(c), float(iou_mat[r, c]))
                for r, c in zip(rows, cols)
                if iou_mat[r, c] >= iou_thr
            ]
        else:
            matches = []

        matched_g = {m[0] for m in matches}
        matched_t = {m[1] for m in matches}
        unmatched_t = [j for j in range(nt) if j not in matched_t]

        # Distractor filtering for unmatched tracker outputs
        if unmatched_t:
            keep_fp = _filter_distractors(trk_boxes[unmatched_t], ig_boxes, iou_thr=iou_thr)
            valid_fp_indices = [unmatched_t[k] for k, keep in enumerate(keep_fp) if keep]
        else:
            valid_fp_indices = []

        tp += len(matches)
        fn += ng - len(matches)
        fp += len(valid_fp_indices)

        # Count valid (non-distractor) tracker detections for IDF1
        for j in matched_t:
            id_trk_counts[int(trk_ids[j])] += 1
        for j in valid_fp_indices:
            id_trk_counts[int(trk_ids[j])] += 1

        matched_g_ids = set()
        for gi, ti, iou_val in matches:
            gid_i = int(gt_ids[gi])
            tid_i = int(trk_ids[ti])
            matched_g_ids.add(gid_i)
            iou_sum += iou_val
            gt_tracked_frames[gid_i] += 1
            id_pair_counts[(gid_i, tid_i)] += 1

            # IDSW check
            if gid_i in last_matched_trk_for_gt and last_matched_trk_for_gt[gid_i] != tid_i:
                idsw += 1
            last_matched_trk_for_gt[gid_i] = tid_i

            # Fragmentation check: was previously tracked, then lost, now tracked again
            if gid_i in gt_last_seen_tracked and not gt_last_seen_tracked[gid_i]:
                frag += 1
            gt_last_seen_tracked[gid_i] = True

        for gi in range(ng):
            gid_i = int(gt_ids[gi])
            if gid_i not in matched_g_ids:
                if gid_i in gt_last_seen_tracked:
                    gt_last_seen_tracked[gid_i] = False

        # --- HOTA matching across 19 alpha thresholds ---
        for a_idx, alpha in enumerate(HOTA_ALPHAS):
            for gid in gt_ids:
                hota_gt_counts[a_idx][int(gid)] += 1

            if ng > 0 and nt > 0:
                LARGE = 1e6
                cost_a = np.where(iou_mat >= alpha, 1.0 - iou_mat, LARGE)
                r_a, c_a = linear_sum_assignment(cost_a)
                m_a = [
                    (int(r), int(c))
                    for r, c in zip(r_a, c_a)
                    if iou_mat[r, c] >= alpha
                ]
            else:
                m_a = []

            mt_a = {c for _, c in m_a}
            ut_a = [j for j in range(nt) if j not in mt_a]
            if ut_a:
                keep_a = _filter_distractors(trk_boxes[ut_a], ig_boxes, iou_thr=iou_thr)
                vfp_a = [ut_a[k] for k, keep in enumerate(keep_a) if keep]
            else:
                vfp_a = []

            hota_tp[a_idx] += len(m_a)
            hota_fn[a_idx] += ng - len(m_a)
            hota_fp[a_idx] += len(vfp_a)

            for gi, ti in m_a:
                gid_i = int(gt_ids[gi])
                tid_i = int(trk_ids[ti])
                hota_trk_counts[a_idx][tid_i] += 1
                hota_pair_counts[a_idx][(gid_i, tid_i)] += 1
            for j in vfp_a:
                hota_trk_counts[a_idx][int(trk_ids[j])] += 1

    # --- Compute MT / PT / ML ---
    mt = pt = ml = 0
    for gid_i, tot in gt_total_frames.items():
        ratio = gt_tracked_frames.get(gid_i, 0) / max(tot, 1)
        if ratio >= 0.8:
            mt += 1
        elif ratio < 0.2:
            ml += 1
        else:
            pt += 1

    # --- Compute IDF1 via optimal global bipartite matching ---
    gt_id_list = sorted(id_gt_counts.keys())
    trk_id_list = sorted(id_trk_counts.keys())
    idtp = 0
    if gt_id_list and trk_id_list:
        g_idx = {gid: i for i, gid in enumerate(gt_id_list)}
        t_idx = {tid: j for j, tid in enumerate(trk_id_list)}
        mat = np.zeros((len(gt_id_list), len(trk_id_list)), dtype=np.int64)
        for (gid, tid), cnt in id_pair_counts.items():
            mat[g_idx[gid], t_idx[tid]] = cnt
        r_id, c_id = linear_sum_assignment(-mat)
        idtp = int(mat[r_id, c_id].sum())

    total_id_gt = sum(id_gt_counts.values())
    total_id_trk = sum(id_trk_counts.values())
    idfn = total_id_gt - idtp
    idfp = total_id_trk - idtp

    # --- Compute HOTA / DetA / AssA ---
    deta_arr = np.zeros(n_alphas, dtype=np.float64)
    assa_arr = np.zeros(n_alphas, dtype=np.float64)
    hota_arr = np.zeros(n_alphas, dtype=np.float64)
    assa_sum_arr = np.zeros(n_alphas, dtype=np.float64)

    for a_idx in range(n_alphas):
        tp_a = int(hota_tp[a_idx])
        denom_det = tp_a + int(hota_fp[a_idx]) + int(hota_fn[a_idx])
        deta_arr[a_idx] = tp_a / denom_det if denom_det > 0 else 0.0

        a_sum = 0.0
        if tp_a > 0:
            gc = hota_gt_counts[a_idx]
            tc = hota_trk_counts[a_idx]
            for (gid, tid), tpa in hota_pair_counts[a_idx].items():
                fna = gc[gid] - tpa
                fpa = tc[tid] - tpa
                # Each of the `tpa` matched occurrences contributes A(c) = tpa / (tpa + fna + fpa)
                a_sum += tpa * (tpa / max(tpa + fna + fpa, 1))
            assa_arr[a_idx] = a_sum / tp_a
        assa_sum_arr[a_idx] = a_sum
        hota_arr[a_idx] = np.sqrt(deta_arr[a_idx] * assa_arr[a_idx])

    mota = 100.0 * (1.0 - (fn + fp + idsw) / max(total_gt, 1))
    motp = 100.0 * (iou_sum / max(tp, 1)) if tp > 0 else 0.0
    idf1 = 100.0 * (2.0 * idtp) / max(2 * idtp + idfp + idfn, 1)
    idp = 100.0 * idtp / max(idtp + idfp, 1)
    idr = 100.0 * idtp / max(idtp + idfn, 1)
    n_gt_tracks = max(mt + pt + ml, 1)

    return {
        "HOTA": round(float(hota_arr.mean() * 100.0), 2),
        "DetA": round(float(deta_arr.mean() * 100.0), 2),
        "AssA": round(float(assa_arr.mean() * 100.0), 2),
        "MOTA": round(float(mota), 2),
        "MOTP": round(float(motp), 2),
        "IDF1": round(float(idf1), 2),
        "IDP": round(float(idp), 2),
        "IDR": round(float(idr), 2),
        "IDSW": int(idsw),
        "Frag": int(frag),
        "MT": int(mt),
        "PT": int(pt),
        "ML": int(ml),
        "MT_pct": round(100.0 * mt / n_gt_tracks, 1),
        "ML_pct": round(100.0 * ml / n_gt_tracks, 1),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "Total_GT": int(total_gt),
        "_accum": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "idsw": idsw,
            "frag": frag,
            "iou_sum": iou_sum,
            "total_gt": total_gt,
            "mt": mt,
            "pt": pt,
            "ml": ml,
            "idtp": idtp,
            "idfp": idfp,
            "idfn": idfn,
            "hota_tp": hota_tp,
            "hota_fp": hota_fp,
            "hota_fn": hota_fn,
            "assa_sum": assa_sum_arr,
        },
    }


def aggregate_tracking_results(seq_results: list[dict]) -> dict:
    """Compute exact dataset-wide aggregated MOT17 metrics from per-sequence results."""
    tp = sum(r["_accum"]["tp"] for r in seq_results)
    fp = sum(r["_accum"]["fp"] for r in seq_results)
    fn = sum(r["_accum"]["fn"] for r in seq_results)
    idsw = sum(r["_accum"]["idsw"] for r in seq_results)
    frag = sum(r["_accum"]["frag"] for r in seq_results)
    iou_sum = sum(r["_accum"]["iou_sum"] for r in seq_results)
    total_gt = sum(r["_accum"]["total_gt"] for r in seq_results)
    mt = sum(r["_accum"]["mt"] for r in seq_results)
    pt = sum(r["_accum"]["pt"] for r in seq_results)
    ml = sum(r["_accum"]["ml"] for r in seq_results)
    idtp = sum(r["_accum"]["idtp"] for r in seq_results)
    idfp = sum(r["_accum"]["idfp"] for r in seq_results)
    idfn = sum(r["_accum"]["idfn"] for r in seq_results)

    hota_tp = sum(r["_accum"]["hota_tp"] for r in seq_results)
    hota_fp = sum(r["_accum"]["hota_fp"] for r in seq_results)
    hota_fn = sum(r["_accum"]["hota_fn"] for r in seq_results)
    assa_sum = sum(r["_accum"]["assa_sum"] for r in seq_results)

    denom_det = np.maximum(hota_tp + hota_fp + hota_fn, 1)
    deta_arr = hota_tp / denom_det
    assa_arr = np.where(hota_tp > 0, assa_sum / np.maximum(hota_tp, 1), 0.0)
    hota_arr = np.sqrt(deta_arr * assa_arr)

    mota = 100.0 * (1.0 - (fn + fp + idsw) / max(total_gt, 1))
    motp = 100.0 * (iou_sum / max(tp, 1)) if tp > 0 else 0.0
    idf1 = 100.0 * (2.0 * idtp) / max(2 * idtp + idfp + idfn, 1)
    idp = 100.0 * idtp / max(idtp + idfp, 1)
    idr = 100.0 * idtp / max(idtp + idfn, 1)
    n_gt_tracks = max(mt + pt + ml, 1)

    return {
        "HOTA": round(float(hota_arr.mean() * 100.0), 2),
        "DetA": round(float(deta_arr.mean() * 100.0), 2),
        "AssA": round(float(assa_arr.mean() * 100.0), 2),
        "MOTA": round(float(mota), 2),
        "MOTP": round(float(motp), 2),
        "IDF1": round(float(idf1), 2),
        "IDP": round(float(idp), 2),
        "IDR": round(float(idr), 2),
        "IDSW": int(idsw),
        "Frag": int(frag),
        "MT": int(mt),
        "PT": int(pt),
        "ML": int(ml),
        "MT_pct": round(100.0 * mt / n_gt_tracks, 1),
        "ML_pct": round(100.0 * ml / n_gt_tracks, 1),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "Total_GT": int(total_gt),
    }
