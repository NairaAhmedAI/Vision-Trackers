"""
Person 6 - Data Association & Appearance-Aware Matching
=======================================================
Provides:
1. HSV upper/lower-body appearance descriptor (`extract_appearance`, `extract_appearances`).
2. `associate_fused`: score-weighted IoU + cosine appearance distance with Hungarian matching.
3. `associate_reid`: lost-track recovery using a time-growing spatial distance gate,
   bounding-box size ratio gate, and cosine appearance threshold (`reid_app_thr=0.25`).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


# Joint 2D H-S histogram (12x4 = 48 bins) + 1D V histogram (8 bins) = 56 dims per body region -> 112 dims total
H_BINS = 12
S_BINS = 4
V_BINS = 8
PART_DIM = H_BINS * S_BINS + V_BINS
FEATURE_DIM = PART_DIM * 2


# ------------------------------------------------------------------ Helpers
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute NxM IoU matrix between boxes a (Nx4) and b (Mx4) in xyxy format."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)[:, None, :]
    b = np.asarray(b, dtype=np.float64)[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
    area_a = np.clip(a[..., 2] - a[..., 0], 0.0, None) * np.clip(a[..., 3] - a[..., 1], 0.0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0.0, None) * np.clip(b[..., 3] - b[..., 1], 0.0, None)
    return inter / (area_a + area_b - inter + 1e-9)


def _part_hsv_hist(hsv_crop: np.ndarray) -> np.ndarray:
    """Compute joint 2D H-S histogram + weighted 1D V histogram for a body-part crop."""
    if hsv_crop.size == 0:
        return np.zeros(PART_DIM, dtype=np.float32)
    hs_hist = cv2.calcHist(
        [hsv_crop], [0, 1], None, [H_BINS, S_BINS], [0, 180, 0, 256]
    ).ravel()
    v_hist = cv2.calcHist([hsv_crop], [2], None, [V_BINS], [0, 256]).ravel()

    hs_hist = hs_hist / (hs_hist.sum() + 1e-6)
    v_hist = v_hist / (v_hist.sum() + 1e-6)
    # Weight chromatic (H-S) stronger than brightness (V) for illumination invariance
    return np.concatenate([hs_hist, 0.35 * v_hist]).astype(np.float32)


def extract_appearance(frame_bgr: np.ndarray, box: np.ndarray) -> np.ndarray:
    """
    Extract a 64-D L2-normalized HSV upper/lower-body appearance descriptor.

    Trims horizontal margins (15% each side) and top/bottom margins (10% / 5%)
    to suppress background pixels around the pedestrian silhouette, then splits
    the torso/legs into upper-body and lower-body histograms.

    Returns a zero vector of shape (FEATURE_DIM,) if the crop is invalid or too small.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    img_h, img_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    x1_c = max(0, min(img_w - 1, int(round(x1))))
    y1_c = max(0, min(img_h - 1, int(round(y1))))
    x2_c = max(0, min(img_w, int(round(x2))))
    y2_c = max(0, min(img_h, int(round(y2))))

    bw = x2_c - x1_c
    bh = y2_c - y1_c
    if bw < 4 or bh < 8:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    # Trim outer margins to reduce background bleed
    mx = int(bw * 0.15)
    mt = int(bh * 0.10)
    mb = int(bh * 0.05)
    ix1 = x1_c + mx
    ix2 = max(ix1 + 2, x2_c - mx)
    iy1 = y1_c + mt
    iy2 = max(iy1 + 4, y2_c - mb)

    crop = frame_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 2:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mid = hsv.shape[0] // 2
    upper = _part_hsv_hist(hsv[:mid])
    lower = _part_hsv_hist(hsv[mid:])

    feat = np.concatenate([upper, lower]).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if norm < 1e-6:
        return np.zeros(FEATURE_DIM, dtype=np.float32)
    return feat / norm


def extract_appearances(frame_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Extract appearance descriptors for N boxes -> (N, FEATURE_DIM) float32 array."""
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    if frame_bgr is None:
        return np.zeros((len(boxes), FEATURE_DIM), dtype=np.float32)
    return np.stack([extract_appearance(frame_bgr, b) for b in boxes], axis=0)


def update_appearance_ema(
    old_feat: np.ndarray | None,
    new_feat: np.ndarray | None,
    alpha: float = 0.85,
) -> np.ndarray | None:
    """Update a track's appearance gallery vector with exponential moving average."""
    if new_feat is None or float(np.linalg.norm(new_feat)) < 1e-6:
        return old_feat
    new_norm = new_feat / (float(np.linalg.norm(new_feat)) + 1e-9)
    if old_feat is None or float(np.linalg.norm(old_feat)) < 1e-6:
        return new_norm.astype(np.float32)
    blended = alpha * old_feat + (1.0 - alpha) * new_norm
    norm = float(np.linalg.norm(blended))
    if norm < 1e-6:
        return new_norm.astype(np.float32)
    return (blended / norm).astype(np.float32)


def cosine_distance_matrix(
    trk_feats: np.ndarray | None,
    det_feats: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute NxM cosine distance matrix in [0, 1] and NxM boolean validity mask.
    Invalid pairs (where either vector has zero norm) get distance 1.0 and valid=False.
    """
    n = 0 if trk_feats is None else len(trk_feats)
    m = 0 if det_feats is None else len(det_feats)
    if n == 0 or m == 0:
        return np.ones((n, m), dtype=np.float64), np.zeros((n, m), dtype=bool)

    tf = np.asarray(trk_feats, dtype=np.float64)
    df = np.asarray(det_feats, dtype=np.float64)
    tn = np.linalg.norm(tf, axis=1)
    dn = np.linalg.norm(df, axis=1)
    valid_t = tn > 1e-6
    valid_d = dn > 1e-6
    valid = valid_t[:, None] & valid_d[None, :]

    tf_unit = np.zeros_like(tf)
    df_unit = np.zeros_like(df)
    tf_unit[valid_t] = tf[valid_t] / tn[valid_t, None]
    df_unit[valid_d] = df[valid_d] / dn[valid_d, None]

    sim = np.clip(tf_unit @ df_unit.T, 0.0, 1.0)
    dist = np.where(valid, 1.0 - sim, 1.0)
    return dist, valid


# ------------------------------------------------------------------ Association
def associate_fused(
    trk_boxes: np.ndarray,
    det_boxes: np.ndarray,
    det_scores: np.ndarray | None = None,
    trk_feats: np.ndarray | None = None,
    det_feats: np.ndarray | None = None,
    iou_thr: float = 0.25,
    app_weight: float = 0.45,
    app_gate: float = 0.55,
    score_weight: bool = True,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """
    Fused Hungarian matching combining score-weighted IoU and cosine appearance distance.

    Cost(i, j):
      - iou_sim = IoU(i, j) * score_j  (if score_weight and det_scores is provided)
                  else IoU(i, j)
      - iou_cost = 1.0 - iou_sim
      - if both track i and detection j have valid appearance descriptors:
            cost = (1 - app_weight) * iou_cost + app_weight * app_dist(i, j)
        else:
            cost = iou_cost

    Gating:
      - Reject pairs with raw IoU < iou_thr.
      - Reject pairs with valid appearance where app_dist > app_gate (prevents
        identity swaps between dissimilar-looking crossing pedestrians).
    """
    n, m = len(trk_boxes), len(det_boxes)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))

    iou = iou_matrix(trk_boxes, det_boxes)
    if score_weight and det_scores is not None and len(det_scores) == m:
        scores = np.clip(np.asarray(det_scores, dtype=np.float64), 0.0, 1.0)
        iou_sim = iou * scores[None, :]
    else:
        iou_sim = iou
    iou_cost = 1.0 - iou_sim

    has_feats = trk_feats is not None and det_feats is not None
    if has_feats:
        app_dist, app_valid = cosine_distance_matrix(trk_feats, det_feats)
        w = float(np.clip(app_weight, 0.0, 1.0))
        cost = np.where(app_valid, (1.0 - w) * iou_cost + w * app_dist, iou_cost)
    else:
        app_dist = np.ones((n, m), dtype=np.float64)
        app_valid = np.zeros((n, m), dtype=bool)
        cost = iou_cost.copy()

    # Apply hard gates via large cost so Hungarian avoids infeasible pairs
    invalid = iou < iou_thr
    if has_feats and app_gate is not None:
        # Block matches with strong appearance mismatch
        invalid = invalid | (app_valid & (app_dist > app_gate))

    LARGE_COST = 1e6
    gated_cost = np.where(invalid, LARGE_COST, cost)

    rows, cols = linear_sum_assignment(gated_cost)
    matches: list[tuple[int, int]] = []
    unmatched_t = set(range(n))
    unmatched_d = set(range(m))

    for i, j in zip(rows, cols):
        if not invalid[i, j]:
            matches.append((int(i), int(j)))
            unmatched_t.discard(int(i))
            unmatched_d.discard(int(j))

    return matches, sorted(unmatched_t), sorted(unmatched_d)


def associate_reid(
    lost_boxes: np.ndarray,
    lost_last_boxes: np.ndarray,
    lost_ages: np.ndarray,
    lost_feats: np.ndarray,
    det_boxes: np.ndarray,
    det_feats: np.ndarray,
    reid_app_thr: float = 0.25,
    base_dist_ratio: float = 1.0,
    dist_growth_per_frame: float = 0.20,
    max_dist_ratio: float = 6.0,
    min_size_ratio: float = 0.50,
    spatial_weight: float = 0.15,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """
    Re-identify lost tracks against unmatched high-confidence detections.

    Gates every candidate (lost track i, detection j):
      1. Appearance gate: valid features and cosine distance <= reid_app_thr (default 0.25).
      2. Time-growing spatial distance gate:
             allowed_dist = min(max_dist_ratio, base_dist_ratio + dist_growth_per_frame * dt) * ref_h
         checked against the minimum of center distance to predicted box and last-observed box
         (handles both constant-velocity motion and brief stops during occlusion).
      3. Size ratio gate:
             min(h_t, h_d) / max(h_t, h_d) >= min_size_ratio
         and min(w_t, w_d) / max(w_t, w_d) >= min_size_ratio * 0.85

    Returns (matches, unmatched_lost, unmatched_det).
    """
    n, m = len(lost_boxes), len(det_boxes)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))

    app_dist, app_valid = cosine_distance_matrix(lost_feats, det_feats)

    lb = np.asarray(lost_boxes, dtype=np.float64)
    llb = np.asarray(lost_last_boxes, dtype=np.float64)
    db = np.asarray(det_boxes, dtype=np.float64)
    ages = np.asarray(lost_ages, dtype=np.float64)

    # Box centers and sizes
    pred_cx = 0.5 * (lb[:, 0] + lb[:, 2])
    pred_cy = 0.5 * (lb[:, 1] + lb[:, 3])
    last_cx = 0.5 * (llb[:, 0] + llb[:, 2])
    last_cy = 0.5 * (llb[:, 1] + llb[:, 3])
    last_w = np.maximum(llb[:, 2] - llb[:, 0], 1.0)
    last_h = np.maximum(llb[:, 3] - llb[:, 1], 1.0)

    det_cx = 0.5 * (db[:, 0] + db[:, 2])
    det_cy = 0.5 * (db[:, 1] + db[:, 3])
    det_w = np.maximum(db[:, 2] - db[:, 0], 1.0)
    det_h = np.maximum(db[:, 3] - db[:, 1], 1.0)

    # Center distance to both predicted and last-known position
    d_pred = np.hypot(pred_cx[:, None] - det_cx[None, :], pred_cy[:, None] - det_cy[None, :])
    d_last = np.hypot(last_cx[:, None] - det_cx[None, :], last_cy[:, None] - det_cy[None, :])
    dist = np.minimum(d_pred, d_last)

    # Distance gate grows linearly with time lost (dt), scaled by pedestrian height
    ref_h = 0.5 * (last_h[:, None] + det_h[None, :])
    allowed_ratio = np.minimum(max_dist_ratio, base_dist_ratio + dist_growth_per_frame * ages)
    max_allowed_dist = allowed_ratio[:, None] * ref_h
    norm_dist = dist / np.maximum(max_allowed_dist, 1e-6)

    # Size ratio gate (height & width consistency)
    h_ratio = np.minimum(last_h[:, None], det_h[None, :]) / np.maximum(last_h[:, None], det_h[None, :])
    w_ratio = np.minimum(last_w[:, None], det_w[None, :]) / np.maximum(last_w[:, None], det_w[None, :])

    valid_pair = (
        app_valid
        & (app_dist <= reid_app_thr)
        & (dist <= max_allowed_dist)
        & (h_ratio >= min_size_ratio)
        & (w_ratio >= min_size_ratio * 0.85)
    )

    LARGE_COST = 1e6
    sw = float(np.clip(spatial_weight, 0.0, 0.5))
    cost = (1.0 - sw) * app_dist + sw * np.clip(norm_dist, 0.0, 1.0)
    gated_cost = np.where(valid_pair, cost, LARGE_COST)

    rows, cols = linear_sum_assignment(gated_cost)
    matches: list[tuple[int, int]] = []
    unmatched_l = set(range(n))
    unmatched_d = set(range(m))

    for i, j in zip(rows, cols):
        if valid_pair[i, j]:
            matches.append((int(i), int(j)))
            unmatched_l.discard(int(i))
            unmatched_d.discard(int(j))

    return matches, sorted(unmatched_l), sorted(unmatched_d)
