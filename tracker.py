"""
Person 5 - Object Tracking & ID Assignment
SORT/ByteTrack-style tracker (numpy + scipy only).

Input per frame : detections  Nx5  [x1, y1, x2, y2, score]  (from Person 2 / YOLO)
Output per frame: tracks      Mx5  [x1, y1, x2, y2, track_id]

Features
- Kalman filter (constant velocity) to predict person position between frames
- Hungarian matching on IoU (association logic - plug in Person 6's version via `associate`)
- Two-stage matching (high-score first, then low-score dets) -> recovers occluded people
- Track lifecycle: tentative -> confirmed -> lost (kept `max_age` frames) -> removed
  so a person who disappears and re-appears keeps the SAME ID (if within max_age)
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------- helpers
def iou_matrix(a, b):
    """a: Nx4, b: Mx4 (x1,y1,x2,y2) -> NxM IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = a[:, None, :]
    b = b[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)


def associate(trk_boxes, det_boxes, iou_thr):
    """Hungarian matching on IoU. Returns (matches, unmatched_trk, unmatched_det).
    (Person 6 can replace this function with a richer cost, e.g. IoU + appearance.)"""
    if len(trk_boxes) == 0 or len(det_boxes) == 0:
        return [], list(range(len(trk_boxes))), list(range(len(det_boxes)))
    iou = iou_matrix(trk_boxes, det_boxes)
    r, c = linear_sum_assignment(-iou)
    matches, ut, ud = [], set(range(len(trk_boxes))), set(range(len(det_boxes)))
    for i, j in zip(r, c):
        if iou[i, j] >= iou_thr:
            matches.append((i, j))
            ut.discard(i)
            ud.discard(j)
    return matches, sorted(ut), sorted(ud)


# ---------------------------------------------------------------- Kalman
def xyxy_to_z(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w * h, w / max(h, 1e-6)])


def x_to_xyxy(x):
    s, r = max(x[2], 1e-6), max(x[3], 1e-6)
    w = np.sqrt(s * r)
    h = s / w
    return np.array([x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2])


class KalmanBox:
    """State: [cx, cy, area, ratio, vx, vy, vs]"""

    def __init__(self, box):
        self.x = np.zeros(7)
        self.x[:4] = xyxy_to_z(box)
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.zeros((4, 7))
        self.H[:4, :4] = np.eye(4)
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 100.0
        self.Q = np.eye(7)
        self.Q[4:, 4:] *= 0.01
        self.Q[-1, -1] *= 0.01
        self.Q[:4, :4] *= 0.01 * 10
        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0

    def predict(self):
        if self.x[6] + self.x[2] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return x_to_xyxy(self.x)

    def update(self, box):
        z = xyxy_to_z(box)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    @property
    def box(self):
        return x_to_xyxy(self.x)


# ---------------------------------------------------------------- Track
class Track:
    _next_id = 1

    def __init__(self, box, score, feat=None):
        self.kf = KalmanBox(box)
        self.id = None            # assigned only once confirmed (clean, consecutive IDs)
        self.score = score
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.confirmed = False
        self.last_box = np.asarray(box, dtype=float).copy()
        self.feat = None
        if feat is not None and float(np.linalg.norm(feat)) > 1e-6:
            self.feat = (np.asarray(feat, dtype=np.float32) /
                         (float(np.linalg.norm(feat)) + 1e-9))

    def predict(self):
        self.age += 1
        self.time_since_update += 1
        return self.kf.predict()

    def update(self, box, score, feat=None, ema_alpha=0.85, reset_kf=False):
        if reset_kf:
            self.kf = KalmanBox(box)
        else:
            self.kf.update(box)
        self.last_box = np.asarray(box, dtype=float).copy()
        self.score = score
        self.hits += 1
        self.time_since_update = 0
        if feat is not None and float(np.linalg.norm(feat)) > 1e-6:
            f_norm = np.asarray(feat, dtype=np.float32)
            f_norm = f_norm / (float(np.linalg.norm(f_norm)) + 1e-9)
            if self.feat is None:
                self.feat = f_norm
            else:
                blended = ema_alpha * self.feat + (1.0 - ema_alpha) * f_norm
                n = float(np.linalg.norm(blended))
                self.feat = (blended / n).astype(np.float32) if n > 1e-6 else f_norm

    @classmethod
    def reset_ids(cls):
        cls._next_id = 1


# ---------------------------------------------------------------- Tracker (Person 5)
class PersonTracker:
    def __init__(self, high_thr=0.5, low_thr=0.1, new_track_thr=0.6,
                 iou_thr=0.3, iou_thr_low=0.5, max_age=30, min_hits=3):
        """
        high_thr      : dets above this are used in 1st association
        low_thr       : dets between low_thr and high_thr used in 2nd association (occlusion recovery)
        new_track_thr : min score to start a new track
        max_age       : frames a lost person is remembered (re-appear -> same ID)
        min_hits      : consecutive-ish hits before a track gets an ID & is shown
        """
        self.high_thr, self.low_thr, self.new_thr = high_thr, low_thr, new_track_thr
        self.iou_thr, self.iou_thr_low = iou_thr, iou_thr_low
        self.max_age, self.min_hits = max_age, min_hits
        self.tracks = []
        self.frame_idx = 0
        Track.reset_ids()

    def update(self, dets, frame=None, feats=None):
        """dets: Nx5 [x1,y1,x2,y2,score]. Returns Mx5 [x1,y1,x2,y2,id]."""
        self.frame_idx += 1
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        high = dets[dets[:, 4] >= self.high_thr]
        low = dets[(dets[:, 4] >= self.low_thr) & (dets[:, 4] < self.high_thr)]

        preds = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)

        # stage 1: all tracks <-> high-score detections
        m1, ut, ud = associate(preds, high[:, :4], self.iou_thr)
        for ti, di in m1:
            self.tracks[ti].update(high[di, :4], high[di, 4])

        # stage 2: leftover tracks <-> low-score detections (partially occluded people)
        rem = [self.tracks[i] for i in ut]
        rem_boxes = preds[ut] if len(ut) else np.zeros((0, 4))
        m2, ut2, _ = associate(rem_boxes, low[:, :4], self.iou_thr_low)
        for ti, di in m2:
            rem[ti].update(low[di, :4], low[di, 4])

        # new tracks from unmatched high dets
        for di in ud:
            if high[di, 4] >= self.new_thr:
                self.tracks.append(Track(high[di, :4], high[di, 4]))

        # confirm + assign IDs
        for t in self.tracks:
            if not t.confirmed and t.hits >= self.min_hits:
                t.confirmed = True
                t.id = Track._next_id
                Track._next_id += 1

        # drop dead tracks (tentative ones die fast, confirmed ones wait max_age frames)
        self.tracks = [t for t in self.tracks
                       if t.time_since_update <= (self.max_age if t.confirmed else 1)]

        out = []
        for t in self.tracks:
            # report only people actually seen this frame (lost ones stay in memory, hidden)
            if t.confirmed and t.time_since_update == 0:
                out.append([*t.kf.box, t.id])
        return np.array(out).reshape(-1, 5)


# ---------------------------------------------------------------- Tracker (Person 6)
class AssociationTracker(PersonTracker):
    """
    Person 6 - Appearance-Aware Data Association & Re-ID Tracker.

    Extends PersonTracker (Person 5) with:
    - Stage 1 (`use_fused=True`): `associate_fused` combining score-weighted IoU
      and HSV upper/lower-body cosine appearance distance via Hungarian matching.
    - Stage 2: ByteTrack-style low-score detection recovery (without corrupting
      the appearance gallery).
    - Stage 3 (`use_reid=True`): `associate_reid` recovering lost confirmed tracks
      using a time-growing spatial distance gate, size ratio gate, and
      `reid_app_thr=0.25`.
    """

    def __init__(
        self,
        high_thr=0.5,
        low_thr=0.1,
        new_track_thr=0.6,
        iou_thr=0.25,
        iou_thr_low=0.5,
        max_age=30,
        min_hits=3,
        use_fused=True,
        use_reid=True,
        app_weight=0.45,
        app_gate=0.55,
        reid_app_thr=0.25,
        ema_alpha=0.85,
    ):
        super().__init__(
            high_thr=high_thr,
            low_thr=low_thr,
            new_track_thr=new_track_thr,
            iou_thr=iou_thr,
            iou_thr_low=iou_thr_low,
            max_age=max_age,
            min_hits=min_hits,
        )
        self.use_fused = use_fused
        self.use_reid = use_reid
        self.app_weight = app_weight
        self.app_gate = app_gate
        self.reid_app_thr = reid_app_thr
        self.ema_alpha = ema_alpha

    def _get_track_feats(self, tracks, feat_dim):
        if not tracks:
            return np.zeros((0, feat_dim), dtype=np.float32)
        out = np.zeros((len(tracks), feat_dim), dtype=np.float32)
        for i, t in enumerate(tracks):
            if t.feat is not None and len(t.feat) == feat_dim:
                out[i] = t.feat
        return out

    def update(self, dets, frame=None, feats=None):
        """
        dets  : Nx5 [x1, y1, x2, y2, score]
        frame : optional BGR image (used to extract HSV upper/lower-body features if feats is None)
        feats : optional NxD precomputed appearance features
        Returns Mx5 [x1, y1, x2, y2, track_id]
        """
        from src.tracking.association import (
            FEATURE_DIM,
            extract_appearances,
            associate_fused,
            associate_reid,
        )

        self.frame_idx += 1
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        n_dets = len(dets)

        if feats is not None:
            det_feats = np.asarray(feats, dtype=np.float32)
            if det_feats.ndim == 1:
                det_feats = det_feats.reshape(n_dets, -1)
            feat_dim = det_feats.shape[1] if n_dets > 0 else FEATURE_DIM
        elif frame is not None and n_dets > 0:
            det_feats = extract_appearances(frame, dets[:, :4])
            feat_dim = det_feats.shape[1]
        else:
            feat_dim = FEATURE_DIM
            det_feats = np.zeros((n_dets, feat_dim), dtype=np.float32)

        high_mask = dets[:, 4] >= self.high_thr
        low_mask = (dets[:, 4] >= self.low_thr) & (dets[:, 4] < self.high_thr)
        high = dets[high_mask]
        high_feats = det_feats[high_mask]
        low = dets[low_mask]

        preds = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)

        # Stage 1: tracks <-> high-score detections
        if self.use_fused:
            trk_feats = self._get_track_feats(self.tracks, feat_dim)
            m1, ut, ud = associate_fused(
                preds,
                high[:, :4],
                det_scores=high[:, 4],
                trk_feats=trk_feats,
                det_feats=high_feats,
                iou_thr=self.iou_thr,
                app_weight=self.app_weight,
                app_gate=self.app_gate,
            )
        else:
            m1, ut, ud = associate(preds, high[:, :4], self.iou_thr)

        for ti, di in m1:
            self.tracks[ti].update(
                high[di, :4], high[di, 4],
                feat=high_feats[di], ema_alpha=self.ema_alpha
            )

        # Stage 2: leftover tracks <-> low-score detections (partial occlusion)
        rem_indices = list(ut)
        rem_boxes = preds[rem_indices] if rem_indices else np.zeros((0, 4))
        m2, ut2, _ = associate(rem_boxes, low[:, :4], self.iou_thr_low)
        for local_ti, di in m2:
            # Do not update appearance gallery on low-confidence occluded detections
            self.tracks[rem_indices[local_ti]].update(low[di, :4], low[di, 4], feat=None)

        still_unmatched_track_indices = [rem_indices[i] for i in ut2]

        # Stage 3: Re-ID for lost confirmed tracks <-> remaining unmatched high detections
        if self.use_reid and still_unmatched_track_indices and ud:
            lost_indices = [
                idx for idx in still_unmatched_track_indices
                if self.tracks[idx].confirmed and self.tracks[idx].feat is not None
            ]
            if lost_indices:
                lost_tracks = [self.tracks[i] for i in lost_indices]
                lost_pred_boxes = preds[lost_indices]
                lost_last_boxes = np.array([t.last_box for t in lost_tracks], dtype=float)
                lost_ages = np.array([t.time_since_update for t in lost_tracks], dtype=float)
                lost_feats = self._get_track_feats(lost_tracks, feat_dim)

                cand_det_boxes = high[ud, :4]
                cand_det_feats = high_feats[ud]

                m3, _, ud3_local = associate_reid(
                    lost_pred_boxes,
                    lost_last_boxes,
                    lost_ages,
                    lost_feats,
                    cand_det_boxes,
                    cand_det_feats,
                    reid_app_thr=self.reid_app_thr,
                )
                for local_li, local_di in m3:
                    trk = self.tracks[lost_indices[local_li]]
                    det_idx = ud[local_di]
                    # Reset Kalman state when recovering a lost track after occlusion
                    trk.update(
                        high[det_idx, :4],
                        high[det_idx, 4],
                        feat=high_feats[det_idx],
                        ema_alpha=self.ema_alpha,
                        reset_kf=True,
                    )
                ud = [ud[i] for i in ud3_local]

        # New tracks from remaining unmatched high-score detections
        for di in ud:
            if high[di, 4] >= self.new_thr:
                self.tracks.append(Track(high[di, :4], high[di, 4], feat=high_feats[di]))

        # Confirm + assign consecutive IDs
        for t in self.tracks:
            if not t.confirmed and t.hits >= self.min_hits:
                t.confirmed = True
                t.id = Track._next_id
                Track._next_id += 1

        # Drop dead tracks
        self.tracks = [
            t for t in self.tracks
            if t.time_since_update <= (self.max_age if t.confirmed else 1)
        ]

        out = []
        for t in self.tracks:
            if t.confirmed and t.time_since_update == 0:
                out.append([*t.kf.box, t.id])
        return np.array(out).reshape(-1, 5)


# ---------------------------------------------------------------- Factory
TRACKER_VARIANTS = ("person5", "fused", "reid", "person6")


def build_tracker(variant="person6", **kwargs):
    """
    Factory for tracker ablation variants:
      - 'person5' : baseline IoU-only PersonTracker (Person 5)
      - 'fused'   : AssociationTracker with score-weighted IoU + appearance (no Re-ID)
      - 'reid'    : AssociationTracker with IoU + Re-ID recovery (no fused Stage 1)
      - 'person6' : full AssociationTracker (fused Stage 1 + Re-ID Stage 3)
    """
    v = str(variant).lower().strip()
    if v == "person5":
        valid_keys = {
            "high_thr", "low_thr", "new_track_thr",
            "iou_thr", "iou_thr_low", "max_age", "min_hits",
        }
        filtered = {k: val for k, val in kwargs.items() if k in valid_keys}
        return PersonTracker(**filtered)
    if v == "fused":
        return AssociationTracker(use_fused=True, use_reid=False, **kwargs)
    if v == "reid":
        return AssociationTracker(use_fused=False, use_reid=True, **kwargs)
    if v == "person6":
        return AssociationTracker(use_fused=True, use_reid=True, **kwargs)
    raise ValueError(
        f"Unknown tracker variant '{variant}'. Expected one of {TRACKER_VARIANTS}."
    )

