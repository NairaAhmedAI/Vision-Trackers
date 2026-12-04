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

    def __init__(self, box, score):
        self.kf = KalmanBox(box)
        self.id = None            # assigned only once confirmed (clean, consecutive IDs)
        self.score = score
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.confirmed = False

    def predict(self):
        self.age += 1
        self.time_since_update += 1
        return self.kf.predict()

    def update(self, box, score):
        self.kf.update(box)
        self.score = score
        self.hits += 1
        self.time_since_update = 0

    @classmethod
    def reset_ids(cls):
        cls._next_id = 1


# ---------------------------------------------------------------- Tracker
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

    def update(self, dets):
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
