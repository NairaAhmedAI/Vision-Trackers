"""
Person 6 - Association & Re-ID Verification Suite
=================================================
Demonstrates that Person 6 (`AssociationTracker` with HSV upper/lower-body
appearance fusion + Re-ID) outperforms Person 5 (IoU-only `PersonTracker`) on:
  1. Pedestrian crossing (overlapping trajectories with distinct clothing)
  2. Long occlusion with motion shift (Re-ID recovery when IoU == 0)

Also unit-tests:
  - `extract_appearance` (HSV upper/lower-body descriptor)
  - `associate_fused` (score-weighted IoU + cosine appearance distance)
  - `associate_reid` (time-growing distance gate + size ratio + reid_app_thr=0.25)
  - `build_tracker` variants: person5, fused, reid, person6
"""

import cv2
import numpy as np

from src.tracking.association import (
    FEATURE_DIM,
    extract_appearance,
    cosine_distance_matrix,
    associate_fused,
    associate_reid,
)
from tracker import TRACKER_VARIANTS, build_tracker


def _draw_person(frame, box, upper_bgr, lower_bgr):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    mid = (y1 + y2) // 2
    cv2.rectangle(frame, (x1, y1), (x2, mid), upper_bgr, -1)
    cv2.rectangle(frame, (x1, mid), (x2, y2), lower_bgr, -1)


def _count_id_switches(id_history):
    """Count transitions between different assigned IDs for a single ground-truth person."""
    switches = 0
    prev = None
    for tid in id_history:
        if prev is not None and tid != prev:
            switches += 1
        prev = tid
    return switches


def test_appearance_descriptor():
    frame = np.full((300, 400, 3), 120, dtype=np.uint8)
    box_a = np.array([40, 60, 100, 220], dtype=float)
    box_b = np.array([200, 60, 260, 220], dtype=float)
    box_a2 = np.array([45, 62, 105, 222], dtype=float)

    # Person A: red shirt, blue pants; Person B: green shirt, yellow pants
    _draw_person(frame, box_a, (20, 20, 220), (220, 40, 20))
    _draw_person(frame, box_b, (20, 210, 30), (20, 220, 220))

    fa = extract_appearance(frame, box_a)
    fb = extract_appearance(frame, box_b)
    assert fa.shape == (FEATURE_DIM,), f"Expected {FEATURE_DIM}-D descriptor"
    assert abs(np.linalg.norm(fa) - 1.0) < 1e-4

    # Slight shift on a fresh frame with same clothing
    frame2 = np.full((300, 400, 3), 120, dtype=np.uint8)
    _draw_person(frame2, box_a2, (20, 20, 220), (220, 40, 20))
    fa2 = extract_appearance(frame2, box_a2)

    dist, valid = cosine_distance_matrix(np.stack([fa, fb]), np.stack([fa2, fb]))
    assert valid.all()
    assert dist[0, 0] < 0.05, f"Same person distance too high: {dist[0, 0]}"
    assert dist[1, 0] > 0.50, f"Different person distance too low: {dist[1, 0]}"
    print(f"[PASS] Appearance descriptor: same={dist[0,0]:.4f}, diff={dist[1,0]:.4f}")


def test_associate_fused_unit():
    # Track 0 slightly overlaps Det 1 more than Det 0, but appearance clearly matches Det 0
    trk_boxes = np.array([[100, 100, 150, 220], [115, 100, 165, 220]], dtype=float)
    det_boxes = np.array([[118, 100, 168, 220], [102, 100, 152, 220]], dtype=float)
    det_scores = np.array([0.92, 0.90], dtype=float)

    f0 = np.zeros(FEATURE_DIM, dtype=np.float32); f0[:16] = 1.0
    f1 = np.zeros(FEATURE_DIM, dtype=np.float32); f1[32:48] = 1.0
    f0 /= np.linalg.norm(f0); f1 /= np.linalg.norm(f1)

    trk_feats = np.stack([f0, f1])
    det_feats = np.stack([f0, f1])

    matches, ut, ud = associate_fused(
        trk_boxes, det_boxes, det_scores=det_scores,
        trk_feats=trk_feats, det_feats=det_feats,
        iou_thr=0.2, app_weight=0.5,
    )
    assert set(matches) == {(0, 0), (1, 1)}, f"Expected appearance-consistent matches, got {matches}"
    assert ut == [] and ud == []
    print("[PASS] associate_fused unit test")


def test_associate_reid_unit():
    f_same = np.zeros(FEATURE_DIM, dtype=np.float32); f_same[:16] = 1.0
    f_same /= np.linalg.norm(f_same)
    f_diff = np.zeros(FEATURE_DIM, dtype=np.float32); f_diff[32:48] = 1.0
    f_diff /= np.linalg.norm(f_diff)

    lost_box = np.array([[100, 100, 140, 200]], dtype=float)  # h = 100
    # Detection shifted by 240px horizontally (2.4 * h)
    det_far = np.array([[340, 100, 380, 200]], dtype=float)

    # 1. At dt=1, allowed_dist = (1.0 + 0.2*1)*100 = 120 < 240 -> rejected
    m_short, _, _ = associate_reid(
        lost_box, lost_box, np.array([1.0]), np.stack([f_same]),
        det_far, np.stack([f_same]), reid_app_thr=0.25,
    )
    assert m_short == [], f"Should reject far detection at dt=1, got {m_short}"

    # 2. At dt=15, allowed_dist = (1.0 + 0.2*15)*100 = 400 >= 240 -> accepted
    m_long, _, _ = associate_reid(
        lost_box, lost_box, np.array([15.0]), np.stack([f_same]),
        det_far, np.stack([f_same]), reid_app_thr=0.25,
    )
    assert m_long == [(0, 0)], f"Should accept far detection at dt=15, got {m_long}"

    # 3. Size ratio gate: detection 3x taller -> rejected
    det_huge = np.array([[120, 50, 240, 350]], dtype=float)  # h = 300
    m_size, _, _ = associate_reid(
        lost_box, lost_box, np.array([15.0]), np.stack([f_same]),
        det_huge, np.stack([f_same]), reid_app_thr=0.25,
    )
    assert m_size == [], f"Should reject mismatched size, got {m_size}"

    # 4. Appearance threshold gate (reid_app_thr=0.25): different appearance -> rejected
    m_app, _, _ = associate_reid(
        lost_box, lost_box, np.array([15.0]), np.stack([f_same]),
        det_far, np.stack([f_diff]), reid_app_thr=0.25,
    )
    assert m_app == [], f"Should reject different appearance, got {m_app}"
    print("[PASS] associate_reid unit test (time-growing gate + size ratio + reid_app_thr=0.25)")


def _run_crossing_scenario(variant):
    """
    Two pedestrians with distinct clothing approach each other, pause/cross
    at the same spatial region (causing Kalman velocity overshoot and IoU ambiguity),
    and separate. Returns total ID switches across both pedestrians.
    """
    tr = build_tracker(variant, max_age=30, min_hits=3)
    colors = [
        ((20, 20, 230), (230, 30, 20)),   # Person 0: red shirt, blue pants
        ((20, 220, 30), (20, 220, 220)),  # Person 1: green shirt, yellow pants
    ]
    hist = {0: [], 1: []}

    for f in range(90):
        frame = np.full((360, 640, 3), 110, dtype=np.uint8)
        # Trajectories approach each other, briefly occlude during crossing (f=34..35),
        # then emerge on opposite sides of their Kalman constant-velocity predictions.
        if f < 34:
            x0 = 110.0 + 5.0 * f     # reaches 275 at f=33
            x1 = 450.0 - 5.0 * f     # reaches 285 at f=33
            visible = True
        elif f < 36:
            # 2-frame mutual crossing occlusion: Kalman keeps advancing (+5/-5 per frame)
            visible = False
            x0, x1 = 280.0, 280.0
        else:
            t = f - 36
            x0 = 262.0 - 4.5 * t     # Track 1's KF predicts ~270 (right on Person 0!)
            x1 = 298.0 + 4.5 * t     # Track 0's KF predicts ~290 (right on Person 1!)
            visible = True

        boxes = [
            np.array([x0, 120.0, x0 + 48.0, 250.0]),
            np.array([x1, 122.0, x1 + 48.0, 252.0]),
        ]
        if visible:
            for k in (0, 1):
                _draw_person(frame, boxes[k], colors[k][0], colors[k][1])
            dets = np.array([[*boxes[0], 0.92], [*boxes[1], 0.91]], dtype=float)
        else:
            dets = np.zeros((0, 5), dtype=float)

        out = tr.update(dets, frame=frame)
        if not visible:
            continue

        # Match output tracks back to ground-truth person by nearest x center
        for o in out:
            ocx = 0.5 * (o[0] + o[2])
            k = int(np.argmin([abs(ocx - (boxes[0][0] + 24.0)),
                               abs(ocx - (boxes[1][0] + 24.0))]))
            if abs(ocx - (boxes[k][0] + 24.0)) < 35.0:
                hist[k].append(int(o[4]))

    idsw = _count_id_switches(hist[0]) + _count_id_switches(hist[1])
    unique_counts = {k: len(set(v)) for k, v in hist.items()}
    return idsw, unique_counts


def _run_occlusion_reid_scenario(variant):
    """
    A pedestrian walks right, disappears behind an occluder for 18 frames,
    stops/reverses slightly behind the occluder (so Kalman constant-velocity
    prediction drifts far away -> IoU == 0 on reappearance), then reappears.
    Returns (id_switches, unique_id_count).
    """
    tr = build_tracker(variant, max_age=30, min_hits=3)
    upper, lower = (25, 30, 230), (220, 180, 20)  # distinct red/cyan outfit
    hist = []

    for f in range(95):
        frame = np.full((360, 640, 3), 100, dtype=np.uint8)
        if f < 30:
            x = 60.0 + 5.0 * f            # reaches x = 205 at f = 29
            visible = True
        elif f < 48:
            # 18 frames occluded; Kalman keeps predicting x -> 205 + 5*18 = 295+
            visible = False
            x = 205.0
        else:
            # Reappears near x = 215 (80+ px behind Kalman prediction -> IoU == 0!)
            x = 215.0 + 3.0 * (f - 48)
            visible = True

        if visible:
            box = np.array([x, 120.0, x + 46.0, 240.0])
            _draw_person(frame, box, upper, lower)
            dets = np.array([[*box, 0.92]], dtype=float)
        else:
            dets = np.zeros((0, 5), dtype=float)

        out = tr.update(dets, frame=frame)
        if visible and len(out) > 0:
            hist.append(int(out[0, 4]))

    return _count_id_switches(hist), len(set(hist))


def test_crossing_person6_beats_person5():
    p5_idsw, p5_u = _run_crossing_scenario("person5")
    p6_idsw, p6_u = _run_crossing_scenario("person6")
    print(f"[Crossing]  Person 5 IDSW={p5_idsw} (unique={p5_u}) | Person 6 IDSW={p6_idsw} (unique={p6_u})")
    assert p6_idsw == 0, f"Person 6 should have 0 IDSW on crossing, got {p6_idsw}"
    assert p6_idsw < p5_idsw, f"Expected Person 6 ({p6_idsw}) < Person 5 ({p5_idsw}) on crossing"
    print("[PASS] Crossing scenario: Person 6 outperforms Person 5")


def test_occlusion_reid_person6_beats_person5():
    p5_idsw, p5_u = _run_occlusion_reid_scenario("person5")
    p6_idsw, p6_u = _run_occlusion_reid_scenario("person6")
    print(f"[Occlusion] Person 5 IDSW={p5_idsw} (unique={p5_u}) | Person 6 IDSW={p6_idsw} (unique={p6_u})")
    assert p6_idsw == 0 and p6_u == 1, f"Person 6 should keep 1 ID after occlusion, got unique={p6_u}"
    assert p6_idsw < p5_idsw, f"Expected Person 6 ({p6_idsw}) < Person 5 ({p5_idsw}) on occlusion"
    print("[PASS] Occlusion/Re-ID scenario: Person 6 outperforms Person 5")


def test_all_variants_smoke():
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    box = np.array([50.0, 50.0, 90.0, 150.0])
    _draw_person(frame, box, (20, 20, 220), (220, 20, 20))
    for v in TRACKER_VARIANTS:
        tr = build_tracker(v, max_age=20, min_hits=2)
        for _ in range(5):
            out = tr.update(np.array([[*box, 0.9]]), frame=frame)
        assert len(out) == 1, f"Variant {v} failed to confirm track"
    print(f"[PASS] All tracker variants smoke-tested: {TRACKER_VARIANTS}")


if __name__ == "__main__":
    test_appearance_descriptor()
    test_associate_fused_unit()
    test_associate_reid_unit()
    test_crossing_person6_beats_person5()
    test_occlusion_reid_person6_beats_person5()
    test_all_variants_smoke()
    print("\nALL PERSON 6 ASSOCIATION TESTS PASSED!")
