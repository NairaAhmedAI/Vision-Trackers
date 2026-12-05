"""
Run the tracker on a MOT17 sequence and draw Track IDs.

Input detections file (MOT format, from Person 2):  frame,-1,x,y,w,h,score,-1,-1,-1
   e.g. MOT17/train/MOT17-02-FRCNN/det/det.txt   (or your YOLO detections saved in same format)

Usage:
  python run_tracking.py --seq MOT17/train/MOT17-02-FRCNN --det det.txt --out out/
Outputs:
  out/<seq>.txt   tracking result in MOT format (for Person 7's evaluation)
  out/<seq>.mp4   video with boxes + IDs + short trails
"""
import argparse, os, glob
import numpy as np, cv2
from tracker import TRACKER_VARIANTS, build_tracker


def load_dets(path):
    d = np.loadtxt(path, delimiter=",")
    if d.ndim == 1:
        d = d.reshape(1, -1)
    by_frame = {}
    for r in d:
        f = int(r[0])
        by_frame.setdefault(f, []).append([r[2], r[3], r[2] + r[4], r[3] + r[5], r[6]])
    return {k: np.array(v) for k, v in by_frame.items()}


def color(i):
    rng = np.random.RandomState(int(i) * 7 + 3)
    return tuple(int(x) for x in rng.randint(50, 255, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="sequence folder containing img1/")
    ap.add_argument("--det", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--tracker", default="person6", choices=list(TRACKER_VARIANTS),
                    help="tracker variant: person5, fused, reid, or person6")
    ap.add_argument("--max_age", type=int, default=30)
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    name = os.path.basename(os.path.normpath(a.seq))
    imgs = sorted(glob.glob(os.path.join(a.seq, "img1", "*.jpg")))
    dets = load_dets(a.det)
    tr = build_tracker(a.tracker, max_age=a.max_age)

    h, w = cv2.imread(imgs[0]).shape[:2]
    vw = cv2.VideoWriter(os.path.join(a.out, name + ".mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    trails, results = {}, []

    for f, p in enumerate(imgs, 1):
        frame = cv2.imread(p)
        out = tr.update(dets.get(f, np.zeros((0, 5))), frame=frame)
        for x1, y1, x2, y2, tid in out:
            tid = int(tid)
            c = color(tid)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
            cv2.putText(frame, f"ID {tid}", (int(x1), max(int(y1) - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
            trails.setdefault(tid, []).append((int((x1 + x2) / 2), int(y2)))
            for p1, p2 in zip(trails[tid][-20:-1], trails[tid][-19:]):
                cv2.line(frame, p1, p2, c, 2)
            results.append(f"{f},{tid},{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f},1,-1,-1,-1")
        cv2.putText(frame, f"Frame {f}  Tracks {len(out)}  [{a.tracker}]", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        vw.write(frame)
    vw.release()
    with open(os.path.join(a.out, name + ".txt"), "w") as fh:
        fh.write("\n".join(results))
    print(f"done [{a.tracker}]:", len(imgs), "frames, unique IDs:", len(trails))


if __name__ == "__main__":
    main()
