"""Sanity test: 3 people walking, one disappears for 15 frames (occlusion) and returns -> must keep same ID."""
import numpy as np
from tracker import PersonTracker

rng = np.random.RandomState(0)
tr = PersonTracker(max_age=30, min_hits=3)
ids_seen = {0: set(), 1: set(), 2: set()}
for f in range(100):
    dets = []
    for k, (x0, y0, vx) in enumerate([(50, 200, 3), (400, 220, -2), (200, 150, 1)]):
        if k == 1 and 40 <= f < 55:      # person 1 occluded
            continue
        x, y = x0 + vx * f, y0
        b = [x, y, x + 40, y + 100]
        b = np.array(b) + rng.randn(4) * 1.5
        dets.append([*b, 0.9])
    out = tr.update(np.array(dets))
    for o in out:
        k = int(np.argmin([abs(o[1]-200), abs(o[1]-220), abs(o[1]-150)]))  # people differ in y
        ids_seen[k].add(int(o[4]))
print(ids_seen)
assert all(len(v) == 1 for v in ids_seen.values()), "ID switch!"
print("PASS: every person kept a single ID, including after occlusion")
