"""Synthetic crossing scenarios with exact ground truth, for comparing trackers.

The simulated detector reproduces what the real YOLO11n-seg + OSNet pipeline does in the
audit clips: a person mostly hidden behind someone nearer the camera is not detected (and two
boxes overlapping more than NMS 0.5 never both survive), a partly hidden person gets a
low-score, cut-off box, detections are randomly missed, box edges jitter, and the clothing
embedding of an overlapped crop is a MIX of both people. Similar clothing = embeddings that
share a common component. Detector rate 5 Hz (person_fps=5).

Use: for f, t, dets, gt in run_scenario(name, seed): ...   (dets carry "_emb" for embed_fn)
"""
import math

import numpy as np

W, H = 960, 540
DT = 0.2   # 5 Hz detector


class Person:
    def __init__(self, pid, x, feet_y, vx, h, emb, t0=0.0, t1=1e9, vy=0.0, stops=()):
        self.pid, self.x, self.feet_y, self.vx, self.vy, self.h = pid, x, feet_y, vx, vy, h
        self.emb, self.t0, self.t1, self.stops = emb, t0, t1, stops   # stops: [(t_from, t_to)] standing still

    def box_at(self, t):
        if not (self.t0 <= t <= self.t1):
            return None
        moving = t - self.t0
        for a, b in self.stops:
            if t > a:
                moving -= min(t, b) - a
        x = self.x + self.vx * moving
        y = self.feet_y + self.vy * moving
        w = 0.38 * self.h
        return np.array([x - w / 2, y - self.h, x + w / 2, y])


def _unit(v):
    return v / max(1e-9, np.linalg.norm(v))


def _embeddings(rng, n, similar_groups=()):
    base = [_unit(rng.normal(size=512)) for _ in range(n)]
    for group, share in similar_groups:          # look-alike outfits
        common = _unit(rng.normal(size=512))
        for i in group:
            base[i] = _unit(share * common + (1 - share) * base[i])
    return base


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _iou(a, b):
    i = _inter(a, b)
    return i / max(1e-9, _area(a) + _area(b) - i)


SCENARIOS = {}


def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn


@scenario
def two_cross(rng):
    e = _embeddings(rng, 2)
    return [Person(1, 150, 430, 160, 300, e[0]), Person(2, 810, 410, -160, 290, e[1])], 6.0


@scenario
def three_cross(rng):
    e = _embeddings(rng, 3)
    return [Person(1, 120, 440, 150, 300, e[0]), Person(2, 840, 420, -150, 290, e[1]),
            Person(3, 480, 400, 0, 280, e[2], vy=0, stops=()), ], 6.0


@scenario
def opposite_close(rng):
    e = _embeddings(rng, 2)
    return [Person(1, 150, 425, 170, 300, e[0]), Person(2, 810, 420, -170, 298, e[1])], 6.0


@scenario
def similar_clothes_cross(rng):
    e = _embeddings(rng, 2, similar_groups=[((0, 1), 0.75)])
    return [Person(1, 150, 430, 160, 300, e[0]), Person(2, 810, 415, -160, 295, e[1])], 6.0


@scenario
def partial_occlusion(rng):
    e = _embeddings(rng, 2)
    return [Person(1, 470, 450, 0, 320, e[0]), Person(2, 150, 400, 130, 260, e[1])], 7.0


@scenario
def full_occlusion(rng):
    e = _embeddings(rng, 2)
    return [Person(1, 480, 470, 0, 360, e[0]), Person(2, 200, 400, 110, 250, e[1])], 7.0


@scenario
def missed_detections(rng):
    e = _embeddings(rng, 2)
    return [Person(1, 150, 430, 120, 300, e[0]), Person(2, 820, 380, -110, 250, e[1])], 7.0


@scenario
def enter_leave(rng):
    e = _embeddings(rng, 3)
    return [Person(1, -40, 430, 180, 300, e[0], t0=0.0), Person(2, 1000, 400, -170, 270, e[1], t0=1.5),
            Person(3, -40, 380, 150, 240, e[2], t0=3.0)], 8.0


@scenario
def overtake(rng):
    e = _embeddings(rng, 2)
    return [Person(1, 150, 430, 70, 300, e[0]), Person(2, 40, 425, 200, 298, e[1])], 6.0


@scenario
def stand_together(rng):
    e = _embeddings(rng, 2)
    return [Person(1, 300, 430, 90, 300, e[0], stops=((2.0, 4.0),)),
            Person(2, 700, 420, -90, 295, e[1], stops=((2.0, 4.0),))], 7.0


def run_scenario(name, seed=0, miss_rate=None):
    """Yields (frame, t, detections, gt) at 5 Hz. gt = [(pid, x1, y1, x2, y2)] (full boxes,
    including hidden people - standard MOT ground truth)."""
    rng = np.random.default_rng(seed)
    people, dur = SCENARIOS[name](rng)
    miss = (0.15 if name == "missed_detections" else 0.03) if miss_rate is None else miss_rate
    f = 0
    t = 0.0
    while t <= dur + 1e-9:
        f += 1
        boxes = {}
        for p in people:
            b = p.box_at(t)
            if b is None:
                continue
            vis = _area(np.clip(b, [0, 0, 0, 0], [W, H, W, H])) / max(1e-9, _area(b))
            if vis < 0.5:
                continue   # mostly outside the frame
            boxes[p.pid] = (p, np.clip(b, 0, [W, H, W, H]))
        gt = [(pid, *[float(v) for v in b]) for pid, (p, b) in boxes.items()]
        dets = []
        for pid, (p, b) in boxes.items():
            fronts = [(q, qb) for qid, (q, qb) in boxes.items() if qid != pid and q.feet_y + 0.0 > p.feet_y + 0.0
                      and _inter(b, qb) > 0]
            occl = max((_inter(b, qb) / _area(b) for q, qb in fronts), default=0.0)
            if occl >= 0.65 or any(_iou(b, qb) > 0.5 for q, qb in fronts):
                continue                       # hidden / suppressed by NMS (front person kept)
            if rng.random() < miss:
                continue
            box = b.copy()
            score = float(rng.uniform(0.55, 0.92))
            if occl >= 0.25:
                score = float(rng.uniform(0.18, 0.42))   # partly hidden: low score, cut-off box
                q, qb = max(fronts, key=lambda x: _inter(b, x[1]))
                if (qb[0] + qb[2]) / 2 > (b[0] + b[2]) / 2:
                    box[2] = max(box[0] + 0.3 * (b[2] - b[0]), qb[0] + 0.15 * (qb[2] - qb[0]))
                else:
                    box[0] = min(box[2] - 0.3 * (b[2] - b[0]), qb[2] - 0.15 * (qb[2] - qb[0]))
            hgt = box[3] - box[1]
            box = box + rng.normal(0, 0.015 * hgt, 4)
            emb = p.emb + rng.normal(0, 0.55 / math.sqrt(512), 512)
            if fronts and occl > 0.10:
                q, qb = max(fronts, key=lambda x: _inter(b, x[1]))
                emb = (1 - occl) * emb + occl * 1.4 * q.emb        # crop contains the other person
            dets.append({"x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]),
                         "score": score, "_emb": _unit(emb)})
        rng.shuffle(dets)
        yield f, t, dets, gt
        t = round(t + DT, 6)


def embed_fn(det):
    """Stand-in for OSNet: the simulated clothing vector of the detection."""
    return det.get("_emb")
