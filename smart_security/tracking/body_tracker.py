"""Kalman + ByteTrack-style multi-person (BODY box) tracker for Smart Security.

Pure numpy / scipy. One BodyTracker per camera (camera workers never share one).

What it does:
  * persistent camera-local track IDs (1, 2, 3 ... never reused while the worker runs);
  * a constant-velocity Kalman filter per track (state cx, cy, aspect, h + velocities,
    time based - dt in seconds, so it works at any detector rate);
  * ByteTrack association: high-score detections first (IoU, optionally fused with an
    appearance embedding the way BoT-SORT does), then LOW-score detections for the
    remaining tracks (a half-occluded person still keeps their track), then new tracks;
  * tentative -> confirmed after `min_hits`; confirmed -> lost when unmatched (the box is
    still PREDICTED for `max_predict_seconds`, flagged predicted=True); removed after
    `max_lost_seconds`;
  * boxes_at(t) gives every confirmed track's box at any time t between detector runs
    (Kalman prediction + optional light display smoothing).

What it does NOT do: identity. A track ID never names anyone - the identity layer in
app.py attaches names only from face / feature evidence. Face boxes are not tracked
here; this is the full-body box only.
"""
from dataclasses import dataclass, asdict, fields
import math

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover - scipy is in requirements; greedy fallback otherwise
    linear_sum_assignment = None


# --------------------------------------------------------------------------- config
@dataclass
class TrackerConfig:
    high_thresh: float = 0.45        # detections at/above: first association stage
    low_thresh: float = 0.15         # between low and high: second stage only (occluded people)
    new_track_thresh: float = 0.50   # an unmatched detection must reach this to start a track
    match_iou: float = 0.20          # stage 1 gate (IoU at least this, or appearance - see below)
    low_match_iou: float = 0.45      # stage 2 gate (low-score detections need a clear overlap)
    tentative_match_iou: float = 0.30
    min_hits: int = 2                # detections before a track is confirmed (shown)
    max_predict_seconds: float = 1.0 # a lost track's predicted box is shown this long
    max_lost_seconds: float = 3.0    # then kept invisible (for re-association) until this
    duplicate_iou: float = 0.85      # two tracks this overlapped: the younger one is dropped
    appearance_weight: float = 1.0   # 0 = IoU only; >0 = BoT-SORT-style min(iou_cost, emb_cost)
    appearance_gate: float = 0.35    # embedding cost (1 - cosine) above this never helps
    proximity_gate: float = 0.20     # ...and only for boxes overlapping at least this much
    smooth_tau: float = 0.20         # display smoothing time constant (s); 0 = off. The detector runs only
                                     # 3-5 times a second: shorter values let the box jump at every run
    deadband: float = 0.01           # display: centre moves < this x box height are ignored
    min_box_h: float = 20.0          # ignore detections shorter than this (px)
    # Fast movers: a detection that does not overlap its track's predicted box (the person
    # moved further than the prediction) is still matched when its centre is within this
    # many box heights - instead of starting a second box around the same person.
    fast_match_dist: float = 1.0
    fast_match_min_sim: float = 0.45  # ...and its clothes don't clearly differ (when known)
    ghost_iou: float = 0.45          # a lost (predicted) box this overlapped with a live one = a ghost
    draw_ghost_iou: float = 0.20     # ...and is not DRAWN when it overlaps a live box even this much
    dup_det_iou: float = 0.60        # an unmatched detection this overlapped with a matched track = duplicate
    # Re-entry: a person who leaves and comes back within reentry_seconds gets their OLD
    # track ID back when their clothing embedding matches at least reentry_sim.
    reentry_seconds: float = 60.0
    reentry_sim: float = 0.70
    reentry_margin: float = 0.08     # ...and beat every other remembered person by this much
    edge_margin: float = 0.02        # a box this close (x frame size) to the border = walking out
    embed_interval: float = 1.0      # refresh each track's clothing embedding this often (s)

    @classmethod
    def from_settings(cls, get):
        """Build from a settings getter get(key, default) -> str (keys "trk_<field>")."""
        cfg = cls()
        for f in fields(cls):
            raw = get("trk_" + f.name, None)
            if raw in (None, ""):
                continue
            try:
                setattr(cfg, f.name, int(raw) if f.type in (int, "int") else float(raw))
            except (TypeError, ValueError):
                pass
        return cfg

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- Kalman
class KalmanXYAH:
    """Constant-velocity Kalman filter on (cx, cy, aspect=w/h, h). Noise scales with
    the box height (as in SORT/ByteTrack) and with dt, so velocities are px / second."""
    STD_POS = 1.0 / 20.0
    STD_VEL = 1.0 / 160.0
    REF_FPS = 30.0   # noise levels are tuned per 1/30 s step

    def initiate(self, xyah):
        mean = np.r_[xyah, np.zeros(4)].astype(np.float64)
        h = xyah[3]
        std = [2 * self.STD_POS * h, 2 * self.STD_POS * h, 1e-2, 2 * self.STD_POS * h,
               10 * self.STD_VEL * h * self.REF_FPS, 10 * self.STD_VEL * h * self.REF_FPS,
               1e-5 * self.REF_FPS, 10 * self.STD_VEL * h * self.REF_FPS]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov, dt):
        if dt <= 0:
            return mean, cov
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        h = max(1.0, mean[3])
        steps = dt * self.REF_FPS
        q = np.square([self.STD_POS * h, self.STD_POS * h, 1e-2, self.STD_POS * h,
                       self.STD_VEL * h * self.REF_FPS, self.STD_VEL * h * self.REF_FPS,
                       1e-5 * self.REF_FPS, self.STD_VEL * h * self.REF_FPS]) * steps
        mean = F @ mean
        cov = F @ cov @ F.T + np.diag(q)
        return mean, cov

    def update(self, mean, cov, xyah, score=1.0):
        h = max(1.0, mean[3])
        # A low-confidence detection is trusted less (ByteTrack's NSA-style scaling).
        conf_scale = 1.0 + 2.0 * (1.0 - max(0.0, min(1.0, score)))
        r = np.square([self.STD_POS * h, self.STD_POS * h, 1e-1, self.STD_POS * h]) * conf_scale
        H = np.eye(4, 8)
        S = H @ cov @ H.T + np.diag(r)
        K = cov @ H.T @ np.linalg.inv(S)
        mean = mean + K @ (np.asarray(xyah, dtype=np.float64) - H @ mean)
        cov = (np.eye(8) - K @ H) @ cov
        return mean, cov


def box_to_xyah(b):
    w, h = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    return np.array([b[0] + w / 2.0, b[1] + h / 2.0, w / h, h], dtype=np.float64)


def xyah_to_box(m):
    h = max(1.0, float(m[3]))
    w = max(1.0, float(m[2]) * h)
    return np.array([m[0] - w / 2.0, m[1] - h / 2.0, m[0] + w / 2.0, m[1] + h / 2.0])


def same_person_boxes(a, b, contain=0.80, head_tol=0.15):
    """Two boxes that are the SAME person seen twice by the detector: the smaller box is
    mostly inside the bigger one AND their tops (head) are at about the same height -
    e.g. a whole-body box and an upper-body box of one person. A person standing BEHIND
    someone has their head at another height, so they are not merged."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    if ix * iy / min(area_a, area_b) < contain:
        return False
    h = max(a[3] - a[1], b[3] - b[1])
    return abs(a[1] - b[1]) <= head_tol * h


def iou_matrix(a, b):
    """IoU between every box in a [N,4] and b [M,4] (x1,y1,x2,y2)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-9, area_a[:, None] + area_b[None, :] - inter)


def _assign(cost, max_cost):
    """Min-cost assignment with a gate. Returns (matches, unmatched_rows, unmatched_cols).

    Every track (row) and every detection (column) may also stay UNMATCHED, at max_cost / 2 each
    (lapjv's extend_cost + cost_limit, as ByteTrack uses it). The old version replaced gated pairs
    with one flat penalty, which made the solver maximise the NUMBER of matches first: with people
    close together it chose three poor pairs (0.69 + 0.64 + 0.38) over two near-perfect ones
    (0.04 + 0.15) - a neighbour's track took a person's box, the real owner went unmatched, and
    the ID jumped to the wrong person or vanished (Entrance camera, 2026-11-28)."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    if linear_sum_assignment is not None:
        big = 1e9
        half = max_cost / 2.0
        ext = np.full((n + m, m + n), big)
        c = np.asarray(cost, dtype=np.float64)
        ext[:n, :m] = np.where(c <= max_cost, c, big)
        ext[:n, m:] = np.where(np.eye(n, dtype=bool), half, big)   # track i stays unmatched
        ext[n:, :m] = np.where(np.eye(m, dtype=bool), half, big)   # detection j stays unmatched
        ext[n:, m:] = 0.0
        rows, cols = linear_sum_assignment(ext)
        matches = [(r, c_) for r, c_ in zip(rows, cols) if r < n and c_ < m and cost[r, c_] <= max_cost]
    else:
        matches, used_r, used_c = [], set(), set()
        for idx in np.argsort(cost, axis=None):
            r, c = divmod(int(idx), m)
            if r in used_r or c in used_c or cost[r, c] > max_cost:
                continue
            matches.append((r, c)); used_r.add(r); used_c.add(c)
    mr = {r for r, _ in matches}; mc = {c for _, c in matches}
    return matches, [r for r in range(n) if r not in mr], [c for c in range(m) if c not in mc]


# --------------------------------------------------------------------------- tracks
TENTATIVE, CONFIRMED, LOST, REMOVED = "tentative", "confirmed", "lost", "removed"


class BodyTrack:
    __slots__ = ("track_id", "state", "mean", "cov", "t", "last_update", "start", "hits",
                 "score", "det", "mask", "embedding", "matched_now", "disp", "disp_t", "data",
                 "src", "emb_t", "reacq_t")

    def __init__(self, track_id, det, t, kf):
        self.track_id = track_id
        self.mean, self.cov = kf.initiate(box_to_xyah(det["box"]))
        self.t = self.last_update = self.start = t
        self.state = TENTATIVE
        self.hits = 1
        self.score = det["score"]
        self.det = det["box"]
        self.mask = det.get("mask")
        self.embedding = _unit(det.get("embedding"))
        self.src = det.get("src")
        self.emb_t = -1e9
        self.reacq_t = -1e9   # last time this ID was handed to a body after a break (see boxes_at)
        self.matched_now = True
        self.disp = None
        self.disp_t = t
        self.data = {}   # free slot for the caller (identity layer etc.) - never read here

    def predict_to(self, t, kf):
        if t > self.t:
            if self.state != CONFIRMED or not self.matched_now:
                # No detection backing it: a person doesn't grow/shrink while hidden -
                # freeze size change (a collapsing height made boxes shrink to 1 px and fly).
                self.mean[6] = self.mean[7] = 0.0
            self.mean, self.cov = kf.predict(self.mean, self.cov, t - self.t)
            self.t = t
            # Keep the size close to the last real detection.
            dh = max(1.0, self.det[3] - self.det[1])
            dw = max(1.0, self.det[2] - self.det[0])
            self.mean[3] = min(max(self.mean[3], 0.7 * dh), 1.4 * dh)
            self.mean[2] = min(max(self.mean[2], 0.7 * dw / dh), 1.4 * dw / dh)

    def box(self):
        return xyah_to_box(self.mean)


def _unit(v):
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else None


# --------------------------------------------------------------------------- tracker
class BodyTracker:
    def __init__(self, config=None):
        self.cfg = config or TrackerConfig()
        self.kf = KalmanXYAH()
        self.tracks = []
        self._next_id = 1
        # Recently gone people: [{"track_id", "embedding", "gone_at"}] - kept reentry_seconds.
        self.memory = []
        self.stats = {"updates": 0, "created": 0, "removed": 0, "recovered_low": 0,
                      "fast_matched": 0, "reentered": 0, "ghosts_removed": 0, "dup_dets": 0}

    def set_config(self, config):
        self.cfg = config

    # ---- one detector run -------------------------------------------------
    def update(self, detections, t, embed_fn=None, frame_wh=None):
        """detections: [{"x1","y1","x2","y2","score", "mask"?, "embedding"?}] at time t (s).
        embed_fn(detection_dict) -> clothing embedding or None; optional, called lazily
        (fast-move checks, re-entry, and once per embed_interval per track).
        Returns the confirmed tracks (BodyTrack objects) after the update."""
        cfg = self.cfg
        self.frame_wh = frame_wh
        self.stats["updates"] += 1
        dets = []
        for d in detections or []:
            box = np.array([d["x1"], d["y1"], d["x2"], d["y2"]], dtype=np.float64)
            if box[3] - box[1] < cfg.min_box_h:
                continue
            dets.append({"box": box, "score": float(d.get("score", 1.0)), "mask": d.get("mask"),
                         "embedding": d.get("embedding"), "src": d})
        for tr in self.tracks:
            tr.predict_to(t, self.kf)
            tr.matched_now = False
        high = [d for d in dets if d["score"] >= cfg.high_thresh]
        low = [d for d in dets if cfg.low_thresh <= d["score"] < cfg.high_thresh]

        active = [tr for tr in self.tracks if tr.state in (CONFIRMED, LOST)]
        tentative = [tr for tr in self.tracks if tr.state == TENTATIVE]

        # Stage 1: confirmed + lost tracks vs high-score detections (IoU [+ appearance]).
        cost = self._cost(active, high, use_appearance=True)
        # A track that has been lost for a while is only picked up again by a body whose
        # clothes don't clearly differ: someone else stepping into the spot where a person
        # left (doorway, frame edge) gets a NEW ID, not theirs.
        if embed_fn is not None:
            for i, tr in enumerate(active):
                if tr.state != LOST or t - tr.last_update <= 0.7 or tr.embedding is None:
                    continue
                for j, d in enumerate(high):
                    if cost[i, j] > 1.0 - cfg.match_iou:
                        continue
                    e = self._det_embedding(d, embed_fn)
                    if e is not None and float(np.dot(tr.embedding, e)) < cfg.fast_match_min_sim:
                        cost[i, j] = 1.0
        m1, um_tracks, um_high = _assign(cost, 1.0 - cfg.match_iou)
        for ti, di in m1:
            self._apply(active[ti], high[di], t)

        # Stage 1b: fast movers - no overlap with the prediction, but close by.
        rem_t = [active[i] for i in um_tracks if not (active[i].state == LOST and self._at_edge(active[i].det))]
        rem_d = [high[i] for i in um_high]
        cost = self._motion_cost(rem_t, rem_d, embed_fn)
        m1b, um_t_idx, um_d_idx = _assign(cost, cfg.fast_match_dist)
        for ti, di in m1b:
            was_lost = rem_t[ti].state == LOST
            self._apply(rem_t[ti], rem_d[di], t)
            if was_lost:
                rem_t[ti].reacq_t = t   # matched by position after a break - identity must be re-proved
            self.stats["fast_matched"] += 1
        matched_ids = {id(rem_t[ti]) for ti, _ in m1b}
        um_tracks = [i for i in um_tracks if id(active[i]) not in matched_ids]
        taken = {id(rem_d[di]) for _, di in m1b}
        um_high = [i for i in um_high if id(high[i]) not in taken]

        # Stage 2: still-unmatched CONFIRMED tracks vs low-score detections (IoU only).
        remain = [active[i] for i in um_tracks if active[i].state == CONFIRMED]
        cost = self._cost(remain, low, use_appearance=False)
        m2, _, _ = _assign(cost, 1.0 - cfg.low_match_iou)
        for ti, di in m2:
            self._apply(remain[ti], low[di], t)
            self.stats["recovered_low"] += 1

        # Stage 3: tentative tracks vs the high detections nobody took.
        left_high = [high[i] for i in um_high]
        cost = self._cost(tentative, left_high, use_appearance=False)
        m3, um_tent, um_left = _assign(cost, 1.0 - cfg.tentative_match_iou)
        for ti, di in m3:
            self._apply(tentative[ti], left_high[di], t)
        # A fast walker's 2nd detection may not overlap the 1st (thin box, low detector rate):
        # confirm by a nearby centre of about the same size instead - otherwise they never get a box.
        if um_tent and um_left:
            def _cxh(b):
                return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, max(1.0, b[3] - b[1])
            pairs = []
            for a in um_tent:
                ax, ay, ah = _cxh(tentative[a].det)
                for b in um_left:
                    bx, by, bh = _cxh(left_high[b]["box"])
                    d = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / ah
                    if d <= cfg.fast_match_dist and 0.75 <= bh / ah <= 1.33:
                        pairs.append((d, a, b))
            used_a, used_b = set(), set()
            for d, a, b in sorted(pairs):
                if a in used_a or b in used_b:
                    continue
                used_a.add(a); used_b.add(b)
                self._apply(tentative[a], left_high[b], t)
            um_tent = [a for a in um_tent if a not in used_a]
            um_left = [b for b in um_left if b not in used_b]
        for i in um_tent:
            tentative[i].state = REMOVED   # a one-off detection: never shown

        # Unmatched confirmed -> lost; lost too long -> removed (remembered for re-entry).
        for tr in self.tracks:
            if tr.state == CONFIRMED and not tr.matched_now:
                tr.state = LOST
            if tr.state == LOST and t - tr.last_update > cfg.max_lost_seconds:
                tr.state = REMOVED
                self._remember(tr, t)
        self.memory = [m for m in self.memory if t - m["gone_at"] <= cfg.reentry_seconds]

        # New tracks from confident detections that matched nothing.
        matched_boxes = [tr.det for tr in self.tracks if tr.matched_now and tr.state == CONFIRMED]
        for i in um_left:
            d = left_high[i]
            if d["score"] < cfg.new_track_thresh:
                continue
            if matched_boxes and (iou_matrix(d["box"][None, :], np.array(matched_boxes)).max() >= cfg.dup_det_iou
                                  or any(same_person_boxes(d["box"], mb) for mb in matched_boxes)):
                self.stats["dup_dets"] += 1   # a second detection of someone already tracked
                continue
            # Someone we saw a moment ago (lost) or within reentry_seconds (gone): same ID.
            back = self._reentry(d, t, embed_fn)
            if back is not None:
                continue
            tr = BodyTrack(self._next_id, d, t, self.kf)
            self._next_id += 1
            d["src"]["track_id"] = tr.track_id
            if cfg.min_hits <= 1:
                tr.state = CONFIRMED
            self.tracks.append(tr)
            self.stats["created"] += 1

        self._remove_duplicates(t)
        self._refresh_embeddings(t, embed_fn, dets)
        before = len(self.tracks)
        self.tracks = [tr for tr in self.tracks if tr.state != REMOVED]
        self.stats["removed"] += before - len(self.tracks)
        return [tr for tr in self.tracks if tr.state == CONFIRMED]

    def _apply(self, tr, d, t):
        if tr.state == LOST and t - tr.last_update > 0.7:
            tr.reacq_t = t   # picked up again after a real break: identity must be re-proved
        tr.mean, tr.cov = self.kf.update(tr.mean, tr.cov, box_to_xyah(d["box"]), d["score"])
        tr.last_update = t
        tr.hits += 1
        tr.score = d["score"]
        tr.det = d["box"]
        tr.src = d.get("src")
        tr.mask = d.get("mask")   # this detection's own mask (None when it has none)
        tr.matched_now = True
        if d.get("embedding") is not None:
            e = _unit(d["embedding"])
            if e is not None:
                tr.embedding = e if tr.embedding is None else _unit(0.9 * tr.embedding + 0.1 * e)
        if tr.state == LOST or (tr.state == TENTATIVE and tr.hits >= self.cfg.min_hits):
            tr.state = CONFIRMED
        d["src"]["track_id"] = tr.track_id

    def _cost(self, tracks, dets, use_appearance):
        if not tracks or not dets:
            return np.zeros((len(tracks), len(dets)))
        iou = iou_matrix(np.array([tr.box() for tr in tracks]), np.array([d["box"] for d in dets]))
        cost = 1.0 - iou
        cfg = self.cfg
        if use_appearance and cfg.appearance_weight > 0:
            emb_t = [tr.embedding for tr in tracks]
            emb_d = [_unit(d.get("embedding")) for d in dets]
            if any(e is not None for e in emb_t) and any(e is not None for e in emb_d):
                emb = np.ones_like(cost)
                for i, et in enumerate(emb_t):
                    if et is None:
                        continue
                    for j, ed in enumerate(emb_d):
                        if ed is not None:
                            emb[i, j] = 1.0 - float(np.dot(et, ed))
                emb = emb * cfg.appearance_weight
                emb[emb > cfg.appearance_gate] = 1.0
                emb[iou < cfg.proximity_gate] = 1.0   # appearance only between nearby boxes
                cost = np.minimum(cost, emb)
        return cost

    def _remove_duplicates(self, t):
        live = [tr for tr in self.tracks if tr.state in (CONFIRMED, LOST)]
        if len(live) < 2:
            return
        iou = iou_matrix(np.array([tr.box() for tr in live]), np.array([tr.box() for tr in live]))
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                a, b = live[i], live[j]
                if a.state == REMOVED or b.state == REMOVED:
                    continue
                if a.matched_now and b.matched_now:
                    # Two real detections are two people (crossing) - unless one box sits inside
                    # the other with the head at the same height: one person detected twice.
                    if not same_person_boxes(a.box(), b.box()):
                        continue
                    loser, winner = (a, b) if a.start > b.start else (b, a)   # keep the older ID
                    loser.state = REMOVED
                    self.stats["ghosts_removed"] += 1
                    continue
                # One of them is only a prediction: a ghost box left behind by a fast mover
                # when it overlaps the live one this much (lower bar than two predictions).
                gate = self.cfg.ghost_iou if (a.matched_now or b.matched_now) else self.cfg.duplicate_iou
                if iou[i, j] < gate:
                    continue
                # Keep the one seen by the detector most recently; on a tie, the older track.
                key = lambda tr: (tr.matched_now, -tr.start)
                loser, winner = (a, b) if key(a) < key(b) else (b, a)
                loser.state = REMOVED
                self.stats["ghosts_removed"] += 1
                # A real person hidden behind another is remembered (re-entry); a ghost of
                # the winner itself (same clothes) is not, or it would steal their ID later.
                same = (loser.embedding is not None and winner.embedding is not None
                        and float(np.dot(loser.embedding, winner.embedding)) >= self.cfg.reentry_sim)
                if not same:
                    self._remember(loser, t)

    # ---- fast movers / re-entry ---------------------------------------------
    def _motion_cost(self, tracks, dets, embed_fn):
        """Centre distance in box heights (inf when sizes or clothes clearly differ)."""
        cost = np.full((len(tracks), len(dets)), np.inf)
        if not tracks or not dets:
            return cost
        cfg = self.cfg
        for i, tr in enumerate(tracks):
            pb = tr.box()
            ph = max(1.0, pb[3] - pb[1])
            pc = ((pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0)
            for j, d in enumerate(dets):
                b = d["box"]
                h = max(1.0, b[3] - b[1])
                if not (0.5 <= h / ph <= 2.0):
                    continue
                dist = math.hypot((b[0] + b[2]) / 2.0 - pc[0], (b[1] + b[3]) / 2.0 - pc[1]) / max(ph, h)
                if dist > cfg.fast_match_dist:
                    continue
                if tr.embedding is not None and embed_fn is not None:
                    e = self._det_embedding(d, embed_fn)
                    if e is not None and float(np.dot(tr.embedding, e)) < cfg.fast_match_min_sim:
                        continue   # different clothes: someone else who happens to be near
                cost[i, j] = dist
        return cost

    def _at_edge(self, box):
        if not self.__dict__.get("frame_wh"):
            return False
        w, h = self.frame_wh
        mx, my = self.cfg.edge_margin * w, self.cfg.edge_margin * h
        return box[0] <= mx or box[1] <= my or box[2] >= w - mx or box[3] >= h - my

    def _det_embedding(self, d, embed_fn):
        if "emb_cache" not in d:
            e = None
            if embed_fn is not None:
                try:
                    e = _unit(embed_fn(d["src"]))
                except Exception:
                    e = None
            d["emb_cache"] = e
            if e is not None and d.get("embedding") is None:
                d["embedding"] = e
        return d["emb_cache"]

    def _remember(self, tr, t):
        if tr.embedding is None or tr.hits < 3:
            return
        self.memory = [m for m in self.memory if m["track_id"] != tr.track_id]
        self.memory.append({"track_id": tr.track_id, "embedding": tr.embedding, "gone_at": t})

    def _reentry(self, d, t, embed_fn):
        """Give detection d the ID of a lost track or recently gone person whose clothes
        match it. Returns the (revived / recreated) track, or None."""
        cfg = self.cfg
        lost = [tr for tr in self.tracks if tr.state == LOST and not tr.matched_now and tr.embedding is not None]
        if not lost and not self.memory:
            return None
        e = self._det_embedding(d, embed_fn)
        if e is None:
            return None
        live_ids = {tr.track_id for tr in self.tracks if tr.state != REMOVED}
        scored = [(float(np.dot(tr.embedding, e)), ("lost", tr)) for tr in lost]
        scored += [(float(np.dot(m["embedding"], e)), ("memory", m)) for m in self.memory
                   if m["track_id"] not in live_ids]
        if not scored:
            return None
        scored.sort(key=lambda x: x[0], reverse=True)
        best_sim, best = scored[0]
        if best_sim < cfg.reentry_sim:
            return None
        if len(scored) > 1 and best_sim - scored[1][0] < cfg.reentry_margin:
            return None   # could be either of two people - start a new ID instead of guessing
        kind, obj = best
        if kind == "lost":
            tr = obj
            tr.mean, tr.cov = self.kf.initiate(box_to_xyah(d["box"]))   # jumped: restart the motion model
            tr.t = t
            tr.disp = None
            self._apply(tr, d, t)
        else:
            self.memory.remove(obj)
            tr = BodyTrack(obj["track_id"], d, t, self.kf)
            tr.embedding = _unit(0.7 * obj["embedding"] + 0.3 * e)
            tr.emb_t = t
            tr.hits = self.cfg.min_hits
            tr.state = CONFIRMED          # a known person returning - show them at once
            d["src"]["track_id"] = tr.track_id
            self.tracks.append(tr)
        tr.reacq_t = t   # the ID came back by clothes alone - the caller re-proves the identity
        self.stats["reentered"] += 1
        return tr

    def _refresh_embeddings(self, t, embed_fn, dets):
        """Keep each confirmed track's clothing embedding current (for fast-move checks
        and re-entry). Skipped while the box overlaps another detection (mixed people)."""
        if embed_fn is None:
            return
        boxes = np.array([d["box"] for d in dets]) if dets else np.zeros((0, 4))
        for tr in self.tracks:
            if tr.state != CONFIRMED or not tr.matched_now or tr.src is None:
                continue
            if t - tr.emb_t < self.cfg.embed_interval:
                continue
            tr.emb_t = t
            if len(boxes) > 1:
                ov = iou_matrix(tr.det[None, :], boxes)[0]
                if (ov >= 0.15).sum() > 1:
                    continue
            try:
                e = _unit(embed_fn(tr.src))
            except Exception:
                e = None
            if e is not None:
                tr.embedding = e if tr.embedding is None else _unit(0.8 * tr.embedding + 0.2 * e)

    # ---- every drawn frame -------------------------------------------------
    def boxes_at(self, t):
        """[{track_id, x1..y2 (smoothed display box), det_box, predicted, state, score,
        age, since_update, mask}] for every track that should be visible at time t."""
        cfg = self.cfg
        out = []
        live_boxes = [tr.box() for tr in self.tracks if tr.state == CONFIRMED and tr.matched_now]
        for tr in self.tracks:
            if tr.state not in (CONFIRMED, LOST):
                continue
            since = t - tr.last_update
            if tr.state == LOST and since > cfg.max_predict_seconds:
                continue
            if tr.state == LOST and live_boxes:
                # A predicted box sitting on (or next to) someone being tracked right now is a
                # ghost (the person moved on faster than the prediction) - don't draw it.
                if (iou_matrix(tr.box()[None, :], np.array(live_boxes)).max() >= cfg.draw_ghost_iou
                        or any(same_person_boxes(tr.box(), lb) for lb in live_boxes)):
                    continue
            tr.predict_to(t, self.kf)
            target = tr.box()
            box = self._display(tr, target, t)
            # "predicted" = the detector did NOT see this body in its latest run (box is only the
            # Kalman prediction). It used to be `since > 1e-6 or ...`, which is True on every drawn
            # frame (drawing always happens a few ms after the update) - so everything gated on
            # "not predicted" (IN/OUT crossings, faceless events, clothes checks) never ran.
            predicted = not tr.matched_now
            out.append({"track_id": tr.track_id,
                        "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]),
                        "det_box": [float(v) for v in tr.det],
                        "predicted": bool(predicted), "state": tr.state, "score": tr.score,
                        "age": t - tr.start, "since_update": since, "reacquired_t": tr.reacq_t,
                        "mask": tr.mask if not predicted else None})
        return out

    def _display(self, tr, target, t):
        cfg = self.cfg
        if tr.disp is None or cfg.smooth_tau <= 0:
            tr.disp, tr.disp_t = target.copy(), t
            return target
        dt = max(0.0, min(0.5, t - tr.disp_t))
        tr.disp_t = t
        h = max(1.0, target[3] - target[1])
        move = np.abs((target[:2] + target[2:]) / 2 - (tr.disp[:2] + tr.disp[2:]) / 2).max() / h
        if move > 1.0:
            tr.disp = target.copy()                 # re-associated far away: no slow glide
        elif move >= cfg.deadband or abs((target[3] - target[1]) - (tr.disp[3] - tr.disp[1])) / h > 0.03:
            a = 1.0 - math.exp(-dt / cfg.smooth_tau) if dt > 0 else 0.0
            tr.disp = tr.disp + a * (target - tr.disp)
        return tr.disp.copy()

    def active_ids(self):
        return [tr.track_id for tr in self.tracks if tr.state in (CONFIRMED, LOST)]
