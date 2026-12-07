"""Occlusion-aware, appearance-assisted body tracker (engine "kalman2").

Same interface as body_tracker.BodyTracker (update / boxes_at / set_config / active_ids), so
app.py can switch engines with the "Person Box Tracker" setting and switch back at any time.
Reuses body_tracker's Kalman filter, box helpers and config fields.

What changed against body_tracker (each fixes a cause found in the audit):
  * every detection gets its OSNet embedding (4 ms each) - the old tracker matched on IoU
    alone most of the time, because embeddings were only computed on demand;
  * association cost = w_motion * Mahalanobis-gated motion + w_iou * (1 - IoU)
    + w_app * appearance, with hard gates (motion, size, clearly different clothes) before the
    Hungarian assignment - the old cost min(IoU cost, appearance cost) let appearance only
    LOWER a cost, never veto a wrong pair;
  * swap check: if exchanging two matched detections costs nearly the same, the match is
    ambiguous (crossing with no evidence) - both tracks keep predicting instead of guessing;
    a small margin = UNCERTAIN: ID kept, appearance not learned;
  * a per-track gallery of clean samples (tracking/appearance.py) instead of one running
    average that every overlapped crop was blended into;
  * OCCLUDED state: a track lost while overlapping a person it was seen NEXT TO is a hidden
    person, kept (and drawn dashed) for occluded_seconds - the old tracker deleted it as a
    "ghost" and the person came back with a new ID;
  * recovery of occluded / lost tracks needs motion gating plus clothes evidence, so an old
    track cannot claim a new person.
"""
from dataclasses import dataclass
import math

import numpy as np

from smart_security.tracking.body_tracker import (TrackerConfig, KalmanXYAH, box_to_xyah, xyah_to_box, iou_matrix,
                          same_person_boxes, _assign)
from .appearance import Gallery, unit

TENTATIVE, CONFIRMED, OCCLUDED, LOST, REMOVED = "tentative", "confirmed", "occluded", "lost", "removed"
# Shown (debug / track_state) but not separate internal states:
UNCERTAIN, RECOVERED = "uncertain", "recovered"
INF = float("inf")


@dataclass
class TrackerV2Config(TrackerConfig):
    w_motion: float = 0.30            # association cost weights (normalised by the weights in use)
    w_iou: float = 0.30
    w_app: float = 0.40
    gate_chi2: float = 13.8           # Mahalanobis gate on the box centre (2 dof, 99.9 %)
    max_cost: float = 0.70            # a pair costing more is never matched
    app_high: float = 0.85            # cosine at/above: appearance cost 0
    app_low: float = 0.25             # cosine at/below: appearance cost 1
    app_veto: float = 0.30            # clean crop, gallery >= 2 samples, cosine below: impossible pair
    swap_low: float = 0.04            # exchanging two matches costs less than this more: ambiguous
    swap_high: float = 0.12           # ...less than this more: UNCERTAIN (ID kept, nothing learned)
    stage1_window: float = 1.0        # tracks unmatched longer than this go to the recovery stage
    mixed_iou: float = 0.15           # a detection overlapping another this much has a mixed crop
    low_match_iou2: float = 0.30      # stage 2 (low-score boxes): IoU needed with the prediction
    recover_sim: float = 0.55         # recovery of an occluded / lost track: clothes at least this
    recover_margin: float = 0.05      # ...and better than the next candidate by this
    occluded_seconds: float = 4.0     # a hidden person's track is kept this long
    occluded_draw_seconds: float = 2.0  # ...and drawn (dashed) this long
    recovered_hold: float = 1.0       # "recovered" label shown this long after recovery
    coexist_runs: int = 2             # seen side by side this many runs = two different people
    min_emb_h: float = 48.0           # no embedding for smaller boxes (unreliable)
    gallery_size: int = 10
    learn_min_h: float = 70.0         # appearance is only learned from boxes this tall...
    learn_score: float = 0.55         # ...this confident
    ghost_sim: float = 0.60           # an unmatched box on a live one, clothes this similar: same person
    jump_min_sim: float = 0.60        # a match with NO overlap (motion only) needs clothes at least this similar
    max_speed_h: float = 2.5          # hard physical gate: nobody moves more than this many body heights / s
    reentry_min_h: float = 120.0      # re-entry by clothes only for crops at least this tall...
    reentry_size_ratio: float = 1.6   # ...and about the size the person had when they left
    reentry_sim2: float = 0.75        # ...and clothes at least this similar (uniforms look alike)


def _mask_overlap(a_box, a_mask, b_box, b_mask):
    """Shared mask pixels / smaller mask (None when a mask is missing)."""
    if a_mask is None or b_mask is None:
        return None
    x1, y1 = int(max(a_box[0], b_box[0])), int(max(a_box[1], b_box[1]))
    x2, y2 = int(min(a_box[2], b_box[2])), int(min(a_box[3], b_box[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    try:
        ax, ay, bx, by = int(a_box[0]), int(a_box[1]), int(b_box[0]), int(b_box[1])
        ra = a_mask[y1 - ay:y2 - ay, x1 - ax:x2 - ax] > 0
        rb = b_mask[y1 - by:y2 - by, x1 - bx:x2 - bx] > 0
        h, w = min(ra.shape[0], rb.shape[0]), min(ra.shape[1], rb.shape[1])
        inter = float(np.logical_and(ra[:h, :w], rb[:h, :w]).sum())
        small = float(min((a_mask > 0).sum(), (b_mask > 0).sum()))
        return inter / small if small > 0 else None
    except Exception:
        return None


class TrackV2:
    __slots__ = ("track_id", "state", "mean", "cov", "t", "last_update", "start", "hits", "score", "det",
                 "mask", "src", "matched_now", "disp", "disp_t", "data", "reacq_t", "gallery", "uncertain",
                 "recovered_t", "occl_by", "dbg", "emb", "hist", "coasting", "clean_ar", "fit_ok", "clean_h")

    def __init__(self, track_id, det, t, kf, cfg):
        self.track_id = track_id
        self.mean, self.cov = kf.initiate(box_to_xyah(det["box"]))
        self.t = self.last_update = self.start = t
        self.state = TENTATIVE
        self.hits, self.score, self.det = 1, det["score"], det["box"]
        self.mask, self.src = det.get("mask"), det.get("src")
        self.matched_now = True
        self.disp, self.disp_t = None, t
        self.data = {}
        self.reacq_t = self.recovered_t = -1e9
        self.gallery = Gallery(cfg.gallery_size)
        self.uncertain = False
        self.occl_by = None
        self.dbg = {}
        self.emb = det.get("emb")
        self.hist = []          # (t, cx, cy) of recent CLEAN detections (velocity for coasting)
        self.coasting = False
        self.clean_ar = None    # width / height of the last clean (uncut) detection
        self.fit_ok = False     # coasting with a velocity fitted from clean boxes
        self.clean_h = []       # heights of recent clean boxes (the person's real size)

    def fit_velocity(self, max_speed_h=2.0):
        """Velocity (px/s) from a straight-line fit over recent clean detections, or None.
        Only when a clean detection was seen shortly before the track was lost: walking behind
        someone gives a few cut-off boxes (< 1 s) and the walking speed still applies; after a
        longer spell of partial boxes (standing half-hidden) it no longer does - the Kalman
        velocity, which followed those boxes, is used instead."""
        if self.hist and self.last_update - self.hist[-1][0] > 1.0:
            return None
        recent = [h for h in self.hist if h[0] >= self.last_update - 1.4]
        if len(recent) < 3 or recent[-1][0] - recent[0][0] < 0.35:
            return None
        a = np.array(recent)
        tt = a[:, 0] - a[:, 0].mean()
        den = float((tt ** 2).sum())
        if den <= 1e-9:
            return None
        v = np.array([(tt * (a[:, 1] - a[:, 1].mean())).sum() / den, (tt * (a[:, 2] - a[:, 2].mean())).sum() / den])
        cap = max_speed_h * max(1.0, self.det[3] - self.det[1])
        n = float(np.linalg.norm(v))
        return v * (cap / n) if n > cap else v

    def predict_to(self, t, kf):
        if t > self.t:
            if self.state != CONFIRMED or not self.matched_now:
                self.mean[6] = self.mean[7] = 0.0   # a hidden person does not grow / shrink
            self.mean, self.cov = kf.predict(self.mean, self.cov, t - self.t)
            self.t = t
            dh = max(1.0, self.det[3] - self.det[1]); dw = max(1.0, self.det[2] - self.det[0])
            self.mean[3] = min(max(self.mean[3], 0.7 * dh), 1.4 * dh)
            self.mean[2] = min(max(self.mean[2], 0.7 * dw / dh), 1.4 * dw / dh)

    def box(self):
        return xyah_to_box(self.mean)


class BodyTrackerV2:
    def __init__(self, config=None):
        self.cfg = config or TrackerV2Config()
        self.kf = KalmanXYAH()
        self.tracks = []
        self._next_id = 1
        self.memory = []        # removed tracks: {"track_id", "gallery", "gone_at"} for re-entry
        self.coexist = {}       # (id_a, id_b) -> runs both were matched side by side
        self.frame_wh = None
        self._now = 0.0
        self.stats = {"updates": 0, "created": 0, "removed": 0, "recovered_low": 0, "recovered": 0,
                      "reentered": 0, "ghosts_removed": 0, "dup_dets": 0, "ambiguous": 0, "uncertain": 0,
                      "vetoed": 0, "learned": 0, "embeds": 0}

    def set_config(self, config):
        self.cfg = config

    def active_ids(self):
        return [tr.track_id for tr in self.tracks if tr.state in (CONFIRMED, OCCLUDED, LOST)]

    # ------------------------------------------------------------------ helpers
    def _at_edge(self, box):
        if not self.frame_wh:
            return False
        w, h = self.frame_wh
        mx, my = self.cfg.edge_margin * w, self.cfg.edge_margin * h
        return box[0] <= mx or box[1] <= my or box[2] >= w - mx or box[3] >= h - my

    def _coexisted(self, a, b):
        k = (min(a.track_id, b.track_id), max(a.track_id, b.track_id))
        return self.coexist.get(k, 0) >= self.cfg.coexist_runs

    def _maha2(self, tr, d):
        """Squared Mahalanobis distance of the detection centre from the predicted centre."""
        h = max(1.0, tr.mean[3])
        r = (self.kf.STD_POS * h) ** 2 * (1.0 + 2.0 * (1.0 - max(0.0, min(1.0, d["score"]))))
        S = tr.cov[:2, :2] + np.eye(2) * r
        b = d["box"]
        z = np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]) - tr.mean[:2]
        try:
            return float(z @ np.linalg.solve(S, z))
        except np.linalg.LinAlgError:
            return INF

    def _too_far(self, tr, d, t):
        """Physically impossible move since the track's last detection (Kalman uncertainty
        grows while coasting, so the statistical gate alone lets a box jump across the room)."""
        b, o = d["box"], tr.det
        h = max(1.0, o[3] - o[1], b[3] - b[1])
        dist = math.hypot((b[0] + b[2] - o[0] - o[2]) / 2.0, (b[1] + b[3] - o[1] - o[3]) / 2.0)
        return dist > h * max(1.0, self.cfg.max_speed_h * max(0.0, t - tr.last_update))

    def _size_ok(self, tr, d):
        """Detection height plausible for this track: about its predicted box OR about the person's
        real height (median of recent CLEAN boxes). A person half-hidden behind someone is seen as a
        cut-off head-and-shoulders box for a while and the track shrinks with it; when they step out,
        the full body is 2.5-4x taller and the predicted-size gate alone gave them a new ID
        (Entrance camera replay: clothes 0.86, right position, rejected on size). That path is only for
        a box TALLER than predicted whose clothes agree (often still overlapping the person they stepped
        out from behind, so a "clean crop" condition would block exactly this case) - otherwise a box stretched
        over a neighbour's arm could pass on the person's old height (Main camera replay)."""
        dh = max(1.0, d["box"][3] - d["box"][1])
        ph = max(1.0, tr.box()[3] - tr.box()[1])
        if 0.5 <= dh / ph <= 2.0:
            return True
        if dh > ph and tr.clean_h:
            real = float(np.median(tr.clean_h))
            sim = self._app_sim(tr, d)
            return 0.6 <= dh / max(1.0, real) <= 1.6 and sim is not None and sim >= self.cfg.recover_sim
        return False

    def _app_sim(self, tr, d):
        return tr.gallery.similarity(d.get("emb")) if d.get("emb") is not None else None

    def _combined_cost(self, tracks, dets, detail=None):
        """C(i,j) = (w_m*C_motion + w_iou*(1-IoU) + w_app*C_app) / weights used; INF when gated."""
        cfg = self.cfg
        n, m = len(tracks), len(dets)
        cost = np.full((n, m), INF)
        if not n or not m:
            return cost
        iou = iou_matrix(np.array([tr.box() for tr in tracks]), np.array([d["box"] for d in dets]))
        for i, tr in enumerate(tracks):
            for j, d in enumerate(dets):
                if not self._size_ok(tr, d):
                    continue
                md = self._maha2(tr, d)
                if md > cfg.gate_chi2 or self._too_far(tr, d, self._now):
                    continue
                num = cfg.w_motion * min(1.0, md / cfg.gate_chi2) + cfg.w_iou * (1.0 - iou[i, j])
                den = cfg.w_motion + cfg.w_iou
                sim = self._app_sim(tr, d)
                if sim is not None:
                    if not d["mixed"] and len(tr.gallery) >= 2 and (
                            sim < cfg.app_veto or (iou[i, j] < 0.1 and sim < cfg.jump_min_sim)):
                        self.stats["vetoed"] += 1
                        continue   # clearly different clothes / a jump the clothes don't confirm
                    wa = cfg.w_app * (0.5 if d["mixed"] else 1.0)
                    ca = min(1.0, max(0.0, (cfg.app_high - sim) / (cfg.app_high - cfg.app_low)))
                    num += wa * ca
                    den += wa
                cost[i, j] = num / den
                if detail is not None:
                    detail[(i, j)] = {"iou": round(float(iou[i, j]), 2), "md": round(md, 1),
                                      "sim": None if sim is None else round(sim, 2), "cost": round(cost[i, j], 2)}
        return cost

    # ------------------------------------------------------------------ update
    def update(self, detections, t, embed_fn=None, frame_wh=None):
        cfg = self.cfg
        self.frame_wh = frame_wh
        self._now = t
        self.stats["updates"] += 1
        dets = []
        for d in detections or []:
            box = np.array([d["x1"], d["y1"], d["x2"], d["y2"]], dtype=np.float64)
            if box[3] - box[1] < cfg.min_box_h:
                continue
            dets.append({"box": box, "score": float(d.get("score", 1.0)), "mask": d.get("mask"), "src": d,
                         "emb": unit(d.get("embedding")), "mixed": False, "held": False})
        if dets:
            ov = iou_matrix(np.array([d["box"] for d in dets]), np.array([d["box"] for d in dets]))
            np.fill_diagonal(ov, 0.0)
            for j, d in enumerate(dets):
                d["mixed"] = bool(ov[j].max() >= cfg.mixed_iou) if len(dets) > 1 else False
        # Every detection gets its clothing embedding (the old tracker only had it on demand).
        if embed_fn is not None:
            for d in dets:
                if d["emb"] is None and d["box"][3] - d["box"][1] >= cfg.min_emb_h:
                    try:
                        d["emb"] = unit(embed_fn(d["src"]))
                    except Exception:
                        d["emb"] = None
                    self.stats["embeds"] += 1
        for tr in self.tracks:
            tr.predict_to(t, self.kf)
            tr.matched_now = False
            tr.uncertain = False
        high = [d for d in dets if d["score"] >= cfg.high_thresh]
        low = [d for d in dets if cfg.low_thresh <= d["score"] < cfg.high_thresh]
        live = [tr for tr in self.tracks if tr.state in (CONFIRMED, OCCLUDED, LOST)]
        stage1 = [tr for tr in live if t - tr.last_update <= cfg.stage1_window + 1e-6]
        tentative = [tr for tr in self.tracks if tr.state == TENTATIVE]

        # ---- Stage 1: recent tracks x high-score detections (gated combined cost) ----
        detail = {}
        cost = self._combined_cost(stage1, high, detail)
        m1, _, _ = _assign(np.where(np.isfinite(cost), cost, 1e6), cfg.max_cost)
        flags = {pair: "high" for pair in m1}
        for a in range(len(m1)):
            for b in range(a + 1, len(m1)):
                (i, j), (k, l) = m1[a], m1[b]
                if not (np.isfinite(cost[i, l]) and np.isfinite(cost[k, j])):
                    continue
                diff = (cost[i, l] + cost[k, j]) - (cost[i, j] + cost[k, l])
                level = "ambiguous" if diff < cfg.swap_low else ("uncertain" if diff < cfg.swap_high else None)
                for pair in (m1[a], m1[b]):
                    if level == "ambiguous" or (level == "uncertain" and flags[pair] == "high"):
                        flags[pair] = level
        taken = set()
        for (i, j), level in flags.items():
            tr, d = stage1[i], high[j]
            if level == "ambiguous":
                d["held"] = True   # never starts a new track: it belongs to one of these two
                self.stats["ambiguous"] += 1
                continue
            # Another track that could also have taken this detection almost as cheaply: don't learn.
            alt = min((cost[k, j] for k in range(len(stage1)) if k != i and np.isfinite(cost[k, j])), default=INF)
            unsure = level == "uncertain" or alt - cost[i, j] < cfg.swap_high
            if unsure:
                self.stats["uncertain"] += 1
            self._apply(tr, d, t, learn=not unsure, dbg=dict(detail.get((i, j), {}), conf="uncertain" if unsure else "high"))
            tr.uncertain = unsure
            taken.add(j)
        rest_high = [d for j, d in enumerate(high) if j not in taken]

        # ---- Stage 2: still-unmatched recent tracks x low-score detections (IoU + motion gate) ----
        remain = [tr for tr in stage1 if not tr.matched_now]
        if remain and low:
            iou = iou_matrix(np.array([tr.box() for tr in remain]), np.array([d["box"] for d in low]))
            c2 = np.full(iou.shape, 1e6)
            for i, tr in enumerate(remain):
                for j, d in enumerate(low):
                    if iou[i, j] >= cfg.low_match_iou2 and self._maha2(tr, d) <= cfg.gate_chi2 and not self._too_far(tr, d, t):
                        c2[i, j] = 1.0 - iou[i, j]
            m2, _, _ = _assign(c2, 1.0 - cfg.low_match_iou2)
            for i, j in m2:
                self._apply(remain[i], low[j], t, learn=False,
                            dbg={"iou": round(float(iou[i, j]), 2), "conf": "low-score"})
                self.stats["recovered_low"] += 1

        # ---- Stage 3: recover occluded / lost tracks (motion gate + clothes evidence) ----
        rec = [tr for tr in live if not tr.matched_now and t - tr.last_update > cfg.stage1_window + 1e-6]
        rest_high = [d for d in rest_high if not d["held"]]
        if rec and rest_high:
            c3 = np.full((len(rec), len(rest_high)), 1e6)
            iou = iou_matrix(np.array([tr.box() for tr in rec]), np.array([d["box"] for d in rest_high]))
            sims = {}
            for i, tr in enumerate(rec):
                for j, d in enumerate(rest_high):
                    if (not self._size_ok(tr, d) or self._maha2(tr, d) > cfg.gate_chi2 * 2.0
                            or self._too_far(tr, d, t)):
                        continue
                    sim = self._app_sim(tr, d)
                    sims[(i, j)] = sim
                    if sim is not None and sim >= cfg.recover_sim:
                        c3[i, j] = 1.0 - sim
                    elif sim is None and iou[i, j] >= 0.3 and not (tr.state == LOST and self._at_edge(tr.det)):
                        c3[i, j] = 1.0 - iou[i, j] * 0.5   # no clothes evidence: only a clear overlap
            m3, _, _ = _assign(c3, 1.0 - min(cfg.recover_sim, 0.15))
            used = set()
            for i, j in m3:
                sim = sims.get((i, j))
                if sim is not None:
                    others = [s for (a, b), s in sims.items() if s is not None and (a, b) != (i, j) and (a == i or b == j)]
                    if others and sim - max(others) < cfg.recover_margin:
                        rest_high[j]["held"] = True
                        continue   # could be either person: wait for better evidence
                was = rec[i].state
                self._apply(rec[i], rest_high[j], t, learn=False,
                            dbg={"iou": round(float(iou[i, j]), 2), "sim": None if sim is None else round(sim, 2),
                                 "conf": "recovered"})
                rec[i].recovered_t = t
                rec[i].reacq_t = t
                rec[i].disp = None   # appear where the person really is, not glide from the guess
                self.stats["recovered"] += 1
                used.add(j)
            rest_high = [d for j, d in enumerate(rest_high) if j not in used]

        # ---- Stage 4: tentative tracks x leftover high detections ----
        rest_high = [d for d in rest_high if not d["held"]]
        if tentative and rest_high:
            iou = iou_matrix(np.array([tr.box() for tr in tentative]), np.array([d["box"] for d in rest_high]))
            c4 = np.full(iou.shape, 1e6)
            for i, tr in enumerate(tentative):
                ax, ay, ah = (tr.det[0] + tr.det[2]) / 2, (tr.det[1] + tr.det[3]) / 2, max(1.0, tr.det[3] - tr.det[1])
                for j, d in enumerate(rest_high):
                    b = d["box"]
                    bx, by, bh = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(1.0, b[3] - b[1])
                    if iou[i, j] >= cfg.tentative_match_iou:
                        c4[i, j] = 1.0 - iou[i, j]
                    elif math.hypot(ax - bx, ay - by) / ah <= cfg.fast_match_dist and 0.75 <= bh / ah <= 1.33:
                        c4[i, j] = 1.0 + math.hypot(ax - bx, ay - by) / ah
            m4, um_t, _ = _assign(c4, 1e5)
            used = set()
            for i, j in m4:
                self._apply(tentative[i], rest_high[j], t, learn=True, dbg={"conf": "tentative"})
                used.add(j)
            for i in um_t:
                tentative[i].state = REMOVED
            rest_high = [d for j, d in enumerate(rest_high) if j not in used]
        else:
            for tr in tentative:
                tr.state = REMOVED

        # ---- unmatched tracks: occluded (hidden next to someone) / ghost / lost; expiry ----
        matched = [tr for tr in self.tracks if tr.matched_now and tr.state == CONFIRMED]
        for tr in self.tracks:
            if tr.state not in (CONFIRMED, OCCLUDED, LOST) or tr.matched_now:
                continue
            if not tr.coasting:
                # Lost its detection: coast with the velocity of its recent CLEAN boxes (the Kalman
                # velocity is still settling after a few runs and cut-off boxes just before hiding bias it).
                v = tr.fit_velocity()
                tr.fit_ok = v is not None
                if tr.clean_ar is not None and tr.mean[2] < 0.85 * tr.clean_ar:
                    tr.mean[2] = tr.clean_ar   # last boxes were cut off by the person in front: real width
                if v is not None:
                    dt_ = max(0.0, t - tr.hist[-1][0])
                    tr.mean[0], tr.mean[1] = tr.hist[-1][1] + v[0] * dt_, tr.hist[-1][2] + v[1] * dt_
                    tr.mean[4], tr.mean[5] = v[0], v[1]
                tr.coasting = True
            pb = tr.box()
            over = None
            for mt in matched:
                o = float(iou_matrix(pb[None, :], mt.box()[None, :])[0, 0])
                if o >= 0.15 or same_person_boxes(pb, mt.box()):
                    if over is None or o > over[1]:
                        over = (mt, o)
            if over is not None:
                mt, o = over
                ghost = (o >= cfg.ghost_iou or same_person_boxes(pb, mt.box())) and not self._coexisted(tr, mt)
                if ghost:
                    sim = None
                    if len(tr.gallery) and len(mt.gallery):
                        sim = mt.gallery.similarity(tr.gallery.mean())
                    if sim is None or sim >= cfg.ghost_sim:
                        tr.state = REMOVED   # a second box of the person being tracked right there
                        self.stats["ghosts_removed"] += 1
                        continue
                tr.state = OCCLUDED
                tr.occl_by = mt.track_id
            elif tr.state == CONFIRMED or (tr.state == OCCLUDED and t - tr.last_update > cfg.stage1_window):
                tr.state = LOST if tr.state == CONFIRMED else tr.state
            since = t - tr.last_update
            if (tr.state == OCCLUDED and since > cfg.occluded_seconds) or (tr.state == LOST and since > cfg.max_lost_seconds):
                tr.state = REMOVED
                self._remember(tr, t)

        # ---- new tracks (or re-entry of someone who left a moment ago) ----
        matched = [tr for tr in self.tracks if tr.matched_now and tr.state == CONFIRMED]
        for d in rest_high:
            if d["held"] or d["score"] < cfg.new_track_thresh:
                continue
            dup = False
            for mt in matched:
                o = float(iou_matrix(d["box"][None, :], mt.det[None, :])[0, 0])
                if o >= cfg.dup_det_iou or same_person_boxes(d["box"], mt.det):
                    mo = _mask_overlap(d["box"], d["mask"], mt.det, mt.mask)
                    if mo is None or mo >= 0.5:   # masks say it is the same body (or no masks)
                        dup = True
                        break
            if dup:
                self.stats["dup_dets"] += 1
                continue
            if self._reentry(d, t):
                continue
            tr = TrackV2(self._next_id, d, t, self.kf, self.cfg)
            self._next_id += 1
            d["src"]["track_id"] = tr.track_id
            if not d["mixed"] and d.get("emb") is not None:
                tr.gallery.add(d["emb"], t, others=[o.gallery for o in self.tracks if o.state != REMOVED])
            if cfg.min_hits <= 1:
                tr.state = CONFIRMED
            self.tracks.append(tr)
            self.stats["created"] += 1

        # ---- two matched boxes that are one person (body + upper-body box) ----
        live_m = [tr for tr in self.tracks if tr.state == CONFIRMED and tr.matched_now]
        for a_i in range(len(live_m)):
            for b_i in range(a_i + 1, len(live_m)):
                a, b = live_m[a_i], live_m[b_i]
                if a.state == REMOVED or b.state == REMOVED or self._coexisted(a, b):
                    continue
                if same_person_boxes(a.box(), b.box()):
                    mo = _mask_overlap(a.det, a.mask, b.det, b.mask)
                    if mo is None or mo >= 0.5:
                        loser = a if a.start > b.start else b
                        loser.state = REMOVED
                        self.stats["ghosts_removed"] += 1
        # ---- side-by-side bookkeeping: two tracks matched apart = two different people ----
        live_m = [tr for tr in self.tracks if tr.state == CONFIRMED and tr.matched_now]
        if len(live_m) > 1:
            boxes = np.array([tr.det for tr in live_m])
            ov = iou_matrix(boxes, boxes)
            for a_i in range(len(live_m)):
                for b_i in range(a_i + 1, len(live_m)):
                    if ov[a_i, b_i] < 0.3:
                        k = (min(live_m[a_i].track_id, live_m[b_i].track_id), max(live_m[a_i].track_id, live_m[b_i].track_id))
                        self.coexist[k] = self.coexist.get(k, 0) + 1
        alive = {tr.track_id for tr in self.tracks if tr.state != REMOVED} | {m["track_id"] for m in self.memory}
        self.coexist = {k: v for k, v in self.coexist.items() if k[0] in alive and k[1] in alive}
        self.memory = [m for m in self.memory if t - m["gone_at"] <= cfg.reentry_seconds]
        before = len(self.tracks)
        self.tracks = [tr for tr in self.tracks if tr.state != REMOVED]
        self.stats["removed"] += before - len(self.tracks)
        return [tr for tr in self.tracks if tr.state == CONFIRMED]

    def _apply(self, tr, d, t, learn, dbg=None):
        cfg = self.cfg
        if tr.state in (LOST, OCCLUDED) and t - tr.last_update > 0.7:
            tr.reacq_t = t
        tr.mean, tr.cov = self.kf.update(tr.mean, tr.cov, box_to_xyah(d["box"]), d["score"])
        tr.last_update = t
        tr.hits += 1
        tr.score, tr.det, tr.src, tr.mask = d["score"], d["box"], d.get("src"), d.get("mask")
        tr.matched_now = True
        tr.emb = d.get("emb")
        tr.occl_by = None
        tr.coasting = False
        tr.dbg = dbg or {}
        b = d["box"]
        if not d["mixed"] and d["score"] >= cfg.high_thresh:
            tr.hist = (tr.hist + [(t, (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)])[-8:]
            tr.clean_ar = (b[2] - b[0]) / max(1.0, b[3] - b[1])
            tr.clean_h = (tr.clean_h + [float(b[3] - b[1])])[-10:]
        if tr.state in (LOST, OCCLUDED) or (tr.state == TENTATIVE and tr.hits >= cfg.min_hits):
            tr.state = CONFIRMED
        h = d["box"][3] - d["box"][1]
        if (learn and d.get("emb") is not None and not d["mixed"] and h >= cfg.learn_min_h
                and d["score"] >= cfg.learn_score and not self._at_edge(d["box"])):
            others = [o.gallery for o in self.tracks if o is not tr and o.state in (CONFIRMED, OCCLUDED, LOST)]
            if tr.gallery.add(d["emb"], t, others=others):
                self.stats["learned"] += 1
        d["src"]["track_id"] = tr.track_id

    def _remember(self, tr, t):
        if len(tr.gallery) == 0 or tr.hits < 3:
            return
        self.memory = [m for m in self.memory if m["track_id"] != tr.track_id]
        self.memory.append({"track_id": tr.track_id, "gallery": tr.gallery, "gone_at": t,
                            "h": float(np.median(tr.clean_h)) if tr.clean_h else float(tr.det[3] - tr.det[1])})

    def _reentry(self, d, t):
        """A person who left within reentry_seconds gets their old ID back (clothes match)."""
        cfg = self.cfg
        e = d.get("emb")
        h = float(d["box"][3] - d["box"][1])
        if e is None or d["mixed"] or not self.memory or h < cfg.reentry_min_h:
            return False   # a small / mixed crop: clothes alone are not reliable enough to hand out an old ID
        live_ids = {tr.track_id for tr in self.tracks if tr.state != REMOVED}
        r = cfg.reentry_size_ratio
        scored = sorted(((m["gallery"].similarity(e) or 0.0, m) for m in self.memory if m["track_id"] not in live_ids
                         and 1.0 / r <= h / max(1.0, m.get("h", h)) <= r),
                        key=lambda x: x[0], reverse=True)
        if not scored or scored[0][0] < max(cfg.reentry_sim, cfg.reentry_sim2):
            return False
        if len(scored) > 1 and scored[0][0] - scored[1][0] < cfg.reentry_margin:
            return False   # could be either of two people: new ID instead of a guess
        sim, m = scored[0]
        self.memory.remove(m)
        tr = TrackV2(m["track_id"], d, t, self.kf, cfg)
        tr.gallery = m["gallery"]
        tr.hits, tr.state = cfg.min_hits, CONFIRMED
        tr.reacq_t = tr.recovered_t = t
        tr.dbg = {"sim": round(sim, 2), "conf": "re-entry"}
        d["src"]["track_id"] = tr.track_id
        self.tracks.append(tr)
        self.stats["reentered"] += 1
        return True

    # ------------------------------------------------------------------ drawing
    def boxes_at(self, t):
        cfg = self.cfg
        out = []
        live_boxes = [tr for tr in self.tracks if tr.state == CONFIRMED and tr.matched_now]
        for tr in self.tracks:
            if tr.state not in (CONFIRMED, OCCLUDED, LOST):
                continue
            since = t - tr.last_update
            if tr.state == LOST and since > cfg.max_predict_seconds:
                continue
            if tr.state == OCCLUDED and since > (cfg.occluded_draw_seconds if tr.fit_ok else min(0.4, cfg.occluded_draw_seconds)):
                continue   # without a known walking speed the hidden box is only a guess: short
            if not tr.matched_now and live_boxes:
                # A hidden person seen side by side with the one in front: drawn (dashed by app.py).
                # Any other unmatched box on top of a live one is a stale prediction: not drawn.
                distinct = tr.state == OCCLUDED and any(self._coexisted(tr, lb) for lb in live_boxes
                                                        if lb.track_id == tr.occl_by)
                if not distinct and any(float(iou_matrix(tr.box()[None, :], lb.box()[None, :])[0, 0]) >= cfg.draw_ghost_iou
                                        or same_person_boxes(tr.box(), lb.box()) for lb in live_boxes):
                    continue
            tr.predict_to(t, self.kf)
            box = self._display(tr, tr.box(), t)
            predicted = not tr.matched_now
            if tr.matched_now:
                shown = RECOVERED if t - tr.recovered_t <= cfg.recovered_hold else (UNCERTAIN if tr.uncertain else CONFIRMED)
            else:
                shown = tr.state
            out.append({"track_id": tr.track_id,
                        "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]),
                        "det_box": [float(v) for v in tr.det],
                        "predicted": bool(predicted),
                        "state": "lost" if tr.state in (LOST, OCCLUDED) else "confirmed",   # body_tracker meaning
                        "track_state": shown, "score": tr.score, "age": t - tr.start, "since_update": since,
                        "reacquired_t": tr.reacq_t, "mask": tr.mask if not predicted else None,
                        "dbg": dict(tr.dbg, lost_s=round(since, 1) if predicted else 0.0)})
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
            tr.disp = target.copy()
        elif move >= cfg.deadband or abs((target[3] - target[1]) - (tr.disp[3] - tr.disp[1])) / h > 0.03:
            a = 1.0 - math.exp(-dt / cfg.smooth_tau) if dt > 0 else 0.0
            tr.disp = tr.disp + a * (target - tr.disp)
        return tr.disp.copy()
