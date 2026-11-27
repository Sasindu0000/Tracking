"""MOT evaluation metrics (pure numpy / scipy): CLEAR-MOT (MOTA, IDSW, FP, FN, fragmentation),
IDF1 (Ristani et al. 2016) and detection recall / precision.

Input: two dicts frame -> list of (id, x1, y1, x2, y2) - ground truth and tracker output.
A GT box and a tracker box can match when IoU >= iou_thr (0.5 by default, as in MOTChallenge).
HOTA is not implemented here; use TrackEval on the same files if it is needed.
"""
from collections import defaultdict

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None


def _iou(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-9, aa[:, None] + bb[None, :] - inter)


def _hungarian(cost):
    if cost.size == 0:
        return []
    if linear_sum_assignment is not None:
        r, c = linear_sum_assignment(cost)
        return list(zip(r.tolist(), c.tolist()))
    out, ur, uc = [], set(), set()
    for idx in np.argsort(cost, axis=None):
        i, j = divmod(int(idx), cost.shape[1])
        if i not in ur and j not in uc:
            out.append((i, j)); ur.add(i); uc.add(j)
    return out


def evaluate(gt, pred, iou_thr=0.5):
    """Returns a dict of metrics. gt / pred: {frame: [(id, x1, y1, x2, y2), ...]}."""
    frames = sorted(set(gt) | set(pred))
    n_gt = sum(len(gt.get(f, [])) for f in frames)
    n_pred = sum(len(pred.get(f, [])) for f in frames)
    tp = fp = fn = idsw = 0
    last_match = {}          # gt id -> pred id it was last matched to
    tracked_prev = {}        # gt id -> was it matched in its previous GT frame
    frag = 0
    pair_count = defaultdict(int)   # (gt id, pred id) -> frames matched (for IDF1)
    for f in frames:
        g, p = gt.get(f, []), pred.get(f, [])
        gb = [x[1:] for x in g]; pb = [x[1:] for x in p]
        iou = _iou(gb, pb)
        matches = []
        used_g, used_p = set(), set()
        # CLEAR-MOT: keep last frame's correspondences first when still valid.
        for gi, (gid, *_b) in enumerate(g):
            pid = last_match.get(gid)
            if pid is None:
                continue
            for pj, (qid, *_c) in enumerate(p):
                if qid == pid and pj not in used_p and iou[gi, pj] >= iou_thr:
                    matches.append((gi, pj)); used_g.add(gi); used_p.add(pj)
                    break
        rest_g = [i for i in range(len(g)) if i not in used_g]
        rest_p = [j for j in range(len(p)) if j not in used_p]
        if rest_g and rest_p:
            sub = 1.0 - iou[np.ix_(rest_g, rest_p)]
            for a, b in _hungarian(sub):
                if sub[a, b] <= 1.0 - iou_thr:
                    matches.append((rest_g[a], rest_p[b]))
        matched_g = {gi for gi, _ in matches}
        for gi, pj in matches:
            gid, pid = g[gi][0], p[pj][0]
            if gid in last_match and last_match[gid] != pid:
                idsw += 1
            last_match[gid] = pid
            if gid in tracked_prev and not tracked_prev[gid]:
                frag += 1
            tracked_prev[gid] = True
            pair_count[(gid, pid)] += 1
        for gi, (gid, *_b) in enumerate(g):
            if gi not in matched_g:
                if tracked_prev.get(gid):
                    tracked_prev[gid] = False
        tp += len(matches); fn += len(g) - len(matches); fp += len(p) - len(matches)
    # IDF1: one-to-one GT id <-> pred id assignment maximising frames in agreement.
    gids = sorted({x[0] for f in frames for x in gt.get(f, [])})
    pids = sorted({x[0] for f in frames for x in pred.get(f, [])})
    idtp = 0
    if gids and pids:
        m = np.zeros((len(gids), len(pids)))
        gi_ = {g: i for i, g in enumerate(gids)}; pi_ = {p: j for j, p in enumerate(pids)}
        for (g, p), n in pair_count.items():
            m[gi_[g], pi_[p]] = n
        for a, b in _hungarian(-m):
            idtp += m[a, b]
    idf1 = 2 * idtp / max(1, n_gt + n_pred)
    return {"MOTA": round(1.0 - (fn + fp + idsw) / max(1, n_gt), 4), "IDF1": round(idf1, 4), "IDSW": idsw,
            "FRAG": frag, "FP": fp, "FN": fn, "recall": round(tp / max(1, n_gt), 4),
            "precision": round(tp / max(1, tp + fp), 4), "gt_ids": len(gids), "pred_ids": len(pids),
            "gt_boxes": n_gt}
