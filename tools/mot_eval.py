"""Compare tracker engines on synthetic crossing scenarios with exact ground truth.

    python tools/mot_eval.py                 # all scenarios, 20 seeds each, kalman vs kalman2
    python tools/mot_eval.py --seeds 5 two_cross similar_clothes_cross

Scores what the tracker DISPLAYS (boxes_at right after each detector run, predicted boxes
included), with IoU >= 0.5 matching (MOTChallenge convention).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smart_security.tracking import body_tracker  # noqa: E402
from smart_security.tracking import BodyTrackerV2, TrackerV2Config  # noqa: E402
from smart_security.tracking.metrics import evaluate  # noqa: E402
from smart_security.tracking.scenarios import SCENARIOS, embed_fn, run_scenario, W, H  # noqa: E402

ENGINES = {
    "kalman": lambda: body_tracker.BodyTracker(body_tracker.TrackerConfig()),
    "kalman2": lambda: BodyTrackerV2(TrackerV2Config()),
    "bytetrack": lambda: __import__("smart_security.tracking.bytetrack", fromlist=["x"]).ByteTrackTracker(
        body_tracker.TrackerConfig()),
}


def run_one(engine, name, seed):
    trk = ENGINES[engine]()
    gt, pred = {}, {}
    upd_ms = []
    for f, t, dets, g in run_scenario(name, seed):
        t0 = time.perf_counter()
        trk.update([dict(d) for d in dets], t, embed_fn=embed_fn, frame_wh=(W, H))
        upd_ms.append((time.perf_counter() - t0) * 1000)
        gt[f] = g
        pred[f] = [(b["track_id"], b["x1"], b["y1"], b["x2"], b["y2"]) for b in trk.boxes_at(t)]
    return gt, pred, upd_ms


def aggregate(engine, names, seeds):
    rows = {}
    for name in names:
        tot = {"IDSW": 0, "FRAG": 0, "FP": 0, "FN": 0, "gt_boxes": 0, "idf1_num": 0.0, "idf1_den": 0,
               "pred_ids": 0, "gt_ids": 0, "ms": []}
        for s in range(seeds):
            gt, pred, ms = run_one(engine, name, s)
            m = evaluate(gt, pred)
            for k in ("IDSW", "FRAG", "FP", "FN", "gt_boxes", "pred_ids", "gt_ids"):
                tot[k] += m[k]
            n_pred = sum(len(v) for v in pred.values())
            tot["idf1_num"] += m["IDF1"] * (m["gt_boxes"] + n_pred)
            tot["idf1_den"] += m["gt_boxes"] + n_pred
            tot["ms"] += ms
        g = max(1, tot["gt_boxes"])
        rows[name] = {"IDSW": tot["IDSW"], "IDF1": tot["idf1_num"] / max(1, tot["idf1_den"]),
                      "MOTA": 1 - (tot["FN"] + tot["FP"] + tot["IDSW"]) / g, "FRAG": tot["FRAG"],
                      "recall": 1 - tot["FN"] / g, "ids_per_person": tot["pred_ids"] / max(1, tot["gt_ids"]),
                      "ms": sum(tot["ms"]) / max(1, len(tot["ms"]))}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--engines", default="kalman,kalman2")
    a = ap.parse_args()
    names = a.names or list(SCENARIOS)
    engines = a.engines.split(",")
    res = {e: aggregate(e, names, a.seeds) for e in engines}
    hdr = f"{'scenario':24}" + "".join(f"| {e:^44}" for e in engines)
    print(hdr)
    print(f"{'':24}" + "".join(f"| {'IDSW':>5} {'IDF1':>6} {'MOTA':>6} {'FRAG':>5} {'recall':>6} {'IDs/p':>5} {'ms':>4} " for _ in engines))
    total = {e: {"IDSW": 0, "FRAG": 0} for e in engines}
    for n in names:
        line = f"{n:24}"
        for e in engines:
            r = res[e][n]
            total[e]["IDSW"] += r["IDSW"]; total[e]["FRAG"] += r["FRAG"]
            line += f"| {r['IDSW']:>5} {r['IDF1']:>6.3f} {r['MOTA']:>6.3f} {r['FRAG']:>5} {r['recall']:>6.3f} {r['ids_per_person']:>5.2f} {r['ms']:>4.1f} "
        print(line)
    print("TOTAL " + "  ".join(f"{e}: IDSW {total[e]['IDSW']}, FRAG {total[e]['FRAG']}, "
                               f"mean IDF1 {sum(res[e][n]['IDF1'] for n in names) / len(names):.3f}" for e in engines))


if __name__ == "__main__":
    main()
