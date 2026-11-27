"""Smart Security - Re-ID evaluation on the labelled samples (reid_samples table).

    python reid_eval.py                 # readiness report + experiments on security.db
    python reid_eval.py --db other.db --threshold 0.80 --json out.json

Protocol (no frame leakage): every person's samples are grouped by recording
SESSION. For each probe session, the gallery holds that person's OTHER sessions
plus every other person's samples - so a probe is never matched against frames
from its own video. A person needs 2+ usable sessions to be probed.

Experiments (all on the stored ORIGINAL vectors, nothing re-extracted):
    E1  current weighted fusion (feature_fusion weights, quality redistribution,
        colour from measured hex)              - what app.py does today
    E2  OSNet only
    E3  OSNet + shape
    E4  OSNet + pose
    E5  learned fusion - added once a trained model exists (Stage 5/6)

Metrics: Rank-1, Rank-5, mAP (per probe sample vs gallery samples), and at the
given threshold the False Match Rate (an impostor's best score >= threshold)
and False Non-Match Rate (the genuine best score < threshold). Broken down by
view pair (probe view -> matched gallery view) and probe distance.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root
from smart_security.reid import reid_dataset  # noqa: E402

try:
    from smart_security.reid import feature_fusion
except Exception:
    feature_fusion = None

MIN_SESSION_SAMPLES = 5


def _cos(a, b):
    if a is None or b is None:
        return None
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return None if na <= 0 or nb <= 0 else float(np.dot(a, b) / (na * nb))


def _rel_sim(a, b, tol=0.25):
    """Ratio-vector similarity (same rule as body_shape/pose extractors: relative difference)."""
    if a is None or b is None or a.shape != b.shape:
        return None
    rel = float(np.mean(np.abs(a - b) / np.maximum(1e-6, (np.abs(a) + np.abs(b)) / 2)))
    return max(0.0, 1.0 - rel / tol)


def _hex_lab(h):
    import cv2
    if not h:
        return None
    h = h.lstrip("#")
    rgb = np.uint8([[[int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]]])   # BGR
    lab = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[0][0].astype(np.float32)
    return np.array([lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128])


def _colour_sim(p, g):
    sims = []
    for k in ("upper_hex", "lower_hex"):
        a, b = _hex_lab(p.get(k)), _hex_lab(g.get(k))
        if a is not None and b is not None:
            d = float(np.sqrt(0.5 * (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))
            sims.append(max(0.0, 1.0 - d / 40.0))
    return (sum(sims) / len(sims)) if sims else None


def _branches(p, g):
    app = _cos(p["appearance"], g["appearance"])
    shape = _rel_sim(p["shape"], g["shape"])
    pose = _rel_sim(p["pose_vec"], g["pose_vec"])
    q = lambda a, b: min(float(a or 0), float(b or 0))
    return {"appearance": (max(0.0, app), 1.0) if app is not None else None,
            "colour": (_colour_sim(p, g), 1.0) if _colour_sim(p, g) is not None else None,
            "body_shape": (shape, q(p["shape_quality"], g["shape_quality"])) if shape is not None else None,
            "pose": (pose, q(p["pose_quality"], g["pose_quality"])) if pose is not None else None}


def _fuse(br, weights):
    if feature_fusion is not None:
        return feature_fusion.compute_fused_score(appearance=br["appearance"], body_shape=br["body_shape"],
                                                  pose=br["pose"], colour=br["colour"], weights=weights)[0]
    use = {k: v for k, v in br.items() if v is not None and weights.get(k, 0) > 0}
    tot = sum(weights[k] for k in use)
    return None if tot <= 0 else sum(v[0] * weights[k] / tot for k, v in use.items())


EXPERIMENTS = {
    "E1 weighted fusion (current)": dict(appearance=0.40, colour=0.20, body_shape=0.20, pose=0.20),
    "E2 OSNet only": dict(appearance=1.0),
    "E3 OSNet + shape": dict(appearance=0.70, body_shape=0.30),
    "E4 OSNet + pose": dict(appearance=0.70, pose=0.30),
}


def evaluate(samples, threshold=0.80, weights_e1=None):
    by_person_session = defaultdict(lambda: defaultdict(list))
    for s in samples:
        by_person_session[s["person_id"]][s["session_id"]].append(s)
    probe_people = {p for p, ss in by_person_session.items()
                    if sum(1 for v in ss.values() if len(v) >= MIN_SESSION_SAMPLES) >= 2}
    if len(by_person_session) < 2 or not probe_people:
        return {"error": "not enough data: need 2+ people, and at least one with 2+ sessions of "
                         f"{MIN_SESSION_SAMPLES}+ samples"}
    exps = dict(EXPERIMENTS)
    if weights_e1:
        exps["E1 weighted fusion (current)"] = weights_e1
    results = {}
    for name, w in exps.items():
        r1 = r5 = n = 0
        aps, fm, fnm, n_imp = [], 0, 0, 0
        by_view, by_dist = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        for pid in sorted(probe_people):
            for sid, probes in by_person_session[pid].items():
                if len(probes) < MIN_SESSION_SAMPLES:
                    continue
                gallery = [g for g in samples if g["session_id"] != sid]
                for p in probes:
                    scored = []
                    for g in gallery:
                        sc = _fuse(_branches(p, g), w)
                        if sc is not None:
                            scored.append((sc, g))
                    if not scored:
                        continue
                    # one score per gallery PERSON (best template), as the live system does
                    best = {}
                    for sc, g in scored:
                        if sc > best.get(g["person_id"], (-1, None))[0]:
                            best[g["person_id"]] = (sc, g)
                    ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)
                    ids = [k for k, _ in ranked]
                    if pid not in ids:
                        continue
                    n += 1
                    rank = ids.index(pid)
                    r1 += rank == 0
                    r5 += rank < 5
                    # AP over all gallery samples
                    lab = np.array([g["person_id"] == pid for _, g in sorted(scored, key=lambda x: -x[0])])
                    if lab.any():
                        hits = np.cumsum(lab)
                        aps.append(float(np.mean((hits / (np.arange(len(lab)) + 1))[lab])))
                    gen = best[pid][0]
                    fnm += gen < threshold
                    for other, (sc, _) in best.items():
                        if other != pid:
                            n_imp += 1
                            fm += sc >= threshold
                    gv = best[pid][1]["view"]
                    by_view[f"{p['view']}->{gv}"][0] += rank == 0
                    by_view[f"{p['view']}->{gv}"][1] += 1
                    by_dist[p["distance"]][0] += rank == 0
                    by_dist[p["distance"]][1] += 1
        results[name] = {
            "probes": n, "rank1": r1 / n if n else None, "rank5": r5 / n if n else None,
            "mAP": float(np.mean(aps)) if aps else None,
            "FMR": fm / n_imp if n_imp else None, "FNMR": fnm / n if n else None, "threshold": threshold,
            "rank1_by_view": {k: round(a / b, 3) for k, (a, b) in sorted(by_view.items())},
            "rank1_by_distance": {k: round(a / b, 3) for k, (a, b) in sorted(by_dist.items())},
        }
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(Path(__file__).resolve().parents[1] / "instance" / "security.db"))
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--json", help="also write the full report to this file")
    ap.add_argument("--version", help="feature_version to evaluate when samples of several are stored")
    a = ap.parse_args(argv)
    samples = reid_dataset.load_samples(a.db)
    versions = {}
    for s_ in samples:
        versions[s_["feature_version"]] = versions.get(s_["feature_version"], 0) + 1
    if len(versions) > 1:
        keep = a.version or max(versions, key=versions.get)
        print(f"Samples from {len(versions)} feature versions {versions} - evaluating only '{keep}' "
              "(vectors from different OSNet models can't be compared; use --version to pick)")
        samples = [s_ for s_ in samples if s_["feature_version"] == keep]
    report = {"readiness": reid_dataset.readiness(samples)}
    rd = report["readiness"]
    print(f"Samples: {rd['total_samples']}   evaluation ready: {rd['evaluation_ready']}   "
          f"training ready: {rd['training_ready']}")
    for p in rd["people"]:
        print(f"  {p['person_id']}: {p['samples']} samples, {p['sessions']} sessions "
              f"({p['usable_sessions']} usable), {p['days']} days, {p['cameras']} cameras, "
              f"views {p['views']}, distances {p['distances']}")
    for msg in rd["problems"]:
        print("  - " + msg)
    if rd["evaluation_ready"]:
        report["experiments"] = evaluate(samples, a.threshold)
        if "error" in report["experiments"]:
            print(report["experiments"]["error"])
        for name, r in report["experiments"].items():
            if name == "error":
                continue
            f = lambda v: "--" if v is None else f"{v:.3f}"
            print(f"{name:32s} probes={r['probes']:5d} R1={f(r['rank1'])} R5={f(r['rank5'])} "
                  f"mAP={f(r['mAP'])} FMR@{a.threshold}={f(r['FMR'])} FNMR={f(r['FNMR'])}")
            print(f"{'':32s} by view {r['rank1_by_view']}  by distance {r['rank1_by_distance']}")
    else:
        print("Not enough data to evaluate yet - keep collecting (Settings > Collect Re-ID Training Data).")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
