"""Replay recorded clips through the REAL detector + OSNet with both tracker engines.

    python tools/mot_replay.py clip1.mp4 [clip2.mp4 ...] [--fps 5] [--mask-nms]

No ground truth here, so it reports proxies: confirmed IDs, re-entries, crossing episodes
where an ID broke (a new ID or an ID handed back after overlapping), and time per run.
Use tools/mot_eval.py (ground truth) for IDSW / IDF1 / MOTA.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from smart_security.tracking import body_tracker  # noqa: E402
from smart_security.reid import cross_cam_reid  # noqa: E402
from smart_security.vision import person_detection  # noqa: E402
from smart_security.tracking import BodyTrackerV2, TrackerV2Config  # noqa: E402

ENGINES = {"kalman": lambda: body_tracker.BodyTracker(body_tracker.TrackerConfig()),
           "kalman2": lambda: BodyTrackerV2(TrackerV2Config())}


def detections(path, fps, mask_nms):
    """Detector output per run (cached per clip so both engines see the same boxes)."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(5) or 15.0
    step = max(1, int(round(src_fps / fps)))
    fi, out = 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi % step:
            continue
        h, w = frame.shape[:2]
        scale = min(640, w) / float(w)
        inf = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        dets = person_detection.detect_people(inf, score_threshold=0.15, mask_nms=mask_nms)
        inv = 1.0 / scale
        dets = [dict(d, x1=d["x1"] * inv, y1=d["y1"] * inv, x2=d["x2"] * inv, y2=d["y2"] * inv) for d in dets]
        for d in dets:   # embeddings computed once, shared by both engines (same OSNet calls as live)
            d["_emb"] = cross_cam_reid.extract_embedding_from_box(frame, d) if d["y2"] - d["y1"] >= 48 else None
        out.append((fi, fi / src_fps, dets, (w, h)))
    return out


def replay(engine, runs):
    trk = ENGINES[engine]()
    rows, ms = [], []
    for fi, t, dets, wh in runs:
        boxes = np.array([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in dets]) if dets else np.zeros((0, 4))
        ov = body_tracker.iou_matrix(boxes, boxes) if len(boxes) > 1 else np.zeros((1, 1))
        if len(boxes) > 1:
            np.fill_diagonal(ov, 0)
        t0 = time.perf_counter()
        trk.update([dict(d) for d in dets], t, embed_fn=lambda d: d.get("_emb"), frame_wh=wh)
        shown = trk.boxes_at(t)
        ms.append((time.perf_counter() - t0) * 1000)
        rows.append({"frame": fi, "ids": sorted(b["track_id"] for b in shown if not b["predicted"]),
                     "all": sorted(b["track_id"] for b in shown), "crowded": float(ov.max()) >= 0.2})
    return rows, ms, trk.stats


def episodes(rows):
    eps, cur = [], None
    for i, r in enumerate(rows):
        if r["crowded"]:
            if cur and i - cur[1] <= 3:
                cur[1] = i
            else:
                cur = [i, i]; eps.append(cur)
    broke = 0
    for a, b in eps:
        pre = set(rows[max(0, a - 3)]["all"]); post = set(rows[min(len(rows) - 1, b + 3)]["all"])
        if post - pre:   # an ID after the overlap that was not there before it
            broke += 1
    return len(eps), broke


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--mask-nms", action="store_true")
    a = ap.parse_args()
    for clip in a.clips:
        runs = detections(clip, a.fps, a.mask_nms)
        print(f"=== {os.path.basename(clip)}: {len(runs)} detector runs, mask-NMS {'on' if a.mask_nms else 'off'}")
        for eng in ENGINES:
            rows, ms, st = replay(eng, runs)
            seen = {i for r in rows for i in r["ids"]}
            n_ep, broke = episodes(rows)
            print(f"  {eng:8} IDs shown {len(seen):3} | overlap episodes {n_ep:3}, ID broke after {broke:3} "
                  f"| re-entries {st.get('reentered', 0):3} | tracker {np.mean(ms):.1f} ms/run (max {np.max(ms):.1f})")


if __name__ == "__main__":
    main()
