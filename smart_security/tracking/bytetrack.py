"""The original ByteTrack (Ultralytics' BYTETracker) as a "Person Box Tracker" engine ("bytetrack").

Same interface as body_tracker.BodyTracker (update / boxes_at / set_config / active_ids), so app.py can
switch engines in Settings -> Detection and back at any time.

ByteTrack itself, unchanged: a Kalman filter per track, high-score detections matched first (IoU fused with
the detection score), then LOW-score detections for the tracks still unmatched (a half-hidden person keeps
the track), then new tracks. It uses NO clothing / appearance - motion and box overlap only - so it is the
lightest engine, but two people who cross can swap numbers more easily than with Kalman v2.

ByteTrack counts time in detector RUNS (frames), while the detector here runs a few times a second: the
"keep a lost person" time (max_lost_seconds) is turned into runs from the measured detector rate.

What it does NOT do: identity. A track number never names anyone (see body_tracker.py).
"""
import math
from types import SimpleNamespace

import numpy as np

try:
    from ultralytics.trackers.byte_tracker import BYTETracker
except Exception as _exc:  # pragma: no cover - ultralytics ships with the YOLO person model
    BYTETracker = None
    IMPORT_ERROR = _exc
else:
    IMPORT_ERROR = None

from .body_tracker import TrackerConfig

CONFIRMED, LOST = "confirmed", "lost"


def available():
    return BYTETracker is not None


class _Dets:
    """The minimal Results-like object BYTETracker.update reads: conf, cls, xywh, boolean indexing."""

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)

    @property
    def xywh(self):
        b = self.xyxy
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Dets(self.xyxy[idx], self.conf[idx])


class ByteTrackTracker:
    """Ultralytics BYTETracker behind the body_tracker.BodyTracker interface."""

    def __init__(self, config=None):
        if BYTETracker is None:
            raise RuntimeError(f"ultralytics ByteTrack not available: {IMPORT_ERROR}")
        self.cfg = config or TrackerConfig()
        self.trk = BYTETracker(self._args(self.cfg))
        self.frame_dt = 1.0 / 3.0       # measured seconds between detector runs (person detection rate)
        self.last_t = None
        self.info = {}                  # track_id -> {"start", "last_update", "box", "score", "mask", "reacq_t"}
        self.matched = set()            # track ids the detector saw in its latest run
        self.stats = {"updates": 0, "created": 0}

    @staticmethod
    def _args(cfg):
        return SimpleNamespace(track_high_thresh=float(cfg.high_thresh), track_low_thresh=float(cfg.low_thresh),
                               new_track_thresh=float(cfg.new_track_thresh), track_buffer=30,
                               match_thresh=0.8, fuse_score=True)

    def set_config(self, config):
        self.cfg = config
        self.trk.args = self._args(config)
        self._set_buffer()

    def _set_buffer(self):
        # "keep a lost person" time in seconds -> detector runs at the measured rate
        self.trk.max_frames_lost = max(1, int(math.ceil(float(self.cfg.max_lost_seconds) / max(0.05, self.frame_dt))))

    # ---- one detector run -------------------------------------------------
    def update(self, detections, t, embed_fn=None, frame_wh=None):
        """detections: [{"x1","y1","x2","y2","score", "mask"?}] at time t (s). Writes "track_id" on every
        detection ByteTrack matched. embed_fn is accepted for the common interface and not used."""
        self.stats["updates"] += 1
        if self.last_t is not None and 0 < t - self.last_t < 5.0:
            self.frame_dt = 0.8 * self.frame_dt + 0.2 * (t - self.last_t)
        self.last_t = t
        self._set_buffer()
        dets = [d for d in (detections or []) if float(d["y2"]) - float(d["y1"]) >= self.cfg.min_box_h]
        xyxy = [[float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])] for d in dets]
        out = self.trk.update(_Dets(xyxy, [float(d.get("score", 1.0)) for d in dets]))
        self.matched = set()
        for row in (out if len(out) else []):
            tid, idx = int(row[4]), int(row[7])
            if not 0 <= idx < len(dets):
                continue
            d = dets[idx]
            d["track_id"] = tid
            self.matched.add(tid)
            prev = self.info.get(tid)
            if prev is None:
                self.stats["created"] += 1
            reacq = prev["reacq_t"] if prev else -1e9   # -1e9 = never (same as the other engines; app.py float()s it)
            if prev is not None and t - prev["last_update"] > 0.7:
                reacq = t   # picked up again after a real break: identity must be re-proved
            self.info[tid] = {"start": prev["start"] if prev else t, "last_update": t, "score": float(row[5]),
                              "box": np.array(xyxy[idx], dtype=np.float64), "mask": d.get("mask"), "reacq_t": reacq}
        alive = {int(s.track_id) for s in self.trk.tracked_stracks + self.trk.lost_stracks}
        for tid in [k for k in self.info if k not in alive]:
            del self.info[tid]
        return [SimpleNamespace(track_id=k, **v) for k, v in self.info.items() if k in self.matched]

    # ---- every drawn frame -------------------------------------------------
    def boxes_at(self, t):
        """Same rows as BodyTracker.boxes_at. A person the detector missed in its latest run is shown
        (predicted=True, dashed) for max_predict_seconds at the last place it was seen."""
        out = []
        for tid, v in self.info.items():
            since = t - v["last_update"]
            predicted = tid not in self.matched
            if predicted and since > float(self.cfg.max_predict_seconds):
                continue
            b = v["box"]
            out.append({"track_id": tid, "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
                        "det_box": [float(x) for x in b], "predicted": predicted,
                        "state": LOST if predicted else CONFIRMED, "score": v["score"], "age": t - v["start"],
                        "since_update": since, "reacquired_t": v["reacq_t"], "mask": None if predicted else v["mask"]})
        return out

    def active_ids(self):
        return list(self.info)
