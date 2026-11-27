"""Smart Security - labelled Re-ID training / evaluation data (Stage 4, data collection).

Collects one body sample at a time from a REGISTERED person whose FACE has just
confirmed who they are, on a clean, uncrowded, freshly-detected body track. The
face is the label: clothes-only (Candidate) matches are never collected, Unknown
people are never collected (no biometric profile is kept for them).

Each sample keeps the ORIGINAL feature vectors (nothing is fused or overwritten):
    appearance  OSNet x0.25, 512-D float32, L2-normalised
    shape       body_shape_extractor 4-D ratios + quality      (None = branch invalid)
    pose_vec    pose_feature_extractor 4-D ratios + quality     (None = branch invalid)
    keypoints   17 x 3 (x, y normalised to the box 0..1, confidence) - raw pose for a
                future learned model; low-confidence points keep conf so the model
                can tell "missing" from "at 0,0"
    view        front / back / side / unknown (from keypoints)
    distance    near / medium / far (box height / frame height)
    colours     measured top / bottom hex (supporting metadata only)
    blur        Laplacian variance of the crop (image quality)
and a session id: the same person on the same camera with < SESSION_GAP_SECONDS
between samples is one recording session - train / test must be split BY SESSION,
never by frame (adjacent frames are near-duplicates).

Off by default (setting "training_data_collection"): only switch it on for people
who have agreed to it. This module never changes recognition; it only records.
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime

import numpy as np

FEATURE_VERSION = "osnet_x0_25-512|shape4|pose4+kp17x3|v1"


def feature_version():
    """FEATURE_VERSION + the OSNet model file in use: vectors from different OSNet models
    are not comparable, so samples are tagged with it and never evaluated together."""
    try:
        from smart_security.reid import cross_cam_reid
        return f"{FEATURE_VERSION}|{cross_cam_reid.MODEL_PATH.stem}"
    except Exception:
        return FEATURE_VERSION
SAMPLE_INTERVAL_SECONDS = 1.0     # at most one sample per track per second
DUPLICATE_COSINE = 0.985          # OSNet this close to the track's last sample = same frame again: skip
SESSION_GAP_SECONDS = 600         # 10 min without a sample = a new recording session
MAX_SAMPLES_PER_SESSION = 300     # a person standing at the desk all day must not flood the set
MIN_BOX_HEIGHT_PX = 80
MIN_BLUR = 25.0                   # Laplacian variance below this = motion-blurred / out of focus
NEAR_RATIO, FAR_RATIO = 0.45, 0.22


def init_tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS reid_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        camera_id INTEGER,
        track_id INTEGER,
        captured_at TEXT NOT NULL,
        label_source TEXT NOT NULL DEFAULT 'face',
        face_similarity REAL,
        view TEXT, distance TEXT, box_ratio REAL, box_h INTEGER,
        appearance BLOB NOT NULL, appearance_dim INTEGER NOT NULL,
        shape BLOB, shape_quality REAL,
        pose_vec BLOB, pose_quality REAL,
        keypoints BLOB,
        upper_hex TEXT, lower_hex TEXT,
        blur REAL,
        feature_version TEXT NOT NULL,
        split TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_reid_samples_person ON reid_samples(person_id, session_id)")


def _f32(v):
    return None if v is None else np.asarray(v, dtype=np.float32).ravel().tobytes()


def view_from_keypoints(kp):
    """front / back / side / unknown from 17 COCO keypoints (x, y, conf)."""
    try:
        k = np.asarray(kp, dtype=np.float32)
        ls, rs = k[5], k[6]
        if ls[2] < 0.3 or rs[2] < 0.3:
            return "unknown"
        width = abs(float(ls[0]) - float(rs[0]))
        torso = max(1e-6, abs(float((k[11][1] + k[12][1]) / 2 - (ls[1] + rs[1]) / 2))) if min(k[11][2], k[12][2]) >= 0.3 else None
        if torso is not None and width < 0.35 * torso:
            return "side"
        face_conf = float(max(k[0][2], k[1][2], k[2][2]))
        # COCO left shoulder is on the IMAGE right when the person faces the camera
        if ls[0] > rs[0]:
            return "front" if face_conf >= 0.3 else "unknown"
        return "back"
    except Exception:
        return "unknown"


def distance_band(box_h, frame_h):
    r = float(box_h) / max(1.0, float(frame_h))
    return ("near" if r >= NEAR_RATIO else "far" if r < FAR_RATIO else "medium"), r


class Collector:
    """Per-process throttle / duplicate filter / session bookkeeping."""

    def __init__(self):
        self._last = {}      # (camera_id, track_id) -> (t, appearance)
        self._session = {}   # (person_id, camera_id) -> [session_id, last_t, count]

    def due(self, camera_id, track_id, now=None):
        now = time.monotonic() if now is None else now
        last = self._last.get((camera_id, track_id))
        return last is None or now - last[0] >= SAMPLE_INTERVAL_SECONDS

    def forget_track(self, camera_id, track_id):
        self._last.pop((camera_id, track_id), None)

    def _session_for(self, person_id, camera_id, now):
        s = self._session.get((person_id, camera_id))
        if s is None or now - s[1] > SESSION_GAP_SECONDS:
            sid = f"{person_id}-c{camera_id}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            s = [sid, now, 0]
            self._session[(person_id, camera_id)] = s
        return s

    def collect(self, db, *, person_id, camera_id, track_id, frame, box, appearance,
                shape=None, pose=None, upper_hex=None, lower_hex=None, face_similarity=None, now=None):
        """Store one sample. Returns a reason string ('saved' or why it was skipped).
        box: {x1,y1,x2,y2}; shape: (vec, quality) or None; pose: {"keypoints", "vector", "quality"} or None."""
        now = time.monotonic() if now is None else now
        key = (camera_id, track_id)
        if appearance is None:
            return "no appearance"
        a = np.asarray(appearance, dtype=np.float32).ravel()
        n = float(np.linalg.norm(a))
        if n <= 0:
            return "no appearance"
        a = a / n
        last = self._last.get(key)
        if last is not None and float(np.dot(last[1], a)) >= DUPLICATE_COSINE:
            self._last[key] = (now, last[1])
            return "duplicate"
        x1, y1, x2, y2 = (int(max(0, box[k])) for k in ("x1", "y1", "x2", "y2"))
        fh, fw = frame.shape[:2]
        x2, y2 = min(fw, x2), min(fh, y2)
        box_h = y2 - y1
        if box_h < MIN_BOX_HEIGHT_PX or x2 - x1 < 20:
            return "too small"
        blur = None
        try:
            import cv2
            crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            blur = float(cv2.Laplacian(crop, cv2.CV_64F).var())
            if blur < MIN_BLUR:
                return "blurred"
        except Exception:
            pass
        s = self._session_for(person_id, camera_id, now)
        if s[2] >= MAX_SAMPLES_PER_SESSION:
            return "session full"
        kp_norm = view = None
        pose_vec = pose_q = None
        if pose and pose.get("keypoints") is not None:
            k = np.asarray(pose["keypoints"], dtype=np.float32).reshape(17, 3).copy()
            view = view_from_keypoints(k)
            bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(box_h))
            k[:, 0] = (k[:, 0] - (pose.get("x_off", 0.0))) / bw
            k[:, 1] = (k[:, 1] - (pose.get("y_off", 0.0))) / bh
            kp_norm = k
            pose_vec, pose_q = pose.get("vector"), pose.get("quality")
        band, ratio = distance_band(box_h, fh)
        shape_vec, shape_q = (shape if shape else (None, None))
        db.execute(
            """INSERT INTO reid_samples(person_id, session_id, camera_id, track_id, captured_at, label_source,
                   face_similarity, view, distance, box_ratio, box_h, appearance, appearance_dim, shape, shape_quality,
                   pose_vec, pose_quality, keypoints, upper_hex, lower_hex, blur, feature_version)
               VALUES(?,?,?,?,datetime('now','localtime'),'face',?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (person_id, s[0], camera_id, track_id, face_similarity, view or "unknown", band, round(ratio, 4), box_h,
             _f32(a), int(a.size), _f32(shape_vec), shape_q, _f32(pose_vec), pose_q, _f32(kp_norm),
             upper_hex, lower_hex, blur, feature_version()))
        db.commit()
        s[1], s[2] = now, s[2] + 1
        self._last[key] = (now, a)
        return "saved"


def load_samples(db_path):
    """All samples as a list of dicts with numpy vectors (None where a branch was invalid)."""
    with sqlite3.connect(str(db_path)) as db:
        db.row_factory = sqlite3.Row
        try:
            rows = db.execute("SELECT * FROM reid_samples ORDER BY id").fetchall()
        except sqlite3.OperationalError:
            return []
    vec = lambda b: None if b is None else np.frombuffer(b, dtype=np.float32)
    out = []
    for r in rows:
        d = dict(r)
        d["appearance"] = vec(r["appearance"])
        d["shape"] = vec(r["shape"])
        d["pose_vec"] = vec(r["pose_vec"])
        d["keypoints"] = None if r["keypoints"] is None else vec(r["keypoints"]).reshape(17, 3)
        out.append(d)
    return out


# Minimum data before a learned model is worth training (rough, deliberately conservative).
READY_MIN_PEOPLE = 20
READY_MIN_SESSIONS_PER_PERSON = 3
READY_MIN_SAMPLES_PER_SESSION = 20


def readiness(samples):
    """Data-readiness report (dict) for the training stage."""
    per = {}
    for s in samples:
        p = per.setdefault(s["person_id"], {"samples": 0, "sessions": {}, "views": {}, "distances": {}, "cameras": set(),
                                             "days": set()})
        p["samples"] += 1
        p["sessions"][s["session_id"]] = p["sessions"].get(s["session_id"], 0) + 1
        p["views"][s["view"]] = p["views"].get(s["view"], 0) + 1
        p["distances"][s["distance"]] = p["distances"].get(s["distance"], 0) + 1
        p["cameras"].add(s["camera_id"])
        p["days"].add(str(s["captured_at"])[:10])
    people = []
    for pid, p in sorted(per.items()):
        good_sessions = sum(1 for n in p["sessions"].values() if n >= READY_MIN_SAMPLES_PER_SESSION)
        people.append({"person_id": pid, "samples": p["samples"], "sessions": len(p["sessions"]),
                       "usable_sessions": good_sessions, "days": len(p["days"]), "cameras": len(p["cameras"]),
                       "views": p["views"], "distances": p["distances"]})
    eval_people = [p for p in people if p["usable_sessions"] >= 2]
    train_people = [p for p in people if p["usable_sessions"] >= READY_MIN_SESSIONS_PER_PERSON]
    problems = []
    if len(eval_people) < 2:
        problems.append("evaluation needs at least 2 people with 2+ usable sessions each")
    if len(train_people) < READY_MIN_PEOPLE:
        problems.append(f"training needs {READY_MIN_PEOPLE}+ people with {READY_MIN_SESSIONS_PER_PERSON}+ usable "
                        f"sessions (have {len(train_people)})")
    for p in people:
        missing = [v for v in ("front", "back", "side") if not p["views"].get(v)]
        if missing:
            problems.append(f"{p['person_id']}: no {'/'.join(missing)} view samples")
    return {"total_samples": len(samples), "people": people,
            "evaluation_ready": len(eval_people) >= 2, "training_ready": len(train_people) >= READY_MIN_PEOPLE,
            "problems": problems, "feature_versions": sorted({s["feature_version"] for s in samples})}
