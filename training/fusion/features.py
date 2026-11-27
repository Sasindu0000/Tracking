"""Pack the existing branch outputs into ONE fixed-layout float32 input vector for the
learned fusion model. The SAME function is used for training data, enrollment and
live queries - so the model always sees features prepared the same way.

Branch outputs (checked against the real extractors, not assumed):
    appearance  cross_cam_reid OSNet x0.25 ONNX          512-D  (L2-normalised here)
    shape       body_shape_extractor.extract_shape_vector  4-D ratios + quality 0..1
    pose        pose_estimator keypoints 17 x (x, y, conf) in BOX-relative pixels
                + pose_feature_extractor 4-D ratios + quality
    colour      measured top / bottom hex (appearance.py)  -> 2 x CIE Lab, scaled
    quality     box height, blur, mask/shape quality, pose confidence, colour readable
    view        front / back / side / unknown            one-hot 4
    distance    near / medium / far                      one-hot 3

Every branch has a VALIDITY flag. An invalid branch's values are zeroed here AND the
model replaces that branch with a learned "missing" token - so a missing branch is
never read as a real all-zero measurement, and whatever junk an invalid branch held
cannot change the output (tested).
"""
from __future__ import annotations

import numpy as np

APP_DIM, SHAPE_DIM, KP_DIM, POSE_RATIO_DIM, COLOUR_DIM = 512, 4, 51, 4, 6
QUALITY_KEYS = ("box_h", "blur", "shape_q", "pose_q", "colour_ok")
VIEWS = ("front", "back", "side", "unknown")
DISTANCES = ("near", "medium", "far")
BRANCHES = ("appearance", "shape", "pose", "colour")

# Fixed layout: name -> (start, end). Changing it changes the model version.
_layout, _o = {}, 0
for _name, _n in (("appearance", APP_DIM), ("shape", SHAPE_DIM), ("keypoints", KP_DIM),
                  ("pose_ratio", POSE_RATIO_DIM), ("colour", COLOUR_DIM),
                  ("valid", len(BRANCHES)), ("quality", len(QUALITY_KEYS)),
                  ("view", len(VIEWS)), ("distance", len(DISTANCES))):
    _layout[_name] = (_o, _o + _n)
    _o += _n
LAYOUT = dict(_layout)
INPUT_DIM = _o
LAYOUT_VERSION = "L1-" + "-".join(f"{k}{b - a}" for k, (a, b) in LAYOUT.items())

MIN_KP_CONF = 0.30
MIN_POSE_KPS = 6          # fewer confident keypoints than this = pose branch invalid
BOX_H_SCALE = 400.0       # box height (px) that counts as quality 1.0
BLUR_SCALE = 300.0        # Laplacian variance that counts as quality 1.0


def hex_to_lab_scaled(h):
    """'#rrggbb' -> (L/100, a/128, b/128) or None."""
    try:
        import cv2
        h = str(h).lstrip("#")
        if len(h) != 6:
            return None
        bgr = np.uint8([[[int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]]])
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0][0].astype(np.float32)
        return np.array([lab[0] / 255.0, (lab[1] - 128) / 128.0, (lab[2] - 128) / 128.0], np.float32)
    except Exception:
        return None


def pack(appearance=None, shape=None, shape_quality=None, keypoints=None, box_w=None, box_h=None,
         pose_ratio=None, pose_quality=None, upper_hex=None, lower_hex=None, blur=None,
         view="unknown", distance="medium"):
    """One sample -> (vector float32[INPUT_DIM], validity dict, quality dict).

    keypoints: 17 x 3 in BOX-relative pixels (pose_estimator output) and box_w/box_h
    to normalise them, OR already normalised 0..1 (box_w=box_h=None).
    """
    x = np.zeros(INPUT_DIM, np.float32)
    valid = dict.fromkeys(BRANCHES, False)
    q = dict.fromkeys(QUALITY_KEYS, 0.0)

    def put(name, v):
        a, b = LAYOUT[name]
        x[a:b] = np.asarray(v, np.float32).ravel()[: b - a]

    if appearance is not None:
        a_ = np.asarray(appearance, np.float32).ravel()
        n = float(np.linalg.norm(a_))
        if a_.size == APP_DIM and n > 0 and np.isfinite(a_).all():
            put("appearance", a_ / n)
            valid["appearance"] = True
    if shape is not None:
        s_ = np.asarray(shape, np.float32).ravel()
        if s_.size == SHAPE_DIM and np.isfinite(s_).all() and (shape_quality or 0) > 0.05:
            put("shape", np.clip(s_, 0, 5) / 5.0)
            valid["shape"] = True
            q["shape_q"] = float(np.clip(shape_quality, 0, 1))
    if keypoints is not None:
        k = np.asarray(keypoints, np.float32).reshape(17, 3).copy()
        if box_w and box_h:
            k[:, 0] /= max(1.0, float(box_w))
            k[:, 1] /= max(1.0, float(box_h))
        seen = k[:, 2] >= MIN_KP_CONF
        if seen.sum() >= MIN_POSE_KPS and np.isfinite(k).all():
            k[~seen, :2] = 0.0          # an unseen point has no position - its conf says so
            put("keypoints", k)
            if pose_ratio is not None:
                put("pose_ratio", np.clip(np.asarray(pose_ratio, np.float32), 0, 5) / 5.0)
            valid["pose"] = True
            q["pose_q"] = float(np.clip(pose_quality if pose_quality is not None else k[seen, 2].mean(), 0, 1))
    up, lo = hex_to_lab_scaled(upper_hex) if upper_hex else None, hex_to_lab_scaled(lower_hex) if lower_hex else None
    if up is not None or lo is not None:
        put("colour", np.concatenate([up if up is not None else np.zeros(3, np.float32),
                                      lo if lo is not None else np.zeros(3, np.float32)]))
        valid["colour"] = True
        q["colour_ok"] = 0.5 * (up is not None) + 0.5 * (lo is not None)
    if box_h:
        q["box_h"] = float(np.clip(float(box_h) / BOX_H_SCALE, 0, 1))
    if blur is not None:
        q["blur"] = float(np.clip(float(blur) / BLUR_SCALE, 0, 1))
    put("valid", [float(valid[b]) for b in BRANCHES])
    put("quality", [q[k_] for k_ in QUALITY_KEYS])
    put("view", [float(view == v) for v in VIEWS] if view in VIEWS else [0, 0, 0, 1])
    put("distance", [float(distance == d) for d in DISTANCES] if distance in DISTANCES else [0, 1, 0])
    return x, valid, q


def pack_reid_sample(s):
    """A row from reid_dataset.load_samples() -> pack() output (keypoints there are already 0..1)."""
    return pack(appearance=s.get("appearance"), shape=s.get("shape"), shape_quality=s.get("shape_quality"),
                keypoints=s.get("keypoints"), pose_ratio=s.get("pose_vec"), pose_quality=s.get("pose_quality"),
                upper_hex=s.get("upper_hex"), lower_hex=s.get("lower_hex"), blur=s.get("blur"),
                box_h=s.get("box_h"), view=s.get("view") or "unknown", distance=s.get("distance") or "medium")
