"""Smart Security - turns one frame's 17 pose keypoints (pose_estimator.py)
into a normalised, scale-invariant BODY-PROPORTION vector: Branch C of the
Hybrid Re-ID design, the second half of pose_estimator.py's job.

Explicitly NOT a gait signal: everything here is computed from a SINGLE
frame's keypoint positions (bone-length ratios), never from how keypoints
move between frames. A single frame cannot show how someone walks - only
how their joints are proportioned relative to each other right now. If a
future version adds a real gait signal, it belongs in its own module, not
silently folded into this one.

Same contract as body_shape_extractor.py and cross_cam_reid.py: pure, no DB
access, (vector, quality) or (None, 0.0), never raises.
"""
from __future__ import annotations

import numpy as np

try:
    from smart_security.vision.pose_estimator import KEYPOINT_NAMES
except Exception:  # keep this module importable even if pose_estimator.py can't load (no cv2, etc.)
    KEYPOINT_NAMES = (
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
    )

MIN_KEYPOINT_CONF = 0.30      # a keypoint below this is "not visible", not "at this position"
MIN_BOX_HEIGHT_PX = 100       # below this the keypoints are too coarse/noisy to trust proportions from

# Fixed vector layout - every stored vector means the same four things, in this order.
VECTOR_KEYS = ("shoulder_hip", "arm_torso", "leg_torso", "shoulder_torso")
# How many of the 4 slots this module can ever fill from pure skeleton geometry;
# only arm_torso/leg_torso can ever be "filled in" with a neutral placeholder
# when a side's keypoints are missing (an occluded arm, a leg out of frame) -
# shoulder_hip/shoulder_torso both need the same 4 points as the torso-length
# reference itself, so they are never separately missing once torso is valid.
_NEUTRAL_RATIO = 1.0


def _kp_dict(keypoints):
    return {name: keypoints[i] for i, name in enumerate(KEYPOINT_NAMES)}


def extract_pose_vector(keypoints, box_h):
    """(vector, quality) from a (17, 3) keypoints array (pose_estimator.py's
    output, box-relative pixel coords) + the person box's pixel height, or
    (None, 0.0) when the core shoulder/hip landmarks aren't confidently
    visible at all - with no torso reference, nothing here can be trusted."""
    try:
        kp = _kp_dict(np.asarray(keypoints, dtype=np.float32))

        def visible(name):
            return kp[name][2] >= MIN_KEYPOINT_CONF

        def pt(name):
            return kp[name][:2]

        def dist(a, b):
            return float(np.hypot(*(pt(a) - pt(b))))

        core = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
        if not all(visible(n) for n in core):
            return None, 0.0

        shoulder_width = dist("left_shoulder", "right_shoulder")
        hip_width = dist("left_hip", "right_hip")
        mid_shoulder = (pt("left_shoulder") + pt("right_shoulder")) / 2.0
        mid_hip = (pt("left_hip") + pt("right_hip")) / 2.0
        torso_length = float(np.hypot(*(mid_shoulder - mid_hip)))
        if torso_length < 1e-3 or hip_width < 1e-3:
            return None, 0.0

        def side_arm(side):
            names = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
            if all(visible(n) for n in names):
                return dist(names[0], names[1]) + dist(names[1], names[2])
            return None

        def side_leg(side):
            names = (f"{side}_hip", f"{side}_knee", f"{side}_ankle")
            if all(visible(n) for n in names):
                return dist(names[0], names[1]) + dist(names[1], names[2])
            return None

        arm_lengths = [v for v in (side_arm("left"), side_arm("right")) if v is not None]
        leg_lengths = [v for v in (side_leg("left"), side_leg("right")) if v is not None]

        levels_found = 2  # shoulder_hip + shoulder_torso: always present once torso is valid
        if arm_lengths:
            levels_found += 1
        if leg_lengths:
            levels_found += 1

        arm_ratio = (sum(arm_lengths) / len(arm_lengths)) / torso_length if arm_lengths else _NEUTRAL_RATIO
        leg_ratio = (sum(leg_lengths) / len(leg_lengths)) / torso_length if leg_lengths else _NEUTRAL_RATIO

        vector = np.array([
            shoulder_width / hip_width,
            arm_ratio,
            leg_ratio,
            shoulder_width / torso_length,
        ], dtype=np.float32)

        mean_conf = float(np.mean([kp[n][2] for n in core]))
        size_q = min(1.0, max(0.0, (box_h - MIN_BOX_HEIGHT_PX) / (3.0 * MIN_BOX_HEIGHT_PX)))
        levels_q = levels_found / float(len(VECTOR_KEYS))
        quality = round(0.4 * mean_conf + 0.3 * size_q + 0.3 * levels_q, 3)
        if quality <= 0.0:
            return None, 0.0
        return vector, quality
    except Exception as exc:  # a pose signal is a bonus, never worth the track
        print(f"[PoseFeature] Extraction failed this frame ({exc}); no pose signal for it.")
        return None, 0.0


def cosine(a, b):
    """Cosine similarity, 0.0 for anything missing or mismatched instead of raising."""
    if a is None or b is None:
        return 0.0
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# See body_shape_extractor.similarity(): cosine() of proportion vectors is
# ~1.0 for nearly everyone; this measures the average relative difference.
SIMILARITY_TOLERANCE = 0.20


def similarity(a, b, tolerance=SIMILARITY_TOLERANCE):
    """0..1: how alike two pose-proportion vectors are (1.0 = identical)."""
    if a is None or b is None:
        return 0.0
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    scale = np.maximum((np.abs(a) + np.abs(b)) / 2.0, 1e-6)
    rel = float(np.mean(np.abs(a - b) / scale))
    return max(0.0, 1.0 - rel / float(tolerance))


def blend_vectors(old, new, alpha=0.2):
    """Running average, same convention as body_shape_extractor.blend_vectors()/
    cross_cam_reid.blend_embeddings() - one odd frame (a half-raised arm, a bent
    knee) can't flip the stored profile on its own."""
    if new is None:
        return old
    new = np.asarray(new, dtype=np.float32)
    if old is None:
        return new
    old = np.asarray(old, dtype=np.float32)
    if old.shape != new.shape:
        return new
    return (1.0 - alpha) * old + alpha * new
