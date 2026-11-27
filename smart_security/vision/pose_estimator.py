"""Smart Security - human pose keypoints, "Branch C" of the Hybrid
Clothing-Resistant Re-ID design.

Runs a YOLO-Pose ONNX model (models/yolo11n-pose.onnx) TOP-DOWN on each
already-detected YOLO person box (person_detection.py), instead of as its own
second whole-frame detector - the crop IS "the whole image" to this model, so
no extra NMS/box-matching stage against person_detection's own boxes is
needed; we just take that crop's single best detection. Same model family
(Ultralytics ONNX), same lazy-session-loading and None-on-any-failure
contract as cross_cam_reid.py, so it costs nothing when the model file is
missing or the "pose_reid" setting is off.

Output is the 17 COCO keypoints (nose, eyes, ears, shoulders, elbows,
wrists, hips, knees, ankles), each (x, y, confidence) in the ORIGINAL
person-box pixel coordinates - ready for pose_feature_extractor.py to turn
into normalised proportions. Nothing here claims anything about MOTION: one
frame's keypoints are a POSE, never a gait signal (see pose_feature_extractor.py).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is a hard requirement of the project
    cv2 = None

try:
    from smart_security.hardware import gpu_tuning
except Exception:
    gpu_tuning = None

from smart_security.paths import MODELS_DIR
MODEL_PATH = MODELS_DIR / "yolo11n-pose.onnx"
DEFAULT_INPUT_HW = (256, 256)   # used only if the model's own input shape isn't static
NUM_KEYPOINTS = 17
MIN_BOX_CONF = 0.25              # the crop's own best detection must clear this to be trusted at all
MIN_KEYPOINT_CONF = 0.30         # a keypoint below this is treated as "not visible", not as a bad position

KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

_onnx_session = None
_onnx_tried = False
_input_hw = None


def pose_available():
    """True once the pose model is loaded (or loads successfully on this call)."""
    return _get_session() is not None


def _get_session():
    global _onnx_session, _onnx_tried, _input_hw
    if _onnx_session is not None or _onnx_tried:
        return _onnx_session
    _onnx_tried = True
    if cv2 is None or not MODEL_PATH.is_file():
        return None
    try:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        available = (gpu_tuning.filter_providers(ort.get_available_providers()) if gpu_tuning is not None else ort.get_available_providers())
        if "CUDAExecutionProvider" in available and os.environ.get("SMALL_MODELS_GPU", "0") == "1":  # tiny model: faster on CPU here, and saves the 2 GB card's memory
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if gpu_tuning is not None:
                gpu_tuning.enable_cuda_blocking_sync()
                providers = gpu_tuning.with_cuda_options(providers)
        else:
            providers = ["CPUExecutionProvider"]
        _onnx_session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=providers)
        shape = _onnx_session.get_inputs()[0].shape  # e.g. [1, 3, 256, 256] or [1, 3, 'h', 'w']
        try:
            h, w = int(shape[2]), int(shape[3])
            _input_hw = (h, w)
        except (TypeError, ValueError):
            _input_hw = DEFAULT_INPUT_HW
        used = _onnx_session.get_providers()
        print(f"[PoseEstimator] Pose model loaded: {MODEL_PATH.name} (using {used[0] if used else '?'})")
    except Exception as exc:
        print(f"[PoseEstimator] Pose model unavailable ({exc}); no pose signal.")
        _onnx_session = None
    return _onnx_session


def _decode_pose_output(raw, conf_threshold=MIN_BOX_CONF):
    """Pure decode of one Ultralytics-pose ONNX output tensor -> the single best
    detection's (box_conf, keypoints[17,3]) in the MODEL's input-pixel space, or
    None if nothing clears conf_threshold. Kept separate from the ONNX session so
    it can be unit-tested with a synthetic array (no model file needed).

    `raw` is the model's output0, shape (1, 56, N) or (56, N): rows 0-3 = box
    (cx, cy, w, h), row 4 = box confidence, rows 5.. = 17 keypoints x (x, y, conf).
    """
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] != 5 + NUM_KEYPOINTS * 3:
        return None
    box_conf = arr[4]
    best_i = int(np.argmax(box_conf))
    if box_conf[best_i] < conf_threshold:
        return None
    kpts = arr[5:, best_i].reshape(NUM_KEYPOINTS, 3)
    return float(box_conf[best_i]), kpts


def estimate_pose_from_box(frame, box):
    """17-keypoint pose for one YOLO person box, in that box's own pixel
    coordinates (x, y relative to the box's top-left, NOT the full frame) -
    this is what pose_feature_extractor.py expects. None on any failure
    (no model, inference error, nothing confidently detected in the crop) -
    never raises."""
    session = _get_session()
    if session is None or cv2 is None or frame is None or box is None:
        return None
    try:
        h, w = frame.shape[:2]
        x1 = max(0, int(box["x1"])); y1 = max(0, int(box["y1"]))
        x2 = min(w, int(box["x2"])); y2 = min(h, int(box["y2"]))
        box_w, box_h = x2 - x1, y2 - y1
        if box_w < 20 or box_h < 40:
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        in_h, in_w = _input_hw or DEFAULT_INPUT_HW
        resized = cv2.resize(crop, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: chw})[0]
        decoded = _decode_pose_output(output)
        if decoded is None:
            return None
        box_conf, kpts = decoded
        # Scale keypoints from the model's input space back to the ORIGINAL
        # crop's pixel space (box-relative, not full-frame).
        sx, sy = box_w / float(in_w), box_h / float(in_h)
        kpts = kpts.copy()
        kpts[:, 0] *= sx
        kpts[:, 1] *= sy
        return {"keypoints": kpts, "box_conf": box_conf, "box_w": box_w, "box_h": box_h}
    except Exception as exc:
        print(f"[PoseEstimator] Pose inference failed on this frame ({exc}); no pose signal for it.")
        if gpu_tuning is not None and gpu_tuning.report_failure(exc, "pose"):
            global _onnx_session, _onnx_tried
            _onnx_session, _onnx_tried = None, False  # reload on the CPU next call
        return None
