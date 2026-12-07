"""Smart Security - cross-camera appearance signal, used to help the face match
across cameras when the face score alone is borderline (see app.py:
assign_unknown_code - clothing/appearance is NEVER used by itself).

extract_embedding() is OSNet-only (models/osnet_x0_25.onnx), by request - it
does NOT fall back to a colour histogram. Without that model file (or if
onnxruntime/inference fails), it returns None: no appearance signal for that
frame, and cross-camera matching falls back to face-only (same as the
"Cross-Camera Matching" setting being OFF). Run export_osnet_onnx.py once (on
a PC with internet) to create the model file; _colour_embedding() is kept in
this file for reference/manual use but is not called automatically.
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
except Exception:  # optional helper; the app still works without it
    gpu_tuning = None

WEIGHT_CHOICES = ("0", "0.15", "0.25", "0.35")

# ---- shared body-region geometry (used by both extractors) -----------------
BAND_GAP = 0.15                 # skip this x face-height below the chin (collar/shadow)
BAND_HEIGHT = 1.1                # each band's height, in face-heights
HALF_WIDTH = 1.4                 # region half-width, in face-widths (shoulders > face width)
MIN_BAND_PX = 6

# ---- colour-histogram extractor (fallback, always available) ---------------
HUE_BINS, SAT_BINS = 10, 6        # coarse on purpose: robust, not fingerprint-precise

# ---- OSNet extractor (preferred, needs models/osnet_x0_25.onnx) ------------
from smart_security.paths import MODELS_DIR
MODEL_PATH = MODELS_DIR / "osnet_x0_25.onnx"
OSNET_INPUT_HW = (256, 128)       # OSNet's standard ReID input: height x width
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_onnx_session = None
_onnx_tried = False


def parse_weight(value, default=0.25):
    """Clothing-influence weight from a stored setting value, with a safe fallback."""
    text = str(value if value is not None else "")
    return float(text) if text in WEIGHT_CHOICES else float(default)


def _body_region(det, frame_shape):
    """Torso+legs box (full-frame pixels) below a face detection, or None."""
    h, w = frame_shape[:2]
    fx1, fy1, fx2, fy2 = (float(det[k]) for k in ("x1", "y1", "x2", "y2"))
    fw, fh = max(1.0, fx2 - fx1), max(1.0, fy2 - fy1)
    cx = (fx1 + fx2) / 2.0
    half_w = fw * HALF_WIDTH
    x1, x2 = max(0.0, cx - half_w), min(float(w), cx + half_w)
    top = fy2 + BAND_GAP * fh
    bottom = min(top + BAND_HEIGHT * fh * 2.0, float(h))
    if x2 - x1 < MIN_BAND_PX or bottom - top < MIN_BAND_PX:
        return None
    return int(x1), int(top), int(x2), int(bottom)


def osnet_available():
    """True once the OSNet model is loaded (or loads successfully on this call)."""
    return _get_session() is not None


def _get_session():
    global _onnx_session, _onnx_tried
    if _onnx_session is not None or _onnx_tried:
        return _onnx_session
    _onnx_tried = True
    if cv2 is None or not MODEL_PATH.is_file():
        return None
    try:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # a tiny model; don't steal threads from face/YOLO
        # Same pattern as face_detection.py / person_detection.py: try the GPU
        # provider first (if this onnxruntime build and this machine actually
        # have one), fall back to CPU otherwise. OSNet is a tiny model, so this
        # mostly matters when the CPU is already busy with face/person models.
        available = (gpu_tuning.filter_providers(ort.get_available_providers()) if gpu_tuning is not None else ort.get_available_providers())
        if "CUDAExecutionProvider" in available and os.environ.get("SMALL_MODELS_GPU", "0") == "1":  # tiny model: faster on CPU here, and saves the 2 GB card's memory
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if gpu_tuning is not None:
                gpu_tuning.enable_cuda_blocking_sync()
                providers = gpu_tuning.with_cuda_options(providers)
        else:
            providers = ["CPUExecutionProvider"]
        _onnx_session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=providers)
        used = _onnx_session.get_providers()
        print(f"[CrossCamReID] OSNet model loaded: {MODEL_PATH.name} (using {used[0] if used else '?'})")
    except Exception as exc:
        print(f"[CrossCamReID] OSNet model unavailable ({exc}); using colour-only matching.")
        _onnx_session = None
    return _onnx_session


def _osnet_embedding_region(frame, region):
    """Run OSNet on one full-frame pixel region (x1, y1, x2, y2); None on any failure."""
    session = _get_session()
    if session is None or region is None:
        return None
    x1, y1, x2, y2 = region
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    try:
        resized = cv2.resize(crop, (OSNET_INPUT_HW[1], OSNET_INPUT_HW[0]), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        chw = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: chw})[0]
        vec = np.asarray(output, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-6 else None
    except Exception as exc:
        print(f"[CrossCamReID] OSNet inference failed on this frame ({exc}); no appearance signal for it.")
        if gpu_tuning is not None and gpu_tuning.report_failure(exc, "OSNet"):
            global _onnx_session, _onnx_tried
            _onnx_session, _onnx_tried = None, False  # reload on the CPU next call
        return None


def _osnet_embedding(frame, det):
    return _osnet_embedding_region(frame, _body_region(det, frame.shape))


def extract_embedding_from_box(frame, box):
    """OSNet embedding straight from a full person box (YOLO person detection), used
    when there is no face at all to anchor a torso+legs region off of (back turned,
    hood, mask). Same model, same None-on-failure contract as extract_embedding()."""
    if cv2 is None or frame is None or box is None:
        return None
    h, w = frame.shape[:2]
    x1 = max(0, int(box["x1"])); y1 = max(0, int(box["y1"]))
    x2 = min(w, int(box["x2"])); y2 = min(h, int(box["y2"]))
    if x2 - x1 < MIN_BAND_PX or y2 - y1 < MIN_BAND_PX:
        return None
    return _osnet_embedding_region(frame, (x1, y1, x2, y2))


def _band_hist(frame, x1, x2, y1, y2):
    x1, x2, y1, y2 = int(x1), int(x2), int(y1), int(y2)
    if x2 - x1 < MIN_BAND_PX or y2 - y1 < MIN_BAND_PX:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [HUE_BINS, SAT_BINS], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist.flatten().astype(np.float32)


def _colour_embedding(frame, det):
    region = _body_region(det, frame.shape)
    if region is None:
        return None
    x1, y1, x2, y2 = region
    mid = y1 + (y2 - y1) // 2
    torso = _band_hist(frame, x1, x2, y1, mid)
    legs = _band_hist(frame, x1, x2, mid, y2)
    if torso is None and legs is None:
        return None
    zeros = np.zeros(HUE_BINS * SAT_BINS, dtype=np.float32)
    vec = np.concatenate([torso if torso is not None else zeros,
                           legs if legs is not None else zeros])
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else None


def extract_embedding(frame, det):
    """Appearance signature for a detection: OSNet only.

    By request, this does NOT fall back to the colour histogram - if the
    OSNet model file is missing or inference fails, this returns None (no
    appearance signal for that frame) instead of silently using clothing
    colour, so it is always clear which method actually matched a visitor.
    _colour_embedding() is kept below for reference/testing but is no longer
    called automatically.
    """
    if cv2 is None or frame is None or det is None:
        return None
    return _osnet_embedding(frame, det)


def blend_embeddings(old, new, alpha=0.2):
    """Running average of a track's/visitor's appearance signature across sightings.

    The first call (old is None) just returns the new vector. After that, the
    new sighting only nudges the stored signature (alpha=0.2), so one odd frame
    cannot flip the identity on its own. Falls back to the new vector alone
    when the shapes differ (e.g. an old colour-only entry meeting a new OSNet
    vector after the model file was added) rather than crashing.
    """
    if new is None:
        return old
    new = np.asarray(new, dtype=np.float32)
    if old is None:
        return new
    old = np.asarray(old, dtype=np.float32)
    if old.shape != new.shape:
        return new
    out = (1.0 - alpha) * old + alpha * new
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 1e-6 else new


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


if not MODEL_PATH.is_file():
    # (When it exists, nothing is printed here: app.apply_osnet_model_choice() picks the model chosen in
    # Settings and logs "Clothing model: ..." - this default file may not be the one in use.)
    print("[CrossCamReID] No OSNet model file yet (models/osnet_x0_25.onnx) - "
          "run export_osnet_onnx.py once. Until then, cross-camera appearance "
          "matching is off and matching is by face only.")


def blend(face_score, appearance_score, weight):
    """Combine a face-match score with the appearance score.

    Appearance never outweighs the face: weight tops out at 0.35 (Settings ->
    Access -> Clothing Influence), so it can only pull a borderline face score
    up (or down) a little, never turn a clear non-match into a match or a
    clear match into a non-match.
    """
    if weight <= 0:
        return float(face_score)
    appearance_score = max(0.0, min(1.0, float(appearance_score)))
    return float(face_score) * (1.0 - weight) + appearance_score * weight
