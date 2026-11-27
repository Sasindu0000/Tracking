"""Smart Security - YOLO11n person detection / segmentation (ONNX Runtime).

Model file (exported once with export_yolo_model.bat):
    models/yolo11n-seg.onnx   (recommended: box + person mask)
    models/yolo11n.onnx       (fallback: box only)

Why: the face detector only finds people whose face is visible. The person model
finds the whole body (also from the back / with a hood), and the segmentation
mask gives the exact body pixels, so clothes colour is read from the person and
never from the wall, floor or door behind them.

Ultralytics YOLO11 ONNX export format (static 640x640, opset 12+):
    input  images   [1, 3, 640, 640]  RGB, 0..1, letterboxed with grey (114) padding
    output0         [1, 4+80(+32), 8400]  cx, cy, w, h, 80 class scores, (32 mask coefficients)
    output1         [1, 32, 160, 160]     mask prototypes (segmentation model only)
Only COCO class 0 ("person") is used.

The ONNX session runs with a small thread count so it does not starve the
InsightFace face models that share the same CPU.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np

try:
    from smart_security.hardware import gpu_tuning
except Exception:  # optional helper
    gpu_tuning = None

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from smart_security.paths import PROJECT_ROOT as BASE_DIR, MODELS_DIR as MODEL_DIR
MODEL_CANDIDATES = [
    os.environ.get("PERSON_MODEL", ""),
    str(MODEL_DIR / "yolo11n-seg.onnx"),
    str(MODEL_DIR / "yolo11n.onnx"),
]
INPUT_SIZE = 640
PERSON_CLASS = 0
SCORE_THRESHOLD = float(os.environ.get("PERSON_SCORE", "0.40"))
NMS_THRESHOLD = 0.50
MASK_THRESHOLD = 0.5
CPU_THREADS = max(1, int(os.environ.get("PERSON_THREADS", "2")))

_lock = threading.Lock()
_session = None
_model_path = ""
_has_masks = False
_error = None
_input_name = "images"
_timing = {"calls": 0, "avg_ms": 0.0}


def model_path():
    for candidate in MODEL_CANDIDATES:
        if candidate and Path(candidate).is_file():
            return candidate
    return ""


def _load():
    """Load the ONNX model once (CUDA when available, otherwise CPU)."""
    global _session, _model_path, _has_masks, _error, _input_name
    if _session is not None:
        return _session
    with _lock:
        if _session is not None:
            return _session
        path = model_path()
        if not path:
            _error = "Model not found. Run export_yolo_model.bat to create models/yolo11n-seg.onnx"
            return None
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = CPU_THREADS
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            if os.environ.get("ORT_SPINNING", "0") != "1":
                # No busy-waiting between runs: lower CPU %, same results.
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                options.add_session_config_entry("session.inter_op.allow_spinning", "0")
            available = (gpu_tuning.filter_providers(ort.get_available_providers()) if gpu_tuning is not None else ort.get_available_providers())
            providers = (["CUDAExecutionProvider"] if "CUDAExecutionProvider" in available else []) + ["CPUExecutionProvider"]
            if gpu_tuning is not None and "CUDAExecutionProvider" in providers:
                gpu_tuning.enable_cuda_blocking_sync()
                providers = gpu_tuning.with_cuda_options(providers)
            session = ort.InferenceSession(path, sess_options=options, providers=providers)
            outputs = session.get_outputs()
            _input_name = session.get_inputs()[0].name
            _has_masks = any(len(o.shape) == 4 for o in outputs)
            _session, _model_path, _error = session, path, None
            print(f"[PersonDetection] Loaded {Path(path).name} ({'box + mask' if _has_masks else 'box only'}) "
                  f"on {session.get_providers()[0]}, {CPU_THREADS} CPU threads")
        except Exception as exc:
            _error = str(exc)
            print("[PersonDetection] Model load failed:", _error)
            return None
    return _session


def get_info():
    """Diagnostics for Settings and /api/runtime-status."""
    path = _model_path or model_path()
    return {
        "model_file": Path(path).name if path else "",
        "model_available": bool(path),
        "model_loaded": _session is not None,
        "masks": _has_masks,
        "providers": _session.get_providers() if _session is not None else [],
        "avg_ms": round(_timing["avg_ms"], 1),
        "calls": _timing["calls"],
        "threads": CPU_THREADS,
        "error": (_error or ("" if path else "Model file not found. Run export_yolo_model.bat (creates models/yolo11n-seg.onnx).")) if _session is None else None,
    }


def _letterbox(frame_bgr):
    """Resize keeping aspect ratio and pad to 640x640 (Ultralytics style)."""
    h, w = frame_bgr.shape[:2]
    ratio = min(INPUT_SIZE / float(w), INPUT_SIZE / float(h))
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (INPUT_SIZE - new_w) // 2, (INPUT_SIZE - new_h) // 2
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return tensor, ratio, pad_x, pad_y


def _run(tensor):
    """Run the model; returns (predictions [N, C], prototypes [32,160,160] or None)."""
    outputs = _session.run(None, {_input_name: tensor})
    preds, protos = None, None
    for out in outputs:
        if out.ndim == 4:
            protos = out[0]
        elif out.ndim == 3:
            preds = out[0]
    return preds, protos


MASK_NMS_PREFILTER = 0.80   # mask-aware NMS: near-identical anchor boxes are merged first (box IoU)
MASK_NMS_OVERLAP = 0.50     # ...then two overlapping boxes are ONE person only if their masks overlap this much


def _mask_aware_keep(xywh, scores, coeffs, protos, order):
    """Greedy NMS that keeps two overlapping boxes when their SEGMENTATION masks barely overlap -
    two people crossing (boxes overlap > NMS_THRESHOLD, bodies do not). Plain box NMS can never
    output two people whose boxes overlap more than NMS_THRESHOLD: the one behind was deleted."""
    c, mh, mw = protos.shape
    scale = mh / float(INPUT_SIZE)
    flat = protos.reshape(c, -1)
    masks = {}

    def mask_of(i):
        if i not in masks:
            m = (coeffs[i] @ flat).reshape(mh, mw) > 0.0          # sigmoid(x) >= 0.5  <=>  x >= 0
            x, y, w, h = xywh[i]
            x1, y1 = max(0, int(x * scale)), max(0, int(y * scale))
            x2, y2 = min(mw, int(np.ceil((x + w) * scale))), min(mh, int(np.ceil((y + h) * scale)))
            box_only = np.zeros_like(m)
            box_only[y1:y2, x1:x2] = m[y1:y2, x1:x2]
            masks[i] = box_only
        return masks[i]

    def box_iou(i, j):
        ax, ay, aw, ah = xywh[i]; bx, by, bw, bh = xywh[j]
        iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)); ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
        inter = iw * ih
        return inter / max(1e-9, aw * ah + bw * bh - inter)

    keep = []
    for i in order:
        same = False
        for k in keep:
            if box_iou(i, k) < NMS_THRESHOLD:
                continue
            mi, mk = mask_of(i), mask_of(k)
            small = min(int(mi.sum()), int(mk.sum()))
            if small == 0 or np.logical_and(mi, mk).sum() / small >= MASK_NMS_OVERLAP:
                same = True   # the same body (or no mask to tell): suppressed as usual
                break
        if not same:
            keep.append(i)
    return keep


def decode(preds, protos, ratio, pad_x, pad_y, frame_w, frame_h, score_threshold=SCORE_THRESHOLD, mask_nms=False):
    """Turn raw YOLO output into person boxes (+ masks) in frame coordinates.

    preds:  [4+80(+32), 8400] (Ultralytics layout) or the transposed [8400, ...].
    protos: [32, 160, 160] or None.
    mask_nms: keep two overlapping boxes whose segmentation masks are different bodies
              (people crossing); off = plain box NMS (previous behaviour).
    Each result: {x1, y1, x2, y2, score, mask?} where mask is a uint8 0/255
    array the size of the box (mask[y - y1, x - x1]).
    """
    if preds is None:
        return []
    preds = np.asarray(preds, dtype=np.float32)
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # -> [8400, C]
    n_mask = protos.shape[0] if protos is not None else 0
    n_class = preds.shape[1] - 4 - n_mask
    scores = preds[:, 4 + PERSON_CLASS]
    keep = scores >= score_threshold
    if not np.any(keep):
        return []
    boxes, scores = preds[keep, :4], scores[keep]
    coeffs = preds[keep, 4 + n_class:4 + n_class + n_mask] if n_mask else None
    # cx, cy, w, h (letterbox pixels) -> x, y, w, h for NMS
    xywh = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2, boxes[:, 2], boxes[:, 3]], axis=1)
    if mask_nms and coeffs is not None and protos is not None:
        pre = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), score_threshold, MASK_NMS_PREFILTER)
        pre = np.array(pre).reshape(-1) if len(pre) else np.array([], dtype=int)
        order = sorted(pre.tolist(), key=lambda i: -scores[i])
        indices = _mask_aware_keep(xywh, scores, coeffs, protos, order)
    else:
        indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), score_threshold, NMS_THRESHOLD)
        indices = np.array(indices).reshape(-1) if len(indices) else []
    results = []
    for i in indices:
        lx1, ly1, lw, lh = xywh[i]
        lx2, ly2 = lx1 + lw, ly1 + lh
        # Undo the letterbox: letterbox pixels -> frame pixels
        x1 = int(max(0, min(frame_w, (lx1 - pad_x) / ratio)))
        y1 = int(max(0, min(frame_h, (ly1 - pad_y) / ratio)))
        x2 = int(max(0, min(frame_w, (lx2 - pad_x) / ratio)))
        y2 = int(max(0, min(frame_h, (ly2 - pad_y) / ratio)))
        if x2 - x1 < 4 or y2 - y1 < 8:
            continue
        item = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": float(scores[i])}
        if coeffs is not None:
            item["mask"] = _box_mask(coeffs[i], protos, (lx1, ly1, lx2, ly2), ratio, pad_x, pad_y, (x1, y1, x2, y2))
        results.append(item)
    return results


def _box_mask(coeff, protos, letter_box, ratio, pad_x, pad_y, frame_box):
    """Mask for one person, cropped to its frame box (uint8, 255 = person)."""
    c, mh, mw = protos.shape
    logits = coeff @ protos.reshape(c, -1)
    mask = (1.0 / (1.0 + np.exp(-logits))).reshape(mh, mw)  # 160x160 for the 640 letterbox
    scale = mh / float(INPUT_SIZE)
    fx1, fy1, fx2, fy2 = frame_box
    # Frame box -> letterbox -> prototype coordinates; crop there, then resize to the box size.
    px1 = max(0, int(np.floor((fx1 * ratio + pad_x) * scale)))
    py1 = max(0, int(np.floor((fy1 * ratio + pad_y) * scale)))
    px2 = min(mw, max(px1 + 1, int(np.ceil((fx2 * ratio + pad_x) * scale))))
    py2 = min(mh, max(py1 + 1, int(np.ceil((fy2 * ratio + pad_y) * scale))))
    crop = mask[py1:py2, px1:px2]
    crop = cv2.resize(crop, (max(1, fx2 - fx1), max(1, fy2 - fy1)), interpolation=cv2.INTER_LINEAR)
    return ((crop >= MASK_THRESHOLD) * 255).astype(np.uint8)


def detect_people(frame_bgr, score_threshold=SCORE_THRESHOLD, mask_nms=False):
    """Detect people in a BGR frame. Returns [] when the model is missing.
    mask_nms=True keeps two crossing people whose boxes overlap (see decode)."""
    if frame_bgr is None or cv2 is None or _load() is None:
        return []
    try:
        started = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        tensor, ratio, pad_x, pad_y = _letterbox(frame_bgr)
        preds, protos = _run(tensor)
        people = decode(preds, protos, ratio, pad_x, pad_y, w, h, score_threshold, mask_nms=mask_nms)
        elapsed = (time.perf_counter() - started) * 1000.0
        _timing["calls"] += 1
        _timing["avg_ms"] = elapsed if _timing["calls"] == 1 else _timing["avg_ms"] * 0.9 + elapsed * 0.1
        return people
    except Exception as exc:
        global _error, _session
        _error = str(exc)
        print("[PersonDetection] Inference error:", _error)
        if gpu_tuning is not None and gpu_tuning.report_failure(exc, "person detection"):
            with _lock:
                _session = None  # reloads on the CPU on the next call
        return []


def face_in_person(face, person):
    """Score how well a face box belongs to a person box (None = not this person).

    The face must lie (almost) completely inside the person box and near its top.
    This works for a full body far away AND for a close person whose box only
    shows the head and shoulders (face then fills most of the box).
    Lower score = better match.
    """
    fx1, fy1, fx2, fy2 = (float(face[k]) for k in ("x1", "y1", "x2", "y2"))
    px1, py1, px2, py2 = (float(person[k]) for k in ("x1", "y1", "x2", "y2"))
    fw, fh = max(1.0, fx2 - fx1), max(1.0, fy2 - fy1)
    tol = 0.20 * max(fw, fh)  # boxes from two models never line up exactly
    ix = max(0.0, min(fx2, px2 + tol) - max(fx1, px1 - tol))
    iy = max(0.0, min(fy2, py2 + tol) - max(fy1, py1 - tol))
    if ix * iy < 0.70 * fw * fh:
        return None
    # Distance from the top of the person box (hair / hat) to the top of the face,
    # in face heights. A face far below the top belongs to someone in front.
    head_gap = (fy1 - py1) / fh
    if head_gap > 1.6:
        return None
    # A face much wider than the body box is not this person either.
    if fw > 1.3 * (px2 - px1 + 2 * tol):
        return None
    # A person's face sits near the horizontal centre of their own body box. In a
    # group, neighbours' boxes overlap and a face can lie inside someone else's
    # box at the right height too - only its off-centre position gives that away.
    off_centre = abs((fx1 + fx2) / 2.0 - (px1 + px2) / 2.0) / max(fw, (px2 - px1) / 2.0)
    return max(0.0, head_gap) + 0.8 * off_centre + ((px2 - px1) * (py2 - py1)) / (fw * fh * 400.0)


def face_person_scores(face, people):
    """[(score, person)] for every person box this face could belong to, best first."""
    out = []
    for p in people:
        score = face_in_person(face, p)
        if score is not None:
            out.append((score, p))
    out.sort(key=lambda t: t[0])
    return out


def match_face_to_person(face, people):
    """Return the person box this face belongs to (or None)."""
    best, best_score = None, None
    for p in people:
        score = face_in_person(face, p)
        if score is not None and (best is None or score < best_score):
            best, best_score = p, score
    return best
