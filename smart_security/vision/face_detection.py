"""Smart Security face detection with Facenox 2-class ONNX anti-spoofing.

Required model:
    models/best_model_quantized.onnx

The Facenox model expects RGB crops, letterboxed to 128x128, normalized to
[0, 1], then CHW float32. Output logits are [real, spoof].

Performance notes:
- Only the InsightFace 'detection', 'recognition' and 'genderage' models are
  loaded. 'genderage' is a small 96x96 model that gives the age / gender used by
  the appearance analysis (Phase 1). The landmark_2d_106 / landmark_3d_68 models
  in buffalo_l are not used and stay unloaded. Set FACE_GENDERAGE=0 to skip the
  genderage model on a very slow PC (age / gender are then left empty).
- The detector canvas defaults to 640x480 instead of 640x640. app.py resizes
  frames to 640 px wide before detection, so a 16:9 frame (640x360) and a 4:3
  frame (640x480) are both detected at the same scale as before, with less
  empty padding to process. Override with FACE_DET_SIZE, e.g. "640x640".
"""
from __future__ import annotations

import threading
import os
import time
from pathlib import Path

import numpy as np

try:
    from smart_security.hardware import gpu_tuning
except Exception:  # optional helper; the app still works without it
    gpu_tuning = None

_model_lock = threading.Lock()
_face_app = None
_face_app_error = None
_face_session_providers = {}
_spoof_session = None
_spoof_error = None
_spoof_input_name = None
_spoof_output_name = None

from smart_security.paths import PROJECT_ROOT as BASE_DIR, MODELS_DIR
SPOOF_MODEL_PATH = MODELS_DIR / "best_model_quantized.onnx"
MODEL_SIZE = 128
BBOX_EXPANSION = 1.5
# Facenox demo default is probability threshold 0.5, equivalent to real_logit - spoof_logit >= 0.
REAL_LOGIT_MARGIN = 0.0
DEBUG_ANTISPOOF = os.environ.get("ANTISPOOF_DEBUG", "0") == "1"

# InsightFace modules actually used by this project.
FACE_MODULES = ["detection", "recognition"]
if os.environ.get("FACE_GENDERAGE", "1") != "0":
    FACE_MODULES.append("genderage")


def _parse_det_size(text, default=(640, 480)):
    """Parse 'WIDTHxHEIGHT'; both values must be multiples of 32."""
    try:
        w, h = (int(v) for v in str(text).lower().replace("×", "x").split("x"))
        if w >= 160 and h >= 160 and w % 32 == 0 and h % 32 == 0:
            return (w, h)
    except (TypeError, ValueError):
        pass
    return default


DET_SIZE = _parse_det_size(os.environ.get("FACE_DET_SIZE", "640x480"))


# ---------------- CPU threads (no effect on accuracy) ----------------
# ONNX Runtime uses every CPU core per session by default, and its threads keep
# "spinning" (busy-waiting) after each run. With several models plus RTSP decoding
# on a 6-core CPU this oversubscribes the CPU: higher CPU %, and often slower.
# The models and their results are unchanged; only scheduling changes.
def _env_int(name, default, low, high):
    try:
        return max(low, min(high, int(os.environ.get(name, default))))
    except (TypeError, ValueError):
        return default


CPU_CORES = os.cpu_count() or 4
FACE_THREADS = _env_int("FACE_THREADS", max(2, min(4, CPU_CORES // 2)), 1, 32)   # i5-8500 (6 cores) -> 3
SPOOF_THREADS = _env_int("SPOOF_THREADS", 1, 1, 8)
ORT_SPINNING = os.environ.get("ORT_SPINNING", "0") == "1"  # 0 = no busy-waiting (lower CPU %)


def make_session_options(threads):
    """ONNX Runtime options shared by all models in the project."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if not ORT_SPINNING:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _apply_thread_options(app):
    """Re-create InsightFace's sessions with our thread options.

    insightface.FaceAnalysis does not pass SessionOptions through, so after it has
    loaded the models each session is opened again from the same .onnx file with
    the same execution providers (CUDA stays CUDA). Input/output names and shapes
    are identical, so the model objects keep working unchanged.
    """
    import onnxruntime as ort

    options = make_session_options(FACE_THREADS)
    for task, model in getattr(app, "models", {}).items():
        session, path = getattr(model, "session", None), getattr(model, "model_file", None)
        if session is None or not path:
            continue
        try:
            providers = session.get_providers()
            if gpu_tuning is not None:
                providers = gpu_tuning.with_cuda_options(providers)
            model.session = ort.InferenceSession(path, sess_options=options, providers=providers)
        except Exception as exc:
            print(f"[FaceDetection] Thread options not applied to {task}: {exc}")


def get_thread_info():
    return {"cpu_cores": CPU_CORES, "face_threads": FACE_THREADS, "spoof_threads": SPOOF_THREADS,
            "ort_spinning": ORT_SPINNING}

# Rolling inference timing (milliseconds) for the dashboard diagnostics endpoint.
_timing_lock = threading.Lock()
_timing = {"face_calls": 0, "face_avg_ms": 0.0, "spoof_calls": 0, "spoof_avg_ms": 0.0}


def _record_timing(prefix, elapsed_ms):
    with _timing_lock:
        _timing[prefix + "_calls"] += 1
        avg = _timing[prefix + "_avg_ms"]
        # Exponential moving average; the first sample is used as-is.
        _timing[prefix + "_avg_ms"] = elapsed_ms if _timing[prefix + "_calls"] == 1 else avg * 0.9 + elapsed_ms * 0.1


def get_face_app():
    """Load InsightFace face detector/recognizer, preferring CUDA when available."""
    global _face_app, _face_app_error, _face_session_providers
    if _face_app is not None:
        return _face_app
    with _model_lock:
        if _face_app is not None:
            return _face_app
        try:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis

            available = (gpu_tuning.filter_providers(ort.get_available_providers()) if gpu_tuning is not None else ort.get_available_providers())
            providers = (
                (["CUDAExecutionProvider"] if "CUDAExecutionProvider" in available else [])
                + ["CPUExecutionProvider"]
            )
            if "CUDAExecutionProvider" in providers and gpu_tuning is not None:
                gpu_tuning.enable_cuda_blocking_sync()  # before the first CUDA session
            app = FaceAnalysis(name="buffalo_l", allowed_modules=FACE_MODULES, providers=providers)
            app.prepare(ctx_id=0 if "CUDAExecutionProvider" in providers else -1,
                        det_size=DET_SIZE)
            _apply_thread_options(app)
            # Report the providers each ONNX session really uses. Requesting CUDA does not
            # guarantee it: a missing CUDA/cuDNN DLL makes ONNX Runtime fall back to CPU.
            actual = {}
            for task, model in getattr(app, "models", {}).items():
                session = getattr(model, "session", None)
                if session is not None:
                    try:
                        actual[task] = session.get_providers()
                    except Exception:
                        actual[task] = []
            _face_session_providers = actual
            _face_app = app
            _face_app_error = None
            print("[FaceDetection] InsightFace buffalo_l loaded; modules:", list(actual.keys()),
                  "det_size:", DET_SIZE, f"| {FACE_THREADS} threads/model, spinning {'ON' if ORT_SPINNING else 'OFF'}")
            print("[FaceDetection] ONNX Runtime available providers:", available)
            for task, used in actual.items():
                print(f"[FaceDetection]   {task}: {used[0] if used else 'unknown'}")
            if "CUDAExecutionProvider" in providers and not all(
                    used and used[0] == "CUDAExecutionProvider" for used in actual.values()):
                print("[FaceDetection] WARNING: CUDA was requested but at least one model is running on CPU. "
                      "Check onnxruntime-gpu, CUDA and cuDNN versions.")
        except Exception as exc:
            _face_app_error = str(exc)
            print("[FaceDetection] InsightFace load failed:", _face_app_error)
            return None
    return _face_app


def get_face_app_error():
    return _face_app_error


def get_liveness_info():
    """Diagnostics for the Facenox two-class model."""
    return {
        "model_path": str(SPOOF_MODEL_PATH),
        "model_available": SPOOF_MODEL_PATH.is_file(),
        "model_loaded": _spoof_session is not None,
        "model_name": "Facenox MiniFASNetV2-SE best_model_quantized.onnx",
        "input_size": MODEL_SIZE,
        "expected_output": "[real, spoof] logits",
        "providers": _spoof_session.get_providers() if _spoof_session is not None else [],
        "error": _spoof_error,
    }


def _get_spoof_session():
    global _spoof_session, _spoof_error, _spoof_input_name, _spoof_output_name
    if _spoof_session is not None:
        return _spoof_session
    with _model_lock:
        if _spoof_session is not None:
            return _spoof_session
        if not SPOOF_MODEL_PATH.is_file():
            _spoof_error = f"Anti-spoof model not found: {SPOOF_MODEL_PATH}"
            print("[AntiSpoof]", _spoof_error)
            return None
        try:
            import onnxruntime as ort

            available = (gpu_tuning.filter_providers(ort.get_available_providers()) if gpu_tuning is not None else ort.get_available_providers())
            # Quantized operators commonly execute on CPU; CUDA is still preferred
            # where supported, with CPU fallback for unsupported operators.
            selected = (
                (["CUDAExecutionProvider"] if "CUDAExecutionProvider" in available else [])
                + ["CPUExecutionProvider"]
            )
            if "CUDAExecutionProvider" in selected and gpu_tuning is not None:
                gpu_tuning.enable_cuda_blocking_sync()
                selected = gpu_tuning.with_cuda_options(selected)
            session = ort.InferenceSession(str(SPOOF_MODEL_PATH), sess_options=make_session_options(SPOOF_THREADS),
                                           providers=selected)
            inp = session.get_inputs()[0]
            out = session.get_outputs()[0]
            shape = inp.shape
            if len(shape) != 4 or shape[-2:] != [MODEL_SIZE, MODEL_SIZE]:
                raise ValueError(f"Unexpected model input shape {shape}; expected [N,3,128,128]")
            if len(out.shape) != 2 or out.shape[-1] != 2:
                raise ValueError(f"Unexpected model output shape {out.shape}; expected [N,2]")
            _spoof_input_name = inp.name
            _spoof_output_name = out.name
            _spoof_session = session
            _spoof_error = None
            print("[AntiSpoof] Facenox quantized ONNX loaded.")
            print("[AntiSpoof] Available providers:", available)
            print("[AntiSpoof] Session providers:", session.get_providers())
            print("[AntiSpoof] Input:", inp.name, inp.shape, inp.type)
            print("[AntiSpoof] Output:", out.name, out.shape, out.type)
        except Exception as exc:
            _spoof_error = str(exc)
            print("[AntiSpoof] Model load failed:", _spoof_error)
            return None
    return _spoof_session


def _letterbox_rgb(image_rgb, size=MODEL_SIZE):
    """Match facenox preprocess: aspect-preserving resize, REFLECT_101 padding."""
    import cv2

    h, w = image_rgb.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Empty face crop")
    ratio = float(size) / max(h, w)
    new_w = max(1, int(w * ratio))
    new_h = max(1, int(h * ratio))
    interpolation = cv2.INTER_LANCZOS4 if ratio > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interpolation)
    delta_w, delta_h = size - new_w, size - new_h
    left, right = delta_w // 2, delta_w - delta_w // 2
    top, bottom = delta_h // 2, delta_h - delta_h // 2
    # REFLECT_101 requires valid crop sizes; replicate is a safe fallback for tiny crops.
    border_type = cv2.BORDER_REFLECT_101 if min(new_w, new_h) > 1 else cv2.BORDER_REPLICATE
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, border_type)
    return padded.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0


def _crop_face_rgb(frame_bgr, bbox):
    """Crop a square, expanded face from BGR frame, then return RGB crop."""
    import cv2

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
    y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
    bw, bh = x2 - x1, y2 - y1
    if bw < 2 or bh < 2:
        raise ValueError("Face bounding box is too small")
    side = max(bw, bh)
    crop_side = max(2, int(round(side * BBOX_EXPANSION)))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left = int(round(cx - crop_side / 2))
    top = int(round(cy - crop_side / 2))
    right, bottom = left + crop_side, top + crop_side

    pad_l, pad_t = max(0, -left), max(0, -top)
    pad_r, pad_b = max(0, right - w), max(0, bottom - h)
    sx1, sy1, sx2, sy2 = max(0, left), max(0, top), min(w, right), min(h, bottom)
    crop = frame_bgr[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        raise ValueError("Face crop falls outside the image")
    border_type = cv2.BORDER_REFLECT_101 if min(crop.shape[:2]) > 1 else cv2.BORDER_REPLICATE
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, border_type)
    if crop.shape[0] != crop_side or crop.shape[1] != crop_side:
        crop = cv2.resize(crop, (crop_side, crop_side), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def predict_liveness(frame, bbox, live_threshold=0.5, spoof_threshold=0.5, spoof_margin=0.0):
    """Return LIVE/SPOOF/UNCERTAIN using Facenox two-class [real, spoof] logits."""
    session = _get_spoof_session()
    if session is None or frame is None:
        return {
            "liveness": "UNKNOWN", "live_score": 0.0, "print_score": 0.0,
            "replay_score": 0.0, "spoof_score": 0.0, "real_logit": 0.0,
            "spoof_logit": 0.0, "logit_diff": 0.0,
        }
    try:
        started = time.perf_counter()
        crop_rgb = _crop_face_rgb(frame, bbox)
        tensor = _letterbox_rgb(crop_rgb)
        output = session.run([_spoof_output_name], {_spoof_input_name: tensor})[0]
        _record_timing("spoof", (time.perf_counter() - started) * 1000.0)
        logits = np.asarray(output, dtype=np.float32).reshape(-1)
        if logits.size != 2:
            raise ValueError(f"Expected 2 output logits [real, spoof], got {logits.size}")
        real_logit, spoof_logit = float(logits[0]), float(logits[1])
        diff = real_logit - spoof_logit
        # Softmax scores are for display only; classification follows repo's logit-difference rule.
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        probs = exp / max(float(exp.sum()), 1e-12)
        real_score, spoof_score = float(probs[0]), float(probs[1])
        # The upstream demo's 0.5 probability threshold maps to a zero logit difference.
        if diff >= REAL_LOGIT_MARGIN:
            label = "LIVE"
        else:
            label = "SPOOF"
        # Per-face logging on every inference can flood the terminal and add overhead.
        # Enable detailed diagnostics only when explicitly requested.
        if DEBUG_ANTISPOOF:
            print(f"[AntiSpoof] real={real_score:.3f} spoof={spoof_score:.3f} "
                  f"real_logit={real_logit:.3f} spoof_logit={spoof_logit:.3f} diff={diff:.3f}")
        return {
            "liveness": label,
            "live_score": real_score,
            "print_score": 0.0,
            "replay_score": 0.0,
            "spoof_score": spoof_score,
            "real_logit": real_logit,
            "spoof_logit": spoof_logit,
            "logit_diff": diff,
        }
    except Exception as exc:
        global _spoof_error
        _spoof_error = str(exc)
        print("[AntiSpoof] Inference error:", _spoof_error)
        if gpu_tuning is not None and gpu_tuning.report_failure(exc, "anti-spoofing"):
            _drop_gpu_sessions()
        return {
            "liveness": "UNKNOWN", "live_score": 0.0, "print_score": 0.0,
            "replay_score": 0.0, "spoof_score": 0.0, "real_logit": 0.0,
            "spoof_logit": 0.0, "logit_diff": 0.0,
        }


def detect_faces(frame, confidence_threshold: float = 0.40, check_liveness: bool = True):
    """Detect faces in an OpenCV BGR frame and optionally classify liveness."""
    face_app = get_face_app()
    if face_app is None or frame is None:
        return []
    try:
        started = time.perf_counter()
        faces = face_app.get(frame)
        _record_timing("face", (time.perf_counter() - started) * 1000.0)
        detections = []
        for face in faces:
            bbox = getattr(face, "bbox", None)
            if bbox is None or len(bbox) < 4:
                continue
            score = float(getattr(face, "det_score", 0.0))
            if score < float(confidence_threshold):
                continue
            x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
            item = {
                "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": score,
                "embedding": getattr(face, "normed_embedding", None),
                # 5 landmarks (eyes, nose, mouth corners): app.py uses them to tell a
                # clear, camera-facing face from a turned / looking-down one.
                "kps": ([[float(p[0]), float(p[1])] for p in face.kps]
                        if getattr(face, "kps", None) is not None else None),
                # From the 'genderage' model (None when it is not loaded).
                "age": getattr(face, "age", None),
                "gender": getattr(face, "sex", None),
            }
            item.update(predict_liveness(frame, (x1, y1, x2, y2)) if check_liveness else {
                "liveness": "OFF", "live_score": 0.0, "print_score": 0.0,
                "replay_score": 0.0, "spoof_score": 0.0,
            })
            detections.append(item)
        return detections
    except Exception as exc:
        print(f"[FaceDetection] Inference error: {exc}")
        if gpu_tuning is not None and gpu_tuning.report_failure(exc, "face detection"):
            _drop_gpu_sessions()
        return []


def _drop_gpu_sessions():
    """After a GPU crash: forget the CUDA-backed models so the next call reloads
    them on the CPU (gpu_tuning.filter_providers no longer offers CUDA)."""
    global _face_app, _spoof_session
    with _model_lock:
        _face_app = None
        _spoof_session = None


def draw_detections(frame, detections, color=(0, 220, 120)):
    """Draw face boxes; anti-spoofing colors are green=LIVE, red=SPOOF."""
    import cv2
    output = frame.copy()
    for face in detections:
        x1, y1, x2, y2 = (int(face[k]) for k in ("x1", "y1", "x2", "y2"))
        state = str(face.get("liveness", "UNKNOWN")).upper()
        if state == "LIVE":
            box_color = (0, 200, 0)
        elif state == "SPOOF":
            box_color = (0, 0, 255)
        else:
            box_color = color
        cv2.rectangle(output, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)
    return output


def get_runtime_info():
    try:
        import onnxruntime as ort
        available = (gpu_tuning.filter_providers(ort.get_available_providers()) if gpu_tuning is not None else ort.get_available_providers())
    except Exception as exc:
        available = []
        runtime_error = str(exc)
    else:
        runtime_error = None
    with _timing_lock:
        timing = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in _timing.items()}
    return {
        "model": "InsightFace buffalo_l",
        "loaded_modules": list(_face_session_providers.keys()),
        "det_size": list(DET_SIZE),
        "available_providers": available,
        "model_loaded": _face_app is not None,
        "error": _face_app_error or runtime_error,
        # Provider actually used by each ONNX session (first entry wins).
        "face_session_providers": _face_session_providers,
        "timing_ms": timing,
        "liveness": get_liveness_info(),
        "threads": get_thread_info(),
        "gpu": gpu_tuning.get_info() if gpu_tuning is not None else {},
    }
