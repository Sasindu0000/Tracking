import os
import json
import re
import base64
import colorsys
import hashlib
import hmac
import secrets
import sqlite3
import uuid
import time
import zlib
import math
from collections import deque
from pathlib import Path
from datetime import datetime, timedelta
from functools import wraps

import sys as _sys
# Windows consoles / redirected logs default to a legacy code page (cp1252), where
# printing a character like "✓" or "—" raises UnicodeEncodeError and aborts
# whatever background job was logging it. Never let a log line fail the work.
for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
try:
    import gpu_tuning  # noqa: F401 - registers the CUDA 11.8/cuDNN 8 DLL folders before any ONNX session exists
except Exception as _gpu_exc:
    print(f"[GPU] gpu_tuning not loaded: {_gpu_exc}")
from flask import Flask, render_template, request, redirect, url_for, session, flash, g, jsonify, Response, abort
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

# Optional ESP32 serial output. Face detection/recognition/anti-spoofing modules remain unchanged.
try:
    import serial
except ImportError:
    serial = None

ESP32_PORT = os.environ.get("ESP32_PORT", "COM3")  # Set to the ESP32 COM port in Device Manager.
ESP32_BAUD = 115200
esp32_serial = None
esp32_lock = __import__("threading").Lock()
esp32_last_status = None
esp32_alarm_enabled = False


esp32_port_in_use = ESP32_PORT          # the port actually opened (may be auto-detected)
esp32_board_log = __import__("collections").deque(maxlen=30)   # (time text, line, seq) the board printed
esp32_board_seq = 0                      # running count of board lines (the deque above drops old ones)
esp32_last_error = ""
_esp32_generation = 0                    # bumped on every (re)connect: an old reader thread stops itself
ESP32_USB_NAMES = ("CP210", "CH340", "CH910", "CH9102", "USB-SERIAL", "USB TO UART", "USB SERIAL", "FTDI", "ESP32")


def _esp32_port_candidates():
    """The configured port first (Settings > Alarm, else the ESP32_PORT env), then any other
    USB-to-serial adapter the PC can see - the ESP32 sometimes comes back as another COM number."""
    configured = ESP32_PORT
    try:
        with sqlite3.connect(DB_PATH, timeout=1) as db_:
            row = db_.execute("SELECT setting_value FROM app_settings WHERE setting_key='esp32_port'").fetchone()
            if row and str(row[0]).strip():
                configured = str(row[0]).strip()
    except Exception:
        pass
    out = [configured]
    try:
        from serial.tools import list_ports
        for p_ in list_ports.comports():
            desc = f"{p_.description} {p_.manufacturer or ''}".upper()
            if p_.device not in out and any(k in desc for k in ESP32_USB_NAMES):
                out.append(p_.device)
    except Exception:
        pass
    return out


def connect_esp32():
    """Open the ESP32 serial connection (configured port, else an auto-detected USB adapter)
    and start the reader that watches the board's replies."""
    global esp32_serial, esp32_port_in_use, esp32_last_error, _esp32_generation
    if serial is None:
        esp32_last_error = "pyserial is not installed: python -m pip install pyserial"
        print("[ESP32] pyserial is not installed; run: python -m pip install pyserial")
        return
    errors = []
    for port in _esp32_port_candidates():
        try:
            ser = serial.Serial(port, ESP32_BAUD, timeout=0.5, write_timeout=2)
        except Exception as exc:
            errors.append(f"{port}: {exc}")
            continue
        time.sleep(1.5)   # opening the port resets the board; it is ready after ~0.2 s
        with esp32_lock:
            esp32_serial = ser
            esp32_port_in_use = port
            _esp32_generation += 1
            gen = _esp32_generation
        esp32_last_error = ""
        print(f"[ESP32] Connected on {port}")
        __import__("threading").Thread(target=_esp32_reader, args=(ser, gen), daemon=True,
                                       name="ESP32-reader").start()
        return
    esp32_serial = None
    esp32_last_error = "; ".join(errors) or "no serial port found"
    print(f"[ESP32] Connection failed: {esp32_last_error}")
    if any("denied" in e.lower() or "permission" in e.lower() for e in errors):
        print("[ESP32] The port is in use - close the Arduino Serial Monitor / esp32_led.py tester.")


def _esp32_reader(ser, gen):
    """Read what the board prints. The firmware IGNORES status (LED) commands while its alarm
    is OFF and boots with the alarm OFF - so after a board reset, or whenever it says it
    ignored a command while the app is armed, the app re-arms it and resends the colour."""
    global esp32_serial, esp32_last_status, esp32_board_seq
    while gen == _esp32_generation:
        try:
            raw = ser.readline()
        except Exception as exc:
            if gen == _esp32_generation:
                print(f"[ESP32] Connection lost ({exc}) - reconnecting automatically")
                with esp32_lock:
                    esp32_serial = None
                try:
                    ser.close()
                except Exception:
                    pass
            return
        if not raw:
            continue
        line = raw.decode(errors="replace").strip()
        if not line:
            continue
        if line.count("�") > 3:
            # Not text at 115200 baud: the board's boot ROM (74880 baud) after a RESET / power dip,
            # or electrical noise on the USB cable. Show it readably instead of a row of '?'.
            line = f"[unreadable bytes from board - reset or USB noise] {raw[:12].hex(' ')}"
            print(f"[ESP32] {line}")
        esp32_board_seq += 1
        esp32_board_log.append((datetime.now().strftime("%H:%M:%S"), line, esp32_board_seq))
        reset = "Controller Ready" in line
        ignored = "command ignored" in line.lower()
        if esp32_alarm_enabled and (reset or ignored):
            print(f"[ESP32] Board said '{line}' while armed - re-arming and resending the LED status")
            esp32_last_status = None
            send_esp32_command("ALARM_ON")


def _esp32_watchdog():
    """Reconnect every 5 s while the board is not connected (USB unplugged / port busy at start)."""
    while True:
        time.sleep(5)
        if serial is None or (esp32_serial is not None and getattr(esp32_serial, "is_open", False)):
            continue
        connect_esp32()
        if esp32_serial is not None:
            try:
                with sqlite3.connect(DB_PATH, timeout=1) as db_:
                    row = db_.execute("SELECT setting_value FROM app_settings WHERE setting_key='alarm_enabled'").fetchone()
                apply_alarm_armed(bool(row) and row[0] == "1")
            except Exception as exc:
                print(f"[ESP32] Could not restore the alarm state: {exc}")


def start_esp32_watchdog():
    __import__("threading").Thread(target=_esp32_watchdog, daemon=True, name="ESP32-watchdog").start()


def send_esp32_command(command):
    """Send an explicit command such as ALARM_ON / ALARM_OFF over the open serial connection."""
    global esp32_last_status, esp32_alarm_enabled
    command = str(command or "").strip().upper()
    if command not in ("ALARM_ON", "ALARM_OFF", "AUTHORIZED", "BLOCKED", "UNKNOWN"):
        print(f"[ESP32] Rejected invalid command: {command}")
        return False

    with esp32_lock:
        if esp32_serial is None or not getattr(esp32_serial, "is_open", False):
            print("[ESP32] Cannot send command: serial connection is not open")
            return False
        try:
            esp32_serial.write((command + "\n").encode("utf-8"))
            esp32_serial.flush()
            if command == "ALARM_ON":
                esp32_alarm_enabled = True
                esp32_last_status = None
            elif command == "ALARM_OFF":
                esp32_alarm_enabled = False
                esp32_last_status = None
            elif command in ("AUTHORIZED", "BLOCKED", "UNKNOWN"):
                esp32_last_status = command
            print(f"[ESP32] Command sent: {command}")
            return True
        except Exception as exc:
            print(f"[ESP32] Command send failed: {exc}")
            return False


def set_esp32_led(status):
    """Send only changed statuses; non-authorized statuses switch both LEDs off."""
    global esp32_last_status
    status = str(status or "UNKNOWN").strip().upper()
    if status not in ("AUTHORIZED", "BLOCKED"):
        status = "UNKNOWN"
    # Do not let recognition events turn LEDs back on while Alarm System is OFF.
    if not esp32_alarm_enabled:
        return
    with esp32_lock:
        if esp32_serial is None or not getattr(esp32_serial, "is_open", False):
            return
        if status == esp32_last_status:
            return
        try:
            esp32_serial.write((status + "\n").encode("utf-8"))
            esp32_last_status = status
            print(f"[ESP32] LED status: {status}")
        except Exception as exc:
            print(f"[ESP32] Send failed: {exc}")


# True while a Blocked face is currently triggering the alarm (so ALARM_ON is sent
# once per blocked episode, not every frame).
esp32_blocked_active = False


def apply_alarm_armed(armed):
    """Set the armed state in memory AND on the ESP32 (if connected).

    The in-memory flag is set regardless of whether the board is reachable, so the
    alarm works the moment the ESP32 (re)connects - it no longer depends on the
    board being plugged in at the exact moment the alarm is switched on.
    """
    global esp32_alarm_enabled, esp32_last_status, esp32_blocked_active
    esp32_alarm_enabled = bool(armed)
    esp32_last_status = None
    if not armed:
        esp32_blocked_active = False
    if esp32_serial is not None and getattr(esp32_serial, "is_open", False):
        send_esp32_command("ALARM_ON" if armed else "ALARM_OFF")
    return esp32_alarm_enabled


def trigger_blocked_alarm():
    """Start the alarm the first time a Blocked face appears (armed systems only)."""
    global esp32_blocked_active
    if esp32_alarm_enabled and not esp32_blocked_active:
        esp32_blocked_active = True
        send_esp32_command("ALARM_ON")  # sound/arm the siren on a blocked person
        print("[ESP32] Alarm triggered: blocked face detected")


def clear_blocked_alarm():
    """A blocked face is no longer present; allow the next one to re-trigger."""
    global esp32_blocked_active
    esp32_blocked_active = False


# ONE decision drives the board. Every camera worker used to send its own LED command each
# cycle, so a camera that saw nobody switched the LEDs off right after another had lit them.
# Now each camera only REPORTS what it sees; the camera chosen in Settings > Alarm > "Camera
# for ESP32 Signal" (or "All cameras": Blocked beats Authorized beats nothing) decides.
ESP32_REPORT_STALE_SECONDS = 3.0
_esp32_reports = {}            # camera_id -> (status, monotonic time)
_esp32_reports_lock = __import__("threading").Lock()
_esp32_choice_cache = {"value": "all", "at": -1e9}
esp32_test_until = 0.0          # Settings "Test Lights" is running: camera reports wait


def esp32_signal_camera():
    """'all' or a camera id (str) - which camera drives the ESP32 (cached 2 s)."""
    now = time.monotonic()
    if now - _esp32_choice_cache["at"] >= 2.0:
        _esp32_choice_cache["at"] = now
        try:
            with sqlite3.connect(DB_PATH, timeout=1) as db_:
                row = db_.execute("SELECT setting_value FROM app_settings WHERE setting_key='esp32_camera'").fetchone()
            _esp32_choice_cache["value"] = (str(row[0]).strip() if row and str(row[0]).strip() else "all")
        except Exception:
            pass
    return _esp32_choice_cache["value"]


def esp32_decide(reports, choice, now):
    """BLOCKED / AUTHORIZED / UNKNOWN from {camera_id: (status, t)} (pure - unit tested)."""
    fresh = {cam: st for cam, (st, t) in reports.items() if now - t <= ESP32_REPORT_STALE_SECONDS}
    if choice != "all":
        fresh = {cam: st for cam, st in fresh.items() if str(cam) == str(choice)}
    if "BLOCKED" in fresh.values():
        return "BLOCKED"
    if "AUTHORIZED" in fresh.values():
        return "AUTHORIZED"
    return "UNKNOWN"


ESP32_LED_HOLD_SECONDS = 2.0   # a colour stays on this long after the person was last recognised
_esp32_seen = {}               # camera_id -> {"BLOCKED": t, "AUTHORIZED": t} last time each was seen
esp32_signal_source = {"camera": None, "status": "UNKNOWN"}   # which camera the LEDs follow now (Settings page)


def esp32_held_status(seen, status, now, hold=ESP32_LED_HOLD_SECONDS):
    """Per-camera hold (pure - unit tested): one frame where the face is turned / blurred must
    not switch the light off - a colour stays for `hold` s after it was last seen. Blocked wins."""
    if status in ("BLOCKED", "AUTHORIZED"):
        seen[status] = now
    if now - seen.get("BLOCKED", -1e9) <= hold:
        return "BLOCKED"
    if now - seen.get("AUTHORIZED", -1e9) <= hold:
        return "AUTHORIZED"
    return "UNKNOWN"


def esp32_report(camera_id, status):
    """A camera worker reports what it sees this cycle; the chosen camera(s) drive the board."""
    status = status if status in ("BLOCKED", "AUTHORIZED") else "UNKNOWN"
    now = time.monotonic()
    cam = int(camera_id)
    with _esp32_reports_lock:
        held = esp32_held_status(_esp32_seen.setdefault(cam, {}), status, now)
        _esp32_reports[cam] = (held, now)
        reports = dict(_esp32_reports)
    if now < esp32_test_until:
        return
    choice = esp32_signal_camera()
    final = esp32_decide(reports, choice, now)
    if final == "BLOCKED":
        trigger_blocked_alarm()
    else:
        clear_blocked_alarm()
    # The LEDs no longer follow every frame: they blink when an EVENT is saved (esp32_event_blink).


ESP32_PULSE_SECONDS = 2.0      # an Authorized / Blocked EVENT blinks its colour this long, then both LEDs go off
_esp32_pulse = {"led": "UNKNOWN", "until": 0.0, "token": 0}
_esp32_pulse_lock = __import__("threading").Lock()


def esp32_pulse_step(state, status, now, pulse=ESP32_PULSE_SECONDS):
    """A new event arrived: (LED command to send now, blink started?) - pure, unit tested.
    Authorized -> green for `pulse` s, Blocked -> red for `pulse` s, then off. A new event restarts
    the 2 s; a red blink is never cut short by a green one (fail-safe)."""
    status = str(status or "").strip().upper()
    if status not in ("AUTHORIZED", "BLOCKED"):
        return None, False   # Unknown / Candidate / profile markers: no blink
    if state["led"] == "BLOCKED" and now < state["until"] and status == "AUTHORIZED":
        return None, False
    state["led"], state["until"] = status, now + pulse
    return status, True


def esp32_event_blink(camera_id, status):
    """Called right after an event row is saved. Blinks only for the camera chosen in
    Settings > Alarm > Camera for ESP32 Signal ("all" = any camera). No anti-spoofing condition."""
    choice = esp32_signal_camera()
    if choice != "all" and str(choice) != str(camera_id):
        return
    if time.monotonic() < esp32_test_until:
        return   # Settings "Test Lights" is running
    with _esp32_pulse_lock:
        led, started = esp32_pulse_step(_esp32_pulse, status, time.monotonic())
        if not started:
            return
        _esp32_pulse["token"] += 1
        token = _esp32_pulse["token"]
    esp32_signal_source.update(camera=int(camera_id), status=led)
    global esp32_last_status
    esp32_last_status = None   # always send: a 2nd event of the same colour restarts the blink
    set_esp32_led(led)
    print(f"[ESP32] Event on camera {camera_id}: {led} blink {ESP32_PULSE_SECONDS:g} s")
    t_ = __import__("threading").Timer(ESP32_PULSE_SECONDS, _esp32_pulse_off, args=(token,))
    t_.daemon = True
    t_.start()


def _esp32_pulse_off(token):
    with _esp32_pulse_lock:
        if _esp32_pulse.get("token") != token:
            return   # a newer event's blink is running
        _esp32_pulse["led"] = "UNKNOWN"
    esp32_signal_source.update(camera=None, status="UNKNOWN")
    set_esp32_led("UNKNOWN")

try:
    from face_recognition import recognize_embedding, invalidate_gallery
except Exception as recognition_import_error:
    print(f"[FaceRecognition] Recognition module unavailable: {recognition_import_error}")
    recognize_embedding = None
    invalidate_gallery = None
try:
    # Closest match WITHOUT a threshold (for the uncertain band). Older
    # face_recognition.py files do not have it; then only known/unknown is used.
    from face_recognition import best_match as recognize_best_match
except Exception:
    recognize_best_match = None

# Far / small faces: three-band identity votes + head-crop mosaic (pure helpers).
try:
    import distant_faces
except Exception as _distant_exc:
    distant_faces = None
    print(f"[DistantFaces] distant_faces.py not available: {_distant_exc}")

# Cross-camera matching: clothing-appearance signal for the Unknown-visitor ID (pure helpers).
try:
    import cross_cam_reid
except Exception as _reid_exc:
    cross_cam_reid = None
    print(f"[CrossCamReID] cross_cam_reid.py not available: {_reid_exc}")

# Hybrid Re-ID, Branch B: body-shape (silhouette ratio) signal from the YOLO-seg
# mask - a secondary, weak-on-its-own signal, same contract as cross_cam_reid
# (None on any failure, never raises). Off by default (see "body_shape_reid"
# setting) until the fusion step (feature_quality.fuse) that consumes it ships.
try:
    import body_shape_extractor
except Exception as _shape_exc:
    body_shape_extractor = None
    print(f"[BodyShape] body_shape_extractor.py not available: {_shape_exc}")

try:
    import feature_quality
except Exception as _quality_exc:
    feature_quality = None
    print(f"[FeatureQuality] feature_quality.py not available: {_quality_exc}")

# Hybrid Re-ID, Branch C: pose keypoints + proportion ratios - same weak-on-
# its-own, None-on-failure contract as body_shape_extractor above. Off by
# default (see "pose_reid" setting).
try:
    import pose_estimator
except Exception as _pose_exc:
    pose_estimator = None
    print(f"[PoseEstimator] pose_estimator.py not available: {_pose_exc}")

try:
    import pose_feature_extractor
except Exception as _pose_feat_exc:
    pose_feature_extractor = None
    print(f"[PoseFeature] pose_feature_extractor.py not available: {_pose_feat_exc}")

# Hybrid Re-ID: fusion (S_final from the 3 branches) + the AUTHORIZED/CANDIDATE/
# UNKNOWN state rule. Both are pure, standalone modules (see their own
# docstrings) - not yet called from the live tracker loop (see the
# integration plan's phased build order); the settings below exist so the
# weights/threshold are already in place once that wiring lands.
try:
    import feature_fusion
except Exception as _fusion_exc:
    feature_fusion = None
    print(f"[FeatureFusion] feature_fusion.py not available: {_fusion_exc}")

try:
    import reid_dataset   # labelled Re-ID samples for evaluation / future training (off by default)
    _reid_collector = reid_dataset.Collector()
except Exception as _rds_exc:
    reid_dataset = _reid_collector = None
    print(f"[ReIDDataset] reid_dataset.py not available: {_rds_exc}")

try:
    import identity_state_manager
except Exception as _ism_exc:
    identity_state_manager = None
    print(f"[IdentityState] identity_state_manager.py not available: {_ism_exc}")

# Global Person ID Manager - watches an existing global ID (person_id/U-code/
# B-code) move between cameras and flags the transition; see its own
# docstring for why this is the only place allowed to compare across cameras.
try:
    import global_id_manager
except Exception as _gid_exc:
    global_id_manager = None
    print(f"[GlobalIDManager] global_id_manager.py not available: {_gid_exc}")


# Face detection is kept in a separate module.
try:
    from face_detection import detect_faces, draw_detections, get_face_app_error, get_liveness_info
except Exception as face_import_error:
    detect_faces = None
    draw_detections = None
    get_face_app_error = lambda e=str(face_import_error): e
    get_liveness_info = lambda e=str(face_import_error): {"model_available": False, "model_loaded": False, "error": e}

try:
    from face_detection import get_runtime_info as get_face_runtime_info
except Exception:
    get_face_runtime_info = None


try:
    import cv2
except ImportError:
    cv2 = None

# OpenCV's own worker threads (resize, colour conversion, k-means). The AI models
# already use their own threads, so a small pool avoids CPU oversubscription.
OPENCV_THREADS = 2
try:
    OPENCV_THREADS = max(1, min(16, int(os.environ.get("OPENCV_THREADS", "2"))))
    if cv2 is not None:
        cv2.setNumThreads(OPENCV_THREADS)
except (TypeError, ValueError):
    pass

# AI Assistant (chat agent over security.db, read-only tools).
try:
    import ai_agent
except Exception as _ai_exc:
    ai_agent = None
    print(f"[AIAssistant] ai_agent.py not available: {_ai_exc}")

# YOLO11n person detection / segmentation (optional, Settings -> Detection).
try:
    from person_detection import detect_people, match_face_to_person, get_info as get_person_info, model_path as person_model_path
    from person_detection import face_in_person, face_person_scores
except Exception as _person_exc:
    detect_people = None
    face_in_person = None
    face_person_scores = None
    match_face_to_person = None
    get_person_info = None
    person_model_path = None
    print(f"[PersonDetection] person_detection.py not available: {_person_exc}")

try:
    from person_detection import SCORE_THRESHOLD as PERSON_SCORE_THRESHOLD
except Exception:
    PERSON_SCORE_THRESHOLD = 0.40

# Kalman + ByteTrack-style BODY tracker (Settings -> Detection -> "Person Box Tracker").
# "legacy" (default) keeps the old drawing exactly; "kalman" gives every person one
# persistent, motion-predicted box per camera-local track ID. Identity is NOT taken from
# it - names still come only from face / feature evidence (see _link_identity_to_bodies).
try:
    import body_tracker as body_tracker_mod
except Exception as _bt_exc:
    body_tracker_mod = None
    print(f"[BodyTracker] body_tracker.py not available: {_bt_exc}")
# "kalman2": occlusion-aware, appearance-assisted tracker (tracking/ package) - same interface;
# switching back to "kalman" in Settings is the rollback.
try:
    import tracking as tracking_v2
except Exception as _tv2_exc:
    tracking_v2 = None
    print(f"[BodyTracker] tracking/ (kalman2) not available: {_tv2_exc}")

# Phase 1 appearance analysis (age / gender / clothes colour), local only.
try:
    from appearance import analyze_appearance, describe as describe_appearance, age_range as appearance_age_range
    from appearance import sample_clothes, vote_colors, sample_clothes_person
except Exception as _appearance_exc:
    analyze_appearance = None
    sample_clothes = None
    sample_clothes_person = None
    vote_colors = None
    describe_appearance = None
    appearance_age_range = None
    print(f"[Appearance] appearance.py not available: {_appearance_exc}")

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "security.db"
UPLOAD_DIR = BASE_DIR / "static" / "uploads" / "people"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

# ---- Per-camera settings -------------------------------------------------
# Keys that each camera may override. Any key NOT listed here is always global.
# A camera with no row in camera_settings for a key uses the global value, so
# existing single-camera setups keep working exactly as before.
# Each entry: key -> ("bool" | "float" | "int" | "enum", meta)
PER_CAMERA_SETTINGS = {
    # Detection
    "face_detection":      ("bool", None),
    "face_recognition":    ("bool", None),
    "anti_spoofing":       ("bool", None),
    "person_detection":    ("bool", None),
    "person_boxes":        ("bool", None),
    "face_boxes":          ("bool", None),
    "appearance_analysis": ("bool", None),
    "recognition_threshold": ("float", (0.25, 0.80)),
    "confidence":          ("float", (0.10, 0.95)),
    "min_person_size":     ("int", (10, 500)),
    "person_fps":          ("int", (1, 15)),
    "detection_area":      ("enum", ("ROI Only", "Full Frame")),
    "tracking_area":       ("enum", ("Outside ROI", "Full Area")),
    "event_confirm_seconds": ("enum", ("0", "1", "2", "3", "5")),   # 0 = Instant (same list as the global setting)
    "uncertain_margin":    ("enum", ("0", "0.08", "0.12", "0.16")),
    "head_crop_faces":     ("bool", None),
    # Person box tracker (body_tracker.py)
    "tracker_engine":      ("enum", ("legacy", "kalman", "kalman2")),
    "trk_max_predict_seconds": ("enum", ("0.5", "1.0", "1.5", "2.0")),
    "trk_max_lost_seconds":    ("enum", ("2", "3", "5", "8")),
    "trk_min_hits":            ("enum", ("1", "2", "3")),
    "trk_smooth_tau":          ("enum", ("0", "0.04", "0.06", "0.10", "0.15", "0.20", "0.30")),
    # Event
    "event_logging":       ("bool", None),
    "video_logging":       ("bool", None),
    "event_relog_seconds": ("enum", ("5", "10", "20", "30", "60")),
    "event_video_seconds": ("enum", ("5", "10", "20", "30")),
    "event_video_fps":     ("enum", ("8", "10", "12", "15")),
    # Access
    "access_history":      ("bool", None),
    "line_counting":       ("bool", None),
    "access_pair_hours":   ("int", (1, 168)),
}
PER_CAMERA_KEYS = set(PER_CAMERA_SETTINGS)


def _coerce_setting_value(key, raw):
    """Validate/normalise a per-camera override value. Returns str or None if invalid."""
    spec = PER_CAMERA_SETTINGS.get(key)
    if not spec:
        return None
    kind, meta = spec
    try:
        if kind == "bool":
            return "1" if str(raw) in ("1", "true", "True", "on", "yes") else "0"
        if kind == "float":
            lo, hi = meta
            return f"{max(lo, min(hi, float(raw))):.2f}"
        if kind == "int":
            lo, hi = meta
            return str(max(lo, min(hi, int(float(raw)))))
        if kind == "enum":
            val = str(raw)
            return val if val in meta else None
    except (TypeError, ValueError):
        return None
    return None


def effective_setting(db, camera_id, key, default=None):
    """Per-camera override if set, else the global app_settings value, else default."""
    try:
        if camera_id is not None and key in PER_CAMERA_KEYS:
            row = db.execute(
                "SELECT setting_value FROM camera_settings WHERE camera_id=? AND setting_key=?",
                (camera_id, key)).fetchone()
            if row:
                return row[0]
        row = db.execute(
            "SELECT setting_value FROM app_settings WHERE setting_key=?", (key,)).fetchone()
        return row[0] if row else default
    except sqlite3.Error:
        return default


app = Flask(__name__, template_folder="templates", static_folder="static")
# Pick up edited page templates without restarting the app (Waitress runs without debug mode,
# where Flask would otherwise keep serving the first-loaded copy of every page).
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True


@app.after_request
def no_cache_logged_in_pages(response):
    """Logged-in HTML pages are never served from the browser cache, so the Back button
    re-checks access (e.g. an admin in User View cannot go back into admin pages)."""
    if session.get("user_id") and response.mimetype == "text/html":
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@app.after_request
def keep_camera_detection_alive(response):
    """Do not inject hidden MJPEG streams into every authenticated page.

    Each /camera-stream request owns a stream. Hidden streams caused extra RTSP
    connections when navigating pages and could compete with the visible preview.
    Keep the hook as a no-op for compatibility with the rest of the application.
    """
    return response

# ---------------- Security ----------------
def _load_key_file(filename, env_name=None):
    """Read a random key from a local file, creating it on first run.

    Keep these files with security.db when you back up or move the system:
      secret_key.txt - signs login cookies (a new one only logs everybody out)
      data_key.txt   - encrypts camera passwords in security.db (needed to read them)
    Never share them or upload them to GitHub.
    """
    if env_name and os.environ.get(env_name, "").strip():
        return os.environ[env_name].strip()
    path = BASE_DIR / filename
    try:
        key = path.read_text(encoding="utf-8").strip()
        if len(key) >= 32:
            return key
    except OSError:
        pass
    key = secrets.token_hex(32)
    try:
        path.write_text(key + "\n", encoding="utf-8")
        print(f"[Security] Created {filename} (keep it private and back it up with security.db).")
    except OSError as exc:
        print(f"[Security] Could not save {filename}: {exc}. A temporary key is used until restart.")
    return key


app.config["SECRET_KEY"] = _load_key_file("secret_key.txt", "SECRET_KEY")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
# Session cookie: not readable by JavaScript, and not sent with POSTs from other websites.
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


@app.before_request
def _block_cross_site_posts():
    """CSRF protection: state-changing requests must come from this site's own pages.

    Browsers add an Origin (or Referer) header to POST requests; if it names another
    site, the request is refused. Requests with neither header (scripts, tests) are allowed.
    """
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return None
    source = request.headers.get("Origin") or request.headers.get("Referer") or ""
    if not source:
        return None
    from urllib.parse import urlparse
    if source == "null" or urlparse(source).netloc.lower() != (request.host or "").lower():
        print(f"[Security] Blocked cross-site {request.method} {request.path} from {source}")
        if request.is_json or request.path.startswith(("/api/", "/admin/")):
            return jsonify(ok=False, message="Request blocked: it did not come from this website."), 403
        return "Request blocked: it did not come from this website.", 403
    return None


# Login lockout: 5 wrong passwords for one username (or 20 from one computer) in
# 10 minutes locks further attempts for 5 minutes.
LOGIN_FAILURES = {}
LOGIN_FAILURES_LOCK = __import__("threading").Lock()
LOGIN_MAX_PER_USER, LOGIN_MAX_PER_IP, LOGIN_WINDOW, LOGIN_LOCK_SECONDS = 5, 20, 600, 300


def _login_keys(username):
    ip = request.remote_addr or "?"
    return ("user", ip, (username or "").strip().lower()), ("ip", ip)


def _login_wait_seconds(username):
    now = time.time()
    with LOGIN_FAILURES_LOCK:
        for key, limit in zip(_login_keys(username), (LOGIN_MAX_PER_USER, LOGIN_MAX_PER_IP)):
            times = [t for t in LOGIN_FAILURES.get(key, []) if now - t < LOGIN_WINDOW]
            LOGIN_FAILURES[key] = times
            if len(times) >= limit:
                return max(1, int(LOGIN_LOCK_SECONDS - (now - times[-1])))
    return 0


def _login_failed(username):
    now = time.time()
    with LOGIN_FAILURES_LOCK:
        for key in _login_keys(username):
            LOGIN_FAILURES.setdefault(key, []).append(now)
        if len(LOGIN_FAILURES) > 5000:  # keep memory bounded
            for key in [k for k, v in LOGIN_FAILURES.items() if not v or now - v[-1] > LOGIN_WINDOW][:2500]:
                LOGIN_FAILURES.pop(key, None)
    print(f"[Security] Failed login for '{username}' from {request.remote_addr}")


def _login_ok(username):
    with LOGIN_FAILURES_LOCK:
        LOGIN_FAILURES.pop(_login_keys(username)[0], None)


# Camera passwords: RTSP URLs are stored encrypted ("enc1:..." values) with
# data_key.txt, using HMAC-SHA256 as a stream cipher plus an HMAC tag
# (encrypt-then-MAC, standard library only).
_DATA_KEY = None


def _data_keys():
    global _DATA_KEY
    if _DATA_KEY is None:
        master = _load_key_file("data_key.txt").encode("utf-8")
        _DATA_KEY = (hmac.new(master, b"smart-security-enc", hashlib.sha256).digest(),
                     hmac.new(master, b"smart-security-mac", hashlib.sha256).digest())
    return _DATA_KEY


def _keystream(key, nonce, length):
    out, counter = bytearray(), 0
    while len(out) < length:
        out += hmac.new(key, nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest()
        counter += 1
    return bytes(out[:length])


def encrypt_secret(text):
    text = str(text or "")
    if not text or text.startswith("enc1:"):
        return text
    enc_key, mac_key = _data_keys()
    nonce = secrets.token_bytes(16)
    plain = text.encode("utf-8")
    cipher = bytes(a ^ b for a, b in zip(plain, _keystream(enc_key, nonce, len(plain))))
    tag = hmac.new(mac_key, nonce + cipher, hashlib.sha256).digest()[:16]
    return "enc1:" + base64.urlsafe_b64encode(nonce + tag + cipher).decode("ascii")


def decrypt_secret(value):
    """Plain text is returned unchanged (older databases); '' if it cannot be decrypted."""
    value = str(value or "")
    if not value.startswith("enc1:"):
        return value
    try:
        raw = base64.urlsafe_b64decode(value[5:].encode("ascii"))
        nonce, tag, cipher = raw[:16], raw[16:32], raw[32:]
        enc_key, mac_key = _data_keys()
        if not hmac.compare_digest(tag, hmac.new(mac_key, nonce + cipher, hashlib.sha256).digest()[:16]):
            raise ValueError("wrong key or damaged value")
        return bytes(a ^ b for a, b in zip(cipher, _keystream(enc_key, nonce, len(cipher)))).decode("utf-8")
    except Exception as exc:
        print(f"[Security] Could not decrypt a camera URL ({exc}). Was data_key.txt changed? Re-enter the camera URL.")
        return ""


@app.context_processor
def inject_chrome():
    """Values the shared top bar (_topbar.html) needs on every page."""
    alarm = False
    if session.get("user_id"):
        try:
            row = get_db().execute("SELECT setting_value FROM app_settings WHERE setting_key='alarm_enabled'").fetchone()
            alarm = bool(row and row["setting_value"] == "1")
        except sqlite3.Error:
            pass
    return {"chrome": {"alarm_enabled": alarm}}


@app.context_processor
def inject_initial_theme():
    """Render the saved role theme in the initial HTML to prevent white flashes."""
    uid = session.get("user_id")
    if not uid:
        return {"initial_theme": "light"}
    try:
        db = get_db()
        user = db.execute("SELECT role FROM users WHERE id=?", (uid,)).fetchone()
        if not user:
            return {"initial_theme": "light"}
        key = "theme_admin" if user["role"] == "admin" else "theme_user"
        row = db.execute("SELECT setting_value FROM app_settings WHERE setting_key=?", (key,)).fetchone()
        theme = row["setting_value"] if row else "light"
        return {"initial_theme": theme if theme in ("light", "dark") else "light"}
    except sqlite3.Error:
        return {"initial_theme": "light"}


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def ensure_column(db, table, column, definition):
    columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
    if column not in columns:
        db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db():
    db = get_db()
    # WAL (Write-Ahead Logging) journal mode: a property of the database FILE
    # itself (set once here, persists across every future connection - every
    # sqlite3.connect(DB_PATH, ...) call elsewhere in this file does not need
    # to repeat it). Without this, SQLite's default rollback-journal mode only
    # ever allows ONE writer at a time across the whole app; with several
    # camera-worker threads each writing events/appearance/sightings at once
    # (e.g. two people recognised on different cameras in the same moment),
    # one writer can be left holding a half-written -journal file when a
    # write is interrupted or contended, and a LATER writer then sees
    # "attempt to write a readonly database" even though the .db file itself
    # is perfectly writable - exactly the error reported after busy, multi-
    # person moments. WAL lets one writer and many concurrent readers proceed
    # without blocking each other, which removes this class of error. This
    # changes nothing about recognition/tracking behaviour - purely how
    # SQLite serialises concurrent writers.
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=5000")
    except sqlite3.Error as exc:
        print(f"[DB] Could not enable WAL journal mode: {exc}")
    db.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user',
        full_name TEXT NOT NULL DEFAULT '', email TEXT NOT NULL DEFAULT '',
        department TEXT NOT NULL DEFAULT '')""")
    db.execute("""CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, person_name TEXT NOT NULL DEFAULT 'Unknown',
        camera_name TEXT NOT NULL DEFAULT 'Camera 1', status TEXT NOT NULL DEFAULT 'Unknown',
        event_time TEXT DEFAULT CURRENT_TIMESTAMP)""")
    ensure_column(db, "events", "person_id", "TEXT NOT NULL DEFAULT ''")
    ensure_column(db, "events", "camera_id", "INTEGER")
    ensure_column(db, "events", "image_filename", "TEXT NOT NULL DEFAULT ''")
    ensure_column(db, "events", "video_filename", "TEXT NOT NULL DEFAULT ''")
    # 'face' = recognised the ordinary way (a face was seen and matched). 'body_reid' =
    # a REGISTERED person's name/status was carried over from clothing/body appearance
    # alone, with no face visible at all this time (see match_authorized_appearance()
    # below). Shown in Event Logs so the two are never confused with each other.
    ensure_column(db, "events", "match_source", "TEXT NOT NULL DEFAULT 'face'")
    ensure_column(db, "users", "photo_filename", "TEXT NOT NULL DEFAULT ''")
    db.execute("""CREATE TABLE IF NOT EXISTS people (
        id INTEGER PRIMARY KEY AUTOINCREMENT, person_id TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL, department TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '',
        photo_filename TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'Authorized',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("""CREATE TABLE IF NOT EXISTS cameras (
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
        rtsp_url TEXT NOT NULL, resolution TEXT NOT NULL DEFAULT '1920x1080',
        fps INTEGER NOT NULL DEFAULT 25, enabled INTEGER NOT NULL DEFAULT 1,
        status TEXT NOT NULL DEFAULT 'Disconnected', created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")

    # Migrate existing cameras table without deleting existing camera records.
    ensure_column(db, "cameras", "name", "TEXT NOT NULL DEFAULT 'Camera 1'")
    ensure_column(db, "cameras", "rtsp_url", "TEXT NOT NULL DEFAULT ''")
    ensure_column(db, "cameras", "resolution", "TEXT NOT NULL DEFAULT '1920x1080'")
    ensure_column(db, "cameras", "fps", "INTEGER NOT NULL DEFAULT 25")
    ensure_column(db, "cameras", "enabled", "INTEGER NOT NULL DEFAULT 1")
    ensure_column(db, "cameras", "status", "TEXT NOT NULL DEFAULT 'Disconnected'")
    ensure_column(db, "cameras", "created_at", "TEXT DEFAULT CURRENT_TIMESTAMP")

    db.execute("""CREATE TABLE IF NOT EXISTS app_settings (
        setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL)""")
    # Each camera stores its own ROI polygon; existing camera/settings data is preserved.
    db.execute("""CREATE TABLE IF NOT EXISTS camera_rois (
        camera_id INTEGER PRIMARY KEY,
        points_json TEXT NOT NULL DEFAULT '[]',
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(camera_id) REFERENCES cameras(id) ON DELETE CASCADE
    )""")
    # Per-camera setting overrides. A camera uses the global app_settings value
    # for any key it has no row here, so existing behaviour is unchanged until a
    # camera is explicitly given its own value.
    db.execute("""CREATE TABLE IF NOT EXISTS camera_settings (
        camera_id INTEGER NOT NULL,
        setting_key TEXT NOT NULL,
        setting_value TEXT NOT NULL,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY(camera_id, setting_key),
        FOREIGN KEY(camera_id) REFERENCES cameras(id) ON DELETE CASCADE
    )""")
    for col, definition in [
        ("role","TEXT NOT NULL DEFAULT 'user'"),("full_name","TEXT NOT NULL DEFAULT ''"),
        ("email","TEXT NOT NULL DEFAULT ''"),("department","TEXT NOT NULL DEFAULT ''")
    ]:
        ensure_column(db, "users", col, definition)
    for col, definition in [
        ("person_name","TEXT NOT NULL DEFAULT 'Unknown'"),("camera_name","TEXT NOT NULL DEFAULT 'Camera 1'"),
        ("status","TEXT NOT NULL DEFAULT 'Unknown'"),("event_time","TEXT DEFAULT CURRENT_TIMESTAMP"),
        ("person_id","TEXT NOT NULL DEFAULT ''"),("camera_id","INTEGER"),("image_filename","TEXT NOT NULL DEFAULT ''")
    ]:
        ensure_column(db, "events", col, definition)
    for col, definition in [
        ("department","TEXT NOT NULL DEFAULT ''"),("notes","TEXT NOT NULL DEFAULT ''"),
        ("photo_filename","TEXT NOT NULL DEFAULT ''"),("status","TEXT NOT NULL DEFAULT 'Authorized'")
    ]:
        ensure_column(db, "people", col, definition)
    defaults = {
        "face_detection":"1", "face_recognition":"1", "alarm_enabled":"0", "anti_spoofing":"0",
        "confidence":"0.40", "detection_area":"ROI Only", "min_person_size":"50",
        "roi_points":"[]", "theme_admin":"light", "theme_user":"light", "event_logging":"1", "video_logging":"0",
        "line_counting":"0", "access_history":"0",
        "access_user_view":"1", "access_pair_hours":"24", "unknown_memory_days":"30",
        "cross_cam_reid":"1", "cross_cam_reid_weight":"0.25", "body_tracking":"0",
        "body_match_threshold":"0.55", "reid_diagnostics":"0", "training_data_collection":"0",
        "auto_walk_capture":"1", "cross_cam_time_check":"1", "faceless_authorized":"1",
        "cross_cam_min_transit":"3", "cross_cam_max_transit":"180",
        "authorized_body_reid":"1", "authorized_body_reid_threshold":"0.65",
        "authorized_profile_refresh_days":"1", "tracking_area":"Full Area",
        # Hybrid Re-ID Branch B (body-shape). Off by default: a new, experimental
        # signal that only ever rides alongside the existing face/appearance
        # pipeline (see body_shape_extractor.py) - never promotes an identity on
        # its own even once enabled (see feature_quality.py / the fusion step).
        "body_shape_reid":"0",
        # Hybrid Re-ID Branch C (pose). Same story as body_shape_reid - off by
        # default, additive, never promotes on its own (see pose_estimator.py).
        "pose_reid":"0",
        # Hybrid Re-ID fusion weights (w_a, w_b, w_p) - the spec's own initial,
        # experimental values. Only meaningful once feature_fusion.py is wired
        # into live matching (not yet - see the integration plan); harmless to
        # have in place now. CANDIDATE is the new third identity state; the
        # threshold is deliberately below the Authorized body-reid default
        # (0.65) since CANDIDATE is meant to be an easier, provisional bar.
        "fusion_weight_appearance":"0.40", "fusion_weight_body_shape":"0.35", "fusion_weight_pose":"0.25",
        "track_lock_margin":"0.08", "body_reid_session_only":"1",
        "body_reid_direct_entry":"1", "body_profile_max_age_hours":"24", "fusion_weight_colour":"0.20",
        "candidate_threshold":"0.45",
        "appearance_analysis":"1",
        "person_detection":"0", "person_fps":"3", "person_boxes":"1", "face_boxes":"0",
        "event_confirm_seconds":"2",
        "event_relog_seconds":"10",
        "event_video_seconds":"10",
        "event_video_fps":"12",
        "uncertain_margin":"0.12",
        "head_crop_faces":"1",
        "ai_enabled":"0", "ai_provider":"gemini", "ai_model":"gemini-flash-lite-latest", "ai_base_url":"",
        "ai_mask_names":"1", "ai_user_access":"1", "ai_daily_limit":"150",
        "recognition_threshold":"0.42", "retention_events_days":"0", "retention_access_days":"0"
    }
    # IN/OUT counting lines: one IN line and one OUT line per camera (normalized 0..1 coordinates).
    db.execute("""CREATE TABLE IF NOT EXISTS camera_lines (
        camera_id INTEGER PRIMARY KEY,
        line_in_json TEXT NOT NULL DEFAULT '',
        line_out_json TEXT NOT NULL DEFAULT '',
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Every counted crossing is kept; dashboard counts are calculated since the last reset.
    db.execute("""CREATE TABLE IF NOT EXISTS line_crossings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        camera_id INTEGER NOT NULL,
        camera_name TEXT NOT NULL DEFAULT '',
        direction TEXT NOT NULL,
        person_id TEXT NOT NULL DEFAULT '',
        person_name TEXT NOT NULL DEFAULT 'Unknown',
        status TEXT NOT NULL DEFAULT 'Unknown',
        event_time TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_line_crossings_cam_time ON line_crossings(camera_id, event_time)")
    # Access History: one row per visit (IN time + OUT time) for each detected person.
    db.execute("""CREATE TABLE IF NOT EXISTS access_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_key TEXT NOT NULL,
        person_id TEXT NOT NULL DEFAULT '',
        person_name TEXT NOT NULL DEFAULT 'Unknown',
        person_type TEXT NOT NULL DEFAULT 'Unknown',
        in_camera_id INTEGER, in_camera_name TEXT NOT NULL DEFAULT '',
        in_time TEXT, in_snapshot TEXT NOT NULL DEFAULT '',
        out_camera_id INTEGER, out_camera_name TEXT NOT NULL DEFAULT '',
        out_time TEXT, out_snapshot TEXT NOT NULL DEFAULT '',
        status_note TEXT NOT NULL DEFAULT '',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_access_history_key ON access_history(person_key, out_time)")
    # 1 = that side (IN / OUT) was recognised only as a Candidate (clothes/body, face not confirmed).
    ensure_column(db, "access_history", "in_candidate", "INTEGER NOT NULL DEFAULT 0")
    ensure_column(db, "access_history", "out_candidate", "INTEGER NOT NULL DEFAULT 0")
    db.execute("CREATE INDEX IF NOT EXISTS idx_access_history_time ON access_history(in_time, out_time)")
    # Unknown visitors get a temporary ID (U001, U002, ...) so their IN and OUT can be paired.
    db.execute("""CREATE TABLE IF NOT EXISTS unknown_faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        code TEXT UNIQUE,
        embedding BLOB NOT NULL,
        first_seen TEXT DEFAULT CURRENT_TIMESTAMP,
        last_seen TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Clothing-appearance vector for the same Unknown visitor, used as a second signal
    # alongside the face vector above so the same person is still recognised across
    # cameras when the face match alone is borderline (Cross-Camera Matching setting).
    ensure_column(db, "unknown_faces", "appearance_embedding", "BLOB")
    # Body-only ("faceless") identities: same idea as unknown_faces above (a stable
    # short code for a person seen across cameras) but for someone never recognised
    # by face at all - matched purely on OSNet body/clothing appearance. Persisted
    # here (not just the in-memory BODY_TRACK_GALLERY) so a code survives an app
    # restart and shows up in the Global Person Tracking view. See assign_body_code().
    db.execute("""CREATE TABLE IF NOT EXISTS body_persons (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        code TEXT UNIQUE,
        appearance_embedding BLOB NOT NULL,
        first_seen TEXT DEFAULT CURRENT_TIMESTAMP,
        last_seen TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Authorized Appearance Re-ID: one running clothing/body (OSNet) vector per
    # REGISTERED person, built up automatically from their own genuine FACE
    # confirmations (never from an appearance-only match itself, so a borderline
    # body match can never reinforce or drift its own profile - see
    # update_authorized_appearance()). Looked up by match_authorized_appearance()
    # so a registered person keeps their real name/status/box-colour even when
    # their face is briefly not visible at all. name/status are read live via the
    # people table (JOIN on person_id), not duplicated here, so a rename or a
    # status change takes effect immediately (after invalidate_authorized_appearance_gallery()).
    # An unregistered visitor has no row here and so can never be matched this way -
    # appearance alone can only ever resolve to an identity someone's FACE already
    # confirmed, never invent a new one.
    db.execute("""CREATE TABLE IF NOT EXISTS authorized_appearance (
        person_id TEXT PRIMARY KEY,
        appearance_embedding BLOB NOT NULL,
        samples INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # A second, opportunistically-learned clothing/body view (e.g. this person's BACK)
    # alongside the primary (front) one above - see maybe_learn_alt_view(). Nullable:
    # most people only ever have the primary view until they're seen turning around
    # while already confirmed by face this visit.
    ensure_column(db, "authorized_appearance", "appearance_embedding_alt", "BLOB")
    # Dominant top/bottom clothing colour sampled at the SAME moment the profile
    # vector was last saved/refreshed (see maybe_refresh_authorized_profile and
    # appearance.sample_clothes_person) - an extra, human-checkable signal
    # alongside the OSNet silhouette vector. A stranger whose clothing happens to
    # have a similar texture/silhouette can still match the vector closely enough
    # to pass threshold; a genuinely different top/bottom colour is a much harder
    # thing to fake by accident, so tracking-time matching (see
    # match_authorized_appearance_verified) rejects a vector match whose current
    # colour clearly disagrees with what was saved. '' means "not sampled" (no
    # appearance.py, night/IR frame, or that part wasn't visible) - never treated
    # as a mismatch, only an actual named colour disagreement is.
    ensure_column(db, "authorized_appearance", "upper_color", "TEXT DEFAULT ''")
    ensure_column(db, "authorized_appearance", "lower_color", "TEXT DEFAULT ''")
    # Small JPEG of the person at the moment this outfit was saved - shown on the
    # admin "Saved Profiles" page so the admin can see WHICH outfit each vector is.
    ensure_column(db, "authorized_appearance", "snapshot", "BLOB")
    # Multiple outfits per person. authorized_appearance above holds each person's
    # CURRENT outfit (what every older code path reads/writes); when a clean, face-
    # confirmed sample shows a genuinely DIFFERENT outfit, the current one is moved
    # here instead of being thrown away, so matching still recognises the person in
    # any outfit they wore recently (see maybe_refresh_authorized_profile).
    db.execute("""CREATE TABLE IF NOT EXISTS authorized_outfits (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id TEXT NOT NULL,
        appearance_embedding BLOB NOT NULL,
        appearance_embedding_alt BLOB,
        upper_color TEXT DEFAULT '',
        lower_color TEXT DEFAULT '',
        snapshot BLOB,
        saved_at TEXT DEFAULT CURRENT_TIMESTAMP,
        last_seen_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_authorized_outfits_person ON authorized_outfits(person_id)")
    if reid_dataset is not None:
        reid_dataset.init_tables(db)
    # Distance-band profiles of the CURRENT outfit, from the walk-through enrollment: the
    # same clothes look different close to the camera and far away in the tracking area,
    # so a live body is compared with the NEAR or FAR front/back vectors that match its
    # own distance (box height / frame height vs `split`). Cleared when the outfit changes.
    db.execute("""CREATE TABLE IF NOT EXISTS authorized_band_profiles (
        person_id TEXT PRIMARY KEY,
        split REAL NOT NULL,
        near_front BLOB, near_back BLOB, far_front BLOB, far_back BLOB,
        near_samples INTEGER NOT NULL DEFAULT 0, far_samples INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Every colour name the camera gave the shirt / trousers during the walk (JSON list):
    # one pale shirt reads light blue, navy, blue or pink by light and angle.
    for col_ in ("upper_set", "lower_set"):
        try:
            db.execute(f"ALTER TABLE authorized_band_profiles ADD COLUMN {col_} TEXT")
        except sqlite3.OperationalError:
            pass
    # Exact colour values (hex, JSON list) the camera read on the CURRENT outfit's shirt /
    # trousers - compared by hue angle, which colour NAMES are too coarse for.
    for col_ in ("upper_hexes", "lower_hexes", "back_upper", "back_lower"):
        try:
            db.execute(f"ALTER TABLE authorized_appearance ADD COLUMN {col_} TEXT")
        except sqlite3.OperationalError:
            pass
    for col_ in ("back_upper", "back_lower"):   # colours read on the saved BACK view of an earlier outfit
        try:
            db.execute(f"ALTER TABLE authorized_outfits ADD COLUMN {col_} TEXT")
        except sqlite3.OperationalError:
            pass
    # Hybrid Re-ID Branch B (body-shape): one running silhouette-ratio vector per
    # REGISTERED person, same rule as authorized_appearance above - only ever
    # written from a genuine FACE confirmation (see maybe_refresh_authorized_profile),
    # never from a shape-only match, so a borderline shape match can never
    # reinforce its own profile. A separate table (not a column on
    # authorized_appearance) because this vector has a different shape/dimension
    # and its own, independent lifecycle - see body_shape_extractor.py.
    db.execute("""CREATE TABLE IF NOT EXISTS body_shape_features (
        person_id TEXT PRIMARY KEY,
        shape_vector BLOB NOT NULL,
        quality REAL NOT NULL DEFAULT 0,
        samples INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Hybrid Re-ID Branch C (pose). Same rule again: only ever written from a
    # genuine face confirmation, own table (different vector shape/lifecycle),
    # independent of both the OSNet and body-shape profiles above.
    db.execute("""CREATE TABLE IF NOT EXISTS pose_features (
        person_id TEXT PRIMARY KEY,
        pose_vector BLOB NOT NULL,
        quality REAL NOT NULL DEFAULT 0,
        samples INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # One row per sighting (throttled - not every frame) of ANY of the three kinds of
    # identity the live view can show: a registered person, a face-based Unknown
    # (U-code), or a faceless Body code (B-code). This is the light-weight version of
    # the "track_observations" / "camera history" idea - enough to answer "which
    # cameras has this person been seen on, and when" without a heavier per-frame log.
    db.execute("""CREATE TABLE IF NOT EXISTS global_person_sightings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        global_id TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'unknown',
        label TEXT NOT NULL DEFAULT '',
        camera_id INTEGER,
        camera_name TEXT NOT NULL DEFAULT '',
        seen_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_global_sightings_id_time ON global_person_sightings(global_id, seen_at)")
    # Hybrid Re-ID: the camera-to-camera hand-off timeline for a global ID -
    # global_person_sightings already has the where/when; this is the A->B
    # relationship between two consecutive sightings, written by
    # global_id_manager.note_sighting() via record_global_sighting() below.
    # "plausible"=0 flags a hand-off too fast to be a real walk between two
    # cameras (more likely a mismatch) - kept, not dropped, for the debug view.
    db.execute("""CREATE TABLE IF NOT EXISTS camera_transitions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        global_id TEXT NOT NULL,
        from_camera_id INTEGER,
        to_camera_id INTEGER,
        transit_seconds REAL NOT NULL DEFAULT 0,
        plausible INTEGER NOT NULL DEFAULT 1,
        observed_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_camera_transitions_id_time ON camera_transitions(global_id, observed_at)")
    # Hybrid Re-ID: the heavier, per-branch-score version of global_person_sightings -
    # feeds the dashboard debug view (Appearance/Body-Shape/Pose/Fused score +
    # decision). A separate, throttled table rather than widening the light one
    # above, so existing code reading global_person_sightings is untouched.
    # Not yet written by the live tracker loop (fusion isn't wired in there yet -
    # see the integration plan's phased build order); the table exists so that
    # wiring has somewhere to write to once it lands.
    db.execute("""CREATE TABLE IF NOT EXISTS track_observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        global_id TEXT NOT NULL,
        camera_id INTEGER,
        track_local_id INTEGER,
        appearance_score REAL,
        body_shape_score REAL,
        pose_score REAL,
        fused_score REAL,
        decision TEXT NOT NULL DEFAULT '',
        observed_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_track_observations_id_time ON track_observations(global_id, observed_at)")
    # Hybrid Re-ID: the CANDIDATE identity state (see identity_state_manager.py) -
    # a visitor the fused score suggests might be a specific registered person,
    # pending an actual face confirmation. Same "not yet written by the live
    # loop" note as track_observations above.
    db.execute("""CREATE TABLE IF NOT EXISTS identity_candidates (
        candidate_id TEXT PRIMARY KEY,
        first_seen TEXT DEFAULT CURRENT_TIMESTAMP,
        last_seen TEXT DEFAULT CURRENT_TIMESTAMP,
        best_similarity REAL NOT NULL DEFAULT 0,
        linked_person_id TEXT,
        status TEXT NOT NULL DEFAULT 'Candidate')""")
    # Audit trail of why a candidate was ever linked toward a person - which
    # branch (appearance/body_shape/pose/face) contributed, and its score.
    db.execute("""CREATE TABLE IF NOT EXISTS identity_associations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        candidate_id TEXT NOT NULL,
        person_id TEXT NOT NULL,
        evidence_type TEXT NOT NULL DEFAULT '',
        score REAL NOT NULL DEFAULT 0,
        observed_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_identity_assoc_candidate ON identity_associations(candidate_id)")
    # Appearance of the person in each event (Phase 1: age, gender, clothes colour).
    # The *_type / headwear / glasses / bag / mask columns are filled by Phase 2 (AI vision).
    db.execute("""CREATE TABLE IF NOT EXISTS person_appearance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id INTEGER UNIQUE,
        camera_id INTEGER,
        camera_name TEXT NOT NULL DEFAULT '',
        person_id TEXT NOT NULL DEFAULT '',
        person_name TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT '',
        seen_at TEXT,
        age INTEGER,
        age_range TEXT NOT NULL DEFAULT '',
        gender TEXT NOT NULL DEFAULT '',
        upper_color TEXT NOT NULL DEFAULT '',
        upper_hex TEXT NOT NULL DEFAULT '',
        lower_color TEXT NOT NULL DEFAULT '',
        lower_hex TEXT NOT NULL DEFAULT '',
        upper_visible INTEGER NOT NULL DEFAULT 0,
        lower_visible INTEGER NOT NULL DEFAULT 0,
        age_samples INTEGER NOT NULL DEFAULT 0,
        upper_type TEXT NOT NULL DEFAULT '',
        lower_type TEXT NOT NULL DEFAULT '',
        headwear TEXT NOT NULL DEFAULT '',
        glasses TEXT NOT NULL DEFAULT '',
        bag TEXT NOT NULL DEFAULT '',
        mask TEXT NOT NULL DEFAULT '',
        description TEXT NOT NULL DEFAULT '',
        source TEXT NOT NULL DEFAULT 'local',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_appearance_time ON person_appearance(seen_at)")
    # AI Assistant: chat history per user, and daily usage (free API limits).
    db.execute("""CREATE TABLE IF NOT EXISTS ai_chat_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        tools TEXT NOT NULL DEFAULT '',
        created_at TEXT DEFAULT (datetime('now','localtime')))""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_ai_chat_user ON ai_chat_messages(user_id, id)")
    ensure_column(db, "ai_chat_messages", "media", "TEXT NOT NULL DEFAULT ''")
    db.execute("""CREATE TABLE IF NOT EXISTS ai_usage (
        day TEXT PRIMARY KEY,
        questions INTEGER NOT NULL DEFAULT 0,
        requests INTEGER NOT NULL DEFAULT 0)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_appearance_person ON person_appearance(person_id)")
    for key, value in defaults.items():
        db.execute("INSERT OR IGNORE INTO app_settings(setting_key,setting_value) VALUES (?,?)", (key, value))
    _migrate_security_and_time(db)
    db.commit()


# Tables whose created_at column SQLite fills with CURRENT_TIMESTAMP (UTC). Everything
# else in the system uses Sri Lanka local time, so new rows are switched to local time
# by a trigger and old rows are converted once.
_LOCAL_TIME_COLUMNS = (("people", "created_at"), ("cameras", "created_at"), ("access_history", "created_at"),
                       ("person_appearance", "created_at"))


def _migrate_security_and_time(db):
    # 1. Camera URLs (with passwords) are stored encrypted.
    for row in db.execute("SELECT id, rtsp_url FROM cameras").fetchall():
        value = row["rtsp_url"] or ""
        if value and not value.startswith("enc1:"):
            db.execute("UPDATE cameras SET rtsp_url=? WHERE id=?", (encrypt_secret(value), row["id"]))
            print(f"[Security] Camera {row['id']}: RTSP URL encrypted in the database.")
    # 2. Local time for created_at columns.
    done = db.execute("SELECT setting_value FROM app_settings WHERE setting_key='local_time_migrated'").fetchone()
    for table, column in _LOCAL_TIME_COLUMNS:
        cols = {r["name"] for r in db.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            continue
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS trg_{table}_{column}_local AFTER INSERT ON {table}
                       BEGIN UPDATE {table} SET {column}=datetime('now','localtime') WHERE rowid=NEW.rowid; END""")
        if not done:
            db.execute(f"UPDATE {table} SET {column}=datetime({column}, 'localtime') WHERE {column} IS NOT NULL")
    if not done:
        db.execute("INSERT OR REPLACE INTO app_settings(setting_key, setting_value) VALUES('local_time_migrated', '1')")
    # 3. Old, unused and empty tables from earlier versions.
    for table in ("access_events", "face_embeddings"):
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if exists and db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0:
            db.execute(f"DROP TABLE {table}")
            print(f"[Database] Removed the old empty table '{table}'.")


def get_settings():
    rows = get_db().execute("SELECT setting_key,setting_value FROM app_settings").fetchall()
    settings = {r["setting_key"]: r["setting_value"] for r in rows}
    try:
        settings["roi_points_json"] = json.loads(settings.get("roi_points", "[]"))
    except (ValueError, TypeError):
        settings["roi_points_json"] = []
    return settings


def save_settings(values):
    db = get_db()
    for key, value in values.items():
        db.execute("""INSERT INTO app_settings(setting_key,setting_value) VALUES (?,?)
        ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value""", (key, str(value)))
    db.commit()


def current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    return get_db().execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()


def _no_cookie_redirect(endpoint):
    """Back to the login page. Right after a correct login (li=1) a missing session means
    the browser did not keep the login cookie - say so, instead of silently showing the
    login page again (looked like "only the login page loads" on a phone)."""
    if request.args.get("li") == "1":
        print(f"[Security] Login OK but no session cookie came back from {request.remote_addr} "
              f"({request.headers.get('User-Agent', '?')[:80]}) - browser is blocking cookies")
        return redirect(url_for(endpoint, nocookie=1))
    return redirect(url_for(endpoint))


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if not user:
            session.clear()
            return _no_cookie_redirect("login")
        g.user = user
        return view(*args, **kwargs)
    return wrapped



@app.route("/favicon.ico")
def favicon():
    """Browsers ask for /favicon.ico on their own: answer with the app icon (no login needed)."""
    return app.send_static_file("img/app-icon.png")


@app.route("/api/theme", methods=["GET", "POST"])
@login_required
def theme_preference_api():
    """Read or save the shared theme preference for the authenticated role."""
    role_key = "theme_admin" if g.user["role"] == "admin" else "theme_user"
    db = get_db()
    if request.method == "GET":
        row = db.execute(
            "SELECT setting_value FROM app_settings WHERE setting_key=?", (role_key,)
        ).fetchone()
        theme = row["setting_value"] if row else "light"
        if theme not in ("light", "dark"):
            theme = "light"
        return jsonify(ok=True, theme=theme, role=g.user["role"])

    payload = request.get_json(silent=True) or {}
    theme = payload.get("theme")
    if theme not in ("light", "dark"):
        return jsonify(ok=False, message="Theme must be 'light' or 'dark'."), 400
    db.execute(
        "INSERT INTO app_settings(setting_key, setting_value) VALUES (?, ?) "
        "ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value",
        (role_key, theme),
    )
    db.commit()
    return jsonify(ok=True, theme=theme, role=g.user["role"])


def user_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if not user:
            session.clear()
            return _no_cookie_redirect("login")
        if user["role"] == "admin":
            return redirect(url_for("admin_dashboard"))
        g.user = user
        return view(*args, **kwargs)
    return wrapped


def in_user_view():
    """True while an admin is using the User View; admin pages stay closed until they switch back."""
    return session.get("view_mode") == "user"


def acting_role(user=None):
    """Role the current page should behave as: 'user' for real users and for admins in User View."""
    user = user if user is not None else getattr(g, "user", None)
    if not user:
        return "user"
    return "user" if user["role"] != "admin" or in_user_view() else "admin"


@app.context_processor
def inject_view_role():
    uid = session.get("user_id")
    if not uid:
        return {"view_role": "user"}
    try:
        row = get_db().execute("SELECT role FROM users WHERE id=?", (uid,)).fetchone()
    except sqlite3.Error:
        row = None
    return {"view_role": acting_role(row) if row else "user"}


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if not user:
            session.clear()
            return _no_cookie_redirect("admin_login")
        if user["role"] != "admin":
            flash("Admin account ekak awashyai.", "error")
            return redirect(url_for("dashboard"))
        if in_user_view():
            # Admin is in User View: keep them on the user side until they use "Switch to Admin View".
            if request.path.startswith(("/api/", "/admin/")) and request.method != "GET" or request.is_json:
                return jsonify(ok=False, message="Switch to Admin View first."), 403
            return redirect(url_for("user_view"))
        g.user = user
        return view(*args, **kwargs)
    return wrapped


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def home():
    user = current_user()
    if user:
        if user["role"] == "admin":
            return redirect(url_for("user_view" if in_user_view() else "admin_dashboard"))
        return redirect(url_for("dashboard"))
    return render_template("welcome.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        wait = _login_wait_seconds(username)
        if wait:
            flash(f"Too many wrong passwords. Please wait {max(1, round(wait / 60))} minute(s) and try again.", "error")
            return render_template("login.html"), 429
        # Letter case ignored: a phone keyboard turns "Admin" into "admin" (or the reverse).
        user = get_db().execute("SELECT * FROM users WHERE username=? COLLATE NOCASE "
                                "ORDER BY username=? DESC LIMIT 1", (username, username)).fetchone()
        if user and check_password_hash(user["password_hash"], request.form.get("password", "")):
            _login_ok(username)
            session.clear()
            session["user_id"] = user["id"]
            # li=1: "just logged in" - if the next page arrives WITHOUT the session cookie,
            # the browser refused it (private mode / cookies blocked); see _no_cookie_redirect.
            return redirect(url_for("admin_dashboard" if user["role"] == "admin" else "dashboard", li=1))
        _login_failed(username)
        flash("Username or password invalid.", "error")
    return render_template("login.html")


@app.route("/admin-login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        wait = _login_wait_seconds(username)
        if wait:
            flash(f"Too many wrong passwords. Please wait {max(1, round(wait / 60))} minute(s) and try again.", "error")
            return render_template("admin_login.html"), 429
        user = get_db().execute("SELECT * FROM users WHERE username=? COLLATE NOCASE AND role='admin' "
                                "ORDER BY username=? DESC LIMIT 1", (username, username)).fetchone()
        if user and check_password_hash(user["password_hash"], request.form.get("password", "")):
            _login_ok(username)
            session.clear()
            session["user_id"] = user["id"]
            return redirect(url_for("admin_dashboard", li=1))
        _login_failed(username)
        flash("Admin username or password invalid.", "error")
    return render_template("admin_login.html")


def render_user_dashboard():
    db = get_db()
    events = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 200").fetchall()
    total = db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    authorized = db.execute("SELECT COUNT(*) FROM events WHERE lower(status) LIKE '%authorized%'").fetchone()[0]
    blocked = db.execute("""SELECT COUNT(*) FROM events WHERE lower(status) LIKE '%unknown%' OR lower(status) LIKE '%denied%' OR lower(status) LIKE '%blocked%'""").fetchone()[0]
    cameras = db.execute("SELECT * FROM cameras WHERE enabled=1 ORDER BY id").fetchall()
    return render_template("user_dashboard.html", user=g.user, recent_events=events,
        total_detections=total, authorized_count=authorized, unknown_count=blocked,
        camera_count=sum(1 for c in cameras if c["status"] == "Connected"),
        cameras=cameras, settings=get_settings())


@app.route("/dashboard")
@user_required
def dashboard():
    return render_user_dashboard()


@app.route("/user-view")
@login_required
def user_view():
    # Admin can preview the user dashboard without logging out. From here every page
    # (events, videos, access history, profile, back button) stays on the user side.
    if g.user["role"] == "admin":
        session["view_mode"] = "user"
    return render_user_dashboard()


@app.route("/people")
@login_required
def people_page():
    """Read-only People Management for the user side (no add, edit or delete).
    Admins manage people in System Settings → People Management."""
    if acting_role() == "admin":
        return redirect(url_for("admin_settings") + "#people")
    people = get_db().execute(
        "SELECT person_id, name, department, status, photo_filename FROM people ORDER BY person_id").fetchall()
    return render_template("people.html", user=g.user, people=people)


@app.route("/switch-admin-view")
@login_required
def switch_admin_view():
    """Leave the User View and return to the Admin Dashboard."""
    session.pop("view_mode", None)
    if g.user["role"] != "admin":
        return redirect(url_for("dashboard"))
    return redirect(url_for("admin_dashboard"))


@app.route("/admin-dashboard")
@admin_required
def admin_dashboard():
    db = get_db()
    people = db.execute("SELECT * FROM people ORDER BY id DESC").fetchall()
    cameras = db.execute("SELECT * FROM cameras ORDER BY id").fetchall()
    events = [dict(row) for row in db.execute("""
        SELECT e.*,
               COALESCE((
                   SELECT p.person_id FROM people p
                   WHERE (TRIM(COALESCE(e.person_name, '')) <> ''
                          AND lower(TRIM(e.person_name)) NOT IN ('unknown', '-', 'none')
                          AND p.name = e.person_name)
                   ORDER BY p.person_id
                   LIMIT 1
               ), '-') AS display_person_id,
               COALESCE(NULLIF(TRIM(e.camera_name), ''), '—') AS display_camera_name,
               COALESCE(NULLIF(e.image_filename, ''), '') AS image_filename,
               COALESCE((
                   SELECT p.photo_filename FROM people p
                   WHERE (TRIM(COALESCE(e.person_name, '')) <> ''
                          AND lower(TRIM(e.person_name)) NOT IN ('unknown', '-', 'none')
                          AND p.name = e.person_name)
                   ORDER BY p.person_id
                   LIMIT 1
               ), '') AS photo_filename
        FROM events e
        ORDER BY e.id DESC LIMIT 10
    """).fetchall()]
    total_people = db.execute("SELECT COUNT(*) FROM people").fetchone()[0]
    authorized = db.execute("SELECT COUNT(*) FROM people WHERE lower(status)='authorized'").fetchone()[0]
    blocked_people = db.execute("SELECT COUNT(*) FROM people WHERE lower(status) IN ('blocked','unknown','denied')").fetchone()[0]
    active_cameras = sum(1 for c in cameras if c["enabled"] and c["status"] == "Connected")
    return render_template("admin_dashboard.html", user=g.user, people=people, cameras=cameras,
        user_count=total_people, authorized_count=authorized, blocked_count=blocked_people,
        active_camera_count=active_cameras, recent_events=events, settings=get_settings())


@app.route("/admin/cameras/add", methods=["GET", "POST"])
@admin_required
def add_camera():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        rtsp = request.form.get("rtsp_url", "").strip()
        resolution = request.form.get("resolution", "1920x1080")
        fps = request.form.get("fps", "25")
        if not name or not rtsp:
            flash("Camera Name saha RTSP URL required.", "error")
            return redirect(url_for("add_camera"))
        try:
            fps = int(fps)
            if fps not in (10, 15, 20, 25, 30): pass
        except Exception:
            fps = 30
        if fps not in (10, 15, 20, 25, 30):
            fps = 30
        try:
            cur = get_db().execute("INSERT INTO cameras(name,rtsp_url,resolution,fps,enabled,status) VALUES(?,?,?,?,1,'Disconnected')",
                (name, encrypt_secret(rtsp), resolution, fps))
            get_db().commit()
            ensure_camera_worker(cur.lastrowid)
        except sqlite3.IntegrityError:
            flash("Me camera name eka already use karanawa.", "error")
            return redirect(url_for("add_camera"))
        flash("Camera added. Test Connection karala status verify karanna.", "success")
        return redirect(url_for("admin_settings") + "#cameras")
    return render_template("camera_form.html", user=g.user, camera=None)


@app.route("/admin/cameras/<int:camera_id>/edit", methods=["GET", "POST"])
@admin_required
def edit_camera(camera_id):
    camera = get_db().execute("SELECT * FROM cameras WHERE id=?", (camera_id,)).fetchone()
    if not camera:
        flash("Camera not found.", "error")
        return redirect(url_for("admin_dashboard"))
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        rtsp = request.form.get("rtsp_url", "").strip()
        resolution = request.form.get("resolution", "1920x1080")
        try:
            fps = int(request.form.get("fps", "25"))
        except ValueError:
            fps = 25
        if fps not in (10, 15, 20, 25, 30):
            fps = 25
        if not name or not rtsp:
            flash("Camera Name saha RTSP URL required.", "error")
            return redirect(url_for("edit_camera", camera_id=camera_id))
        try:
            get_db().execute("UPDATE cameras SET name=?,rtsp_url=?,resolution=?,fps=?,status='Disconnected' WHERE id=?",
                (name, encrypt_secret(rtsp), resolution, fps, camera_id))
            get_db().commit()
            ensure_camera_worker(camera_id)  # restarts the worker with the new URL/name
        except sqlite3.IntegrityError:
            flash("Me camera name eka already use karanawa.", "error")
            return redirect(url_for("edit_camera", camera_id=camera_id))
        flash("Camera updated.", "success")
        return redirect(url_for("admin_settings") + "#cameras")
    camera = dict(camera)
    camera["rtsp_url"] = decrypt_secret(camera["rtsp_url"])
    return render_template("camera_form.html", user=g.user, camera=camera)


@app.route("/admin/cameras/<int:camera_id>/delete", methods=["POST"])
@admin_required
def delete_camera(camera_id):
    stop_camera_worker(camera_id)
    get_db().execute("DELETE FROM cameras WHERE id=?", (camera_id,))
    try:
        get_db().execute("DELETE FROM camera_lines WHERE camera_id=?", (camera_id,))
    except sqlite3.Error:
        pass
    get_db().commit()
    flash("Camera deleted.", "success")
    return redirect(url_for("admin_settings") + "#cameras")


@app.route("/admin/cameras/<int:camera_id>/enabled", methods=["POST"])
@admin_required
def set_camera_enabled(camera_id):
    """Enable / disable a camera without deleting it (ROI, lines and settings are kept).
    A disabled camera has no worker: it is not opened, not retried (no RTSP timeout
    warnings for a camera that is unplugged) and is hidden from the dashboards."""
    db = get_db()
    camera = db.execute("SELECT id, name FROM cameras WHERE id=?", (camera_id,)).fetchone()
    if not camera:
        flash("Camera not found.", "error")
        return redirect(url_for("admin_settings") + "#cameras")
    enable = request.form.get("enabled") == "1"
    db.execute("UPDATE cameras SET enabled=?, status='Disconnected' WHERE id=?", (1 if enable else 0, camera_id))
    db.commit()
    if enable:
        ensure_camera_worker(camera_id)
        flash(f"Camera {camera['name']} enabled - connecting…", "success")
    else:
        stop_camera_worker(camera_id)
        flash(f"Camera {camera['name']} disabled. It is no longer opened or retried; enable it again any time.", "success")
    print(f"[CameraWorker] Camera {camera_id} ({camera['name']}) {'enabled' if enable else 'disabled'} by admin")
    return redirect(url_for("admin_settings") + "#cameras")


@app.route("/admin/cameras/<int:camera_id>/test", methods=["POST"])
@admin_required
def test_camera(camera_id):
    """Verify RTSP by opening the stream and reading one frame."""
    camera = get_db().execute(
        "SELECT * FROM cameras WHERE id=?", (camera_id,)
    ).fetchone()
    if not camera:
        return jsonify(ok=False, message="Camera not found."), 404
    if cv2 is None:
        return jsonify(
            ok=False, status="Disconnected",
            message="OpenCV missing. Run: python -m pip install opencv-python"
        ), 500

    cap = None
    connected = False
    try:
        # Configure RTSP timeouts before opening, where supported by OpenCV.
        cap = cv2.VideoCapture()
        try:
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        except Exception:
            pass
        opened = cap.open(decrypt_secret(camera["rtsp_url"]), cv2.CAP_FFMPEG)
        if opened and cap.isOpened():
            ok, frame = cap.read()
            connected = bool(ok and frame is not None and frame.size > 0)
    except Exception:
        connected = False
    finally:
        if cap is not None:
            cap.release()

    status = "Connected" if connected else "Disconnected"
    get_db().execute("UPDATE cameras SET status=? WHERE id=?", (status, camera_id))
    get_db().commit()
    if connected:
        return jsonify(ok=True, status=status,
                       message="RTSP connection successful; video frame received.")
    return jsonify(
        ok=False, status=status,
        message="RTSP test failed. Check camera IP, port, credentials, stream path, and network."
    ), 200


@app.route("/api/cameras/<int:camera_id>")
@login_required
def camera_status_api(camera_id):
    camera = get_db().execute("SELECT id,name,resolution,fps,status,enabled FROM cameras WHERE id=?", (camera_id,)).fetchone()
    if not camera:
        return jsonify(ok=False, message="Camera not found."), 404
    return jsonify(ok=True, camera=dict(camera))


@app.route("/api/liveness-status")
def liveness_status():
    """Diagnostic endpoint: reports whether the anti-spoof model is installed."""
    try:
        info = get_liveness_info() if get_liveness_info else {"model_available": False, "model_loaded": False}
    except Exception as exc:
        info = {"model_available": False, "model_loaded": False, "error": str(exc)}
    return jsonify(info)


@app.route("/api/runtime-status")
@admin_required
def runtime_status():
    """Admin diagnostics: which provider (CPU/CUDA) each model really uses and inference time."""
    try:
        info = get_face_runtime_info() if get_face_runtime_info else {"error": "face_detection module unavailable"}
    except Exception as exc:
        info = {"error": str(exc)}
    info.update({
        "detection_fps_limit": DETECTION_FPS,
        "video_hw_decode_enabled": VIDEO_HW_DECODE,
        "opencv_version": getattr(cv2, "__version__", None) if cv2 is not None else None,
        "camera_workers": camera_worker_status(),
        "person_detection": get_person_info() if get_person_info else {"error": "person_detection.py not available"},
        "opencv_threads": OPENCV_THREADS,
        "event_video_encoder": EVENT_VIDEO_ENCODER or "not used yet",
    })
    return jsonify(info)


# Active event clips are written from the moment a Blocked/Unknown face is detected.
# Each camera can have one active clip at a time to avoid duplicate overlapping files.
ACTIVE_EVENT_VIDEOS = {}
EVENT_VIDEO_LOCK = __import__("threading").RLock()
# Suppress duplicate log writes when a browser reconnects or more than one page
# briefly observes the same face. Identity/status changes remain separate events.
EVENT_DEDUPE_LOCK = __import__("threading").RLock()
RECENT_RECOGNITION_EVENTS = {}
RECOGNITION_EVENT_COOLDOWN_SECONDS = 4.0
UNKNOWN_EVENT_COOLDOWN_SECONDS = 60.0
# Clip length is a setting (Settings -> Event -> Event Video Length), global or
# per camera. EVENT_VIDEO_SECONDS is only the fallback when the setting is missing.
EVENT_VIDEO_CHOICES = ("5", "10", "20", "30")
EVENT_VIDEO_SECONDS = 10.0
# Recording FPS is also a setting (Settings -> Event -> Event Video FPS), global or
# per camera. EVENT_VIDEO_FPS is only the fallback when the setting is missing.
EVENT_VIDEO_FPS_CHOICES = ("8", "10", "12", "15")
EVENT_VIDEO_FPS = 12.0


def event_video_seconds(value, default=EVENT_VIDEO_SECONDS):
    """Clip length in seconds from a stored setting value, with a safe fallback."""
    text = str(value if value is not None else "")
    return float(text) if text in EVENT_VIDEO_CHOICES else float(default)


def event_video_fps(value, default=EVENT_VIDEO_FPS):
    """Clip recording FPS from a stored setting value, with a safe fallback."""
    text = str(value if value is not None else "")
    return float(text) if text in EVENT_VIDEO_FPS_CHOICES else float(default)

# Downscale event recordings to reduce CPU load and disk usage on multi-camera systems.
EVENT_VIDEO_MAX_WIDTH = 960

# ---------------- Performance settings ----------------
def _env_float(name, default, low, high):
    try:
        return max(low, min(high, float(os.environ.get(name, default))))
    except (TypeError, ValueError):
        return default


# Face detection runs at most this many times per second per camera stream.
# Tracking smooths the boxes between detections. Set DETECTION_FPS=12 to run more often.
DETECTION_FPS = _env_float("DETECTION_FPS", 10.0, 2.0, 30.0)
# GPU (hardware, D3D11) video decoding for RTSP. OFF by default: on this machine the
# single 2 GB GTX 960 already drives the display and runs every AI model through CUDA;
# adding D3D11 decoding on top pushed it into a Windows driver reset ("device removed",
# 887A0005), which killed both the decoder and the CUDA models (CUDA failure 999).
# Set VIDEO_HW_DECODE=1 to try hardware decoding again.
VIDEO_HW_DECODE = os.environ.get("VIDEO_HW_DECODE", "0") == "1"


def _hw_decode_params():
    """OpenCV open() parameters requesting any available hardware video decoder."""
    if cv2 is None:
        return None
    accel_prop = getattr(cv2, "CAP_PROP_HW_ACCELERATION", None)
    accel_any = getattr(cv2, "VIDEO_ACCELERATION_ANY", None)
    if accel_prop is None or accel_any is None:
        return None  # OpenCV build too old for hardware decode parameters
    return [accel_prop, accel_any,
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000]


# ---------------- IN/OUT line counting ----------------
# A tracked face that crosses the IN line and then the OUT line is counted as IN.
# A tracked face that crosses the OUT line and then the IN line is counted as OUT.
LINE_PENDING_TIMEOUT_SECONDS = 20.0   # max time allowed between crossing the first and second line
LINE_ORPHAN_SECONDS = 3.0             # a lost track's pending crossing can be inherited for this long
LINE_COUNT_LOCK = __import__("threading").RLock()

# How long a just-dropped track's AUTHORIZED identity can still be handed straight
# to a brand-new body_reid track that pops up in roughly the same spot (see
# identity_orphans below). This closes the "sometimes authorized, sometimes
# Unknown" flicker reported for Re-ID tracking: once a track with a confirmed
# identity is lost for a couple of cycles (a momentary YOLO miss, brief
# occlusion, stepping just outside the Tracking Area boundary for a beat) and a
# brand-new body_reid track has to be created from scratch, that new track used
# to be judged purely on whether ONE single fresh appearance sample happened to
# clear the full authorized-match threshold - and a single OSNet sample is noisy
# enough (pose, lighting, motion blur) that this coin-flip is exactly what the
# user saw as intermittent Unknown. Nobody else can realistically have swapped
# into the same spot within this short a window, so a close-enough position
# match here is treated as the same person, same reasoning as the position-only
# continuity bridge used for tracks that are still alive.
IDENTITY_ORPHAN_SECONDS = 4.0

# Multi-frame consistency window for a newly-created, UNMATCHED faceless/body_reid
# track (Unknown or anonymous B-code): how long it keeps getting a fresh chance at
# match_authorized_appearance_verified() against the registered-person gallery, on
# every later cycle it's still tracked by position, instead of being judged ONCE
# (at creation, from a single possibly-noisy OSNet sample) and then frozen as
# Unknown forever after. Without this, a track that happens to miss the threshold
# on its first sample never gets re-checked: subsequent cycles bridge it to itself
# by appearance/position (see the fpairs loop below), which never re-queries the
# authorized gallery for a track that has no recognized_id yet - so one bad first
# frame could mean "Unknown" for the entire rest of that visit even though later
# frames would have matched fine (0.6-0.9+ similarity is common a couple of frames
# later, once the body is fully in view / less motion-blurred). This never lowers
# the match threshold itself - only gives a few more, independent chances to clear
# the SAME threshold, so it cannot turn a genuine stranger into a false Authorized
# any more easily than a single lucky frame already could.
BODY_REID_RETRY_SECONDS = 12.0  # long enough to collect the multi-frame votes while someone walks in


# How long a track that already carries a confirmed identity (Authorized/Blocked)
# may keep being extended by POSITION ALONE - nearest faceless body box, zero
# appearance check - while its face is out of view and nothing else supports the
# match this cycle. Without a cap this never expires: if the real person walks
# out of frame through this exact spot and a completely different, unrelated
# person later happens to pass through the same spot, that stranger would
# silently inherit the first person's Authorized identity forever, because
# "nearest box to the last known position" is the ONLY criterion this fallback
# uses. Capping it to a short window (same order of magnitude as
# IDENTITY_ORPHAN_SECONDS) keeps the intended behaviour - brief face-away
# continuity, like turning around or walking normally - while forcing the track
# to go back through a REAL appearance/face check (or get evicted) once it's
# been riding on position alone for this long with zero fresh appearance
# evidence. See tr["last_verified_hit"], which this window is measured against
# (only genuine face matches and OSNet appearance-threshold matches touch it -
# position-only bridging itself never does).
POSITION_ONLY_BRIDGE_SECONDS = 4.0

# A sanity floor for the position-only bridge above: when a fresh appearance
# sample IS available for the candidate body this cycle, the candidate must
# clear at least this much self-similarity to the track's own stored
# appearance before position-only bridging may hand it the track's identity.
# This is deliberately far below the real matching thresholds (min_sim /
# authorized_body_reid_threshold) - it isn't trying to CONFIRM the match, only
# to catch an obviously different person (different coloured clothing, build)
# standing nearby. Needed because "nearest body box within 1.8x size" is not a
# safe assumption on its own when TWO people are close together and the
# authorized one steps out of frame right as the other person happens to be
# standing near their last known spot - without this check, the stranger's own
# body (even though its own appearance clearly doesn't match) would silently
# inherit the authorized identity on pure proximity.
POSITION_BRIDGE_SANITY_SIM = 0.40  # was 0.30 - let an unknown neighbour inherit a departing authorized box

# Search radius for the position-only bridge above, as a multiple of the
# track's own box size. Deliberately much tighter than the 1.8x radius the
# appearance-VERIFIED continuity loop uses - that loop's generous radius is
# safe because it still requires the candidate to clear a real similarity
# threshold afterward, but position-only bridging has nothing else to go on
# once POSITION_BRIDGE_SANITY_SIM can't run (no appearance sample this
# cycle) and the box-ownership guard can't run either (the neighbour's own
# track already got pruned). At 1.8x, a neighbour standing at ordinary social
# distance easily falls inside the search radius and gets grabbed; this
# tighter radius only allows the kind of small frame-to-frame jitter the SAME
# body naturally has, not a different person standing nearby.
POSITION_ONLY_BRIDGE_RADIUS_MULT = 1.15

# Turn-around hold. An authorized person whose FACE was just confirmed (door ROI
# or tracking area) turns their back: OSNet now sees the back of their clothes,
# similarity to the track's own (front) appearance falls below min_sim, and the
# green box used to be lost once POSITION_ONLY_BRIDGE_SECONDS ran out. Within
# FACE_TURN_HOLD_SECONDS of that face confirmation, the SAME body - the only body
# near the spot, no other tracked person closer, not crowded - is accepted as the
# person's turned view and stored on the track as a second ("back") view, so it
# is matched genuinely (>= min_sim) from then on, however long they stay turned.
FACE_TURN_HOLD_SECONDS = 4.0
FACE_TURN_MIN_SIM = 0.15  # below this the crop is junk/another thing, not a turned view

# Covered face. A face-confirmed authorized person who then covers their face
# (mask, hand, phone, hood) gives a face that reads as "Unknown" - which used to
# REMOVE their name after UNKNOWN_FACE_UNNAME_HITS cycles. The name is kept while
# the body's clothes still match that same track's own appearance at least this
# much (stricter than ordinary continuity, so a box that drifted onto a stranger
# in different clothes is still unnamed).
FACE_COVER_KEEP_SIM = 0.60
# Covered face from a distance. Right after a real face match (the person shown their
# face in the detection area) the track keeps its Authorized box when the face later
# reads Unknown - covered, turned, tiny and blurred at distance - as long as the same
# body is still there. A small far-away body never reaches FACE_COVER_KEEP_SIM against
# its close-up profile, so inside this window a lower clothing score is accepted.
COVERED_FACE_HOLD_SECONDS = 300.0
COVERED_BODY_KEEP_SIM = 0.50
UNKNOWN_BODY_LABEL_AFTER = 2.0   # s a body is tracked unidentified before it is labelled Unknown   # clothes of the carried body vs the face-confirmed person
# A body track that got its ID back after a break (re-entry, or matched by position after
# being lost) shows the remembered name only once its clothes PROVE it at this level -
# otherwise a stranger walking in where the person walked out inherited their name.
COVERED_BODY_REACQ_SIM = 0.62
# A person who leaves the camera and comes back within this long gets the same body ID
# (and box colour / name) back; after it, their live tracking data is forgotten. Unknown
# people's saved IDs (U-codes, B-codes) are deleted once unseen this long too.
BODY_MEMORY_SECONDS = 60.0
UNKNOWN_DATA_TTL_SECONDS = 60.0
FACE_COVER_KEEP_SIM_RECENT = 0.40

# Exit hand-off guard. An authorized person walking OUT of the frame (or the
# tracking area) next to an unknown person used to hand their green box to that
# unknown person: the identity was kept "by position" (orphan inheritance, the
# weak/position-only bridges, the turn-around hold) and the only body left near
# the spot was the stranger. Now every position-based hand-off needs the
# stranger's CLOTHES to match the lost track's own appearance by at least
# HANDOFF_MIN_SIM, never happens for a track that was lost at the frame edge
# (they walked out), and never for a body whose own face is clearly unregistered
# unless the clothes match as strongly as FACE_COVER_KEEP_SIM.
HANDOFF_MIN_SIM = 0.50
FRAME_EDGE_MARGIN = 0.03   # share of width/height: a box this close to the border is "at the edge"

# How often (seconds) the explicit duplicate-identity merge sweep runs, inside
# update_tracks(), per camera. This is a deliberate, independent safety net on
# top of the per-cycle guards above (position-only nearest-owner check, the
# "already an identified track's box" guard at new-track creation, etc): once
# a second, every CURRENT track is grouped by its confirmed identity
# (recognized_id, when it's Authorized/Blocked) and if more than one track
# ever ends up claiming the SAME person at once - a brief race between two of
# the guards above, a track surviving across a code upgrade, anything not yet
# anticipated - they are folded back into a single box immediately, instead
# of only ever being prevented from happening in the first place.
DUPLICATE_MERGE_INTERVAL_SECONDS = 1.0

# Drawn-box motion prediction (get_smoothed_boxes). Person detection runs only a
# few times a second (Settings "person_fps", 3 by default) while boxes are drawn
# ~15x a second, so between two detections the box is moved along the person's
# measured velocity - at most BOX_PREDICT_MAX_LEAD seconds ahead and at most
# BOX_PREDICT_MAX_SHIFT x the box size - and stops extrapolating once no fresh
# detection has arrived for BOX_PREDICT_STALE_SECONDS (person stopped / lost).
BOX_PREDICT_MAX_LEAD = 0.25    # was 0.40 - overshot, then got pulled back (a visible hop)
BOX_PREDICT_MAX_SHIFT = 0.35   # was 0.60
BOX_PREDICT_STALE_SECONDS = 0.80
BOX_PREDICT_MIN_SPEED = 0.15   # box sizes per second; slower = jitter, not walking
# Drawn-box stabilizer (get_smoothed_boxes):
BOX_SIZE_HISTORY = 5           # target size = median of the last N detections (kills 1-frame spikes)
BOX_DEADBAND = 0.02            # centre moves < 2 % of box size are ignored (jitter)
BOX_SIZE_DEADBAND = 0.05       # size changes < 5 % are ignored
BOX_MAX_SPEED = 4.0            # max drawn speed, box sizes per second (running ~ 2-3)
BOX_SNAP_DISTANCE = 1.5        # target this many box sizes away = re-acquired -> snap

# Drawing: two tracked boxes overlapping this much are the same person shown twice -
# only the better one (named over Unknown, then most recently seen) is drawn.
DRAW_DUPLICATE_IOU = 0.50
# A raw person-detection box overlapping a tracked box this much is not drawn: the
# tracked box already shows that person (it used to add a 2nd, lagging box).
DRAW_PERSON_COVERED_IOU = 0.30


def _valid_count_line(obj):
    """Return a normalized {x1,y1,x2,y2} line or None."""
    try:
        line = {k: float(obj[k]) for k in ("x1", "y1", "x2", "y2")}
    except (KeyError, TypeError, ValueError):
        return None
    if not all(0.0 <= v <= 1.0 for v in line.values()):
        return None
    if ((line["x2"] - line["x1"]) ** 2 + (line["y2"] - line["y1"]) ** 2) ** 0.5 < 0.02:
        return None  # too short to be useful
    return {k: round(v, 5) for k, v in line.items()}


def _parse_count_lines(row):
    """Convert a camera_lines row into {'IN': line, 'OUT': line} or None."""
    if not row:
        return None
    try:
        line_in = _valid_count_line(json.loads(row[0] or "null"))
        line_out = _valid_count_line(json.loads(row[1] or "null"))
    except (ValueError, TypeError):
        return None
    if not line_in or not line_out:
        return None
    return {"IN": line_in, "OUT": line_out}


def _segment_cross_t(p, q, a, b):
    """Return t (0<t<=1) where movement p->q crosses segment a-b, else None."""
    rx, ry = q[0] - p[0], q[1] - p[1]
    sx, sy = b[0] - a[0], b[1] - a[1]
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-9:
        return None
    apx, apy = a[0] - p[0], a[1] - p[1]
    t = (apx * sy - apy * sx) / denom
    u = (apx * ry - apy * rx) / denom
    if 0.0 < t <= 1.0 and 0.0 <= u <= 1.0:
        return t
    return None


def record_line_crossing(camera_id, camera_name, direction, track):
    """Store one IN/OUT count.

    Each camera has exactly one background worker and one tracker, so every
    tracked person is counted once; no cross-stream de-duplication is needed.
    """
    direction = "IN" if direction == "IN" else "OUT"
    person_id = str(track.get("recognized_id") or "").strip()
    person_name = str(track.get("recognized_name") or "Unknown").strip() or "Unknown"
    status = str(track.get("recognized_status") or "Unknown").strip() or "Unknown"
    db = None
    try:
        db = sqlite3.connect(DB_PATH, timeout=2)
        db.execute(
            """INSERT INTO line_crossings(camera_id,camera_name,direction,person_id,person_name,status,event_time)
               VALUES(?,?,?,?,?,?,datetime('now','localtime'))""",
            (int(camera_id), camera_name or "", direction, person_id, person_name, status)
        )
        db.commit()
        print(f"[LineCount] Camera {camera_id}: {direction} ({person_name})")
        return True
    except sqlite3.Error as exc:
        print(f"[LineCount] Could not save crossing: {exc}")
        return False
    finally:
        if db is not None:
            db.close()


# ---------------- Access History (IN time / OUT time per person) ----------------
ACCESS_PAIR_WINDOW_HOURS = 24          # an OUT is paired with an open IN from the last 24 hours
UNKNOWN_MATCH_THRESHOLD = 0.42         # same cosine threshold as registered-face recognition
UNKNOWN_GALLERY_DAYS = 30              # unknown visitor IDs are remembered for 30 days
# Same-camera continuity when a tracked face disappears (turned away, hood, mask):
# bridge the track onto a faceless YOLO person box using clothing/body similarity
# (OSNet) plus position - position alone is too weak once the face is gone, and
# appearance alone is too weak to ever assign a NEW identity, so this only ever
# keeps an EXISTING track's box moving. It never creates a track, never changes a
# name, and never writes to Access History - that still requires a face.
#
# FACELESS_BRIDGE_THRESHOLD is the FALLBACK only - the live value always comes from
# the "Body/Clothing Match Sensitivity" setting (Settings -> Tracking), read fresh
# from current_settings every cycle in _camera_worker_loop, so it can be tuned
# without restarting. The same setting also controls BODY_TRACK_THRESHOLD below -
# one dial for "how sure does an appearance match need to be," used everywhere
# appearance (not a face) is the only evidence for who someone is.
BODY_MATCH_THRESHOLD_CHOICES = ("0.45", "0.55", "0.65", "0.80", "0.90")
FACELESS_BRIDGE_THRESHOLD = 0.55


def body_match_threshold(value, default=FACELESS_BRIDGE_THRESHOLD):
    """Parse the "Body/Clothing Match Sensitivity" setting into a cosine threshold."""
    text = str(value if value is not None else "")
    return float(text) if text in BODY_MATCH_THRESHOLD_CHOICES else float(default)


# Authorized Appearance Re-ID (Settings -> Tracking -> "Recognize Authorized Persons
# by Body/Clothing", ON by default): lets a REGISTERED person keep their real name,
# status and box colour even when their face is not visible at all - turned away, far
# from camera, or a different camera entirely - by matching clothing/body appearance
# (OSNet) against a profile built automatically from that SAME person's own earlier
# FACE confirmations. Deliberately separate from, and stricter than,
# BODY_MATCH_THRESHOLD_CHOICES above: that dial only ever keeps an EXISTING track's
# box moving (bridging / assign_body_code), it never assigns a brand-new identity, so
# a looser threshold there is low-risk. This one can hand a REGISTERED person's name to
# a track that had no evidence at all a moment ago, so a false match is a bigger
# mistake than losing an anonymous box - hence a stricter default (0.65 vs 0.55).
AUTHORIZED_BODY_REID_THRESHOLD_CHOICES = ("0.55", "0.65", "0.75", "0.80", "0.90")
AUTHORIZED_APPEARANCE_DEFAULT_THRESHOLD = 0.65
# A face confirmation only ever teaches the appearance profile when it is comfortably
# above the ordinary recognition threshold (not just barely over it) - this margin is
# that safety buffer. It keeps a borderline face match from ever seeding (or drifting)
# a profile that body-only matching would later have to trust unsupervised.
AUTHORIZED_APPEARANCE_MIN_SIMILARITY_MARGIN = 0.08
AUTHORIZED_APPEARANCE_PERSIST_SECONDS = 20.0  # throttle DB writes; the in-memory gallery updates every call
# How often an EXISTING, already-face-tracked person's OSNet appearance signature is
# refreshed, in seconds. Clothing does not change frame-to-frame, so re-running OSNet
# on every detection cycle (DETECTION_FPS, e.g. 10/s) for a track that already has a
# perfectly good recent signature is wasted CPU for no accuracy gain. This is PURELY
# about how often the embedding is refreshed - it has no effect on the box's visual
# smoothness, which is computed separately (get_smoothed_boxes, purely geometric) at
# the full detection rate either way.
APPEARANCE_UPDATE_INTERVAL = 1.0
AUTHORIZED_APPEARANCE_LOCK = __import__("threading").Lock()
_authorized_appearance_gallery = None   # {person_id: {"appearance": np.ndarray}}; loaded lazily
_last_authorized_persist = {}           # {person_id: monotonic_time of last DB write}


def authorized_body_reid_threshold(value, default=AUTHORIZED_APPEARANCE_DEFAULT_THRESHOLD):
    """Parse the "Authorized Match Sensitivity" setting into a cosine threshold."""
    text = str(value if value is not None else "")
    return float(text) if text in AUTHORIZED_BODY_REID_THRESHOLD_CHOICES else float(default)


# Refresh window for the long-term clothing/body profile (Settings -> Tracking ->
# "Clothing Profile Refresh"). Replaces continuously blending every sighting (the
# old update_authorized_appearance() behaviour - still defined below and still used
# by the manual-enrollment unit tests, but no longer fed from a live camera) with a
# single, STABLE vector per outfit: once a clean sample (face confirmed, full
# upper+lower body actually visible - see _full_body_visible) is saved, it is left
# untouched until either this many days pass, or a later clean sample genuinely
# looks like a different outfit - whichever happens first. "Nothing changed" never
# rewrites the DB, so the "samples" count shown in the admin UI again means what it
# says (how many times the profile actually changed), not "how many sightings have
# been blended into one drifting average".
AUTHORIZED_PROFILE_REFRESH_CHOICES = ("1", "2", "3", "7")
# A clean sample scoring BELOW this against the CURRENT stored profile is treated as
# a genuinely different outfit, not just normal matching noise - deliberately looser
# than AUTHORIZED_BODY_REID_THRESHOLD_CHOICES' strictest option so ordinary day-to-
# day variation (slightly different lighting/pose) never looks like a clothing change.
AUTHORIZED_PROFILE_SAME_OUTFIT_THRESHOLD = 0.55
# How many face-heights tall the YOLO person box must be for BOTH the upper body and
# the legs/lower body to be confidently in view (not just a head-and-shoulders crop).
AUTHORIZED_PROFILE_FULL_BODY_RATIO = 4.5


def authorized_profile_refresh_days(value, default="1"):
    """Parse the "Clothing Profile Refresh" setting into a whole number of days."""
    text = str(value if value is not None else "")
    return int(text) if text in AUTHORIZED_PROFILE_REFRESH_CHOICES else int(default)


def _full_body_visible(face, person_box):
    """True only when the YOLO person box below this face is tall enough to show
    BOTH the upper body/torso AND the legs/lower body - not just a head-and-
    shoulders crop. Gates automatic profile saves/refreshes (see
    maybe_refresh_authorized_profile) to clean, full-view samples only - the same
    "full body/torso visible works best" guidance the manual-enrollment photo
    upload already gives, just applied automatically."""
    if not person_box:
        return False
    try:
        face_h = max(1.0, float(face.get("y2", 0)) - float(face.get("y1", 0)))
        box_h = float(person_box["y2"]) - float(person_box["y1"])
    except (TypeError, ValueError, KeyError):
        return False
    return box_h >= face_h * AUTHORIZED_PROFILE_FULL_BODY_RATIO


def _roi_contains_point(polygon, cx, cy):
    """True/False once an ROI shape is actually drawn on the Admin Dashboard Live
    View (cv2.pointPolygonTest; the boundary itself counts as inside); None when no
    shape is drawn at all, meaning "no restriction" to the caller - same convention
    every other ROI-gated feature in this app already uses. Used to only ever teach
    the automatic clothing/body profile (see maybe_refresh_authorized_profile) from
    a sighting inside the ROI - e.g. a doorway checkpoint, where the face confirmation
    itself is most reliable - instead of from a random, possibly distant or
    poorly-lit sighting anywhere in the frame."""
    if polygon is None:
        return None
    return cv2.pointPolygonTest(polygon, (int(cx), int(cy)), False) >= 0


# Multiple outfits per person (see authorized_outfits). A person keeps their
# CURRENT outfit plus up to MAX_SAVED_OUTFITS - 1 earlier ones; an older outfit not
# seen (face-confirmed) for OUTFIT_KEEP_DAYS is forgotten automatically.
MAX_SAVED_OUTFITS = 5
OUTFIT_KEEP_DAYS = 30


def _person_snapshot_jpeg(frame, person_box, height=240):
    """Small JPEG of the person box (for the Saved Profiles page), or None."""
    if frame is None or person_box is None or cv2 is None:
        return None
    try:
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(person_box["x1"])), max(0, int(person_box["y1"]))
        x2, y2 = min(w, int(person_box["x2"])), min(h, int(person_box["y2"]))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = frame[y1:y2, x1:x2]
        scale = height / float(crop.shape[0])
        if scale < 1.0:
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpg.tobytes() if ok else None
    except Exception:
        return None


def _prune_outfits(db, person_id):
    db.execute("DELETE FROM authorized_outfits WHERE person_id=? AND last_seen_at < datetime('now', ?)",
               (person_id, f"-{OUTFIT_KEEP_DAYS} days"))
    ids = [r[0] for r in db.execute(
        "SELECT id FROM authorized_outfits WHERE person_id=? ORDER BY last_seen_at DESC, id DESC", (person_id,))]
    for oid in ids[MAX_SAVED_OUTFITS - 1:]:
        db.execute("DELETE FROM authorized_outfits WHERE id=?", (oid,))


def _archive_current_outfit(db, person_id):
    """Move person_id's CURRENT outfit into the saved-outfits list (kept for matching)."""
    db.execute("""INSERT INTO authorized_outfits(person_id, appearance_embedding, appearance_embedding_alt,
                                                 upper_color, lower_color, snapshot, saved_at, last_seen_at,
                                                 back_upper, back_lower)
                  SELECT person_id, appearance_embedding, appearance_embedding_alt, upper_color, lower_color,
                         snapshot, updated_at, updated_at, back_upper, back_lower
                  FROM authorized_appearance WHERE person_id=?""", (person_id,))
    _prune_outfits(db, person_id)
    # The near/far vectors belong to the outfit that was current - not to the next one.
    db.execute("DELETE FROM authorized_band_profiles WHERE person_id=?", (person_id,))


def _write_current_outfit(db, person_id, emb_bytes, alt_bytes, upper_color, lower_color, snapshot, samples=1,
                          upper_hexes=None, lower_hexes=None):
    """Make this vector person_id's CURRENT outfit. alt (back view), snapshot and the exact
    colour values are written exactly as given - a new outfit must not keep the old
    outfit's back view or colours (None = no colour values: matching falls back to names)."""
    db.execute(
        """INSERT INTO authorized_appearance(person_id, appearance_embedding, samples, updated_at,
                                              upper_color, lower_color, appearance_embedding_alt, snapshot)
           VALUES(?,?,?,CURRENT_TIMESTAMP,?,?,?,?)
           ON CONFLICT(person_id) DO UPDATE SET
             appearance_embedding=excluded.appearance_embedding, samples=excluded.samples,
             updated_at=CURRENT_TIMESTAMP, upper_color=excluded.upper_color, lower_color=excluded.lower_color,
             appearance_embedding_alt=excluded.appearance_embedding_alt, snapshot=excluded.snapshot""",
        (person_id, emb_bytes, int(samples), str(upper_color or ""), str(lower_color or ""), alt_bytes, snapshot))
    try:
        db.execute("UPDATE authorized_appearance SET upper_hexes=?, lower_hexes=? WHERE person_id=?",
                   (json.dumps(upper_hexes) if upper_hexes else None,
                    json.dumps(lower_hexes) if lower_hexes else None, person_id))
        if alt_bytes is None:   # no back view on this outfit -> no back colours either
            db.execute("UPDATE authorized_appearance SET back_upper=NULL, back_lower=NULL WHERE person_id=?", (person_id,))
    except sqlite3.OperationalError:
        pass


def maybe_refresh_authorized_profile(person_id, appearance, camera_id, db=None,
                                      upper_color=None, lower_color=None, snapshot=None):
    """Keep each registered person's clothing profile up to date - automatically,
    from CLEAN samples only (face confirmed, full body in view, not crowded - checked
    by the caller). A person may wear several outfits in a day, so outfits are KEPT,
    not overwritten. Returns what happened (truthy) or False:

      "first"     - no profile yet: this sample becomes the current outfit.
      False       - same outfit as the current one and still within the refresh
                    window (Settings -> "Clothing Profile Refresh"): nothing written.
      "refreshed" - same outfit, refresh window passed: current vector replaced.
      "switched"  - a DIFFERENT outfit they wore before (matches a saved one): that
                    outfit becomes current again, the previous current one is saved.
      "new_outfit"- a genuinely new outfit: the previous current one is moved to the
                    saved outfits (still matched), this sample becomes current.
    """
    import numpy as np
    global _authorized_appearance_gallery
    if cross_cam_reid is None or appearance is None or not person_id:
        return False
    own_db = db if db is not None else sqlite3.connect(DB_PATH, timeout=2)
    try:
        refresh_days = authorized_profile_refresh_days(
            effective_setting(own_db, camera_id, "authorized_profile_refresh_days", "1"))
        refresh_seconds = refresh_days * 86400.0
        emb_bytes = np.asarray(appearance, dtype=np.float32).tobytes()
        row = own_db.execute(
            "SELECT appearance_embedding, updated_at, appearance_embedding_alt, snapshot "
            "FROM authorized_appearance WHERE person_id=?", (person_id,)).fetchone()
        result = "first"
        if row is not None and row[0]:
            stored = _norm_vec(np.frombuffer(row[0], dtype=np.float32))
            age_seconds = None
            try:
                updated_dt = datetime.strptime(str(row[1]), "%Y-%m-%d %H:%M:%S")
                age_seconds = (datetime.utcnow() - updated_dt).total_seconds()
            except (TypeError, ValueError):
                age_seconds = None
            same_outfit = (stored is not None
                            and cross_cam_reid.cosine(stored, appearance) >= AUTHORIZED_PROFILE_SAME_OUTFIT_THRESHOLD)
            still_fresh = age_seconds is not None and age_seconds < refresh_seconds
            if same_outfit and still_fresh:
                return False  # nothing changed - leave the saved profile exactly as it is
            if same_outfit:
                # Same clothes, just due for a refresh: keep its back view, photo and measured colours.
                try:
                    hx = own_db.execute("SELECT upper_hexes, lower_hexes FROM authorized_appearance WHERE person_id=?",
                                        (person_id,)).fetchone() or (None, None)
                except sqlite3.OperationalError:
                    hx = (None, None)
                _write_current_outfit(own_db, person_id, emb_bytes, row[2], upper_color, lower_color,
                                      snapshot or row[3], upper_hexes=_json_list(hx[0]), lower_hexes=_json_list(hx[1]))
                result = "refreshed"
            else:
                # A different outfit. One they already wore (a saved one)?
                best_id, best_sim = None, 0.0
                for oid, blob in own_db.execute(
                        "SELECT id, appearance_embedding FROM authorized_outfits WHERE person_id=?", (person_id,)):
                    vec = _norm_vec(np.frombuffer(blob, dtype=np.float32)) if blob else None
                    if vec is None:
                        continue
                    sim = cross_cam_reid.cosine(vec, appearance)
                    if sim > best_sim:
                        best_id, best_sim = oid, sim
                if best_id is not None and best_sim >= AUTHORIZED_PROFILE_SAME_OUTFIT_THRESHOLD:
                    old = own_db.execute(
                        "SELECT appearance_embedding_alt, upper_color, lower_color, snapshot "
                        "FROM authorized_outfits WHERE id=?", (best_id,)).fetchone()
                    own_db.execute("DELETE FROM authorized_outfits WHERE id=?", (best_id,))
                    _archive_current_outfit(own_db, person_id)
                    _write_current_outfit(own_db, person_id, emb_bytes, old[0], upper_color or old[1],
                                          lower_color or old[2], snapshot or old[3])
                    result = "switched"
                else:
                    _archive_current_outfit(own_db, person_id)
                    _write_current_outfit(own_db, person_id, emb_bytes, None, upper_color, lower_color, snapshot)
                    result = "new_outfit"
        else:
            _write_current_outfit(own_db, person_id, emb_bytes, None, upper_color, lower_color, snapshot)
        if db is None:
            own_db.commit()
        with AUTHORIZED_APPEARANCE_LOCK:
            _authorized_appearance_gallery = None  # reload on next match - picks up the change
        print(f"[AuthorizedReID] {person_id}: clothing profile {result}")
        return result
    except sqlite3.Error as exc:
        print(f"[AuthorizedReID] Could not refresh appearance profile for {person_id}: {exc}")
        return False
    finally:
        if db is None:
            own_db.close()


# Event label for each kind of automatic save (Events page + the admin toast).
PROFILE_SAVE_LABELS = {"first": "Profile Saved", "refreshed": "Profile Refreshed",
                       "switched": "Outfit Switched", "new_outfit": "New Outfit Saved"}


BODY_SHAPE_PROFILE_LOCK = __import__("threading").Lock()
_body_shape_gallery = None   # {person_id: {"vector": np.ndarray, "quality": float}}; loaded lazily
_body_shape_diag_last = {}   # {person_id: monotonic} - throttles the "why isn't this saving" console hint
BODY_SHAPE_DIAG_INTERVAL = 20.0  # seconds between repeat diagnostic prints for the SAME person


def invalidate_body_shape_gallery():
    """Call after any write to body_shape_features so the next match reload picks
    it up - same convention as invalidate_authorized_appearance_gallery()."""
    global _body_shape_gallery
    with BODY_SHAPE_PROFILE_LOCK:
        _body_shape_gallery = None


def maybe_refresh_body_shape_profile(person_id, person_box, camera_id, db=None):
    """Save/replace ONE person's body-shape (silhouette-ratio) vector - Branch B
    of the Hybrid Re-ID design, mirroring maybe_refresh_authorized_profile()
    exactly: only ever called from a FACE-confirmed, full-body-visible sample
    (same caller, same gates - see _learn_profile_continuously), a higher-
    quality new sample always replaces a lower-quality stored one, and this
    never runs at all unless "body_shape_reid" is explicitly turned on.
    Off by default and entirely independent of the OSNet appearance profile
    above - a failure here never affects it.
    """
    if body_shape_extractor is None or not person_id or not person_box:
        return False
    own_db = db if db is not None else sqlite3.connect(DB_PATH, timeout=2)
    try:
        vector, quality = body_shape_extractor.extract_shape_vector(person_box)
        if vector is None:
            # The toggle is ON but nothing is being saved - tell the admin WHY,
            # throttled per person so it doesn't spam the console every cycle.
            now = time.monotonic()
            if now - _body_shape_diag_last.get(person_id, 0.0) >= BODY_SHAPE_DIAG_INTERVAL:
                _body_shape_diag_last[person_id] = now
                if person_box.get("mask") is None:
                    print(f"[BodyShape] {person_id}: no body SHAPE signal this cycle - the YOLO person box has "
                          f"no segmentation mask. Turn ON Settings -> Detection -> 'Person Detection (YOLO11n-seg)' "
                          f"first; without it there is nothing for Body-Shape Profile Learning to measure.")
                else:
                    box_h = float(person_box.get("y2", 0)) - float(person_box.get("y1", 0))
                    print(f"[BodyShape] {person_id}: no body SHAPE signal this cycle - person box height "
                          f"{box_h:.0f}px / needs >= {body_shape_extractor.MIN_BOX_HEIGHT_PX}px, or fewer than "
                          f"{body_shape_extractor.MIN_LEVELS} of 4 body-width levels were measurable "
                          f"(too far from camera, mostly cropped out of frame, or heavily occluded).")
            return False
        row = own_db.execute(
            "SELECT quality FROM body_shape_features WHERE person_id=?", (person_id,)).fetchone()
        if row is not None and float(row[0] or 0.0) >= quality:
            return False  # the stored sample is already as good or better - leave it
        own_db.execute(
            """INSERT INTO body_shape_features(person_id, shape_vector, quality, samples, updated_at)
               VALUES(?,?,?,1,CURRENT_TIMESTAMP)
               ON CONFLICT(person_id) DO UPDATE SET
                 shape_vector=excluded.shape_vector, quality=excluded.quality,
                 samples=samples+1, updated_at=CURRENT_TIMESTAMP""",
            (person_id, vector.tobytes(), quality))
        if db is None:
            own_db.commit()
        invalidate_body_shape_gallery()
        return True
    except sqlite3.Error as exc:
        print(f"[BodyShape] Could not refresh shape profile for {person_id}: {exc}")
        return False
    finally:
        if db is None:
            own_db.close()


POSE_PROFILE_LOCK = __import__("threading").Lock()
_pose_gallery = None   # {person_id: {"vector": np.ndarray, "quality": float}}; loaded lazily
_pose_diag_last = {}   # {person_id: monotonic} - throttles the "why isn't this saving" console hint
_pose_diag_model_warned = False  # the "no model file" reason never changes cycle to cycle - print it once
POSE_DIAG_INTERVAL = 20.0  # seconds between repeat diagnostic prints for the SAME person


def invalidate_pose_gallery():
    """Call after any write to pose_features - same convention as
    invalidate_authorized_appearance_gallery() / invalidate_body_shape_gallery()."""
    global _pose_gallery
    with POSE_PROFILE_LOCK:
        _pose_gallery = None


def maybe_refresh_pose_profile(person_id, frame, person_box, camera_id, db=None):
    """Save/replace ONE person's pose-proportion vector - Branch C of the
    Hybrid Re-ID design, mirroring maybe_refresh_body_shape_profile() exactly:
    only ever called from a FACE-confirmed, full-body-visible sample, a
    higher-quality new sample always replaces a lower-quality stored one, and
    this never runs at all unless "pose_reid" is explicitly turned on.
    Entirely independent of the appearance and body-shape profiles - a
    failure here never affects either of them.
    """
    global _pose_diag_model_warned
    if pose_estimator is None or pose_feature_extractor is None or not person_id or not person_box:
        return False
    own_db = db if db is not None else sqlite3.connect(DB_PATH, timeout=2)
    try:
        pose = pose_estimator.estimate_pose_from_box(frame, person_box)
        if pose is None:
            if not pose_estimator.pose_available():
                if not _pose_diag_model_warned:
                    _pose_diag_model_warned = True
                    print(f"[PoseEstimator] Pose Profile Learning is ON but {pose_estimator.MODEL_PATH} was not "
                          f"found - nothing will ever be saved until that model file is added (or turn the "
                          f"setting back OFF). This message prints once.")
            else:
                now = time.monotonic()
                if now - _pose_diag_last.get(person_id, 0.0) >= POSE_DIAG_INTERVAL:
                    _pose_diag_last[person_id] = now
                    print(f"[PoseEstimator] {person_id}: no pose signal this cycle - the model could not find a "
                          f"confident person pose in this box (too far away, heavily occluded, or an unusual "
                          f"angle). Not an error; will keep trying.")
            return False
        vector, quality = pose_feature_extractor.extract_pose_vector(pose["keypoints"], pose["box_h"])
        if vector is None:
            now = time.monotonic()
            if now - _pose_diag_last.get(person_id, 0.0) >= POSE_DIAG_INTERVAL:
                _pose_diag_last[person_id] = now
                print(f"[PoseEstimator] {person_id}: pose detected but not enough core keypoints (both shoulders "
                      f"+ both hips) were confidently visible this cycle - no pose vector to save.")
            return False
        row = own_db.execute(
            "SELECT quality FROM pose_features WHERE person_id=?", (person_id,)).fetchone()
        if row is not None and float(row[0] or 0.0) >= quality:
            return False  # the stored sample is already as good or better - leave it
        own_db.execute(
            """INSERT INTO pose_features(person_id, pose_vector, quality, samples, updated_at)
               VALUES(?,?,?,1,CURRENT_TIMESTAMP)
               ON CONFLICT(person_id) DO UPDATE SET
                 pose_vector=excluded.pose_vector, quality=excluded.quality,
                 samples=samples+1, updated_at=CURRENT_TIMESTAMP""",
            (person_id, vector.tobytes(), quality))
        if db is None:
            own_db.commit()
        invalidate_pose_gallery()
        return True
    except sqlite3.Error as exc:
        print(f"[PoseEstimator] Could not refresh pose profile for {person_id}: {exc}")
        return False
    finally:
        if db is None:
            own_db.close()


def _log_profile_saved_event(camera_id, camera_name, person_id, person_name, db=None,
                              label="Profile Saved", match_source="profile_saved"):
    """Write a visible row into Event Logs the moment an automatic clothing/body
    profile (see maybe_refresh_authorized_profile) actually saves or replaces a
    vector - requested so the save itself can be watched/confirmed from the
    Events page, instead of being an invisible background write. Status is set
    to a distinct label (not Authorized/Blocked/Unknown) so it is never confused
    with an ordinary recognition event, and carries no image - this is a
    profile-learning marker, not a detection.

    `label`/`match_source` let the SAME marker mechanism be reused for the
    Hybrid Re-ID shape/pose branches ("Shape Profile Saved" / "Pose Profile
    Saved") so "monawada welawa save unada" has a visible, timestamped answer
    on the Events page for those too, not only for the original OSNet
    appearance profile."""
    try:
        own_db = db if db is not None else sqlite3.connect(DB_PATH, timeout=1)
        try:
            own_db.execute(
                """INSERT INTO events(person_name,camera_name,status,event_time,person_id,camera_id,
                                       image_filename,video_filename,match_source)
                   VALUES(?,?,?,datetime('now','localtime'),?,?,?,?,?)""",
                (person_name, camera_name or "", label, person_id, camera_id, "", "", match_source))
            if db is None:
                own_db.commit()
        finally:
            if db is None:
                own_db.close()
    except sqlite3.Error as exc:
        print(f"[AuthorizedReID] Could not log profile-saved event for {person_id}: {exc}")


# Throttles how often _learn_profile_continuously (below) re-checks the same
# person's profile - it is called every detection cycle (10/sec by default),
# and while it never extracts its own OSNet embedding (see below), the SELECT
# it runs via maybe_refresh_authorized_profile is still a DB round trip not
# worth repeating faster than this.
CONTINUOUS_PROFILE_CHECK_SECONDS = 1.0
_last_continuous_profile_check = {}   # {person_id: monotonic time of last attempt}


def _learn_profile_continuously(camera_id, det, person_box, polygon, appearance, frame=None, camera_name=None, db=None):
    """Teach/refresh an authorized person's clothing/body profile the instant a
    clean, full face+top+bottom sample appears - every detection cycle this
    person is tracked, not only at the discrete moments record_recognition_event
    happens to log a new event (first sighting, identity change, or the next
    scheduled relog). Event logging can be many seconds apart (Settings ->
    Tracking -> relog interval) or, on the confirm-delay path, pass no person
    box at all to its own profile-learning check (finalize_pending's captured
    frame is from an earlier moment with nothing to safely pair a person box
    to) - either way the automatic profile could sit stale, or never get
    taught at all, well past the moment a perfectly clean view was available.
    This runs independently of event logging so that gap never matters: as
    long as this person is being actively tracked by face, every cycle is
    another chance to check "is a clean, in-ROI, full face+top+bottom sample
    available RIGHT NOW" and save it the moment one is - continuously, not
    once. See maybe_refresh_authorized_profile for why a "due" check (not
    continuous blending) still only ever actually rewrites the DB when the
    outfit genuinely changed or the refresh window passed.

    `appearance` must be an embedding ALREADY extracted this cycle by the
    caller (the normal, APPEARANCE_UPDATE_INTERVAL-throttled OSNet extraction
    every track already does) - this never extracts its own, so turning this
    check on costs no extra OSNet inference at all, only the cheap recognition-
    threshold/visibility/ROI checks below and (once those pass) one DB read.
    """
    if cross_cam_reid is None or appearance is None or not det:
        return
    person_id = str(det.get("recognized_id") or "").strip()
    person_name = str(det.get("recognized_name") or "").strip()
    if not person_id or person_name.lower() in ("", "unknown", "none", "null"):
        return
    now_mono = time.monotonic()
    last_check = _last_continuous_profile_check.get(person_id, 0.0)
    if now_mono - last_check < CONTINUOUS_PROFILE_CHECK_SECONDS:
        return
    own_db = db if db is not None else sqlite3.connect(DB_PATH, timeout=1)
    try:
        if effective_setting(own_db, camera_id, "authorized_body_reid", "1") != "1":
            return
        # face + top + bottom all genuinely visible - not just a head-and-
        # shoulders crop - same gate as the event-time check, run every cycle.
        if not _full_body_visible(det, person_box):
            return
        if person_box.get("crowded"):
            return  # body box overlaps someone else's: the crop holds a neighbour too
        in_roi = _roi_contains_point(polygon, (det["x1"] + det["x2"]) / 2.0, (det["y1"] + det["y2"]) / 2.0)
        if in_roi is False:
            return
        recognition_threshold = max(0.25, min(0.80, float(
            effective_setting(own_db, camera_id, "recognition_threshold", "0.42"))))
        similarity = float(det.get("recognized_similarity", 0.0))
        if similarity < recognition_threshold + AUTHORIZED_APPEARANCE_MIN_SIMILARITY_MARGIN:
            return
        _last_continuous_profile_check[person_id] = now_mono
        update_authorized_session_appearance(person_id, appearance)
        upper_color, lower_color = None, None
        if sample_clothes_person is not None and frame is not None:
            try:
                sample = sample_clothes_person(frame, person_box, face=det)
                upper_color = (sample.get("upper") or {}).get("name")
                lower_color = (sample.get("lower") or {}).get("name")
            except Exception:
                pass
        saved = maybe_refresh_authorized_profile(person_id, appearance, camera_id, db=own_db,
                                                  upper_color=upper_color, lower_color=lower_color,
                                                  snapshot=_person_snapshot_jpeg(frame, person_box))
        if saved:
            _log_profile_saved_event(camera_id, camera_name, person_id, det.get("recognized_name", person_name),
                                      db=own_db, label=PROFILE_SAVE_LABELS.get(saved, "Profile Saved"))
        # New / incomplete outfit: record a 20 s walk (front + back, near + far).
        maybe_start_auto_walk(camera_id, person_id, det.get("recognized_name", person_name), saved, own_db)
        # Hybrid Re-ID Branch B - entirely optional, off by default (see the
        # "body_shape_reid" setting), and never allowed to affect the existing
        # appearance-profile save above even if it fails.
        if body_shape_extractor is not None and effective_setting(own_db, camera_id, "body_shape_reid", "0") == "1":
            try:
                if maybe_refresh_body_shape_profile(person_id, person_box, camera_id, db=own_db):
                    _log_profile_saved_event(camera_id, camera_name, person_id, det.get("recognized_name", person_name),
                                              db=own_db, label="Shape Profile Saved", match_source="shape_profile_saved")
            except Exception as shape_exc:
                print(f"[BodyShape] Profile learning skipped for {person_id}: {shape_exc}")
        # Hybrid Re-ID Branch C - same independence rule: optional, off by
        # default, and a failure here never affects the appearance or
        # body-shape saves above.
        if pose_estimator is not None and effective_setting(own_db, camera_id, "pose_reid", "0") == "1":
            try:
                if maybe_refresh_pose_profile(person_id, frame, person_box, camera_id, db=own_db):
                    _log_profile_saved_event(camera_id, camera_name, person_id, det.get("recognized_name", person_name),
                                              db=own_db, label="Pose Profile Saved", match_source="pose_profile_saved")
            except Exception as pose_exc:
                print(f"[PoseEstimator] Profile learning skipped for {person_id}: {pose_exc}")
        if db is None:
            own_db.commit()
    except Exception as exc:
        print(f"[AuthorizedReID] Continuous profile check failed for {person_id}: {exc}")
    finally:
        if db is None:
            own_db.close()


# A clothing/body match is a SILHOUETTE/texture match, not an outfit-recognition
# one - someone's FRONT (shirt front, buttons/logo/pattern) and BACK can look
# visibly different to OSNet. The primary profile above is only ever learned from a
# face-confirmed sample, which by definition shows the person's FRONT (you can't see
# a face from behind) - so someone who walks in already back-turned, face never
# visible at all, can fail to match even though they are perfectly recognisable once
# their front has been seen. This second, "alt view" slot fixes that: it is learned
# opportunistically (see maybe_learn_alt_view, called only from a position-only
# continuity bridge in update_tracks - a track whose identity is ALREADY certain
# from an earlier face confirmation THIS visit, just not facing the camera THIS
# cycle) and checked alongside the primary view by match_authorized_appearance().
AUTHORIZED_ALT_VIEW_MIN_SIMILARITY = 0.15   # below this vs the primary view: likely a bad/partial crop, not a real second view - skip
AUTHORIZED_ALT_VIEW_MAX_SIMILARITY = 0.50   # at/above this vs the primary view: already matches fine as-is - nothing new to learn
AUTHORIZED_ALT_VIEW_PERSIST_SECONDS = 30.0  # throttle DB writes; this runs on a per-frame continuity path, not just confirmed events
_last_alt_persist = {}                      # {person_id: monotonic time of last DB write}


def maybe_learn_alt_view(person_id, appearance, db=None):
    """Opportunistically learn a SECOND clothing/body view (e.g. this person's BACK)
    for a registered person who already has a primary (front) profile - see the
    module comment above. Deliberately narrow: only a sample that looks neither like
    "the same view" (nothing new to learn) nor "a completely different thing"
    (probably a bad crop, not a real second view) is saved, and only once a primary
    profile already exists to compare against.
    """
    import numpy as np
    global _authorized_appearance_gallery
    if cross_cam_reid is None or appearance is None or not person_id:
        return
    now = time.monotonic()
    if now - _last_alt_persist.get(person_id, 0.0) < AUTHORIZED_ALT_VIEW_PERSIST_SECONDS:
        return
    own_db = db if db is not None else sqlite3.connect(DB_PATH, timeout=2)
    try:
        row = own_db.execute(
            "SELECT appearance_embedding FROM authorized_appearance WHERE person_id=?",
            (person_id,)).fetchone()
        if row is None or not row[0]:
            return  # no primary (front) profile yet to learn a second view alongside
        primary = _norm_vec(np.frombuffer(row[0], dtype=np.float32))
        sim = cross_cam_reid.cosine(primary, appearance)
        if not (AUTHORIZED_ALT_VIEW_MIN_SIMILARITY <= sim < AUTHORIZED_ALT_VIEW_MAX_SIMILARITY):
            return
        emb_bytes = np.asarray(appearance, dtype=np.float32).tobytes()
        own_db.execute("UPDATE authorized_appearance SET appearance_embedding_alt=? WHERE person_id=?",
                       (emb_bytes, person_id))
        if db is None:
            own_db.commit()
        _last_alt_persist[person_id] = now
        with AUTHORIZED_APPEARANCE_LOCK:
            _authorized_appearance_gallery = None  # reload on next match - picks up the alt view
    except sqlite3.Error as exc:
        print(f"[AuthorizedReID] Could not learn alt view for {person_id}: {exc}")
    finally:
        if db is None:
            own_db.close()


def _load_authorized_appearance_gallery(db):
    """{person_id: {"appearance": vec, "appearance_alt": vec_or_None}} for every
    registered person with a stored clothing/body profile. "appearance_alt" is a
    second, opportunistically-learned view (e.g. this person's back - see
    maybe_learn_alt_view), checked alongside the primary view by
    match_authorized_appearance(). name/status are deliberately NOT cached here -
    they are looked up live from `people` (via JOIN) each time this reloads, so a
    rename or a status change (Authorized <-> Blocked) only needs
    invalidate_authorized_appearance_gallery(), never a profile rebuild."""
    import numpy as np
    gallery = {}
    rows = db.execute(
        """SELECT aa.person_id, aa.appearance_embedding, aa.appearance_embedding_alt,
                  aa.upper_color, aa.lower_color,
                  (julianday('now') - julianday(aa.updated_at)) * 24.0, aa.upper_hexes, aa.lower_hexes
           FROM authorized_appearance aa JOIN people p ON p.person_id = aa.person_id""").fetchall()
    for person_id, blob, alt_blob, upper_color, lower_color, age_hours, u_hex, l_hex in rows:
        vec = _norm_vec(np.frombuffer(blob, dtype=np.float32)) if blob else None
        alt_vec = _norm_vec(np.frombuffer(alt_blob, dtype=np.float32)) if alt_blob else None
        if person_id and vec is not None:
            gallery[person_id] = {"appearance": vec, "appearance_alt": alt_vec,
                                   "upper_color": str(upper_color or ""), "lower_color": str(lower_color or ""),
                                   "age_hours": float(age_hours) if age_hours is not None else 1e9,
                                   "loaded_at": time.monotonic(), "outfits": [],
                                   "upper_hexes": _json_list(u_hex), "lower_hexes": _json_list(l_hex)}
    # Earlier outfits (see authorized_outfits) - matched exactly like the current one,
    # each with its own colours and age. Read through _gallery_variants().
    try:
        outfit_rows = db.execute(
            """SELECT o.id, o.person_id, o.appearance_embedding, o.appearance_embedding_alt,
                      o.upper_color, o.lower_color, (julianday('now') - julianday(o.last_seen_at)) * 24.0
               FROM authorized_outfits o JOIN people p ON p.person_id = o.person_id
               ORDER BY o.last_seen_at DESC""").fetchall()
    except sqlite3.Error:
        outfit_rows = []
    for oid, person_id, blob, alt_blob, upper_color, lower_color, age_hours in outfit_rows:
        vec = _norm_vec(np.frombuffer(blob, dtype=np.float32)) if blob else None
        if not person_id or vec is None:
            continue
        variant = {"appearance": vec,
                   "appearance_alt": _norm_vec(np.frombuffer(alt_blob, dtype=np.float32)) if alt_blob else None,
                   "upper_color": str(upper_color or ""), "lower_color": str(lower_color or ""),
                   "age_hours": float(age_hours) if age_hours is not None else 1e9,
                   "loaded_at": time.monotonic(), "outfit_id": oid}
        if person_id in gallery:
            gallery[person_id]["outfits"].append(variant)
        else:
            gallery[person_id] = dict(variant, outfits=[])  # no current outfit: newest saved one stands in
    try:
        band_rows = db.execute("SELECT person_id, split, near_front, near_back, far_front, far_back, "
                               "upper_set, lower_set FROM authorized_band_profiles").fetchall()
    except sqlite3.Error:
        band_rows = []
    for person_id, split, nf, nb, ff, fb, uset, lset in band_rows:
        entry = gallery.get(person_id)
        if entry is None or "outfit_id" in entry:
            continue   # bands belong to the CURRENT outfit only
        vec = lambda b: _norm_vec(np.frombuffer(b, dtype=np.float32)) if b else None
        entry["bands"] = {"split": float(split),
                          "near": [v for v in (vec(nf), vec(nb)) if v is not None],
                          "far": [v for v in (vec(ff), vec(fb)) if v is not None]}
        for key_, raw_ in (("upper_set", uset), ("lower_set", lset)):
            try:
                entry[key_] = [str(x) for x in json.loads(raw_ or "[]")]
            except (ValueError, TypeError):
                entry[key_] = []
    return gallery


def _body_distance_ratio(person_box, frame):
    """How close a body is to the camera: box height / frame height (cut off at the
    top or bottom of the frame = very close -> 1.0). None when unknown."""
    if person_box is None or frame is None:
        return None
    try:
        fh = float(frame.shape[0])
        if _box_is_partial(person_box, frame):
            return 1.0
        return max(0.0, float(person_box["y2"]) - float(person_box["y1"])) / max(1.0, fh)
    except Exception:
        return None


def _band_vectors(variant, box_ratio):
    """Near/far enrollment vectors of this outfit for a body at box_ratio: the band it
    is in (the other band only if that one is empty); every band vector when the
    distance is unknown."""
    bands = (variant or {}).get("bands")
    if not bands:
        return []
    if box_ratio is None:
        return list(bands["near"]) + list(bands["far"])
    first, other = ("near", "far") if box_ratio >= bands["split"] else ("far", "near")
    return list(bands[first]) or list(bands[other])


def _gallery_variants(entry):
    """Every saved outfit of one gallery entry: the current one first, then earlier ones."""
    if not entry or entry.get("appearance") is None:
        return []
    return [entry] + list(entry.get("outfits") or [])


def _variant_age_hours(variant, now=None):
    now = time.monotonic() if now is None else now
    return variant.get("age_hours", 1e9) + (now - variant.get("loaded_at", now)) / 3600.0


def _best_outfit_match(entry, appearance, max_age=None, box_ratio=None):
    """(similarity, outfit) of the person's saved outfit (front or back view) closest
    to `appearance`; outfits older than max_age hours are skipped. (-1.0, None) if none.
    box_ratio (see _body_distance_ratio) also compares the near or far enrollment
    vectors of that distance."""
    best_sim, best_v = -1.0, None
    if cross_cam_reid is None or appearance is None:
        return best_sim, best_v
    now = time.monotonic()
    for v in _gallery_variants(entry):
        if max_age is not None and _variant_age_hours(v, now) > max_age:
            continue
        sims = [cross_cam_reid.cosine(x, appearance)
                for x in [v.get("appearance"), v.get("appearance_alt")] + _band_vectors(v, box_ratio)
                if x is not None]
        if sims and max(sims) > best_sim:
            best_sim, best_v = max(sims), v
    return best_sim, best_v


def invalidate_authorized_appearance_gallery():
    """Call after a person is added/edited/deleted (same pattern as invalidate_gallery()
    for the face gallery) so a renamed person, a status flip, or a deletion is reflected
    the next time an authorized-appearance match is attempted, instead of waiting for
    an app restart."""
    global _authorized_appearance_gallery
    with AUTHORIZED_APPEARANCE_LOCK:
        _authorized_appearance_gallery = None


def update_authorized_appearance(person_id, appearance, db=None):
    """Blend one confirmed-by-face sighting's OSNet vector into person_id's stored
    appearance profile (running average, same blend_embeddings() used everywhere else
    in this file for appearance vectors). The in-memory gallery updates on every call
    so a match can use it immediately; the database write is throttled
    (AUTHORIZED_APPEARANCE_PERSIST_SECONDS) since this runs on every confirmed face
    event, not every frame.

    Pass an already-open `db` connection when the caller has one (as
    record_recognition_event does) - sharing it avoids a second connection racing the
    caller's own open, uncommitted transaction on the same SQLite file ("database is
    locked"). The caller commits in that case, same convention as record_global_sighting().
    With no `db`, a short-lived connection of its own is opened and committed here instead.
    """
    global _authorized_appearance_gallery
    if cross_cam_reid is None or appearance is None or not person_id:
        return
    import numpy as np
    with AUTHORIZED_APPEARANCE_LOCK:
        if _authorized_appearance_gallery is None:
            try:
                load_db = db if db is not None else sqlite3.connect(DB_PATH, timeout=2)
                try:
                    _authorized_appearance_gallery = _load_authorized_appearance_gallery(load_db)
                finally:
                    if db is None:
                        load_db.close()
            except sqlite3.Error:
                _authorized_appearance_gallery = {}
        entry = _authorized_appearance_gallery.get(person_id)
        blended = cross_cam_reid.blend_embeddings(entry["appearance"] if entry else None, appearance)
        _authorized_appearance_gallery[person_id] = {"appearance": blended}
        now = time.monotonic()
        should_persist = now - _last_authorized_persist.get(person_id, 0.0) >= AUTHORIZED_APPEARANCE_PERSIST_SECONDS
        if should_persist:
            _last_authorized_persist[person_id] = now
    if not should_persist:
        return
    emb_bytes = np.asarray(blended, dtype=np.float32).tobytes()
    sql = """INSERT INTO authorized_appearance(person_id, appearance_embedding, samples, updated_at)
             VALUES(?,?,1,CURRENT_TIMESTAMP)
             ON CONFLICT(person_id) DO UPDATE SET
               appearance_embedding=excluded.appearance_embedding,
               samples=samples+1, updated_at=CURRENT_TIMESTAMP"""
    try:
        if db is not None:
            db.execute(sql, (person_id, emb_bytes))
        else:
            with sqlite3.connect(DB_PATH, timeout=2) as own_db:
                own_db.execute(sql, (person_id, emb_bytes))
                own_db.commit()
    except sqlite3.Error as exc:
        print(f"[AuthorizedReID] Could not persist appearance profile for {person_id}: {exc}")


def match_authorized_appearance(appearance, threshold, box_ratio=None):
    """Best registered-person match for a faceless person's OSNet vector, or None.

    Only ever returns an identity that a real face confirmation already put into the
    authorized_appearance gallery (see update_authorized_appearance) - so an
    unregistered, never-face-confirmed visitor can NEVER be given a name this way,
    satisfying "only recognize people who have been previously registered." Returns
    the matched person's live name/status (read from `people` right now, not cached),
    their person_id, and the similarity that won.
    """
    global _authorized_appearance_gallery
    if cross_cam_reid is None or appearance is None:
        return None
    with AUTHORIZED_APPEARANCE_LOCK:
        if _authorized_appearance_gallery is None:
            try:
                with sqlite3.connect(DB_PATH, timeout=2) as load_db:
                    _authorized_appearance_gallery = _load_authorized_appearance_gallery(load_db)
            except sqlite3.Error:
                _authorized_appearance_gallery = {}
        best_id, best_sim, best_entry = None, 0.0, None
        for pid, entry in _authorized_appearance_gallery.items():
            # Every saved outfit (current + earlier ones), each with its front and its
            # second ("alt", e.g. BACK) view - see _best_outfit_match.
            sim, variant = _best_outfit_match(entry, appearance, box_ratio=box_ratio)
            if variant is not None and sim > best_sim:
                best_id, best_sim, best_entry = pid, sim, variant
    if best_id is None or best_sim < float(threshold):
        return None
    try:
        with sqlite3.connect(DB_PATH, timeout=2) as db:
            row = db.execute("SELECT name, status FROM people WHERE person_id=?", (best_id,)).fetchone()
    except sqlite3.Error:
        row = None
    if not row:
        return None  # person was deleted since the gallery last loaded; invalidate will catch up
    return {"person_id": best_id, "name": row[0], "status": row[1], "similarity": best_sim,
            "upper_color": (best_entry or {}).get("upper_color", ""),
            "lower_color": (best_entry or {}).get("lower_color", "")}


# Clothing/body appearance is only ever a reliable signal within ONE continuous visit
# - an outfit does not usually change in the middle of a day, but it very much changes
# from one day/visit to the next. update_authorized_appearance()/match_authorized_appearance()
# above have no concept of "day" or "visit" at all: every confirmed sighting, on any day,
# gets blended (EMA) into ONE long-lived profile per person forever. After enough days
# that stops being any single outfit's signature and becomes a blurry average of ALL of
# them - lower body-match accuracy over time is the EXPECTED result of that design, not
# something a threshold tweak can fix.
#
# This session-only layer fixes the common case: a SEPARATE, in-memory-only (never
# written to disk) appearance vector per person that RESETS instead of blending once
# that person has not been seen for AUTHORIZED_SESSION_GAP_SECONDS - a new visit starts
# a fresh, same-outfit-only signature from scratch. Faceless matching tries this first
# (see match_authorized_appearance_best below) - a same-outfit match is a much stronger,
# more accurate signal - and only falls back to the long-term cross-day gallery above
# when there is no recent session for that person yet (e.g. the app restarted a minute
# ago, before any face confirmation this visit).
AUTHORIZED_SESSION_GAP_SECONDS = 180.0  # no sighting for this long = treat the next one as a new visit
AUTHORIZED_SESSION_BLEND_ALPHA = 0.3     # faster than the cross-day blend (0.2) - only ever the SAME outfit
AUTHORIZED_SESSION_LOCK = __import__("threading").Lock()
_authorized_session_profiles = {}        # {person_id: {"appearance": vec, "samples": int, "last_seen": monotonic}}



def update_authorized_session_appearance(person_id, appearance):
    """Same-visit-only appearance signature for person_id - never persisted, and reset
    (not blended) across any gap longer than AUTHORIZED_SESSION_GAP_SECONDS. See the
    module comment above."""
    if cross_cam_reid is None or appearance is None or not person_id:
        return
    now = time.monotonic()
    with AUTHORIZED_SESSION_LOCK:
        entry = _authorized_session_profiles.get(person_id)
        if entry is None or now - entry["last_seen"] > AUTHORIZED_SESSION_GAP_SECONDS:
            _authorized_session_profiles[person_id] = {"appearance": appearance, "samples": 1, "last_seen": now}
        else:
            entry["appearance"] = cross_cam_reid.blend_embeddings(entry["appearance"], appearance,
                                                                   alpha=AUTHORIZED_SESSION_BLEND_ALPHA)
            entry["samples"] += 1
            entry["last_seen"] = now


def touch_authorized_session(person_id, appearance=None):
    """Keep person_id's current visit open while their track is being followed by
    a genuine appearance match (no new face needed) - otherwise a long walk in the
    tracking area expired the visit and a brief track break turned them Unknown.
    With `appearance`, also OPENS a visit when none exists (someone confirmed by
    the strict direct-entry check), so a later track break re-matches quickly."""
    if not person_id:
        return
    with AUTHORIZED_SESSION_LOCK:
        entry = _authorized_session_profiles.get(person_id)
        if entry is not None:
            entry["last_seen"] = time.monotonic()
        elif appearance is not None:
            _authorized_session_profiles[person_id] = {"appearance": appearance, "samples": 1,
                                                       "last_seen": time.monotonic()}


def match_authorized_session_appearance(appearance, threshold):
    """Best match against the CURRENT-VISIT-ONLY profiles above, or None. See the
    module comment above for why this is tried before the long-term gallery."""
    if cross_cam_reid is None or appearance is None:
        return None
    now = time.monotonic()
    with AUTHORIZED_SESSION_LOCK:
        for pid in [pid for pid, e in _authorized_session_profiles.items()
                    if now - e["last_seen"] > AUTHORIZED_SESSION_GAP_SECONDS]:
            del _authorized_session_profiles[pid]  # visit ended; do not let it match (or leak) forever
        best_id, best_sim = None, 0.0
        for pid, entry in _authorized_session_profiles.items():
            sim = cross_cam_reid.cosine(entry["appearance"], appearance)
            if sim > best_sim:
                best_id, best_sim = pid, sim
    if best_id is None or best_sim < float(threshold):
        return None
    try:
        with sqlite3.connect(DB_PATH, timeout=2) as db:
            row = db.execute("SELECT name, status FROM people WHERE person_id=?", (best_id,)).fetchone()
    except sqlite3.Error:
        row = None
    if not row:
        return None
    return {"person_id": best_id, "name": row[0], "status": row[1], "similarity": best_sim}


def match_authorized_appearance_best(appearance, threshold, box_ratio=None):
    """The right entry point for matching a faceless sighting to a registered identity:
    tries today's/this-visit's own signature first (match_authorized_session_appearance -
    same outfit, most accurate), then falls back to the long-term cross-day gallery
    (match_authorized_appearance) only when there is no recent session yet."""
    return (match_authorized_session_appearance(appearance, threshold)
            or match_authorized_appearance(appearance, threshold, box_ratio=box_ratio))


def _query_person_colors(person_id, db=None):
    """Top/bottom clothing colour saved alongside person_id's long-term profile (see
    upper_color/lower_color on authorized_appearance), or ('', '') when there is none
    yet - e.g. the match came from the session-only layer before any face confirmation
    this visit had a chance to save one."""
    try:
        if db is not None:
            row = db.execute(
                "SELECT upper_color, lower_color FROM authorized_appearance WHERE person_id=?",
                (person_id,)).fetchone()
        else:
            with sqlite3.connect(DB_PATH, timeout=1) as own_db:
                row = own_db.execute(
                    "SELECT upper_color, lower_color FROM authorized_appearance WHERE person_id=?",
                    (person_id,)).fetchone()
    except sqlite3.Error:
        row = None
    if not row:
        return "", ""
    return str(row[0] or ""), str(row[1] or "")


def _colors_conflict(current_upper, current_lower, stored_upper, stored_lower):
    """True only when BOTH sides have a genuinely NAMED colour for the SAME body part
    and they disagree. An empty/unknown reading on either side - no appearance.py, a
    night/IR frame, that part not in view this cycle, or no colour saved yet - is never
    treated as a conflict; only an actual named-colour disagreement (e.g. saved 'blue',
    current 'red') is."""
    # Only a CLEAR difference counts. Exact-name comparison used to call "blue" vs
    # "light blue" or "black" vs "dark grey" - the same garment in other light - a
    # conflict and rejected the right person.
    def differ(a, b):
        sim = _colour_part_similarity(a, b)
        return sim is not None and sim < TOP_COLOUR_VETO
    return differ(current_upper, stored_upper) or differ(current_lower, stored_lower)


def _load_one_body_shape_vector(person_id, db=None):
    """One registered person's stored body-shape vector (Hybrid Re-ID Branch B),
    or None. A single-row lookup, not a full in-memory gallery - this is only
    ever called once a specific candidate has already been proposed by the
    OSNet appearance match, so there is nothing to gain from caching every
    registered person's vector for this path."""
    import numpy as np
    try:
        if db is not None:
            row = db.execute("SELECT shape_vector FROM body_shape_features WHERE person_id=?", (person_id,)).fetchone()
        else:
            with sqlite3.connect(DB_PATH, timeout=1) as own_db:
                row = own_db.execute("SELECT shape_vector FROM body_shape_features WHERE person_id=?", (person_id,)).fetchone()
    except sqlite3.Error:
        row = None
    if not row or not row[0]:
        return None
    return np.frombuffer(row[0], dtype=np.float32)


def _load_one_pose_vector(person_id, db=None):
    """One registered person's stored pose vector (Hybrid Re-ID Branch C), or
    None. Same convention as _load_one_body_shape_vector()."""
    import numpy as np
    try:
        if db is not None:
            row = db.execute("SELECT pose_vector FROM pose_features WHERE person_id=?", (person_id,)).fetchone()
        else:
            with sqlite3.connect(DB_PATH, timeout=1) as own_db:
                row = own_db.execute("SELECT pose_vector FROM pose_features WHERE person_id=?", (person_id,)).fetchone()
    except sqlite3.Error:
        row = None
    if not row or not row[0]:
        return None
    return np.frombuffer(row[0], dtype=np.float32)


def _authorized_fusion_confirm(matched, appearance_sim, frame, person_box, camera_id, current_settings, db=None):
    """Hybrid Re-ID Phase 5: once an authorized candidate has already been
    proposed by the OSNet appearance match (`matched`), optionally strengthen
    or reject that SAME candidate using their own stored body-shape and/or
    pose profile - this can only confirm/reject a candidate already proposed,
    it never picks a different person. Exactly the same idiom as the
    clothing-colour check right above this call in
    match_authorized_appearance_verified().

    Returns `matched` (with "similarity" replaced by the fused score) when the
    combined evidence still clears the threshold, or None to reject - treated
    as "no match" by every caller, same as a colour conflict.

    Off by default and fully backward compatible: with body_shape_reid and
    pose_reid both OFF (the default), or feature_fusion.py / the extractors
    unavailable, or no mask/pose readable this cycle, this changes nothing -
    the appearance-only similarity passes straight through unchanged, exactly
    as it did before Phase 5.
    """
    if feature_fusion is None or matched is None or current_settings is None:
        return matched
    person_id = matched["person_id"]
    shape_entry = None
    pose_entry = None
    if (body_shape_extractor is not None and person_box is not None
            and current_settings.get("body_shape_reid", "0") == "1"
            and not _box_is_partial(person_box, frame)):
        try:
            live_vec, live_quality = body_shape_extractor.extract_shape_vector(person_box)
            if live_vec is not None:
                stored_vec = _load_one_body_shape_vector(person_id, db=db)
                if stored_vec is not None:
                    shape_entry = (float(body_shape_extractor.similarity(stored_vec, live_vec)), live_quality)
        except Exception:
            pass
    if (pose_estimator is not None and pose_feature_extractor is not None
            and frame is not None and person_box is not None
            and current_settings.get("pose_reid", "0") == "1"):
        try:
            pose = pose_estimator.estimate_pose_from_box(frame, person_box)
            if pose is not None:
                live_vec, live_quality = pose_feature_extractor.extract_pose_vector(pose["keypoints"], pose["box_h"])
                if live_vec is not None:
                    stored_vec = _load_one_pose_vector(person_id, db=db)
                    if stored_vec is not None:
                        pose_entry = (float(pose_feature_extractor.similarity(stored_vec, live_vec)), live_quality)
        except Exception:
            pass
    # VETO ONLY. Clothing has already cleared the threshold to get here. Shape and
    # pose are noisy (walking, arms, partly visible bodies), so averaging them in
    # used to drag the RIGHT person's score under the threshold - a fully visible
    # authorized person came up Unknown. They may now only REJECT a match, and only
    # when good-quality readings clearly say "different body".
    body_entries = {name: e for name, e in (("body_shape", shape_entry), ("pose", pose_entry))
                    if e is not None and e[1] >= BODY_VETO_MIN_QUALITY}
    if not body_entries:
        return matched
    weights = feature_fusion.weights_from_settings(lambda key, default: current_settings.get(key, default))
    weights = dict(weights, appearance=0.0)
    body_score, _ = feature_fusion.compute_fused_score(
        body_shape=body_entries.get("body_shape"), pose=body_entries.get("pose"), weights=weights)
    threshold = authorized_body_reid_threshold(current_settings.get("authorized_body_reid_threshold"))
    if (body_score is not None and body_score < BODY_VETO_LEVEL
            and float(appearance_sim) < threshold + BODY_VETO_CLOTHING_OVERRIDE):
        return None  # clothing only just passed AND the body clearly differs
    return matched


BODY_VETO_LEVEL = 0.20             # shape/pose agreement below this = clearly a different body
BODY_VETO_MIN_QUALITY = 0.5        # ignore low-quality (far, partial, low-confidence) readings
BODY_VETO_CLOTHING_OVERRIDE = 0.10 # clothing this far above the threshold is never vetoed


# ---- Naming a FACELESS body as a registered person (tracking area) ----------
# Three extra safeguards, because clothing alone is weak evidence and a wrong
# "Authorized" label on a stranger is the worst possible mistake here:
#  1) VISIT-ONLY (setting body_reid_session_only, default ON): only people whose
#     FACE was confirmed during the current visit (see the session layer above)
#     can be matched. The long-term profile is from another day/outfit - a
#     stranger dressed similarly on a day that person isn't even here used to
#     get their name.
#  2) UNKNOWN-VISITOR CHECK: if this body looks at least as much like a known
#     Unknown visitor (U-code - their face was seen and NOT recognised) as like
#     the registered person, it is that stranger, not the registered person.
#  3) MULTI-FRAME VOTE: the same identity must win AUTH_BODY_CONFIRM_HITS
#     separate times (see _vote_authorized) before the box turns Authorized.
UNKNOWN_NEGATIVE_MARGIN = 0.03
AUTH_BODY_CONFIRM_HITS = 3
AUTH_BODY_CONFIRM_WINDOW = 12.0  # seconds a new faceless track keeps collecting votes


_ucode_lookalike_cache = {}   # {(code, person_id): bool} - U-code's face resembles that registered person
UCODE_SELF_FACE_SLACK = 0.15  # a U-code face this close to the person's own threshold is likely them, misread once


def _ucode_is_probably(person_id, g):
    """True when Unknown visitor `g`'s FACE looks like registered person_id - i.e.
    that U-code is most likely this same person, recognised as Unknown once (far,
    blurred, side-on). Such a U-code is NOT evidence of a stranger."""
    key = (g.get("code"), person_id)
    if key in _ucode_lookalike_cache:
        return _ucode_lookalike_cache[key]
    result = False
    try:
        if recognize_best_match is not None and g.get("vec") is not None:
            best = recognize_best_match(g["vec"])
            if best and best.get("person_id") == person_id:
                thr = 0.42
                try:
                    with sqlite3.connect(DB_PATH, timeout=1) as db:
                        row = db.execute("SELECT setting_value FROM app_settings WHERE setting_key='recognition_threshold'").fetchone()
                        thr = float(row[0]) if row else thr
                except Exception:
                    pass
                result = float(best.get("similarity", 0.0)) >= thr - UCODE_SELF_FACE_SLACK
    except Exception:
        result = False
    _ucode_lookalike_cache[key] = result
    return result


def _best_unknown_visitor_similarity(appearance, person_id=None):
    """Highest OSNet similarity between `appearance` and any Unknown visitor
    (U-code) - a confirmed NON-registered person. U-codes whose face resembles
    person_id are skipped: they are that person, not a stranger."""
    global _unknown_gallery
    if cross_cam_reid is None or appearance is None:
        return 0.0
    try:
        with ACCESS_HISTORY_LOCK:
            if _unknown_gallery is None:
                with sqlite3.connect(DB_PATH, timeout=2) as load_db:
                    _unknown_gallery = _load_unknown_gallery(load_db)
            gallery = list(_unknown_gallery or [])
        best = 0.0
        for g in gallery:
            if g.get("appearance") is None:
                continue
            if person_id and _ucode_is_probably(person_id, g):
                continue
            best = max(best, cross_cam_reid.cosine(g["appearance"], appearance))
        return best
    except Exception:
        return 0.0


# DIRECT ENTRY with the face covered: no face this visit, so there is no visit
# profile to match. Fall back to the person's SAVED profile, but only under
# stricter rules than the visit profile (setting body_reid_direct_entry, ON):
DIRECT_ENTRY_EXTRA_THRESHOLD = 0.05  # clothing must clear the threshold by this much more
DIRECT_ENTRY_MARGIN = 0.05           # ...and beat the next most similar registered person by this
DIRECT_ENTRY_VOTES = 5               # ...and win this many separate times
DIRECT_ENTRY_AGE_CHOICES = ("12", "24", "48", "168")
DIRECT_ENTRY_AGE_DEFAULT = 24.0      # saved profile must be this fresh (hours) - outfits change daily


def _direct_entry_max_age(settings):
    text = str((settings or {}).get("body_profile_max_age_hours", ""))
    return float(text) if text in DIRECT_ENTRY_AGE_CHOICES else DIRECT_ENTRY_AGE_DEFAULT


def match_authorized_direct_entry(appearance, threshold, settings):
    """Strict saved-profile match for a faceless body nobody has confirmed this visit."""
    global _authorized_appearance_gallery
    if cross_cam_reid is None or appearance is None:
        return None
    max_age = _direct_entry_max_age(settings)
    with AUTHORIZED_APPEARANCE_LOCK:
        if _authorized_appearance_gallery is None:
            try:
                with sqlite3.connect(DB_PATH, timeout=2) as load_db:
                    _authorized_appearance_gallery = _load_authorized_appearance_gallery(load_db)
            except sqlite3.Error:
                _authorized_appearance_gallery = {}
        scored = []
        for pid, entry in _authorized_appearance_gallery.items():
            sim, variant = _best_outfit_match(entry, appearance, max_age=max_age)  # recent outfits only
            if variant is None:
                continue
            scored.append((sim, pid, variant, _variant_age_hours(variant)))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)
    best_sim, best_id, best_entry, best_age = scored[0]
    if best_sim < float(threshold) + DIRECT_ENTRY_EXTRA_THRESHOLD:
        return None
    if len(scored) > 1 and best_sim - scored[1][0] < DIRECT_ENTRY_MARGIN:
        return None  # could just as well be another registered person
    if best_age > max_age:
        return None  # saved outfit is too old to vouch for today's clothes
    try:
        with sqlite3.connect(DB_PATH, timeout=2) as db:
            row = db.execute("SELECT name, status FROM people WHERE person_id=?", (best_id,)).fetchone()
    except sqlite3.Error:
        row = None
    if not row:
        return None
    return {"person_id": best_id, "name": row[0], "status": row[1], "similarity": best_sim,
            "upper_color": best_entry.get("upper_color", ""), "lower_color": best_entry.get("lower_color", ""),
            "direct_entry": True}


# ---- Feature-based identification (face NOT visible) ------------------------
# In the tracking area, with no face, the FEATURES decide - all four together,
# with the admin weights (Settings -> Tracking -> Feature Weights):
#   clothing (OSNet), colour (top/bottom), body shape, pose.
# A feature that can't be read this frame is skipped (its weight goes to the
# others), never scored as 0. Colour gives partial credit for near shades -
# it used to be a hard pass/fail, and "dark grey" saved vs "black" read under
# a shadow rejected the right person every time.
_COLOUR_GROUPS = (
    ("black", "dark grey", "grey", "light grey", "white"),   # achromatic, ordered by lightness
    ("navy", "blue", "light blue"),                           # one blue shirt: navy in shade, blue in light
    ("dark green", "green", "olive"),
    ("maroon", "red", "pink"),
    ("purple", "light purple"),
)
_COLOUR_FAMILIES = {
    "navy": "blue", "blue": "blue", "light blue": "blue", "teal": "blue",
    "green": "green", "dark green": "green", "olive": "green",
    "red": "red", "maroon": "red", "pink": "red", "purple": "red", "light purple": "red",
    "orange": "warm", "yellow": "warm", "brown": "warm", "beige": "warm",
}
# Colours a CCTV camera routinely mixes up for the SAME garment (light, shade, white
# balance, distance): partial credit instead of "different colour". Without these a
# light-blue shirt read as "white" in sunlight - or brown trousers as "maroon" - scored
# 0 and the shirt veto rejected the right person.
_COLOUR_NEAR = {
    frozenset(("light blue", "white")): 0.5, frozenset(("light blue", "light grey")): 0.5,
    frozenset(("light blue", "grey")): 0.3, frozenset(("blue", "grey")): 0.3,
    frozenset(("navy", "black")): 0.6, frozenset(("navy", "dark grey")): 0.5,
    frozenset(("blue", "teal")): 0.5, frozenset(("green", "teal")): 0.5,
    frozenset(("light blue", "teal")): 0.5,   # light-blue shirt in shade reads teal
    frozenset(("navy", "purple")): 0.4, frozenset(("blue", "purple")): 0.4,
    frozenset(("light purple", "navy")): 0.5, frozenset(("light purple", "blue")): 0.4,   # muted purple in shade reads navy
    frozenset(("light purple", "grey")): 0.4, frozenset(("light purple", "light blue")): 0.4,
    frozenset(("light purple", "pink")): 0.4,
    frozenset(("beige", "white")): 0.4, frozenset(("beige", "light grey")): 0.4,
    frozenset(("beige", "brown")): 0.5, frozenset(("beige", "yellow")): 0.4, frozenset(("beige", "olive")): 0.3,
    frozenset(("brown", "maroon")): 0.5, frozenset(("brown", "olive")): 0.4, frozenset(("brown", "orange")): 0.5,
    frozenset(("brown", "dark grey")): 0.3, frozenset(("brown", "black")): 0.3,
    frozenset(("orange", "red")): 0.5, frozenset(("orange", "yellow")): 0.5,
    frozenset(("maroon", "purple")): 0.5, frozenset(("pink", "purple")): 0.4, frozenset(("pink", "beige")): 0.3,
    frozenset(("olive", "dark grey")): 0.3, frozenset(("dark green", "black")): 0.4,
    frozenset(("white", "light grey")): 0.6,
}
FEATURE_CLOTHING_FLOOR = 0.10   # clothing must reach (threshold - this) - shape/pose alone never name anyone


def _box_is_partial(box, frame):
    """True when a person box is cut off by the top or bottom of the frame (very
    close to the camera, or half out of view). Body SHAPE is measured at fixed
    heights of a head-to-feet box, so on a cut-off box it lands on the wrong body
    parts (neck instead of shoulders...) and must not be used at all."""
    if box is None or frame is None:
        return False
    h = frame.shape[0]
    return float(box.get("y1", 0)) <= 3 or float(box.get("y2", h)) >= h - 3
NO_COLOUR_EXTRA_THRESHOLD = 0.05  # colours unreadable this frame: OSNet must be this much surer
CANDIDATE_STATUS = "Candidate"      # faceless match: "probably <name>" - shown/logged, never trusted as a registered identity
BODY_ONLY_MIN_SCORE = 0.80          # faceless (clothes/colour/shape) match: never below this, whatever the setting
BODY_ONLY_BLOCKED_MIN_SCORE = 0.88  # ...and for a BLOCKED person (raises alarms) even stricter
FEATURE_MARGIN = 0.05           # winner must beat the next registered person's score by this
TOP_COLOUR_VETO = 0.3           # top colour similarity below this = a different shirt: never named


def _colour_part_similarity(a, b):
    """1.0 same colour, 0.6 neighbouring shade, 0.25 same family, 0.0 different;
    None when either side is unknown/unread."""
    a, b = str(a or "").strip().lower(), str(b or "").strip().lower()
    if not a or not b or a == "unknown" or b == "unknown":
        return None
    if a == b:
        return 1.0
    for group in _COLOUR_GROUPS:
        if a in group and b in group:
            # One dark-grey shirt reads "black" in shade and "grey" in light (2 steps
            # apart on the grey scale). Coloured shades two steps apart (navy vs light
            # blue) are genuinely different shirts.
            steps = abs(group.index(a) - group.index(b))
            if steps == 1:
                return 0.6
            return 0.3 if (steps == 2 and group is _COLOUR_GROUPS[0]) else 0.0
    near = _COLOUR_NEAR.get(frozenset((a, b)))
    if near is not None:
        return near
    # Very dark colours read as black/navy/dark grey interchangeably in shadow.
    dark = {"black", "dark grey", "navy", "dark green", "maroon"}
    if a in dark and b in dark:
        return 0.5
    fa, fb = _COLOUR_FAMILIES.get(a), _COLOUR_FAMILIES.get(b)
    return 0.25 if fa and fa == fb else 0.0


def _json_list(text):
    try:
        v = json.loads(text or "[]")
        return [str(x) for x in v] if isinstance(v, list) else []
    except (ValueError, TypeError):
        return []


def _hex_lch(hx):
    """'#rrggbb' -> (L, C, hue degrees) in CIE Lab (D65), or None."""
    try:
        rgb = [int(str(hx)[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    except (ValueError, TypeError, IndexError):
        return None
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883
    f = lambda t: t ** (1.0 / 3.0) if t > 0.008856 else 7.787 * t + 16.0 / 116.0
    fx, fy, fz = f(x), f(y), f(z)
    L, a, b = 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)
    return L, math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360.0


# Colour NAMES are coarse buckets: a light-blue shirt in shade and a green T-shirt both
# read "teal". Measured on the live camera: the same light-blue shirt (sun and shade)
# stays within hue 240-266, the green one sat at 191-193. So colours are compared by HUE
# when both are clearly coloured, and by lightness when both are grey/black/white.
HUE_SAME_DEG = 25.0        # hue this close = same garment in other light
HUE_DIFF_DEG = 55.0        # this far apart = a different colour
CHROMA_COLOURED = 10.0     # chroma at/above this = a real colour, below = grey/black/white
CHROMA_PALE = 16.0         # a coloured garment this pale can look grey in shade


def _hex_colour_sim(h1, h2):
    """0..1 similarity of two measured colours, or None when either is unreadable."""
    a, b = _hex_lch(h1), _hex_lch(h2)
    if a is None or b is None:
        return None
    (L1, C1, H1), (L2, C2, H2) = a, b
    if C1 >= CHROMA_COLOURED and C2 >= CHROMA_COLOURED:
        d = abs(H1 - H2) % 360.0
        d = min(d, 360.0 - d)
        return max(0.0, min(1.0, (HUE_DIFF_DEG - d) / (HUE_DIFF_DEG - HUE_SAME_DEG)))
    if C1 < CHROMA_COLOURED and C2 < CHROMA_COLOURED:
        dl = abs(L1 - L2)
        return max(0.0, min(1.0, (45.0 - dl) / 30.0))
    coloured = C1 if C1 >= CHROMA_COLOURED else C2
    return 0.4 if coloured < CHROMA_PALE else 0.15


def _hex_sim_any(live_hex, stored_hexes):
    stored = [h for h in stored_hexes or () if h and _hex_lch(h) is not None]
    coloured = [h for h in stored if _hex_lch(h)[1] >= CHROMA_COLOURED]
    if stored and len(coloured) >= 0.6 * len(stored):
        # A coloured garment: its few near-grey readings are the same shirt in deep shade.
        # Kept, they would let any dark-grey / black top match it fully.
        stored = coloured
    sims = [x for x in (_hex_colour_sim(live_hex, h) for h in stored) if x is not None]
    return max(sims) if sims else None


def _hex_list(samples, part, limit=12):
    """Exact colour values of one garment across samples, evenly thinned to `limit`."""
    hexes = [((s_ or {}).get(part) or {}).get("hex") for s_ in samples or ()]
    hexes = [h for h in hexes if h]
    if len(hexes) > limit:
        step = len(hexes) / float(limit)
        hexes = [hexes[int(i * step)] for i in range(limit)]
    return hexes


COLOUR_SET_MIN_SHARE = 0.10   # a colour name read on at least this share of enrollment frames
COLOUR_SET_MAX = 4


def _colour_set(samples, part):
    """Colour names given to one garment across many samples, most frequent first."""
    counts = {}
    for s_ in samples or ():
        name = ((s_ or {}).get(part) or {}).get("name")
        if name and name != "unknown":
            counts[name] = counts.get(name, 0) + 1
    total = sum(counts.values())
    if not total:
        return []
    names = sorted(counts, key=counts.get, reverse=True)
    return [n for n in names if counts[n] / total >= COLOUR_SET_MIN_SHARE][:COLOUR_SET_MAX]


def _part_sim_any(live, stored_names):
    """Best similarity of a live colour to ANY of the names stored for that garment."""
    sims = [x for x in (_colour_part_similarity(live, n) for n in stored_names if n) if x is not None]
    return max(sims) if sims else None


def _colour_similarity(live_upper, live_lower, stored_upper, stored_lower):
    parts = [s for s in (_colour_part_similarity(live_upper, stored_upper),
                         _colour_part_similarity(live_lower, stored_lower)) if s is not None]
    return (sum(parts) / len(parts)) if parts else None


_feature_diag_last = {}

# Camera-to-camera TIME check for a faceless body (see global_id_manager.handoff_context):
# a registered person last seen (by face) on ANOTHER camera a plausible walk ago is expected
# here, so the match needs a little less; one seen there only a moment ago cannot be here too,
# so this body is more likely someone else dressed alike - it is not named at all.
# FACELESS -> AUTHORIZED: a clothes-only match is shown as "Authorized <name>" (instead of Candidate) only
# when EVERY one of these holds - otherwise it stays Candidate. Never for a Blocked person.
FACELESS_PROMOTE_MIN_SCORE = 0.90   # fused clothing+colour(+shape+pose) score
FACELESS_PROMOTE_MARGIN = 0.10      # ...and this far ahead of the next registered person
CROSS_CAM_HANDOFF_BONUS = 0.05
CROSS_CAM_MIN_TRANSIT_DEFAULT = 3.0     # s: faster than this between two cameras = not the same person
CROSS_CAM_MAX_TRANSIT_DEFAULT = 180.0   # s: longer than this = no longer "just came from there"


def _cross_cam_time_params(settings):
    """(min_transit, max_transit) in seconds, or None when the time check is switched off."""
    if str((settings or {}).get("cross_cam_time_check", "1")) != "1":
        return None
    def num(key, default, lo, hi):
        try:
            return max(lo, min(hi, float((settings or {}).get(key, default))))
        except (TypeError, ValueError):
            return default
    mn = num("cross_cam_min_transit", CROSS_CAM_MIN_TRANSIT_DEFAULT, 0.0, 60.0)
    mx = max(mn + 1.0, num("cross_cam_max_transit", CROSS_CAM_MAX_TRANSIT_DEFAULT, 10.0, 1800.0))
    return mn, mx


def _faceless_authorized_ok(settings, registered_status, best, results, time_check_on):
    """True when a faceless match may be shown as AUTHORIZED. All of: the setting is ON; the person is
    registered as Authorized (Blocked never); score >= FACELESS_PROMOTE_MIN_SCORE and clear of the next
    person by FACELESS_PROMOTE_MARGIN; the colours of the garments were read and agree; and a FACE vouched
    for this person recently - on this camera, or on another one a plausible walk ago (needs the
    walking-time check ON)."""
    if str((settings or {}).get("faceless_authorized", "1")) != "1" or not time_check_on:
        return False
    if str(registered_status or "").strip().lower() != "authorized":
        return False
    if best["fused"] < FACELESS_PROMOTE_MIN_SCORE or best.get("colour") is None:
        return False
    if len(results) > 1 and best["fused"] - results[1]["fused"] < FACELESS_PROMOTE_MARGIN:
        return False
    return (best.get("ctx") or {}).get("state") in ("here", "hand_off")


def _apply_time_context(need, ctx):
    """(need, veto_reason, note) for a match whose person has this hand-off context."""
    state = (ctx or {}).get("state")
    if state == "elsewhere_now":
        return need, f"was seen on camera {ctx['from_camera_id']} only {ctx['gap']:.0f}s ago - can't be here too", ""
    if state == "hand_off":
        return (need - CROSS_CAM_HANDOFF_BONUS, "",
                f"seen on camera {ctx['from_camera_id']} {ctx['gap']:.0f}s ago")
    return need, "", ""


def identify_by_features(appearance, threshold, frame, person_box, settings, camera_id=None):
    """Best registered person for a FACELESS body, scored on clothing + colour +
    body shape + pose with the admin weights. Returns a match dict (similarity =
    fused score; direct_entry=True when that person was not seen by face this
    visit) or None. Candidates: people confirmed by face this visit, plus - when
    "Recognize Direct Entry" is ON - anyone whose saved profile is recent enough."""
    global _authorized_appearance_gallery
    if cross_cam_reid is None or appearance is None or feature_fusion is None:
        return None
    if person_box is not None and (person_box.get("face_unknown") or person_box.get("face_pid")):
        return None  # FACE FIRST: this body's own face is visible - the face decides, not features
    settings = settings or {}
    weights = feature_fusion.weights_from_settings(lambda k, d: settings.get(k, d))
    direct_on = settings.get("body_reid_direct_entry", "1") == "1"
    session_only = settings.get("body_reid_session_only", "1") == "1"
    max_age = _direct_entry_max_age(settings)
    with AUTHORIZED_APPEARANCE_LOCK:
        if _authorized_appearance_gallery is None:
            try:
                with sqlite3.connect(DB_PATH, timeout=2) as load_db:
                    _authorized_appearance_gallery = _load_authorized_appearance_gallery(load_db)
            except sqlite3.Error:
                _authorized_appearance_gallery = {}
        gallery = dict(_authorized_appearance_gallery)
    now = time.monotonic()
    with AUTHORIZED_SESSION_LOCK:
        sessions = {pid: e["appearance"] for pid, e in _authorized_session_profiles.items()
                    if now - e["last_seen"] <= AUTHORIZED_SESSION_GAP_SECONDS}
        fresh = {pid for pid, e in _authorized_session_profiles.items()
                 if now - e["last_seen"] <= FRESH_VISIT_SECONDS}
    # Live features of this body - read ONCE, compared with every candidate.
    box_ratio = _body_distance_ratio(person_box, frame)   # near / far: picks the enrollment band
    live_upper = live_lower = live_upper_hex = live_lower_hex = None
    if weights.get("colour", 0) > 0 and sample_clothes_person is not None and frame is not None and person_box is not None:
        try:
            sample = sample_clothes_person(frame, person_box)
            live_upper = (sample.get("upper") or {}).get("name")
            live_lower = (sample.get("lower") or {}).get("name")
            if not sample.get("night"):
                live_upper_hex = (sample.get("upper") or {}).get("hex")
                live_lower_hex = (sample.get("lower") or {}).get("hex")
        except Exception:
            pass
    live_shape = (None, 0.0)
    if (weights.get("body_shape", 0) > 0 and body_shape_extractor is not None and person_box is not None
            and not _box_is_partial(person_box, frame)):
        try:
            live_shape = body_shape_extractor.extract_shape_vector(person_box)
        except Exception:
            pass
    live_pose = (None, 0.0)
    if (weights.get("pose", 0) > 0 and pose_estimator is not None and pose_feature_extractor is not None
            and frame is not None and person_box is not None):
        try:
            pose = pose_estimator.estimate_pose_from_box(frame, person_box)
            if pose is not None:
                live_pose = pose_feature_extractor.extract_pose_vector(pose["keypoints"], pose["box_h"])
        except Exception:
            pass

    results = []
    for pid in set(gallery) | set(sessions):
        entry = gallery.get(pid, {})
        in_visit = pid in sessions
        # Every saved outfit (current + earlier ones the person wore recently) is a
        # candidate; outside a visit only outfits recent enough to vouch for today.
        variants = _gallery_variants(entry)
        if not in_visit:
            if not variants or not (direct_on or not session_only):
                continue
            if session_only:
                variants = [v for v in variants if _variant_age_hours(v, now) <= max_age]
                if not variants:
                    continue  # every saved outfit is too old to vouch for today's clothes
        session_sim = cross_cam_reid.cosine(sessions[pid], appearance) if in_visit else None
        shape_e = pose_e = None
        if live_shape[0] is not None:
            stored = _load_one_body_shape_vector(pid)
            if stored is not None:
                shape_e = (body_shape_extractor.similarity(stored, live_shape[0]), live_shape[1])
        if live_pose[0] is not None:
            stored = _load_one_pose_vector(pid)
            if stored is not None:
                pose_e = (pose_feature_extractor.similarity(stored, live_pose[0]), live_pose[1])
        best_r = None
        for v in (variants or [{}]):
            sims = [session_sim] if session_sim is not None else []
            for key in ("appearance", "appearance_alt"):
                if v.get(key) is not None:
                    sims.append(cross_cam_reid.cosine(v[key], appearance))
            for bv in _band_vectors(v, box_ratio):
                sims.append(cross_cam_reid.cosine(bv, appearance))
            if not sims:
                continue
            app_sim = max(0.0, max(sims))
            # The saved colour plus every name the camera gave that garment during the walk.
            # Measured hue first (when this outfit has measured colours), colour names otherwise.
            top = _hex_sim_any(live_upper_hex, v.get("upper_hexes")) if v.get("upper_hexes") else None
            if top is None:
                top = _part_sim_any(live_upper, [v.get("upper_color")] + list(v.get("upper_set") or ()))
            bottom = _hex_sim_any(live_lower_hex, v.get("lower_hexes")) if v.get("lower_hexes") else None
            if bottom is None:
                bottom = _part_sim_any(live_lower, [v.get("lower_color")] + list(v.get("lower_set") or ()))
            parts_ = [x for x in (top, bottom) if x is not None]
            colour = sum(parts_) / len(parts_) if parts_ else None
            if (top is not None and top < TOP_COLOUR_VETO) or (bottom is not None and bottom < TOP_COLOUR_VETO):
                # The shirt is clearly a different colour from THIS outfit (light blue vs
                # navy, white vs navy). OSNet sees "blue shirt + dark trousers" as nearly
                # the same - a different man in a light-blue shirt scored 0.76 on clothing.
                continue
            colour_e = (colour, 1.0) if colour is not None else None
            fused_all, _ = feature_fusion.compute_fused_score(
                appearance=(app_sim, 1.0), colour=colour_e, body_shape=shape_e, pose=pose_e, weights=weights)
            fused_cc, _ = feature_fusion.compute_fused_score(
                appearance=(app_sim, 1.0), colour=colour_e, weights=weights)
            if fused_all is None and fused_cc is None:
                continue
            # Shape/pose may RAISE the score but never lower a good clothing+colour match:
            # live they often read 0.00 for the right person (body cut off, close to the
            # camera, mid-stride), which is a bad reading - not evidence of someone else.
            fused = max(x for x in (fused_all, fused_cc) if x is not None)
            # ...but they may still VETO, when both are good-quality readings that clearly
            # say "different body" and clothing on its own is only borderline.
            if (shape_e is not None and pose_e is not None
                    and shape_e[1] >= BODY_VETO_MIN_QUALITY and pose_e[1] >= BODY_VETO_MIN_QUALITY
                    and shape_e[0] < BODY_VETO_LEVEL and pose_e[0] < BODY_VETO_LEVEL
                    and app_sim < float(threshold) + BODY_VETO_CLOTHING_OVERRIDE):
                continue
            r = {"pid": pid, "fused": fused, "app": app_sim, "colour": colour,
                 "shape": shape_e[0] if shape_e else None, "pose": pose_e[0] if pose_e else None,
                 "in_visit": in_visit}
            if best_r is None or r["fused"] > best_r["fused"]:
                best_r = r  # one result per person: their best-matching outfit
        if best_r is not None:
            results.append(best_r)
    if not results:
        return None
    time_params = _cross_cam_time_params(settings) if global_id_manager is not None else None
    if time_params is not None:
        kept_results = []
        for r in results:
            r["ctx"] = global_id_manager.handoff_context(r["pid"], camera_id, min_transit=time_params[0],
                                                          max_transit=time_params[1])
            _, veto, _ = _apply_time_context(0.0, r["ctx"])
            if veto:
                if settings.get("reid_diagnostics", "0") == "1":
                    print(f"[BodyID] cam {camera_id}: {r['pid']} not considered - {veto}")
                continue
            kept_results.append(r)
        results = kept_results
        if not results:
            return None
    results.sort(key=lambda r: r["fused"], reverse=True)
    best = results[0]
    need = float(threshold) + (0.0 if best["in_visit"] else DIRECT_ENTRY_EXTRA_THRESHOLD)
    hand_note = ""
    if time_params is not None:
        need, _, hand_note = _apply_time_context(need, best.get("ctx"))
    if best["colour"] is None and live_upper is None and live_lower is None:
        need += NO_COLOUR_EXTRA_THRESHOLD   # clothing shape alone: two men in dark clothes look alike
    reason = ""
    if best["app"] < float(threshold) - FEATURE_CLOTHING_FLOOR:
        reason = "clothing too different"
    elif best["fused"] < need:
        reason = "score below needed"
    elif len(results) > 1 and best["fused"] - results[1]["fused"] < FEATURE_MARGIN:
        reason = f"too close to {results[1]['pid']}"
    # LOOKS LIKE A STRANGER WHO IS HERE NOW: Unknown visitors whose face was seen clearly
    # (U-codes, kept 1 minute after they leave) hold their clothes. A faceless body that
    # looks at least as much like one of them as like the registered person is that
    # visitor - clothing from behind can't tell two similar outfits apart (live test:
    # a woman in green scored 0.55-0.65 against Sasindu, his own back 0.61-0.82).
    # U-codes whose FACE resembles this registered person are skipped
    # (_ucode_is_probably): that is them, misread once, not a stranger.
    if not reason:
        unk_sim = _best_unknown_visitor_similarity(appearance, best["pid"])
        if unk_sim > 0 and unk_sim >= best["app"] - UNKNOWN_NEGATIVE_MARGIN:
            reason = f"looks like an Unknown visitor here now ({unk_sim:.2f})"
    if settings.get("reid_diagnostics", "0") == "1":
        key = (camera_id, best["pid"])
        if now - _feature_diag_last.get(key, 0.0) >= 1.0:
            _feature_diag_last[key] = now
            f = lambda v: "--" if v is None else f"{v:.2f}"
            print(f"[BodyID] cam {camera_id}: best {best['pid']} ({'this visit' if best['in_visit'] else 'saved profile'}) "
                  f"clothing={f(best['app'])} colour={f(best['colour'])} shape={f(best['shape'])} pose={f(best['pose'])} "
                  f"-> score {best['fused']:.2f} / need {need:.2f}  {'OK' if not reason else 'NO: ' + reason}"
                  + (f"  [{hand_note}]" if hand_note else "") +
                  f"  (live colours {live_upper or '?'}/{live_lower or '?'})")
    if reason:
        return None
    try:
        with sqlite3.connect(DB_PATH, timeout=2) as db:
            row = db.execute("SELECT name, status FROM people WHERE person_id=?", (best["pid"],)).fetchone()
    except sqlite3.Error:
        row = None
    if not row:
        return None
    # HOME SECURITY: clothes alone never prove who someone is - a stranger in similar clothes must
    # not be let in (Authorized) or have a registered person's alert pinned on them (Blocked).
    # Whatever the Match Sensitivity setting, a faceless match needs this much score; a BLOCKED
    # match (it raises alarms) needs more.
    floor_ = BODY_ONLY_BLOCKED_MIN_SCORE if str(row[1] or "").strip().lower() == "blocked" else BODY_ONLY_MIN_SCORE
    if best["fused"] < floor_:
        return None
    # CANDIDATE by default: clothes, colour, shape and pose can't prove WHO someone is (only a
    # face can). It becomes "Authorized" only with strong, independent evidence (see
    # _faceless_authorized_ok) - never Blocked, which raises alarms.
    promote = _faceless_authorized_ok(settings, row[1], best, results, time_params is not None)
    return {"person_id": best["pid"], "name": row[0], "status": "Authorized" if promote else CANDIDATE_STATUS,
            "promoted": promote, "registered_status": row[1],
            "similarity": best["fused"], "hand_off": hand_note,
            "direct_entry": not best["in_visit"], "fresh_visit": best["in_visit"] and best["pid"] in fresh}


def _vote_authorized(tr, matched_auth):
    """Count consecutive wins for the same registered identity on this track.
    True once it has won AUTH_BODY_CONFIRM_HITS times (then it may be named)."""
    pid = (matched_auth or {}).get("person_id")
    vote = tr.get("auth_vote")
    if not pid:
        # An unclear frame (half visible, blurred, score just under the bar) is NO
        # evidence - not evidence against. It used to remove a vote, so someone whose
        # score hovered near the bar never reached the needed count. Only a win for
        # a DIFFERENT person (below) resets the count.
        return False
    now = time.monotonic()
    if matched_auth.get("direct_entry"):
        needed = DIRECT_ENTRY_VOTES
    elif matched_auth.get("fresh_visit"):
        needed = FRESH_VISIT_VOTES   # confirmed by face / followed seconds ago (see FRESH_VISIT_SECONDS)
    else:
        needed = AUTH_BODY_CONFIRM_HITS
    if tr.get("unname_count"):
        needed = max(needed, DIRECT_ENTRY_VOTES)  # its face once said "stranger": stricter
    if vote and now - vote.get("last", 0.0) > AUTH_VOTE_STALE_SECONDS:
        vote = None  # old wins don't add up with new ones
    if not vote or vote.get("pid") != pid:
        tr["auth_vote"] = {"pid": pid, "hits": 1, "first": now, "last": now}
        return needed <= 1
    if now - vote.get("last", 0.0) < 0.25:
        return vote["hits"] >= needed  # same instant: not a new, independent sample
    vote["hits"] += 1
    vote["last"] = now
    return vote["hits"] >= needed


def match_authorized_appearance_verified(appearance, threshold, frame=None, person_box=None, face=None, db=None,
                                          camera_id=None, current_settings=None, for_naming=False):
    """Same as match_authorized_appearance_best, but rejects (returns None for) a
    candidate whose CURRENT top/bottom clothing colour clearly disagrees with the
    colour saved alongside that person's profile. Requested after "top and bottom
    color eka check karanna, check karala track karanna": the OSNet vector alone is a
    silhouette/texture match, so a stranger in similarly-cut clothing can occasionally
    clear the threshold anyway - a genuinely different shirt/trouser colour is a much
    harder thing to coincidentally match too, so checking it catches exactly that case
    and keeps tracking Unknown instead of a wrong Authorized identity.

    frame/person_box are optional - without them, or without appearance.py available,
    or when the colour simply can't be read this cycle (night/IR, that part not in
    view), there is nothing to check against and the vector match is returned as-is;
    this never rejects a match for lack of colour data, only for an actual mismatch.

    Hybrid Re-ID Phase 5: once colour has not rejected the candidate, pass it
    through _authorized_fusion_confirm() - that step is a no-op unless the caller
    also passes camera_id and current_settings AND body_shape_reid/pose_reid are
    turned on, so every existing caller that does not pass them keeps behaving
    exactly as before.
    """
    if for_naming:
        # Face not visible: the FEATURES decide (clothing + colour + shape + pose,
        # admin weights) - colour is a weighted feature here, not a hard veto.
        return identify_by_features(appearance, threshold, frame, person_box, current_settings, camera_id)
    matched = match_authorized_appearance_best(appearance, threshold,
                                               box_ratio=_body_distance_ratio(person_box, frame))
    if matched is not None and sample_clothes_person is not None and frame is not None and person_box is not None:
        try:
            sample = sample_clothes_person(frame, person_box, face=face)
            current_upper = (sample.get("upper") or {}).get("name", "")
            current_lower = (sample.get("lower") or {}).get("name", "")
            stored_upper, stored_lower = matched.get("upper_color", ""), matched.get("lower_color", "")
            if not stored_upper and not stored_lower:
                stored_upper, stored_lower = _query_person_colors(matched["person_id"], db=db)
            if _colors_conflict(current_upper, current_lower, stored_upper, stored_lower):
                matched = None
        except Exception:
            pass
    if matched is None:
        return None
    return _authorized_fusion_confirm(matched, matched["similarity"], frame, person_box, camera_id, current_settings, db=db)


REID_DIAG_INTERVAL = 5.0  # seconds between Re-ID diagnostic prints per camera (see reid_diag)


# "Track People Without Faces" (Settings -> Tracking -> body_tracking, OFF by default):
# an appearance-ONLY (OSNet) identity for a person who is never recognised by face at
# all - back turned, mask, or just facing away the whole time. This is weaker evidence
# than a face match (two people in similar clothes can be confused), so it is opt-in
# and never writes to Access History - it only gives each faceless person a stable
# number and colour, shared across every camera, so the same person can be followed
# camera to camera by eye. BODY_TRACK_GALLERY holds short-lived entries (pruned after
# BODY_TRACK_MAX_AGE_SECONDS of not being seen on ANY camera) rather than a permanent
# database table, since this is a live-view aid, not a durable record.
#
# It DOES check the Unknown-visitor face gallery first (see assign_body_code): if this
# body's appearance matches someone who was already given a U-code by a clear face
# sighting (on this camera or another), that SAME U-code is reused instead of minting a
# new B-code - so "seen clearly once, then only their back/body after that, including
# on a different camera" stays one identity, start to finish, as asked for. A brand
# new B-code is only minted for a body that has never been matched to any face at all.
BODY_TRACK_THRESHOLD = 0.55  # fallback only; assign_body_code()'s threshold= argument wins when given
BODY_TRACK_MAX_AGE_SECONDS = 60.0   # = UNKNOWN_DATA_TTL_SECONDS: unknown body data kept 1 minute
BODY_TRACK_GALLERY_LOCK = __import__("threading").Lock()
BODY_TRACK_GALLERY = []                # [{"code", "appearance", "last_seen", "camera_id"}]
_next_body_track_code = 1


def track_display_color(code):
    """Deterministic, visually-distinct BGR colour for a track/body code.

    Accepts either a plain int (local track id) or a "B0007"-style body code -
    a string is hashed (crc32) to a number first. Golden-ratio hue spacing keeps
    consecutive codes looking different from each other even though the formula
    is simple - no lookup table to run out of.
    """
    number = zlib.crc32(str(code).encode("utf-8")) if isinstance(code, str) else int(code)
    hue = (number * 0.6180339887498949) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))  # BGR, for cv2


_body_code_seeded = False
GLOBAL_SIGHTING_THROTTLE_SECONDS = 10.0   # one DB row per identity per camera at most this often
_last_sighting_write = {}                 # {(global_id, camera_id): monotonic_time}
_sighting_lock = __import__("threading").Lock()


def _record_camera_transition(global_id, transition, db=None):
    """Persist one global_id_manager.note_sighting() transition to
    camera_transitions. Never raises - a dashboard-only log, not worth
    losing a sighting or an event over (same stance as record_global_sighting
    itself)."""
    try:
        own_db = db if db is not None else sqlite3.connect(DB_PATH, timeout=2)
        try:
            own_db.execute(
                """INSERT INTO camera_transitions(global_id, from_camera_id, to_camera_id,
                                                    transit_seconds, plausible)
                   VALUES(?,?,?,?,?)""",
                (str(global_id), transition["from_camera_id"], transition["to_camera_id"],
                 float(transition["transit_seconds"]), 1 if transition["plausible"] else 0))
            if db is None:
                own_db.commit()
        finally:
            if db is None:
                own_db.close()
    except sqlite3.Error as exc:
        print(f"[GlobalIDManager] Could not log camera transition for {global_id}: {exc}")


def record_global_sighting(global_id, kind, label, camera_id, camera_name="", db=None):
    """Log one (throttled) sighting row for the Global Person Tracking view.

    Cheap on purpose: at most one row per (identity, camera) every
    GLOBAL_SIGHTING_THROTTLE_SECONDS, so a person standing in frame for minutes
    does not flood global_person_sightings. Never raises - this is a nice-to-have
    dashboard view, not something worth losing a track or an event over.

    Pass an already-open `db` connection when the caller has one (assign_unknown_code,
    record_recognition_event) - sharing it avoids a second connection racing the
    caller's own uncommitted write on the same SQLite file ("database is locked").
    The caller commits in that case. With no `db`, a short-lived connection of its
    own is opened and committed here instead.
    """
    if not global_id:
        return
    key = (str(global_id), int(camera_id) if camera_id is not None else -1)
    now = time.monotonic()
    with _sighting_lock:
        last = _last_sighting_write.get(key, 0.0)
        if now - last < GLOBAL_SIGHTING_THROTTLE_SECONDS:
            return
        _last_sighting_write[key] = now
    # Global Person ID Manager: does this sighting move `global_id` onto a
    # DIFFERENT camera than its last known one? A pure in-memory check (see
    # global_id_manager.py) - never allowed to affect the sighting write
    # above or raise; a failure here only means this one transition goes
    # unlogged, nothing else.
    if global_id_manager is not None:
        try:
            transition = global_id_manager.note_sighting(global_id, camera_id, now=now)
            if transition is not None:
                _record_camera_transition(global_id, transition, db=db)
        except Exception as exc:
            print(f"[GlobalIDManager] Transition check failed for {global_id}: {exc}")
    try:
        if db is not None:
            db.execute("""INSERT INTO global_person_sightings
                          (global_id, kind, label, camera_id, camera_name)
                          VALUES (?,?,?,?,?)""",
                       (str(global_id), kind, label or "", camera_id, camera_name or ""))
        else:
            with sqlite3.connect(DB_PATH, timeout=2) as own_db:
                own_db.execute("""INSERT INTO global_person_sightings
                              (global_id, kind, label, camera_id, camera_name)
                              VALUES (?,?,?,?,?)""",
                           (str(global_id), kind, label or "", camera_id, camera_name or ""))
                own_db.commit()
    except sqlite3.Error as exc:
        print(f"[GlobalPersons] Could not log sighting for {global_id}: {exc}")


def _seed_next_body_code(db):
    """Resume numbering after B0042 instead of restarting at B0001 (keeps codes
    seen in Access History / the live view meaningful across app restarts)."""
    global _next_body_track_code
    try:
        row = db.execute("SELECT code FROM body_persons ORDER BY id DESC LIMIT 1").fetchone()
        if row and row[0]:
            digits = "".join(ch for ch in str(row[0]) if ch.isdigit())
            if digits:
                _next_body_track_code = int(digits) + 1
    except sqlite3.Error:
        pass


def assign_body_code(appearance, camera_id, camera_name="", threshold=None):
    """Appearance-only identity for a faceless person, shared across every camera
    thread so the same code (and colour) follows them from camera to camera.

    threshold overrides BODY_TRACK_THRESHOLD for this call - the live camera-worker
    loop passes the current "Body/Clothing Match Sensitivity" setting value here
    (see body_match_threshold()); callers that omit it (older call sites, tests)
    keep the fixed BODY_TRACK_THRESHOLD, unchanged.

    Returns None if there is no appearance vector to match with. Checks the
    Unknown-visitor face gallery FIRST (see the module comment above
    BODY_TRACK_THRESHOLD): a match there reuses that U-code so one identity
    carries through "clear face once, faceless after that." Only when nothing
    there matches does it fall back to BODY_TRACK_GALLERY (any camera, reuses
    a code above the threshold) or mint a brand-new B-code, persisted to
    body_persons so it survives an app restart and shows up in the Global
    Person Tracking view (see record_global_sighting()).
    """
    global _next_body_track_code, _body_code_seeded, _unknown_gallery
    if appearance is None:
        return None
    import numpy as np
    now = time.monotonic()
    min_sim = float(threshold) if threshold is not None else BODY_TRACK_THRESHOLD

    # 1) Does this body match a visitor who already has a face-based U-code?
    with ACCESS_HISTORY_LOCK:
        if _unknown_gallery is None:
            try:
                with sqlite3.connect(DB_PATH, timeout=2) as load_db:
                    _unknown_gallery = _load_unknown_gallery(load_db)
            except sqlite3.Error:
                _unknown_gallery = []
        best_u, best_u_sim = None, 0.0
        for g in _unknown_gallery:
            if g.get("appearance") is None:
                continue
            sim = cross_cam_reid.cosine(g["appearance"], appearance)
            if sim > best_u_sim:
                best_u, best_u_sim = g, sim
        u_matched = best_u is not None and best_u_sim >= min_sim
        if u_matched:
            best_u["appearance"] = cross_cam_reid.blend_embeddings(best_u["appearance"], appearance)
            u_code = best_u["code"]
            u_appearance = best_u["appearance"]
    if u_matched:
        try:
            with sqlite3.connect(DB_PATH, timeout=2) as db:
                emb_bytes = np.asarray(u_appearance, dtype=np.float32).tobytes()
                db.execute("""UPDATE unknown_faces SET appearance_embedding=?, last_seen=CURRENT_TIMESTAMP
                              WHERE code=?""", (emb_bytes, u_code))
                db.commit()
        except sqlite3.Error as exc:
            print(f"[CrossCamReID] Could not refresh appearance for {u_code}: {exc}")
        record_global_sighting(u_code, "unknown", "", camera_id, camera_name)
        return u_code

    # 2) No face-based match: fall back to the faceless-only body gallery.
    is_new = False
    with BODY_TRACK_GALLERY_LOCK:
        if not _body_code_seeded:
            _body_code_seeded = True
            try:
                with sqlite3.connect(DB_PATH, timeout=2) as seed_db:
                    _seed_next_body_code(seed_db)
            except sqlite3.Error:
                pass
        BODY_TRACK_GALLERY[:] = [g for g in BODY_TRACK_GALLERY
                                  if now - g["last_seen"] <= BODY_TRACK_MAX_AGE_SECONDS]
        best, best_sim = None, 0.0
        for g in BODY_TRACK_GALLERY:
            sim = cross_cam_reid.cosine(g["appearance"], appearance)
            if sim > best_sim:
                best, best_sim = g, sim
        if best is not None and best_sim >= min_sim:
            best["appearance"] = cross_cam_reid.blend_embeddings(best["appearance"], appearance)
            best["last_seen"] = now
            best["camera_id"] = camera_id
            code = best["code"]
        else:
            code = f"B{_next_body_track_code:04d}"
            _next_body_track_code += 1
            BODY_TRACK_GALLERY.append({"code": code, "appearance": appearance,
                                        "last_seen": now, "camera_id": camera_id})
            is_new = True
    try:
        with sqlite3.connect(DB_PATH, timeout=2) as db:
            if is_new:
                emb_bytes = appearance.tobytes() if hasattr(appearance, "tobytes") else bytes(appearance)
                db.execute("""INSERT OR IGNORE INTO body_persons (code, appearance_embedding)
                              VALUES (?,?)""", (code, emb_bytes))
            else:
                db.execute("UPDATE body_persons SET last_seen=CURRENT_TIMESTAMP WHERE code=?", (code,))
            db.commit()
    except sqlite3.Error as exc:
        print(f"[CrossCamReID] Could not persist body code {code}: {exc}")
    record_global_sighting(code, "body", "", camera_id, camera_name)
    return code


ACCESS_HISTORY_LOCK = __import__("threading").RLock()
_unknown_gallery = None                # list of {"code", "vec"}; loaded lazily from unknown_faces


def _access_setting_int(db, key, default, low, high):
    """Read an integer Access Setting directly from SQLite (worker threads have no Flask context)."""
    try:
        row = db.execute("SELECT setting_value FROM app_settings WHERE setting_key=?", (key,)).fetchone()
        return max(low, min(high, int(row[0]))) if row else default
    except (sqlite3.Error, TypeError, ValueError):
        return default


def _access_setting_str(db, key, default):
    """Read a text Access Setting directly from SQLite (worker threads have no Flask context)."""
    try:
        row = db.execute("SELECT setting_value FROM app_settings WHERE setting_key=?", (key,)).fetchone()
        return str(row[0]) if row and row[0] is not None else default
    except sqlite3.Error:
        return default


def _norm_vec(embedding):
    import numpy as np
    if embedding is None:
        return None
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    return arr / n if arr.size and n > 1e-8 else None


def _load_unknown_gallery(db):
    import numpy as np
    gallery = []
    rows = db.execute(
        "SELECT code, embedding, appearance_embedding FROM unknown_faces WHERE last_seen >= datetime('now','localtime',?)",
        (f"-{_access_setting_int(db, 'unknown_memory_days', UNKNOWN_GALLERY_DAYS, 1, 365)} days",)).fetchall()
    for code, blob, appearance_blob in rows:
        vec = _norm_vec(np.frombuffer(blob, dtype=np.float32))
        appearance = np.frombuffer(appearance_blob, dtype=np.float32) if appearance_blob else None
        if code and vec is not None:
            gallery.append({"code": code, "vec": vec, "appearance": appearance})
    return gallery


def assign_unknown_code(db, embedding, appearance=None, camera_id=None, camera_name=""):
    """Return a stable temporary ID (U001...) for an unregistered face.

    appearance is an optional clothing-colour vector (cross_cam_reid.extract_embedding)
    for the same detection. When the "Cross-Camera Matching" setting is on, it is
    blended with the face similarity (cross_cam_reid_weight), so a face seen at a
    different angle/light on another camera - normally just below the match
    threshold on its own - can still be confirmed as the same visitor by clothing.
    Appearance is never used by itself: with no face vector there is no match at all.
    camera_id/camera_name are optional and only used to log a Global Person Tracking
    sighting row (record_global_sighting) - omit them and that row is simply skipped.
    """
    global _unknown_gallery
    import numpy as np
    vec = _norm_vec(embedding)
    use_reid = cross_cam_reid is not None and _access_setting_str(db, "cross_cam_reid", "1") == "1"
    weight = cross_cam_reid.parse_weight(_access_setting_str(db, "cross_cam_reid_weight", "0.25")) if use_reid else 0.0
    with ACCESS_HISTORY_LOCK:
        if _unknown_gallery is None:
            _unknown_gallery = _load_unknown_gallery(db)
        if vec is not None and _unknown_gallery:
            same_shape = [g for g in _unknown_gallery if g["vec"].shape == vec.shape]
            if same_shape:
                face_scores = np.stack([g["vec"] for g in same_shape]) @ vec
                if use_reid and appearance is not None:
                    blended = [cross_cam_reid.blend(float(face_scores[i]), cross_cam_reid.cosine(appearance, g["appearance"]), weight)
                               if g["appearance"] is not None else float(face_scores[i])
                               for i, g in enumerate(same_shape)]
                else:
                    blended = face_scores.tolist()
                best = int(np.argmax(blended))
                if float(blended[best]) >= UNKNOWN_MATCH_THRESHOLD:
                    match = same_shape[best]
                    # Blend in the new view so the ID follows small appearance changes.
                    match["vec"] = _norm_vec(match["vec"] * 0.8 + vec * 0.2)
                    if appearance is not None:
                        match["appearance"] = cross_cam_reid.blend_embeddings(match.get("appearance"), appearance) if cross_cam_reid is not None else match.get("appearance")
                    db.execute("UPDATE unknown_faces SET embedding=?, appearance_embedding=?, last_seen=datetime('now','localtime') WHERE code=?",
                               (match["vec"].astype(np.float32).tobytes(),
                                match["appearance"].astype(np.float32).tobytes() if match.get("appearance") is not None else None,
                                match["code"]))
                    record_global_sighting(match["code"], "unknown", "", camera_id, camera_name, db=db)
                    return match["code"]
        stored = vec if vec is not None else np.zeros(1, dtype=np.float32)
        cur = db.execute("""INSERT INTO unknown_faces(embedding, appearance_embedding, first_seen, last_seen)
                             VALUES(?, ?, datetime('now','localtime'), datetime('now','localtime'))""",
                         (stored.astype(np.float32).tobytes(),
                          appearance.astype(np.float32).tobytes() if appearance is not None else None))
        code = f"U{cur.lastrowid:03d}"
        db.execute("UPDATE unknown_faces SET code=? WHERE id=?", (code, cur.lastrowid))
        if vec is not None:
            _unknown_gallery.append({"code": code, "vec": vec, "appearance": appearance})
        record_global_sighting(code, "unknown", "", camera_id, camera_name, db=db)
        return code


def _save_access_snapshot(camera_id, track, frame):
    """Save a padded face crop for the Access History row; returns a static-relative path."""
    if frame is None or cv2 is None:
        return ""
    try:
        h, w = frame.shape[:2]
        x1 = float(track.get("target_x1", track.get("x1", 0)))
        y1 = float(track.get("target_y1", track.get("y1", 0)))
        x2 = float(track.get("target_x2", track.get("x2", 0)))
        y2 = float(track.get("target_y2", track.get("y2", 0)))
        pad_x, pad_y = (x2 - x1) * 0.25, (y2 - y1) * 0.25
        x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        x2, y2 = min(w, int(x2 + pad_x)), min(h, int(y2 + pad_y))
        if x2 <= x1 or y2 <= y1:
            return ""
        folder = os.path.join(app.static_folder or "static", "uploads", "access")
        os.makedirs(folder, exist_ok=True)
        name = "access_{}_{}.jpg".format(camera_id, datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        if cv2.imwrite(os.path.join(folder, name), frame[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 88]):
            return "uploads/access/" + name
    except Exception as exc:
        print(f"[AccessHistory] Snapshot failed: {exc}")
    return ""


def record_access_history(camera_id, camera_name, direction, track, frame=None, at=None, snapshot=None):
    """IN opens a visit row for the person; OUT closes that person's latest open visit.

    A Candidate (clothes/body say "probably Sasindu", face not confirmed) is recorded under that
    person's ID, so IN as Candidate + OUT as Authorized (or the other way round) is ONE visit,
    and the side that was only a Candidate is marked (in_candidate / out_candidate). A visit with
    no face-confirmed side at all has person_type "Candidate" - never "Authorized".

    at / snapshot: re-recording an earlier crossing (see relabel_access_crossings) at its own
    time with its own photo. Returns the row id written (truthy) or False. The row is also
    remembered on the track as track["_access_last"]."""
    direction = "IN" if direction == "IN" else "OUT"
    person_id = str(track.get("recognized_id") or "").strip()
    person_name = str(track.get("recognized_name") or "").strip()
    status = str(track.get("recognized_status") or "").strip().lower()
    known = bool(person_id) and person_name.lower() not in ("", "unknown", "none", "null")
    candidate = known and status == "candidate"
    now_text = at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if snapshot is None:
        snapshot = _save_access_snapshot(camera_id, track, frame)
    db = None
    try:
        db = sqlite3.connect(DB_PATH, timeout=3)
        if known:
            if status in ("blocked", "denied", "unauthorized"):
                person_type = "Blocked"
            elif status == "authorized":
                person_type = "Authorized"
            elif candidate:
                person_type = "Candidate"
            else:
                person_type = "Unknown"
            person_key = "P:" + person_id
        else:
            code = track.get("unknown_code") or assign_unknown_code(db, track.get("embedding"), track.get("appearance"),
                                                                      camera_id, camera_name)
            track["unknown_code"] = code
            person_id, person_name, person_type = code, "Unknown", "Unknown"
            person_key = "U:" + code
        with ACCESS_HISTORY_LOCK:
            if direction == "IN":
                # An older visit with no OUT means the exit was missed; stop showing it as "Inside".
                # A Candidate IN never closes a FACE-CONFIRMED open visit: it may be someone else who
                # only looks like that person, and the real person's visit must stay as it is.
                db.execute("""UPDATE access_history SET status_note='no_exit'
                              WHERE person_key=? AND in_time IS NOT NULL AND out_time IS NULL AND status_note=''"""
                           + (" AND person_type='Candidate'" if candidate else ""),
                           (person_key,))
                row_id = db.execute("""INSERT INTO access_history(person_key,person_id,person_name,person_type,
                              in_camera_id,in_camera_name,in_time,in_snapshot,in_candidate)
                              VALUES(?,?,?,?,?,?,?,?,?)""",
                           (person_key, person_id, person_name, person_type,
                            int(camera_id), camera_name or "", now_text, snapshot, 1 if candidate else 0)).lastrowid
                inserted = True
            else:
                open_row = db.execute(
                    """SELECT id, person_type FROM access_history
                       WHERE person_key=? AND in_time IS NOT NULL AND out_time IS NULL AND status_note=''
                         AND in_time >= datetime(?, ?) AND in_time <= ?
                       ORDER BY in_time DESC, id DESC LIMIT 1""",
                    (person_key, now_text, f"-{_access_setting_int(db, 'access_pair_hours', ACCESS_PAIR_WINDOW_HOURS, 1, 168)} hours", now_text)).fetchone()
                if open_row:
                    row_id, inserted = open_row[0], False
                    # The face confirmed them on the way OUT after a Candidate IN: the visit becomes theirs
                    # (Authorized / Blocked). A Candidate OUT never downgrades a face-confirmed IN.
                    new_type = open_row[1] if (candidate or open_row[1] != "Candidate") else person_type
                    db.execute("""UPDATE access_history SET out_camera_id=?, out_camera_name=?, out_time=?, out_snapshot=?,
                                  out_candidate=?, person_type=? WHERE id=?""",
                               (int(camera_id), camera_name or "", now_text, snapshot, 1 if candidate else 0,
                                new_type, open_row[0]))
                else:
                    # OUT with no matching IN (e.g. entered before the system started).
                    row_id = db.execute("""INSERT INTO access_history(person_key,person_id,person_name,person_type,
                                  out_camera_id,out_camera_name,out_time,out_snapshot,out_candidate)
                                  VALUES(?,?,?,?,?,?,?,?,?)""",
                               (person_key, person_id, person_name, person_type,
                                int(camera_id), camera_name or "", now_text, snapshot, 1 if candidate else 0)).lastrowid
                    inserted = True
            db.commit()
        print(f"[AccessHistory] Camera {camera_id}: {direction} {person_name} ({person_id})"
              + (" as Candidate (face not confirmed)" if candidate else ""))
        track["_access_last"] = {"id": row_id, "inserted": inserted, "direction": direction, "time": now_text,
                                 "snapshot": snapshot, "key": person_key, "known": known}
        return row_id
    except sqlite3.Error as exc:
        print(f"[AccessHistory] Database error: {exc}")
        return False
    finally:
        if db is not None:
            db.close()


# A body track that crossed the IN / OUT line as Unknown and is named (face, or clothes =
# Candidate) on the SAME track within this many seconds: that crossing is moved to the person.
ACCESS_LATE_NAME_SECONDS = 25.0
# A track named a moment ago that reads Unknown on the crossing frame (name flickered for a
# frame or two): the crossing is still that person's - as Candidate.
ACCESS_NAME_HOLD_SECONDS = 5.0


def relabel_access_crossings(camera_id, camera_name, crossings, person_id, person_name):
    """crossings: [{"id","direction","time","snapshot","key"}] that one body track wrote as Unknown.
    The same track is now named, so they are re-recorded under that person at their own time and
    with their own photo - always as CANDIDATE, because the name was not proven at the moment of
    crossing (an Authorized visit still needs a face-confirmed IN or OUT). A row that was changed
    since (e.g. an Unknown IN that this visitor's Unknown OUT already closed) is left alone.
    Returns how many were moved."""
    moved = 0
    track = {"recognized_id": person_id, "recognized_name": person_name, "recognized_status": "Candidate"}
    with ACCESS_HISTORY_LOCK:
        for c in sorted(crossings, key=lambda c_: c_["time"]):
            db = sqlite3.connect(DB_PATH, timeout=3)
            try:
                col, other = ("in_time", "out_time") if c["direction"] == "IN" else ("out_time", "in_time")
                row = db.execute(f"SELECT person_key, {col}, {other} FROM access_history WHERE id=?",
                                 (c["id"],)).fetchone()
                if row is None or row[0] != c["key"] or row[1] != c["time"] or row[2] is not None:
                    continue
                db.execute("DELETE FROM access_history WHERE id=?", (c["id"],))
                db.commit()
            except sqlite3.Error as exc:
                print(f"[AccessHistory] Could not move crossing {c.get('id')}: {exc}")
                continue
            finally:
                db.close()
            if record_access_history(camera_id, camera_name, c["direction"], track, at=c["time"], snapshot=c["snapshot"]):
                moved += 1
    if moved:
        print(f"[AccessHistory] Camera {camera_id}: {moved} Unknown crossing(s) of one body track "
              f"moved to {person_name} ({person_id}) as Candidate")
    return moved


def _timestamp_frame(frame):
    """Return a copy with a readable local date/time overlay."""
    output = frame.copy()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(output, stamp, (18, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return output


def update_active_event_video(camera_id, frame):
    """Write a constant-frame-rate clip so slow camera loops do not speed up playback.

    OpenCV VideoWriter stores a fixed FPS, not per-frame timestamps. If the RTSP
    loop falls below EVENT_VIDEO_FPS, writing only one frame per call makes a
    real-time capture play too quickly. Fill missing output slots by repeating
    the latest frame; cap output at the clip's own duration (the setting value
    that was in effect when this clip started).
    """
    if cv2 is None or frame is None:
        return
    now = time.monotonic()
    with EVENT_VIDEO_LOCK:
        active = ACTIVE_EVENT_VIDEOS.get(int(camera_id))
        if not active:
            return
        duration = float(active.get("duration") or EVENT_VIDEO_SECONDS)
        fps = float(active.get("fps") or EVENT_VIDEO_FPS)
        try:
            out_frame = frame
            if out_frame.shape[1] != active["width"] or out_frame.shape[0] != active["height"]:
                out_frame = cv2.resize(out_frame, (active["width"], active["height"]), interpolation=cv2.INTER_AREA)
            elapsed = max(0.0, now - active["started_at"])
            max_frames = max(1, int(round(duration * fps)))
            # Include the first frame already written at event start.
            target_frames = min(max_frames, int(elapsed * fps) + 1)
            while active["frames_written"] < target_frames:
                active["writer"].write(_timestamp_frame(out_frame))
                active["frames_written"] += 1
            active["last_write_at"] = now
        except Exception as exc:
            print("[EventVideo] Frame write failed: {}".format(exc))
        if now - active["started_at"] >= duration:
            try:
                active["writer"].release()
                if not os.path.exists(active["path"]) or os.path.getsize(active["path"]) <= 0:
                    print("[EventVideo] Clip file was not created: {}".format(active["path"]))
                else:
                    print("[EventVideo] Saved {:.1f}s clip ({} frames at {:.1f} FPS): {}".format(
                        active["frames_written"] / fps,
                        active["frames_written"], fps, active["path"]))
            except Exception as exc:
                print("[EventVideo] Could not finalize clip: {}".format(exc))
            ACTIVE_EVENT_VIDEOS.pop(int(camera_id), None)


EVENT_VIDEO_ENCODER = ""


def _event_video_encoders():
    """(extension, fourcc, backend, label) in order of preference.

    EVENT_VIDEO_ENCODER=h264|vp8|mp4v forces one (h264 = Windows Media Foundation).
    """
    msmf = getattr(cv2, "CAP_MSMF", None)
    options = []
    if os.name == "nt" and msmf is not None:
        options.append(("mp4", "H264", msmf, "H.264 (Windows Media Foundation)"))
    options += [("mp4", "avc1", None, "H.264 (FFmpeg)"), ("webm", "VP80", None, "VP8 WebM (CPU)"),
                ("webm", "VP90", None, "VP9 WebM (CPU)"), ("mp4", "mp4v", None, "MPEG-4 (may not play in browsers)")]
    forced = os.environ.get("EVENT_VIDEO_ENCODER", "").strip().lower()
    if forced:
        key = {"h264": "H.264", "vp8": "VP8", "mp4v": "MPEG-4"}.get(forced, "")
        options = [o for o in options if o[3].startswith(key)] + [o for o in options if not o[3].startswith(key)]
    return options


def _start_event_video(camera_id, frame, event_dir, duration=None, fps=None):
    """Start a timestamped clip; caller checks the video toggle/status and length.

    duration is the chosen clip length in seconds and fps the chosen recording
    rate (Settings -> Event -> Event Video Length / Event Video FPS, global or
    per camera). Both are stored on the clip, so changing a setting never cuts
    short, extends, or changes the speed of a recording already in progress.
    """
    if cv2 is None or frame is None:
        return ""
    duration = event_video_seconds(duration)
    fps = event_video_fps(fps)
    with EVENT_VIDEO_LOCK:
        if int(camera_id) in ACTIVE_EVENT_VIDEOS:
            # Keep one clip per camera at a time; this prevents every frame from
            # creating a new clip while the same unknown face remains visible.
            return ACTIVE_EVENT_VIDEOS[int(camera_id)]["relative_path"]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        h, w = frame.shape[:2]
        # Keep source aspect ratio but cap event clips at 960px wide. This reduces
        # encoding cost and file size while preserving enough detail for review.
        scale = min(1.0, EVENT_VIDEO_MAX_WIDTH / float(max(1, w)))
        out_w = max(2, int(w * scale))
        out_h = max(2, int(h * scale))
        out_w -= out_w % 2
        out_h -= out_h % 2
        writer = None
        clip_name = ""
        clip_path = ""
        # Browser-friendly encoders, cheapest first. VP8 (WebM) is encoded on the CPU and
        # costs about half a CPU core for a 960 px clip; Windows Media Foundation H.264
        # is much cheaper (often hardware-accelerated) and plays in every browser.
        global EVENT_VIDEO_ENCODER
        for extension, codec, backend, label in _event_video_encoders():
            candidate_name = "event_{}_{}.{}".format(camera_id, stamp, extension)
            candidate_path = os.path.join(event_dir, candidate_name)
            try:
                if backend is None:
                    candidate_writer = cv2.VideoWriter(candidate_path, cv2.VideoWriter_fourcc(*codec),
                                                       fps, (out_w, out_h))
                else:
                    candidate_writer = cv2.VideoWriter(candidate_path, backend, cv2.VideoWriter_fourcc(*codec),
                                                       fps, (out_w, out_h))
            except cv2.error:
                candidate_writer = cv2.VideoWriter()
            if candidate_writer.isOpened():
                writer, clip_name, clip_path = candidate_writer, candidate_name, candidate_path
                if EVENT_VIDEO_ENCODER != label:
                    print(f"[EventVideo] Encoder: {label}")
                EVENT_VIDEO_ENCODER = label
                break
            candidate_writer.release()
            try:
                if os.path.exists(candidate_path):
                    os.remove(candidate_path)
            except OSError:
                pass
        if writer is None:
            print("[EventVideo] No supported video encoder. Install an FFmpeg-enabled OpenCV build.")
            return ""
        relative_path = "uploads/events/" + clip_name
        ACTIVE_EVENT_VIDEOS[int(camera_id)] = {
            "writer": writer, "path": clip_path, "relative_path": relative_path,
            "started_at": time.monotonic(), "last_write_at": 0.0,
            "frames_written": 0, "duration": duration, "fps": fps,
            "width": out_w, "height": out_h,
        }
        # Write the detection frame immediately so the clip begins at detection time.
        try:
            first = frame
            if first.shape[1] != out_w or first.shape[0] != out_h:
                first = cv2.resize(first, (out_w, out_h))
            writer.write(_timestamp_frame(first))
            ACTIVE_EVENT_VIDEOS[int(camera_id)]["frames_written"] = 1
            ACTIVE_EVENT_VIDEOS[int(camera_id)]["last_write_at"] = time.monotonic()
        except Exception as exc:
            print("[EventVideo] Initial frame write failed: {}".format(exc))
        return relative_path


EVENT_CONFIRM_CHOICES = ("0", "1", "2", "3", "5")
EVENT_RELOG_CHOICES = ("5", "10", "20", "30", "60")
EVENT_MIN_SAMPLES_ON_EXIT = 2   # a track that leaves before the confirmation time is still logged if seen this often
UNDECIDED_EXTRA_SECONDS = 6.0
HEAD_CROP_HOLD_SECONDS = 1.5    # keep a head-crop-only track alive between person-detection runs   # extra wait when every frame so far was "uncertain" (person still far away)


def face_quality(frame, face, polygon=None):
    """How good this detection is for an event snapshot / identity / appearance.

    Higher is better. Combines face size, detector score, sharpness, whether the
    face is cut by the frame edge, whether it is fully inside the ROI, and how
    much of the body is visible. A face that is only partly visible (edge / ROI
    border) or blurred gets a low score, so it is not chosen while a better frame
    of the same person follows within the confirmation time.
    """
    try:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(face[k]) for k in ("x1", "y1", "x2", "y2"))
        fw, fh = max(1, x2 - x1), max(1, y2 - y1)
        quality = (fw * fh) ** 0.5 * max(0.05, float(face.get("score", 0.5)))
        if x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2:
            quality *= 0.35  # face cut by the frame edge
        if polygon is not None and cv2 is not None:
            points = [(x1, y1), (x2, y1), (x1, y2), (x2, y2), ((x1 + x2) // 2, (y1 + y2) // 2)]
            inside = sum(1 for p in points if cv2.pointPolygonTest(polygon, (float(p[0]), float(p[1])), False) >= 0)
            quality *= (inside / 5.0) ** 2  # partly outside the ROI
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size and cv2 is not None:
            grey = cv2.cvtColor(cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(grey, cv2.CV_64F).var())
            quality *= min(1.0, 0.35 + sharp / 300.0)  # motion blur / out of focus
        sample = face.get("color_sample") or {}
        if sample.get("upper"):
            quality *= 1.15  # chest visible
        if sample.get("lower"):
            quality *= 1.10  # legs visible
        return float(quality)
    except Exception:
        return 0.0


# Age / gender are only trustworthy on a reasonably large, roughly frontal face.
# These gates drop tiny and turned-away faces before they vote. When a track has
# no sample that passes them, refine_appearance keeps the best-frame value, so a
# result is never lost - the floor is the single best frame.
AGE_MIN_FACE_PX = 52
GENDER_MIN_FACE_PX = 60
FRONTAL_MIN = 0.40


def _frontal_score(det):
    """0..1 estimate of how frontal a face is, from the 5 detector landmarks
    (left eye, right eye, nose, mouth corners). 1 = looking at the camera,
    lower = turned to the side. Returns 1.0 when landmarks are unavailable so
    behaviour is unchanged for faces without them."""
    kps = det.get("kps")
    if not kps or len(kps) < 3:
        return 1.0
    try:
        le, re, nose = kps[0], kps[1], kps[2]
        eye_mid_x = (float(le[0]) + float(re[0])) / 2.0
        eye_dist = ((float(re[0]) - float(le[0])) ** 2 + (float(re[1]) - float(le[1])) ** 2) ** 0.5
        if eye_dist <= 1.0:
            return 1.0
        # Nose sits between the eyes on a frontal face; it drifts sideways as the
        # head turns. off ~0 frontal, ~0.6+ near profile.
        off = abs(float(nose[0]) - eye_mid_x) / eye_dist
        return max(0.0, 1.0 - off / 0.6)
    except (TypeError, IndexError, ValueError):
        return 1.0


# TRACK LOCK (faceless bridging): a track's box only moves onto a body when that
# body is a CLEAR winner. Each (track, body) pair is scored by fusing the
# track's OWN clothing (OSNet), body-shape and pose vectors with the admin
# weights (Settings -> Tracking -> Feature Weights). The pair must beat both
# rivals by TRACK_LOCK_MARGIN: any other track wanting the same body, and any
# other body this track could take. Otherwise the box holds still (one missed
# cycle) instead of guessing - a short pause is acceptable, a swap is not.
TRACK_LOCK_MARGIN_CHOICES = ("0.05", "0.08", "0.12", "0.15", "0.20")
TRACK_LOCK_MARGIN_DEFAULT = 0.08


def track_lock_margin(value):
    text = str(value if value is not None else "")
    return float(text) if text in TRACK_LOCK_MARGIN_CHOICES else TRACK_LOCK_MARGIN_DEFAULT


def _track_lock_filter(fpairs, tracks, bodies, body_appearance, frame, settings):
    """Re-score faceless (score, ti, pi) pairs with the fused per-track features
    and drop every pair that isn't a clear winner. Returns the kept pairs."""
    if not fpairs:
        return fpairs
    weights = (feature_fusion.weights_from_settings(lambda k, d: settings.get(k, d))
               if feature_fusion is not None else {"appearance": 1.0, "body_shape": 0.0, "pose": 0.0})
    margin = track_lock_margin(settings.get("track_lock_margin"))
    use_shape = weights.get("body_shape", 0) > 0 and body_shape_extractor is not None
    use_pose = (weights.get("pose", 0) > 0 and pose_estimator is not None and pose_feature_extractor is not None
                and frame is not None)
    shape_cache, pose_cache = {}, {}

    def body_shape(pi):
        if pi not in shape_cache:
            try:
                shape_cache[pi] = ((None, 0.0) if _box_is_partial(bodies[pi], frame)
                                   else body_shape_extractor.extract_shape_vector(bodies[pi]))
            except Exception:
                shape_cache[pi] = (None, 0.0)
        return shape_cache[pi]

    def body_pose(pi):
        if pi not in pose_cache:
            pose_cache[pi] = (None, 0.0)
            try:
                pose = pose_estimator.estimate_pose_from_box(frame, bodies[pi])
                if pose is not None:
                    pose_cache[pi] = pose_feature_extractor.extract_pose_vector(pose["keypoints"], pose["box_h"])
            except Exception:
                pass
        return pose_cache[pi]

    scored = {}
    for raw, ti, pi in fpairs:
        if (ti, pi) in scored:
            continue
        tr = tracks[ti]
        app_vec = body_appearance.get(pi)
        app_sim = (_track_view_sim(tr, app_vec)  # front or turned (back) view, whichever is closer
                   if cross_cam_reid is not None and tr.get("appearance") is not None and app_vec is not None
                   else float(raw))
        shape_e = pose_e = None
        if use_shape and tr.get("shape_vec") is not None:
            vec, q = body_shape(pi)
            if vec is not None:
                shape_e = (body_shape_extractor.similarity(tr["shape_vec"], vec), q)
        if use_pose and tr.get("pose_vec") is not None:
            vec, q = body_pose(pi)
            if vec is not None:
                pose_e = (pose_feature_extractor.similarity(tr["pose_vec"], vec), q)
        fused = None
        if feature_fusion is not None:
            fused, _ = feature_fusion.compute_fused_score(appearance=(max(0.0, app_sim), 1.0),
                                                          body_shape=shape_e, pose=pose_e, weights=weights)
        scored[(ti, pi)] = float(fused if fused is not None else app_sim)

    kept = []
    for (ti, pi), score in scored.items():
        rivals = [v for (t2, p2), v in scored.items() if (p2 == pi) != (t2 == ti)]
        if rivals and score - max(rivals) < margin:
            continue  # contested: hold this cycle rather than risk a swap
        kept.append((score, ti, pi))
    return kept


def _learn_track_body_features(tr, person_box, frame, with_pose=False):
    """Keep a track's OWN shape (and occasionally pose) vector, from clean,
    uncrowded views only - the per-track reference _track_lock_filter scores
    candidate bodies against."""
    if person_box is None or person_box.get("crowded"):
        return
    if body_shape_extractor is not None and not _box_is_partial(person_box, frame):
        try:
            vec, q = body_shape_extractor.extract_shape_vector(person_box)
            if vec is not None and q >= 0.3:
                tr["shape_vec"] = body_shape_extractor.blend_vectors(tr.get("shape_vec"), vec)
        except Exception:
            pass
    if (with_pose and pose_estimator is not None and pose_feature_extractor is not None and frame is not None
            and time.monotonic() - tr.get("pose_vec_at", 0.0) >= 2.0):
        tr["pose_vec_at"] = time.monotonic()
        try:
            pose = pose_estimator.estimate_pose_from_box(frame, person_box)
            if pose is not None:
                vec, q = pose_feature_extractor.extract_pose_vector(pose["keypoints"], pose["box_h"])
                if vec is not None and q >= 0.3:
                    tr["pose_vec"] = pose_feature_extractor.blend_vectors(tr.get("pose_vec"), vec)
        except Exception:
            pass


OUTSIDE_FACE_EXTRA = 0.08        # tracking-area faces must beat the recognition threshold by this
OUTSIDE_FACE_MIN_PX = 40          # ...be at least this big (small far faces mismatch most)
OUTSIDE_FACE_HITS = 2             # ...and match on this many separate cycles
OUTSIDE_FACE_CLOTHING_FLOOR = 0.45  # body clothes must not clearly contradict a fresh profile
_outside_face_votes = {}          # {(camera_id, rounded body centre, pid): (hits, last_monotonic)}


UNKNOWN_FACE_UNNAME_HITS = 3     # cycles a clearly-unregistered face must show before a body name is removed
# A tracking-area face only counts as "clearly NOT registered" when it is a GOOD
# reading: big enough, confidently detected, facing the camera, head level. A face
# looking down at a phone, turned sideways or seen from far reads far below the
# threshold even for the registered person - it used to strip their name and then
# block clothing/body identification on every later frame, so they stayed Unknown.
# Such an unreadable face now counts as "no face" (features decide), never as a stranger.
UNKNOWN_FACE_MIN_PX = 56          # face box size
UNKNOWN_FACE_MIN_SCORE = 0.60     # detector confidence
UNKNOWN_FACE_MIN_FRONTAL = 0.55   # _frontal_score (1 = straight at the camera)
UNKNOWN_FACE_PITCH_RANGE = (0.30, 0.75)  # nose position between eyes and mouth (level head)
UNKNOWN_FACE_VOTE_GAP = 2.0       # unname votes older than this are forgotten (must be one continuous look)
OWN_FACE_KEEP_SIM = 0.28          # unknown-band face still this close to the track's OWN face = same person
# After a clear unknown face, features may not (re)name that track for this long, and
# a track that was un-named this many times is left to faces only (a real stranger).
STRONG_UNKNOWN_BLOCK_SECONDS = 6.0
UNNAME_LOCK_COUNT = 2
# Unknown tracks keep being re-checked against the registered people (clothing, colour,
# body shape, pose - identify_by_features) at most this often, for as long as they are
# tracked - not only during the first BODY_REID_RETRY_SECONDS. Votes still apply.
NAMING_RETRY_INTERVAL = 0.5
AUTH_VOTE_STALE_SECONDS = 4.0     # votes must be recent: wins minutes apart are not one identification
# Fast hand-off door -> tracking area: the person was confirmed by FACE (or followed as
# them) a few seconds ago, so their visit's live clothing is fresh - 2 wins are enough.
FRESH_VISIT_SECONDS = 10.0
FRESH_VISIT_VOTES = 2
# Back view: saved to the profile automatically when the pose model sees a face-confirmed
# person from BEHIND (shoulders swapped left/right, no face landmarks) - anywhere, not
# only inside the ROI, and whatever its similarity to the front view.
BACK_VIEW_FACE_RECENT_SECONDS = 60.0   # the track's name must come from a face this recently
BACK_VIEW_MIN_KP_CONF = 0.50           # both shoulders this confident
BACK_VIEW_MAX_FACE_KP_CONF = 0.30      # nose / eyes below this (not visible)
BACK_VIEW_FRONT_MATCH_SIM = 0.50       # track's front must still match the saved current outfit
BACK_VIEW_MIN_SIM = 0.15               # vs the saved front: below = junk crop, not a back view
_last_back_view_try = {}               # {person_id: monotonic}


def _face_pitch_ok(det):
    """Head roughly level: the nose sits between the eye line and the mouth line.
    Looking down (phone) or up pushes it toward one of them. True without landmarks."""
    kps = det.get("kps")
    if not kps or len(kps) < 5:
        return True
    try:
        eye_y = (float(kps[0][1]) + float(kps[1][1])) / 2.0
        mouth_y = (float(kps[3][1]) + float(kps[4][1])) / 2.0
        span = mouth_y - eye_y
        if span <= 1.0:
            return False  # mouth not below the eyes: strongly tilted / upside-down reading
        r = (float(kps[2][1]) - eye_y) / span
        return UNKNOWN_FACE_PITCH_RANGE[0] <= r <= UNKNOWN_FACE_PITCH_RANGE[1]
    except (TypeError, IndexError, ValueError):
        return True


FACE_ID_MARGIN = 0.10        # best person must beat the runner-up registered person by this (genuine matches here led by >= 0.156)
FACE_POOR_VIEW_MARGIN = 0.15  # head down / turned: the runner-up gap must be at least this


def _face_match_doubt(face, best, threshold):
    """("known", "") when a face match above the threshold can be trusted, else
    ("uncertain", reason). Uncertain never NAMES a new track (it only keeps a name
    the track already has), so a doubtful frame can't turn Blocked into Authorized.
      - another registered person scores almost as high (two similar faces)
      - the head is down / turned and the runner-up is not FAR behind (tested on this
        site's events: wrong head-down match led by 0.03, genuine ones by 0.16-0.33)
    """
    sim = float(best.get("similarity") or 0.0)
    second = float(best.get("second_similarity", -1.0) or -1.0)
    if second > 0 and sim - second < FACE_ID_MARGIN:
        return "uncertain", f"too close to {best.get('second_id')} ({second:.2f})"
    poor = _frontal_score(face) < UNKNOWN_FACE_MIN_FRONTAL or not _face_pitch_ok(face)
    if poor and second > 0 and sim - second < FACE_POOR_VIEW_MARGIN:
        return "uncertain", f"head down / turned and {best.get('second_id')} close behind ({second:.2f})"
    return "known", ""


def _face_readable(det):
    """True when a face is a GOOD enough reading for "not registered" to be believed
    (see UNKNOWN_FACE_MIN_PX). Faces failing this are treated as not visible."""
    size = max(det["x2"] - det["x1"], det["y2"] - det["y1"])
    return (size >= UNKNOWN_FACE_MIN_PX
            and float(det.get("score", 1.0)) >= UNKNOWN_FACE_MIN_SCORE
            and _frontal_score(det) >= UNKNOWN_FACE_MIN_FRONTAL
            and _face_pitch_ok(det))


def _naming_retry_ok(tr, cycle_t):
    """May this Unknown track be checked against the registered people this cycle?
    Always inside its first BODY_REID_RETRY_SECONDS window, then every
    NAMING_RETRY_INTERVAL for as long as it is tracked - except right after a CLEAR
    unknown face on it, and never again for a track un-named UNNAME_LOCK_COUNT times."""
    if cycle_t - tr.get("strong_unknown_face_at", -1e9) < STRONG_UNKNOWN_BLOCK_SECONDS:
        return False
    if tr.get("unname_count", 0) >= UNNAME_LOCK_COUNT:
        return False
    if cycle_t <= tr.get("body_reid_retry_until", 0.0):
        return True
    last = tr.get("_naming_try_at", -1e9)
    if last == cycle_t or cycle_t - last >= NAMING_RETRY_INTERVAL:
        tr["_naming_try_at"] = cycle_t
        return True
    return False


def _is_back_view(frame, person):
    """Pose model says this body is seen from BEHIND: both shoulders clearly visible
    but in swapped order (the person's left shoulder on the image's left) and no
    nose / eyes. None = can't tell (no pose model / reading)."""
    if pose_estimator is None or frame is None or person is None:
        return None
    try:
        pose = pose_estimator.estimate_pose_from_box(frame, person)
    except Exception:
        return None
    if pose is None:
        return None
    k = pose["keypoints"]
    try:
        ls, rs = k[5], k[6]
        if float(ls[2]) < BACK_VIEW_MIN_KP_CONF or float(rs[2]) < BACK_VIEW_MIN_KP_CONF:
            return None
        face_conf = max(float(k[0][2]), float(k[1][2]), float(k[2][2]))
        width = abs(float(rs[0]) - float(ls[0]))
        if width < 0.10 * max(1.0, float(pose.get("box_w", 1.0))):
            return None  # side-on: shoulders overlap, order means nothing
        return float(ls[0]) < float(rs[0]) and face_conf < BACK_VIEW_MAX_FACE_KP_CONF
    except (TypeError, IndexError, ValueError, KeyError):
        return None


def _pose_shoulders(frame, person):
    """(seen_from_behind, shoulder_width / box_height) from one pose run.
    seen_from_behind: True / False / None (can't tell). width None = a shoulder not
    clearly visible (side-on, mid-turn)."""
    if pose_estimator is None or frame is None or person is None:
        return None, None
    try:
        pose = pose_estimator.estimate_pose_from_box(frame, person)
    except Exception:
        return None, None
    if pose is None:
        return None, None
    try:
        k = pose["keypoints"]
        ls, rs = k[5], k[6]
        box_h = max(1.0, float(person["y2"]) - float(person["y1"]))
        if float(ls[2]) < BACK_VIEW_MIN_KP_CONF or float(rs[2]) < BACK_VIEW_MIN_KP_CONF:
            return None, None
        width = abs(float(rs[0]) - float(ls[0]))
        face_conf = max(float(k[0][2]), float(k[1][2]), float(k[2][2]))
        behind = None
        if width >= 0.10 * max(1.0, float(pose.get("box_w", 1.0))):
            behind = float(ls[0]) < float(rs[0]) and face_conf < BACK_VIEW_MAX_FACE_KP_CONF
        return behind, width / box_h
    except (TypeError, IndexError, ValueError, KeyError):
        return None, None


AUTO_BACK_VIEW_SAVE = False   # True = also learn the back view automatically while walking (no colours saved)


def _maybe_save_back_view(tr, person, appearance, frame, camera_id, camera_name="", settings=None):
    """Save the BACK clothing view of a face-confirmed authorized person to their
    current saved outfit (see BACK_VIEW_FACE_RECENT_SECONDS). Throttled per person."""
    import numpy as np
    global _authorized_appearance_gallery
    if not AUTO_BACK_VIEW_SAVE:
        return   # back views come only from the "Capture Back View" button (it also saves the back colours)
    if cross_cam_reid is None or appearance is None or frame is None or person is None:
        return
    pid = str(tr.get("recognized_id") or "").strip()
    if not pid or str(tr.get("recognized_status") or "").strip().lower() != "authorized":
        return
    now = time.monotonic()
    if now - tr.get("face_seen_at", -1e9) > BACK_VIEW_FACE_RECENT_SECONDS:
        return  # identity not backed by a face recently enough to teach the profile
    if person.get("crowded") or person.get("face_pid") or person.get("face_unknown"):
        return
    if _box_is_partial(person, frame) or _box_at_frame_edge(person, frame):
        return
    if now - _last_back_view_try.get(pid, 0.0) < AUTHORIZED_ALT_VIEW_PERSIST_SECONDS:
        return
    with AUTHORIZED_APPEARANCE_LOCK:
        entry = (_authorized_appearance_gallery or {}).get(pid)
    if entry is None or entry.get("appearance") is None:
        return  # no saved outfit yet: the face-confirmed door save comes first
    front = tr.get("appearance")
    if front is None or cross_cam_reid.cosine(entry["appearance"], front) < BACK_VIEW_FRONT_MATCH_SIM:
        return  # wearing something other than the saved current outfit
    if cross_cam_reid.cosine(entry["appearance"], appearance) < BACK_VIEW_MIN_SIM:
        return
    _last_back_view_try[pid] = now   # the pose check costs a model run: once per throttle window
    if _is_back_view(frame, person) is not True:
        return
    first = entry.get("appearance_alt") is None
    try:
        with sqlite3.connect(DB_PATH, timeout=2) as db:
            old = db.execute("SELECT appearance_embedding_alt FROM authorized_appearance WHERE person_id=?",
                             (pid,)).fetchone()
            new = appearance
            if old is not None and old[0]:
                new = cross_cam_reid.blend_embeddings(_norm_vec(np.frombuffer(old[0], dtype=np.float32)), appearance)
            db.execute("UPDATE authorized_appearance SET appearance_embedding_alt=? WHERE person_id=?",
                       (np.asarray(new, dtype=np.float32).tobytes(), pid))
            if first:
                _log_profile_saved_event(camera_id, camera_name, pid, tr.get("recognized_name", ""), db=db,
                                         label="Back View Saved")
            db.commit()
        _last_alt_persist[pid] = now
        with AUTHORIZED_APPEARANCE_LOCK:
            _authorized_appearance_gallery = None  # reload: the back view now matches too
        tr["appearance_back"] = (appearance if tr.get("appearance_back") is None
                                 else cross_cam_reid.blend_embeddings(tr["appearance_back"], appearance))
        if (settings or {}).get("reid_diagnostics", "0") == "1" or first:
            print(f"[BackView] cam {camera_id}: {pid} back view {'saved' if first else 'refreshed'} (pose: seen from behind)")
    except sqlite3.Error as exc:
        print(f"[BackView] Could not save back view for {pid}: {exc}")


def _mark_bodies_with_faces(bodies, known_faces, unknown_faces):
    """Face first: record on each body what its own visible face says this cycle.
    body["face_pid"] = a recognised person; body["face_unknown"] = a clearly
    unregistered face. identify_by_features() never names such a body - its face
    decides instead."""
    for b in bodies or []:
        b.pop("face_pid", None)
        b.pop("face_unknown", None)
    for face in known_faces or []:
        body = _person_box_for_face(face, bodies)
        if body is not None:
            body["face_pid"] = str(face.get("recognized_id") or "").strip()
    for b in bodies or []:
        b.pop("face_unknown_det", None)
    for face in unknown_faces or []:
        body = _person_box_for_face(face, bodies)
        if body is not None and not body.get("face_pid"):
            body["face_unknown"] = True
            body["face_unknown_det"] = face


def _covered_face_keeps_name(track, body, frame):
    """True when an "unknown" face on this body is most likely the track's OWN
    face-confirmed person with the face covered (mask, hand, hood, phone): the
    track got its name from a real face earlier, the body is not crowded, and the
    clothes still match what that track looked like (>= FACE_COVER_KEEP_SIM).
    A box that drifted onto someone else fails the clothing check and is unnamed."""
    if not track.get("face_seen_at") or body.get("crowded") or frame is None or cross_cam_reid is None:
        return False
    if track.get("appearance") is None:
        return False
    try:
        live = cross_cam_reid.extract_embedding_from_box(frame, body)
    except Exception:
        return False
    if live is None:
        return False
    sim = _track_view_sim(track, live)
    pid = str(track.get("recognized_id") or "").strip()
    with AUTHORIZED_SESSION_LOCK:
        sess = _authorized_session_profiles.get(pid)
        sess_app = sess["appearance"] if sess is not None else None
    if sess_app is not None:
        sim = max(sim, cross_cam_reid.cosine(sess_app, live))
    recent = time.monotonic() - float(track.get("face_seen_at") or -1e9) <= COVERED_FACE_HOLD_SECONDS
    return sim >= (FACE_COVER_KEEP_SIM_RECENT if recent else FACE_COVER_KEEP_SIM)


def _covered_face_holds_track(det, tr, frame, person_box):
    """True when a face detection that reads Unknown must NOT overwrite the name of a
    track whose authorized person's face was matched recently: their face is covered
    or unreadable at a distance. Needs the same body still under the track (clothes
    still similar, not crowded); a face that clearly matches a DIFFERENT registered
    person is never held."""
    if str(tr.get("recognized_status") or "").strip().lower() != "authorized":
        return False
    if not str(tr.get("recognized_id") or "").strip():
        return False
    if time.monotonic() - float(tr.get("face_seen_at") or -1e9) > COVERED_FACE_HOLD_SECONDS:
        return False
    if str(det.get("recognized_status") or "Unknown").strip().lower() not in ("unknown", "not found", ""):
        return False   # a real (different) identity is being read - not a covered face
    if person_box is None or person_box.get("crowded") or frame is None:
        return False
    return _covered_face_keeps_name(tr, person_box, frame)


def _unname_bodies_with_unknown_faces(bodies, tracks, camera_id, box_iou, settings=None, frame=None):
    """A body whose own face is clearly NOT anyone registered must not keep a name
    it got from clothing/body features (or from a box that drifted onto it). After
    UNKNOWN_FACE_UNNAME_HITS cycles the name is removed. A name given by a FACE is
    left alone - an angled face can read as Unknown for a moment - and so is a
    face-confirmed person who has covered their face (see _covered_face_keeps_name)."""
    now = time.monotonic()
    settings = settings or {}
    for body in bodies or []:
        if not body.get("face_unknown"):
            continue
        if body.get("crowded"):
            continue   # people overlapping: which face belongs to which body is not reliable here
        best_t, best_iou = None, 0.30
        for t in tracks:
            tb = {k: t.get("target_" + k, t[k]) for k in ("x1", "y1", "x2", "y2")}
            iou = box_iou(tb, body)
            if iou > best_iou:
                best_t, best_iou = t, iou
        if best_t is None:
            continue
        tb_ = {k: best_t.get("target_" + k, best_t[k]) for k in ("x1", "y1", "x2", "y2")}
        if any(o is not body and box_iou(tb_, o) >= best_iou for o in bodies):
            continue   # that track sits on a NEIGHBOUR's body as much as on this one - not this face's track
        # A clear, unregistered face on this body: features may not name it for a while.
        best_t["strong_unknown_face_at"] = now
        pid = str(best_t.get("recognized_id") or "").strip()
        known = str(best_t.get("recognized_status") or "").strip().lower() not in ("", "unknown")
        body_held = best_t.get("on_body") or _is_body_sourced_track(best_t)
        if not (pid and known and body_held):
            continue
        key = (camera_id, best_t.get("id"), "unname")
        face = body.get("face_unknown_det") or {}
        own = best_t.get("embedding")
        if own is not None and face.get("embedding") is not None and cross_cam_reid is not None:
            try:
                own_sim = cross_cam_reid.cosine(own, face["embedding"])
            except Exception:
                own_sim = 0.0
            if own_sim >= OWN_FACE_KEEP_SIM:
                # Not in the registered gallery band, but still THIS track's own face from the
                # door (angle / light / phone): same person, keep the name.
                best_t.pop("strong_unknown_face_at", None)
                _outside_face_votes.pop(key, None)
                if settings.get("reid_diagnostics", "0") == "1":
                    print(f"[TrackingFace] cam {camera_id}: {pid} face read low vs gallery but matches "
                          f"its own door face ({own_sim:.2f}) - name kept")
                continue
        if _covered_face_keeps_name(best_t, body, frame):
            best_t.pop("strong_unknown_face_at", None)
            _outside_face_votes.pop(key, None)
            if settings.get("reid_diagnostics", "0") == "1":
                print(f"[TrackingFace] cam {camera_id}: {pid} face covered/unreadable - clothes still match, name kept")
            continue
        prev_hits, prev_t = _outside_face_votes.get(key, (0, 0.0))
        hits = (prev_hits if now - prev_t <= UNKNOWN_FACE_VOTE_GAP else 0) + 1
        _outside_face_votes[key] = (hits, now)
        if hits < UNKNOWN_FACE_UNNAME_HITS:
            continue
        best_t["recognized_name"], best_t["recognized_id"] = "Unknown", ""
        best_t["recognized_status"], best_t["recognized_similarity"] = "Unknown", 0.0
        best_t.pop("auth_vote", None)
        best_t["unname_count"] = best_t.get("unname_count", 0) + 1
        # Keep re-checking later frames (face hidden again -> features may re-identify,
        # with the stricter vote count - see _vote_authorized).
        best_t["body_reid_retry_until"] = now + BODY_REID_RETRY_SECONDS
        _outside_face_votes.pop(key, None)
        if settings.get("reid_diagnostics", "0") == "1":
            print(f"[TrackingFace] cam {camera_id}: removed name {pid} from a body - its own face is not registered")


def _name_bodies_from_outside_faces(faces, bodies, tracks, frame, next_track_id, camera_id, camera_name, box_iou,
                                    settings=None):
    """Give the body track under each confidently recognised tracking-area face that
    person's identity (see the call site). Returns the updated next_track_id.

    Stricter than a door (ROI) face: a small, distant face seen across the room is
    the easiest to mismatch - a seated woman was named as a registered man this way."""
    now = time.monotonic()
    settings = settings or {}
    try:
        thr = max(0.25, min(0.80, float(settings.get("recognition_threshold", "0.42"))))
    except (TypeError, ValueError):
        thr = 0.42
    for key in [k for k, (_, t) in _outside_face_votes.items() if now - t > 3.0]:
        _outside_face_votes.pop(key, None)
    for face in faces:
        pid = str(face.get("recognized_id") or "").strip()
        body = _person_box_for_face(face, bodies)
        if not pid or body is None or body.get("crowded"):
            continue  # no clear body of its own for this face: don't guess
        sim = float(face.get("recognized_similarity", 0.0))
        size = max(face["x2"] - face["x1"], face["y2"] - face["y1"])
        if sim < thr + OUTSIDE_FACE_EXTRA or size < OUTSIDE_FACE_MIN_PX:
            continue
        # Clothes must not clearly contradict this person's profile from today.
        if cross_cam_reid is not None and frame is not None:
            with AUTHORIZED_APPEARANCE_LOCK:
                entry = (_authorized_appearance_gallery or {}).get(pid)
            max_age = _direct_entry_max_age(settings)
            if entry is not None and any(_variant_age_hours(v, now) <= max_age for v in _gallery_variants(entry)):
                try:
                    live = cross_cam_reid.extract_embedding_from_box(frame, body)
                    if live is not None:
                        app_sim, _ = _best_outfit_match(entry, live, max_age=max_age,
                                                        box_ratio=_body_distance_ratio(body, frame))  # any recent outfit
                        if app_sim < OUTSIDE_FACE_CLOTHING_FLOOR:
                            continue
                except Exception:
                    pass
        vote_key = (camera_id, int((body["x1"] + body["x2"]) / 80), int((body["y1"] + body["y2"]) / 80), pid)
        hits = _outside_face_votes.get(vote_key, (0, 0.0))[0] + 1
        _outside_face_votes[vote_key] = (hits, now)
        if hits < OUTSIDE_FACE_HITS:
            continue
        # The track currently following that body.
        best_t, best_iou = None, 0.30
        for t in tracks:
            tb = {k: t.get("target_" + k, t[k]) for k in ("x1", "y1", "x2", "y2")}
            iou = box_iou(tb, body)
            if iou > best_iou:
                best_t, best_iou = t, iou
        if best_t is not None:
            cur = str(best_t.get("recognized_id") or "").strip()
            cur_known = str(best_t.get("recognized_status") or "").strip().lower() not in ("", "unknown")
            face_held = not (best_t.get("on_body") or _is_body_sourced_track(best_t))
            if cur_known and cur and cur != pid and face_held:
                continue  # another FACE named this track: one face can't overwrite it
            # (a name that came from body features is overruled: the face has priority)
        # Only one box per person: another track holding this identity by body alone is
        # a weaker claim than this face - release it; a face-held one wins instead.
        holder = next((t for t in tracks if t is not best_t
                       and str(t.get("recognized_id") or "").strip() == pid
                       and str(t.get("recognized_status") or "").strip().lower() not in ("", "unknown")), None)
        if holder is not None:
            if _is_body_sourced_track(holder) or holder.get("on_body"):
                holder["recognized_name"], holder["recognized_id"] = "Unknown", ""
                holder["recognized_status"], holder["recognized_similarity"] = "Unknown", 0.0
            else:
                continue
        if best_t is None:
            best_t = {k: float(body[k]) for k in ("x1", "y1", "x2", "y2")}
            for key in ("x1", "y1", "x2", "y2"):
                best_t["target_" + key] = float(body[key])
            best_t.update({"id": next_track_id, "appearance": None, "embedding": None, "source": "body_reid",
                           "missed": 0, "ages": [], "genders": [], "color_samples": []})
            next_track_id += 1
            tracks.append(best_t)
        newly_named = str(best_t.get("recognized_id") or "").strip() != pid
        if newly_named:
            best_t.pop("appearance_back", None)  # a turned view learned under the old name isn't this person's
        best_t.update({"recognized_name": face.get("recognized_name", "Unknown"), "recognized_id": pid,
                       "recognized_status": face.get("recognized_status", "Unknown"),
                       "recognized_similarity": float(face.get("recognized_similarity", 0.0)),
                       "last_hit": now, "last_verified_hit": now, "face_seen_at": now,
                       "on_body": True, "missed": 0})
        best_t.pop("auth_vote", None)
        best_t.pop("body_reid_retry_until", None)
        if face.get("embedding") is not None:
            best_t["embedding"] = face.get("embedding")
        if cross_cam_reid is not None and frame is not None:
            try:
                appearance = cross_cam_reid.extract_embedding_from_box(frame, body)
                if appearance is not None:
                    best_t["appearance"] = (appearance if best_t.get("appearance") is None
                                            else cross_cam_reid.blend_embeddings(best_t["appearance"], appearance))
                    update_authorized_session_appearance(pid, appearance)  # opens/extends this visit
            except Exception:
                pass
        _learn_track_body_features(best_t, body, frame)
        if newly_named:
            record_global_sighting(pid, "known", face.get("recognized_name", ""), camera_id, camera_name)
            if settings.get("reid_diagnostics", "0") == "1":
                print(f"[TrackingFace] cam {camera_id}: body named {pid} from a tracking-area face "
                      f"(face sim {sim:.2f}, need {thr + OUTSIDE_FACE_EXTRA:.2f}, face {size:.0f}px)")
    return next_track_id


def _is_body_sourced_track(t):
    """True for a track that was created from a body (no face) - its box is body-sized."""
    return str(t.get("source") or "").strip().lower() in ("body_reid", "body")


def _track_view_sim(tr, appearance):
    """Similarity of `appearance` to the closer of the track's two views (front
    "appearance" and, once learned, the turned "appearance_back")."""
    if cross_cam_reid is None or appearance is None:
        return 0.0
    return max((cross_cam_reid.cosine(v, appearance)
                for v in (tr.get("appearance"), tr.get("appearance_back")) if v is not None), default=0.0)


def _track_absorb_view(tr, appearance):
    """Blend a genuine sample into whichever of the track's views it is closer to,
    so a back-view sample never smears the front view (and vice versa)."""
    if cross_cam_reid is None or appearance is None:
        return
    front, back = tr.get("appearance"), tr.get("appearance_back")
    if (back is not None and front is not None
            and cross_cam_reid.cosine(back, appearance) > cross_cam_reid.cosine(front, appearance)):
        tr["appearance_back"] = cross_cam_reid.blend_embeddings(back, appearance)
    else:
        tr["appearance"] = cross_cam_reid.blend_embeddings(front, appearance)


def _take_turned_view(tr, person, appearance, frame, camera_id, settings=None):
    """The turn-around hold accepted this body: store/refresh the track's back view.
    If the person's saved profile has no back view yet, save this one too (only a
    clean, full-body crop) - so later, without any face, the back alone names them."""
    if cross_cam_reid is None or appearance is None:
        return
    first = tr.get("appearance_back") is None
    tr["appearance_back"] = (appearance if first
                             else cross_cam_reid.blend_embeddings(tr["appearance_back"], appearance))
    pid = str(tr.get("recognized_id") or "").strip()
    if frame is not None and not _box_is_partial(person, frame):
        with AUTHORIZED_APPEARANCE_LOCK:
            entry = (_authorized_appearance_gallery or {}).get(pid)
        if entry is not None and entry.get("appearance_alt") is None:
            try:
                maybe_learn_alt_view(pid, appearance)  # never overwrites an existing (e.g. video-enrolled) back view
            except Exception:
                pass
    if first and (settings or {}).get("reid_diagnostics", "0") == "1":
        print(f"[TurnHold] cam {camera_id}: {pid} turned away - back view learned, box kept on them")


def _box_at_frame_edge(box, frame):
    """True when the box touches (or nearly touches) the left/right/top/bottom of the frame."""
    if box is None or frame is None:
        return False
    h, w = frame.shape[:2]
    mx, my = w * FRAME_EDGE_MARGIN, h * FRAME_EDGE_MARGIN
    return box["x1"] <= mx or box["y1"] <= my or box["x2"] >= w - mx or box["y2"] >= h - my


def _track_target_box(tr):
    return {k: tr.get("target_" + k, tr[k]) for k in ("x1", "y1", "x2", "y2")}


def _handoff_ok(tr, person, sim, frame):
    """May an already-named track be carried onto this body WITHOUT a genuine match
    (sim < min_sim)? See HANDOFF_MIN_SIM. `sim` is the body's clothing similarity to
    the track's own appearance (None = no sample this cycle)."""
    if _box_at_frame_edge(_track_target_box(tr), frame):
        return False  # they were walking out - whoever is left near the spot is someone else
    if sim is None or sim < HANDOFF_MIN_SIM:
        return False
    if person.get("face_unknown") and sim < FACE_COVER_KEEP_SIM:
        return False
    return True


def _plain_iou(a, b):
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    union = (max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
             + max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"]) - inter)
    return inter / union if union > 0 else 0.0


def _is_track_jump(ti, tr, old, person, tracks):
    """True when moving track `ti` onto `person` would be a JUMP onto someone else's
    body rather than following its own: the body does not overlap the track's last
    box AND either (a) another live track is already sitting on that body, or (b) its
    size is wildly different a moment later (a close-up person can't become a small
    far-away one in a third of a second). A close-up authorized person leaving the
    tracking area had a box so big that the seated unknown person across the room
    fell inside its search radius - and similar blue shirts cleared the clothing
    threshold - so the green box jumped onto them."""
    if _plain_iou(old, person) >= 0.10:
        return False
    for tj, other in enumerate(tracks):
        if tj != ti and other.get("missed", 0) == 0 and _plain_iou(_track_target_box(other), person) >= 0.50:
            return True
    oh = max(1.0, old["y2"] - old["y1"])
    ph = max(1.0, person["y2"] - person["y1"])
    if time.monotonic() - tr.get("last_hit", 0.0) < 1.0 and not (0.5 <= ph / oh <= 2.0):
        return True
    return False


def _note_coexisting_identities(tracks):
    """Each Unknown track remembers which named people were visible AT THE SAME TIME
    elsewhere in the frame. Two people seen together are two different people, so
    such a track can never later be named as one of them from clothing alone (the
    seated unknown person in a similar shirt became the authorized person the moment
    that person walked away)."""
    live_known = []
    for t in tracks:
        pid = str(t.get("recognized_id") or "").strip()
        if pid and str(t.get("recognized_status") or "").strip().lower() not in ("", "unknown") \
                and t.get("missed", 0) == 0:
            live_known.append((pid, _track_target_box(t)))
    if not live_known:
        return
    for t in tracks:
        if str(t.get("recognized_id") or "").strip() or t.get("missed", 0) != 0:
            continue
        box = _track_target_box(t)
        for pid, kbox in live_known:
            if _plain_iou(box, kbox) < 0.20:  # a separate body, not a duplicate box on the same person
                t.setdefault("coexisted_with", set()).add(pid)


def _face_turn_ok(tr, person, sim):
    """True when this low-similarity body may be the track's own person who just
    turned around (see FACE_TURN_HOLD_SECONDS). The caller adds the position
    checks (only body near the spot, no other tracked person closer)."""
    pid = str(tr.get("recognized_id") or "").strip()
    known = str(tr.get("recognized_status") or "").strip().lower() not in ("", "unknown")
    return (pid and known and not person.get("crowded") and sim >= FACE_TURN_MIN_SIM
            and time.monotonic() - tr.get("face_seen_at", -1e9) <= FACE_TURN_HOLD_SECONDS)


def _scale_person_box(p, inv):
    """A person detection from the small inference frame, scaled to full-frame
    pixels - INCLUDING its segmentation mask (resized to the new box size).
    Previously only x1..y2 + score were copied, so every live person box had no
    mask: body-shape learning/matching never got a signal and kept printing
    "no segmentation mask" even with Person Detection ON."""
    out = {k: int(round(p[k] * inv)) for k in ("x1", "y1", "x2", "y2")}
    out["score"] = p.get("score", 0.0)
    mask = p.get("mask")
    bw, bh = out["x2"] - out["x1"], out["y2"] - out["y1"]
    if mask is not None and cv2 is not None and bw > 0 and bh > 0:
        try:
            out["mask"] = cv2.resize(mask, (bw, bh), interpolation=cv2.INTER_NEAREST)
        except Exception:
            pass
    return out


# Two person boxes overlapping at least this much (IoU), or one covering this
# share of the other's width at a similar height, are "crowded": the crop of
# either one contains part of the other person. Such a crop must never TEACH an
# identity anything (clothing/shape/pose profile, a track's appearance), and a
# face sitting inside it can't be trusted to belong to it without a clear winner.
CROWD_IOU = 0.10
CROWD_X_OVERLAP = 0.35


def _mark_crowded_people(people_full):
    """Set p["crowded"] = True on every person box that overlaps another one."""
    for p in people_full:
        p["crowded"] = False
    for i, a in enumerate(people_full):
        for b in people_full[i + 1:]:
            x_ov = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
            y_ov = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
            if x_ov <= 0 or y_ov <= 0:
                continue
            area_a = max(1.0, (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]))
            area_b = max(1.0, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
            iou = (x_ov * y_ov) / (area_a + area_b - x_ov * y_ov)
            narrow = max(1.0, min(a["x2"] - a["x1"], b["x2"] - b["x1"]))
            short = max(1.0, min(a["y2"] - a["y1"], b["y2"] - b["y1"]))
            if iou >= CROWD_IOU or (x_ov / narrow >= CROWD_X_OVERLAP and y_ov / short >= 0.5):
                a["crowded"] = b["crowded"] = True


def _person_box_for_face(face, people_full):
    """The YOLO person box (head-to-feet, same framing extract_embedding_from_box()
    uses) that contains this face detection THIS cycle, or None.

    Passed through so an appearance embedding taken at a genuine face confirmation
    uses the exact same crop region/function that faceless/body-only matching will
    later compare it against (extract_embedding_from_box on a full person box),
    instead of extract_embedding()'s different, face-anchored torso-only crop. That
    crop mismatch between "profile built while the face was visible" and "profile
    matched once the face was gone" was why Authorized Appearance Re-ID only
    matched intermittently - see record_recognition_event() and the faceless
    bridging block in update_tracks() below, which both now prefer this.
    """
    if not people_full or match_face_to_person is None or face is None:
        return None
    try:
        if face_person_scores is None:
            return match_face_to_person(face, people_full)
        ranked = face_person_scores(face, people_full)
        if not ranked:
            return None
        best_score, best = ranked[0]
        # In a group, if a second body box explains this face almost as well,
        # we genuinely don't know whose body it is - better no body than the
        # wrong one (a wrong body teaches the face's identity a neighbour's
        # clothing, and the green box later follows that neighbour).
        if len(ranked) > 1 and best.get("crowded") and ranked[1][0] - best_score < FACE_BODY_AMBIGUITY_MARGIN:
            return None
        return best
    except Exception:
        return None


FACE_BODY_AMBIGUITY_MARGIN = 0.35


def record_recognition_event(camera_id, camera_name, face, frame=None, frame_history=None, person_box=None, in_roi=None):
    """Save an event, a face crop, and a short video of frames around detection.

    person_box: optional YOLO person box (same frame as `frame`) covering this
    face this cycle - see _person_box_for_face(). When given, it is preferred
    over the face-anchored torso crop for the Authorized Appearance Re-ID
    profile update below, so the profile is built from the same crop region
    that faceless matching will later query with.

    in_roi: True/False when the caller already checked this face's position
    against a drawn ROI shape (see _roi_contains_point), None when there is no
    ROI drawn or the caller didn't check. The automatic clothing/body profile
    (maybe_refresh_authorized_profile) is only ever taught when in_roi is True
    or None (unknown/no restriction) - never when it's explicitly False, so a
    drawn ROI can be used as the one trusted spot a profile is learned from.

    Returns the new event id, or None when no event was written (logging OFF,
    duplicate within the cooldown, or a database error).
    """
    image_filename = ""
    video_filename = ""
    match_source = str(face.get("match_source") or "face")
    try:
        with sqlite3.connect(DB_PATH, timeout=1) as db:
            if effective_setting(db, camera_id, "event_logging", "1") != "1":
                return
            # Deduplicate repeated detections across reconnecting/parallel browser streams.
            # Known faces key on identity + status; Unknown faces also include a coarse
            # image location so separate people in the same frame can still be logged.
            person_name_key = str(face.get("recognized_name") or "Unknown").strip().lower()
            person_id_key = str(face.get("recognized_id") or "").strip().lower()
            status_key = str(face.get("recognized_status") or "Unknown").strip().lower()
            if person_name_key in ("", "none", "null"):
                person_name_key = "unknown"
            event_key = (int(camera_id), person_id_key or person_name_key, status_key)
            # How long the same person must be gone before they are logged as a new
            # event (so someone standing in front of a camera is not logged every few
            # seconds). Adjustable per camera in Event Settings; default 10 s.
            try:
                cooldown = float(effective_setting(db, camera_id, "event_relog_seconds", "10"))
            except (TypeError, ValueError):
                cooldown = float(RECOGNITION_EVENT_COOLDOWN_SECONDS)
            if re.fullmatch(r"u\d+", person_id_key):
                # Same unknown visitor (same U-ID from the face): one event per minute per camera,
                # however often the tracker loses and finds the face again.
                cooldown = UNKNOWN_EVENT_COOLDOWN_SECONDS
            elif person_name_key == "unknown" or not person_id_key:
                try:
                    cx = (float(face.get("x1", 0)) + float(face.get("x2", 0))) / 2.0
                    cy = (float(face.get("y1", 0)) + float(face.get("y2", 0))) / 2.0
                    event_key += (int(cx // 160), int(cy // 160))
                except (TypeError, ValueError, OverflowError):
                    pass
            now_mono = time.monotonic()
            with EVENT_DEDUPE_LOCK:
                last_seen = RECENT_RECOGNITION_EVENTS.get(event_key, 0.0)
                if now_mono - last_seen < cooldown:
                    return
                RECENT_RECOGNITION_EVENTS[event_key] = now_mono
                # Keep this in-memory cache bounded on long-running deployments.
                if len(RECENT_RECOGNITION_EVENTS) > 2000:
                    cutoff = now_mono - max(RECOGNITION_EVENT_COOLDOWN_SECONDS, UNKNOWN_EVENT_COOLDOWN_SECONDS)
                    for old_key, old_time in list(RECENT_RECOGNITION_EVENTS.items()):
                        if old_time < cutoff:
                            RECENT_RECOGNITION_EVENTS.pop(old_key, None)
            if frame is not None and cv2 is not None:
                event_dir = os.path.join(app.static_folder or "static", "uploads", "events")
                os.makedirs(event_dir, exist_ok=True)
                # Save the detected face box, widened to include the matching YOLO
                # person box when one lined up this cycle (person_box) - so a
                # "Save to Re-ID" action later (admin Events page) has the body/
                # clothes actually visible in the saved image, not just the tight
                # face box. Falls back to the face box alone (padded) exactly as
                # before when no person box is available this cycle.
                try:
                    h, w = frame.shape[:2]
                    x1 = max(0, min(w, int(float(face.get("x1", 0)))))
                    y1 = max(0, min(h, int(float(face.get("y1", 0)))))
                    x2 = max(0, min(w, int(float(face.get("x2", 0)))))
                    y2 = max(0, min(h, int(float(face.get("y2", 0)))))
                    if person_box is not None:
                        px1 = max(0, min(w, int(float(person_box.get("x1", x1)))))
                        py1 = max(0, min(h, int(float(person_box.get("y1", y1)))))
                        px2 = max(0, min(w, int(float(person_box.get("x2", x2)))))
                        py2 = max(0, min(h, int(float(person_box.get("y2", y2)))))
                        x1, y1 = min(x1, px1), min(y1, py1)
                        x2, y2 = max(x2, px2), max(y2, py2)
                    if x2 > x1 and y2 > y1:
                        pad_x = int((x2 - x1) * 0.12)
                        pad_y = int((y2 - y1) * 0.12)
                        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                        x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
                        face_crop = frame[y1:y2, x1:x2]
                        if face_crop.size:
                            image_name = "event_{}_{}.jpg".format(camera_id, datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                            if cv2.imwrite(os.path.join(event_dir, image_name), face_crop, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                                image_filename = "uploads/events/" + image_name
                except (TypeError, ValueError, OverflowError):
                    image_filename = ""
            # Save timestamped clips only for Blocked/Unknown detections, and only
            # while the video-saving switch is enabled. The clip length and FPS come
            # from Settings -> Event -> Event Video Length / FPS (global or per camera).
            video_enabled = effective_setting(db, camera_id, "video_logging", "0") == "1"
            clip_seconds = effective_setting(db, camera_id, "event_video_seconds", "10")
            clip_fps = effective_setting(db, camera_id, "event_video_fps", "12")
            event_name = str(face.get("recognized_name") or "Unknown").strip()
            event_status = str(face.get("recognized_status") or "Unknown").strip().lower()
            is_unknown = event_name.lower() in ("unknown", "", "none", "null") or event_status in ("unknown", "not found", "")
            is_blocked = event_status in ("blocked", "unauthorized", "denied")
            is_candidate = event_status == "candidate"   # not verified: record it like an Unknown
            if video_enabled and (is_unknown or is_blocked or is_candidate) and frame is not None and cv2 is not None:
                try:
                    video_filename = _start_event_video(camera_id, frame, event_dir, clip_seconds, clip_fps)
                except Exception as clip_exc:
                    print("[EventVideo] Could not start clip: {}".format(clip_exc))
            person_name = str(face.get("recognized_name") or "Unknown")
            person_id = str(face.get("recognized_id") or "")
            status = str(face.get("recognized_status") or "Unknown")
            if person_name.lower() == "unknown" or status.lower() in ("", "unknown", "not found"):
                status = "Unknown"
            cur = db.execute(
                """INSERT INTO events(person_name,camera_name,status,event_time,person_id,camera_id,image_filename,video_filename,match_source)
                   VALUES(?,?,?,datetime('now','localtime'),?,?,?,?,?)""",
                (person_name, camera_name, status, person_id, camera_id, image_filename, video_filename, match_source)
            )
            event_id = cur.lastrowid
            try:
                esp32_event_blink(camera_id, status)   # Authorized -> green 2 s, Blocked -> red 2 s
            except Exception as led_exc:
                print(f"[ESP32] Event blink failed: {led_exc}")
            # Appearance (age / gender / clothes colour). Runs on the clean frame before
            # boxes are drawn; a few milliseconds per event, never per frame. Skipped for a
            # body_reid event: the box here is a person/clothing region, not a face, so
            # running face-oriented age/gender analysis on it would just save noise.
            if (match_source == "face" and analyze_appearance is not None
                    and effective_setting(db, camera_id, "appearance_analysis", "1") == "1"):
                try:
                    info = analyze_appearance(frame, face)
                    db.execute(
                        """INSERT OR REPLACE INTO person_appearance(event_id,camera_id,camera_name,person_id,person_name,status,
                               seen_at,age,age_range,gender,upper_color,upper_hex,lower_color,lower_hex,
                               upper_visible,lower_visible,age_samples,description,source)
                           VALUES(?,?,?,?,?,?,(SELECT event_time FROM events WHERE id=?),?,?,?,?,?,?,?,?,?,?,?,'local')""",
                        (event_id, camera_id, camera_name, person_id, person_name, status, event_id,
                         info["age"], info["age_range"], info["gender"], info["upper_color"], info["upper_hex"],
                         info["lower_color"], info["lower_hex"], info["upper_visible"], info["lower_visible"],
                         1 if info["age"] is not None else 0, describe_appearance(info)))
                except (sqlite3.Error, KeyError, TypeError, ValueError) as app_exc:
                    print("[Appearance] Could not save appearance: {}".format(app_exc))
            db.commit()
            # Global Person Tracking: only for a registered (named) person - Unknown
            # visitors and faceless bodies log their own sighting at assign_unknown_code()
            # / assign_body_code() instead, keyed on their U-/B-code rather than here.
            if person_id and person_name.lower() not in ("", "unknown", "none", "null"):
                record_global_sighting(person_id, "known", person_name, camera_id, camera_name, db=db)
            # Authorized Appearance Re-ID: teach this person's clothing/body profile from
            # a genuine, CLEAR face confirmation only - never from a body_reid event (that
            # would let a borderline body match reinforce or drift its own profile) and
            # never from a merely-passable face match (the margin below keeps a shaky
            # recognition from seeding a profile that body-only matching will later trust
            # unsupervised). Blocked people are not excluded: a Blocked person's clothing
            # is just as useful to recognise consistently (and flag) when their face isn't visible.
            if (match_source == "face" and cross_cam_reid is not None and person_id
                    and person_name.lower() not in ("", "unknown", "none", "null")
                    and effective_setting(db, camera_id, "authorized_body_reid", "1") == "1"):
                try:
                    recognition_threshold = max(0.25, min(0.80, float(
                        effective_setting(db, camera_id, "recognition_threshold", "0.42"))))
                    similarity = float(face.get("recognized_similarity", 0.0))
                    crowded_box = person_box is not None and person_box.get("crowded")
                    if (similarity >= recognition_threshold + AUTHORIZED_APPEARANCE_MIN_SIMILARITY_MARGIN
                            and not crowded_box):  # a crowded crop mixes in a neighbour's clothing
                        # Prefer the full person box (same framing faceless matching
                        # uses) when one was passed in; only fall back to the
                        # face-anchored torso crop when no YOLO box lined up this
                        # cycle (e.g. Person Detection off, or it briefly missed).
                        appearance = (cross_cam_reid.extract_embedding_from_box(frame, person_box)
                                      if person_box is not None else None)
                        if appearance is None:
                            appearance = cross_cam_reid.extract_embedding(frame, face)
                        if appearance is not None:
                            # Same sample always refreshes this visit's own (same-
                            # outfit) short-term signature - see
                            # match_authorized_appearance_best(). Cheap, and this is
                            # a live, confirmed face either way.
                            update_authorized_session_appearance(person_id, appearance)
                            # The long-term, persisted profile (Settings -> Tracking
                            # -> "Clothing Profile Refresh") is only ever taught from
                            # a CLEAN, full-body sample - face confirmed AND the full
                            # upper+lower body actually in view, not a half-body or
                            # headshot crop - and even then only replaces the stored
                            # vector when it's actually due (new outfit, or the
                            # refresh window passed) - see
                            # maybe_refresh_authorized_profile for why this replaced
                            # the old continuous-blending update_authorized_appearance().
                            if _full_body_visible(face, person_box) and in_roi is not False:
                                upper_color, lower_color = None, None
                                if sample_clothes_person is not None and person_box is not None:
                                    try:
                                        color_sample = sample_clothes_person(frame, person_box, face=face)
                                        upper_color = (color_sample.get("upper") or {}).get("name")
                                        lower_color = (color_sample.get("lower") or {}).get("name")
                                    except Exception:
                                        pass
                                saved = maybe_refresh_authorized_profile(
                                    person_id, appearance, camera_id, db=db,
                                    upper_color=upper_color, lower_color=lower_color,
                                    snapshot=_person_snapshot_jpeg(frame, person_box))
                                if saved:
                                    _log_profile_saved_event(camera_id, camera_name, person_id, person_name, db=db,
                                                              label=PROFILE_SAVE_LABELS.get(saved, "Profile Saved"))
                                # New / incomplete outfit: record a 20 s walk (front + back, near + far).
                                maybe_start_auto_walk(camera_id, person_id, person_name, saved, db)
                except Exception as ap_exc:
                    print(f"[AuthorizedReID] Could not update appearance profile for {person_id}: {ap_exc}")
            return event_id
    except (sqlite3.Error, OSError, ValueError) as exc:
        print("[EventLog] Could not record event: {}".format(exc))
    return None


def refine_appearance(event_id, ages, genders, color_samples):
    """Replace single-frame values with values from many frames of the same track.

    * age    -> median of the samples (one frame can be off by 10+ years)
    * gender -> majority vote
    * colour -> weighted vote (vote_colors); frames where the background mask was
                usable count double. One bad frame no longer decides the colour.
    """
    if not event_id or not (ages or color_samples):
        return
    try:
        with sqlite3.connect(DB_PATH, timeout=1) as db:
            row = db.execute("""SELECT age, age_range, gender, upper_color, upper_hex, lower_color, lower_hex
                                FROM person_appearance WHERE event_id=?""", (event_id,)).fetchone()
            if row is None:
                return
            age, age_rng, gender, up, up_hex, low, low_hex = row
            if ages:
                ordered = sorted(int(a) for a in ages)
                n = len(ordered)
                if n >= 6:
                    # Drop the most extreme low/high ages before taking the median,
                    # so a few badly-estimated frames cannot pull the result.
                    cut = max(1, int(n * 0.15))
                    ordered = ordered[cut:n - cut] or ordered
                age = ordered[len(ordered) // 2]
                age_rng = appearance_age_range(age) if appearance_age_range else age_rng
            if genders:
                # Weighted vote. Accepts both ("Male", weight) tuples (current) and plain
                # "Male"/"Female" strings (older callers), so it is backward compatible.
                tally = {}
                for item in genders:
                    if isinstance(item, (tuple, list)):
                        label, weight = item[0], float(item[1])
                    else:
                        label, weight = item, 1.0
                    tally[label] = tally.get(label, 0.0) + weight
                if tally:
                    gender = max(tally, key=tally.get)
            if color_samples and vote_colors is not None:
                v_up, v_up_hex = vote_colors(color_samples, "upper")
                v_low, v_low_hex = vote_colors(color_samples, "lower")
                if v_up:
                    up, up_hex = v_up, v_up_hex
                if v_low:
                    low, low_hex = v_low, v_low_hex
            info = {"gender": gender, "age_range": age_rng, "upper_color": up, "lower_color": low}
            db.execute("""UPDATE person_appearance SET age=?, age_range=?, gender=?, upper_color=?, upper_hex=?,
                              lower_color=?, lower_hex=?, age_samples=?, description=? WHERE event_id=?""",
                       (age, age_rng, gender, up, up_hex, low, low_hex, max(len(ages), len(color_samples)),
                        describe_appearance(info) if describe_appearance else "", event_id))
            db.commit()
    except (sqlite3.Error, TypeError, ValueError) as exc:
        print("[Appearance] Could not refine appearance: {}".format(exc))


def _link_identity_to_bodies(identity_boxes, body_view):
    """Which body-tracker box shows which identity box THIS frame: {identity_index:
    body_index}. A body-sized identity box links by overlap, a face box by sitting in the
    head area of the body. Recomputed every frame from the identity tracks' own boxes -
    a body track ID never carries a name by itself (an ID switch can't hand a name over)."""
    cands = []
    for i, ib in enumerate(identity_boxes):
        ih = max(1.0, ib["y2"] - ib["y1"])
        for j, b in enumerate(body_view):
            bh = max(1.0, b["y2"] - b["y1"])
            if ih >= 0.5 * bh:
                iou = _plain_iou(ib, b)
                if iou >= 0.35:
                    cands.append((1.0 + iou, i, j))
            elif face_in_person is not None:
                try:
                    inside = face_in_person(ib, b) is not None
                except Exception:
                    inside = False
                if inside:
                    cands.append((1.0 + min(1.0, ih / bh), i, j))
    cands.sort(reverse=True)
    links, used_b = {}, set()
    for _, i, j in cands:
        if i in links or j in used_b:
            continue
        links[i] = j
        used_b.add(j)
    return links


def _collect_reid_sample(camera_id, track_id, raw_frame, b, appearance, upper_hex, lower_hex, person_id, face_sim):
    """Labelled Re-ID sample (face = label) for evaluation / training - see reid_dataset.py.
    Only called for a face-confirmed REGISTERED person on a fresh, uncrowded body track."""
    if _reid_collector is None or not person_id or raw_frame is None:
        return
    if not _reid_collector.due(camera_id, track_id):
        return
    try:
        det = b.get("det_box") or [b["x1"], b["y1"], b["x2"], b["y2"]]
        box = {"x1": float(det[0]), "y1": float(det[1]), "x2": float(det[2]), "y2": float(det[3])}
        fh, fw = raw_frame.shape[:2]
        if box["x1"] <= 2 or box["y1"] <= 2 or box["x2"] >= fw - 3 or box["y2"] >= fh - 3:
            return   # body cut by the frame edge: shape / pose / view would be wrong
        shape = None
        if body_shape_extractor is not None and b.get("mask") is not None:
            v_, q_ = body_shape_extractor.extract_shape_vector(dict(box, mask=b["mask"]))
            shape = (v_, q_) if v_ is not None else None
        pose = None
        if pose_estimator is not None:
            pr = pose_estimator.estimate_pose_from_box(raw_frame, box)
            if pr is not None:
                vec, q = (pose_feature_extractor.extract_pose_vector(pr["keypoints"], pr["box_h"])
                          if pose_feature_extractor is not None else (None, None))
                pose = {"keypoints": pr["keypoints"], "vector": vec, "quality": q}   # box-relative px
        with sqlite3.connect(DB_PATH, timeout=2) as db_:
            _reid_collector.collect(db_, person_id=person_id, camera_id=camera_id, track_id=track_id,
                                    frame=raw_frame, box=box, appearance=appearance, shape=shape, pose=pose,
                                    upper_hex=upper_hex, lower_hex=lower_hex,
                                    face_similarity=float(face_sim) if face_sim is not None else None)
    except Exception as exc:
        print(f"[ReIDDataset] sample not saved: {exc}")


def _body_clothes_emb(raw_frame, b):
    """OSNet clothing embedding of a tracked body box (full-res raw frame), or None."""
    if cross_cam_reid is None or raw_frame is None:
        return None
    try:
        h, w = raw_frame.shape[:2]
        box = {"x1": max(0, int(b["x1"])), "y1": max(0, int(b["y1"])),
               "x2": min(w - 1, int(b["x2"])), "y2": min(h - 1, int(b["y2"]))}
        if box["x2"] - box["x1"] < 16 or box["y2"] - box["y1"] < 32:
            return None
        return cross_cam_reid.extract_embedding_from_box(raw_frame, box)
    except Exception:
        return None


def _body_colours(raw_frame, b):
    """(upper, lower) MEASURED colours (hex) of a tracked body box, None where unreadable."""
    if sample_clothes_person is None or raw_frame is None:
        return None, None
    try:
        s_ = sample_clothes_person(raw_frame, {k: b[k] for k in ("x1", "y1", "x2", "y2")})
        if s_.get("night"):
            return None, None   # IR / greyscale: colours mean nothing
        return (s_.get("upper") or {}).get("hex"), (s_.get("lower") or {}).get("hex")
    except Exception:
        return None, None


def _colours_clash(live, stored):
    """True when the shirt OR the trousers are clearly unlike EVERY colour measured on
    that garment while the face proved who it is (stored = ([upper hexes], [lower hexes]))."""
    for a, seen in zip(live or (None, None), stored or ((), ())):
        sim = _hex_sim_any(a, list(seen or ()))
        if sim is not None and sim < TOP_COLOUR_VETO:
            return True
    return False


FACELESS_EVENT_AFTER = 3.0   # s a faceless body is tracked before it gets its own Unknown event


def _one_box_per_person(items):
    """[(item, mode, winner)] with mode "keep" | "duplicate" | "other": a registered person
    (item["pid"]) keeps their name on ONE box only - the highest item["prio"]. Another box
    with the same name overlapping the winner is the same person detected twice
    ("duplicate", not drawn); elsewhere it is somebody else ("other", shown Unknown)."""
    winners = {}
    for it in items:
        if it["pid"] and (it["pid"] not in winners or it["prio"] > winners[it["pid"]]["prio"]):
            winners[it["pid"]] = it
    out = []
    for it in items:
        w_ = winners.get(it["pid"]) if it["pid"] else None
        if w_ is None or w_ is it:
            out.append((it, "keep", w_))
            continue
        bw, bl = w_["b"], it["b"]
        same = _plain_iou(bw, bl) >= 0.30 or (
            body_tracker_mod is not None and body_tracker_mod.same_person_boxes(
                [bl["x1"], bl["y1"], bl["x2"], bl["y2"]], [bw["x1"], bw["y1"], bw["x2"], bw["y2"]]))
        out.append((it, "duplicate" if same else "other", w_))
    return out


_TRACK_STATE_COLOURS = {   # BGR, debug overlay only
    "confirmed": (60, 200, 60), "uncertain": (0, 215, 255), "occluded": (0, 140, 255),
    "lost": (150, 150, 150), "recovered": (230, 200, 40)}


def _draw_track_debug(frame, b, origin):
    """Tracker debug overlay (Settings: Tracker Debug Overlay): state badge + match scores."""
    d = b.get("dbg") or {}
    state = str(b.get("track_state") or "")
    parts = [state.upper()]
    if d.get("conf"):
        parts.append(f"c:{d['conf']}")
    for key, name in (("iou", "iou"), ("md", "md"), ("sim", "sim")):
        if d.get(key) is not None:
            parts.append(f"{name}:{d[key]}")
    parts.append(f"s:{b.get('score', 0):.2f}")
    if d.get("lost_s"):
        parts.append(f"lost:{d['lost_s']}s")
    text = " ".join(parts)
    x, y = int(origin[0]), int(origin[1])
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.rectangle(frame, (x, y), (x + tw + 6, y + th + base + 4), _TRACK_STATE_COLOURS.get(state, (90, 90, 90)), -1)
    cv2.putText(frame, text, (x + 3, y + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_dashed_rect(frame, p1, p2, color, dash=8):
    (x1, y1), (x2, y2) = p1, p2
    for x in range(x1, x2, dash * 2):
        cv2.line(frame, (x, y1), (min(x + dash, x2), y1), color, 1, cv2.LINE_AA)
        cv2.line(frame, (x, y2), (min(x + dash, x2), y2), color, 1, cv2.LINE_AA)
    for y in range(y1, y2, dash * 2):
        cv2.line(frame, (x1, y), (x1, min(y + dash, y2)), color, 1, cv2.LINE_AA)
        cv2.line(frame, (x2, y), (x2, min(y + dash, y2)), color, 1, cv2.LINE_AA)


def _identity_color_label(box, recognition_on):
    name = str(box.get("recognized_name", "Unknown"))
    status = str(box.get("recognized_status", "Unknown")).strip().lower()
    if not recognition_on:
        return (144, 238, 144), ""
    if status == "blocked":
        return (0, 0, 255), "Blocked"
    if name.lower() == "unknown" or status in ("unknown", "not found", ""):
        return (0, 165, 255), "Unknown"
    if status == "candidate":
        return (0, 215, 255), f"Candidate: {name}?"   # yellow - clothes say so, no face has confirmed it
    pid = str(box.get("recognized_id", "")).strip()
    return (0, 200, 0), (f"{name} ({pid})" if pid else name)


def _camera_worker_loop(worker):
    """One processing session for a camera, run inside its CameraWorker thread.

    This is the former per-browser /camera-stream generator. It now runs once per
    camera in the background: RTSP read/decode, face detection, recognition,
    anti-spoofing, tracking, IN/OUT counting, event logging and ESP32 output all
    happen here whether or not any dashboard is open. Browsers only receive the
    finished JPEG frames through worker.publish().
    """
    camera_id = worker.camera_id
    camera = {"name": worker.name}
    rtsp_url = worker.rtsp_url

    def read_runtime_config():
        try:
            with sqlite3.connect(DB_PATH, timeout=1) as settings_db:
                current = dict(settings_db.execute(
                    "SELECT setting_key, setting_value FROM app_settings"
                ).fetchall())
                # Per-camera overrides win over the global defaults for this worker's camera.
                try:
                    overrides = settings_db.execute(
                        "SELECT setting_key, setting_value FROM camera_settings WHERE camera_id=?",
                        (camera_id,)
                    ).fetchall()
                    for k, v in overrides:
                        if k in PER_CAMERA_KEYS:
                            current[k] = v
                except sqlite3.Error:
                    pass
                roi_row = settings_db.execute(
                    "SELECT points_json FROM camera_rois WHERE camera_id=?", (camera_id,)
                ).fetchone()
                try:
                    line_row = settings_db.execute(
                        "SELECT line_in_json, line_out_json FROM camera_lines WHERE camera_id=?", (camera_id,)
                    ).fetchone()
                except sqlite3.Error:
                    line_row = None
            roi = json.loads(roi_row[0] or "[]") if roi_row else []
            return current, roi, _parse_count_lines(line_row)
        except (sqlite3.Error, ValueError, TypeError):
            return {"face_detection": "0", "confidence": "0.40",
                    "detection_area": "ROI Only", "min_person_size": "50"}, [], None

    def run():
        cap = None
        frame_index = 0
        cached_at = 0.0
        last_output_at = 0.0
        # Cap browser MJPEG output to reduce JPEG encoding and network load.
        # Camera reads, tracking, event recording and scheduled inference continue normally.
        output_interval = 1.0 / 15.0
        detect_interval = 1.0 / DETECTION_FPS
        last_detect_at = 0.0
        last_dup_merge_at = 0.0
        current_settings, roi_points = {}, []
        last_detections = []
        last_area_mode = "ROI Only"
        # Per-stream lightweight tracker. Coordinates are smoothed every output frame,
        # not only when the detector runs, to reduce visible bounding-box jumps.
        tracks = []
        next_track_id = 1
        # True on detection cycles where the head-crop search could run (YOLO ran).
        # A face found only in head crops is not "missed" on cycles where it was not searched.
        head_crop_state = {"ran": False}
        # Rate-limited OSNet/Re-ID diagnostics (see update_tracks' faceless-bridging
        # block) - prints at most once every REID_DIAG_INTERVAL seconds per camera,
        # so turning this on costs nothing once it has told you what you need.
        reid_diag = {"last_at": 0.0}
        count_lines = None      # {'IN': line, 'OUT': line} for this camera, or None
        line_orphans = []       # pending crossings from recently lost tracks
        identity_orphans = []   # recently-lost tracks' confirmed identities (see IDENTITY_ORPHAN_SECONDS)
        # Background model of the fixed camera view (appearance colours). Pixels that
        # match the empty scene (wall/floor) are ignored when reading clothes colour.
        bg_model = None
        appearance_cycle = 0
        # YOLO person detections in full-frame coordinates (for drawing), refreshed at person_fps.
        people_full = []
        people_all = []   # every person box, before the Tracking Area filter (face->body linking)
        last_people_at = 0.0
        body_trk = None   # body_tracker.BodyTracker for this camera (tracker_engine = kalman)
        body_identity = {}   # body track id -> {"name","id","t"}: last face-confirmed AUTHORIZED person on that body
        body_cross = {}      # body track id -> IN/OUT line state + identity at crossing time (see the body-box loop)
        cross_state = {"body": False}   # True while body boxes drive IN/OUT (face-track crossings then off)
        polygon = None    # ROI polygon of the latest detection cycle (also read when drawing)
        # {id(person_dict): (bgr_color, label)} for the faceless people_full boxes this
        # cycle, filled in by update_tracks() when "Track People Without Faces" is ON -
        # keyed by object identity since it only needs to last one drawing pass.
        faceless_display = {}

        def line_counting_active():
            """Crossings are checked when IN/OUT counting or Access History is ON."""
            return (count_lines is not None
                    and current_settings.get("face_detection", "1") == "1"
                    and (current_settings.get("line_counting", "0") == "1"
                         or current_settings.get("access_history", "0") == "1"))

        def handle_crossing(direction, tr):
            if current_settings.get("line_counting", "0") == "1":
                record_line_crossing(camera_id, camera["name"], direction, tr)
            if current_settings.get("access_history", "0") == "1":
                try:
                    record_access_history(camera_id, camera["name"], direction, tr, frame)
                except Exception as history_exc:
                    print(f"[AccessHistory] Could not record crossing: {history_exc}")

        def process_line_crossing(tr, prev_pt, new_pt):
            """Check whether this track's movement crossed the IN/OUT lines."""
            height, width = frame.shape[:2]
            hits = []
            for line_name in ("IN", "OUT"):
                ln = count_lines[line_name]
                a = (ln["x1"] * width, ln["y1"] * height)
                b = (ln["x2"] * width, ln["y2"] * height)
                t = _segment_cross_t(prev_pt, new_pt, a, b)
                if t is not None:
                    hits.append((t, line_name))
            hits.sort()
            now_mono = time.monotonic()
            for _, line_name in hits:
                pending = tr.get("line_pending")
                if pending and now_mono - tr.get("line_pending_at", 0.0) > LINE_PENDING_TIMEOUT_SECONDS:
                    pending = None
                if pending and pending != line_name:
                    # IN line first -> OUT line = IN.  OUT line first -> IN line = OUT.
                    handle_crossing(pending, tr)
                    tr["line_pending"] = None
                    tr["line_pending_at"] = 0.0
                else:
                    tr["line_pending"] = line_name
                    tr["line_pending_at"] = now_mono

        def box_iou(a, b):
            ax1, ay1, ax2, ay2 = (a["x1"], a["y1"], a["x2"], a["y2"])
            bx1, by1, bx2, by2 = (b["x1"], b["y1"], b["x2"], b["y2"])
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
            area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
            union = area_a + area_b - inter
            return inter / union if union > 0 else 0.0

        def add_age_sample(tr, det):
            """Collect age / gender / colour samples per track; refine the event at 5, 15 and 30.

            Samples are also collected while the track is still pending (before its
            event exists), so the event starts with several frames of data.
            """
            ages, genders, colours = tr.setdefault("ages", []), tr.setdefault("genders", []), tr.setdefault("color_samples", [])
            before = max(len(ages), len(colours))
            if det.get("age") is not None and len(ages) < 30:
                try:
                    fw = max(1.0, float(det["x2"]) - float(det["x1"]))
                    fh = max(1.0, float(det["y2"]) - float(det["y1"]))
                except (TypeError, ValueError, KeyError):
                    fw = fh = 50.0
                face_px = max(fw, fh)
                frontal = _frontal_score(det)
                score = max(0.2, float(det.get("score", 0.5)))
                # Age: large, roughly frontal faces only. Small or turned-away faces
                # give wildly wrong ages and would skew the median.
                if face_px >= AGE_MIN_FACE_PX and frontal >= FRONTAL_MIN:
                    try:
                        ages.append(int(round(float(det["age"]))))
                    except (TypeError, ValueError):
                        pass
                gender = str(det.get("gender") or "").upper()
                if gender in ("M", "F") and face_px >= GENDER_MIN_FACE_PX and frontal >= FRONTAL_MIN:
                    # Weight each gender vote by face area, detector score AND how frontal
                    # the face is. A large, sharp, straight-on face is far more reliable
                    # for male/female than a small or turned-away one. The winner is the
                    # heaviest side, not a plain head-count.
                    weight = (fw * fh) ** 0.5 * score * frontal
                    genders.append(("Male" if gender == "M" else "Female", weight))
            sample = det.get("color_sample")
            if sample and (sample.get("upper") or sample.get("lower")) and len(colours) < 30:
                colours.append(sample)
            after = max(len(ages), len(colours))
            if tr.get("event_id") and after != before and after in (5, 15, 30):
                refine_appearance(tr["event_id"], list(ages), list(genders), list(colours))

        def confirm_seconds():
            value = str(current_settings.get("event_confirm_seconds", "2"))
            return float(value) if value in EVENT_CONFIRM_CHOICES else 2.0

        def relog_seconds():
            value = str(current_settings.get("event_relog_seconds", "10"))
            return float(value) if value in EVENT_RELOG_CHOICES else 10.0

        def start_pending(tr):
            """Wait before logging: collect the best frame and identity votes first."""
            tr["pending"] = {"since": time.monotonic(), "samples": 0, "votes": {},
                             "decisive": 0, "uncertain": 0,
                             "best_q": -1.0, "best_det": None, "best_frame": None}

        def consider_sample(tr, det):
            pending = tr.get("pending")
            if not pending:
                return
            pending["samples"] += 1
            quality = float(det.get("quality", 0.0))
            key = (str(det.get("recognized_name") or "Unknown"), str(det.get("recognized_id") or ""),
                   str(det.get("recognized_status") or "Unknown"))
            # Identity vote, weighted by frame quality (a clear frame counts more) and by
            # source (an enlarged head-crop face counts less). An "uncertain" frame - just
            # below the recognition threshold - does not vote at all, so a household member
            # seen far away is not out-voted by blurry "Unknown" frames.
            if distant_faces is None or distant_faces.is_decisive(det):
                weight = distant_faces.vote_weight(det, quality) if distant_faces is not None else max(0.1, quality)
                pending["votes"][key] = pending["votes"].get(key, 0.0) + weight
                pending["decisive"] = pending.get("decisive", 0) + 1
            else:
                pending["uncertain"] = pending.get("uncertain", 0) + 1
            if quality > pending["best_q"]:
                pending["best_q"] = quality
                pending["best_det"] = dict(det)
                pending["best_frame"] = frame.copy()
                # This face's own body box at the SAME moment as best_frame, so the
                # event's clothing sample / this-visit profile uses the full-body
                # framing that tracking-area matching compares against later.
                pending["best_person_box"] = _person_box_for_face(det, people_all)

        def flush_pending_events(reason):
            """Log pending events that already have enough frames (camera lost / worker stopping)."""
            for tr in tracks:
                pending = tr.get("pending")
                if not pending:
                    continue
                if pending["samples"] >= EVENT_MIN_SAMPLES_ON_EXIT:
                    try:
                        finalize_pending(tr)
                        print(f"[EventLog] Camera {camera_id}: pending event saved ({reason}).")
                    except Exception as exc:
                        print(f"[EventLog] Could not save pending event: {exc}")
                else:
                    tr.pop("pending", None)

        def finalize_pending(tr):
            """Log one event using the best frame and the winning identity."""
            pending = tr.pop("pending", None)
            if not pending or pending["best_det"] is None:
                return
            votes = pending["votes"]
            total = sum(votes.values()) or 1.0
            known = {k: v for k, v in votes.items() if k[0].strip().lower() not in ("", "unknown", "none", "null")}
            # A known identity wins when it has at least 30% of the (quality-weighted) votes:
            # far / blurred frames are often "Unknown" before the face is clear.
            if known and max(known.values()) >= 0.30 * total:
                key = max(known, key=known.get)
            else:
                key = ("Unknown", "", "Unknown")
            if tr.get("logged_key") == key:
                return  # same identity as the event already logged for this track
            det = dict(pending["best_det"])
            det["recognized_name"], det["recognized_id"], det["recognized_status"] = key
            if key[0] == "Unknown":
                # Same temporary U-ID as Access History, so one unknown visitor = one ID everywhere.
                code = tr.get("unknown_code")
                embedding = det.get("embedding") if det.get("embedding") is not None else tr.get("embedding")
                if not code and embedding is not None:
                    try:
                        with sqlite3.connect(DB_PATH, timeout=2) as code_db:
                            code = assign_unknown_code(code_db, embedding, tr.get("appearance"), camera_id, camera["name"])
                            code_db.commit()
                        tr["unknown_code"] = code
                    except sqlite3.Error as exc:
                        print(f"[EventLog] Could not assign unknown ID: {exc}")
                if code:
                    det["recognized_id"] = code
            event_id = record_recognition_event(
                camera_id, camera["name"], det, pending["best_frame"],
                person_box=pending.get("best_person_box"),
                in_roi=_roi_contains_point(polygon, (det["x1"] + det["x2"]) / 2, (det["y1"] + det["y2"]) / 2))
            if event_id:
                tr["event_id"], tr["logged_key"] = event_id, key
                tr["last_logged_at"] = time.monotonic()
                if tr.get("ages") or tr.get("color_samples"):
                    refine_appearance(event_id, list(tr.get("ages", [])), list(tr.get("genders", [])),
                                      list(tr.get("color_samples", [])))

        def update_tracks(detections, faceless_people=None):
            nonlocal tracks, next_track_id, line_orphans, identity_orphans, faceless_display, last_dup_merge_at
            faceless_people = faceless_people or []
            faceless_display = {}
            person_appearance, used_faceless = {}, set()
            # Match using predicted/target box and center distance as well as IoU.
            # This avoids losing a face when it moves far between detector frames.
            pairs = []
            for ti, tr in enumerate(tracks):
                old = {k: tr.get("target_" + k, tr[k]) for k in ("x1", "y1", "x2", "y2")}
                ocx, ocy = (old["x1"] + old["x2"]) / 2, (old["y1"] + old["y2"]) / 2
                ow, oh = max(1.0, old["x2"] - old["x1"]), max(1.0, old["y2"] - old["y1"])
                tr_status_l = str(tr.get("recognized_status") or "").strip().lower()
                tr_rid = str(tr.get("recognized_id") or "").strip() if tr_status_l not in ("", "unknown") else ""
                tr_on_body = tr.get("on_body") or _is_body_sourced_track(tr)
                for di, det in enumerate(detections):
                    # TRACK LOCK 1: a face clearly recognised as a DIFFERENT registered
                    # person can never take over this track's box - that is another
                    # person walking past, not this one. It gets/keeps its own track.
                    det_rid = (str(det.get("recognized_id") or "").strip()
                               if det.get("recognized_band", "known") == "known" else "")
                    if tr_rid and det_rid and det_rid != tr_rid:
                        continue
                    # TRACK LOCK 3: an Authorized / Blocked track never takes a CLEARLY UNKNOWN face
                    # that is not its own (an Unknown person walking up close): that face gets its own
                    # track, so the registered person's box / name don't switch to the stranger.
                    if (tr_rid and det.get("recognized_band") == "unknown" and distant_faces is not None
                            and tr.get("embedding") is not None and det.get("embedding") is not None
                            and not distant_faces._same_face(det.get("embedding"), tr.get("embedding"))):
                        continue
                    dw, dh = max(1.0, det["x2"] - det["x1"]), max(1.0, det["y2"] - det["y1"])
                    if tr_on_body:
                        # TRACK LOCK 2: this track is following a BODY box (face hidden), so
                        # max(box sizes) * 1.8 would let any face within ~2 body-heights
                        # capture it. A face may only rejoin it when it sits at the top of
                        # that body, where this person's own head is.
                        if face_in_person is not None and face_in_person(det, old) is None:
                            continue
                    iou = box_iou(old, det)
                    dcx, dcy = (det["x1"] + det["x2"]) / 2, (det["y1"] + det["y2"]) / 2
                    distance = ((dcx - ocx) ** 2 + (dcy - ocy) ** 2) ** 0.5
                    limit = (max(ow, oh, dw, dh) if not tr_on_body else max(oh * 0.6, dw, dh)) * 1.8
                    if iou >= 0.05 or distance <= limit:
                        # Favor overlap but allow fast-moving faces to match by center distance.
                        score = iou + max(0.0, 1.0 - distance / max(1.0, limit)) * 0.35
                        pairs.append((score, ti, di))
            pairs.sort(reverse=True)
            used_tracks, used_dets = set(), set()
            for score, ti, di in pairs:
                if ti in used_tracks or di in used_dets:
                    continue
                tr, det = tracks[ti], detections[di]
                # _person_box_for_face() is an O(n) linear scan over people_full; this same
                # det/people_full pair can be needed below in two places in the same cycle
                # (an identity-change event log, and the OSNet-appearance extraction) - cache
                # it once per det instead of re-scanning twice for an identical result.
                _person_box_cache = {"done": False, "value": None}
                def _cached_person_box_for_det():
                    if not _person_box_cache["done"]:
                        _person_box_cache["value"] = _person_box_for_face(det, people_all)
                        _person_box_cache["done"] = True
                    return _person_box_cache["value"]
                # Faster target response for large movements; displayed box remains interpolated.
                oldcx = (tr.get("target_x1", tr["x1"]) + tr.get("target_x2", tr["x2"])) / 2
                oldcy = (tr.get("target_y1", tr["y1"]) + tr.get("target_y2", tr["y2"])) / 2
                newcx, newcy = (det["x1"] + det["x2"]) / 2, (det["y1"] + det["y2"]) / 2
                movement = ((newcx - oldcx) ** 2 + (newcy - oldcy) ** 2) ** 0.5
                box_size = max(1.0, det["x2"] - det["x1"], det["y2"] - det["y1"])
                target_alpha = 1.0  # Keep the target on the newest detector result; smooth only the displayed box.
                for key in ("x1", "y1", "x2", "y2"):
                    tr["target_" + key] = (1.0 - target_alpha) * tr.get("target_" + key, tr[key]) + target_alpha * float(det[key])
                tr["score"] = float(det.get("score", tr.get("score", 0.0)))
                tr["liveness"] = det.get("liveness", tr.get("liveness", "UNKNOWN"))
                tr["live_score"] = float(det.get("live_score", tr.get("live_score", 0.0)))
                tr["print_score"] = float(det.get("print_score", tr.get("print_score", 0.0)))
                tr["replay_score"] = float(det.get("replay_score", tr.get("replay_score", 0.0)))
                # Weak evidence (an "uncertain" frame, or an enlarged head-crop face that came out
                # Unknown) cannot overwrite a name this track has already earned.
                hold_identity = distant_faces is not None and distant_faces.holds_identity(det, tr)
                if (not hold_identity and "recognized_name" in det
                        and str(tr.get("recognized_status") or "").strip().lower() == "authorized"
                        and str(det.get("recognized_status") or "Unknown").strip().lower() in ("unknown", "not found", "")):
                    hold_identity = _covered_face_holds_track(det, tr, frame, _cached_person_box_for_det())
                if "recognized_name" in det and not hold_identity:
                    previous_status = str(tr.get("recognized_status", "Unknown")).strip().lower()
                    previous_name = str(tr.get("recognized_name", "Unknown")).strip().lower()
                    new_status = str(det.get("recognized_status", "Unknown")).strip().lower()
                    new_name = str(det.get("recognized_name", "Unknown")).strip().lower()
                    tr["recognized_name"] = det.get("recognized_name", "Unknown")
                    tr["recognized_id"] = det.get("recognized_id", "")
                    tr["recognized_status"] = det.get("recognized_status", "Unknown")
                    tr["recognized_similarity"] = float(det.get("recognized_similarity", 0.0))
                    # Log a second event when the same tracked face changes identity/status
                    # (e.g. face covered => Unauthorized/Unknown, then uncovered => Authorized).
                    if (new_status != previous_status or new_name != previous_name) and (new_status or new_name):
                        if confirm_seconds() <= 0:
                            new_event = record_recognition_event(
                                camera_id, camera["name"], det, frame,
                                person_box=_cached_person_box_for_det(),
                                in_roi=_roi_contains_point(polygon, (det["x1"] + det["x2"]) / 2, (det["y1"] + det["y2"]) / 2))
                            if new_event:
                                tr["event_id"], tr["ages"], tr["genders"], tr["color_samples"] = new_event, [], [], []
                                tr["last_logged_at"] = time.monotonic()
                        elif not tr.get("pending") and current_settings.get("face_recognition", "1") == "1":
                            # Identity changed: confirm it over the next frames instead of logging at once.
                            start_pending(tr)
                consider_sample(tr, det)
                add_age_sample(tr, det)
                tr["missed"] = 0
                tr["on_body"] = False  # following its face again
                tr["source"] = det.get("source", "main")
                tr["last_hit"] = time.monotonic()
                tr["last_verified_hit"] = tr["last_hit"]  # genuine evidence (a face match) this cycle
                if not (hold_identity and str(det.get("recognized_status") or "Unknown").strip().lower()
                        in ("unknown", "not found", "")):
                    tr["face_seen_at"] = tr["last_hit"]   # opens the turn-around hold (FACE_TURN_HOLD_SECONDS)
                if det.get("embedding") is not None:
                    tr["embedding"] = det.get("embedding")  # latest face vector (Access History unknown IDs)
                    # Only spend the OSNet inference when something that actually needs it
                    # is ON - OFF for both means zero extra CPU, not "computed but ignored".
                    # authorized_body_reid alone (cross_cam_reid OFF) must still accumulate
                    # tr["appearance"] here, or an authorized person's track can never be
                    # bridged onto their own faceless body a moment later (see use_faceless
                    # below) and instead has to wait for a brand-new body_reid track -
                    # exactly the gap that showed up as a flash of "Unknown".
                    now_app = time.monotonic()
                    if (cross_cam_reid is not None and (current_settings.get("cross_cam_reid", "1") == "1"
                                                         or current_settings.get("authorized_body_reid", "1") == "1")
                            and (tr.get("appearance") is None
                                 or now_app - tr.get("appearance_updated_at", 0.0) >= APPEARANCE_UPDATE_INTERVAL)):
                        try:
                            # Same framing as the faceless bridging query vector below
                            # (full YOLO person box) when one lines up this cycle, so a
                            # track's appearance isn't built from a different crop while
                            # its face is visible than while it's gone.
                            person_box = _cached_person_box_for_det()
                            # In a group (box overlaps a neighbour, or no clear body for
                            # this face) the crop holds other people's clothing. Once this
                            # track already has a clean appearance, keep it rather than
                            # blending a neighbour in - that drift is what later made the
                            # green box follow the wrong person when the face turned away.
                            clean_box = person_box is not None and not person_box.get("crowded")
                            if clean_box:
                                # Face-confirmed AND an uncrowded body: the best moment to
                                # learn this track's own shape/pose for the track lock.
                                _learn_track_body_features(tr, person_box, frame, with_pose=True)
                            if not clean_box and tr.get("appearance") is not None:
                                appearance = None
                            else:
                                appearance = (cross_cam_reid.extract_embedding_from_box(frame, person_box)
                                              if person_box is not None else None)
                                if appearance is None:
                                    appearance = cross_cam_reid.extract_embedding(frame, det)
                            if appearance is not None and clean_box and tr.pop("appearance_crowded", False):
                                tr["appearance"] = appearance  # first clean view replaces a crowded start
                            elif appearance is not None:
                                tr["appearance"] = cross_cam_reid.blend_embeddings(tr.get("appearance"), appearance)
                                tr["appearance_updated_at"] = now_app
                                # Continuous profile learning (see _learn_profile_continuously):
                                # reuses this exact freshly-extracted sample, so turning this on
                                # costs no extra OSNet inference - a clean face+top+bottom view is
                                # checked and saved the instant one is actually extracted, not only
                                # at the discrete moments an event happens to be (re)logged.
                                if "recognized_name" in det:
                                    _learn_profile_continuously(camera_id, det, person_box, polygon, appearance,
                                                                 frame=frame, camera_name=camera["name"])
                        except Exception:
                            pass  # clothing-appearance signal is a bonus, never worth losing the track over
                if line_counting_active() and not cross_state["body"]:
                    try:
                        process_line_crossing(tr, (oldcx, oldcy), (newcx, newcy))
                    except Exception as line_exc:
                        print(f"[LineCount] Crossing check failed: {line_exc}")
                used_tracks.add(ti)
                used_dets.add(di)
            # Faceless continuity (OSNet): a track that just lost its face (turned away,
            # hood, mask) is bridged onto a same-camera person box with no face of its
            # own, using body/clothing similarity plus position. Position alone is too
            # weak once the face is gone (two people can cross paths); appearance alone
            # is too weak to ever assign a NEW identity. So this only ever keeps an
            # EXISTING track's box moving - it never creates a track, never changes a
            # name, and never touches Access History (that still needs a face).
            use_faceless = (cross_cam_reid is not None and faceless_people
                             and current_settings.get("person_detection", "0") == "1"
                             and (current_settings.get("cross_cam_reid", "1") == "1"
                                  or current_settings.get("authorized_body_reid", "1") == "1"))
            min_sim = body_match_threshold(current_settings.get("body_match_threshold"))
            authorized_reid_on = cross_cam_reid is not None and current_settings.get("authorized_body_reid", "1") == "1"
            auth_threshold = authorized_body_reid_threshold(current_settings.get("authorized_body_reid_threshold"))
            if use_faceless:
                person_appearance = {}
                extraction_ok = 0
                for pi, person in enumerate(faceless_people):
                    try:
                        person_appearance[pi] = cross_cam_reid.extract_embedding_from_box(frame, person)
                    except Exception:
                        person_appearance[pi] = None
                    if person_appearance[pi] is not None:
                        extraction_ok += 1
                # Lightweight stand-in for the full identity_holder_ti/claimed_identity_ids
                # exclusivity guard built further below (after this faceless/body_reid
                # continuity pass runs) - needed here too so a BODY_REID_RETRY_SECONDS
                # promotion (see below) never claims an identity some OTHER track already
                # holds this very cycle. Same two criteria: a truthy recognized_id with a
                # non-Unknown status. Grown in place as a promotion claims an identity.
                _cycle_claimed_ids = {str(t.get("recognized_id") or "").strip() for t in tracks
                                       if str(t.get("recognized_id") or "").strip()
                                       and str(t.get("recognized_status") or "").strip().lower() not in ("", "unknown")}
                fpairs = []
                # (ti, pi) pairs added by the low-similarity "keep a confirmed identity"
                # fallback below. They may keep the box moving, but they are NOT evidence
                # that this is the same person: they never refresh last_verified_hit (so
                # POSITION_ONLY_BRIDGE_SECONDS really expires) and never blend the
                # candidate's clothing into the track's appearance (so a wrong body
                # can't slowly become "the" appearance and be matched from then on).
                weak_fpairs = set()
                # (ti, pi) pairs accepted by the turn-around hold (FACE_TURN_HOLD_SECONDS):
                # the face-confirmed person turned away - store this sample as the track's
                # back view instead of blending it into the front one.
                turn_pairs = set()
                cycle_t = time.monotonic()  # one value per cycle: _naming_retry_ok rate limit
                _fb_centers = [((t2.get("target_x1", t2["x1"]) + t2.get("target_x2", t2["x2"])) / 2,
                                (t2.get("target_y1", t2["y1"]) + t2.get("target_y2", t2["y2"])) / 2)
                               for t2 in tracks]
                bridge_candidates = 0
                best_seen_sim = 0.0  # best similarity found this cycle, even if below min_sim - diagnostic only
                for ti, tr in enumerate(tracks):
                    if ti in used_tracks or tr.get("appearance") is None:
                        continue
                    bridge_candidates += 1
                    old = {k: tr.get("target_" + k, tr[k]) for k in ("x1", "y1", "x2", "y2")}
                    ocx, ocy = (old["x1"] + old["x2"]) / 2, (old["y1"] + old["y2"]) / 2
                    ow, oh = max(1.0, old["x2"] - old["x1"]), max(1.0, old["y2"] - old["y1"])
                    for pi, person in enumerate(faceless_people):
                        appearance = person_appearance.get(pi)
                        if appearance is None:
                            continue
                        pcx, pcy = (person["x1"] + person["x2"]) / 2, (person["y1"] + person["y2"]) / 2
                        pw, ph = max(1.0, person["x2"] - person["x1"]), max(1.0, person["y2"] - person["y1"])
                        distance = ((pcx - ocx) ** 2 + (pcy - ocy) ** 2) ** 0.5
                        if distance > max(ow, oh, pw, ph) * 1.8:
                            continue
                        if _is_track_jump(ti, tr, old, person, tracks):
                            continue  # not this track's body - see _is_track_jump
                        sim = _track_view_sim(tr, appearance)
                        best_seen_sim = max(best_seen_sim, sim)
                        if sim >= min_sim:
                            fpairs.append((sim, ti, pi))
                            continue
                        # A turn happens on the spot: the body must still sit on the track's own
                        # box (not a neighbour a step away), with no unregistered face of its own,
                        # and not while the track is walking out at the frame edge.
                        turned_in_place = (box_iou(old, person) >= 0.45 and 0.7 <= ph / oh <= 1.4
                                           and not person.get("face_unknown")
                                           and not _box_at_frame_edge(old, frame))
                        if turned_in_place and _face_turn_ok(tr, person, sim):
                            # Face confirmed seconds ago, now turned away. Accept only if this is
                            # the ONLY body around the spot and no other tracked person is closer.
                            radius = max(ow, oh) * 1.8
                            others_near = any(
                                pj != pi and (((p2["x1"] + p2["x2"]) / 2 - ocx) ** 2
                                              + ((p2["y1"] + p2["y2"]) / 2 - ocy) ** 2) ** 0.5 <= radius
                                for pj, p2 in enumerate(faceless_people))
                            other_d = min((((pcx - ox) ** 2 + (pcy - oy) ** 2) ** 0.5
                                           for tj, (ox, oy) in enumerate(_fb_centers) if tj != ti),
                                          default=float("inf"))
                            if not others_near and other_d >= distance:
                                fpairs.append((sim, ti, pi))
                                turn_pairs.add((ti, pi))
                                continue
                        if authorized_reid_on:
                            has_id = bool(str(tr.get("recognized_id") or "").strip())
                            still_retrying = (not has_id) and _naming_retry_ok(tr, cycle_t)
                            if not has_id and not still_retrying:
                                continue
                            if person.get("crowded"):
                                continue  # crop includes neighbours: the gallery can't vouch for it
                            # This quick per-track check only compares against THIS visit's
                            # own (possibly short, noisy) appearance sample. An already-
                            # registered person also has their full historical profile
                            # (many more samples - see update_authorized_appearance), so
                            # give that a second chance before giving up on this track and
                            # falling through to "create a brand-new body_reid track"
                            # below, which is what caused the box to drop/flash Unknown
                            # for a frame and restart its smoothing from scratch.
                            matched_auth = match_authorized_appearance_verified(
                                appearance, auth_threshold, frame=frame, person_box=person,
                                camera_id=camera_id, current_settings=current_settings,
                                for_naming=not has_id)  # naming an Unknown track: visit-only + stranger check
                            if not has_id:
                                vote_ok = _vote_authorized(tr, matched_auth)
                                if matched_auth is not None and not vote_ok:
                                    # Matches, but hasn't won enough separate times yet: keep
                                    # following this body as Unknown; no name until it has.
                                    fpairs.append((sim, ti, pi))
                                    continue
                            if matched_auth is None:
                                if has_id:
                                    # "Face area eken tracking area ekata gihin authorized
                                    # widiyata yana aya, mada welawakin Unknown box ekak
                                    # widiyata penila giya identity eka nathi wenawa" - this
                                    # track is ALREADY a confirmed registered identity, and
                                    # the distance gate just above already established this
                                    # faceless box is the closest one to where it just was
                                    # (same continuous physical track, not a new person). One
                                    # noisy cycle (motion blur, a brief pose/angle change, a
                                    # transient colour misread) re-verifying against the
                                    # gallery should never be enough, by itself, to drop an
                                    # already-confirmed identity and spawn a brand-new
                                    # Unknown/B-code box for the SAME person one frame later.
                                    # Keep riding this track's own position continuity at a
                                    # low, non-competing score (sim, which is already below
                                    # min_sim) - any genuinely BETTER match this cycle (a
                                    # real re-id/gallery hit, higher sim) still wins the sort
                                    # below; this is purely a fallback against losing the
                                    # identity outright while the box never actually left.
                                    #
                                    # Guards (an unknown person stepping in next to / in place
                                    # of an authorized one used to inherit the green box here):
                                    #  - only within POSITION_ONLY_BRIDGE_SECONDS of the last
                                    #    REAL evidence (face or a genuine appearance match);
                                    #  - clothing must still clear the same sanity floor the
                                    #    position-only bridge uses;
                                    #  - the body must not sit closer to another tracked person.
                                    recent = time.monotonic() - tr.get("last_verified_hit", 0.0) <= POSITION_ONLY_BRIDGE_SECONDS
                                    other_d = min((((pcx - ox) ** 2 + (pcy - oy) ** 2) ** 0.5
                                                   for tj, (ox, oy) in enumerate(_fb_centers) if tj != ti),
                                                  default=float("inf"))
                                    if (recent and _handoff_ok(tr, person, sim, frame) and other_d >= distance
                                            and not person.get("crowded")):
                                        fpairs.append((sim, ti, pi))
                                        weak_fpairs.add((ti, pi))
                                continue
                            if has_id:
                                if matched_auth["person_id"] == tr.get("recognized_id"):
                                    fpairs.append((max(sim, matched_auth["similarity"]), ti, pi))
                                    if (matched_auth.get("promoted")
                                            and str(tr.get("recognized_status") or "").strip().lower() == "candidate"):
                                        tr["recognized_status"] = "Authorized"   # strong evidence has built up since it was named
                            elif (matched_auth["person_id"] not in _cycle_claimed_ids
                                  and matched_auth["person_id"] not in tr.get("coexisted_with", ())):
                                # BODY_REID_RETRY_SECONDS multi-frame consistency check: this
                                # track was created Unknown/B-code because its FIRST sample
                                # missed the threshold, but a LATER sample (this cycle) clears
                                # it against the registered gallery - promote it to its real
                                # identity instead of staying Unknown for the rest of the visit.
                                tr["recognized_name"] = matched_auth["name"]
                                tr["recognized_id"] = matched_auth["person_id"]
                                tr["recognized_status"] = matched_auth["status"]
                                tr["recognized_similarity"] = float(matched_auth["similarity"])
                                tr.pop("body_reid_retry_until", None)
                                tr.pop("body_code", None)
                                _cycle_claimed_ids.add(matched_auth["person_id"])
                                record_global_sighting(matched_auth["person_id"], "known", matched_auth["name"],
                                                        camera_id, camera["name"])
                                if current_settings.get("face_recognition", "1") == "1":
                                    promo_det = dict(tr, match_source="body_reid", quality=0.5, recognized_band="known")
                                    if confirm_seconds() <= 0:
                                        tr["event_id"] = record_recognition_event(camera_id, camera["name"], promo_det, frame)
                                        tr["logged_key"] = (matched_auth["name"], matched_auth["person_id"], matched_auth["status"])
                                        tr["last_logged_at"] = time.monotonic()
                                    else:
                                        start_pending(tr)
                                        consider_sample(tr, promo_det)
                                fpairs.append((max(sim, matched_auth["similarity"]), ti, pi))
                fpairs = _track_lock_filter(fpairs, tracks, faceless_people, person_appearance, frame, current_settings)
                fpairs.sort(reverse=True, key=lambda p: p[0])
                used_faceless = set()
                body_tracking_on = current_settings.get("body_tracking", "0") == "1"
                for sim, ti, pi in fpairs:
                    if ti in used_tracks or pi in used_faceless:
                        continue
                    tr, person = tracks[ti], faceless_people[pi]
                    for key in ("x1", "y1", "x2", "y2"):
                        tr["target_" + key] = float(person[key])
                    tr["on_body"] = True
                    weak_pair = (ti, pi) in weak_fpairs
                    if (ti, pi) in turn_pairs:
                        _take_turned_view(tr, person, person_appearance[pi], frame, camera_id, current_settings)
                    elif not weak_pair:
                        _track_absorb_view(tr, person_appearance[pi])
                        _learn_track_body_features(tr, person, frame)  # shape only; clean views only
                    if not weak_pair:
                        try:
                            _maybe_save_back_view(tr, person, person_appearance[pi], frame, camera_id,
                                                  camera["name"], current_settings)
                        except Exception as bv_exc:
                            print(f"[BackView] skipped: {bv_exc}")
                    tr["missed"] = 0
                    tr["last_hit"] = time.monotonic()
                    if not weak_pair:
                        tr["last_verified_hit"] = tr["last_hit"]  # genuine evidence: an actual OSNet appearance match
                        if str(tr.get("recognized_status") or "").strip().lower() not in ("", "unknown"):
                            touch_authorized_session(str(tr.get("recognized_id") or "").strip(),
                                                     tr.get("appearance"))
                    used_tracks.add(ti)
                    used_faceless.add(pi)
                    # BODY_REID_RETRY_SECONDS multi-frame consistency check: this track
                    # bridged by ordinary position/appearance continuity above (that only
                    # compares against ITS OWN earlier sample, so it almost always
                    # succeeds for the same person standing in roughly the same spot -
                    # it says nothing about whether this is a REGISTERED person). If it's
                    # still Unknown/B-code and within its retry window, give it a fresh,
                    # independent shot at the authorized gallery on THIS cycle's sample,
                    # instead of only ever judging it once back when it was first created.
                    if (authorized_reid_on and not str(tr.get("recognized_id") or "").strip()
                            and _naming_retry_ok(tr, cycle_t)
                            and not person.get("crowded")):
                        matched_auth = match_authorized_appearance_verified(
                            person_appearance[pi], auth_threshold, frame=frame, person_box=person,
                            camera_id=camera_id, current_settings=current_settings, for_naming=True)
                        if not _vote_authorized(tr, matched_auth):
                            matched_auth = None  # not yet won enough separate times - stays Unknown
                        if matched_auth is not None and matched_auth["person_id"] in tr.get("coexisted_with", ()):
                            matched_auth = None  # seen at the SAME time as that person: can't be them
                        if matched_auth is not None and matched_auth["person_id"] not in _cycle_claimed_ids:
                            tr["recognized_name"] = matched_auth["name"]
                            tr["recognized_id"] = matched_auth["person_id"]
                            tr["recognized_status"] = matched_auth["status"]
                            tr["recognized_similarity"] = float(matched_auth["similarity"])
                            tr.pop("body_reid_retry_until", None)
                            tr.pop("body_code", None)
                            _cycle_claimed_ids.add(matched_auth["person_id"])
                            record_global_sighting(matched_auth["person_id"], "known", matched_auth["name"],
                                                    camera_id, camera["name"])
                            if current_settings.get("face_recognition", "1") == "1":
                                promo_det = dict(tr, match_source="body_reid", quality=0.5, recognized_band="known")
                                if confirm_seconds() <= 0:
                                    tr["event_id"] = record_recognition_event(camera_id, camera["name"], promo_det, frame)
                                    tr["logged_key"] = (matched_auth["name"], matched_auth["person_id"], matched_auth["status"])
                                    tr["last_logged_at"] = time.monotonic()
                                else:
                                    start_pending(tr)
                                    consider_sample(tr, promo_det)
                    # Same person, just facing away for now - give them the same numbered,
                    # colour-coded box they'd get on any other camera (see assign_body_code).
                    if body_tracking_on:
                        code = assign_body_code(tr["appearance"], camera_id, camera["name"], threshold=min_sim)
                        if code is not None:
                            tr["body_code"] = code
                            known_name = str(tr.get("recognized_name", "Unknown")).strip()
                            label = f"{known_name} ({code})" if known_name and known_name.lower() != "unknown" \
                                else f"Person {code}"
                            faceless_display[id(person)] = (track_display_color(code), label)
                # Last resort for a track that is ALREADY an authorized/known identity
                # (confirmed by face a moment ago): if appearance matching above didn't
                # bridge it - no OSNet signal this cycle, or similarity just missed the
                # threshold - keep following it by POSITION alone, same as ordinary face
                # tracking does. Nobody else can realistically have swapped into this
                # exact spot within one frame, and the whole point of this feature is
                # that the green box keeps tracking this person once they are authorized,
                # even while their face stays out of view for a while.
                # POSITION_ONLY_BRIDGE_SECONDS caps this: only while it's been a SHORT
                # time since the identity was last backed by real evidence (a face match
                # or an OSNet appearance match, see tr["last_verified_hit"]). Past that
                # window, a box sitting in the same spot is no longer good enough proof
                # it's still the same person - stop extending it by position alone, so a
                # genuinely different person who later passes through the same spot can
                # never silently inherit the earlier person's Authorized identity.
                now_pos_check = time.monotonic()
                # Every OTHER track's own current centre, for the "already somebody
                # else's body" guard below - a nearby neighbour that already has its own
                # track (even an anonymous Unknown/B-code one) must never be stolen by
                # THIS track's position-only fallback just because its own continuity
                # match happened to miss on this one cycle (occlusion, brief blur, two
                # people overlapping) - that body is already spoken for. This is a
                # NEAREST-OWNER comparison (not "is the candidate's centre merely inside
                # that other box"), because two people standing close together naturally
                # have overlapping boxes - a strict containment test would end up
                # rejecting someone's own correct, nearest body just for having drifted
                # into their neighbour's box, and freeze THEM as unmatched instead.
                _other_track_centers = [
                    (ti2, ((t2.get("target_x1", t2["x1"]) + t2.get("target_x2", t2["x2"])) / 2,
                           (t2.get("target_y1", t2["y1"]) + t2.get("target_y2", t2["y2"])) / 2))
                    for ti2, t2 in enumerate(tracks)
                ]
                for ti, tr in enumerate(tracks):
                    if ti in used_tracks:
                        continue
                    status_l = str(tr.get("recognized_status") or "").strip().lower()
                    if status_l in ("", "unknown") or not str(tr.get("recognized_id") or "").strip():
                        continue
                    if now_pos_check - tr.get("last_verified_hit", 0.0) > POSITION_ONLY_BRIDGE_SECONDS:
                        continue
                    old = {k: tr.get("target_" + k, tr[k]) for k in ("x1", "y1", "x2", "y2")}
                    ocx, ocy = (old["x1"] + old["x2"]) / 2, (old["y1"] + old["y2"]) / 2
                    ow, oh = max(1.0, old["x2"] - old["x1"]), max(1.0, old["y2"] - old["y1"])
                    candidates = []
                    for pi, person in enumerate(faceless_people):
                        if pi in used_faceless or person.get("crowded"):
                            continue  # position alone proves nothing inside a group
                        pcx, pcy = (person["x1"] + person["x2"]) / 2, (person["y1"] + person["y2"]) / 2
                        pw, ph = max(1.0, person["x2"] - person["x1"]), max(1.0, person["y2"] - person["y1"])
                        distance = ((pcx - ocx) ** 2 + (pcy - ocy) ** 2) ** 0.5
                        if distance > max(ow, oh, pw, ph) * POSITION_ONLY_BRIDGE_RADIUS_MULT:
                            continue
                        other_distance = min(
                            (((pcx - ox2) ** 2 + (pcy - oy2) ** 2) ** 0.5 for ti2, (ox2, oy2) in _other_track_centers
                             if ti2 != ti), default=float("inf"))
                        if other_distance < distance:
                            continue  # this body sits closer to a DIFFERENT, still-tracked person - not ours
                        candidates.append((distance, pi))
                    candidates.sort()
                    if len(candidates) > 1:
                        continue  # TRACK LOCK: two bodies near the spot - position can't tell which; hold
                    best_pi = None
                    for distance, pi in candidates:
                        # Proximity alone isn't proof when two people are standing close
                        # together - if a genuine appearance sample exists for both sides,
                        # the candidate must at least clear POSITION_BRIDGE_SANITY_SIM
                        # before it can inherit this track's identity, so an obviously
                        # DIFFERENT nearby person is skipped in favour of the next-nearest
                        # candidate (or none at all) instead of being claimed outright.
                        #
                        # Exception: a candidate whose own box looks PARTIAL - cut off by
                        # the top/bottom of the frame, or far shorter than a whole standing
                        # body - gets a pass on this floor. The SAME person half-stepping
                        # out of frame (entering/leaving at the edge) produces an OSNet
                        # embedding from a half-body crop that can legitimately score low
                        # against their own full-body stored appearance - that's a quality
                        # problem with the sample, not evidence of a different person, and
                        # rejecting it here was causing a brief, cosmetic flicker to
                        # Unknown right at the frame edge (the real anti-leak protection
                        # for a full, clearly-different nearby body is the "already someone
                        # else's track" box-ownership check above, and the tightened
                        # POSITION_ONLY_BRIDGE_RADIUS_MULT search radius - neither of those
                        # depends on appearance quality).
                        person = faceless_people[pi]
                        pph = max(1.0, person["y2"] - person["y1"])
                        ppw = max(1.0, person["x2"] - person["x1"])
                        fh_frame = frame.shape[0] if frame is not None else None
                        looks_partial = (pph < 1.5 * ppw) or (
                            fh_frame is not None and (person["y2"] >= fh_frame - 2 or person["y1"] <= 2))
                        cand_appearance = person_appearance.get(pi)
                        cand_sim = (_track_view_sim(tr, cand_appearance)
                                    if cand_appearance is not None and tr.get("appearance") is not None else None)
                        # Exit hand-off guard (see HANDOFF_MIN_SIM): a track that was at the frame
                        # edge (walking out) only continues onto ITS OWN cut-off body - one sitting
                        # on its last box - never onto whoever else is standing near the spot.
                        if _box_at_frame_edge(old, frame) and box_iou(old, person) < 0.40:
                            continue
                        if person.get("face_unknown") and (cand_sim is None or cand_sim < FACE_COVER_KEEP_SIM):
                            continue  # its own face says "not registered" and the clothes don't vouch
                        if not looks_partial and cand_sim is not None and cand_sim < POSITION_BRIDGE_SANITY_SIM:
                            continue
                        best_pi = pi
                        break
                    if best_pi is None:
                        continue
                    person = faceless_people[best_pi]
                    for key in ("x1", "y1", "x2", "y2"):
                        tr["target_" + key] = float(person[key])
                    tr["on_body"] = True
                    tr["missed"] = 0
                    tr["last_hit"] = time.monotonic()
                    appearance = person_appearance.get(best_pi)
                    if appearance is not None:
                        _track_absorb_view(tr, appearance)
                        # This track's identity is already certain (confirmed by face
                        # earlier this visit), it's being kept by position ALONE this
                        # cycle (face not visible), and a fresh appearance sample just
                        # came in - exactly the situation where this person's clothing
                        # might look different from an angle their primary profile
                        # never saw (e.g. their back). Safe opportunity to learn a
                        # second ("alt") view - see maybe_learn_alt_view. Same ROI rule
                        # as the primary profile: only ever learned from inside the
                        # drawn ROI (or everywhere, if nothing is drawn).
                        person_in_roi = _roi_contains_point(
                            polygon, (person["x1"] + person["x2"]) / 2.0, (person["y1"] + person["y2"]) / 2.0)
                        if person_in_roi is not False:
                            try:
                                maybe_learn_alt_view(tr.get("recognized_id"), appearance)
                            except Exception:
                                pass  # a second view is a bonus, never worth losing the track over
                        try:
                            # Anywhere (tracking area too): a pose-verified BACK view.
                            _maybe_save_back_view(tr, person, appearance, frame, camera_id,
                                                  camera["name"], current_settings)
                        except Exception as bv_exc:
                            print(f"[BackView] skipped: {bv_exc}")
                    used_tracks.add(ti)
                    used_faceless.add(best_pi)
                    # No faceless_display entry needed here: this is still the SAME track
                    # (recognized_name/status/id all intact), so the normal per-track draw
                    # below (via get_smoothed_boxes) already shows it with its real name and
                    # status colour (green for Authorized) - this just keeps that track's
                    # box moving with the person instead of letting it go stale and get
                    # dropped.
                # Re-ID diagnostics (Settings -> Tracking -> "Re-ID Diagnostics in Console"):
                # explains EXACTLY why continuity did or didn't happen this cycle, instead of
                # guessing. Rate-limited so leaving it on costs nothing once it has told you
                # what you need - turn it off again once you've found the right sensitivity.
                if current_settings.get("reid_diagnostics", "0") == "1":
                    now_diag = time.monotonic()
                    if now_diag - reid_diag["last_at"] >= REID_DIAG_INTERVAL:
                        reid_diag["last_at"] = now_diag
                        osnet_state = "loaded" if cross_cam_reid.osnet_available() else "NOT LOADED (see startup log)"
                        print(f"[ReID-Diag] Cam {camera_id}: OSNet={osnet_state}  faceless_people={len(faceless_people)}  "
                              f"appearance_extracted={extraction_ok}/{len(faceless_people)}  "
                              f"candidate_tracks={bridge_candidates}  best_similarity_seen={best_seen_sim:.2f}  "
                              f"threshold={min_sim:.2f}  bridged={len(used_faceless)}  body_tracking={'ON' if body_tracking_on else 'OFF'}")
                        if extraction_ok == 0 and faceless_people:
                            print("[ReID-Diag]   -> No appearance vector could be extracted at all this cycle. "
                                  "Check the startup log for '[CrossCamReID] OSNet model loaded' - if it instead "
                                  "says 'No OSNet model file yet', run export_osnet_onnx.py.")
                        elif bridge_candidates and best_seen_sim < min_sim:
                            print(f"[ReID-Diag]   -> Best match seen ({best_seen_sim:.2f}) was below the threshold "
                                  f"({min_sim:.2f}). Lower 'Body/Clothing Match Sensitivity' in Settings -> Tracking "
                                  "if this should have matched.")
            # Exclusivity guard: once some track in this frame already carries a real
            # person's identity (confirmed by face, or bridged just above), no OTHER,
            # different track may ALSO claim that same identity this cycle. Without this,
            # a second/unrelated person in similar clothing could appearance-match the
            # same registered profile and get shown as the SAME authorized person at a
            # different spot in the video at the same time. Seeded from every track that
            # already carries a real identity after face-matching/bridging above; grown
            # below as brand-new tracks claim an identity.
            # identity_holder_ti maps person_id -> index into `tracks` of whoever
            # currently holds that identity, so a conflict can be resolved by SOURCE:
            # a face is hard evidence (someone was actually recognized by their face
            # this very cycle) and always outranks a body/clothing-only claim, even one
            # that is already sitting on the identity from a moment ago. A face claim
            # therefore EVICTS a body-sourced holder (demotes it to Unknown) instead of
            # being the one rejected.
            identity_holder_ti = {}
            for ti_h, t in enumerate(tracks):
                rid_h = str(t.get("recognized_id") or "").strip()
                if rid_h and str(t.get("recognized_status") or "").strip().lower() not in ("", "unknown"):
                    identity_holder_ti[rid_h] = ti_h
            claimed_identity_ids = set(identity_holder_ti.keys())

            def _is_body_sourced(t):
                return str(t.get("source") or "").strip().lower() in ("body_reid", "body")

            def _demote_to_unknown(t):
                t["recognized_name"], t["recognized_id"] = "Unknown", ""
                t["recognized_status"], t["recognized_similarity"] = "Unknown", 0.0
            for ti, tr in enumerate(tracks):
                if ti not in used_tracks:
                    # A face seen only through head crops is searched at the person-detection
                    # rate, not on every cycle: skipping a cycle is not a miss (max 1.5 s).
                    if (tr.get("source") == "head_crop" and not head_crop_state["ran"]
                            and time.monotonic() - tr.get("last_hit", 0.0) < HEAD_CROP_HOLD_SECONDS):
                        continue
                    tr["missed"] += 1
            for di, det in enumerate(detections):
                if di in used_dets:
                    continue
                tr = {k: float(det[k]) for k in ("x1", "y1", "x2", "y2")}
                for key in ("x1", "y1", "x2", "y2"):
                    tr["target_" + key] = float(det[key])
                tr.update({"id": next_track_id, "score": float(det.get("score", 0.0)),
                           "liveness": det.get("liveness", "UNKNOWN"),
                           "live_score": float(det.get("live_score", 0.0)),
                           "print_score": float(det.get("print_score", 0.0)),
                           "replay_score": float(det.get("replay_score", 0.0)),
                           "recognized_name": det.get("recognized_name", "Unknown"),
                           "recognized_id": det.get("recognized_id", ""),
                           "recognized_status": det.get("recognized_status", "Unknown"),
                           "recognized_similarity": float(det.get("recognized_similarity", 0.0)),
                           "embedding": det.get("embedding"),
                           "source": det.get("source", "main"), "last_hit": time.monotonic(),
                           "last_verified_hit": time.monotonic(),  # brand-new track: this cycle's face IS the evidence
                           "face_seen_at": time.monotonic(),
                           "missed": 0})
                person_box = None  # set below only when an OSNet extraction actually runs this cycle
                # Same de-duplication as the existing-track branch above: this det/people_full
                # pair can be scanned for a person box in two places below (OSNet extraction,
                # then the immediate event-log call) - cache it once per det.
                _person_box_cache = {"done": False, "value": None}
                def _cached_person_box_for_det():
                    if not _person_box_cache["done"]:
                        _person_box_cache["value"] = _person_box_for_face(det, people_all)
                        _person_box_cache["done"] = True
                    return _person_box_cache["value"]
                # Exclusivity guard (see identity_holder_ti above): a brand-new face
                # track never gets to SHARE an identity that's already active on some
                # OTHER track this cycle. A face is hard evidence though, so it wins the
                # conflict rather than being rejected: if the current holder only got
                # there via body/clothing matching, evict that holder (demote it to
                # Unknown) and let this real face claim the identity instead. Only when
                # the existing holder is ALSO a face-based track (genuine ambiguity -
                # two live faces recognized as the same registered person at once) does
                # this new one defer, to avoid flicker on an already-established track.
                new_rid = str(tr.get("recognized_id") or "").strip()
                new_status_l = str(tr.get("recognized_status") or "").strip().lower()
                if new_rid and new_status_l not in ("", "unknown") and new_rid in identity_holder_ti:
                    holder_tr = tracks[identity_holder_ti[new_rid]]
                    if _is_body_sourced(holder_tr):
                        _demote_to_unknown(holder_tr)
                        identity_holder_ti[new_rid] = None  # reassigned to this new face track below
                        claimed_identity_ids.discard(new_rid)
                    else:
                        det = dict(det, recognized_name="Unknown", recognized_id="", recognized_status="Unknown",
                                   recognized_similarity=0.0)
                        tr["recognized_name"], tr["recognized_id"] = "Unknown", ""
                        tr["recognized_status"], tr["recognized_similarity"] = "Unknown", 0.0
                        new_rid = ""  # already demoted; don't re-claim below
                if new_rid and new_status_l not in ("", "unknown") and new_rid not in claimed_identity_ids:
                    claimed_identity_ids.add(new_rid)
                    identity_holder_ti[new_rid] = len(tracks)  # this track's index once appended just below
                # Same gate as the existing-track branch above: OFF means zero extra
                # CPU, not "computed but ignored".
                if (det.get("embedding") is not None and cross_cam_reid is not None
                        and (current_settings.get("cross_cam_reid", "1") == "1"
                             or current_settings.get("authorized_body_reid", "1") == "1")):
                    try:
                        person_box = _cached_person_box_for_det()
                        tr["appearance"] = (cross_cam_reid.extract_embedding_from_box(frame, person_box)
                                            if person_box is not None else None)
                        if tr["appearance"] is None:
                            tr["appearance"] = cross_cam_reid.extract_embedding(frame, det)
                        if person_box is None or person_box.get("crowded"):
                            tr["appearance_crowded"] = True  # replaced by the first clean view later
                    except Exception:
                        tr["appearance"] = None
                next_track_id += 1
                # If a nearby track was lost between the two lines, continue its pending crossing.
                if line_orphans:
                    now_mono = time.monotonic()
                    ncx, ncy = (tr["x1"] + tr["x2"]) / 2.0, (tr["y1"] + tr["y2"]) / 2.0
                    nsize = max(1.0, tr["x2"] - tr["x1"], tr["y2"] - tr["y1"])
                    best_index, best_dist = None, None
                    for oi, orphan in enumerate(line_orphans):
                        if now_mono - orphan["lost_at"] > LINE_ORPHAN_SECONDS:
                            continue
                        dist = ((orphan["cx"] - ncx) ** 2 + (orphan["cy"] - ncy) ** 2) ** 0.5
                        if dist <= max(nsize, orphan["size"]) * 3.0 and (best_dist is None or dist < best_dist):
                            best_index, best_dist = oi, dist
                    if best_index is not None:
                        orphan = line_orphans.pop(best_index)
                        tr["line_pending"] = orphan["pending"]
                        tr["line_pending_at"] = orphan["pending_at"]
                tracks.append(tr)
                tr["ages"], tr["genders"], tr["color_samples"] = [], [], []
                if current_settings.get("face_recognition", "1") == "1":
                    if confirm_seconds() <= 0:
                        tr["event_id"] = record_recognition_event(
                            camera_id, camera["name"], det, frame,
                            person_box=_cached_person_box_for_det(),
                            in_roi=_roi_contains_point(polygon, (det["x1"] + det["x2"]) / 2, (det["y1"] + det["y2"]) / 2))
                        tr["logged_key"] = (str(det.get("recognized_name") or "Unknown"), str(det.get("recognized_id") or ""),
                                            str(det.get("recognized_status") or "Unknown"))
                        tr["last_logged_at"] = time.monotonic()
                    else:
                        start_pending(tr)
                        consider_sample(tr, det)
                add_age_sample(tr, det)
                # Continuous profile learning (see _learn_profile_continuously), same
                # as the existing-track branch above - a brand-new track's very first
                # cycle is just as valid a chance to catch a clean face+top+bottom view.
                # Reuses the appearance just extracted a few lines up (if any) - no
                # extra OSNet inference.
                _learn_profile_continuously(camera_id, det, person_box, polygon, tr.get("appearance"),
                                             frame=frame, camera_name=camera["name"])
            # Brand-new, appearance-only track for a person never recognised by face at
            # all this cycle (back turned the whole time, mask, etc.). Two things can
            # happen to them, in order:
            #   1) Authorized Appearance Re-ID (default ON): their clothing/body is
            #      checked against the profiles built from REGISTERED people's own past
            #      face confirmations (match_authorized_appearance). A match reuses that
            #      person's real name, status and box colour - exactly like a face match
            #      would - and (if Face Recognition logging is on) logs an event tagged
            #      match_source='body_reid'. No match is possible for anyone never
            #      confirmed by face, so an unregistered visitor can never be named here.
            #   2) Only if that finds no one AND "Track People Without Faces" is
            #      explicitly ON does this fall back to the old behaviour: a brand-new,
            #      anonymous B-code from clothing/body alone (assign_body_code).
            # If this person's face later comes into view, the ordinary IoU/distance
            # matching at the top of this function picks it up like any other track.
            body_tracking_on = current_settings.get("body_tracking", "0") == "1"
            if use_faceless and (authorized_reid_on or body_tracking_on):
                # Any track that already carries a real identity (Authorized/Blocked),
                # by its CURRENT box, regardless of whether it matched anything yet this
                # cycle. A body that falls inside one of these is treated as "probably
                # still that same track, just hasn't been claimed THIS cycle" rather than
                # minting a brand-new (anonymous or re-matched) track for it on the spot -
                # closes a one-cycle race where a degraded/partial appearance sample makes
                # BOTH the appearance-continuity loop above and the position-only bridge
                # momentarily miss, which used to let this loop spawn a competing ghost
                # Unknown/B-code box for an instant before the real track's own continuity
                # caught back up next cycle.
                _identified_track_boxes = [
                    {k: t2.get("target_" + k, t2[k]) for k in ("x1", "y1", "x2", "y2")}
                    for t2 in tracks
                    if str(t2.get("recognized_status") or "").strip().lower() not in ("", "unknown")
                    and str(t2.get("recognized_id") or "").strip()
                ]
                for pi, person in enumerate(faceless_people):
                    if pi in used_faceless:
                        continue
                    pcx = (person["x1"] + person["x2"]) / 2.0
                    pcy = (person["y1"] + person["y2"]) / 2.0
                    if any(ob["x1"] <= pcx <= ob["x2"] and ob["y1"] <= pcy <= ob["y2"]
                           for ob in _identified_track_boxes):
                        continue
                    appearance = person_appearance.get(pi)
                    if appearance is None:
                        continue
                    # A crowded box's crop also contains its neighbours - possibly the
                    # authorized person themself - so it can't be NAMED from clothing
                    # here (it would hand the green box to whoever stands next to them).
                    # It still gets an anonymous B-code below if body tracking is on, and
                    # is named as soon as its own face is seen or it steps clear.
                    person_crowded = bool(person.get("crowded"))
                    matched_auth = (match_authorized_appearance_verified(appearance, auth_threshold, frame=frame, person_box=person,
                                                                           camera_id=camera_id, current_settings=current_settings,
                                                                           for_naming=True)
                                    if authorized_reid_on and not person_crowded else None)
                    gallery_candidate = matched_auth  # needs the multi-frame vote before it may name anyone
                    if (matched_auth is None and authorized_reid_on and identity_orphans and not person_crowded
                            and not person.get("face_unknown")):  # its own face says: not registered
                        # A fresh appearance sample missing the threshold is exactly the
                        # "sometimes authorized, sometimes Unknown" flicker reported for
                        # Re-ID tracking: a track that was confirmed authorized a moment
                        # ago got dropped for a cycle or two (brief occlusion, a missed
                        # YOLO frame, a step across the Tracking Area boundary) and this
                        # box is its replacement, being judged all over again on one
                        # noisy sample. If a recently-lost authorized identity is sitting
                        # right where this box now is, trust that instead of re-rolling
                        # the appearance check - see IDENTITY_ORPHAN_SECONDS.
                        pcx = (person["x1"] + person["x2"]) / 2.0
                        pcy = (person["y1"] + person["y2"]) / 2.0
                        psize = max(1.0, person["x2"] - person["x1"], person["y2"] - person["y1"])
                        best_orphan, best_odist = None, None
                        for orphan in identity_orphans:
                            if orphan["person_id"] in claimed_identity_ids:
                                continue
                            if orphan.get("at_edge"):
                                continue  # they walked out of the frame - this is someone else
                            if any(_plain_iou(person, ob) >= 0.30 for ob in orphan.get("others", ())):
                                continue  # this body was already someone else, seen alongside them
                            # Position alone handed a departing authorized identity to the
                            # unknown person standing next to them: the clothes must match too.
                            if orphan.get("appearance") is None or _track_view_sim(orphan, appearance) < HANDOFF_MIN_SIM:
                                continue
                            odist = ((orphan["cx"] - pcx) ** 2 + (orphan["cy"] - pcy) ** 2) ** 0.5
                            if odist > max(psize, orphan["size"]) * 1.8:
                                continue
                            if best_odist is None or odist < best_odist:
                                best_orphan, best_odist = orphan, odist
                        if best_orphan is not None:
                            # Position alone is only proof when THIS is the only body near
                            # where the identity was lost. With others standing around that
                            # spot, any of them could be "the box that replaced it".
                            radius = max(psize, best_orphan["size"]) * 1.8
                            nearby_bodies = sum(
                                1 for other in faceless_people
                                if (((other["x1"] + other["x2"]) / 2.0 - best_orphan["cx"]) ** 2
                                    + ((other["y1"] + other["y2"]) / 2.0 - best_orphan["cy"]) ** 2) ** 0.5 <= radius)
                            if nearby_bodies > 1:
                                best_orphan = None
                        if best_orphan is not None:
                            matched_auth = {"person_id": best_orphan["person_id"], "name": best_orphan["name"],
                                             "status": best_orphan["status"], "similarity": best_orphan["similarity"]}
                            gallery_candidate = None  # continuity of a just-lost, already-confirmed track
                    if matched_auth is not None and matched_auth["person_id"] in claimed_identity_ids:
                        # That identity already belongs to a different, already-active
                        # track this cycle (confirmed by face, or body-matched a moment
                        # earlier). Clothing/body similarity alone is never strong enough
                        # to say the SAME person is also standing somewhere else, so don't
                        # mint a second authorized box for them - fall through to
                        # anonymous/body-code tracking (or nothing) for this box instead.
                        matched_auth = None
                    if matched_auth is not None and matched_auth is gallery_candidate:
                        # A clothing-only gallery match on a brand-new faceless body: start it
                        # as an UNNAMED candidate track. It is named only after winning the
                        # same identity AUTH_BODY_CONFIRM_HITS times (fpairs retry loop above).
                        tr = {k: float(person[k]) for k in ("x1", "y1", "x2", "y2")}
                        for key in ("x1", "y1", "x2", "y2"):
                            tr["target_" + key] = float(person[key])
                        tr.update({"id": next_track_id, "appearance": appearance,
                                   "recognized_name": "Unknown", "recognized_id": "", "recognized_status": "Unknown",
                                   "recognized_similarity": 0.0, "embedding": None, "source": "body",
                                   "last_hit": time.monotonic(), "missed": 0,
                                   "ages": [], "genders": [], "color_samples": [],
                                   "body_reid_retry_until": time.monotonic() + AUTH_BODY_CONFIRM_WINDOW})
                        _vote_authorized(tr, matched_auth)
                        if body_tracking_on:
                            code = assign_body_code(appearance, camera_id, camera["name"], threshold=min_sim)
                            if code is not None:
                                tr["body_code"] = code
                                faceless_display[id(person)] = (track_display_color(code), f"Person {code}")
                        next_track_id += 1
                        tracks.append(tr)
                        continue
                    if matched_auth is not None:
                        tr = {k: float(person[k]) for k in ("x1", "y1", "x2", "y2")}
                        for key in ("x1", "y1", "x2", "y2"):
                            tr["target_" + key] = float(person[key])
                        tr.update({"id": next_track_id, "appearance": appearance,
                                   "recognized_name": matched_auth["name"],
                                   "recognized_id": matched_auth["person_id"],
                                   "recognized_status": matched_auth["status"],
                                   "recognized_similarity": float(matched_auth["similarity"]),
                                   "embedding": None, "source": "body_reid",
                                   "last_hit": time.monotonic(), "last_verified_hit": time.monotonic(),
                                   "missed": 0,
                                   "ages": [], "genders": [], "color_samples": []})
                        next_track_id += 1
                        tracks.append(tr)
                        claimed_identity_ids.add(matched_auth["person_id"])
                        record_global_sighting(matched_auth["person_id"], "known", matched_auth["name"],
                                                camera_id, camera["name"])
                        if current_settings.get("face_recognition", "1") == "1":
                            det = dict(tr, match_source="body_reid", quality=0.5, recognized_band="known")
                            if confirm_seconds() <= 0:
                                tr["event_id"] = record_recognition_event(camera_id, camera["name"], det, frame)
                                tr["logged_key"] = (matched_auth["name"], matched_auth["person_id"], matched_auth["status"])
                                tr["last_logged_at"] = time.monotonic()
                            else:
                                start_pending(tr)
                                consider_sample(tr, det)
                        continue  # authorized match found: never also mint an anonymous B-code
                    if not body_tracking_on:
                        continue
                    code = assign_body_code(appearance, camera_id, camera["name"], threshold=min_sim)
                    if code is None:
                        continue
                    tr = {k: float(person[k]) for k in ("x1", "y1", "x2", "y2")}
                    for key in ("x1", "y1", "x2", "y2"):
                        tr["target_" + key] = float(person[key])
                    tr.update({"id": next_track_id, "body_code": code, "appearance": appearance,
                               "recognized_name": "Unknown", "recognized_id": "", "recognized_status": "Unknown",
                               "recognized_similarity": 0.0, "embedding": None,
                               "source": "body", "last_hit": time.monotonic(), "missed": 0,
                               "ages": [], "genders": [], "color_samples": []})
                    if authorized_reid_on:
                        # BODY_REID_RETRY_SECONDS multi-frame consistency window: this
                        # track's FIRST appearance sample missed the authorized-gallery
                        # threshold (that's why it's Unknown/B-code here), but a single
                        # sample can be noisy. Keep giving it fresh, independent chances
                        # against the SAME threshold (see the fpairs loop above) instead
                        # of freezing it as Unknown for the rest of its tracked lifetime.
                        tr["body_reid_retry_until"] = time.monotonic() + BODY_REID_RETRY_SECONDS
                    next_track_id += 1
                    tracks.append(tr)
                    faceless_display[id(person)] = (track_display_color(code), f"Person {code}")
            now_mono = time.monotonic()
            for tr in tracks:
                if tr["missed"] > 2 and tr.get("line_pending"):
                    line_orphans.append({
                        "pending": tr["line_pending"], "pending_at": tr.get("line_pending_at", now_mono),
                        "lost_at": now_mono,
                        "cx": (tr.get("target_x1", tr["x1"]) + tr.get("target_x2", tr["x2"])) / 2.0,
                        "cy": (tr.get("target_y1", tr["y1"]) + tr.get("target_y2", tr["y2"])) / 2.0,
                        "size": max(1.0, tr.get("target_x2", tr["x2"]) - tr.get("target_x1", tr["x1"]),
                                    tr.get("target_y2", tr["y2"]) - tr.get("target_y1", tr["y1"])),
                    })
                # Same idea, for a confirmed identity (not a line-crossing) that is
                # about to be dropped: remember it briefly so a brand-new body_reid
                # track in roughly the same spot a moment later doesn't have to win
                # back the identity purely on one fresh, possibly noisy, appearance
                # sample (see IDENTITY_ORPHAN_SECONDS).
                if tr["missed"] > 2:
                    rid = str(tr.get("recognized_id") or "").strip()
                    status_l = str(tr.get("recognized_status") or "").strip().lower()
                    if rid and status_l not in ("", "unknown"):
                        identity_orphans.append({
                            # Clothes + "walked out" flag: the replacement box must look like this
                            # person, and nobody inherits from someone who left the frame.
                            "appearance": tr.get("appearance"), "appearance_back": tr.get("appearance_back"),
                            "at_edge": _box_at_frame_edge(_track_target_box(tr), frame),
                            # Where the OTHER people were when this one was lost: a body sitting
                            # there later is one of them, never this identity's replacement.
                            "others": [_track_target_box(t) for t in tracks
                                       if t is not tr and t.get("missed", 0) <= 1],
                            "person_id": rid, "name": tr.get("recognized_name", "Unknown"),
                            "status": tr.get("recognized_status", "Unknown"),
                            "similarity": float(tr.get("recognized_similarity", 0.0)),
                            "lost_at": now_mono,
                            "cx": (tr.get("target_x1", tr["x1"]) + tr.get("target_x2", tr["x2"])) / 2.0,
                            "cy": (tr.get("target_y1", tr["y1"]) + tr.get("target_y2", tr["y2"])) / 2.0,
                            "size": max(1.0, tr.get("target_x2", tr["x2"]) - tr.get("target_x1", tr["x1"]),
                                        tr.get("target_y2", tr["y2"]) - tr.get("target_y1", tr["y1"])),
                        })
            line_orphans = [o for o in line_orphans if now_mono - o["lost_at"] <= LINE_ORPHAN_SECONDS][-50:]
            identity_orphans = [o for o in identity_orphans
                                 if now_mono - o["lost_at"] <= IDENTITY_ORPHAN_SECONDS][-50:]
            # Pending events: log when the confirmation time is over, or when the person
            # leaves early but was seen in enough frames (quick passers are not lost).
            wait = confirm_seconds()
            for tr in tracks:
                pending = tr.get("pending")
                if not pending:
                    continue
                if tr["missed"] > 2:
                    if pending["samples"] >= EVENT_MIN_SAMPLES_ON_EXIT:
                        finalize_pending(tr)
                    else:
                        tr.pop("pending", None)  # one-frame flicker: probably not a real face
                elif now_mono - pending["since"] >= wait:
                    # Every frame so far was "uncertain" (too far / blurred to judge):
                    # keep watching a little longer for one clear frame before deciding.
                    if (pending.get("decisive", 1) == 0 and pending.get("uncertain", 0) > 0
                            and now_mono - pending["since"] < wait + UNDECIDED_EXTRA_SECONDS):
                        continue
                    finalize_pending(tr)
            tracks = [tr for tr in tracks if tr["missed"] <= 2]
            _note_coexisting_identities(tracks)

            # DUPLICATE_MERGE_INTERVAL_SECONDS safety net: see the constant's comment.
            now_dup = time.monotonic()
            if now_dup - last_dup_merge_at >= DUPLICATE_MERGE_INTERVAL_SECONDS:
                last_dup_merge_at = now_dup
                by_identity = {}
                for tr in tracks:
                    rid = str(tr.get("recognized_id") or "").strip()
                    status_l = str(tr.get("recognized_status") or "").strip().lower()
                    if not rid or status_l in ("", "unknown"):
                        continue
                    by_identity.setdefault(rid, []).append(tr)
                dropped_ids = set()
                for rid, group in by_identity.items():
                    if len(group) <= 1:
                        continue
                    # Keep the track object that's been alive longest (lowest numeric
                    # id = created first) as the identity anchor - minimizes churn in
                    # the UI/event log - but pull its displayed position from whichever
                    # duplicate was matched most recently, so the surviving single box
                    # reflects where the person actually is right now, not a stale spot.
                    group.sort(key=lambda t: t.get("id", 0))
                    keeper = group[0]
                    freshest = max(group, key=lambda t: t.get("last_hit", 0.0))
                    if freshest is not keeper:
                        for k in ("x1", "y1", "x2", "y2", "target_x1", "target_y1", "target_x2", "target_y2"):
                            if k in freshest:
                                keeper[k] = freshest[k]
                    keeper["missed"] = min(t.get("missed", 0) for t in group)
                    keeper["last_hit"] = max(t.get("last_hit", 0.0) for t in group)
                    keeper["last_verified_hit"] = max(t.get("last_verified_hit", 0.0) for t in group)
                    for dup in group:
                        if dup is keeper:
                            continue
                        dropped_ids.add(id(dup))
                        if dup.get("appearance") is not None and cross_cam_reid is not None:
                            keeper["appearance"] = cross_cam_reid.blend_embeddings(
                                keeper.get("appearance"), dup["appearance"])
                if dropped_ids:
                    tracks = [tr for tr in tracks if id(tr) not in dropped_ids]

        def get_smoothed_boxes(frame_width, frame_height):
            # Display-only smoothing (tracking/matching still use the raw target box).
            # Why boxes used to "jump around":
            #   1. one bad detection (arm stretched out, legs cut off, someone passing
            #      in front) changed the box size/centre for a frame -> drawn 58-95 %
            #      of the way straight away;
            #   2. motion prediction overshot, then the next detection pulled it back;
            #   3. the per-frame alpha did not depend on frame timing, so a late frame
            #      made a big step.
            # Now: the target SIZE is the median of the last BOX_SIZE_HISTORY detections,
            # tiny changes inside a dead-band are ignored, easing is time-based (same
            # feel at any FPS), the per-frame step is speed-capped, and only a real
            # re-acquire far away (> BOX_SNAP_DISTANCE box sizes) snaps instantly.
            result = []
            now_s = time.monotonic()
            for tr in tracks:
                old_cx = (tr["x1"] + tr["x2"]) / 2.0
                old_cy = (tr["y1"] + tr["y2"]) / 2.0
                old_w = max(1.0, tr["x2"] - tr["x1"])
                old_h = max(1.0, tr["y2"] - tr["y1"])
                raw_w = max(1.0, tr["target_x2"] - tr["target_x1"])
                raw_h = max(1.0, tr["target_y2"] - tr["target_y1"])
                target_cx = (tr["target_x1"] + tr["target_x2"]) / 2.0
                target_cy = (tr["target_y1"] + tr["target_y2"]) / 2.0
                frame_dt = now_s - tr.get("_draw_at", now_s - 1.0 / 15.0)
                frame_dt = max(0.01, min(0.20, frame_dt))
                tr["_draw_at"] = now_s

                # New detection arrived? -> update velocity + size history.
                last_tgt = tr.get("_tgt")
                if last_tgt is None or abs(target_cx - last_tgt[0]) + abs(target_cy - last_tgt[1]) > 0.5 \
                        or abs(raw_w - last_tgt[2]) + abs(raw_h - last_tgt[3]) > 0.5:
                    hist = tr.setdefault("_size_hist", [])
                    # Face<->body hand-off (size x1.8+): old sizes are meaningless now.
                    if hist:
                        mw = sorted(h[0] for h in hist)[len(hist) // 2]
                        mh = sorted(h[1] for h in hist)[len(hist) // 2]
                        if max(raw_w / mw, mw / raw_w, raw_h / mh, mh / raw_h) > 1.8:
                            hist.clear()
                    hist.append((raw_w, raw_h))
                    del hist[:-BOX_SIZE_HISTORY]
                    if last_tgt is not None:
                        dt = now_s - tr.get("_tgt_at", now_s)
                        size_now = max(raw_w, raw_h)
                        if 0.03 <= dt <= BOX_PREDICT_STALE_SECONDS:
                            vx, vy = (target_cx - last_tgt[0]) / dt, (target_cy - last_tgt[1]) / dt
                            pvx, pvy = tr.get("_vel", (0.0, 0.0))
                            if vx * pvx + vy * pvy < 0:
                                vx = vy = 0.0  # direction flipped = jitter/overshoot, not walking
                            else:
                                vx, vy = 0.5 * vx + 0.5 * pvx, 0.5 * vy + 0.5 * pvy
                            if (vx * vx + vy * vy) ** 0.5 < size_now * BOX_PREDICT_MIN_SPEED:
                                vx = vy = 0.0  # standing person: don't drift
                            tr["_vel"] = (vx, vy)
                        else:
                            tr["_vel"] = (0.0, 0.0)
                    if last_tgt is not None and len(hist) >= 3:
                        mw = sorted(h[0] for h in hist)[len(hist) // 2]
                        mh = sorted(h[1] for h in hist)[len(hist) // 2]
                        spike = abs(raw_w - mw) > 0.2 * mw or abs(raw_h - mh) > 0.2 * mh
                    else:
                        spike = False
                    if not spike or tr.get("_edges") is None:
                        tr["_edges"] = (tr["target_x1"], tr["target_y1"], tr["target_x2"], tr["target_y2"])
                    tr["_tgt"], tr["_tgt_at"] = (target_cx, target_cy, raw_w, raw_h), now_s

                hist = tr.get("_size_hist") or [(raw_w, raw_h)]
                target_w = sorted(h[0] for h in hist)[len(hist) // 2]
                target_h = sorted(h[1] for h in hist)[len(hist) // 2]
                # One-frame size spike (arm out, legs cut, someone in front): only ONE
                # edge jumped, so the plain centre would hop by half the spike. Anchor
                # on the edge that stayed put and use the median size from there.
                if len(hist) >= 3:
                    pe = tr.get("_edges")
                    if pe is not None:
                        if abs(raw_w - target_w) > 0.2 * target_w:
                            if abs(tr["target_x1"] - pe[0]) <= abs(tr["target_x2"] - pe[2]):
                                target_cx += (tr["target_x1"] + target_w / 2.0) - (tr["target_x1"] + tr["target_x2"]) / 2.0
                            else:
                                target_cx += (tr["target_x2"] - target_w / 2.0) - (tr["target_x1"] + tr["target_x2"]) / 2.0
                        if abs(raw_h - target_h) > 0.2 * target_h:
                            if abs(tr["target_y1"] - pe[1]) <= abs(tr["target_y2"] - pe[3]):
                                target_cy += (tr["target_y1"] + target_h / 2.0) - (tr["target_y1"] + tr["target_y2"]) / 2.0
                            else:
                                target_cy += (tr["target_y2"] - target_h / 2.0) - (tr["target_y1"] + tr["target_y2"]) / 2.0
                box_size = max(1.0, target_w, target_h, old_w, old_h)

                since = now_s - tr.get("_tgt_at", now_s)
                if since > BOX_PREDICT_STALE_SECONDS:
                    tr["_vel"] = (0.0, 0.0)
                vx, vy = tr.get("_vel", (0.0, 0.0))
                if vx or vy:
                    lead = min(since, BOX_PREDICT_MAX_LEAD)
                    cap = box_size * BOX_PREDICT_MAX_SHIFT
                    target_cx += max(-cap, min(cap, vx * lead))
                    target_cy += max(-cap, min(cap, vy * lead))

                # ---- centre ----
                dx, dy = target_cx - old_cx, target_cy - old_cy
                dist = (dx * dx + dy * dy) ** 0.5
                rel = dist / box_size
                if rel > BOX_SNAP_DISTANCE:
                    new_cx, new_cy = target_cx, target_cy  # re-acquired elsewhere: no slow glide
                elif rel < BOX_DEADBAND:
                    new_cx, new_cy = old_cx, old_cy        # detector jitter: hold still
                else:
                    tau = 0.05 if rel > 0.5 else (0.08 if rel > 0.12 else 0.14)
                    a = 1.0 - math.exp(-frame_dt / tau)
                    step = a * dist
                    max_step = box_size * BOX_MAX_SPEED * frame_dt
                    if step > max_step:
                        step = max_step
                    new_cx = old_cx + dx / dist * step
                    new_cy = old_cy + dy / dist * step

                # ---- size (eases slower than position; big hand-off slower still) ----
                size_ratio = max(target_w / old_w, target_h / old_h, old_w / target_w, old_h / target_h)
                if rel > BOX_SNAP_DISTANCE:
                    new_w, new_h = target_w, target_h
                elif size_ratio < 1.0 + BOX_SIZE_DEADBAND:
                    new_w, new_h = old_w, old_h
                else:
                    tau_s = 0.30 if size_ratio > 1.6 else 0.18
                    a_s = 1.0 - math.exp(-frame_dt / tau_s)
                    new_w = old_w + a_s * (target_w - old_w)
                    new_h = old_h + a_s * (target_h - old_h)
                tr["x1"], tr["x2"] = new_cx - new_w / 2.0, new_cx + new_w / 2.0
                tr["y1"], tr["y2"] = new_cy - new_h / 2.0, new_cy + new_h / 2.0
                x1 = max(0, min(frame_width - 1, int(round(tr["x1"]))))
                y1 = max(0, min(frame_height - 1, int(round(tr["y1"]))))
                x2 = max(x1 + 1, min(frame_width - 1, int(round(tr["x2"]))))
                y2 = max(y1 + 1, min(frame_height - 1, int(round(tr["y2"]))))
                result.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                               "score": tr.get("score", 0.0), "track_id": tr["id"],
                               "liveness": tr.get("liveness", "UNKNOWN"),
                               "live_score": tr.get("live_score", 0.0),
                               "print_score": tr.get("print_score", 0.0),
                               "replay_score": tr.get("replay_score", 0.0),
                               "recognized_name": tr.get("recognized_name", "Unknown"),
                               "recognized_id": tr.get("recognized_id", ""),
                               "recognized_status": tr.get("recognized_status", "Unknown"),
                               "recognized_similarity": tr.get("recognized_similarity", 0.0),
                               "last_hit": tr.get("last_hit", 0.0),
                               "face_seen_at": tr.get("face_seen_at", -1e9)})
            return result

        def dedupe_drawn_boxes(boxes):
            """One drawn box per person: of boxes overlapping >= DRAW_DUPLICATE_IOU, keep
            the named one (then the most recently seen). Tracking itself is unchanged -
            this only stops the same person being drawn two or three times."""
            def rank(b):
                st = str(b.get("recognized_status") or "").strip().lower()
                known = st not in ("", "unknown") and bool(str(b.get("recognized_id") or "").strip())
                return (1 if known else 0, b.get("last_hit", 0.0))
            kept = []
            for b in sorted(boxes, key=rank, reverse=True):
                if all(box_iou(b, k) < DRAW_DUPLICATE_IOU for k in kept):
                    kept.append(b)
            return kept

        hw_state = {"use_hw": VIDEO_HW_DECODE, "hw_open": False, "frames_since_open": 0}

        def open_rtsp_capture():
            """Open one FFmpeg RTSP capture with bounded timeouts.

            Hardware (GPU) video decoding is tried first when enabled; if the
            OpenCV/FFmpeg build or driver cannot use it, the normal CPU decoder is used.
            """
            attempts = []
            hw_params = _hw_decode_params() if hw_state["use_hw"] else None
            if hw_params:
                attempts.append(("hardware", hw_params))
            # Timeouts must be passed as open() PARAMETERS - set() on a not-yet-opened
            # capture is silently ignored, so the software path used to fall back to
            # FFmpeg's 30 s default ("Stream timeout triggered after 30032 ms"): every
            # camera hiccup froze the view for 30 s before the reconnect even started.
            attempts.append(("software", [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                          cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000]))
            for mode, params in attempts:
                new_cap = cv2.VideoCapture()
                try:
                    new_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                try:
                    opened = new_cap.open(rtsp_url, cv2.CAP_FFMPEG, params)
                    if opened and new_cap.isOpened():
                        accel = 0
                        if mode == "hardware":
                            try:
                                accel = int(new_cap.get(cv2.CAP_PROP_HW_ACCELERATION))
                            except Exception:
                                accel = 0
                        # accel 0 = OpenCV found no hardware decoder and is decoding on the CPU.
                        hw_state["hw_open"] = accel > 0
                        hw_state["frames_since_open"] = 0
                        if accel > 0:
                            names = {1: "any", 2: "D3D11", 3: "VAAPI", 4: "MFX"}
                            print(f"[CameraStream {camera_id}] Video decode: hardware ({names.get(accel, accel)})")
                        elif mode == "hardware":
                            print(f"[CameraStream {camera_id}] Video decode: software (CPU) - no hardware decoder available")
                        else:
                            print(f"[CameraStream {camera_id}] Video decode: software (CPU)")
                        return new_cap
                except Exception as open_exc:
                    print(f"[CameraStream {camera_id}] RTSP open error ({mode}): {open_exc}")
                try:
                    new_cap.release()
                except Exception:
                    pass
            return None

        stop_reader = __import__("threading").Event()
        new_frame_event = __import__("threading").Event()
        frame_lock = __import__("threading").Lock()
        latest_frame = {"frame": None, "sequence": 0}
        reader_thread = None

        def camera_reader():
            """Continuously read RTSP independently of slower AI/JPEG processing."""
            nonlocal cap
            retry_delay = 0.5
            while not stop_reader.is_set():
                if cap is None:
                    cap = open_rtsp_capture()
                    if cap is None:
                        print(f"[CameraStream {camera_id}] RTSP open failed; retrying in {retry_delay:.1f}s")
                        stop_reader.wait(retry_delay)
                        retry_delay = min(3.0, retry_delay * 1.5)
                        continue
                    print(f"[CameraStream {camera_id}] RTSP connected")
                    worker.set_connected(True)
                    retry_delay = 0.5
                try:
                    ok, captured = cap.read()
                except Exception as read_exc:
                    print(f"[CameraStream {camera_id}] RTSP read error: {read_exc}")
                    ok, captured = False, None
                if not ok or captured is None or getattr(captured, "size", 0) == 0:
                    print(f"[CameraStream {camera_id}] Frame read failed; reconnecting")
                    worker.set_connected(False)
                    if hw_state["hw_open"] and hw_state["frames_since_open"] == 0:
                        # Hardware decoder opened but produced no frames: use the CPU decoder from now on.
                        hw_state["use_hw"] = False
                        print(f"[CameraStream {camera_id}] Hardware decode gave no frames; switching to software decode")
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    stop_reader.wait(retry_delay)
                    retry_delay = min(3.0, retry_delay * 1.5)
                    continue
                retry_delay = 0.5
                hw_state["frames_since_open"] += 1
                with frame_lock:
                    latest_frame["frame"] = captured
                    latest_frame["sequence"] += 1
                worker.set_raw_frame(captured)
                new_frame_event.set()

        try:
            # TCP and low-latency FFmpeg options are retained for compatibility.
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
            reader_thread = __import__("threading").Thread(
                target=camera_reader, name=f"CameraReader-{camera_id}", daemon=True
            )
            reader_thread.start()
            last_sequence = 0
            last_frame_at = time.monotonic()
            while not stop_reader.is_set():
                if worker.stop_event.is_set():
                    break
                with frame_lock:
                    sequence = latest_frame["sequence"]
                    captured_frame = latest_frame["frame"]
                if captured_frame is None or sequence == last_sequence:
                    if tracks and time.monotonic() - last_frame_at > 3.0:
                        flush_pending_events("camera stopped sending frames")
                    new_frame_event.wait(0.1)
                    new_frame_event.clear()
                    continue
                last_sequence = sequence
                last_frame_at = time.monotonic()
                led_body_statuses = []   # Authorized / Blocked names the BODY boxes carry this frame (ESP32 LEDs)
                now = time.monotonic()
                due_detect = now - last_detect_at >= detect_interval
                has_viewers = worker.viewer_count() > 0
                due_output = has_viewers and now - last_output_at >= output_interval
                recording_clip = int(camera_id) in ACTIVE_EVENT_VIDEOS
                if not (due_detect or due_output or recording_clip):
                    # Nothing needs this frame (no detection, browser output or clip due),
                    # so skip the full-resolution copy and processing.
                    continue
                # Work on a copy because overlays modify the frame in-place.
                frame = captured_frame.copy()
                frame_index += 1
                # Do not copy every camera frame into an unused history buffer.
                # This avoids repeated full-resolution allocations on each stream.
                update_active_event_video(camera_id, frame)
                if now - cached_at >= 1.0:
                    current_settings, roi_points, count_lines = read_runtime_config()
                    cached_at = now

                detection_enabled = current_settings.get("face_detection", "1") == "1"
                area_mode = current_settings.get("detection_area", "ROI Only")
                if not detection_enabled:
                    last_detections = []
                    tracks = []
                elif detect_faces is not None and draw_detections is not None and (area_mode == "Full Frame" or len(roi_points) >= 3):
                    # Run detection at a fixed rate (DETECTION_FPS) instead of every Nth frame,
                    # so a 25/30 fps camera does not trigger more inference than needed.
                    # Tracking/interpolation continues on intervening frames.
                    if due_detect:
                        # Advance on a fixed schedule so the average rate matches DETECTION_FPS
                        # even when camera frames do not line up exactly with the interval.
                        last_detect_at = max(last_detect_at + detect_interval, now - detect_interval * 0.5)
                        try:
                            threshold = max(0.10, min(0.99, float(current_settings.get("confidence", "0.40"))))
                        except (TypeError, ValueError):
                            threshold = 0.30
                        try:
                            min_face_size = max(10, int(current_settings.get("min_person_size", "50")))
                        except (TypeError, ValueError):
                            min_face_size = 50

                        height, width = frame.shape[:2]
                        # The ROI polygon (drawn on the Admin Dashboard Live View), built once
                        # per cycle and shared by BOTH area settings below: "Face Detection
                        # Area" (Detection tab) gates FACES, "Tracking Area" (Tracking tab)
                        # gates person/body detection and Re-ID - two independent selections
                        # over the SAME drawn shape, so an admin can e.g. search faces only in
                        # a doorway ROI while tracking bodies across the whole frame, or vice
                        # versa.
                        polygon = None
                        if len(roi_points) >= 3:
                            import numpy as np
                            polygon = np.array([
                                [int(max(0, min(width - 1, float(pt["x"]) * width))),
                                 int(max(0, min(height - 1, float(pt["y"]) * height)))]
                                for pt in roi_points
                            ], dtype=np.int32)
                        # Smaller inference frames reduce CPU load on older CPUs.
                        infer_width = min(640, width)
                        scale = infer_width / float(width)
                        infer_frame = cv2.resize(frame, (infer_width, max(1, int(height * scale))), interpolation=cv2.INTER_AREA) if width > infer_width else frame
                        check_liveness = current_settings.get("anti_spoofing", "0") == "1"
                        found = detect_faces(infer_frame, confidence_threshold=threshold, check_liveness=check_liveness)

                        # YOLO11n person detection (box + mask) at a lower rate than face detection.
                        people = None  # None = not run this cycle
                        person_active = (detect_people is not None and current_settings.get("person_detection", "0") == "1"
                                         and person_model_path is not None and bool(person_model_path()))
                        if person_active:
                            try:
                                person_fps = max(1.0, min(10.0, float(current_settings.get("person_fps", "3"))))
                            except (TypeError, ValueError):
                                person_fps = 3.0
                            if now - last_people_at >= 1.0 / person_fps:
                                last_people_at = now
                                engine = current_settings.get("tracker_engine", "legacy")
                                if engine == "kalman2" and tracking_v2 is None:
                                    engine = "kalman"   # tracking/ missing: fall back to the previous tracker
                                kalman_on = body_tracker_mod is not None and engine in ("kalman", "kalman2")
                                inv = 1.0 / scale
                                if kalman_on:
                                    if engine == "kalman2":
                                        trk_cfg = tracking_v2.TrackerV2Config.from_settings(current_settings.get)
                                        trk_cls = tracking_v2.BodyTrackerV2
                                    else:
                                        trk_cfg = body_tracker_mod.TrackerConfig.from_settings(current_settings.get)
                                        trk_cls = body_tracker_mod.BodyTracker
                                    if body_trk is None or type(body_trk) is not trk_cls:
                                        body_trk = trk_cls(trk_cfg)   # engine switched in Settings: start fresh
                                    else:
                                        body_trk.set_config(trk_cfg)
                                    # The tracker also gets LOW-score boxes (half-hidden people keep
                                    # their track); everything else still sees only the normal ones.
                                    # kalman2 + "Crossing Detection": two people whose boxes overlap but
                                    # whose segmentation masks do not are both kept (mask-aware NMS).
                                    raw = detect_people(infer_frame, score_threshold=min(trk_cfg.low_thresh, PERSON_SCORE_THRESHOLD),
                                                        mask_nms=(engine == "kalman2" and current_settings.get("trk_mask_nms", "0") == "1"))
                                    all_scaled = [_scale_person_box(p, inv) for p in raw]
                                    # Clothing embeddings (lazy, ~1 per person per second) let the
                                    # tracker keep a fast mover's ID and give a returning person
                                    # (within 60 s) their old ID back - see body_tracker.py.
                                    trk_embed = None
                                    if cross_cam_reid is not None and cross_cam_reid.osnet_available():
                                        _emb_frame = captured_frame
                                        def trk_embed(p_, _f=_emb_frame):
                                            return cross_cam_reid.extract_embedding_from_box(_f, p_)
                                    body_trk.update(all_scaled, now, embed_fn=trk_embed,
                                                    frame_wh=(captured_frame.shape[1], captured_frame.shape[0]))   # writes p["track_id"] on matched boxes
                                    people_all = [p for p in all_scaled if p.get("score", 0.0) >= PERSON_SCORE_THRESHOLD]
                                    people = [p for p in raw if p.get("score", 0.0) >= PERSON_SCORE_THRESHOLD]
                                else:
                                    body_trk = None
                                    people = detect_people(infer_frame)
                                    people_all = [_scale_person_box(p, inv) for p in people]
                                _mark_crowded_people(people_all)
                        else:
                            people_all = []
                            body_trk = None   # no person detection = nothing to track
                        # "Tracking Area" (Settings -> Tracking): where person/body detection
                        # and Re-ID (OSNet) is allowed to see anyone at all - independent of
                        # "Face Detection Area" above, which only ever gates FACES and only
                        # ever keeps what's INSIDE its ROI. "Outside ROI" here is deliberately
                        # the opposite: it EXCLUDES the drawn shape and tracks everyone else -
                        # e.g. a doorway ROI is used for close-up face checks, and "Outside ROI"
                        # keeps body/clothing tracking from double-working that same zone, only
                        # covering the rest of the frame. With "Outside ROI" picked but no shape
                        # drawn yet, there is nothing to exclude, so everyone is tracked (same as
                        # "Full Area") rather than going blind.
                        # people_all keeps EVERY body: a face seen inside the ROI must still be
                        # linked to its own body box (clean full-body clothing/shape/pose and
                        # profile learning, in the same crop framing used later), otherwise the
                        # person arrives in the tracking area looking like a stranger and loses
                        # the green box. Only NEW faceless tracking is limited to the area below.
                        # Back-turned bodies in the DETECTION AREA are identified too: the face can't
                        # decide for someone standing with their back to the camera, and their saved
                        # back view (Capture Back View) must name them there as well, not only in the
                        # tracking area. A body whose face IS visible in the ROI is left out of the
                        # faceless list below (its face decides), so "Outside ROI" still keeps
                        # clothing matching from overruling faces at the door.
                        tracking_area_mode = current_settings.get("tracking_area", "Full Area")
                        people_full = people_all

                        # Appearance colour samples on the small frame (cheap).
                        # Person detection ON: colours come from the person mask (sampled every person run).
                        # Person detection OFF: background model (MOG2), faces sampled every 2nd cycle.
                        if person_active and sample_clothes_person is not None and current_settings.get("appearance_analysis", "1") == "1":
                            if people is not None and found:
                                try:
                                    for face in found:
                                        person = match_face_to_person(face, people)
                                        if person is not None:
                                            face["color_sample"] = sample_clothes_person(infer_frame, person, face)
                                except Exception as app_exc:
                                    print(f"[Appearance] Person sampling failed: {app_exc}")
                        elif sample_clothes is not None and current_settings.get("appearance_analysis", "1") == "1":
                            try:
                                if bg_model is None:
                                    bg_model = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)
                                fg_mask = bg_model.apply(infer_frame)
                                appearance_cycle += 1
                                if found and appearance_cycle % 2 == 0:
                                    for face in found:
                                        face["color_sample"] = sample_clothes(infer_frame, face, fg_mask)
                            except Exception as app_exc:
                                print(f"[Appearance] Sampling failed: {app_exc}")

                        try:
                            recognition_threshold = max(0.25, min(0.80, float(current_settings.get("recognition_threshold", "0.42"))))
                        except (TypeError, ValueError):
                            recognition_threshold = 0.42
                        uncertain_margin = (distant_faces.parse_margin(current_settings.get("uncertain_margin", "0.12"))
                                            if distant_faces is not None else 0.0)
                        recognition_on = current_settings.get("face_recognition", "1") == "1" and recognize_embedding is not None

                        def recognize_face(face):
                            """Name / status for one face, plus its band: known / uncertain / unknown.

                            known     = similarity >= threshold (same rule as before)
                            uncertain = just below it (inside the margin): looks like a registered
                                        person but not clearly; it does not vote as a stranger
                            unknown   = clearly not anyone registered
                            """
                            why_ = ""
                            try:
                                if recognize_best_match is not None:
                                    best = recognize_best_match(face.get("embedding"))
                                    similarity = float(best["similarity"]) if best else 0.0
                                    if distant_faces is not None:
                                        band = distant_faces.classify_band(similarity, recognition_threshold, uncertain_margin)
                                    else:
                                        band = "known" if best and similarity >= recognition_threshold else "unknown"
                                    if band == "known" and best:
                                        band, why_ = _face_match_doubt(face, best, recognition_threshold)
                                        if why_ and current_settings.get("reid_diagnostics", "0") == "1":
                                            print(f"[FaceID] cam {camera_id}: {best.get('name')} {similarity:.2f} not accepted - {why_}")
                                    match = best if band == "known" else None
                                else:
                                    match = recognize_embedding(face.get("embedding"), threshold=recognition_threshold)
                                    similarity = float(match["similarity"]) if match else 0.0
                                    band = "known" if match else "unknown"
                                face.update({
                                    "recognized_name": match["name"] if match else "Unknown",
                                    "recognized_id": match["person_id"] if match else "",
                                    "recognized_status": match["status"] if match else "Unknown",
                                    "recognized_similarity": similarity if match else 0.0,
                                    "recognized_band": band,
                                    "candidate_similarity": similarity,
                                    # Closest registered person even when NOT a match - lets
                                    # distant_faces.holds_identity() check that an "uncertain"
                                    # face actually resembles the track's own identity.
                                    # (empty for a DOUBTFUL match: it must not count as evidence for that person -
                                    #  the track's own face continuity decides whether its name is kept)
                                    "candidate_id": ((best or {}).get("person_id", "") if recognize_best_match is not None
                                                     and not why_ else ""),
                                })
                            except Exception as exc:
                                print(f"[FaceRecognition] Match failed: {exc}")
                                face.update({"recognized_name":"Unknown","recognized_id":"",
                                             "recognized_status":"Unknown","recognized_similarity":0.0,
                                             "recognized_band":"unknown","candidate_similarity":0.0})

                        if recognition_on:
                            for face in found:
                                recognize_face(face)
                        # Map small-frame boxes back to source-frame coordinates.
                        inv_scale = 1.0 / scale
                        scaled = []
                        for face in found:
                            item = dict(face)
                            for key in ("x1", "y1", "x2", "y2"):
                                item[key] = int(round(item[key] * inv_scale))
                            if item.get("kps"):
                                item["kps"] = [[float(p[0]) * inv_scale, float(p[1]) * inv_scale] for p in item["kps"]]
                            scaled.append(item)

                        # Distant face boost: a face too small for the shrunk inference frame is
                        # searched again in an enlarged head crop taken from the FULL-RESOLUTION
                        # frame. All crops of this cycle are tiled into one 640x480 image, so the
                        # face model runs only once. Runs at the person-detection rate.
                        head_crop_state["ran"] = (distant_faces is not None and people is not None
                                                  and current_settings.get("head_crop_faces", "1") == "1")
                        if (distant_faces is not None and people is not None and people_full
                                and current_settings.get("head_crop_faces", "1") == "1"):
                            try:
                                mosaic, tiles = distant_faces.build_head_mosaic(
                                    frame, people_full, existing_faces=scaled, face_in_person=face_in_person)
                                if mosaic is not None:
                                    crop_found = detect_faces(mosaic, confidence_threshold=threshold, check_liveness=False)
                                    recovered = distant_faces.map_mosaic_faces(crop_found, tiles, existing_faces=scaled)
                                    if recognition_on:
                                        for face in recovered:
                                            recognize_face(face)
                                    scaled.extend(recovered)
                            except Exception as crop_exc:
                                print(f"[DistantFaces] Head-crop search failed: {crop_exc}")

                        # `polygon` (the ROI shape, if drawn) was already built once above,
                        # right after this cycle's frame dimensions were read - shared with
                        # the "Tracking Area" filtering done right after people_full, above.
                        filtered = []
                        outside_known_faces = []  # recognised faces OUTSIDE the ROI: identity-only, see below
                        outside_unknown_faces = []  # clearly-unregistered faces outside the ROI
                        for face in scaled:
                            x1, y1, x2, y2 = face["x1"], face["y1"], face["x2"], face["y2"]
                            size_limit = min_face_size
                            if face.get("source") == "head_crop" and distant_faces is not None:
                                # Recovered far faces are allowed to be smaller; they vote with less weight.
                                size_limit = min(min_face_size, distant_faces.HEAD_MIN_FACE_PX)
                            if max(x2 - x1, y2 - y1) < size_limit:
                                continue
                            if area_mode != "Full Frame":
                                if polygon is None:
                                    continue
                                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                                if cv2.pointPolygonTest(polygon, (cx, cy), False) < 0:
                                    if (face.get("recognized_band", "known") == "known"
                                            and str(face.get("recognized_id") or "").strip()
                                            and str(face.get("recognized_status") or "").strip().lower() not in ("", "unknown")):
                                        outside_known_faces.append(face)
                                    elif (face.get("recognized_band") == "unknown"
                                          and max(x2 - x1, y2 - y1) >= OUTSIDE_FACE_MIN_PX
                                          and _face_readable(face)):
                                        outside_unknown_faces.append(face)  # clearly not registered
                                    # (a looking-down / turned / blurred face is "not visible":
                                    #  it neither names nor un-names - features decide)
                                    continue
                            face["quality"] = face_quality(frame, face, polygon if area_mode != "Full Frame" else None)
                            filtered.append(face)
                        last_detections = filtered
                        # YOLO person boxes with no face in them this cycle (back turned, hood,
                        # mask) - candidates for bridging a track by body/clothing (OSNet)
                        # alone when the face that was tracking it disappears.
                        faceless_people = []
                        if people_full and face_in_person is not None:
                            faceless_people = [p for p in people_full
                                                if not any(face_in_person(f_, p) is not None for f_ in last_detections)]
                        # FACE FIRST in the tracking area too: tell every body what its own
                        # face says this cycle, BEFORE features get a say. A body whose face is
                        # visible is decided by that face - features never name it.
                        _mark_bodies_with_faces(people_full, outside_known_faces, outside_unknown_faces)
                        update_tracks(last_detections, faceless_people)
                        # TRACKING-AREA FACES: an authorized person who walks straight into the
                        # tracking area (never through the face ROI) used to stay Unknown - faces
                        # outside the ROI were recognised, then thrown away. A confidently
                        # recognised face there now names the BODY it sits on (identity only:
                        # no event, no Access History, no profile learning - the ROI still owns
                        # those). It also opens this person's visit, so the body keeps the green
                        # box after they turn away.
                        if outside_known_faces and people_full and current_settings.get("face_recognition", "1") == "1":
                            try:
                                next_track_id = _name_bodies_from_outside_faces(
                                    outside_known_faces, people_full, tracks, frame, next_track_id,
                                    camera_id, camera["name"], box_iou, current_settings)
                            except Exception as of_exc:
                                print(f"[TrackingFaces] Could not apply tracking-area face: {of_exc}")
                        if outside_unknown_faces and people_full:
                            try:
                                _unname_bodies_with_unknown_faces(people_full, tracks, camera_id, box_iou,
                                                                   current_settings, frame=frame)
                            except Exception as uf_exc:
                                print(f"[TrackingFaces] Could not apply unknown tracking-area face: {uf_exc}")
                        # Re-log a person who stays in view. The first event is logged once
                        # (with the confirmation / best frame); after that, an identified
                        # person who keeps standing in front of the camera is logged again
                        # every event_relog_seconds, so the table keeps updating instead of
                        # showing them only once per visit. record_recognition_event applies
                        # the same per-identity cooldown, so this never double-logs.
                        relog = relog_seconds()
                        if relog > 0 and frame is not None and current_settings.get("face_recognition", "1") == "1":
                            now_relog = time.monotonic()
                            for tr in tracks:
                                if tr.get("missed", 0) > 0 or tr.get("pending") or not tr.get("last_logged_at"):
                                    continue
                                name_l = str(tr.get("recognized_name") or "Unknown").strip().lower()
                                uid_l = str(tr.get("recognized_id") or "").strip().lower()
                                if name_l in ("", "unknown", "none", "null") and not re.fullmatch(r"u\d+", uid_l):
                                    continue  # never-identified face: do not spam the log
                                if now_relog - tr.get("last_logged_at", 0.0) < relog:
                                    continue
                                relog_det = {k: tr[k] for k in ("x1", "y1", "x2", "y2")}
                                relog_det["recognized_name"] = tr.get("recognized_name", "Unknown")
                                relog_det["recognized_id"] = tr.get("recognized_id", "")
                                relog_det["recognized_status"] = tr.get("recognized_status", "Unknown")
                                relog_det["embedding"] = tr.get("embedding")
                                # Carry the person's age / gender (from the frames already seen)
                                # onto the re-logged event so it is as complete as the first one.
                                if tr.get("ages"):
                                    _a = sorted(int(a) for a in tr["ages"])
                                    relog_det["age"] = _a[len(_a) // 2]
                                _gl = {}
                                for _it in tr.get("genders", []):
                                    _lbl, _w = (_it[0], _it[1]) if isinstance(_it, (list, tuple)) else (_it, 1.0)
                                    _gl[_lbl] = _gl.get(_lbl, 0.0) + float(_w)
                                if _gl:
                                    relog_det["gender"] = "M" if max(_gl, key=_gl.get) == "Male" else "F"
                                new_ev = record_recognition_event(
                                    camera_id, camera["name"], relog_det, frame,
                                    person_box=_person_box_for_face(relog_det, people_all)
                                    if tr.get("source") != "body_reid" else None,
                                    in_roi=_roi_contains_point(
                                        polygon, (relog_det["x1"] + relog_det["x2"]) / 2, (relog_det["y1"] + relog_det["y2"]) / 2))
                                tr["last_logged_at"] = now_relog
                                if new_ev:
                                    tr["event_id"] = new_ev
                    # Unknown people still in view keep their U-/B-code (the 1-minute purge
                    # only removes codes nobody is carrying - see purge_unknown_data()).
                    _live_now = time.monotonic()
                    for tr_ in tracks:
                        for ck_ in ("unknown_code", "body_code"):
                            if tr_.get(ck_):
                                _LIVE_UNKNOWN_CODES[str(tr_[ck_])] = _live_now
                    # Draw the smoothed, tracked coordinates on every output frame.
                    smoothed_faces = dedupe_drawn_boxes(get_smoothed_boxes(frame.shape[1], frame.shape[0]))
                    # Kalman body tracker: ONE persistent box per person (camera-local track
                    # ID), moved by prediction between detector runs. The identity box that
                    # sits on it this frame lends its colour + name; a face box stays a
                    # separate thin box. Replaces the raw person boxes below.
                    body_view = None
                    cross_state["body"] = False   # set True below when body boxes run this frame
                    shown_pids = set()   # registered people already drawn on this frame (one box each)
                    draw_items = []

                    def _faceless_body_event(it, mode):
                        """An EVENT for someone whose face is never seen (back turned the whole time):
                        logged once per body track as Unknown after FACELESS_EVENT_AFTER seconds, inside
                        the detection area. A body that a face ever linked to is left to the face events."""
                        b_ = it["b"]
                        bc = body_cross.get(b_["track_id"])
                        if bc is None or bc.get("_trk") is not body_trk:
                            bc = body_cross[b_["track_id"]] = {"_trk": body_trk}
                        bc["_seen"] = time.monotonic()
                        if it.get("has_face"):
                            bc["_had_face"] = True
                            return
                        if (bc.get("_had_face") or bc.get("_event_logged") or b_["predicted"]
                                or float(b_.get("age", 0.0)) < FACELESS_EVENT_AFTER
                                or current_settings.get("face_recognition", "1") != "1"
                                or (it["pid"] and mode == "keep")):
                            return
                        if _roi_contains_point(polygon, (b_["x1"] + b_["x2"]) / 2.0, b_["y2"] - 2) is False:
                            return   # outside the detection area (same rule as face events)
                        bc["_event_logged"] = True
                        try:
                            record_recognition_event(
                                camera_id, camera["name"],
                                {"recognized_name": "Unknown", "recognized_id": "", "recognized_status": "Unknown",
                                 "match_source": "body", "x1": b_["x1"], "y1": b_["y1"], "x2": b_["x2"], "y2": b_["y2"]},
                                captured_frame, in_roi=True)
                        except Exception as ev_exc:
                            print(f"[Events] Faceless body event not saved: {ev_exc}")

                    def _body_line_crossing(it, mode):
                        """IN/OUT from the BODY box: counted whether or not the face is visible
                        (back turned, head down). Identity = this box's final name: a FACE-proven Authorized /
                        Blocked name, or a Candidate (clothes only) - recorded under the suggested person
                        but marked as Candidate, and never counted as an Authorized visit on its own."""
                        b_ = it["b"]
                        if b_["predicted"] or not line_counting_active():
                            return
                        bc = body_cross.get(b_["track_id"])
                        if bc is None or bc.get("_trk") is not body_trk:
                            bc = body_cross[b_["track_id"]] = {"_trk": body_trk}
                        # A Candidate (clothes only) crosses under the suggested person's ID with status
                        # "Candidate": Access History pairs it with their face-confirmed IN / OUT and marks it.
                        named = mode == "keep" and it["pid"] and it["status"] in ("authorized", "blocked", "candidate")
                        now_bc = time.monotonic()
                        n_id, n_name, n_status = ((it["pid"], it["name"], it["status"].capitalize()) if named
                                                  else ("", "Unknown", "Unknown"))
                        if not named and mode == "keep" and (it.get("ucode") or it.get("face_emb") is not None):
                            # A FACE on this track said "stranger": its Unknown crossings stay Unknown, even
                            # if clothes later suggest a registered person (two people can dress alike).
                            bc["_stranger"] = True
                            bc.pop("_late_rows", None)
                            bc.pop("_named", None)
                        if named and bc.get("_stranger"):
                            bc.pop("_late_rows", None)
                        if named:
                            bc["_named"] = (it["pid"], it["name"], now_bc)
                            # This same track crossed as Unknown a moment ago (the name came late):
                            # that crossing is this person's - moved to them as Candidate.
                            late_ = [c_ for c_ in bc.pop("_late_rows", []) if now_bc - c_["t"] <= ACCESS_LATE_NAME_SECONDS]
                            if late_ and current_settings.get("access_history", "0") == "1":
                                try:
                                    relabel_access_crossings(camera_id, camera["name"], late_, it["pid"], it["name"])
                                except Exception as rl_exc:
                                    print(f"[AccessHistory] Late naming failed: {rl_exc}")
                        elif mode == "keep" and bc.get("_named") and now_bc - bc["_named"][2] <= ACCESS_NAME_HOLD_SECONDS:
                            # Named a moment ago, Unknown on this frame only: still them - but as Candidate.
                            n_id, n_name, n_status = bc["_named"][0], bc["_named"][1], "Candidate"
                            named = True
                        bc.update(recognized_id=n_id, recognized_name=n_name, recognized_status=n_status,
                                  x1=b_["x1"], y1=b_["y1"], x2=b_["x2"], y2=b_["y2"], _seen=now_bc)
                        if not named:
                            # Unknown: keep the U-code / face vector the FACE gave this person (when seen), so
                            # Access History pairs IN and OUT to one visitor; else the body track keeps its own code.
                            if it.get("ucode") and not bc.get("unknown_code"):
                                bc["unknown_code"] = it["ucode"]
                            if it.get("face_emb") is not None:
                                bc["embedding"] = it["face_emb"]
                        # MIDDLE of the body box (centre point) crosses the IN/OUT lines - draw the lines
                        # where the middle of a person's body passes (about waist height).
                        pt = ((b_["x1"] + b_["x2"]) / 2.0, (b_["y1"] + b_["y2"]) / 2.0)
                        prev, bc["_pt"] = bc.get("_pt"), pt
                        if prev is not None:
                            last_before = bc.get("_access_last")
                            try:
                                process_line_crossing(bc, prev, pt)
                            except Exception as line_exc:
                                print(f"[LineCount] Body crossing check failed: {line_exc}")
                            acc_ = bc.get("_access_last")
                            if (acc_ is not None and acc_ is not last_before and acc_["inserted"] and not acc_["known"]
                                    and not bc.get("_stranger")):
                                # Crossed as Unknown: kept so a name that arrives later on this
                                # same track can still claim it (see relabel_access_crossings).
                                bc.setdefault("_late_rows", []).append(dict(acc_, t=now_bc))

                    if body_trk is not None and current_settings.get("person_boxes", "1") == "1":
                        body_view = body_trk.boxes_at(time.monotonic())
                        rec_on = current_settings.get("face_recognition", "1") == "1"
                        settings_diag_on = current_settings.get("reid_diagnostics", "0") == "1"
                        trk_debug_on = current_settings.get("trk_debug", "0") == "1"
                        links = _link_identity_to_bodies(smoothed_faces, body_view)
                        linked_body = {j: i for i, j in links.items()}
                        fh_, fw_ = frame.shape[:2]
                        for j, b in enumerate(body_view):
                            p1 = (max(0, int(b["x1"])), max(0, int(b["y1"])))
                            p2 = (min(fw_ - 1, int(b["x2"])), min(fh_ - 1, int(b["y2"])))
                            if p2[0] <= p1[0] or p2[1] <= p1[1]:
                                continue
                            i = linked_body.get(j)
                            ident = smoothed_faces[i] if i is not None else None
                            # Authorized person's body box stays Authorized while their face is
                            # covered / looking down / too small to read (no face box at all, or
                            # one that reads Unknown): the Kalman body track keeps its ID, so it
                            # carries the last face-confirmed identity for COVERED_FACE_HOLD_SECONDS.
                            now_id = time.monotonic()
                            tid = b["track_id"]
                            ident_label = _identity_color_label(ident, rec_on)[1] if ident is not None else None
                            ident_auth = (ident is not None and rec_on
                                          and str(ident.get("recognized_status") or "").strip().lower() == "authorized"
                                          and bool(str(ident.get("recognized_id") or "").strip()))
                            ident_blk = (ident is not None and rec_on
                                         and str(ident.get("recognized_status") or "").strip().lower() == "blocked")
                            face_fresh = ident is not None and now_id - float(ident.get("face_seen_at", -1e9)) <= 2.0
                            ent = body_identity.get(tid) if rec_on else None
                            if ent is not None and ent.get("trk") is not body_trk:
                                # Track IDs restart at 1 when the body tracker is recreated: an entry from the
                                # old tracker must never name a new person's track.
                                body_identity.pop(tid, None)
                                ent = None
                            # Remember what a FACE just said about this body: an Authorized person, or an Unknown
                            # one. An Unknown face never replaces an Authorized memory (that is a covered face).
                            crowded_now = any(k != j and _plain_iou(b, o) >= 0.30 for k, o in enumerate(body_view))
                            kind_now = "authorized" if (ident_auth and face_fresh) else (
                                "blocked" if (ident_blk and face_fresh) else (
                                "unknown" if (rec_on and ident_label == "Unknown" and face_fresh) else None))
                            if kind_now is not None and not (kind_now == "unknown" and ent is not None and ent["kind"] in ("authorized", "blocked")):
                                pid_now = str(ident.get("recognized_id") or "") if kind_now in ("authorized", "blocked") else ""
                                if ent is None or ent["kind"] != kind_now or ent["id"] != pid_now:
                                    ent = {"trk": body_trk, "kind": kind_now, "embs": [], "chk_t": 0.0, "bad": 0}
                                ent.update(name=ident.get("recognized_name", "") if kind_now in ("authorized", "blocked") else "Unknown",
                                           id=pid_now, t=now_id, verified_t=now_id)   # a real face just proved it
                                if now_id - ent["chk_t"] >= 1.0 and not b["predicted"]:
                                    ent["chk_t"] = now_id
                                    e_ = _body_clothes_emb(captured_frame, b)   # what this person's clothes look like now
                                    if e_ is not None:
                                        ent["embs"] = (ent["embs"] + [e_])[-4:]
                                    if not crowded_now:
                                        cu_, cl_ = _body_colours(captured_frame, b)
                                        old_u, old_l = ent.get("cols") or ([], [])
                                        ent["cols"] = ((old_u + [cu_])[-8:] if cu_ else old_u,
                                                       (old_l + [cl_])[-8:] if cl_ else old_l)
                                        if (kind_now in ("authorized", "blocked") and e_ is not None
                                                and current_settings.get("training_data_collection", "0") == "1"):
                                            _collect_reid_sample(camera_id, tid, captured_frame, b, e_, cu_, cl_,
                                                                 pid_now, ident.get("recognized_similarity"))
                                body_identity[tid] = ent
                            if ent is not None:
                                ent["seen"] = now_id
                            kept = ent if rec_on else None
                            if kept is not None and kept["kind"] == "blocked" and ident_blk:
                                kept = None   # the face itself says Blocked: nothing to carry
                            ident_cand = (ident is not None and rec_on
                                          and str(ident.get("recognized_status") or "").strip().lower() == "candidate")
                            if kept is not None and (ident is None or ident_label in ("", "Unknown")
                                                     or (ident_cand and kept["kind"] in ("authorized", "blocked"))):
                                # (a clothes-only "Candidate" reading never overrides a name the FACE gave this body)
                                # The face is gone (turned, covered, too small) but the body track - and its ID - goes on:
                                # keep the box coloured as before. Clothes only VETO (two clear mismatches in a row = a
                                # different person walked into this track); they are not required, so losing the face
                                # alone never drops the colour.
                                crowded_ = crowded_now
                                if crowded_:
                                    kept["crowd_t"] = now_id   # people overlapping: the tracker may swap IDs here
                                if b.get("state") == "lost" and float(b.get("since_update", 0.0)) > 0.7:
                                    # The detector lost this body for a moment: the track may have been handed to the
                                    # person standing next to it (the original left). Clothes must prove it again.
                                    kept["crowd_t"] = now_id
                                reacq_ok = True
                                if max(float(b.get("reacquired_t", -1e9)), float(kept.get("crowd_t", -1e9))) > float(kept.get("verified_t", -1e9)) and not crowded_:
                                    # This ID came back after a break. Show the name only when the
                                    # clothes prove it is the same person; a clear mismatch forgets it.
                                    reacq_ok = False
                                    e_ = _body_clothes_emb(captured_frame, b) if (kept["embs"] and not b["predicted"]) else None
                                    if e_ is not None and cross_cam_reid is not None:
                                        sim_ = max(cross_cam_reid.cosine(x_, e_) for x_ in kept["embs"])
                                        if _colours_clash(_body_colours(captured_frame, b), kept.get("cols")):
                                            sim_ = min(sim_, 0.0)   # other shirt / trousers colour: not them
                                        if sim_ >= COVERED_BODY_REACQ_SIM:
                                            kept["verified_t"], kept["bad"], reacq_ok = now_id, 0, True
                                        elif sim_ < COVERED_BODY_KEEP_SIM:
                                            kept["bad"] += 1   # one poor reading (counter, turning): a strike, not a verdict
                                    if settings_diag_on and not reacq_ok:
                                        print(f"[BodyID] cam {camera_id}: body #{tid} came back / crossed someone - "
                                              f"{kept['name']} not shown until clothes prove it")
                                if (kept["embs"] and cross_cam_reid is not None and now_id - kept["chk_t"] >= 1.0 and not b["predicted"]
                                        and not crowded_):   # overlapped boxes mix two people's clothes: no judging now
                                    kept["chk_t"] = now_id
                                    e_ = _body_clothes_emb(captured_frame, b)
                                    if e_ is not None:
                                        sim_ = max(cross_cam_reid.cosine(x_, e_) for x_ in kept["embs"])
                                        # Colour names are coarse (a light-blue shirt in shade and a green one both read
                                        # "teal"), so they only count when the clothing match itself is not strong.
                                        clash_ = sim_ < 0.70 and _colours_clash(_body_colours(captured_frame, b), kept.get("cols"))
                                        if clash_ and settings_diag_on:
                                            print(f"[BodyID] cam {camera_id}: body #{tid} clothes colour differs from {kept['name']}")
                                        # very different clothes: one reading is enough
                                        if clash_:
                                            kept["bad"] += 1     # shirt / trousers another colour: 2 reads in a row = drop
                                        else:
                                            kept["bad"] = (2 if sim_ < 0.30 else kept["bad"] + 1) if sim_ < COVERED_BODY_KEEP_SIM else 0
                                        if sim_ >= 0.65 and not clash_ and not crowded_:
                                            kept["embs"] = (kept["embs"] + [e_])[-4:]   # learns the back view
                                if (now_id - kept["t"] <= COVERED_FACE_HOLD_SECONDS and kept["bad"] < 2 and reacq_ok
                                        and not (kept["kind"] == "unknown" and ident is not None)):
                                    held = ({"recognized_name": kept["name"], "recognized_id": kept["id"],
                                             "recognized_status": "Blocked" if kept["kind"] == "blocked" else "Authorized"}
                                            if kept["kind"] in ("authorized", "blocked") else
                                            {"recognized_name": "Unknown", "recognized_id": "", "recognized_status": "Unknown"})
                                    if i is not None:
                                        smoothed_faces[i].update(held)   # the face box takes the same colour (per-frame copy)
                                    held_label = _identity_color_label(held, rec_on)
                                else:
                                    if kept["bad"] >= 2:
                                        body_identity.pop(tid, None)   # a different person - forget the old identity
                                    kept = None
                            elif (kept is not None and kept["kind"] == "unknown" and not face_fresh
                                  and (ident_auth or ident_cand)
                                  and now_id - kept["verified_t"] <= COVERED_FACE_HOLD_SECONDS and kept.get("bad", 0) < 2):
                                # This very body track's FACE said "stranger"; clothing alone (back turned)
                                # now says a registered person. The face wins: two people in similar
                                # clothes look alike from behind, so it stays Unknown.
                                held = {"recognized_name": "Unknown", "recognized_id": "", "recognized_status": "Unknown"}
                                smoothed_faces[i].update(held)
                                held_label = _identity_color_label(held, rec_on)
                                if settings_diag_on:
                                    print(f"[BodyID] cam {camera_id}: body #{tid} kept Unknown - its face was a stranger's, "
                                          f"clothes alone said {ident.get('recognized_name')}")
                            else:
                                kept = None
                            if kept is not None and i is None:
                                color, label = held_label
                            elif i is not None:
                                ident = smoothed_faces[i]
                                color, label = _identity_color_label(ident, rec_on)
                                ident["_linked_body"] = True
                                ident["_body_sized"] = (ident["y2"] - ident["y1"]) >= 0.5 * (b["y2"] - b["y1"])
                            elif (rec_on and float(b.get("age", 0.0)) >= UNKNOWN_BODY_LABEL_AFTER
                                  and _roi_contains_point(polygon, (b["x1"] + b["x2"]) / 2.0, b["y2"] - 2) is not True):
                                # Tracking area only - in the detection area the FACE decides, so someone
                                # walking in is not called Unknown before their face has been read.
                                # Nobody has identified this body (no face box on it, no kept name):
                                # it is an Unknown person - say so at once and keep saying it while
                                # they stand still, instead of a neutral "Person" box.
                                color, label = _identity_color_label({"recognized_status": "Unknown"}, rec_on)
                            else:
                                # Drawn everywhere (ROI too): the same #id box follows the person
                                # from the door into the tracking area. Display only - Re-ID and
                                # naming still respect the Tracking Area setting.
                                color, label = (220, 80, 200), "Person"
                            # Who this box names (for the one-box-per-person rule below).
                            src_ = held if (kept is not None and i is None) else (smoothed_faces[i] if i is not None else None)
                            pid_ = str((src_ or {}).get("recognized_id") or "").strip() if rec_on else ""
                            st_ = str((src_ or {}).get("recognized_status") or "").strip().lower()
                            if st_ in ("", "unknown", "not found"):
                                pid_ = ""
                            if (pid_ and st_ in ("authorized", "blocked") and not b["predicted"]
                                    and global_id_manager is not None
                                    and ((i is not None and face_fresh) or kept is not None)):
                                # Present HERE now with a name a FACE gave (fresh or held). Never a Candidate:
                                # a clothes-only match must not vouch for itself on the next camera.
                                global_id_manager.note_presence(pid_, camera_id)
                            prio_ = ((3 if (i is not None and face_fresh and st_ != "candidate") else
                                      2 if kept is not None else 1),
                                     float(kept.get("verified_t", 0.0)) if kept is not None else now_id,
                                     -float(b.get("age", 0.0)))
                            draw_items.append({"b": b, "p1": p1, "p2": p2, "color": color, "label": label, "pid": pid_,
                                               "name": str((src_ or {}).get("recognized_name") or ""), "status": st_,
                                               "face_emb": (src_ or {}).get("embedding"), "ucode": (src_ or {}).get("unknown_code"),
                                               "has_face": i is not None or kept is not None,
                                               "prio": prio_, "thick": 2 if (i is not None or kept is not None) else 1})
                        # ONE BOX PER REGISTERED PERSON: the same Authorized / Blocked / Candidate person
                        # can't be in two places on one camera. The best-proven box keeps the name (a fresh
                        # face, then the most recently verified, then the older track); a second box with
                        # that name sitting ON the winner is the same person detected twice - not drawn;
                        # one elsewhere is somebody else - shown as Unknown.
                        for it, mode, w_ in _one_box_per_person(draw_items):
                            if mode == "duplicate":
                                continue   # the same person detected twice: only the winner's box is drawn
                            if mode == "other":
                                it["color"], it["label"] = _identity_color_label({"recognized_status": "Unknown"}, rec_on)
                                if settings_diag_on:
                                    print(f"[BodyID] cam {camera_id}: #{it['b']['track_id']} also read as {it['pid']} - "
                                          f"#{w_['b']['track_id']} has that name, this one shown Unknown")
                            elif it["pid"]:
                                shown_pids.add(it["pid"])
                                if it["status"] in ("authorized", "blocked"):   # never Candidate (clothes only)
                                    led_body_statuses.append(it["status"].upper())
                            _body_line_crossing(it, mode)
                            _faceless_body_event(it, mode)
                            b, p1, p2, color = it["b"], it["p1"], it["p2"], it["color"]
                            label = f"{it['label']}  #{b['track_id']}" if it["label"] else f"#{b['track_id']}"
                            if b["predicted"] and (b["since_update"] > 0.5 or b.get("track_state") == "occluded"):
                                _draw_dashed_rect(frame, p1, p2, color)   # hidden behind someone / not seen for a while
                            else:
                                cv2.rectangle(frame, p1, p2, color, it["thick"], cv2.LINE_AA)
                            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                            cv2.rectangle(frame, p1, (p1[0] + tw + 8, p1[1] + th + base + 6), color, -1)
                            cv2.putText(frame, label, (p1[0] + 4, p1[1] + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                        (255, 255, 255), 1, cv2.LINE_AA)
                            if trk_debug_on and b.get("track_state"):
                                _draw_track_debug(frame, b, (p1[0], p1[1] + th + base + 8))
                        live_ids = {b_["track_id"] for b_ in body_view}
                        cross_state["body"] = True
                        for k_ in [k_ for k_, v_ in body_cross.items()
                                   if k_ not in live_ids and time.monotonic() - v_.get("_seen", 0.0) > BODY_MEMORY_SECONDS]:
                            body_cross.pop(k_, None)
                        # Gone for over a minute (left the camera and not back): forget them -
                        # Unknown people's data is not kept longer than BODY_MEMORY_SECONDS.
                        for k_ in [k_ for k_ in body_identity if k_ not in live_ids and
                                   time.monotonic() - body_identity[k_].get("seen", body_identity[k_]["t"]) > BODY_MEMORY_SECONDS]:
                            body_identity.pop(k_, None)
                        # Snapshot for /api/cameras/<id>/tracks (read-only JSON; no images, no masks).
                        # "raw" is the un-annotated frame these boxes belong to (never sent
                        # to the browser) - walk-through enrollment crops the person from it.
                        snap_mono = time.monotonic()
                        worker.track_snapshot = {
                            "t": time.time(), "engine": "kalman", "raw": captured_frame,
                            "tracks": [{"camera_id": int(camera_id), "track_id": b["track_id"],
                                        "box": [round(b["x1"]), round(b["y1"]), round(b["x2"]), round(b["y2"])],
                                        "predicted": b["predicted"], "state": b["state"],
                                        "since_update": round(b["since_update"], 2),
                                        "identity": (_identity_color_label(smoothed_faces[linked_body[j]], rec_on)[1]
                                                     if j in linked_body else None),
                                        "person_id": (str(smoothed_faces[linked_body[j]].get("recognized_id") or "")
                                                      if j in linked_body and rec_on else ""),
                                        "face_age": (round(snap_mono - float(smoothed_faces[linked_body[j]].get("face_seen_at", -1e9)), 2)
                                                     if j in linked_body else None)}
                                       for j, b in enumerate(body_view)]}
                        # Body-sized identity boxes are now drawn as the body box; face boxes stay.
                        smoothed_faces = [f_ for f_ in smoothed_faces
                                          if not (f_.get("_linked_body") and f_.get("_body_sized"))]
                    # People without a visible face (back turned, hood, mask) get a thin purple box.
                    if body_view is None and people_full and current_settings.get("person_boxes", "1") == "1":
                        body_tracking_on = current_settings.get("body_tracking", "0") == "1"
                        tracked_targets = [{k: t.get("target_" + k, t[k]) for k in ("x1", "y1", "x2", "y2")}
                                           for t in tracks]
                        for person in people_full:
                            # Already shown by a tracked (smoothed, named) box: drawing this raw,
                            # lower-rate detection box as well gave 2-3 boxes around one person.
                            if any(box_iou(person, tb) >= DRAW_PERSON_COVERED_IOU for tb in tracked_targets):
                                continue
                            # Same rule the appearance code uses: a face box inside this person box.
                            has_face = face_in_person is not None and any(
                                face_in_person(f_, person) is not None for f_ in smoothed_faces)
                            # With "Track People Without Faces" ON, update_tracks() already
                            # worked out this faceless person's body code this cycle - give
                            # them that code's own colour and a numbered label instead of the
                            # plain "Person (no face)" every faceless box used to share.
                            if has_face:
                                continue  # the face's own box already shows this person
                            display = faceless_display.get(id(person))
                            if display is not None:
                                color, label = display
                            elif body_tracking_on:
                                # A code has not been assigned to this box YET this cycle (just
                                # appeared, or this frame's appearance match missed the threshold)
                                # - "Track People Without Faces" is ON, so the plain "Person (no
                                # face)" text would be misleading (it looks tracked, briefly isn't).
                                # Show the box with no text instead of that label.
                                color, label = (220, 80, 200), None
                            else:
                                color, label = (220, 80, 200), "Person (no face)"
                            cv2.rectangle(frame, (person["x1"], person["y1"]), (person["x2"], person["y2"]), color, 1, cv2.LINE_AA)
                            if label:
                                (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                                ty = max(0, person["y1"])
                                cv2.rectangle(frame, (person["x1"], ty), (person["x1"] + tw + 8, ty + th + base + 6), color, -1)
                                cv2.putText(frame, label, (person["x1"] + 4, ty + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                            (255, 255, 255), 1, cv2.LINE_AA)
                    # Overlay behavior follows the three independent dashboard settings.
                    # Face detection only: light-green box, no text.
                    recognition_on = current_settings.get("face_recognition", "1") == "1"
                    anti_spoof_on = current_settings.get("anti_spoofing", "0") == "1"
                    show_face_boxes = current_settings.get("face_boxes", "0") == "1"
                    body_boxes_drawn = body_view or []
                    for face in smoothed_faces:
                        x1, y1, x2, y2 = (int(face[k]) for k in ("x1", "y1", "x2", "y2"))
                        # A body-tracking identity box (no face visible) vs a real face box.
                        body_sized = bool(face.get("_body_sized")) or str(face.get("source") or "") in ("body", "body_reid")
                        on_body_box = bool(body_boxes_drawn) and any(
                            _plain_iou(face, b_) >= 0.15
                            or (not body_sized and face_in_person is not None and face_in_person(face, b_) is not None)
                            for b_ in body_boxes_drawn)
                        if body_sized and on_body_box:
                            continue   # the smoothed body box already shows this person (and name): ONE box
                        if not body_sized and not show_face_boxes:
                            continue   # face boxes turned off (Settings > Show Face Boxes on Live View)
                        fpid_ = str(face.get("recognized_id") or "").strip()
                        if (fpid_ and fpid_ in shown_pids and not on_body_box
                                and str(face.get("recognized_status") or "").strip().lower() not in ("", "unknown", "not found")):
                            if body_sized:
                                continue   # that person's box is already on screen - not a second one
                            face = dict(face, recognized_name="Unknown", recognized_id="", recognized_status="Unknown")
                        elif fpid_ and not on_body_box:
                            shown_pids.add(fpid_)
                        name = str(face.get("recognized_name", "Unknown"))
                        status = str(face.get("recognized_status", "Unknown")).strip().lower()
                        live_state = str(face.get("liveness", "UNKNOWN")).upper()

                        # Default detection-only color: light green.
                        box_color = (144, 238, 144)  # light green in BGR
                        top_left_label = ""
                        top_right_label = ""

                        if recognition_on:
                            if status == "blocked":
                                box_color = (0, 0, 255)       # red
                                top_left_label = "Blocked"
                            elif name.lower() == "unknown" or status in ("unknown", "not found", ""):
                                box_color = (0, 165, 255)     # orange
                                top_left_label = "Unknown"
                            elif status == "candidate":
                                box_color = (0, 215, 255)     # yellow: clothes-only match, not verified
                                top_left_label = f"Candidate: {name}?"
                            else:
                                box_color = (0, 200, 0)       # green
                                pid = str(face.get("recognized_id", "")).strip()
                                top_left_label = f"{name} ({pid})" if pid else name

                        # Anti-spoof status is shown at the top-right only when enabled.
                        if anti_spoof_on:
                            if live_state == "LIVE":
                                top_right_label = "LIVE"
                                if not recognition_on:
                                    box_color = (0, 200, 0)
                            elif live_state == "SPOOF":
                                top_right_label = "SPOOF"
                                if not recognition_on:
                                    box_color = (0, 0, 255)

                        if face.get("_linked_body"):
                            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
                            top_left_label = ""   # the person's body box shows the name
                        else:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)

                        def draw_tag(text, x, y, color, align_right=False):
                            if not text:
                                return
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            scale, thickness = 0.55, 2
                            (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
                            left = max(0, x - tw if align_right else x)
                            top = max(0, y)
                            bottom = min(frame.shape[0] - 1, top + th + baseline + 8)
                            right = min(frame.shape[1] - 1, left + tw + 10)
                            cv2.rectangle(frame, (left, top), (right, bottom), color, -1)
                            cv2.putText(frame, text, (left + 5, top + th + 3), font,
                                        scale, (255, 255, 255), thickness, cv2.LINE_AA)

                        # Tags sit inside the top edge of the bounding box.
                        if top_left_label:
                            draw_tag(top_left_label, x1, y1, box_color)
                        if top_right_label:
                            draw_tag(top_right_label, x2, y1, (0, 200, 0) if top_right_label == "LIVE" else (0, 0, 220), True)
                else:
                    last_detections = []
                    tracks = []

                # ESP32: this per-frame report only drives the Blocked ALARM; the green / red LEDs
                # blink 2 s when an event is saved (esp32_event_blink in record_recognition_event).
                if (current_settings.get("face_detection", "1") != "1"
                        or current_settings.get("face_recognition", "1") != "1"):
                    esp32_report(camera_id, "UNKNOWN")
                else:
                    valid_statuses = []
                    for tracked_face in tracks:
                        # (no anti-spoofing condition here - removed on request)
                        # LEDs react to the immediate recognition result, so they turn green /
                        # red the moment a face is recognized as Authorized / Blocked - they no
                        # longer wait for the event-confirmation window. (The event LOG still
                        # uses the confirmed result.) The recognition threshold already keeps a
                        # far / blurred frame as "Unknown", so it will not flash a colour.
                        face_name = str(tracked_face.get("recognized_name", "Unknown")).strip().lower()
                        face_status = str(tracked_face.get("recognized_status", "Unknown")).strip().upper()
                        if face_name in ("", "unknown", "none", "null"):
                            continue
                        if face_status == "BLOCKED" or face_status in ("DENIED", "UNAUTHORIZED"):
                            valid_statuses.append("BLOCKED")
                        elif face_status == "AUTHORIZED":
                            valid_statuses.append("AUTHORIZED")

                    # The person's BODY box keeps the face-proven name while the face is turned away /
                    # blurred - the LEDs follow it too, instead of dropping to OFF every such frame.
                    valid_statuses.extend(led_body_statuses)
                    # Fail-safe priority: a blocked live face takes priority over authorized.
                    # This camera only REPORTS; esp32_report() lets the chosen camera drive the board.
                    esp32_report(camera_id, "BLOCKED" if "BLOCKED" in valid_statuses else
                                 "AUTHORIZED" if "AUTHORIZED" in valid_statuses else "UNKNOWN")

                # Limit only browser output, not camera reading or scheduled detection.
                # This avoids spending CPU encoding frames faster than the UI needs.
                output_now = time.monotonic()
                if not has_viewers or output_now - last_output_at < output_interval:
                    continue
                last_output_at = output_now

                # Reduce JPEG/resize workload for smoother browser streaming; camera source resolution is unchanged.
                height, width = frame.shape[:2]
                if width > 960:
                    frame = cv2.resize(frame, (960, max(1, int(height * 960 / width))), interpolation=cv2.INTER_AREA)
                encoded, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                if not encoded:
                    continue
                worker.publish(jpg.tobytes())
        except Exception as exc:
            print(f"[CameraStream {camera_id}] Stream error: {exc}")
        finally:
            flush_pending_events("camera pipeline stopped")
            worker.set_connected(False)
            stop_reader.set()
            if reader_thread is not None and reader_thread.is_alive():
                reader_thread.join(timeout=1.5)
            with EVENT_VIDEO_LOCK:
                active_video = ACTIVE_EVENT_VIDEOS.pop(int(camera_id), None)
                if active_video:
                    try:
                        active_video["writer"].release()
                    except Exception:
                        pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    run()

# ---------------- Background camera workers ----------------
import threading as _threading


class CameraWorker(_threading.Thread):
    """Runs one camera's full pipeline in the background, independent of browsers.

    Dashboards are only viewers: they receive the latest annotated JPEG. Opening
    more dashboards does not add RTSP connections, decoding or AI inference, and
    closing every dashboard does not stop detection, events, counting or ESP32 output.
    """

    def __init__(self, camera_id, name, rtsp_url):
        super().__init__(name=f"CameraWorker-{camera_id}", daemon=True)
        self.camera_id = int(camera_id)
        self.name = name or f"Camera {camera_id}"
        self.rtsp_url = rtsp_url
        self.stop_event = _threading.Event()
        self.connected = False
        self.started_at = time.time()
        self._cond = _threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._jpeg_at = 0.0
        self._viewers = 0
        self.track_snapshot = None   # latest body-tracker boxes (tracker_engine = kalman)
        self._viewer_lock = _threading.Lock()
        # Latest RAW decoded frame (no overlays), for video-capture enrollment.
        # Set by the RTSP reader thread as one (sequence, frame) tuple so a reader
        # never sees a mismatched pair. The array is never drawn on in place (the
        # pipeline always works on a .copy()), so readers may copy it at leisure.
        self._raw = (0, None)

    def set_raw_frame(self, frame):
        self._raw = (self._raw[0] + 1, frame)

    def latest_raw_frame(self):
        """(sequence, frame_or_None) - the newest un-annotated camera frame."""
        return self._raw

    def run(self):
        print(f"[CameraWorker {self.camera_id}] Started for '{self.name}'")
        while not self.stop_event.is_set():
            try:
                _camera_worker_loop(self)
            except Exception as exc:
                print(f"[CameraWorker {self.camera_id}] Pipeline error: {exc}")
            if not self.stop_event.is_set():
                # The pipeline ended unexpectedly; restart it after a short pause.
                self.stop_event.wait(2.0)
        self.set_connected(False)
        with self._cond:
            self._cond.notify_all()
        print(f"[CameraWorker {self.camera_id}] Stopped")

    def stop(self):
        self.stop_event.set()
        with self._cond:
            self._cond.notify_all()

    # --- frames for browser viewers ---
    def publish(self, jpeg_bytes):
        with self._cond:
            self._jpeg = jpeg_bytes
            self._seq += 1
            self._jpeg_at = time.monotonic()
            self._cond.notify_all()

    def wait_frame(self, last_seq, timeout):
        with self._cond:
            if self._seq == last_seq and not self.stop_event.is_set():
                self._cond.wait(timeout)
            return self._jpeg, self._seq, self._jpeg_at

    def add_viewer(self):
        with self._viewer_lock:
            self._viewers += 1

    def remove_viewer(self):
        with self._viewer_lock:
            self._viewers = max(0, self._viewers - 1)

    def viewer_count(self):
        with self._viewer_lock:
            return self._viewers

    # --- connection status shown on the dashboards ---
    def set_connected(self, value):
        value = bool(value)
        if value == self.connected:
            return
        self.connected = value
        db = None
        try:
            db = sqlite3.connect(DB_PATH, timeout=2)
            db.execute("UPDATE cameras SET status=? WHERE id=?",
                       ("Connected" if value else "Disconnected", self.camera_id))
            db.commit()
        except sqlite3.Error as exc:
            print(f"[CameraWorker {self.camera_id}] Could not update camera status: {exc}")
        finally:
            if db is not None:
                db.close()


CAMERA_WORKERS = {}
CAMERA_WORKERS_LOCK = _threading.RLock()
_workers_started = False


def _ai_live_status():
    """Live (in-memory) state for the AI assistant's system_status tool - no secrets, no paths."""
    now_ = time.monotonic()
    with CAMERA_WORKERS_LOCK:
        workers = list(CAMERA_WORKERS.values())
    cams = []
    for w in workers:
        at = getattr(w, "_jpeg_at", None)
        cams.append({"camera": w.name, "running": True, "receiving_video": bool(getattr(w, "connected", False)),
                     "last_frame_seconds_ago": round(now_ - at, 1) if at else None})
    esp = _esp32_status()
    return {"cameras_running": cams,
            "esp32": {"connected": esp["connected"], "port": esp["port"], "led_now": esp["led"],
                      "alarm_armed_on_board": esp["armed"]}}


if ai_agent is not None:
    ai_agent.LIVE_STATUS = _ai_live_status


def _load_camera_row(camera_id):
    db = None
    try:
        db = sqlite3.connect(DB_PATH, timeout=2)
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT id, name, rtsp_url, enabled FROM cameras WHERE id=?", (int(camera_id),)).fetchone()
        if row is None:
            return None
        row = dict(row)
        row["rtsp_url"] = decrypt_secret(row["rtsp_url"])
        return row
    except sqlite3.Error:
        return None
    finally:
        if db is not None:
            db.close()


def ensure_camera_worker(camera_id):
    """Return the running worker for a camera, (re)starting it if needed."""
    if cv2 is None:
        return None
    row = _load_camera_row(camera_id)
    with CAMERA_WORKERS_LOCK:
        current = CAMERA_WORKERS.get(int(camera_id))
        if not row or not row["enabled"] or not row["rtsp_url"]:
            if current is not None:
                current.stop()
                CAMERA_WORKERS.pop(int(camera_id), None)
            return None
        if (current is not None and current.is_alive() and not current.stop_event.is_set()
                and current.rtsp_url == row["rtsp_url"] and current.name == row["name"]):
            return current
        if current is not None:
            current.stop()  # camera URL/name changed: replace the worker
        worker = CameraWorker(row["id"], row["name"], row["rtsp_url"])
        CAMERA_WORKERS[int(camera_id)] = worker
        worker.start()
        return worker


def stop_camera_worker(camera_id):
    with CAMERA_WORKERS_LOCK:
        worker = CAMERA_WORKERS.pop(int(camera_id), None)
    if worker is not None:
        worker.stop()


def start_all_camera_workers():
    """Start a worker for every enabled camera (safe to call more than once)."""
    global _workers_started
    apply_osnet_model_choice()   # before any camera computes a clothing vector
    if cv2 is None:
        print("[CameraWorker] OpenCV missing; camera workers not started.")
        return
    db = None
    try:
        db = sqlite3.connect(DB_PATH, timeout=2)
        ids = [r[0] for r in db.execute("SELECT id FROM cameras WHERE enabled=1 AND rtsp_url<>''").fetchall()]
    except sqlite3.Error as exc:
        print(f"[CameraWorker] Could not read cameras: {exc}")
        return
    finally:
        if db is not None:
            db.close()
    _workers_started = True
    for camera_id in ids:
        ensure_camera_worker(camera_id)


def stop_all_camera_workers():
    with CAMERA_WORKERS_LOCK:
        workers = list(CAMERA_WORKERS.values())
        CAMERA_WORKERS.clear()
    for worker in workers:
        worker.stop()
    for worker in workers:
        worker.join(timeout=3.0)


def camera_worker_status():
    with CAMERA_WORKERS_LOCK:
        workers = list(CAMERA_WORKERS.values())
    return {str(w.camera_id): {"name": w.name, "running": w.is_alive(), "connected": w.connected,
                               "viewers": w.viewer_count(),
                               "uptime_seconds": int(time.time() - w.started_at)} for w in workers}


@app.before_request
def _start_workers_once():
    # Covers launching with 'flask run'; normally workers start in __main__.
    if not _workers_started:
        start_all_camera_workers()


_placeholder_cache = {}


def _placeholder_jpeg(text):
    """Small 'connecting' image so the browser shows a message instead of hanging."""
    if text in _placeholder_cache:
        return _placeholder_cache[text]
    import numpy as np
    img = np.full((360, 640, 3), (63, 36, 20), dtype=np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(img, text, ((640 - tw) // 2, (360 + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (240, 240, 240), 2, cv2.LINE_AA)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    data = jpg.tobytes() if ok else b""
    _placeholder_cache[text] = data
    return data


@app.route("/camera-stream/<int:camera_id>")
@login_required
def camera_stream(camera_id):
    """MJPEG viewer: sends frames produced by the camera's background worker."""
    if cv2 is None:
        abort(503, description="OpenCV missing. Run: python -m pip install opencv-python")
    worker = ensure_camera_worker(camera_id)
    if worker is None:
        abort(404, description="Camera not found, disabled, or RTSP URL is empty.")

    def generate():
        current = worker
        current.add_viewer()
        try:
            last_seq = -1
            last_sent = 0.0
            while True:
                jpeg, seq, produced_at = current.wait_frame(last_seq, 2.0)
                if current.stop_event.is_set():
                    # Camera was edited: follow the replacement worker; if deleted, end the stream.
                    replacement = ensure_camera_worker(camera_id)
                    if replacement is None or replacement is current:
                        break
                    current.remove_viewer()
                    current = replacement
                    current.add_viewer()
                    last_seq = -1
                    continue
                now = time.monotonic()
                if jpeg and seq != last_seq and now - produced_at < 5.0:
                    last_seq = seq
                    data = jpeg
                elif now - last_sent >= 2.0:
                    data = _placeholder_jpeg("Connecting to camera..." if not current.connected
                                             else "Waiting for video...")
                else:
                    continue
                last_sent = now
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
        finally:
            current.remove_viewer()

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "X-Accel-Buffering": "no"}
    )


@app.route("/live-view")
@login_required
def live_view():
    """Multi-camera wall: pick cameras on the left, switch 1/2/4/9 grid layouts.
    Each visible tile streams the same MJPEG feed used by the dashboard."""
    cameras = get_db().execute(
        "SELECT id, name, resolution, fps, status, enabled FROM cameras ORDER BY id"
    ).fetchall()
    return render_template("live_view.html", user=g.user, cameras=cameras)


@app.route("/api/events/live")
@login_required
def api_live_events():
    """Return new recognition events for the admin dashboard polling UI."""
    # Event logging OFF disables new database writes only. Existing rows remain visible.
    try:
        after_id = max(0, int(request.args.get("after", "0")))
    except (TypeError, ValueError):
        after_id = 0

    rows = get_db().execute(
        """SELECT e.id, e.person_name, e.camera_name, e.status, e.event_time, e.image_filename, e.match_source,
                  e.person_id AS raw_person_id,
                  COALESCE((
                    SELECT p.person_id FROM people p
                    WHERE TRIM(COALESCE(e.person_name, '')) <> ''
                      AND lower(TRIM(e.person_name)) NOT IN ('unknown', '-', 'none')
                      AND lower(trim(p.name)) = lower(trim(e.person_name))
                    ORDER BY p.person_id
                    LIMIT 1
                  ), '-') AS display_person_id
           FROM events e
           WHERE e.id > ?
           ORDER BY e.id ASC
           LIMIT 100""",
        (after_id,)
    ).fetchall()

    return jsonify(
        ok=True,
        events=[{
            "id": row["id"],
            "person_id": row["display_person_id"] or "-",
            "person_name": row["person_name"] or "Unknown",
            "camera_name": row["camera_name"] or "—",
            "status": row["status"] or "Unknown",
            "event_time": row["event_time"] or "",
            "image_url": ("/static/" + row["image_filename"].lstrip("/\\").replace("\\", "/")) if row["image_filename"] else None,
            # Same rule as /api/events/page's 'can_save_to_reid': only a genuine
            # face-confirmed, registered (Authorized/Blocked) event with an image
            # may be manually saved as that person's Re-ID clothing/body profile.
            "can_save_to_reid": bool(
                (row["match_source"] or "face") == "face"
                and str(row["status"] or "").strip().lower() in ("authorized", "blocked", "denied", "unauthorized")
                and str(row["raw_person_id"] or "").strip()
                and row["image_filename"]),
        } for row in rows]
    )


# ---------------- Settings page (camera, detection, alarm, users) ----------------
import re as _re


def _mask_rtsp(url):
    """Hide the password in rtsp://user:password@host URLs for display."""
    # Greedy up to the last '@' before the host, so passwords that contain '@' are fully hidden.
    return _re.sub(r"(rtsp://[^:/@\s]+:)[^/\s]*@", r"\1****@", str(url or ""), flags=_re.I)


def _esp32_status():
    connected = esp32_serial is not None and bool(getattr(esp32_serial, "is_open", False))
    return {"connected": connected, "port": esp32_port_in_use, "baud": ESP32_BAUD,
            "pyserial_installed": serial is not None, "error": "" if connected else esp32_last_error,
            "led": esp32_last_status or "UNKNOWN", "armed": bool(esp32_alarm_enabled),
            "signal_camera": esp32_signal_camera(),
            "source_camera": esp32_signal_source.get("camera"),
            "board_log": [f"{t} {l}" for t, l, _ in list(esp32_board_log)[-8:]]}


@app.route("/admin/settings")
@admin_required
def admin_settings():
    db = get_db()
    cameras = [dict(c) for c in db.execute("SELECT * FROM cameras ORDER BY id").fetchall()]
    for c in cameras:
        c["rtsp_display"] = _mask_rtsp(decrypt_secret(c.get("rtsp_url")))
        c.pop("rtsp_url", None)  # never send the stored value to the page
    users = db.execute("SELECT id, username, full_name, email, department, role FROM users ORDER BY role, username").fetchall()
    people = db.execute("SELECT * FROM people ORDER BY id DESC").fetchall()
    return render_template("settings.html", user=g.user, settings=get_settings(), cameras=cameras,
                           users=users, people=people, esp32=_esp32_status(),
                           osnet_models={k: v[0] for k, v in OSNET_MODELS.items() if v[1].is_file()},
                           osnet_active=osnet_model_key(),
                           person_info=get_person_info() if get_person_info else {"model_available": False, "error": "person_detection.py not available"},
                           ai_providers=(ai_agent.PROVIDERS if ai_agent else {}),
                           ai_key=(ai_agent.masked_key(get_settings().get("ai_provider", "gemini")) if ai_agent else ""),
                           ai_key_source=(ai_agent.key_source(get_settings().get("ai_provider", "gemini")) if ai_agent else ""),
                           ai_usage=_ai_usage_today(db))


@app.route("/api/esp32-status")
@admin_required
def esp32_status_api():
    return jsonify(ok=True, alarm_enabled=get_settings().get("alarm_enabled", "0") == "1", **_esp32_status())


@app.route("/admin/esp32/reconnect", methods=["POST"])
@admin_required
def esp32_reconnect():
    """Re-open the ESP32 serial port (e.g. after plugging it in) and restore the saved alarm state."""
    global esp32_serial
    with esp32_lock:
        if esp32_serial is not None:
            try:
                esp32_serial.close()
            except Exception:
                pass
            esp32_serial = None
    connect_esp32()
    status = _esp32_status()
    if status["connected"]:
        # Re-assert the saved armed state to the freshly connected board.
        apply_alarm_armed(get_settings().get("alarm_enabled", "0") == "1")
        return jsonify(ok=True, message=f"ESP32 connected on {esp32_port_in_use}.", **status)
    return jsonify(ok=False, message=f"ESP32 not connected ({status.get('error') or 'no port'}). Check the USB cable / COM "
                                     "port and close the Arduino Serial Monitor or esp32_led.py tester.", **status), 503


@app.route("/admin/esp32/settings", methods=["POST"])
@admin_required
def esp32_settings():
    """Which camera drives the ESP32, and (optionally) its COM port."""
    payload = request.get_json(silent=True) or {}
    db = get_db()
    msg = []
    if "camera" in payload:
        cam = str(payload.get("camera") or "all").strip()
        valid = {"all"} | {str(r[0]) for r in db.execute("SELECT id FROM cameras").fetchall()}
        if cam not in valid:
            return jsonify(ok=False, message="Unknown camera."), 400
        save_settings({"esp32_camera": cam})
        _esp32_choice_cache["at"] = -1e9
        name = "all cameras" if cam == "all" else (db.execute("SELECT name FROM cameras WHERE id=?", (int(cam),)).fetchone() or ["?"])[0]
        msg.append(f"ESP32 now follows {name}.")
    if "port" in payload:
        port = str(payload.get("port") or "").strip().upper()
        if port and not _re.fullmatch(r"COM\d{1,3}|/DEV/[A-Z0-9_/]+", port):
            return jsonify(ok=False, message="Port must look like COM3."), 400
        save_settings({"esp32_port": port})
        msg.append(f"Port set to {port or 'automatic'} - press Reconnect.")
    return jsonify(ok=True, message=" ".join(msg) or "Nothing changed.", **_esp32_status())


@app.route("/admin/esp32/test", methods=["POST"])
@admin_required
def esp32_test_lights():
    """Green 2 s -> red 2 s -> off, and report what the board answered."""
    global esp32_test_until, esp32_last_status
    if esp32_serial is None or not getattr(esp32_serial, "is_open", False):
        return jsonify(ok=False, message="ESP32 not connected - press Reconnect first.", **_esp32_status()), 503
    esp32_test_until = time.monotonic() + 7.0
    was_armed = esp32_alarm_enabled
    start = esp32_board_seq
    try:
        if not was_armed:
            send_esp32_command("ALARM_ON")      # the firmware ignores LED commands while its alarm is OFF
        for cmd, wait in (("AUTHORIZED", 2.0), ("BLOCKED", 2.0), ("UNKNOWN", 0.6)):
            send_esp32_command(cmd)
            time.sleep(wait)
        if not was_armed:
            send_esp32_command("ALARM_OFF")
            time.sleep(0.4)
    finally:
        esp32_last_status = None
        esp32_test_until = 0.0
    replies = [l for _, l, q in list(esp32_board_log) if q > start]
    ok = any("AUTHORIZED" in r for r in replies) and any("BLOCKED" in r for r in replies)
    return jsonify(ok=ok, replies=replies,
                   message=("Board confirmed: green, red, off." if ok else
                            "The board did not confirm the colours - check wiring / firmware."), **_esp32_status())


_USERNAME_RE = _re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


MIN_PASSWORD = {"admin": 12, "user": 6}


def _password_problem(password, confirm, role):
    need = MIN_PASSWORD.get(role, 6)
    if len(password) < need:
        return f"{'Admin' if role == 'admin' else 'User'} passwords must be at least {need} characters."
    if password != confirm:
        return "Passwords do not match."
    return None


def _admin_count(db):
    return db.execute("SELECT COUNT(*) FROM users WHERE role='admin'").fetchone()[0]


@app.route("/admin/users/add", methods=["POST"])
@admin_required
def add_user():
    db = get_db()
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    role = request.form.get("role", "user")
    if not _USERNAME_RE.match(username):
        flash("Username must be 3–32 characters: letters, numbers, dot, dash or underscore.", "error")
    elif role not in ("admin", "user"):
        flash("Invalid role.", "error")
    elif _password_problem(password, request.form.get("confirm_password", ""), role):
        flash(_password_problem(password, request.form.get("confirm_password", ""), role), "error")
    else:
        try:
            db.execute("""INSERT INTO users(username,password_hash,role,full_name,email,department)
                          VALUES(?,?,?,?,?,?)""",
                       (username, generate_password_hash(password), role,
                        request.form.get("full_name", "").strip(), request.form.get("email", "").strip(),
                        request.form.get("department", "").strip()))
            db.commit()
            flash(f"{'Admin' if role == 'admin' else 'User'} account '{username}' created.", "success")
        except sqlite3.IntegrityError:
            flash(f"Username '{username}' already exists.", "error")
    return redirect(url_for("admin_settings") + "#users")


@app.route("/admin/users/<int:user_id>/edit", methods=["POST"])
@admin_required
def edit_user(user_id):
    db = get_db()
    target = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    if not target:
        flash("User not found.", "error")
        return redirect(url_for("admin_settings") + "#users")
    role = request.form.get("role", target["role"])
    if role not in ("admin", "user"):
        flash("Invalid role.", "error")
    elif target["role"] == "admin" and role != "admin" and (user_id == g.user["id"] or _admin_count(db) <= 1):
        flash("You cannot remove admin rights from your own account or from the last admin.", "error")
    else:
        db.execute("UPDATE users SET full_name=?, email=?, department=?, role=? WHERE id=?",
                   (request.form.get("full_name", "").strip(), request.form.get("email", "").strip(),
                    request.form.get("department", "").strip(), role, user_id))
        db.commit()
        flash(f"User '{target['username']}' updated.", "success")
    return redirect(url_for("admin_settings") + "#users")


@app.route("/admin/users/<int:user_id>/password", methods=["POST"])
@admin_required
def change_user_password(user_id):
    """Set a new password. Changing your own password also needs your current password."""
    db = get_db()
    target = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    if not target:
        flash("User not found.", "error")
        return redirect(url_for("admin_settings") + "#users")
    password = request.form.get("password", "")
    problem = _password_problem(password, request.form.get("confirm_password", ""), target["role"])
    if user_id == g.user["id"] and not check_password_hash(target["password_hash"], request.form.get("current_password", "")):
        flash("Current password is incorrect.", "error")
    elif problem:
        flash(problem, "error")
    else:
        db.execute("UPDATE users SET password_hash=? WHERE id=?", (generate_password_hash(password), user_id))
        db.commit()
        flash(f"Password changed for '{target['username']}'.", "success")
    return redirect(url_for("admin_settings") + "#users")


@app.route("/admin/users/<int:user_id>/delete", methods=["POST"])
@admin_required
def delete_user(user_id):
    db = get_db()
    target = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    if not target:
        flash("User not found.", "error")
    elif user_id == g.user["id"]:
        flash("You cannot delete the account you are logged in with.", "error")
    elif target["role"] == "admin" and _admin_count(db) <= 1:
        flash("You cannot delete the last admin account.", "error")
    else:
        db.execute("DELETE FROM users WHERE id=?", (user_id,))
        db.commit()
        flash(f"User '{target['username']}' deleted.", "success")
    return redirect(url_for("admin_settings") + "#users")


@app.route("/admin/alarm/toggle", methods=["POST"])
@admin_required
def toggle_alarm_system():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")

    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid alarm state."), 400

    # Always save the choice and set the armed state, even if the ESP32 is offline.
    # The alarm then activates as soon as the board (re)connects, instead of the
    # toggle failing and the alarm silently never arming.
    save_settings({"alarm_enabled": "1" if enabled else "0"})
    apply_alarm_armed(enabled)
    connected = esp32_serial is not None and getattr(esp32_serial, "is_open", False)
    if enabled:
        message = ("Alarm is ON. A blocked face will trigger the alarm."
                   if connected else
                   "Alarm is ON and saved. It will activate when the ESP32 reconnects.")
    else:
        message = "Alarm is OFF."
    return jsonify(ok=True, enabled=enabled, connected=connected, message=message)

@app.route("/admin/cameras/<int:camera_id>/status", methods=["POST"])
@admin_required
def set_camera_status(camera_id):
    # Status must be verified by the RTSP test endpoint, never manually forced.
    get_db().execute("UPDATE cameras SET status='Disconnected' WHERE id=?", (camera_id,))
    get_db().commit()
    flash("Use Test Connection to verify the real RTSP stream.", "error")
    return redirect(url_for("admin_settings") + "#cameras")

@app.route("/admin/settings", methods=["POST"])
@admin_required
def update_settings():
    values = {
    "face_detection": "1" if request.form.get("face_detection") == "on" else "0",
    "face_recognition": "1" if request.form.get("face_recognition") == "on" else "0",
    "anti_spoofing": "1" if "1" in request.form.getlist("anti_spoofing") else "0",
    "confidence": request.form.get("confidence", "0.40"),
    "detection_area": request.form.get("detection_area", "ROI Only"),
    "min_person_size": request.form.get("min_person_size", "50"),
    "person_fps": request.form.get("person_fps", "3"),
    "recognition_threshold": request.form.get("recognition_threshold", "0.42"),
    "uncertain_margin": request.form.get("uncertain_margin", "0.12"),
    "tracker_engine": request.form.get("tracker_engine", "legacy"),
    "trk_max_predict_seconds": request.form.get("trk_max_predict_seconds", "1.0"),
    "trk_max_lost_seconds": request.form.get("trk_max_lost_seconds", "3"),
    "trk_min_hits": request.form.get("trk_min_hits", "2"),
    "trk_smooth_tau": request.form.get("trk_smooth_tau", "0.06"),
    "trk_debug": "1" if request.form.get("trk_debug") == "1" else "0",
    "trk_mask_nms": "1" if request.form.get("trk_mask_nms") == "1" else "0",
}

# Alarm setting එක මේ form එකෙන් වෙනස් නොකරන්න.
    try:
        confidence = float(values["confidence"])
        if not 0.1 <= confidence <= 0.99:
            raise ValueError
        values["confidence"] = f"{confidence:.2f}"
        if values["detection_area"] not in ("ROI Only", "Full Frame"):
            values["detection_area"] = "ROI Only"
        values["min_person_size"] = str(max(10, min(1000, int(values["min_person_size"]))))
        if values["person_fps"] not in ("1", "2", "3", "5"):
            values["person_fps"] = "3"
        threshold = float(values["recognition_threshold"])
        if not 0.25 <= threshold <= 0.80:
            raise ValueError
        values["recognition_threshold"] = f"{threshold:.2f}"
        if values["uncertain_margin"] not in ("0", "0.08", "0.12", "0.16"):
            values["uncertain_margin"] = "0.12"
        for key, default in (("tracker_engine", "legacy"), ("trk_max_predict_seconds", "1.0"),
                             ("trk_max_lost_seconds", "3"), ("trk_min_hits", "2"), ("trk_smooth_tau", "0.06")):
            if values[key] not in PER_CAMERA_SETTINGS[key][1]:
                values[key] = default
    except (ValueError, TypeError):
        flash("Detection settings invalid.", "error")
        return redirect(url_for("admin_settings") + "#detection")
    save_settings(values)
    flash("Settings saved.", "success")
    return redirect(url_for("admin_settings") + "#detection")


@app.route("/admin/camera-settings/<int:camera_id>", methods=["GET"])
@admin_required
def get_camera_settings(camera_id):
    """Effective per-camera values (override if set, else the global value)."""
    db = get_db()
    cam = db.execute("SELECT id, name FROM cameras WHERE id=?", (camera_id,)).fetchone()
    if not cam:
        return jsonify(ok=False, message="Camera not found."), 404
    glob = dict(db.execute("SELECT setting_key, setting_value FROM app_settings").fetchall())
    overrides = dict(db.execute(
        "SELECT setting_key, setting_value FROM camera_settings WHERE camera_id=?",
        (camera_id,)).fetchall())
    out = {}
    for key in PER_CAMERA_KEYS:
        gv = glob.get(key, "")
        is_over = key in overrides
        out[key] = {"value": overrides[key] if is_over else gv,
                    "overridden": is_over, "global": gv}
    return jsonify(ok=True, camera_id=cam["id"], camera_name=cam["name"],
                   override_count=len(overrides), settings=out)


@app.route("/admin/camera-settings/<int:camera_id>", methods=["POST"])
@admin_required
def save_camera_settings(camera_id):
    """Save or clear this camera's overrides. A value of null/'__default__'
    clears that key (the camera falls back to the global value)."""
    db = get_db()
    cam = db.execute("SELECT id FROM cameras WHERE id=?", (camera_id,)).fetchone()
    if not cam:
        return jsonify(ok=False, message="Camera not found."), 404
    payload = request.get_json(silent=True) or {}
    if payload.get("reset"):
        db.execute("DELETE FROM camera_settings WHERE camera_id=?", (camera_id,))
        db.commit()
        return jsonify(ok=True, cleared=True, saved=0,
                       message="This camera now uses the global settings.")
    changes = payload.get("settings")
    if not isinstance(changes, dict):
        return jsonify(ok=False, message="No settings provided."), 400
    saved = cleared = 0
    for key, raw in changes.items():
        if key not in PER_CAMERA_KEYS:
            continue
        if raw is None or raw == "__default__":
            db.execute("DELETE FROM camera_settings WHERE camera_id=? AND setting_key=?",
                       (camera_id, key))
            cleared += 1
            continue
        val = _coerce_setting_value(key, raw)
        if val is None:
            return jsonify(ok=False, message="Invalid value for " + key + "."), 400
        db.execute(
            "INSERT INTO camera_settings(camera_id, setting_key, setting_value, updated_at) "
            "VALUES(?,?,?,datetime('now','localtime')) "
            "ON CONFLICT(camera_id, setting_key) DO UPDATE SET "
            "setting_value=excluded.setting_value, updated_at=excluded.updated_at",
            (camera_id, key, val))
        saved += 1
    db.commit()
    return jsonify(ok=True, saved=saved, cleared=cleared,
                   message="Saved for this camera.")


@app.route("/admin/face-detection/toggle", methods=["POST"])
@admin_required
def toggle_face_detection():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid face detection state."), 400
    save_settings({"face_detection": "1" if enabled else "0"})
    return jsonify(
        ok=True,
        enabled=enabled,
        message="Face detection enabled." if enabled else "Face detection disabled."
    )

@app.route("/admin/face-recognition/toggle", methods=["POST"])
@admin_required
def toggle_face_recognition():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid face recognition state."), 400
    save_settings({"face_recognition": "1" if enabled else "0"})
    return jsonify(
        ok=True,
        enabled=enabled,
        message="Face recognition enabled." if enabled else "Face recognition disabled."
    )


@app.route("/admin/anti-spoofing/toggle", methods=["POST"])
@admin_required
def toggle_anti_spoofing():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid anti-spoofing state."), 400
    save_settings({"anti_spoofing": "1" if enabled else "0"})
    return jsonify(ok=True, enabled=enabled,
                   message="Anti-spoofing enabled." if enabled else "Anti-spoofing disabled.")


def _toggle_setting(key, on_msg, off_msg):
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid state."), 400
    save_settings({key: "1" if enabled else "0"})
    return jsonify(ok=True, enabled=enabled, message=on_msg if enabled else off_msg)


@app.route("/admin/person-detection/toggle", methods=["POST"])
@admin_required
def toggle_person_detection():
    payload = request.get_json(silent=True) or {}
    if payload.get("enabled") is True and not (person_model_path and person_model_path()):
        return jsonify(ok=False, message="Model file models/yolo11n-seg.onnx not found. Run export_yolo_model.bat first."), 400
    return _toggle_setting("person_detection", "Person detection enabled.", "Person detection disabled.")


# ---------------- AI Assistant ----------------
AI_CHAT_LOCK = __import__("threading").Lock()


def _ai_config(settings=None):
    settings = settings or get_settings()
    return {k[3:]: settings.get(k, "") for k in settings if k.startswith("ai_")}


def _ai_usage_today(db):
    row = db.execute("SELECT questions, requests FROM ai_usage WHERE day=date('now','localtime')").fetchone()
    return {"questions": row[0], "requests": row[1]} if row else {"questions": 0, "requests": 0}


def _ai_allowed():
    """(allowed, message) for the current user."""
    if ai_agent is None:
        return False, "AI Assistant module (ai_agent.py) is missing."
    settings = get_settings()
    if settings.get("ai_enabled", "0") != "1":
        return False, "AI Assistant is turned off. An admin can turn it on in System Settings → AI Assistant."
    if acting_role() != "admin" and settings.get("ai_user_access", "1") != "1":
        return False, "AI Assistant is only available to admins."
    return True, ""


def _static_url(rel):
    rel = str(rel or "").replace("\\", "/").lstrip("/")
    if not rel or ".." in rel:
        return None
    path = Path(app.static_folder or "static") / rel
    return url_for("static", filename=rel) if path.is_file() else None


def _resolve_media(refs):
    """[E152, A12] -> cards with image / video URLs, resolved locally (never sent to the AI provider)."""
    cards, db = [], get_db()
    for ref in refs or []:
        ref = str(ref).upper()
        if not re.fullmatch(r"[EA]\d{1,10}", ref):
            continue
        if ref[0] == "E":
            row = db.execute("SELECT id, event_time, status, person_id, person_name, camera_name, image_filename, video_filename "
                             "FROM events WHERE id=?", (int(ref[1:]),)).fetchone()
            if not row:
                continue
            image, video = _static_url(row["image_filename"]), _static_url(row["video_filename"])
            if not image and not video:
                continue
            name = row["person_name"] if row["person_name"] and row["person_name"].lower() not in ("unknown", "-") else "Unknown"
            cards.append({"ref": ref, "kind": "event", "time": row["event_time"], "status": row["status"] or "Unknown",
                          "title": f"{name} ({row['person_id']})" if row["person_id"] else name, "camera": row["camera_name"] or "",
                          "images": [{"url": image, "label": "Snapshot"}] if image else [], "video": video,
                          "player": url_for("play_event_video", event_id=row["id"]) if video else None})
        else:
            row = db.execute("SELECT id, person_id, person_name, person_type, in_time, out_time, in_camera_name, in_snapshot, out_snapshot "
                             "FROM access_history WHERE id=?", (int(ref[1:]),)).fetchone()
            if not row:
                continue
            images = [{"url": u, "label": l} for u, l in ((_static_url(row["in_snapshot"]), "IN"), (_static_url(row["out_snapshot"]), "OUT")) if u]
            if not images:
                continue
            name = row["person_name"] if row["person_name"] and row["person_name"].lower() != "unknown" else "Unknown"
            cards.append({"ref": ref, "kind": "visit", "time": row["in_time"] or row["out_time"], "status": row["person_type"] or "Unknown",
                          "title": f"{name} ({row['person_id']})" if row["person_id"] else name, "camera": row["in_camera_name"] or "",
                          "images": images, "video": None, "player": None,
                          "out_time": row["out_time"]})
    return cards


@app.context_processor
def inject_ai_widget():
    """Show the floating AI chat button on the dashboards when the current user may use it."""
    try:
        if not session.get("user_id") or ai_agent is None:
            return {"ai_widget": False}
        settings = get_settings()
        if settings.get("ai_enabled", "0") != "1":
            return {"ai_widget": False}
        row = get_db().execute("SELECT role FROM users WHERE id=?", (session["user_id"],)).fetchone()
        if row is None:
            return {"ai_widget": False}
        if acting_role(row) != "admin" and settings.get("ai_user_access", "1") != "1":
            return {"ai_widget": False}
        provider = settings.get("ai_provider", "gemini")
        return {"ai_widget": True, "ai_widget_info": {
            "provider": ai_agent.PROVIDERS.get(provider, {}).get("label", provider),
            "model": settings.get("ai_model", ""), "masked": settings.get("ai_mask_names", "1") == "1",
            "limit": settings.get("ai_daily_limit", "150")}}
    except Exception:
        return {"ai_widget": False}


@app.route("/ai-assistant")
@login_required
def ai_assistant_page():
    allowed, message = _ai_allowed()
    settings = get_settings()
    provider = settings.get("ai_provider", "gemini")
    return render_template("ai_assistant.html", user=g.user, settings=settings, allowed=allowed, blocked_message=message,
                           provider_label=(ai_agent.PROVIDERS.get(provider, {}).get("label", provider) if ai_agent else provider),
                           usage=_ai_usage_today(get_db()))


@app.route("/api/agent/history")
@login_required
def ai_history():
    rows = get_db().execute("""SELECT role, content, tools, media, created_at FROM ai_chat_messages
                               WHERE user_id=? ORDER BY id DESC LIMIT 60""", (g.user["id"],)).fetchall()
    return jsonify(ok=True, messages=[{"role": r["role"], "content": r["content"], "tools": [t for t in r["tools"].split(",") if t],
                                       "media": _resolve_media([m for m in (r["media"] or "").split(",") if m]),
                                       "time": r["created_at"]} for r in reversed(rows)])


@app.route("/api/agent/clear", methods=["POST"])
@login_required
def ai_clear():
    db = get_db()
    db.execute("DELETE FROM ai_chat_messages WHERE user_id=?", (g.user["id"],))
    db.commit()
    return jsonify(ok=True)


@app.route("/api/agent/chat", methods=["POST"])
@login_required
def ai_chat():
    allowed, message = _ai_allowed()
    if not allowed:
        return jsonify(ok=False, message=message), 403
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("message") or "").strip()
    if not question:
        return jsonify(ok=False, message="Type a question first."), 400
    db = get_db()
    settings = get_settings()
    try:
        limit = max(1, int(settings.get("ai_daily_limit", "150")))
    except ValueError:
        limit = 150
    if _ai_usage_today(db)["questions"] >= limit:
        return jsonify(ok=False, message=f"Today's AI question limit ({limit}) was reached. It resets at midnight."), 429
    history = [(r["role"], r["content"]) for r in reversed(db.execute(
        "SELECT role, content FROM ai_chat_messages WHERE user_id=? ORDER BY id DESC LIMIT 6", (g.user["id"],)).fetchall())]
    started = time.monotonic()
    try:
        # One question at a time keeps free-tier rate limits (requests per minute) safe.
        with AI_CHAT_LOCK:
            result = ai_agent.ask(DB_PATH, question, history, _ai_config(settings))
    except ai_agent.AgentError as exc:
        return jsonify(ok=False, message=str(exc)), 502
    except Exception as exc:
        print(f"[AIAssistant] Unexpected error: {exc}")
        return jsonify(ok=False, message="The AI Assistant failed unexpectedly. Check the server console."), 500
    tools = ",".join(dict.fromkeys(result["tools"]))
    db.execute("INSERT INTO ai_chat_messages(user_id, role, content) VALUES(?, 'user', ?)", (g.user["id"], question))
    media_refs = ",".join(result.get("media") or [])
    db.execute("INSERT INTO ai_chat_messages(user_id, role, content, tools, media) VALUES(?, 'assistant', ?, ?, ?)",
               (g.user["id"], result["answer"], tools, media_refs))
    db.execute("""INSERT INTO ai_usage(day, questions, requests) VALUES(date('now','localtime'), 1, ?)
                  ON CONFLICT(day) DO UPDATE SET questions=questions+1, requests=requests+excluded.requests""", (result["requests"],))
    # Keep the history small: last 200 messages per user.
    db.execute("""DELETE FROM ai_chat_messages WHERE user_id=? AND id NOT IN
                  (SELECT id FROM ai_chat_messages WHERE user_id=? ORDER BY id DESC LIMIT 200)""", (g.user["id"], g.user["id"]))
    db.commit()
    return jsonify(ok=True, answer=result["answer"], tools=[t for t in tools.split(",") if t],
                   media=_resolve_media(result.get("media") or []),
                   seconds=round(time.monotonic() - started, 1), usage=_ai_usage_today(db),
                   limit=int(settings.get("ai_daily_limit", "150") or 150))


@app.route("/admin/ai/settings", methods=["POST"])
@admin_required
def ai_save_settings():
    if ai_agent is None:
        return jsonify(ok=False, message="ai_agent.py is missing."), 500
    payload = request.get_json(silent=True) or {}
    provider = str(payload.get("provider", "gemini"))
    if provider not in ai_agent.PROVIDERS:
        return jsonify(ok=False, message="Unknown provider."), 400
    model = str(payload.get("model") or ai_agent.PROVIDERS[provider]["default_model"]).strip()
    if not re.fullmatch(r"[A-Za-z0-9._:/\-]{1,100}", model or "x"):
        return jsonify(ok=False, message="Model name has invalid characters."), 400
    base_url = str(payload.get("base_url") or "").strip()
    if base_url and not re.fullmatch(r"https?://[^\s]{3,200}", base_url):
        return jsonify(ok=False, message="Server URL must start with http:// or https://"), 400
    try:
        daily = str(max(1, min(5000, int(payload.get("daily_limit", 150)))))
    except (TypeError, ValueError):
        return jsonify(ok=False, message="Daily limit must be a number."), 400
    values = {"ai_provider": provider, "ai_model": model, "ai_base_url": base_url, "ai_daily_limit": daily}
    for key in ("enabled", "mask_names", "user_access"):
        if key in payload:
            values["ai_" + key] = "1" if payload[key] is True else "0"
    save_settings(values)
    return jsonify(ok=True, message="AI Assistant settings saved.", key=ai_agent.masked_key(provider),
                   key_source=ai_agent.key_source(provider))


@app.route("/admin/ai/key", methods=["POST"])
@admin_required
def ai_save_key():
    if ai_agent is None:
        return jsonify(ok=False, message="ai_agent.py is missing."), 500
    payload = request.get_json(silent=True) or {}
    try:
        ai_agent.save_api_key(str(payload.get("key") or ""))
    except ai_agent.AgentError as exc:
        return jsonify(ok=False, message=str(exc)), 400
    provider = get_settings().get("ai_provider", "gemini")
    return jsonify(ok=True, message="API key saved." if payload.get("key") else "API key removed.",
                   key=ai_agent.masked_key(provider), key_source=ai_agent.key_source(provider))


@app.route("/admin/ai/test", methods=["POST"])
@admin_required
def ai_test():
    if ai_agent is None:
        return jsonify(ok=False, message="ai_agent.py is missing."), 500
    try:
        result = ai_agent.test_connection(_ai_config())
    except ai_agent.AgentError as exc:
        return jsonify(ok=False, message=str(exc)), 502
    return jsonify(ok=True, message=f"Connected in {result['seconds']} s. Reply: {result['reply'] or '(empty)'}")


@app.route("/admin/events/confirm-time", methods=["POST"])
@admin_required
def set_event_confirm_time():
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("seconds", ""))
    if value not in EVENT_CONFIRM_CHOICES:
        return jsonify(ok=False, message="Choose 0, 1, 2, 3 or 5 seconds."), 400
    save_settings({"event_confirm_seconds": value})
    # A camera with its OWN value (set earlier in the per-camera scope) ignores the global one,
    # so "Instant" here used to change nothing on those cameras. Choosing a value in the
    # global control now applies to every camera: their own copies of this key are cleared.
    db = get_db()
    reset = db.execute("DELETE FROM camera_settings WHERE setting_key='event_confirm_seconds'").rowcount
    db.commit()
    base = "Events are logged instantly." if value == "0" else f"Events are confirmed for {value} s before logging."
    return jsonify(ok=True, seconds=value, cameras_reset=reset,
                   message=base + (f" Applied to all cameras ({reset} camera override(s) cleared)." if reset else ""))


@app.route("/admin/events/relog-time", methods=["POST"])
@admin_required
def set_event_relog_time():
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("seconds", ""))
    if value not in EVENT_RELOG_CHOICES:
        return jsonify(ok=False, message="Choose 5, 10, 20, 30 or 60 seconds."), 400
    save_settings({"event_relog_seconds": value})
    return jsonify(ok=True, seconds=value,
                   message=f"The same person is logged again at most once every {value} s.")


@app.route("/admin/events/video-seconds", methods=["POST"])
@admin_required
def set_event_video_seconds():
    """Clip length for saved event videos. Clips already recording keep their own length."""
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("seconds", ""))
    if value not in EVENT_VIDEO_CHOICES:
        return jsonify(ok=False, message="Choose 5, 10, 20 or 30 seconds."), 400
    save_settings({"event_video_seconds": value})
    return jsonify(ok=True, seconds=value,
                   message=f"Event clips are now {value} seconds long.")


@app.route("/admin/events/video-fps", methods=["POST"])
@admin_required
def set_event_video_fps():
    """Recording FPS for saved event videos. Clips already recording keep their own FPS."""
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("fps", ""))
    if value not in EVENT_VIDEO_FPS_CHOICES:
        return jsonify(ok=False, message="Choose 8, 10, 12 or 15 FPS."), 400
    save_settings({"event_video_fps": value})
    return jsonify(ok=True, fps=value,
                   message=f"Event clips now record at {value} FPS.")


@app.route("/admin/head-crop/toggle", methods=["POST"])
@admin_required
def toggle_head_crop_faces():
    return _toggle_setting("head_crop_faces",
                           "Distant face boost is ON: faces of far-away people are searched in enlarged head crops.",
                           "Distant face boost is OFF.")


@app.route("/admin/person-boxes/toggle", methods=["POST"])
@admin_required
def toggle_person_boxes():
    return _toggle_setting("person_boxes", "Person boxes are shown on the live view.", "Person boxes are hidden.")


@app.route("/admin/face-boxes/toggle", methods=["POST"])
@admin_required
def toggle_face_boxes():
    return _toggle_setting("face_boxes", "Face boxes are shown on the live view.",
                           "Face boxes are hidden - each person has ONE box (the body box carries the name).")


@app.route("/admin/appearance/toggle", methods=["POST"])
@admin_required
def toggle_appearance_analysis():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid appearance analysis state."), 400
    save_settings({"appearance_analysis": "1" if enabled else "0"})
    return jsonify(ok=True, enabled=enabled,
                   message="Appearance analysis enabled." if enabled else "Appearance analysis disabled.")


@app.route("/admin/roi", methods=["POST"])
@admin_required
def save_roi():
    payload = request.get_json(silent=True) or {}
    points = payload.get("points")
    try:
        camera_id = int(payload.get("camera_id"))
    except (TypeError, ValueError):
        return jsonify(ok=False, message="Select a camera first."), 400

    camera = get_db().execute(
        "SELECT id FROM cameras WHERE id=? AND enabled=1", (camera_id,)
    ).fetchone()
    if not camera:
        return jsonify(ok=False, message="Select an enabled camera first."), 400
    if not isinstance(points, list) or not 3 <= len(points) <= 100:
        return jsonify(ok=False, message="ROI ekata points 3k ho ita wada one."), 400

    safe = []
    for point in points:
        try:
            x, y = float(point["x"]), float(point["y"])
        except (KeyError, TypeError, ValueError):
            return jsonify(ok=False, message="Invalid ROI point."), 400
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return jsonify(ok=False, message="ROI coordinates invalid."), 400
        safe.append({"x": round(x, 5), "y": round(y, 5)})

    get_db().execute("""INSERT INTO camera_rois(camera_id,points_json,updated_at)
        VALUES(?,?,datetime('now','localtime'))
        ON CONFLICT(camera_id) DO UPDATE SET
        points_json=excluded.points_json, updated_at=datetime('now','localtime')""",
        (camera_id, json.dumps(safe)))
    get_db().commit()
    return jsonify(ok=True, message=f"ROI saved for camera ID {camera_id}.")


@app.route("/admin/roi/<int:camera_id>", methods=["GET"])
@login_required
def get_camera_roi(camera_id):
    row = get_db().execute(
        "SELECT points_json FROM camera_rois WHERE camera_id=?", (camera_id,)
    ).fetchone()
    try:
        points = json.loads(row["points_json"]) if row else []
    except (ValueError, TypeError):
        points = []
    return jsonify(ok=True, camera_id=camera_id, points=points)


@app.route("/admin/roi/clear", methods=["POST"])
@admin_required
def clear_roi():
    payload = request.get_json(silent=True) or {}
    try:
        camera_id = int(payload.get("camera_id"))
    except (TypeError, ValueError):
        return jsonify(ok=False, message="Select a camera first."), 400

    camera = get_db().execute(
        "SELECT id FROM cameras WHERE id=? AND enabled=1", (camera_id,)
    ).fetchone()
    if not camera:
        return jsonify(ok=False, message="Selected camera was not found."), 404

    get_db().execute("DELETE FROM camera_rois WHERE camera_id=?", (camera_id,))
    get_db().commit()
    return jsonify(ok=True, message=f"ROI cleared for camera ID {camera_id}.")


# ---------------- IN/OUT line counting routes ----------------
def _line_count_reset_key(camera_id):
    return f"line_count_reset_{int(camera_id)}"


def _payload_camera_id(payload):
    try:
        camera_id = int(payload.get("camera_id"))
    except (TypeError, ValueError):
        return None
    camera = get_db().execute("SELECT id FROM cameras WHERE id=?", (camera_id,)).fetchone()
    return camera_id if camera else None


@app.route("/admin/lines/<int:camera_id>", methods=["GET"])
@admin_required
def get_camera_lines(camera_id):
    """Admin only: the user dashboard never receives line coordinates."""
    row = get_db().execute(
        "SELECT line_in_json, line_out_json FROM camera_lines WHERE camera_id=?", (camera_id,)
    ).fetchone()
    line_in = line_out = None
    if row:
        try:
            line_in = _valid_count_line(json.loads(row["line_in_json"] or "null"))
            line_out = _valid_count_line(json.loads(row["line_out_json"] or "null"))
        except (ValueError, TypeError):
            line_in = line_out = None
    return jsonify(ok=True, camera_id=camera_id, line_in=line_in, line_out=line_out)


@app.route("/admin/lines", methods=["POST"])
@admin_required
def save_camera_lines():
    payload = request.get_json(silent=True) or {}
    camera_id = _payload_camera_id(payload)
    if camera_id is None:
        return jsonify(ok=False, message="Select a camera first."), 400
    line_in = _valid_count_line(payload.get("line_in"))
    line_out = _valid_count_line(payload.get("line_out"))
    if not line_in or not line_out:
        return jsonify(ok=False, message="IN line ekai OUT line ekai dekama draw karanna."), 400
    get_db().execute("""INSERT INTO camera_lines(camera_id,line_in_json,line_out_json,updated_at)
        VALUES(?,?,?,datetime('now','localtime'))
        ON CONFLICT(camera_id) DO UPDATE SET line_in_json=excluded.line_in_json,
        line_out_json=excluded.line_out_json, updated_at=datetime('now','localtime')""",
        (camera_id, json.dumps(line_in), json.dumps(line_out)))
    get_db().commit()
    return jsonify(ok=True, message=f"IN/OUT lines saved for camera ID {camera_id}.")


@app.route("/admin/lines/clear", methods=["POST"])
@admin_required
def clear_camera_lines():
    payload = request.get_json(silent=True) or {}
    camera_id = _payload_camera_id(payload)
    if camera_id is None:
        return jsonify(ok=False, message="Select a camera first."), 400
    get_db().execute("DELETE FROM camera_lines WHERE camera_id=?", (camera_id,))
    get_db().commit()
    return jsonify(ok=True, message=f"IN/OUT lines cleared for camera ID {camera_id}.")


@app.route("/admin/line-counting/toggle", methods=["POST"])
@admin_required
def toggle_line_counting():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid line counting state."), 400
    save_settings({"line_counting": "1" if enabled else "0"})
    return jsonify(ok=True, enabled=enabled,
                   message="Line counting enabled." if enabled else "Line counting disabled.")


@app.route("/admin/line-counts/reset", methods=["POST"])
@admin_required
def reset_line_counts():
    """Reset the displayed count. Old crossing rows are kept in the database."""
    payload = request.get_json(silent=True) or {}
    camera_id = _payload_camera_id(payload)
    if camera_id is None:
        return jsonify(ok=False, message="Select a camera first."), 400
    db = get_db()
    now_text = db.execute("SELECT datetime('now','localtime')").fetchone()[0]
    last_id = db.execute("SELECT COALESCE(MAX(id), 0) FROM line_crossings").fetchone()[0]
    # Store the last row ID (exact) plus the time (for display only).
    save_settings({_line_count_reset_key(camera_id): f"{int(last_id)}|{now_text}"})
    return jsonify(ok=True, message="Count reset.", since=now_text)


@app.route("/api/line-counts")
@login_required
def api_line_counts():
    """IN/OUT counts for admin and user dashboards (no line coordinates are returned)."""
    db = get_db()
    settings = get_settings()
    enabled = settings.get("line_counting", "0") == "1"
    try:
        camera_id = int(request.args.get("camera_id", ""))
    except (TypeError, ValueError):
        return jsonify(ok=True, enabled=enabled, configured=False, camera_id=None, count_in=0, count_out=0, since="")
    enabled = effective_setting(db, camera_id, "line_counting", "0") == "1"   # this camera's own value wins
    row = db.execute("SELECT line_in_json, line_out_json FROM camera_lines WHERE camera_id=?", (camera_id,)).fetchone()
    configured = _parse_count_lines(row) is not None
    reset_value = settings.get(_line_count_reset_key(camera_id), "")
    try:
        after_id_text, since = reset_value.split("|", 1)
        after_id = int(after_id_text)
    except ValueError:
        after_id, since = 0, ""
    counts = {"IN": 0, "OUT": 0}
    for r in db.execute("""SELECT direction, COUNT(*) AS total FROM line_crossings
                           WHERE camera_id=? AND id > ? GROUP BY direction""",
                        (camera_id, after_id)).fetchall():
        if r["direction"] in counts:
            counts[r["direction"]] = r["total"]
    return jsonify(ok=True, enabled=enabled, configured=configured, camera_id=camera_id,
                   count_in=counts["IN"], count_out=counts["OUT"], since=since)


# ---------------- Access History page & APIs ----------------
def _access_filters(args=None):
    """Build the SQL WHERE clause from filters (query string by default; shared by list, CSV export and delete)."""
    args = request.args if args is None else args
    today = datetime.now().strftime("%Y-%m-%d")

    def valid_date(value):
        try:
            return datetime.strptime(str(value), "%Y-%m-%d").strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            return None

    date_from = valid_date(args.get("from")) or today
    date_to = valid_date(args.get("to")) or date_from
    if date_to < date_from:
        date_from, date_to = date_to, date_from
    where = ["date(COALESCE(a.in_time, a.out_time)) BETWEEN ? AND ?"]
    params = [date_from, date_to]
    q = (args.get("q") or "").strip()
    if q:
        where.append("(a.person_name LIKE ? OR a.person_id LIKE ?)")
        params += [f"%{q}%", f"%{q}%"]
    camera = (args.get("camera") or "").strip()
    if camera.isdigit():
        where.append("(a.in_camera_id=? OR a.out_camera_id=?)")
        params += [int(camera), int(camera)]
    base_where, base_params = list(where), list(params)   # stats ignore status/type filters
    ptype = (args.get("ptype") or "").strip().lower()
    if ptype in ("authorized", "blocked", "unknown", "candidate"):
        where.append("lower(a.person_type)=?")
        params.append(ptype)
    status = (args.get("status") or "").strip().lower()
    status_sql = {
        "inside": "a.in_time IS NOT NULL AND a.out_time IS NULL AND a.status_note=''",
        "completed": "a.in_time IS NOT NULL AND a.out_time IS NOT NULL",
        "exit_only": "a.in_time IS NULL",
        "no_exit": "a.status_note='no_exit'",
    }.get(status)
    if status_sql:
        where.append(status_sql)
    return {"from": date_from, "to": date_to, "where": " AND ".join(where), "params": params,
            "base_where": " AND ".join(base_where), "base_params": base_params}


def _format_duration(seconds):
    if seconds is None or seconds < 0:
        return ""
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"
    if seconds >= 60:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds}s"


def _access_row_dict(r):
    if r["in_time"] and r["out_time"]:
        status = "Completed"
    elif r["in_time"] and r["status_note"] == "no_exit":
        status = "No Exit"
    elif r["in_time"]:
        status = "Inside"
    else:
        status = "Exit Only"
    duration = None
    if r["in_time"] and r["out_time"]:
        try:
            duration = (datetime.strptime(r["out_time"], "%Y-%m-%d %H:%M:%S")
                        - datetime.strptime(r["in_time"], "%Y-%m-%d %H:%M:%S")).total_seconds()
        except ValueError:
            duration = None
    in_cam, out_cam = r["in_camera_name"] or "", r["out_camera_name"] or ""
    camera = in_cam or out_cam
    if in_cam and out_cam and in_cam != out_cam:
        camera = f"{in_cam} → {out_cam}"
    snapshot = r["in_snapshot"] or r["out_snapshot"] or ""
    return {
        "id": r["id"], "person_id": r["person_id"], "person_name": r["person_name"],
        "person_type": r["person_type"], "camera": camera or "—",
        "in_time": r["in_time"] or "", "out_time": r["out_time"] or "",
        # The side recognised only as a Candidate (clothes/body, face not confirmed) - shown on the page.
        "in_candidate": bool(r["in_candidate"]) if "in_candidate" in r.keys() else False,
        "out_candidate": bool(r["out_candidate"]) if "out_candidate" in r.keys() else False,
        "duration_seconds": duration, "duration": _format_duration(duration),
        "status": status,
        "snapshot_url": url_for("static", filename=snapshot) if snapshot else None,
        "photo_url": url_for("static", filename="uploads/people/" + r["photo_filename"]) if r["photo_filename"] else None,
    }


_ACCESS_SELECT = """SELECT a.*, COALESCE(p.photo_filename, '') AS photo_filename
    FROM access_history a
    LEFT JOIN people p ON a.person_key LIKE 'P:%' AND p.person_id = a.person_id"""


@app.route("/admin/global-persons")
@admin_required
def global_persons_page():
    """Global Person Tracking: one row per identity (known / U-code / B-code) seen
    on any camera, built straight from global_person_sightings - see
    record_global_sighting(), called from record_recognition_event() (known),
    assign_unknown_code() (face-based Unknown) and assign_body_code() (faceless,
    appearance-only). Read-only diagnostic view; nothing here is editable.
    """
    db = get_db()
    rows = db.execute("""
        SELECT global_id,
               kind,
               MAX(label) AS label,
               MIN(seen_at) AS first_seen,
               MAX(seen_at) AS last_seen,
               COUNT(*) AS observations,
               COUNT(DISTINCT camera_id) AS cameras_visited,
               GROUP_CONCAT(DISTINCT NULLIF(camera_name, '')) AS cameras
        FROM global_person_sightings
        GROUP BY global_id
        ORDER BY last_seen DESC
        LIMIT 200
    """).fetchall()
    return render_template("global_persons.html", user=g.user, rows=[dict(r) for r in rows])


CROSS_CAMERA_PERIODS = {"1": 1, "6": 6, "24": 24, "168": 168}   # hours offered on the page


def _cross_camera_moves(db, hours=24, kind="", limit=300, settings=None, include_later=False):
    """Camera-to-camera moves, newest first: every time an identity (registered / U-code / B-code)
    was seen on a DIFFERENT camera than its previous sighting, built from global_person_sightings.
    verdict: "too_fast" (less than the minimum walk between cameras - suspicious), "hand_off" (a
    plausible walk) or "later" (longer than the 'just came from there' window - hidden unless
    include_later, because it is usually a new visit, not a walk between two cameras)."""
    mn, mx = _cross_cam_time_params(settings or {}) or (CROSS_CAM_MIN_TRANSIT_DEFAULT, CROSS_CAM_MAX_TRANSIT_DEFAULT)
    hours = hours if hours in CROSS_CAMERA_PERIODS.values() else 24
    rows = db.execute("""
        WITH s AS (
          SELECT id, global_id, kind, label, camera_id, camera_name, seen_at,
                 LAG(camera_id)   OVER w AS prev_cam,
                 LAG(camera_name) OVER w AS prev_name,
                 LAG(seen_at)     OVER w AS prev_at
          FROM global_person_sightings
          WHERE seen_at >= datetime('now', ?)
          WINDOW w AS (PARTITION BY global_id ORDER BY seen_at, id))
        SELECT s.*, p.name AS reg_name, p.status AS reg_status, c1.name AS cam_to, c0.name AS cam_from,
               CAST(strftime('%s', s.seen_at) AS INTEGER) - CAST(strftime('%s', s.prev_at) AS INTEGER) AS gap,
               datetime(s.seen_at, 'localtime') AS local_time
        FROM s
        LEFT JOIN people p ON p.person_id = s.global_id
        LEFT JOIN cameras c1 ON c1.id = s.camera_id
        LEFT JOIN cameras c0 ON c0.id = s.prev_cam
        WHERE s.prev_cam IS NOT NULL AND s.camera_id IS NOT NULL AND s.prev_cam != s.camera_id
        ORDER BY s.seen_at DESC, s.id DESC""", (f"-{int(hours)} hours",)).fetchall()
    out = []
    for r in rows:
        gap = int(r["gap"] or 0)
        if gap > 3600:
            continue   # a new visit, not a walk between two cameras
        k = str(r["kind"] or "unknown").lower()
        if kind and k != kind:
            continue
        if gap > mx and not include_later:
            continue
        if k == "known":
            status = str(r["reg_status"] or "Registered")
            name = r["reg_name"] or r["label"] or r["global_id"]
        else:
            status = "Unknown"
            name = "Unknown visitor" if k == "unknown" else "Unknown (no face seen)"
        out.append({
            "time": r["local_time"], "person_id": r["global_id"], "name": name, "kind": k, "status": status,
            "from_camera": r["cam_from"] or r["prev_name"] or f"Camera {r['prev_cam']}",
            "to_camera": r["cam_to"] or r["camera_name"] or f"Camera {r['camera_id']}",
            "gap_seconds": gap, "gap": _format_duration(gap) if gap >= 1 else "< 1 s",
            "verdict": "too_fast" if gap < mn else ("hand_off" if gap <= mx else "later")})
        if len(out) >= limit:
            break
    return out


@app.route("/cross-camera")
@login_required
def cross_camera_page():
    """Cross-Camera page (left sidebar, admin and user): who moved between cameras and how long it took."""
    return render_template("cross_camera.html", user=g.user, is_admin=acting_role() == "admin",
                           settings=get_settings(), active="cross")


@app.route("/api/cross-camera")
@login_required
def api_cross_camera():
    period = request.args.get("hours", "24")
    kind = request.args.get("type", "").lower()
    kind = kind if kind in ("known", "unknown", "body") else ""
    settings = get_settings()
    moves = _cross_camera_moves(get_db(), CROSS_CAMERA_PERIODS.get(period, 24), kind, 300, settings,
                                include_later=request.args.get("later") == "1")
    routes = {}
    for m in moves:
        key = f"{m['from_camera']} → {m['to_camera']}"
        routes[key] = routes.get(key, 0) + 1
    top = max(routes.items(), key=lambda kv: kv[1]) if routes else None
    mn, mx = _cross_cam_time_params(settings) or (CROSS_CAM_MIN_TRANSIT_DEFAULT, CROSS_CAM_MAX_TRANSIT_DEFAULT)
    return jsonify(ok=True, moves=moves, min_transit=mn, max_transit=mx,
                   stats={"total": len(moves),
                          "hand_offs": sum(1 for m in moves if m["verdict"] == "hand_off"),
                          "too_fast": sum(1 for m in moves if m["verdict"] == "too_fast"),
                          "top_route": top[0] if top else "", "top_route_count": top[1] if top else 0})


@app.route("/admin/global-persons/clear", methods=["POST"])
@admin_required
def clear_global_persons():
    """Wipe the Global Person Tracking history (sightings only - never touches
    Access History, events, or the registered people / unknown_faces / body_persons
    identity tables themselves, so U-/B-codes keep matching the same way)."""
    db = get_db()
    db.execute("DELETE FROM global_person_sightings")
    db.commit()
    flash("Global Person Tracking history cleared.", "success")
    return redirect(url_for("global_persons_page"))


@app.route("/access-history")
@login_required
def access_history_page():
    """Separate Access History page. Admin sees the ON/OFF switch; users only view."""
    cameras = get_db().execute("SELECT id, name FROM cameras ORDER BY id").fetchall()
    return render_template("access_history.html", user=g.user, is_admin=acting_role() == "admin",
                           settings=get_settings(), cameras=cameras,
                           today=datetime.now().strftime("%Y-%m-%d"))


@app.route("/api/access-history")
@login_required
def api_access_history():
    enabled = get_settings().get("access_history", "0") == "1"
    is_admin = acting_role() == "admin"
    f = _access_filters()
    empty_stats = {"authorized_entries": 0, "unknown_entries": 0, "blocked_entries": 0, "inside": 0, "total": 0}
    if not is_admin and (not enabled or get_settings().get("access_user_view", "1") != "1"):
        # Users cannot see history while the admin has Access History turned OFF.
        return jsonify(ok=True, enabled=False, rows=[], stats=empty_stats, page=1, pages=1, total=0,
                       date_from=f["from"], date_to=f["to"])
    try:
        page = max(1, int(request.args.get("page", "1")))
    except (TypeError, ValueError):
        page = 1
    try:
        per_page = int(request.args.get("per_page", "10"))
    except (TypeError, ValueError):
        per_page = 10
    if per_page not in (10, 25, 30, 50, 100):
        per_page = 10
    db = get_db()
    s = db.execute(f"""SELECT
            SUM(CASE WHEN a.person_type='Authorized' AND a.in_time IS NOT NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN a.person_type IN ('Unknown', 'Candidate') AND a.in_time IS NOT NULL THEN 1 ELSE 0 END),   -- not face-confirmed
            SUM(CASE WHEN a.person_type='Blocked' AND a.in_time IS NOT NULL THEN 1 ELSE 0 END),
            SUM(CASE WHEN a.in_time IS NOT NULL AND a.out_time IS NULL AND a.status_note='' THEN 1 ELSE 0 END),
            COUNT(*)
        FROM access_history a WHERE {f['base_where']}""", f["base_params"]).fetchone()
    stats = {"authorized_entries": s[0] or 0, "unknown_entries": s[1] or 0, "blocked_entries": s[2] or 0,
             "inside": s[3] or 0, "total": s[4] or 0}
    total = db.execute(f"SELECT COUNT(*) FROM access_history a WHERE {f['where']}", f["params"]).fetchone()[0]
    pages = max(1, (total + per_page - 1) // per_page)
    page = min(page, pages)
    rows = db.execute(f"""{_ACCESS_SELECT} WHERE {f['where']}
                          ORDER BY COALESCE(a.in_time, a.out_time) DESC, a.id DESC LIMIT ? OFFSET ?""",
                      f["params"] + [per_page, (page - 1) * per_page]).fetchall()
    return jsonify(ok=True, enabled=enabled, rows=[_access_row_dict(r) for r in rows], stats=stats,
                   page=page, pages=pages, per_page=per_page, total=total,
                   date_from=f["from"], date_to=f["to"])


def _delete_access_files(paths):
    """Delete snapshot files that no remaining access_history row uses (only under uploads/access)."""
    db, removed = get_db(), 0
    root = (Path(app.static_folder or "static") / "uploads" / "access").resolve()
    for rel in {p for p in paths if p}:
        still_used = db.execute("SELECT 1 FROM access_history WHERE in_snapshot=? OR out_snapshot=? LIMIT 1", (rel, rel)).fetchone()
        if still_used:
            continue
        try:
            path = (Path(app.static_folder or "static") / rel).resolve()
            if root in path.parents and path.is_file():
                path.unlink()
                removed += 1
        except OSError as exc:
            print(f"[AccessHistory] Could not delete {rel}: {exc}")
    return removed


# ---------------- Automatic clean-up (retention) ----------------
RETENTION_CHOICES = ("0", "7", "14", "30", "60", "90", "180", "365")
RETENTION_LOCK = __import__("threading").Lock()
_retention_thread = None


def run_retention_cleanup():
    """Delete events (+ photos / videos / appearance) and Access History older than the set days.

    0 days = keep forever. Returns a summary dict. Safe to call at any time.
    """
    summary = {"events": 0, "event_files": 0, "access": 0, "access_photos": 0, "crossings": 0}
    if not RETENTION_LOCK.acquire(blocking=False):
        return summary
    try:
        with app.app_context():
            db = get_db()
            settings = get_settings()
            static_root = Path(app.static_folder or "static").resolve()
            events_root = (static_root / "uploads" / "events").resolve()
            ev_days = int(settings.get("retention_events_days", "0") or 0)
            if ev_days > 0:
                cutoff = (datetime.now() - timedelta(days=ev_days)).strftime("%Y-%m-%d")
                while True:
                    rows = db.execute("SELECT id, image_filename, video_filename FROM events WHERE date(event_time) < ? LIMIT 500",
                                      (cutoff,)).fetchall()
                    if not rows:
                        break
                    ids = [r["id"] for r in rows]
                    marks = ",".join("?" * len(ids))
                    db.execute(f"DELETE FROM person_appearance WHERE event_id IN ({marks})", ids)
                    db.execute(f"DELETE FROM events WHERE id IN ({marks})", ids)
                    db.commit()
                    summary["events"] += len(ids)
                    for r in rows:
                        for rel in (r["image_filename"], r["video_filename"]):
                            if not rel:
                                continue
                            try:
                                path = (static_root / rel).resolve()
                                if events_root in path.parents and path.is_file():
                                    path.unlink()
                                    summary["event_files"] += 1
                            except OSError:
                                pass
            ac_days = int(settings.get("retention_access_days", "0") or 0)
            if ac_days > 0:
                cutoff = (datetime.now() - timedelta(days=ac_days)).strftime("%Y-%m-%d")
                where = "date(COALESCE(in_time, out_time)) < ?"
                snaps = [p for r in db.execute(f"SELECT in_snapshot, out_snapshot FROM access_history WHERE {where}", (cutoff,))
                         for p in (r[0], r[1])]
                with ACCESS_HISTORY_LOCK:
                    summary["access"] = db.execute(f"DELETE FROM access_history WHERE {where}", (cutoff,)).rowcount
                    summary["crossings"] = db.execute("DELETE FROM line_crossings WHERE date(event_time) < ?", (cutoff,)).rowcount
                    db.commit()
                summary["access_photos"] = _delete_access_files(snaps)
        if any(summary.values()):
            print(f"[Cleanup] Removed {summary['events']} old event(s) ({summary['event_files']} file(s)), "
                  f"{summary['access']} access record(s), {summary['crossings']} IN/OUT count(s).")
    except Exception as exc:
        print(f"[Cleanup] Failed: {exc}")
    finally:
        RETENTION_LOCK.release()
    return summary


_LIVE_UNKNOWN_CODES = {}   # U-/B-code -> monotonic time a live track last carried it


def purge_unknown_data():
    """Delete Unknown people's identity data once they have not been seen for
    UNKNOWN_DATA_TTL_SECONDS: U-codes (unknown_faces: face + clothing vectors), B-codes
    (body_persons: clothing vector) and the in-memory body gallery. A code on a track
    that is still in view is never removed. Event logs, Access History rows and their
    photos are records, not identity data - they are left alone (Retention settings).
    Returns the number of codes deleted."""
    global _unknown_gallery
    now = time.monotonic()
    for c in [c for c, t in _LIVE_UNKNOWN_CODES.items() if now - t > UNKNOWN_DATA_TTL_SECONDS]:
        _LIVE_UNKNOWN_CODES.pop(c, None)
    live = set(_LIVE_UNKNOWN_CODES)
    secs = f"-{int(UNKNOWN_DATA_TTL_SECONDS)} seconds"
    removed = 0
    try:
        with sqlite3.connect(DB_PATH, timeout=5) as db:
            old_u = [r[0] for r in db.execute(
                "SELECT code FROM unknown_faces WHERE last_seen < datetime('now','localtime',?)", (secs,)) if r[0]]
            old_b = [r[0] for r in db.execute(
                "SELECT code FROM body_persons WHERE last_seen < datetime('now',?)", (secs,)) if r[0]]
            old_u = [c for c in old_u if c not in live]
            old_b = [c for c in old_b if c not in live]
            for table, codes in (("unknown_faces", old_u), ("body_persons", old_b)):
                for i in range(0, len(codes), 200):
                    chunk = codes[i:i + 200]
                    db.execute(f"DELETE FROM {table} WHERE code IN ({','.join('?' * len(chunk))})", chunk)
            removed = len(old_u) + len(old_b)
            db.commit()
    except sqlite3.Error as exc:
        print(f"[UnknownPurge] Could not purge: {exc}")
        return 0
    with BODY_TRACK_GALLERY_LOCK:
        BODY_TRACK_GALLERY[:] = [g for g in BODY_TRACK_GALLERY
                                 if g["code"] in live or now - g["last_seen"] <= UNKNOWN_DATA_TTL_SECONDS]
    if removed:
        with ACCESS_HISTORY_LOCK:
            _unknown_gallery = None   # reload without the deleted codes
        print(f"[UnknownPurge] Deleted {removed} unknown ID(s) not seen for {int(UNKNOWN_DATA_TTL_SECONDS)}s")
    return removed


def start_retention_thread():
    """Run the clean-up 1 minute after start, then every hour."""
    global _retention_thread
    if _retention_thread is not None:
        return

    def loop():
        stop = __import__("threading").Event()
        stop.wait(60)
        while True:
            run_retention_cleanup()
            stop.wait(3600)
    _retention_thread = __import__("threading").Thread(target=loop, name="RetentionCleanup", daemon=True)
    _retention_thread.start()

    def unknown_loop():
        stop = __import__("threading").Event()
        while not stop.wait(10):
            try:
                purge_unknown_data()
            except Exception as exc:
                print(f"[UnknownPurge] {exc}")
    __import__("threading").Thread(target=unknown_loop, name="UnknownPurge", daemon=True).start()


@app.route("/admin/retention", methods=["POST"])
@admin_required
def save_retention():
    payload = request.get_json(silent=True) or {}
    values = {}
    for key in ("retention_events_days", "retention_access_days"):
        if key in payload:
            value = str(payload[key])
            if value not in RETENTION_CHOICES:
                return jsonify(ok=False, message="Choose one of the listed periods."), 400
            values[key] = value
    if not values:
        return jsonify(ok=False, message="Nothing to save."), 400
    save_settings(values)
    summary = run_retention_cleanup()  # apply the new period now
    removed = summary["events"] + summary["access"]
    return jsonify(ok=True, summary=summary,
                   message="Saved." + (f" Removed {summary['events']} old event(s) and {summary['access']} old access record(s)." if removed else ""))


@app.route("/admin/access-history/delete", methods=["POST"])
@admin_required
def delete_access_history():
    """Delete Access History rows (admin only).

    JSON: {mode: 'ids'|'range'|'older'|'all', ids: [...], from, to, use_filters, q, status, ptype, camera,
           days, include_crossings: bool, dry_run: bool}
    dry_run returns how many rows would be deleted without deleting anything.
    """
    payload = request.get_json(silent=True) or {}
    mode = str(payload.get("mode") or "")
    db = get_db()
    crossings_where, crossings_params = None, []
    if mode == "ids":
        try:
            ids = sorted({int(i) for i in payload.get("ids") or []})[:1000]
        except (TypeError, ValueError):
            return jsonify(ok=False, message="Invalid record IDs."), 400
        if not ids:
            return jsonify(ok=False, message="Select at least one record."), 400
        where, params = f"a.id IN ({','.join('?' * len(ids))})", ids
    elif mode == "range":
        args = {"from": payload.get("from"), "to": payload.get("to")}
        if payload.get("use_filters"):
            args.update({k: payload.get(k) or "" for k in ("q", "status", "ptype", "camera")})
        f = _access_filters(args)
        where, params = f["where"], f["params"]
        crossings_where, crossings_params = "date(event_time) BETWEEN ? AND ?", [f["from"], f["to"]]
    elif mode == "older":
        try:
            days = max(1, min(3650, int(payload.get("days"))))
        except (TypeError, ValueError):
            return jsonify(ok=False, message="Choose how many days to keep."), 400
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        where, params = "date(COALESCE(a.in_time, a.out_time)) < ?", [cutoff]
        crossings_where, crossings_params = "date(event_time) < ?", [cutoff]
    elif mode == "all":
        where, params = "1=1", []
        crossings_where, crossings_params = "1=1", []
    else:
        return jsonify(ok=False, message="Unknown delete mode."), 400
    include_crossings = bool(payload.get("include_crossings")) and crossings_where is not None
    count = db.execute(f"SELECT COUNT(*) FROM access_history a WHERE {where}", params).fetchone()[0]
    crossings = db.execute(f"SELECT COUNT(*) FROM line_crossings WHERE {crossings_where}", crossings_params).fetchone()[0] \
        if include_crossings else 0
    if payload.get("dry_run"):
        return jsonify(ok=True, count=count, crossings=crossings)
    snaps = [p for r in db.execute(f"SELECT a.in_snapshot, a.out_snapshot FROM access_history a WHERE {where}", params)
             for p in (r[0], r[1])]
    with ACCESS_HISTORY_LOCK:
        db.execute(f"DELETE FROM access_history WHERE id IN (SELECT a.id FROM access_history a WHERE {where})", params)
        if include_crossings:
            db.execute(f"DELETE FROM line_crossings WHERE {crossings_where}", crossings_params)
        db.commit()
    photos = _delete_access_files(snaps)
    print(f"[AccessHistory] Admin {g.user['username']} deleted {count} record(s), {crossings} line crossing(s), {photos} photo(s)")
    return jsonify(ok=True, deleted=count, crossings_deleted=crossings, photos_deleted=photos,
                   message=f"Deleted {count} record(s)" + (f" and {crossings} IN/OUT count(s)" if include_crossings else "") + ".")


@app.route("/access-history/export.csv")
@login_required
def export_access_history():
    import csv
    import io
    _s = get_settings()
    if acting_role() != "admin" and (_s.get("access_history", "0") != "1" or _s.get("access_user_view", "1") != "1"):
        abort(403)
    f = _access_filters()
    rows = get_db().execute(f"""{_ACCESS_SELECT} WHERE {f['where']}
                                ORDER BY COALESCE(a.in_time, a.out_time) DESC, a.id DESC LIMIT 50000""",
                            f["params"]).fetchall()
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Person ID", "Name", "Person Type", "Camera", "IN Time", "OUT Time", "Duration", "Status",
                     "IN as Candidate", "OUT as Candidate"])
    for r in rows:
        d = _access_row_dict(r)
        writer.writerow([d["person_id"], d["person_name"], d["person_type"], d["camera"],
                         d["in_time"], d["out_time"], d["duration"], d["status"],
                         "Yes" if d["in_candidate"] else "", "Yes" if d["out_candidate"] else ""])
    filename = f"access_history_{f['from']}_to_{f['to']}.csv"
    return Response("﻿" + out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.route("/admin/access-settings", methods=["POST"])
@admin_required
def save_access_settings():
    """Access Settings tab: user visibility, IN/OUT pairing window, unknown-ID memory."""
    try:
        pair_hours = int(request.form.get("access_pair_hours", "24"))
        memory_days = int(request.form.get("unknown_memory_days", "30"))
        if not (1 <= pair_hours <= 168 and 1 <= memory_days <= 365):
            raise ValueError
    except (TypeError, ValueError):
        flash("Pairing window must be 1–168 hours and unknown-ID memory 1–365 days.", "error")
        return redirect(url_for("admin_settings") + "#access")
    save_settings({
        "access_user_view": "1" if request.form.get("access_user_view") == "on" else "0",
        "access_pair_hours": str(pair_hours),
        "unknown_memory_days": str(memory_days),
    })
    global _unknown_gallery
    with ACCESS_HISTORY_LOCK:
        _unknown_gallery = None   # reload with the new memory period
    flash("Access settings saved.", "success")
    return redirect(url_for("admin_settings") + "#access")


@app.route("/admin/access-history/toggle", methods=["POST"])
@admin_required
def toggle_access_history():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid Access History state."), 400
    save_settings({"access_history": "1" if enabled else "0"})
    return jsonify(ok=True, enabled=enabled,
                   message="Access History recording ON." if enabled else "Access History recording OFF.")


@app.route("/admin/access/cross-cam-reid/toggle", methods=["POST"])
@admin_required
def toggle_cross_cam_reid():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid Cross-Camera Matching state."), 400
    save_settings({"cross_cam_reid": "1" if enabled else "0"})
    global _unknown_gallery
    with ACCESS_HISTORY_LOCK:
        _unknown_gallery = None
    return jsonify(ok=True, enabled=enabled,
                   message="OSNet appearance is used to help match Unknown visitors across cameras."
                           if enabled else "Unknown visitors are matched by face only (OSNet signal OFF).")


@app.route("/admin/access/cross-cam-reid/weight", methods=["POST"])
@admin_required
def set_cross_cam_reid_weight():
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("weight", ""))
    if cross_cam_reid is None or value not in cross_cam_reid.WEIGHT_CHOICES:
        return jsonify(ok=False, message="Choose 0, 0.15, 0.25 or 0.35."), 400
    save_settings({"cross_cam_reid_weight": value})
    global _unknown_gallery
    with ACCESS_HISTORY_LOCK:
        _unknown_gallery = None
    return jsonify(ok=True, weight=value, message=f"Appearance influence set to {value}.")


@app.route("/admin/access/body-tracking/toggle", methods=["POST"])
@admin_required
def toggle_body_tracking():
    payload = request.get_json(silent=True) or {}
    if payload.get("enabled") is True and cross_cam_reid is None:
        return jsonify(ok=False, message="cross_cam_reid.py not available."), 400
    return _toggle_setting(
        "body_tracking",
        "Faceless people now get a numbered, colour-coded box (OSNet) that follows "
        "them across cameras - no face or name needed, but similar outfits can be "
        "confused with each other.",
        "Faceless people are shown as plain boxes again.")


@app.route("/admin/tracking/body-match-threshold", methods=["POST"])
@admin_required
def set_body_match_threshold():
    """How sure an appearance (OSNet) match needs to be before it is trusted with
    no face to back it up - same-camera continuity (someone turns away) AND
    cross-camera Re-ID (see assign_body_code) both use this one value. Lower it if
    a known/Unknown person loses their identity whenever their face is briefly
    hidden; raise it if two different people in similar clothes get merged."""
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("threshold", ""))
    if value not in BODY_MATCH_THRESHOLD_CHOICES:
        return jsonify(ok=False, message="Choose 0.45, 0.55, 0.65, 0.80 or 0.90."), 400
    save_settings({"body_match_threshold": value})
    return jsonify(ok=True, threshold=value, message=f"Body/Clothing Match Sensitivity set to {value}.")


@app.route("/admin/tracking/body-reid-session-only/toggle", methods=["POST"])
@admin_required
def toggle_body_reid_session_only():
    return _toggle_setting(
        "body_reid_session_only",
        "Faceless people are only named as someone whose face was confirmed this visit, after 3 consistent matches.",
        "Faceless people can also be named from long-term clothing profiles (more false Authorized labels).")


@app.route("/admin/tracking/body-reid-direct-entry/toggle", methods=["POST"])
@admin_required
def toggle_body_reid_direct_entry():
    return _toggle_setting(
        "body_reid_direct_entry",
        "A registered person who walks straight into the tracking area with their face covered is "
        "recognised from their saved clothing profile (strict check, 5 matches).",
        "Faceless people who were not seen by face this visit stay Unknown.")


@app.route("/admin/tracking/body-profile-max-age", methods=["POST"])
@admin_required
def set_body_profile_max_age():
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("hours", ""))
    if value not in DIRECT_ENTRY_AGE_CHOICES:
        return jsonify(ok=False, message="Choose 12, 24, 48 or 168 hours."), 400
    save_settings({"body_profile_max_age_hours": value})
    return jsonify(ok=True, message=f"Saved clothing profiles are trusted for {value} hours after they were saved.")


@app.route("/admin/tracking/feature-weights", methods=["POST"])
@admin_required
def set_feature_weights():
    """Save the Hybrid Re-ID feature weights (clothing / body shape / pose) and the
    Track Lock margin. The weights are used both when deciding whose body a
    tracked box may move to (_track_lock_filter) and when confirming a
    registered person from their body (_authorized_fusion_confirm)."""
    if feature_fusion is None:
        return jsonify(ok=False, message="feature_fusion.py not available."), 400
    payload = request.get_json(silent=True) or {}
    keys = {"appearance": "fusion_weight_appearance", "colour": "fusion_weight_colour",
            "body_shape": "fusion_weight_body_shape", "pose": "fusion_weight_pose"}
    values = {}
    for name, key in keys.items():
        value = str(payload.get(name, ""))
        if value not in feature_fusion.WEIGHT_CHOICES:
            return jsonify(ok=False, message=f"Invalid {name} weight."), 400
        values[key] = value
    if float(values["fusion_weight_appearance"]) <= 0:
        return jsonify(ok=False, message="Clothing (appearance) weight can't be 0 - it is the main body signal."), 400
    margin = str(payload.get("margin", ""))
    if margin not in TRACK_LOCK_MARGIN_CHOICES:
        return jsonify(ok=False, message="Invalid Track Lock margin."), 400
    values["track_lock_margin"] = margin
    save_settings(values)
    total = sum(float(v) for k, v in values.items() if k.startswith("fusion_weight_"))
    share = {n: round(100 * float(values[k]) / total) for n, k in keys.items()}
    return jsonify(ok=True, message=(f"Saved. Effective share: clothing {share['appearance']}%, "
                                     f"colour {share['colour']}%, shape {share['body_shape']}%, pose {share['pose']}%; "
                                     f"a box only moves when it wins by {margin}."))


@app.route("/admin/tracking/authorized-body-reid/toggle", methods=["POST"])
@admin_required
def toggle_authorized_body_reid():
    payload = request.get_json(silent=True) or {}
    if payload.get("enabled") is True and cross_cam_reid is None:
        return jsonify(ok=False, message="cross_cam_reid.py not available."), 400
    return _toggle_setting(
        "authorized_body_reid",
        "Registered people keep their name, status and box colour even while their "
        "face is not visible, matched on clothing/body appearance (OSNet) against "
        "their own profile built from earlier face confirmations. An unregistered "
        "person is never given an identity this way - they always stay Unknown.",
        "Registered people now show as a plain Unknown/body box whenever their face "
        "is not visible, same as anyone else.")


@app.route("/admin/tracking/authorized-body-reid-threshold", methods=["POST"])
@admin_required
def set_authorized_body_reid_threshold():
    """How sure a body/clothing match needs to be before it is trusted to label a new
    track with a REGISTERED person's name (no face in view at all). Separate from, and
    normally stricter than, "Body/Clothing Match Sensitivity" above (which only ever
    keeps an EXISTING track moving, never assigns a new identity) - misidentifying a
    stranger as an authorized person is a bigger mistake than losing an anonymous box."""
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("threshold", ""))
    if value not in AUTHORIZED_BODY_REID_THRESHOLD_CHOICES:
        return jsonify(ok=False, message="Choose 0.55, 0.65, 0.75, 0.80 or 0.90."), 400
    save_settings({"authorized_body_reid_threshold": value})
    return jsonify(ok=True, threshold=value, message=f"Authorized Match Sensitivity set to {value}.")


@app.route("/admin/tracking/authorized-profile-refresh-days", methods=["POST"])
@admin_required
def set_authorized_profile_refresh_days():
    """How long a registered person's AUTOMATICALLY-learned clothing/body profile
    (built from their own clean face confirmations - see maybe_refresh_authorized_profile)
    is kept as-is before it's eligible to be replaced by a newer sample. A clean
    sample that looks like a DIFFERENT outfit always replaces the profile sooner
    than this, regardless of this setting; this only controls how long the SAME
    outfit's vector is trusted/left alone once saved."""
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("days", ""))
    if value not in AUTHORIZED_PROFILE_REFRESH_CHOICES:
        return jsonify(ok=False, message="Choose 1, 2, 3 or 7 days."), 400
    save_settings({"authorized_profile_refresh_days": value})
    return jsonify(ok=True, days=value, message=f"Clothing Profile Refresh set to every {value} day(s).")


@app.route("/admin/tracking/tracking-area", methods=["POST"])
@admin_required
def set_tracking_area():
    """Where person/body detection and Re-ID (OSNet) is allowed to see anyone at all -
    independent of "Face Detection Area" (Detection tab), which only ever gates FACES
    and only ever keeps what's INSIDE its ROI. "Outside ROI" here EXCLUDES the drawn
    shape instead and tracks everyone else - with no ROI drawn yet, there is nothing
    to exclude, so everyone is tracked (same as "Full Area")."""
    payload = request.get_json(silent=True) or {}
    value = str(payload.get("area", ""))
    if value not in ("Outside ROI", "Full Area"):
        return jsonify(ok=False, message="Choose Outside ROI or Full Area."), 400
    save_settings({"tracking_area": value})
    return jsonify(ok=True, area=value, message=f"Tracking Area set to {value}.")


@app.route("/admin/tracking/reid-diagnostics/toggle", methods=["POST"])
@admin_required
def toggle_reid_diagnostics():
    return _toggle_setting(
        "reid_diagnostics",
        "Printing Re-ID diagnostics to the server console every few seconds per "
        "camera (extraction counts, best similarity seen, threshold, bridge "
        "result) - look at the console/terminal running app.py.",
        "Re-ID diagnostics stopped.")


@app.route("/admin/tracking/osnet-model", methods=["POST"])
@admin_required
def set_osnet_model():
    key = str((request.get_json(silent=True) or {}).get("model", ""))
    if key not in OSNET_MODELS:
        return jsonify(ok=False, message="Unknown model."), 400
    if not OSNET_MODELS[key][1].is_file():
        return jsonify(ok=False, message=f"Model file {OSNET_MODELS[key][1].name} not found."), 400
    save_settings({"osnet_model": key})
    if key == osnet_model_key():
        return jsonify(ok=True, message=f"{OSNET_MODELS[key][0]} is in use.")
    return jsonify(ok=True, restart=True,
                   message=f"Saved. RESTART app.py to switch to {OSNET_MODELS[key][0]}: saved clothing "
                           "profiles are then recomputed from the saved crops (database backed up first).")


@app.route("/admin/tracking/training-data/toggle", methods=["POST"])
@admin_required
def toggle_training_data_collection():
    return _toggle_setting(
        "training_data_collection",
        "Collecting labelled Re-ID samples of registered people while their face confirms them.",
        "Training-data collection stopped (samples already saved are kept).")


@app.route("/admin/tracking/cross-camera-time/toggle", methods=["POST"])
@admin_required
def toggle_cross_cam_time_check():
    return _toggle_setting(
        "cross_cam_time_check",
        "Camera-to-camera walking time is now checked for faceless matches.",
        "Camera-to-camera walking time is no longer checked.")


@app.route("/admin/tracking/faceless-authorized/toggle", methods=["POST"])
@admin_required
def toggle_faceless_authorized():
    return _toggle_setting(
        "faceless_authorized",
        "A registered Authorized person is shown as Authorized (not Candidate) when their face is hidden, "
        "but only with very strong clothes/colour evidence AND a recent face sighting.",
        "A person whose face is hidden is always shown as Candidate until their face confirms them.")


@app.route("/admin/tracking/cross-camera-time", methods=["POST"])
@admin_required
def set_cross_cam_time():
    """min = seconds below which a person can't have moved between two cameras (0 = the cameras
    overlap); max = how long after leaving one camera they still count as 'just came from there'."""
    payload = request.get_json(silent=True) or {}
    key, value = str(payload.get("key", "")), str(payload.get("value", ""))
    allowed = {"cross_cam_min_transit": ("0", "3", "10"), "cross_cam_max_transit": ("60", "180", "300", "600")}
    if key not in allowed or value not in allowed[key]:
        return jsonify(ok=False, message="Invalid value."), 400
    save_settings({key: value})
    return jsonify(ok=True, key=key, value=value, message="Saved.")


@app.route("/admin/tracking/auto-walk/toggle", methods=["POST"])
@admin_required
def toggle_auto_walk_capture():
    return _toggle_setting(
        "auto_walk_capture",
        "A new outfit is recorded automatically for 20 s (front + back, near + far).",
        "Automatic outfit walk recording is OFF (outfits are still saved from single face-confirmed samples).")


@app.route("/admin/tracking/reid-dataset/report")
@admin_required
def reid_dataset_report():
    if reid_dataset is None:
        return jsonify(ok=False, message="reid_dataset.py not available"), 500
    return jsonify(ok=True, **reid_dataset.readiness(reid_dataset.load_samples(DB_PATH)))


@app.route("/admin/tracking/body-shape-reid/toggle", methods=["POST"])
@admin_required
def toggle_body_shape_reid():
    payload = request.get_json(silent=True) or {}
    if payload.get("enabled") is True and body_shape_extractor is None:
        return jsonify(ok=False, message="body_shape_extractor.py not available."), 400
    return _toggle_setting(
        "body_shape_reid",
        "Experimental: a registered person's body-SHAPE (shoulder/chest/waist/hip "
        "silhouette ratios from the YOLO person mask) is now learned in the "
        "background from the same clean face confirmations as their clothing "
        "profile. This does not yet change who gets recognised as anyone - it "
        "only builds the profile for the upcoming fusion step.",
        "Body-shape profile learning stopped.")


@app.route("/admin/tracking/pose-reid/toggle", methods=["POST"])
@admin_required
def toggle_pose_reid():
    payload = request.get_json(silent=True) or {}
    if payload.get("enabled") is True and pose_estimator is None:
        return jsonify(ok=False, message="pose_estimator.py not available."), 400
    no_model = payload.get("enabled") is True and not pose_estimator.MODEL_PATH.is_file()
    return _toggle_setting(
        "pose_reid",
        ("Model file models/yolo11n-pose.onnx not found - the setting is ON, but no "
         "pose profile will actually be learned until that file is added."
         if no_model else
         "Experimental: a registered person's body-proportion (pose keypoint) "
         "vector is now learned in the background from the same clean face "
         "confirmations as their clothing profile. This does not yet change who "
         "gets recognised as anyone - it only builds the profile for the "
         "upcoming fusion step."),
        "Pose profile learning stopped.")


def _appearance_embedding_from_upload(file_storage):
    """One OSNet embedding from an uploaded clothing/body reference photo, for the
    manual "Clothing/Body Appearance" enrollment below - lets an admin set a REGISTERED
    person's profile directly from a clean, controlled photo instead of only ever
    relying on whatever got auto-captured live (see AUTHORIZED_APPEARANCE_* and
    update_authorized_appearance() - this is the deliberate, test-friendly alternative
    requested after a wrong-person match, so it is easy to tell "bad auto-captured
    sample" apart from "the model/threshold genuinely can't tell these two people
    apart in their clothing").

    Prefers the YOLO full-person box in the photo - the SAME framing
    extract_embedding_from_box() uses everywhere else in this file (see the crop-
    consistency fix in record_recognition_event/update_tracks) - so a manually saved
    profile is directly comparable to a live faceless query, not a different crop
    region. Falls back to the whole image when person detection can't find anyone in
    it (no model file, or a tight already-cropped photo) rather than refusing outright.
    """
    if cv2 is None or cross_cam_reid is None:
        return None
    import numpy as np
    data = file_storage.read()
    try:
        file_storage.stream.seek(0)
    except Exception:
        pass
    if not data:
        return None
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    box = None
    if detect_people is not None and person_model_path is not None and person_model_path():
        try:
            people = detect_people(frame)
            if people:
                box = max(people, key=lambda p: (p["x2"] - p["x1"]) * (p["y2"] - p["y1"]))
        except Exception:
            box = None
    if box is None:
        h, w = frame.shape[:2]
        box = {"x1": 0, "y1": 0, "x2": w, "y2": h}
    return cross_cam_reid.extract_embedding_from_box(frame, box)


def _shape_vector_from_upload(file_storage):
    """One body-shape vector (+ quality) from an uploaded reference photo - the
    manual, upload-a-photo alternative to waiting for Hybrid Re-ID Branch B to
    learn a profile from live sightings (see maybe_refresh_body_shape_profile).
    Needs a YOLO person box WITH a segmentation mask (person_detection.py
    always returns one when it finds anyone) - a photo with no detectable
    person, or no Person Detection model installed, yields None. Never raises."""
    if cv2 is None or body_shape_extractor is None or detect_people is None:
        return None
    import numpy as np
    data = file_storage.read()
    try:
        file_storage.stream.seek(0)
    except Exception:
        pass
    if not data:
        return None
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    try:
        people = detect_people(frame)
    except Exception:
        people = []
    if not people:
        return None  # no mask -> extract_shape_vector would return None anyway, but skip the call
    box = max(people, key=lambda p: (p["x2"] - p["x1"]) * (p["y2"] - p["y1"]))
    try:
        vector, quality = body_shape_extractor.extract_shape_vector(box)
    except Exception:
        return None
    return (vector, quality) if vector is not None else None


def _pose_vector_from_upload(file_storage):
    """One pose-proportion vector (+ quality) from an uploaded reference photo -
    the manual alternative to Hybrid Re-ID Branch C's live learning (see
    maybe_refresh_pose_profile). Needs the pose model (models/yolo11n-pose.onnx)
    and a usable person box; falls back to the whole image as the box when
    Person Detection can't find anyone (same fallback as the appearance
    upload above). None on anything missing - never raises."""
    if cv2 is None or pose_estimator is None or pose_feature_extractor is None:
        return None
    import numpy as np
    data = file_storage.read()
    try:
        file_storage.stream.seek(0)
    except Exception:
        pass
    if not data:
        return None
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    box = None
    if detect_people is not None:
        try:
            people = detect_people(frame)
            if people:
                box = max(people, key=lambda p: (p["x2"] - p["x1"]) * (p["y2"] - p["y1"]))
        except Exception:
            box = None
    if box is None:
        h, w = frame.shape[:2]
        box = {"x1": 0, "y1": 0, "x2": w, "y2": h}
    try:
        pose = pose_estimator.estimate_pose_from_box(frame, box)
        if pose is None:
            return None
        vector, quality = pose_feature_extractor.extract_pose_vector(pose["keypoints"], pose["box_h"])
    except Exception:
        return None
    return (vector, quality) if vector is not None else None


@app.route("/admin/people/<int:person_pk>/body-shape", methods=["POST"])
@admin_required
def set_person_body_shape(person_pk):
    """Manually set (REPLACE, not blend) a registered person's body-shape
    profile from 1-5 uploaded reference photos - the upload alternative to
    waiting for Hybrid Re-ID Branch B to learn one from live sightings. Same
    deliberate-admin-action convention as set_person_appearance(): a manual
    save here is meant to BE the profile, so it never blends with whatever
    (if anything) was auto-learned before it."""
    person = get_db().execute("SELECT person_id, name FROM people WHERE id=?", (person_pk,)).fetchone()
    if not person:
        flash("Person not found.", "error")
        return redirect(url_for("admin_dashboard"))
    if body_shape_extractor is None:
        flash("body_shape_extractor.py not available - body-shape profile eka save karanna bari.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#shape")
    photos = [f for f in request.files.getlist("shape_photos") if f and f.filename][:5]
    if not photos:
        flash("Full-body photo ekak hari select karanna.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#shape")
    if any(not allowed_file(p.filename) for p in photos):
        flash("Images JPG, JPEG, PNG, WEBP format walin wenna oni.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#shape")
    import numpy as np
    vectors, qualities = [], []
    for photo in photos:
        try:
            result = _shape_vector_from_upload(photo)
        except Exception as exc:
            print(f"[BodyShape] Manual shape extraction failed for one photo: {exc}")
            result = None
        if result is not None:
            vectors.append(result[0])
            qualities.append(result[1])
    if not vectors:
        flash("Me photo(s) walin body-shape ekak extract karanna bari una - full body (head to feet) "
              "penena, Person Detection ekata clear widiyata detect wena photo ekak try karanna.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#shape")
    avg = np.mean(np.stack(vectors), axis=0).astype(np.float32)
    quality = float(max(qualities))  # the best single photo's confidence - never diluted by a worse one
    db = get_db()
    db.execute(
        """INSERT INTO body_shape_features(person_id, shape_vector, quality, samples, updated_at)
           VALUES(?,?,?,?,CURRENT_TIMESTAMP)
           ON CONFLICT(person_id) DO UPDATE SET
             shape_vector=excluded.shape_vector, quality=excluded.quality,
             samples=excluded.samples, updated_at=CURRENT_TIMESTAMP""",
        (person["person_id"], avg.tobytes(), quality, len(vectors)))
    db.commit()
    invalidate_body_shape_gallery()
    flash(f"{person['name']} ge body-shape profile eka {len(vectors)} photo(wkin) save una.", "success")
    return redirect(url_for("edit_person", person_pk=person_pk) + "#shape")


@app.route("/admin/people/<int:person_pk>/body-shape/clear", methods=["POST"])
@admin_required
def clear_person_body_shape(person_pk):
    """Delete person_id's body-shape profile entirely, so the next real,
    face-confirmed sighting (or a fresh manual upload) starts from scratch."""
    person = get_db().execute("SELECT person_id FROM people WHERE id=?", (person_pk,)).fetchone()
    if person and person["person_id"]:
        get_db().execute("DELETE FROM body_shape_features WHERE person_id=?", (person["person_id"],))
        get_db().commit()
        invalidate_body_shape_gallery()
        flash("Body-shape profile cleared.", "success")
    return redirect(url_for("edit_person", person_pk=person_pk) + "#shape")


@app.route("/admin/people/<int:person_pk>/pose", methods=["POST"])
@admin_required
def set_person_pose(person_pk):
    """Manually set (REPLACE, not blend) a registered person's pose profile
    from 1-5 uploaded reference photos - the upload alternative to waiting
    for Hybrid Re-ID Branch C to learn one from live sightings."""
    person = get_db().execute("SELECT person_id, name FROM people WHERE id=?", (person_pk,)).fetchone()
    if not person:
        flash("Person not found.", "error")
        return redirect(url_for("admin_dashboard"))
    if pose_estimator is None or pose_feature_extractor is None:
        flash("pose_estimator.py / pose_feature_extractor.py not available.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#pose")
    if not pose_estimator.pose_available():
        flash(f"Pose model eka load wela na ({pose_estimator.MODEL_PATH.name}) - pose profile eka "
              f"save karanna bari. export_yolo_pose_onnx.py run karala models/ folder ekata dala balanna.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#pose")
    photos = [f for f in request.files.getlist("pose_photos") if f and f.filename][:5]
    if not photos:
        flash("Full-body photo ekak hari select karanna.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#pose")
    if any(not allowed_file(p.filename) for p in photos):
        flash("Images JPG, JPEG, PNG, WEBP format walin wenna oni.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#pose")
    import numpy as np
    vectors, qualities = [], []
    for photo in photos:
        try:
            result = _pose_vector_from_upload(photo)
        except Exception as exc:
            print(f"[PoseEstimator] Manual pose extraction failed for one photo: {exc}")
            result = None
        if result is not None:
            vectors.append(result[0])
            qualities.append(result[1])
    if not vectors:
        flash("Me photo(s) walin pose ekak extract karanna bari una - full body, hodata penena "
              "pose ekak thiyena photo ekak try karanna.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#pose")
    avg = np.mean(np.stack(vectors), axis=0).astype(np.float32)
    quality = float(max(qualities))
    db = get_db()
    db.execute(
        """INSERT INTO pose_features(person_id, pose_vector, quality, samples, updated_at)
           VALUES(?,?,?,?,CURRENT_TIMESTAMP)
           ON CONFLICT(person_id) DO UPDATE SET
             pose_vector=excluded.pose_vector, quality=excluded.quality,
             samples=excluded.samples, updated_at=CURRENT_TIMESTAMP""",
        (person["person_id"], avg.tobytes(), quality, len(vectors)))
    db.commit()
    invalidate_pose_gallery()
    flash(f"{person['name']} ge pose profile eka {len(vectors)} photo(wkin) save una.", "success")
    return redirect(url_for("edit_person", person_pk=person_pk) + "#pose")


@app.route("/admin/people/<int:person_pk>/pose/clear", methods=["POST"])
@admin_required
def clear_person_pose(person_pk):
    """Delete person_id's pose profile entirely, so the next real,
    face-confirmed sighting (or a fresh manual upload) starts from scratch."""
    person = get_db().execute("SELECT person_id FROM people WHERE id=?", (person_pk,)).fetchone()
    if person and person["person_id"]:
        get_db().execute("DELETE FROM pose_features WHERE person_id=?", (person["person_id"],))
        get_db().commit()
        invalidate_pose_gallery()
        flash("Pose profile cleared.", "success")
    return redirect(url_for("edit_person", person_pk=person_pk) + "#pose")


@app.route("/admin/people/<int:person_pk>/appearance", methods=["POST"])
@admin_required
def set_person_appearance(person_pk):
    """Manually set (REPLACE, not blend) a registered person's long-term clothing/body
    profile from 1-5 clean reference photos - see _appearance_embedding_from_upload()
    and update_authorized_appearance(). Unlike the automatic, live-captured profile,
    this never blends with whatever was there before: an admin doing this deliberately
    wants exactly these photos to be the profile, so an old bad sample cannot linger
    and dilute it."""
    person = get_db().execute("SELECT person_id, name FROM people WHERE id=?", (person_pk,)).fetchone()
    if not person:
        flash("Person not found.", "error")
        return redirect(url_for("admin_dashboard"))
    if cross_cam_reid is None or not cross_cam_reid.osnet_available():
        flash("OSNet model eka load wela na (models/osnet_x0_25.onnx) - clothing/body profile eka save karanna bari.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#appearance")
    photos = [f for f in request.files.getlist("appearance_photos") if f and f.filename][:5]
    if not photos:
        flash("Clothing/body photo ekak hari select karanna.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#appearance")
    if any(not allowed_file(p.filename) for p in photos):
        flash("Images JPG, JPEG, PNG, WEBP format walin wenna oni.", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#appearance")
    import numpy as np
    vectors = []
    for photo in photos:
        try:
            vec = _appearance_embedding_from_upload(photo)
        except Exception as exc:
            print(f"[AuthorizedReID] Manual appearance extraction failed for one photo: {exc}")
            vec = None
        if vec is not None:
            vectors.append(vec)
    if not vectors:
        flash("Me photo(s) walin clothing/body signature ekak extract karanna bari una - "
              "wena clear photo ekak try karanna (full body/torso penena widiyata).", "error")
        return redirect(url_for("edit_person", person_pk=person_pk) + "#appearance")
    avg = np.mean(np.stack(vectors), axis=0)
    norm = float(np.linalg.norm(avg))
    avg = (avg / norm if norm > 1e-6 else avg).astype(np.float32)
    db = get_db()
    db.execute(
        """INSERT INTO authorized_appearance(person_id, appearance_embedding, samples, updated_at)
           VALUES(?,?,?,CURRENT_TIMESTAMP)
           ON CONFLICT(person_id) DO UPDATE SET
             appearance_embedding=excluded.appearance_embedding,
             samples=excluded.samples, updated_at=CURRENT_TIMESTAMP""",
        (person["person_id"], avg.tobytes(), len(vectors)))
    db.commit()
    invalidate_authorized_appearance_gallery()
    flash(f"{person['name']} ge clothing/body profile eka manually {len(vectors)} photo(s) walin save una - "
          f"mulin thibba auto-learned profile eka replace una.", "success")
    return redirect(url_for("edit_person", person_pk=person_pk) + "#appearance")


@app.route("/admin/people/<int:person_pk>/appearance/clear", methods=["POST"])
@admin_required
def clear_person_appearance(person_pk):
    """Delete person_id's long-term clothing/body profile entirely, so the next real
    face confirmation starts building a fresh one from scratch (see
    update_authorized_appearance)."""
    person = get_db().execute("SELECT person_id FROM people WHERE id=?", (person_pk,)).fetchone()
    if person and person["person_id"]:
        get_db().execute("DELETE FROM authorized_appearance WHERE person_id=?", (person["person_id"],))
        get_db().execute("DELETE FROM authorized_outfits WHERE person_id=?", (person["person_id"],))
        get_db().commit()
        invalidate_authorized_appearance_gallery()
        flash("Clothing/body profile cleared - ita passe real face confirmation ekakin aluthen hadenawa.", "success")
    return redirect(url_for("edit_person", person_pk=person_pk) + "#appearance")


@app.route("/admin/people/<int:person_pk>/profile/delete", methods=["POST"])
@admin_required
def delete_person_profile(person_pk):
    """Dashboard "Delete Saved Profile": remove ALL of this person's saved body
    profiles at once - clothing (front + back view), body shape and pose - plus the
    in-memory current-visit profile, so nothing old keeps matching. Face photos and
    the person record are untouched. JSON (called by fetch from the dashboard)."""
    db = get_db()
    person = db.execute("SELECT person_id, name FROM people WHERE id=?", (person_pk,)).fetchone()
    if not person or not person["person_id"]:
        return jsonify(ok=False, message="Person not found."), 404
    pid = person["person_id"]
    job = _VIDEO_ENROLL_JOBS.get(person_pk)
    if job and job.get("state") in _VIDEO_ENROLL_ACTIVE:
        return jsonify(ok=False, message="Recording is running for this person - wait until it finishes."), 409
    removed = {}
    removed["dataset"] = _clear_walk_dataset(pid)
    removed["outfits"] = db.execute("DELETE FROM authorized_outfits WHERE person_id=?", (pid,)).rowcount
    db.execute("DELETE FROM authorized_band_profiles WHERE person_id=?", (pid,))
    for table, label in (("authorized_appearance", "appearance"), ("body_shape_features", "shape"),
                         ("pose_features", "pose")):
        removed[label] = db.execute(f"DELETE FROM {table} WHERE person_id=?", (pid,)).rowcount
    db.commit()
    invalidate_authorized_appearance_gallery()
    invalidate_body_shape_gallery()
    invalidate_pose_gallery()
    with AUTHORIZED_SESSION_LOCK:
        _authorized_session_profiles.pop(pid, None)
    for cache in (_last_alt_persist, _last_authorized_persist, _last_continuous_profile_check):
        cache.pop(pid, None)
    print(f"[Profile] {pid}: saved profile deleted {removed}")
    if not any(removed.values()):
        return jsonify(ok=True, message=f"{person['name']} has no saved profile - nothing to delete.")
    return jsonify(ok=True, message=f"Deleted {person['name']}'s saved profile (Appearance, Shape, Pose).")


def _outfit_validity(utc_text, valid_hours, keep_days=None):
    """For the Saved Profiles page: can this outfit still name someone who walks in with the face
    covered (Settings > Tracking > "Saved Clothing Profile Valid For"), and until when; and when it is
    deleted (earlier outfits only: OUTFIT_KEEP_DAYS after it was last worn)."""
    try:
        from datetime import timezone
        t = datetime.strptime(str(utc_text), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).astimezone()
    except (TypeError, ValueError):
        return {"usable": False, "until": "", "deleted_on": ""}
    now_ = datetime.now().astimezone()
    until = t + timedelta(hours=valid_hours)
    out = {"usable": now_ <= until, "until": until.strftime("%Y-%m-%d %I:%M %p"), "deleted_on": ""}
    if keep_days:
        out["deleted_on"] = (t + timedelta(days=keep_days)).strftime("%Y-%m-%d")
    return out


def _utc_text_to_local(text):
    """'YYYY-MM-DD HH:MM:SS' stored by SQLite CURRENT_TIMESTAMP (UTC) -> local display text."""
    try:
        from datetime import timezone
        dt = datetime.strptime(str(text), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).astimezone()
        return dt.strftime("%Y-%m-%d %I:%M %p")
    except (TypeError, ValueError):
        return str(text or "")


@app.route("/admin/saved-profiles")
@admin_required
def saved_profiles_page():
    """Every registered person's automatically saved clothing outfits (current + earlier
    ones), with the photo taken when each was saved - the admin can delete any of them."""
    db = get_db()
    people = db.execute("SELECT id, person_id, name, status FROM people "
                        "WHERE person_id IS NOT NULL AND person_id<>'' ORDER BY name COLLATE NOCASE").fetchall()
    current = {r["person_id"]: r for r in db.execute(
        "SELECT person_id, upper_color, lower_color, back_upper, back_lower, updated_at, samples, "
        "appearance_embedding_alt IS NOT NULL AS has_back, snapshot IS NOT NULL AS has_photo "
        "FROM authorized_appearance")}
    older = {}
    for r in db.execute("SELECT id, person_id, upper_color, lower_color, back_upper, back_lower, saved_at, last_seen_at, "
                        "appearance_embedding_alt IS NOT NULL AS has_back, snapshot IS NOT NULL AS has_photo "
                        "FROM authorized_outfits ORDER BY last_seen_at DESC, id DESC"):
        older.setdefault(r["person_id"], []).append(r)
    shape_at = {r[0]: r[1] for r in db.execute("SELECT person_id, updated_at FROM body_shape_features")}
    pose_at = {r[0]: r[1] for r in db.execute("SELECT person_id, updated_at FROM pose_features")}
    valid_hours = _direct_entry_max_age(get_settings())
    with_profiles, without = [], []
    for p in people:
        pid = p["person_id"]
        outfits = []
        cur = current.get(pid)
        if cur is not None:
            outfits.append({"kind": "current", "key": pid, "upper": cur["upper_color"], "lower": cur["lower_color"],
                            "back_upper": cur["back_upper"], "back_lower": cur["back_lower"],
                            "has_back": bool(cur["has_back"]), "has_photo": bool(cur["has_photo"]),
                            "saved": _utc_text_to_local(cur["updated_at"]), "seen": None,
                            **_outfit_validity(cur["updated_at"], valid_hours)})
        for o in older.get(pid, []):
            outfits.append({"kind": "outfit", "key": str(o["id"]), "upper": o["upper_color"], "lower": o["lower_color"],
                            "back_upper": o["back_upper"], "back_lower": o["back_lower"],
                            "has_back": bool(o["has_back"]), "has_photo": bool(o["has_photo"]),
                            "saved": _utc_text_to_local(o["saved_at"]), "seen": _utc_text_to_local(o["last_seen_at"]),
                            **_outfit_validity(o["last_seen_at"], valid_hours, OUTFIT_KEEP_DAYS)})
        item = {"person": p, "outfits": outfits,
                "shape_at": _utc_text_to_local(shape_at[pid]) if pid in shape_at else None,
                "pose_at": _utc_text_to_local(pose_at[pid]) if pid in pose_at else None}
        (with_profiles if outfits or item["shape_at"] or item["pose_at"] else without).append(item)
    return render_template("saved_profiles.html", user=g.user, rows=with_profiles, without=without,
                           max_outfits=MAX_SAVED_OUTFITS, keep_days=OUTFIT_KEEP_DAYS, valid_hours=valid_hours,
                           valid_label={12: "12 hours", 24: "24 hours", 48: "2 days", 168: "1 week"}.get(int(valid_hours), f"{valid_hours:g} hours"))


@app.route("/admin/saved-profiles/photo/<kind>/<key>")
@admin_required
def saved_profile_photo(kind, key):
    db = get_db()
    if kind == "current":
        row = db.execute("SELECT snapshot FROM authorized_appearance WHERE person_id=?", (key,)).fetchone()
    elif kind == "outfit" and key.isdigit():
        row = db.execute("SELECT snapshot FROM authorized_outfits WHERE id=?", (int(key),)).fetchone()
    else:
        row = None
    if not row or not row[0]:
        abort(404)
    return Response(bytes(row[0]), mimetype="image/jpeg", headers={"Cache-Control": "private, max-age=300"})


@app.route("/admin/saved-profiles/delete", methods=["POST"])
@admin_required
def saved_profile_delete():
    """Delete one saved outfit (kind=outfit), the current outfit (kind=current - the
    most recent earlier outfit then becomes current), or all of a person's saved
    profiles (kind=all - clothing outfits, body shape and pose)."""
    kind, key = request.form.get("kind", ""), request.form.get("key", "").strip()
    db = get_db()
    pid = None
    if kind == "outfit" and key.isdigit():
        row = db.execute("SELECT person_id FROM authorized_outfits WHERE id=?", (int(key),)).fetchone()
        if row:
            pid = row[0]
            db.execute("DELETE FROM authorized_outfits WHERE id=?", (int(key),))
            msg = "Saved outfit deleted."
    elif kind == "current" and key:
        pid = key
        db.execute("DELETE FROM authorized_appearance WHERE person_id=?", (pid,))
        db.execute("DELETE FROM authorized_band_profiles WHERE person_id=?", (pid,))
        newest = db.execute(
            "SELECT id, appearance_embedding, appearance_embedding_alt, upper_color, lower_color, snapshot, last_seen_at "
            "FROM authorized_outfits WHERE person_id=? ORDER BY last_seen_at DESC, id DESC LIMIT 1", (pid,)).fetchone()
        if newest is not None:
            _write_current_outfit(db, pid, newest[1], newest[2], newest[3], newest[4], newest[5])
            # Keep its real age: a promoted old outfit must not look freshly confirmed.
            db.execute("UPDATE authorized_appearance SET updated_at=? WHERE person_id=?", (newest[6], pid))
            db.execute("DELETE FROM authorized_outfits WHERE id=?", (newest[0],))
            msg = "Current outfit deleted - the most recent earlier outfit is now the current one."
        else:
            msg = "Current outfit deleted."
    elif kind == "all" and key:
        pid = key
        for table in ("authorized_appearance", "authorized_outfits", "body_shape_features", "pose_features",
                      "authorized_band_profiles"):
            db.execute(f"DELETE FROM {table} WHERE person_id=?", (pid,))
        _clear_walk_dataset(pid)
        msg = "All saved profiles deleted for this person."
    if pid is None:
        flash("Nothing to delete.", "error")
        return redirect(url_for("saved_profiles_page"))
    db.commit()
    invalidate_authorized_appearance_gallery()
    if kind == "all":
        invalidate_body_shape_gallery()
        invalidate_pose_gallery()
    with AUTHORIZED_SESSION_LOCK:
        _authorized_session_profiles.pop(pid, None)  # this visit's clothing may be the deleted outfit
    print(f"[Profile] {pid}: {msg}")
    flash(msg, "success")
    return redirect(url_for("saved_profiles_page") + f"#p-{pid}")


@app.route("/api/cameras/<int:camera_id>/tracks")
@login_required
def api_camera_tracks(camera_id):
    """Live person tracks of one camera (Kalman body tracker), keyed by camera_id +
    track_id - for a client that wants to draw / list them itself. Boxes are in the
    camera's full-resolution pixels. Empty when the camera runs the legacy tracker."""
    with CAMERA_WORKERS_LOCK:
        worker = CAMERA_WORKERS.get(int(camera_id))
    snap = getattr(worker, "track_snapshot", None) if worker is not None else None
    if not snap or time.time() - snap.get("t", 0) > 5:
        return jsonify(camera_id=camera_id, engine=None, tracks=[])
    return jsonify(camera_id=camera_id, engine=snap["engine"], updated=snap["t"], tracks=snap["tracks"])


@app.route("/api/profile-notifications")
@admin_required
def api_profile_notifications():
    """Automatic profile saves since `after` (an events id), for the admin toast.
    Without `after` only the newest id is returned (so old saves aren't re-announced)."""
    db = get_db()
    latest = db.execute("SELECT COALESCE(MAX(id), 0) FROM events WHERE match_source='profile_saved'").fetchone()[0]
    after = request.args.get("after", type=int)
    items = []
    if after is not None:
        for r in db.execute("SELECT id, person_name, person_id, status, event_time, camera_name FROM events "
                            "WHERE match_source='profile_saved' AND id>? ORDER BY id LIMIT 10", (after,)):
            items.append({"id": r["id"], "name": r["person_name"], "person_id": r["person_id"],
                          "label": r["status"], "time": r["event_time"], "camera": r["camera_name"]})
    return jsonify(latest_id=latest, items=items, page=url_for("saved_profiles_page"))


# ---------------------------------------------------------------------------
# Walk-through Enrollment (Admin Dashboard -> Live View panel, "Record & Save
# Profile"). Replaces the old "stand in front of the camera for 10 s" recording,
# which produced close-up photos that look nothing like the same person seen
# far away in the tracking area.
#
#   1. FACE LOCK  - the person walks into the detection area and shows their
#      face. As soon as the live pipeline recognises THEIR face on a body track
#      (Kalman tracker), that body track ID is locked.
#   2. WALK (20 s) - they walk on through the tracking area (face not needed),
#      turn and come back towards the camera. Only the LOCKED track is sampled,
#      so other people in view never get mixed in. Each sample is labelled
#      FRONT (face matched just now, or pose shows the chest), BACK (pose shows
#      the back) or SIDE, and saved as a crop in the person's body dataset
#      (static/uploads/body_dataset/<person_id>/).
#   3. SAVE - front and back samples become the Appearance profile's front and
#      back views (so they are still recognised from a distance with their back
#      turned), plus Shape and Pose. Each table row is REPLACED, and the old
#      dataset folder is replaced with the new one.
#
# Frames are held in memory only during the job - no video file is written.
# Needs Tracker Engine = Kalman and Person Boxes ON for the camera (that is
# what provides the body track IDs); the job says so if they are missing.
# ---------------------------------------------------------------------------
VIDEO_ENROLL_SECONDS = 20        # walking time after the face lock
VIDEO_ENROLL_FACE_WAIT = 30      # how long to wait for the face in the detection area
VIDEO_ENROLL_FPS = 4             # samples per second from the locked track (~60 total)
VIDEO_ENROLL_TOP_N = 10          # best-quality shape/pose samples averaged
VIDEO_ENROLL_FRONT_FACE_AGE = 0.8   # face matched this recently = a FRONT sample
VIDEO_ENROLL_CROWD_IOU = 0.20    # another track overlapping this much = sample skipped (mixed people)
VIDEO_ENROLL_MIN_BOX_H = 60      # px; smaller boxes are too far away to be useful
VIDEO_ENROLL_MAX_DATASET = 40    # crop images kept per view in the dataset folder
VIDEO_ENROLL_SNAPSHOT_STALE = 3.0   # s; older track snapshot = the body tracker isn't running
WALK_DATASET_DIR = BASE_DIR / "static" / "uploads" / "body_dataset"


# ---- OSNet backbone choice (Settings > Tracking > Clothing Recognition Model) -------
# Clothing vectors from two OSNet models can't be compared with each other, so the
# model is applied ONCE at startup, before the cameras start, and every SAVED clothing
# vector is then recomputed with it from the saved crops (rollback = choose the other
# model and restart: the crops are kept, so it is re-embedded the same way). The DB
# file is backed up first. Measured on this site's crops (fusion/compare_backbones.py):
# separation AUC 0.68 (imagenet) -> 0.95 (msmt17); thresholds unchanged - the new
# model passes as many genuine pairs at every threshold and far fewer strangers.
OSNET_MODELS = {
    "imagenet": ("ImageNet backbone (original)", BASE_DIR / "models" / "osnet_x0_25.onnx"),
    "msmt17": ("Re-ID trained, MSMT17 (recommended)",
               BASE_DIR / "models" / "reid_candidates" / "osnet_x0_25_msmt17_combineall.onnx"),
}
OSNET_DEFAULT = "imagenet"
_osnet_applied = None


def osnet_model_key():
    return _osnet_applied or OSNET_DEFAULT


def _embed_crop_files(paths):
    """Mean L2-normalised OSNet vector of whole-crop images (None if none usable)."""
    import numpy as np
    vecs = []
    for f in paths:
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        e = cross_cam_reid.extract_embedding_from_box(img, {"x1": 0, "y1": 0, "x2": w - 1, "y2": h - 1})
        if e is not None:
            vecs.append(_norm_vec(np.asarray(e, dtype=np.float32)))
    return _norm_vec(np.mean(np.stack(vecs), axis=0)).astype(np.float32) if vecs else None


def _embed_jpeg_blob(blob):
    import numpy as np
    if not blob:
        return None
    img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    e = cross_cam_reid.extract_embedding_from_box(img, {"x1": 0, "y1": 0, "x2": w - 1, "y2": h - 1})
    return None if e is None else _norm_vec(np.asarray(e, dtype=np.float32)).astype(np.float32)


def _view_crops(person_id, view):
    """Saved crops of one view: the Capture-button set first, else the 20 s walk set."""
    base = _walk_dataset_path(person_id)
    for sub in (f"{view}_capture", view):
        files = sorted((base / sub).glob("*.jpg")) if (base / sub).is_dir() else []
        if files:
            return files, sub
    return [], None


def reembed_saved_profiles(db):
    """Recompute every saved clothing vector with the CURRENT OSNet model. Returns a report."""
    rep = {"current": [], "outfits": 0, "dropped": [], "back_cleared": []}
    for pid, snap in db.execute("SELECT person_id, snapshot FROM authorized_appearance").fetchall():
        files, src = _view_crops(pid, "front")
        front = _embed_crop_files(files) if files else _embed_jpeg_blob(snap)
        if front is None:
            db.execute("DELETE FROM authorized_appearance WHERE person_id=?", (pid,))
            rep["dropped"].append(pid)
            continue
        bfiles, bsrc = _view_crops(pid, "back")
        back = _embed_crop_files(bfiles) if bfiles else None
        db.execute("UPDATE authorized_appearance SET appearance_embedding=?, appearance_embedding_alt=? "
                   "WHERE person_id=?", (front.tobytes(), back.tobytes() if back is not None else None, pid))
        if back is None:
            db.execute("UPDATE authorized_appearance SET back_upper=NULL, back_lower=NULL WHERE person_id=?", (pid,))
            rep["back_cleared"].append(pid)
        rep["current"].append(f"{pid} (front from {src or 'photo'}, back from {bsrc or '-'})")
    for oid, snap in db.execute("SELECT id, snapshot FROM authorized_outfits").fetchall():
        v = _embed_jpeg_blob(snap)
        if v is None:
            db.execute("DELETE FROM authorized_outfits WHERE id=?", (oid,))
        else:
            db.execute("UPDATE authorized_outfits SET appearance_embedding=?, appearance_embedding_alt=NULL WHERE id=?",
                       (v.tobytes(), oid))
            rep["outfits"] += 1
    # Near/far band vectors come from the walk enrollment - re-done by the next enrollment.
    db.execute("DELETE FROM authorized_band_profiles")
    # Short-lived anonymous data of Unknown people: just forget the old-model vectors.
    db.execute("DELETE FROM body_persons")
    db.execute("UPDATE unknown_faces SET appearance_embedding=NULL")
    return rep


def apply_osnet_model_choice():
    """Load the chosen OSNet model; if the saved vectors belong to another model, back up
    the DB and re-embed them. Runs once per process, before camera workers start."""
    global _osnet_applied, _authorized_appearance_gallery
    if _osnet_applied is not None or cross_cam_reid is None:
        return
    try:
        with sqlite3.connect(DB_PATH, timeout=10) as db:
            row = dict(db.execute("SELECT setting_key, setting_value FROM app_settings WHERE setting_key IN "
                                  "('osnet_model','osnet_model_active')").fetchall())
            want = row.get("osnet_model", OSNET_DEFAULT)
            active = row.get("osnet_model_active", OSNET_DEFAULT)
            if want not in OSNET_MODELS or not OSNET_MODELS[want][1].is_file():
                print(f"[CrossCamReID] OSNet model '{want}' not available - using '{active}'")
                want = active if active in OSNET_MODELS else OSNET_DEFAULT
            cross_cam_reid.MODEL_PATH = OSNET_MODELS[want][1]
            cross_cam_reid._onnx_session, cross_cam_reid._onnx_tried = None, False
            _osnet_applied = want
            if want != active:
                backup = BASE_DIR / "backups" / f"security_before_osnet_{want}_{datetime.now():%Y%m%d_%H%M%S}.db"
                backup.parent.mkdir(exist_ok=True)
                with sqlite3.connect(backup) as bdb:
                    db.backup(bdb)
                print(f"[CrossCamReID] Switching clothing model {active} -> {want}; DB backed up to {backup.name}")
                rep = reembed_saved_profiles(db)
                db.execute("INSERT INTO app_settings(setting_key, setting_value) VALUES('osnet_model_active', ?) "
                           "ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value", (want,))
                db.commit()
                print(f"[CrossCamReID] Re-embedded: {rep}")
            print(f"[CrossCamReID] Clothing model: {OSNET_MODELS[want][0]} ({OSNET_MODELS[want][1].name})")
    except Exception as exc:
        print(f"[CrossCamReID] OSNet model choice not applied: {exc}")
        _osnet_applied = _osnet_applied or OSNET_DEFAULT
    with AUTHORIZED_APPEARANCE_LOCK:
        _authorized_appearance_gallery = None
    _authorized_session_profiles.clear()
_VIDEO_ENROLL_ACTIVE = ("waiting_face", "recording", "analyzing")
_VIDEO_ENROLL_JOBS = {}          # person_pk -> job dict (see _video_enroll_public)
_VIDEO_ENROLL_LOCK = _threading.Lock()


def _video_enroll_setting_on(camera_id, key):
    """Global app setting with this camera's per-camera override applied."""
    try:
        with sqlite3.connect(DB_PATH, timeout=2) as db:
            row = db.execute("SELECT setting_value FROM app_settings WHERE setting_key=?", (key,)).fetchone()
            value = row[0] if row else "0"
            if key in PER_CAMERA_KEYS:
                over = db.execute("SELECT setting_value FROM camera_settings WHERE camera_id=? AND setting_key=?",
                                  (int(camera_id), key)).fetchone()
                if over:
                    value = over[0]
            return str(value) == "1"
    except sqlite3.Error:
        return False


def _video_enroll_public(job):
    return {k: job.get(k) for k in ("state", "elapsed", "duration", "frames", "summary", "branches", "message",
                                     "wait_left", "track_id", "views", "skipped", "mode")}


def _enroll_box_iou(a, b):
    """IoU of two {"x1","y1","x2","y2"} boxes (module-level twin of the camera loop's box_iou)."""
    ix = max(0.0, min(float(a["x2"]), float(b["x2"])) - max(float(a["x1"]), float(b["x1"])))
    iy = max(0.0, min(float(a["y2"]), float(b["y2"])) - max(float(a["y1"]), float(b["y1"])))
    inter = ix * iy
    area = lambda r: max(0.0, float(r["x2"]) - float(r["x1"])) * max(0.0, float(r["y2"]) - float(r["y1"]))
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _walk_dataset_path(person_id):
    """Dataset folder of one person. The ID is reduced to safe filename characters."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(person_id)).strip("._") or "person"
    return WALK_DATASET_DIR / safe


def _clear_walk_dataset(person_id):
    """Delete a person's walk-through crop dataset. Returns the number of files removed."""
    import shutil
    folder = _walk_dataset_path(person_id)
    if not folder.is_dir():
        return 0
    count = sum(1 for p in folder.rglob("*") if p.is_file())
    shutil.rmtree(folder, ignore_errors=True)
    return count


ENROLL_VIEW_SPLIT_SIM = 0.85   # two groups of frames less alike than this = two different views
ENROLL_VIEW_MIN_FRAMES = 3


def _split_front_back(embeddings):
    """Split a recording's clothing vectors into two views (e.g. front and back,
    when the person turned around) with a small 2-means. Returns
    (primary, alt_or_None, n_primary, n_alt). One view only when the two groups
    are similar anyway, or one of them has too few frames. Averaging front and
    back together - the old behaviour - gave a vector that matched NEITHER side
    well: a back-turned person scored only ~0.5 against their own profile."""
    import numpy as np
    X = np.stack([v / max(float(np.linalg.norm(v)), 1e-6) for v in embeddings]).astype(np.float32)

    def unit(v):
        n = float(np.linalg.norm(v))
        return (v / n if n > 1e-6 else v).astype(np.float32)

    mean = unit(X.mean(axis=0))
    if len(X) < 2 * ENROLL_VIEW_MIN_FRAMES:
        return mean, None, len(X), 0
    a = X[int(np.argmin(X @ mean))]          # the frame least like the average
    b = X[int(np.argmin(X @ a))]             # the frame least like that one
    for _ in range(8):
        to_a = (X @ a) >= (X @ b)
        if to_a.all() or (~to_a).all():
            return mean, None, len(X), 0
        a, b = unit(X[to_a].mean(axis=0)), unit(X[~to_a].mean(axis=0))
    n_a, n_b = int(to_a.sum()), int((~to_a).sum())
    if float(a @ b) >= ENROLL_VIEW_SPLIT_SIM or min(n_a, n_b) < ENROLL_VIEW_MIN_FRAMES:
        return mean, None, len(X), 0
    return (a, b, n_a, n_b) if n_a >= n_b else (b, a, n_b, n_a)


def _front_back_from_labels(labelled):
    """labelled: [(view, embedding)] with view "front" / "back" / "side".
    Front and back views come from the labels themselves when both have enough
    samples; side samples join whichever of the two they are closer to. Falls
    back to the unlabelled 2-means split otherwise. Same return shape as
    _split_front_back."""
    import numpy as np

    def unit(v):
        n = float(np.linalg.norm(v))
        return (v / n if n > 1e-6 else v).astype(np.float32)

    front = [unit(e) for v, e in labelled if v == "front"]
    back = [unit(e) for v, e in labelled if v == "back"]
    if len(front) < ENROLL_VIEW_MIN_FRAMES or len(back) < ENROLL_VIEW_MIN_FRAMES:
        return _split_front_back([e for _, e in labelled])
    f_mean, b_mean = unit(np.mean(front, axis=0)), unit(np.mean(back, axis=0))
    for v, e in labelled:
        if v == "side":
            e = unit(e)
            (front if float(e @ f_mean) >= float(e @ b_mean) else back).append(e)
    f_mean, b_mean = unit(np.mean(front, axis=0)), unit(np.mean(back, axis=0))
    if float(f_mean @ b_mean) >= 0.97:   # same clothes all round: one view is enough
        return unit(np.mean(front + back, axis=0)), None, len(front) + len(back), 0
    return f_mean, b_mean, len(front), len(back)


def _view_from_pose(keypoints, box_w):
    """'front' / 'back' / 'side' from 17 COCO keypoints. Seen from the front, the
    person's LEFT shoulder (5) is on the image's right of their RIGHT shoulder (6);
    seen from the back it is the other way round. A clear nose + both eyes also
    means front."""
    try:
        kp = keypoints
        conf = 0.30
        ls, rs = kp[5], kp[6]
        if ls[2] >= conf and rs[2] >= conf and abs(float(ls[0]) - float(rs[0])) >= 0.12 * max(1.0, box_w):
            return "front" if float(ls[0]) > float(rs[0]) else "back"
        if kp[0][2] >= 0.5 and kp[1][2] >= 0.5 and kp[2][2] >= 0.5:
            return "front"
    except Exception:
        pass
    return "side"


def _best_detection_for(people, box):
    """The detector box (with its mask) that matches a tracked box best, or None."""
    best, best_iou = None, 0.35
    for p in people or []:
        iou = _enroll_box_iou(p, box)
        if iou > best_iou:
            best, best_iou = p, iou
    return best


def _video_enroll_analyze(samples, camera_id):
    """samples: [{"frame", "box", "front_hint"}] of the LOCKED track only.
    Runs the three branches, labels each sample front/back/side and keeps a crop
    of each for the dataset. Returns {branch: {"ok", "reason", ...}} plus
    res["dataset"] = [(view, jpeg_bytes)]. Never raises."""
    import numpy as np
    res = {"appearance": {"ok": False, "reason": ""},
           "shape": {"ok": False, "reason": ""},
           "pose": {"ok": False, "reason": ""},
           "dataset": [], "views": {"front": 0, "back": 0, "side": 0}}

    app_ok = cross_cam_reid is not None and cross_cam_reid.osnet_available()
    if not app_ok:
        res["appearance"]["reason"] = "OSNet model not installed"
    det_ok = detect_people is not None and person_model_path is not None and bool(person_model_path())
    shape_ok = det_ok and body_shape_extractor is not None and _video_enroll_setting_on(camera_id, "person_detection")
    if body_shape_extractor is None:
        res["shape"]["reason"] = "body_shape_extractor.py not available"
    elif not shape_ok:
        res["shape"]["reason"] = "Person Detection is OFF"
    pose_ok = False
    if pose_estimator is None or pose_feature_extractor is None:
        res["pose"]["reason"] = "pose modules not available"
    elif not pose_estimator.MODEL_PATH.is_file():
        res["pose"]["reason"] = "model not installed"
    elif not pose_estimator.pose_available():
        res["pose"]["reason"] = "model failed to load"
    else:
        pose_ok = True

    labelled, color_samples, shapes, poses = [], [], [], []
    back_color_samples = []   # colours read on BACK-view frames only (shown on the saved profile)
    ratios = []   # distance (box height / frame height) of each labelled sample
    snapshot = None
    for s in samples:
        frame, box = s["frame"], dict(s["box"])
        # Use the detector's own box (tighter, and it carries the body mask Shape
        # needs) when one lines up with the tracked box; else the tracked box.
        if det_ok:
            try:
                det = _best_detection_for(detect_people(frame), box)
                if det is not None:
                    box = det
            except Exception as exc:
                print(f"[WalkEnroll] Person detection failed on a frame: {exc}")
        partial = _box_is_partial(box, frame)

        pose = None
        if pose_ok:
            try:
                pose = pose_estimator.estimate_pose_from_box(frame, box)
                if pose is not None:
                    vec, q = pose_feature_extractor.extract_pose_vector(pose["keypoints"], pose["box_h"])
                    if vec is not None:
                        poses.append((float(q), np.asarray(vec, dtype=np.float32)))
            except Exception as exc:
                print(f"[WalkEnroll] Pose extraction failed on a frame: {exc}")
                pose = None

        if s.get("front_hint"):
            view = "front"
        elif pose is not None:
            view = _view_from_pose(pose["keypoints"], pose.get("box_w", box["x2"] - box["x1"]))
        else:
            view = "side"
        res["views"][view] += 1

        crop = _person_snapshot_jpeg(frame, box, height=256)
        if crop is not None:
            res["dataset"].append((view, crop))

        if app_ok:
            try:
                emb = cross_cam_reid.extract_embedding_from_box(frame, box)
                if emb is not None:
                    labelled.append((view, np.asarray(emb, dtype=np.float32)))
                    ratios.append(_body_distance_ratio(box, frame))
                    if (snapshot is None or view == "front") and not partial and crop is not None:
                        if snapshot is None or not snapshot[0]:
                            snapshot = (view == "front", _person_snapshot_jpeg(frame, box))
            except Exception as exc:
                print(f"[WalkEnroll] Appearance embedding failed on a frame: {exc}")
            if sample_clothes_person is not None:
                try:
                    color_samples.append(sample_clothes_person(frame, box))
                    if view == "back":
                        back_color_samples.append(color_samples[-1])
                except Exception:
                    pass
        if shape_ok and not partial:  # cut-off boxes give a wrong shape
            try:
                vec, q = body_shape_extractor.extract_shape_vector(box)
                if vec is not None:
                    shapes.append((float(q), np.asarray(vec, dtype=np.float32)))
            except Exception as exc:
                print(f"[WalkEnroll] Shape extraction failed on a frame: {exc}")

    if not samples:
        for name in ("appearance", "shape", "pose"):
            if not res[name]["reason"]:
                res[name]["reason"] = "the tracked person was never in view"
        return res

    if app_ok:
        if labelled:
            primary, alt, n_primary, n_alt = _front_back_from_labels(labelled)
            up = low = back_up = back_low = ""
            if vote_colors is not None and color_samples:
                up, _ = vote_colors(color_samples, "upper")
                low, _ = vote_colors(color_samples, "lower")
            if vote_colors is not None and back_color_samples and alt is not None:
                back_up, _ = vote_colors(back_color_samples, "upper")
                back_low, _ = vote_colors(back_color_samples, "lower")
            res["appearance"] = {"ok": True, "reason": "", "vector": primary, "alt": alt,
                                 "samples": len(labelled), "n_primary": n_primary, "n_alt": n_alt,
                                 "upper": up or "", "lower": low or "",
                                 "back_upper": back_up or None, "back_lower": back_low or None,
                                 "upper_set": _colour_set(color_samples, "upper"),
                                 "lower_set": _colour_set(color_samples, "lower"),
                                 "upper_hexes": _hex_list(color_samples, "upper"),
                                 "lower_hexes": _hex_list(color_samples, "lower"),
                                 "snapshot": snapshot[1] if snapshot else None,
                                 "bands": _near_far_bands(labelled, ratios)}
        else:
            res["appearance"]["reason"] = "no usable frames"

    for name, items, ok in (("shape", shapes, shape_ok), ("pose", poses, pose_ok)):
        if not ok:
            continue
        if not items:
            res[name]["reason"] = ("no usable body mask" if name == "shape" else "no confident pose") + " in any frame"
            continue
        best = sorted(items, key=lambda t: t[0], reverse=True)[:VIDEO_ENROLL_TOP_N]
        avg = np.mean(np.stack([v for _, v in best]), axis=0).astype(np.float32)
        res[name] = {"ok": True, "reason": "", "vector": avg, "quality": best[0][0], "samples": len(best)}
    return res


ENROLL_BAND_MIN_SAMPLES = 4     # per band (near / far)
ENROLL_BAND_MIN_SPREAD = 1.3    # nearest box at least this many times taller than the farthest


def _near_far_bands(labelled, ratios):
    """Split the walk's samples at the median distance into NEAR and FAR, each with
    its own front/back vectors - the camera saw the person close up and far away
    separately, and those look different. None when the walk did not cover clearly
    different distances or a band has too few samples."""
    import numpy as np
    pairs = [(lv, r) for lv, r in zip(labelled, ratios) if r is not None]
    if len(pairs) < 2 * ENROLL_BAND_MIN_SAMPLES:
        return None
    rs = np.array([r for _, r in pairs], dtype=np.float32)
    if float(rs.max()) < ENROLL_BAND_MIN_SPREAD * max(float(rs.min()), 1e-3):
        return None   # stood at about one distance the whole time
    split = float(np.median(rs))
    near = [lv for lv, r in pairs if r >= split]
    far = [lv for lv, r in pairs if r < split]
    if len(near) < ENROLL_BAND_MIN_SAMPLES or len(far) < ENROLL_BAND_MIN_SAMPLES:
        return None
    nf, nb, _, _ = _front_back_from_labels(near)
    ff, fb, _, _ = _front_back_from_labels(far)
    return {"split": split, "near": (nf, nb, len(near)), "far": (ff, fb, len(far))}


def _save_walk_dataset(person_id, dataset, meta):
    """REPLACE the person's crop dataset folder: front/, back/, side/ JPEGs plus
    dataset.json. Evenly thins each view to VIDEO_ENROLL_MAX_DATASET images.
    Returns {view: count}."""
    counts = {}
    if not dataset:
        return counts
    _clear_walk_dataset(person_id)
    folder = _walk_dataset_path(person_id)
    by_view = {}
    for view, jpg in dataset:
        by_view.setdefault(view, []).append(jpg)
    for view, items in by_view.items():
        if len(items) > VIDEO_ENROLL_MAX_DATASET:
            step = len(items) / float(VIDEO_ENROLL_MAX_DATASET)
            items = [items[int(i * step)] for i in range(VIDEO_ENROLL_MAX_DATASET)]
        (folder / view).mkdir(parents=True, exist_ok=True)
        for i, jpg in enumerate(items, 1):
            (folder / view / f"{view}_{i:03d}.jpg").write_bytes(jpg)
        counts[view] = len(items)
    try:
        (folder / "dataset.json").write_text(json.dumps(dict(meta, images=counts), indent=2), encoding="utf-8")
    except Exception:
        pass
    return counts


def _video_enroll_save(person_id, res, keep_existing=False):
    """REPLACE each successful branch's row for person_id. Returns list of saved branch names.
    keep_existing (automatic walk): when this walk is the SAME outfit as the current one but
    did not see the back, or did not cover near and far, the views already saved are kept."""
    saved = []
    db = sqlite3.connect(DB_PATH, timeout=5)
    try:
        a = res["appearance"]
        if a["ok"]:
            # This recording becomes the CURRENT outfit. If the person's current saved
            # outfit is a different one, it is kept in the saved outfits (still matched)
            # instead of being thrown away - people wear several outfits a day. The
            # BACK view is saved as the alt view; with no back view, no alt (the old
            # one belonged to another outfit).
            import numpy as np
            cur = db.execute("SELECT appearance_embedding, appearance_embedding_alt, back_upper, back_lower "
                             "FROM authorized_appearance WHERE person_id=?", (person_id,)).fetchone()
            same_outfit = False
            if cur is not None and cur[0] and cross_cam_reid is not None:
                cur_vec = _norm_vec(np.frombuffer(cur[0], dtype=np.float32))
                if cur_vec is not None and cross_cam_reid.cosine(cur_vec, a["vector"]) < AUTHORIZED_PROFILE_SAME_OUTFIT_THRESHOLD:
                    _archive_current_outfit(db, person_id)
                else:
                    same_outfit = cur_vec is not None
            alt_bytes = a["alt"].tobytes() if a.get("alt") is not None else None
            kept_back = keep_existing and same_outfit and alt_bytes is None and cur[1] is not None
            if kept_back:
                alt_bytes = cur[1]   # this walk saw no back view: keep the one this outfit already has
            _write_current_outfit(db, person_id, a["vector"].tobytes(), alt_bytes, a["upper"], a["lower"],
                                  a.get("snapshot"), samples=a["samples"],
                                  upper_hexes=a.get("upper_hexes"), lower_hexes=a.get("lower_hexes"))
            if kept_back:
                db.execute("UPDATE authorized_appearance SET back_upper=?, back_lower=? WHERE person_id=?",
                           (cur[2], cur[3], person_id))
            elif alt_bytes is not None:   # the walk's BACK view also gets its own colours
                db.execute("UPDATE authorized_appearance SET back_upper=?, back_lower=? WHERE person_id=?",
                           (a.get("back_upper"), a.get("back_lower"), person_id))
            bands = a.get("bands")
            if not bands and keep_existing and same_outfit:
                bands = "keep"   # no near/far split this time: the outfit's saved near/far views stay
            if bands == "keep":
                pass
            elif bands:
                blob = lambda v: v.astype(np.float32).tobytes() if v is not None else None
                db.execute(
                    """INSERT INTO authorized_band_profiles(person_id, split, near_front, near_back, far_front,
                                                            far_back, near_samples, far_samples, upper_set, lower_set,
                                                            updated_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)
                       ON CONFLICT(person_id) DO UPDATE SET split=excluded.split,
                         upper_set=excluded.upper_set, lower_set=excluded.lower_set,
                         near_front=excluded.near_front, near_back=excluded.near_back,
                         far_front=excluded.far_front, far_back=excluded.far_back,
                         near_samples=excluded.near_samples, far_samples=excluded.far_samples,
                         updated_at=CURRENT_TIMESTAMP""",
                    (person_id, bands["split"], blob(bands["near"][0]), blob(bands["near"][1]),
                     blob(bands["far"][0]), blob(bands["far"][1]), bands["near"][2], bands["far"][2],
                     json.dumps(a.get("upper_set") or []), json.dumps(a.get("lower_set") or [])))
            else:
                db.execute("DELETE FROM authorized_band_profiles WHERE person_id=?", (person_id,))
            saved.append("appearance")
        s = res["shape"]
        if s["ok"]:
            db.execute(
                """INSERT INTO body_shape_features(person_id, shape_vector, quality, samples, updated_at)
                   VALUES(?,?,?,?,CURRENT_TIMESTAMP)
                   ON CONFLICT(person_id) DO UPDATE SET
                     shape_vector=excluded.shape_vector, quality=excluded.quality,
                     samples=excluded.samples, updated_at=CURRENT_TIMESTAMP""",
                (person_id, s["vector"].tobytes(), s["quality"], s["samples"]))
            saved.append("shape")
        p = res["pose"]
        if p["ok"]:
            db.execute(
                """INSERT INTO pose_features(person_id, pose_vector, quality, samples, updated_at)
                   VALUES(?,?,?,?,CURRENT_TIMESTAMP)
                   ON CONFLICT(person_id) DO UPDATE SET
                     pose_vector=excluded.pose_vector, quality=excluded.quality,
                     samples=excluded.samples, updated_at=CURRENT_TIMESTAMP""",
                (person_id, p["vector"].tobytes(), p["quality"], p["samples"]))
            saved.append("pose")
        db.commit()
    finally:
        db.close()
    if "appearance" in saved:
        invalidate_authorized_appearance_gallery()
    if "shape" in saved:
        invalidate_body_shape_gallery()
    if "pose" in saved:
        invalidate_pose_gallery()
    return saved


def _fresh_track_snapshot(worker):
    snap = getattr(worker, "track_snapshot", None)
    if not snap or time.time() - snap.get("t", 0) > VIDEO_ENROLL_SNAPSHOT_STALE:
        return None
    return snap


def _face_locked_track(snap, person_id):
    """Track ID whose body carries person_id's face matched right now, or None."""
    best = None
    for t in snap.get("tracks", []):
        if str(t.get("person_id") or "") != str(person_id):
            continue
        age = t.get("face_age")
        if age is None or age > VIDEO_ENROLL_FRONT_FACE_AGE or t.get("predicted") and t.get("since_update", 0) > 0.3:
            continue
        if best is None or age < best["face_age"]:
            best = t
    return best["track_id"] if best else None


def _wait_face_lock(job, worker, person_id):
    """Wait (VIDEO_ENROLL_FACE_WAIT s) until person_id's face is recognised on a body
    track of this camera; returns that body track id. Raises RuntimeError on failure."""
    started = time.monotonic()
    track_id = None
    no_tracker_since = None
    while track_id is None:
        if worker.stop_event.is_set():
            raise RuntimeError("camera worker stopped")
        if job.get("cancel"):
            raise RuntimeError("cancelled")
        left = VIDEO_ENROLL_FACE_WAIT - (time.monotonic() - started)
        job["wait_left"] = max(0, int(math.ceil(left)))
        if left <= 0:
            raise RuntimeError(f"face not recognised within {VIDEO_ENROLL_FACE_WAIT}s - walk into the detection "
                               "area and look at the camera until your name shows on the body box")
        snap = _fresh_track_snapshot(worker)
        if snap is None:
            no_tracker_since = no_tracker_since or time.monotonic()
            if time.monotonic() - no_tracker_since > 6:
                raise RuntimeError("no body tracks from this camera - set Tracker Engine to Kalman and turn "
                                   "Person Boxes ON (Settings), and keep the Live View open")
        else:
            no_tracker_since = None
            track_id = _face_locked_track(snap, person_id)
        if track_id is None:
            time.sleep(0.1)
    return track_id


def _video_enroll_run(job, worker, person_id, camera_id, auto=False, person_name="", camera_name=""):
    """auto=True: started by the system itself for a new / incomplete outfit (see
    maybe_start_auto_walk) - saved only with enough clean samples, keeps the outfit's
    existing back / near-far views when this walk missed them, and logs an event."""
    samples = []
    try:
        # ---- 1. wait for the face in the detection area --------------------------
        track_id = _wait_face_lock(job, worker, person_id)

        # ---- 2. follow the locked body track for VIDEO_ENROLL_SECONDS -----------
        job.update(state="recording", track_id=track_id, wait_left=0, elapsed=0)
        print(f"[WalkEnroll] {person_id} camera {camera_id}: face locked on body track #{track_id}")
        walk_start = time.monotonic()
        interval = 1.0 / VIDEO_ENROLL_FPS
        next_grab = walk_start
        last_snap_t = None
        last_seen = walk_start
        skipped = {"crowded": 0, "lost": 0, "small": 0}
        views = {"front": 0, "back": 0, "side": 0}
        while True:
            now = time.monotonic()
            elapsed = now - walk_start
            job["elapsed"] = min(VIDEO_ENROLL_SECONDS, int(elapsed))
            if elapsed >= VIDEO_ENROLL_SECONDS:
                break
            if worker.stop_event.is_set():
                raise RuntimeError("camera worker stopped during recording")
            if job.get("cancel"):
                raise RuntimeError("cancelled")
            if now < next_grab:
                time.sleep(0.03)
                continue
            next_grab = now + interval
            snap = _fresh_track_snapshot(worker)
            if snap is None or snap.get("t") == last_snap_t or snap.get("raw") is None:
                continue
            last_snap_t = snap.get("t")
            tracks = snap.get("tracks", [])
            mine = next((t for t in tracks if t["track_id"] == track_id), None)
            if mine is None:
                # Track ended (out of view too long). Pick the person up again only
                # by their face - never guess from position alone.
                relock = _face_locked_track(snap, person_id)
                if relock is not None:
                    print(f"[WalkEnroll] {person_id}: track #{track_id} lost, re-locked on #{relock} by face")
                    track_id = relock
                    job["track_id"] = track_id
                    mine = next((t for t in tracks if t["track_id"] == track_id), None)
            if mine is None or (mine.get("predicted") and mine.get("since_update", 0) > 0.3):
                skipped["lost"] += 1
                job["skipped"] = dict(skipped)
                continue
            last_seen = now
            box = {"x1": mine["box"][0], "y1": mine["box"][1], "x2": mine["box"][2], "y2": mine["box"][3]}
            if box["y2"] - box["y1"] < VIDEO_ENROLL_MIN_BOX_H:
                skipped["small"] += 1
                job["skipped"] = dict(skipped)
                continue
            if any(t["track_id"] != track_id and _enroll_box_iou(box, {"x1": t["box"][0], "y1": t["box"][1],
                                                                "x2": t["box"][2], "y2": t["box"][3]})
                   >= VIDEO_ENROLL_CROWD_IOU for t in tracks):
                skipped["crowded"] += 1
                job["skipped"] = dict(skipped)
                continue
            face_age = mine.get("face_age")
            front_hint = (face_age is not None and face_age <= VIDEO_ENROLL_FRONT_FACE_AGE
                          and str(mine.get("person_id") or "") == str(person_id))
            # The snapshot frame is the camera's raw frame and is never drawn on,
            # but the reader thread may hand out a new one - keep our own copy.
            samples.append({"frame": snap["raw"].copy(), "box": box, "front_hint": front_hint})
            if front_hint:
                views["front"] += 1
            job["frames"] = len(samples)
            job["views"] = dict(views)
        job["elapsed"] = VIDEO_ENROLL_SECONDS
        if auto and len(samples) < AUTO_WALK_MIN_SAMPLES:
            raise RuntimeError(f"only {len(samples)} clean samples in {VIDEO_ENROLL_SECONDS}s (need "
                               f"{AUTO_WALK_MIN_SAMPLES}) - the saved outfit is left as it is")
        if not samples:
            raise RuntimeError("lost the tracked person for the whole 20s - stay inside the camera view "
                               "and away from other people while walking")

        # ---- 3. build the profiles + dataset ------------------------------------
        job["state"] = "analyzing"
        res = _video_enroll_analyze(samples, camera_id)
        samples.clear()  # release memory before the DB work
        job["views"] = res["views"]
        saved = _video_enroll_save(person_id, res, keep_existing=auto)
        dataset_counts = {}
        if saved:
            try:
                dataset_counts = _save_walk_dataset(person_id, res["dataset"], {
                    "person_id": person_id, "camera_id": camera_id,
                    "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "walk_seconds": VIDEO_ENROLL_SECONDS, "skipped": skipped})
            except Exception as exc:
                print(f"[WalkEnroll] Could not write dataset for {person_id}: {exc}")
        labels = {"appearance": "Appearance", "shape": "Shape", "pose": "Pose"}
        parts, branches = [], {}
        v = res["views"]
        parts.append(f"Walk: {v['front']} front / {v['back']} back / {v['side']} side samples")
        for key in ("appearance", "shape", "pose"):
            b = res[key]
            if b["ok"]:
                extra = f" ({b['samples']} frames)"
                if key == "appearance":
                    views_txt = (f"front {b['n_primary']} + back {b['n_alt']}" if b.get("alt") is not None
                                 else f"{b['samples']} frames, ONE view only - turn and walk back towards "
                                      "the camera next time to add the back view")
                    bd = b.get("bands")
                    band_txt = (f"; near {bd['near'][2]} / far {bd['far'][2]} samples" if bd
                                else "; no near/far split - walk further away and back next time")
                    extra = f" ({views_txt}{band_txt}; top {b['upper'] or '?'}, bottom {b['lower'] or '?'})"
                parts.append(f"{labels[key]} ✓{extra}")
                branches[key] = {"ok": True, "samples": b["samples"]}
            else:
                parts.append(f"{labels[key]}: skipped — {b['reason']}")
                branches[key] = {"ok": False, "reason": b["reason"]}
        if dataset_counts:
            parts.append("Dataset: " + ", ".join(f"{n} {k}" for k, n in sorted(dataset_counts.items())) + " images")
        job["branches"] = branches
        job["summary"] = ", ".join(parts)
        if saved:
            job["state"] = "done"
        else:
            job["state"] = "error"
            job["message"] = "Nothing saved - every branch was skipped."
        if auto and "appearance" in saved:
            a_ = res["appearance"]
            label_ = ("Outfit Walk Saved (front + back" if a_.get("alt") is not None else "Outfit Walk Saved (front only")
            label_ += ", near + far)" if a_.get("bands") else ")"
            _log_profile_saved_event(camera_id, camera_name, person_id, person_name or person_id,
                                     label=label_, match_source="profile_saved")
        try:  # logging must never turn a successful save into "Failed"
            print(f"[WalkEnroll] {'AUTO ' if auto else ''}{person_id} camera {camera_id}: {job['summary']}")
        except Exception:
            pass
    except Exception as exc:
        print(f"[WalkEnroll] Failed for {person_id}: {exc}")
        job["state"] = "error"
        job["message"] = str(exc)
    finally:
        samples.clear()
        job["finished_at"] = time.time()


# ---- Automatic outfit walk (Settings -> Tracking -> "Record New Outfit Automatically") ----
# A face-confirmed, full-body sample of a registered person who is in a NEW outfit - or whose
# current outfit was saved from one sample only (no back view / no near-far views) - starts
# the same 20 s walk recording as "Record & Save Profile": the face-locked body track is
# followed and the outfit is saved from front + back and near + far, so the person is still
# matched with their back turned or far away (going in and out through the door).
AUTO_WALK_MIN_SAMPLES = 12        # clean samples (of ~80 in 20 s) needed to save anything
AUTO_WALK_RETRY_SECONDS = 300     # the same person: at most one automatic walk per 5 minutes...
AUTO_WALK_NEW_OUTFIT_RETRY = 60   # ...or per minute when the outfit just changed
AUTO_WALK_MAX_TRIES = 4           # per outfit when views are still missing; a new outfit resets it
_AUTO_WALK_STATE = {}             # person_id -> {"t": monotonic of last start, "tries": n}
_AUTO_WALK_LOCK = _threading.Lock()


def _outfit_missing_views(db, person_id):
    """Views the person's CURRENT saved outfit lacks (["back view", "near/far views"]),
    or None when nothing is saved yet."""
    row = db.execute("SELECT appearance_embedding, appearance_embedding_alt FROM authorized_appearance "
                     "WHERE person_id=?", (person_id,)).fetchone()
    if row is None or not row[0]:
        return None
    missing = []
    if row[1] is None:
        missing.append("back view")
    if db.execute("SELECT 1 FROM authorized_band_profiles WHERE person_id=?", (person_id,)).fetchone() is None:
        missing.append("near/far views")
    return missing


def maybe_start_auto_walk(camera_id, person_id, person_name, saved_result, db):
    """Called on a CLEAN face-confirmed sample (full body, not crowded, in the detection area).
    Starts a background 20 s walk recording when the outfit is new or incomplete. Returns True
    when one was started. Never raises."""
    try:
        person_id = str(person_id or "").strip()
        if not person_id or effective_setting(db, camera_id, "auto_walk_capture", "1") != "1":
            return False
        new_outfit = saved_result in ("first", "new_outfit", "switched")
        now = time.monotonic()
        with _AUTO_WALK_LOCK:
            st = _AUTO_WALK_STATE.get(person_id)
            if st is not None:
                if new_outfit:
                    st["tries"] = 0
                wait = AUTO_WALK_NEW_OUTFIT_RETRY if new_outfit else AUTO_WALK_RETRY_SECONDS
                if now - st["t"] < wait or st["tries"] >= AUTO_WALK_MAX_TRIES:
                    return False
        missing = _outfit_missing_views(db, person_id)
        if not new_outfit and not missing:
            return False   # this outfit already has its back and near/far views
        with CAMERA_WORKERS_LOCK:
            worker = CAMERA_WORKERS.get(int(camera_id))
        if worker is None or worker.stop_event.is_set() or _fresh_track_snapshot(worker) is None:
            return False   # no live body tracks on this camera (body tracker off)
        row = db.execute("SELECT id FROM people WHERE person_id=?", (person_id,)).fetchone()
        if row is None:
            return False
        pk = int(row[0])
        with _VIDEO_ENROLL_LOCK:
            if any(j["state"] in _VIDEO_ENROLL_ACTIVE for j in _VIDEO_ENROLL_JOBS.values()):
                return False   # one recording at a time (manual or automatic)
            job = {"state": "waiting_face", "elapsed": 0, "duration": VIDEO_ENROLL_SECONDS, "frames": 0,
                   "summary": "", "branches": {}, "message": "", "camera_id": int(camera_id),
                   "wait_left": VIDEO_ENROLL_FACE_WAIT, "track_id": None,
                   "views": {"front": 0, "back": 0, "side": 0}, "skipped": {},
                   "started_at": time.time(), "auto": True}
            _VIDEO_ENROLL_JOBS[pk] = job
        with _AUTO_WALK_LOCK:
            st = _AUTO_WALK_STATE.setdefault(person_id, {"t": 0.0, "tries": 0})
            st["t"], st["tries"] = now, st["tries"] + 1
        why = "new outfit" if new_outfit else "outfit has no " + " / ".join(missing)
        print(f"[WalkEnroll] AUTO {person_id} camera {camera_id}: recording 20 s walk ({why})")
        _threading.Thread(target=_video_enroll_run,
                          args=(job, worker, person_id, int(camera_id)),
                          kwargs={"auto": True, "person_name": person_name or "", "camera_name": worker.name},
                          name=f"AutoWalk-{pk}", daemon=True).start()
        return True
    except Exception as exc:
        print(f"[WalkEnroll] Automatic walk not started for {person_id}: {exc}")
        return False


# ---- Capture Front View / Capture Back View (buttons next to Record & Save Profile) ----
# Taken in the DETECTION AREA (this camera's ROI) only - samples outside it are skipped.
# Each button saves ONE view of the person's current outfit, separately:
#   1) the person shows their face in the detection area -> locked on their body track;
#   2) for up to VIEW_CAPTURE_SECONDS that track is followed and only samples of the
#      asked view are kept: FRONT = face visible on the body right now; BACK = pose model
#      sees the shoulders from behind and no face. Crowded / too small / lost = skipped.
# Front becomes the current outfit's main vector (+ colours); back becomes its back
# vector. Both also update the walk-through NEAR band and get a crop folder in the dataset.
VIEW_CAPTURE_SECONDS = 20   # turning round + standing still takes time; stops early at VIEW_CAPTURE_TARGET
VIEW_CAPTURE_TARGET = 8      # stop early once this many good samples are in
VIEW_CAPTURE_MIN = 3         # fewer = not saved
# A BACK sample only counts after the pose model said "back" this many samples in a row
# while the person stood still: walking towards the camera looking down at a phone (no
# face, shoulders misread) flickers between readings and moves - live test case.
VIEW_CAPTURE_BACK_RUN = 3
VIEW_CAPTURE_STILL = 0.25    # box centre moved less than this x box width between samples
# A real 180-degree turn passes through SIDE-ON, where the shoulders look narrow (or one is
# hidden). Looking down at a phone while facing the camera never does - the shoulders stay
# wide - so back samples only count once a turn like that was seen after the face.
VIEW_CAPTURE_TURN_RATIO = 0.60   # shoulder width below this x the facing-camera width = turning
VIEW_CAPTURE_SIDE_ABS = 0.13     # ...or below this x body height when no facing width was measured


def _detection_area_points(camera_id):
    """This camera's drawn ROI (= the detection area) as [{x,y}] in 0..1, or []."""
    try:
        with sqlite3.connect(DB_PATH, timeout=2) as db:
            row = db.execute("SELECT points_json FROM camera_rois WHERE camera_id=?", (camera_id,)).fetchone()
        pts = json.loads(row[0] or "[]") if row else []
        return pts if len(pts) >= 3 else []
    except (sqlite3.Error, ValueError, TypeError):
        return []


def _in_detection_area(points, box, frame):
    """True when the body's feet or centre is inside the ROI polygon (points in 0..1)."""
    import numpy as np
    h, w = frame.shape[:2]
    poly = np.array([[int(float(p_["x"]) * w), int(float(p_["y"]) * h)] for p_ in points], dtype=np.int32)
    cx = (box["x1"] + box["x2"]) / 2.0
    return any(cv2.pointPolygonTest(poly, (int(cx), int(y_)), False) >= 0
               for y_ in (box["y2"] - 2, (box["y1"] + box["y2"]) / 2.0))


def _view_capture_run(job, worker, person_id, camera_id, view, person_name="", camera_name=""):
    import numpy as np
    global _authorized_appearance_gallery
    try:
        area = _detection_area_points(camera_id)
        if not area:
            raise RuntimeError("no detection area (ROI) drawn for this camera - draw and save the ROI first")
        track_id = _wait_face_lock(job, worker, person_id)
        job.update(state="recording", track_id=track_id, wait_left=0, elapsed=0)
        print(f"[ViewCapture] {person_id} {view}: face locked on body track #{track_id}")
        start = time.monotonic()
        last_snap_t, next_grab = None, start
        crops, embs, colours, snap_jpg = [], [], [], None
        back_run, prev_c = 0, None
        front_widths, turned = [], False
        skipped = {"crowded": 0, "lost": 0, "small": 0, "other_view": 0, "outside_area": 0}
        while time.monotonic() - start < VIEW_CAPTURE_SECONDS and len(embs) < VIEW_CAPTURE_TARGET:
            now = time.monotonic()
            job["elapsed"] = int(now - start)
            if worker.stop_event.is_set():
                raise RuntimeError("camera worker stopped")
            if job.get("cancel"):
                raise RuntimeError("cancelled")
            if now < next_grab:
                time.sleep(0.03)
                continue
            next_grab = now + 1.0 / VIDEO_ENROLL_FPS
            snap = _fresh_track_snapshot(worker)
            if snap is None or snap.get("t") == last_snap_t or snap.get("raw") is None:
                continue
            last_snap_t = snap.get("t")
            tracks = snap.get("tracks", [])
            mine = next((t for t in tracks if t["track_id"] == track_id), None)
            if mine is None:
                relock = _face_locked_track(snap, person_id)   # only ever by face, never by position
                if relock is not None:
                    track_id = job["track_id"] = relock
                    mine = next((t for t in tracks if t["track_id"] == track_id), None)
            if mine is None or (mine.get("predicted") and mine.get("since_update", 0) > 0.3):
                skipped["lost"] += 1
                continue
            box = {"x1": mine["box"][0], "y1": mine["box"][1], "x2": mine["box"][2], "y2": mine["box"][3]}
            if box["y2"] - box["y1"] < VIDEO_ENROLL_MIN_BOX_H:
                skipped["small"] += 1
                continue
            if any(t["track_id"] != track_id and _enroll_box_iou(box, {"x1": t["box"][0], "y1": t["box"][1],
                                                                "x2": t["box"][2], "y2": t["box"][3]})
                   >= VIDEO_ENROLL_CROWD_IOU for t in tracks):
                skipped["crowded"] += 1
                continue
            if not _in_detection_area(area, box, snap["raw"]):
                skipped["outside_area"] += 1   # front / back are taken in the detection area only
                job["skipped"] = dict(skipped)
                back_run, prev_c = 0, None
                continue
            frame = snap["raw"].copy()
            face_age = mine.get("face_age")
            face_now = (face_age is not None and face_age <= VIDEO_ENROLL_FRONT_FACE_AGE
                        and str(mine.get("person_id") or "") == str(person_id))
            cx_, cy_ = (box["x1"] + box["x2"]) / 2.0, (box["y1"] + box["y2"]) / 2.0
            still = prev_c is not None and (abs(cx_ - prev_c[0]) + abs(cy_ - prev_c[1])
                                            < VIEW_CAPTURE_STILL * max(1.0, box["x2"] - box["x1"]))
            prev_c = (cx_, cy_)
            if view == "front":
                ok = face_now
            else:
                behind, sw = _pose_shoulders(frame, box)
                if face_now:
                    if sw is not None:
                        front_widths.append(sw)    # how wide the shoulders look facing the camera
                    turned, back_run = False, 0   # facing the camera again: a new turn is needed
                else:
                    ref = sorted(front_widths)[len(front_widths) // 2] if front_widths else None
                    if sw is None or (ref is not None and sw < VIEW_CAPTURE_TURN_RATIO * ref)                             or (ref is None and sw < VIEW_CAPTURE_SIDE_ABS):
                        turned = True              # side-on: they are turning round
                    back_run = back_run + 1 if (turned and still and behind is True) else 0
                job["turned"] = turned
                ok = back_run >= VIEW_CAPTURE_BACK_RUN
            if not ok:
                skipped["other_view"] += 1
                job["skipped"] = dict(skipped)
                continue
            emb = _body_clothes_emb(frame, box)
            if emb is None:
                continue
            embs.append(np.asarray(emb, dtype=np.float32))
            if sample_clothes_person is not None:
                try:
                    colours.append(sample_clothes_person(frame, box))
                except Exception:
                    pass
            if snap_jpg is None and view == "front":
                snap_jpg = _person_snapshot_jpeg(frame, box)
            x1, y1, x2, y2 = (int(max(0, v)) for v in (box["x1"], box["y1"], box["x2"], box["y2"]))
            okj, jpg = cv2.imencode(".jpg", frame[y1:y2, x1:x2], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if okj:
                crops.append(jpg.tobytes())
            job["frames"] = len(embs)
            job["views"] = {view: len(embs)}
            job["skipped"] = dict(skipped)
        job["elapsed"] = VIEW_CAPTURE_SECONDS
        if len(embs) < VIEW_CAPTURE_MIN:
            hint = ("look at the camera" if view == "front" else
                    "turn SLOWLY all the way round (not just head down) and stand still with your back to the camera, "
                    "both shoulders in view")
            if skipped["outside_area"]:
                hint = "stay INSIDE the detection area (ROI) and " + hint
            raise RuntimeError(f"only {len(embs)} {view} samples (need {VIEW_CAPTURE_MIN}) - {hint}, "
                               "away from other people")

        job["state"] = "analyzing"
        vec = _norm_vec(np.mean(np.stack(embs), axis=0))
        up = low = ""
        if vote_colors is not None and colours:
            up, _ = vote_colors(colours, "upper")
            low, _ = vote_colors(colours, "lower")
        db = sqlite3.connect(DB_PATH, timeout=5)
        try:
            cur = db.execute("SELECT appearance_embedding FROM authorized_appearance WHERE person_id=?",
                             (person_id,)).fetchone()
            cur_vec = _norm_vec(np.frombuffer(cur[0], dtype=np.float32)) if cur is not None and cur[0] else None
            note = ""
            if view == "front":
                same_outfit = cur_vec is not None and cross_cam_reid.cosine(cur_vec, vec) >= AUTHORIZED_PROFILE_SAME_OUTFIT_THRESHOLD
                alt = None
                if cur_vec is not None and not same_outfit:
                    _archive_current_outfit(db, person_id)   # other clothes: keep the old outfit as a saved one
                    note = " (new outfit - previous one kept; capture the back view again)"
                elif same_outfit:
                    row = db.execute("SELECT appearance_embedding_alt FROM authorized_appearance WHERE person_id=?",
                                     (person_id,)).fetchone()
                    alt = row[0] if row and row[0] else None
                _write_current_outfit(db, person_id, vec.astype(np.float32).tobytes(), alt, up, low,
                                      snap_jpg, samples=len(embs),
                                      upper_hexes=_hex_list(colours, "upper"), lower_hexes=_hex_list(colours, "lower"))
            else:
                if cur_vec is None:
                    raise RuntimeError("no front view saved yet - press Capture Front View first")
                if cross_cam_reid.cosine(cur_vec, vec) < BACK_VIEW_MIN_SIM:
                    raise RuntimeError("back samples do not look like the saved front view - capture the front again")
                db.execute("UPDATE authorized_appearance SET appearance_embedding_alt=?, back_upper=?, back_lower=?, "
                           "updated_at=CURRENT_TIMESTAMP WHERE person_id=?",
                           (vec.astype(np.float32).tobytes(), up or None, low or None, person_id))
            col = "near_front" if view == "front" else "near_back"
            if db.execute("SELECT 1 FROM authorized_band_profiles WHERE person_id=?", (person_id,)).fetchone():
                db.execute(f"UPDATE authorized_band_profiles SET {col}=? WHERE person_id=?",
                           (vec.astype(np.float32).tobytes(), person_id))
            _log_profile_saved_event(camera_id, camera_name, person_id, person_name, db=db,
                                     label="Front View Saved" if view == "front" else "Back View Saved")
            db.commit()
        finally:
            db.close()
        with AUTHORIZED_APPEARANCE_LOCK:
            _authorized_appearance_gallery = None
        # crops -> dataset/<pid>/<view>_capture/ (replaced each time)
        try:
            folder = _walk_dataset_path(person_id) / f"{view}_capture"
            if folder.exists():
                for f_ in folder.glob("*.jpg"):
                    f_.unlink()
            folder.mkdir(parents=True, exist_ok=True)
            for n_, jpg in enumerate(crops, 1):
                (folder / f"{view}_{n_:03d}.jpg").write_bytes(jpg)
        except Exception as exc:
            print(f"[ViewCapture] could not write crops for {person_id}: {exc}")
        colour_txt = f"; top {up or '?'}, bottom {low or '?'}"
        job.update(state="done", summary=f"{view.capitalize()} view saved from {len(embs)} samples{colour_txt}{note}.")
        print(f"[ViewCapture] {person_id}: {job['summary']}")
    except Exception as exc:
        job.update(state="error", message=str(exc))
        print(f"[ViewCapture] {person_id} {view} failed: {exc}")


@app.route("/admin/people/<int:person_pk>/view-capture/start", methods=["POST"])
@admin_required
def view_capture_start(person_pk):
    payload = request.get_json(silent=True) or request.form
    view = str(payload.get("view") or "").strip().lower()
    if view not in ("front", "back"):
        return jsonify(ok=False, message="view must be front or back."), 400
    try:
        camera_id = int(payload.get("camera_id"))
    except (TypeError, ValueError):
        return jsonify(ok=False, message="Camera select karanna."), 400
    person = get_db().execute("SELECT person_id, name FROM people WHERE id=?", (person_pk,)).fetchone()
    if not person or not person["person_id"]:
        return jsonify(ok=False, message="Person not found."), 404
    worker = ensure_camera_worker(camera_id)
    if worker is None:
        return jsonify(ok=False, message="Camera eka enabled na / RTSP URL na."), 400
    if worker.latest_raw_frame()[1] is None:
        return jsonify(ok=False, message="Camera eken thama frames enne na - connect wenakan inna."), 400
    with _VIDEO_ENROLL_LOCK:
        if any(j["state"] in _VIDEO_ENROLL_ACTIVE for j in _VIDEO_ENROLL_JOBS.values()):
            return jsonify(ok=False, message="Thawa capture ekak run wenawa - eka iwara wenakan inna."), 409
        job = {"state": "waiting_face", "elapsed": 0, "duration": VIEW_CAPTURE_SECONDS, "frames": 0,
               "summary": "", "branches": {}, "message": "", "camera_id": camera_id, "mode": view,
               "wait_left": VIDEO_ENROLL_FACE_WAIT, "track_id": None, "views": {}, "skipped": {},
               "started_at": time.time()}
        _VIDEO_ENROLL_JOBS[person_pk] = job
    _threading.Thread(target=_view_capture_run, args=(job, worker, person["person_id"], camera_id, view,
                                                      person["name"], worker.name),
                      name=f"ViewCapture-{person_pk}", daemon=True).start()
    return jsonify(ok=True, name=person["name"], **_video_enroll_public(job))


@app.route("/admin/people/<int:person_pk>/video-enroll/start", methods=["POST"])
@admin_required
def video_enroll_start(person_pk):
    """Start a walk-through enrollment from a live camera (see block comment above)."""
    payload = request.get_json(silent=True) or request.form
    try:
        camera_id = int(payload.get("camera_id"))
    except (TypeError, ValueError):
        return jsonify(ok=False, message="Camera select karanna."), 400
    person = get_db().execute("SELECT person_id, name FROM people WHERE id=?", (person_pk,)).fetchone()
    if not person or not person["person_id"]:
        return jsonify(ok=False, message="Person not found."), 404
    worker = ensure_camera_worker(camera_id)
    if worker is None:
        return jsonify(ok=False, message="Camera eka enabled na / RTSP URL na."), 400
    if worker.latest_raw_frame()[1] is None:
        return jsonify(ok=False, message="Camera eken thama frames enne na - connect wenakan inna."), 400
    with _VIDEO_ENROLL_LOCK:
        # One enrollment at a time: ~60 full-res frames in memory, plus CPU/GPU
        # inference that shares the camera workers' models.
        if any(j["state"] in _VIDEO_ENROLL_ACTIVE for j in _VIDEO_ENROLL_JOBS.values()):
            return jsonify(ok=False, message="Thawa enrollment ekak run wenawa - eka iwara wenakan inna."), 409
        job = {"state": "waiting_face", "elapsed": 0, "duration": VIDEO_ENROLL_SECONDS, "frames": 0,
               "summary": "", "branches": {}, "message": "", "camera_id": camera_id,
               "wait_left": VIDEO_ENROLL_FACE_WAIT, "track_id": None,
               "views": {"front": 0, "back": 0, "side": 0}, "skipped": {},
               "started_at": time.time()}
        _VIDEO_ENROLL_JOBS[person_pk] = job
    _threading.Thread(target=_video_enroll_run, args=(job, worker, person["person_id"], camera_id),
                      name=f"WalkEnroll-{person_pk}", daemon=True).start()
    return jsonify(ok=True, name=person["name"], **_video_enroll_public(job))


@app.route("/admin/people/<int:person_pk>/video-enroll/cancel", methods=["POST"])
@admin_required
def video_enroll_cancel(person_pk):
    job = _VIDEO_ENROLL_JOBS.get(person_pk)
    if job is None or job.get("state") not in ("waiting_face", "recording"):
        return jsonify(ok=False, message="Nothing to cancel."), 404
    job["cancel"] = True
    return jsonify(ok=True)


@app.route("/admin/people/<int:person_pk>/video-enroll/status")
@admin_required
def video_enroll_status(person_pk):
    job = _VIDEO_ENROLL_JOBS.get(person_pk)
    if job is None:
        return jsonify(ok=False, state="none", message="No enrollment started for this person."), 404
    return jsonify(ok=True, **_video_enroll_public(job))

def _appearance_embedding_from_event_image(image_rel_path):
    """One OSNet embedding (+ upper/lower colour) from an already-saved Events-log
    image, for the admin "Save to Re-ID" action below. Same framing preference as
    _appearance_embedding_from_upload(): the YOLO full-person box in the image
    when one can be found there, else the whole image (record_recognition_event
    widens the saved crop to include the matching person box when one lined up
    that cycle - see its image-saving block - so most saved images already show
    the body, not just the face).

    Returns (embedding_or_None, upper_color_or_None, lower_color_or_None).
    """
    if cv2 is None or cross_cam_reid is None or not image_rel_path:
        return None, None, None
    image_path = os.path.join(app.static_folder or "static", str(image_rel_path).lstrip("/\\"))
    if not os.path.isfile(image_path):
        return None, None, None
    frame = cv2.imread(image_path)
    if frame is None:
        return None, None, None
    box = None
    if detect_people is not None and person_model_path is not None and person_model_path():
        try:
            people = detect_people(frame)
            if people:
                box = max(people, key=lambda p: (p["x2"] - p["x1"]) * (p["y2"] - p["y1"]))
        except Exception:
            box = None
    if box is None:
        h, w = frame.shape[:2]
        box = {"x1": 0, "y1": 0, "x2": w, "y2": h}
    embedding = cross_cam_reid.extract_embedding_from_box(frame, box)
    upper_color = lower_color = None
    if sample_clothes_person is not None:
        try:
            sample = sample_clothes_person(frame, box)
            upper_color = (sample.get("upper") or {}).get("name")
            lower_color = (sample.get("lower") or {}).get("name")
        except Exception:
            pass
    return embedding, upper_color, lower_color


@app.route("/admin/events/<int:event_id>/save-to-reid", methods=["POST"])
@admin_required
def save_event_to_reid(event_id):
    """Manually set (REPLACE, not blend) a registered person's long-term clothing/
    body profile from one already-logged Events-log image, picked by an admin -
    an alternative to _appearance_embedding_from_upload()'s separate reference-
    photo upload (set_person_appearance above) when a good live capture already
    exists in the Events log. Same REPLACE semantics as that manual route: this
    is a deliberate admin action, so it never blends with whatever auto-learned
    profile was there before.

    Restricted (here AND in the /api/events/page 'can_save_to_reid' flag the
    Events page button goes by) to a genuine face-confirmed, registered
    (Authorized/Blocked) event - the same rule record_recognition_event already
    applies to the automatic profile, so a manual save can never be seeded from
    a body-only (body_reid) match either.
    """
    event = get_db().execute(
        "SELECT person_id, person_name, status, match_source, image_filename FROM events WHERE id=?",
        (event_id,)).fetchone()
    if not event:
        return jsonify(ok=False, message="Event eka hoyanna bari una."), 404
    person_id = str(event["person_id"] or "").strip()
    person_name = str(event["person_name"] or "").strip()
    status = str(event["status"] or "").strip().lower()
    match_source = str(event["match_source"] or "face").strip().lower()
    if (not person_id or person_name.lower() in ("", "unknown", "none", "null")
            or status not in ("authorized", "blocked", "denied", "unauthorized") or match_source != "face"):
        return jsonify(ok=False, message="Me event eka face ekn confirm una registered (Authorized/Blocked) "
                                          "kenekta witharai Re-ID walata save karanna puluwan."), 400
    if cross_cam_reid is None or not cross_cam_reid.osnet_available():
        return jsonify(ok=False, message="OSNet model eka load wela na (models/osnet_x0_25.onnx) - "
                                          "clothing/body profile eka save karanna bari."), 400
    if not event["image_filename"]:
        return jsonify(ok=False, message="Me event ekata image ekak na."), 400
    embedding, upper_color, lower_color = _appearance_embedding_from_event_image(event["image_filename"])
    if embedding is None:
        return jsonify(ok=False, message="Me event image eken clothing/body signature ekak extract "
                                          "karanna bari una - wena event ekak try karanna."), 400
    import numpy as np
    vec = np.asarray(embedding, dtype=np.float32)
    db = get_db()
    db.execute(
        """INSERT INTO authorized_appearance(person_id, appearance_embedding, samples, updated_at, upper_color, lower_color)
           VALUES(?,?,?,CURRENT_TIMESTAMP,?,?)
           ON CONFLICT(person_id) DO UPDATE SET
             appearance_embedding=excluded.appearance_embedding,
             samples=excluded.samples, updated_at=CURRENT_TIMESTAMP,
             upper_color=excluded.upper_color, lower_color=excluded.lower_color""",
        (person_id, vec.tobytes(), 1, upper_color or "", lower_color or ""))
    db.commit()
    invalidate_authorized_appearance_gallery()
    return jsonify(ok=True, message=f"{person_name} ge clothing/body profile eka me event eken save una - "
                                     f"mulin thibba profile eka replace una.")


# Camera enrolment (Add / Edit Person "Scan with camera"): each captured frame is
# checked here before it is accepted as one of the 5 face images, so a blurred,
# too-small, face-less or two-face shot is retaken on the spot instead of quietly
# producing a weak gallery entry. Upload mode skips this (unchanged behaviour).
ENROLL_MIN_FACE_PX = 90        # face box width in the captured image
ENROLL_MIN_DET_SCORE = 0.60
ENROLL_MIN_SHARPNESS = 40.0    # variance of Laplacian on the face crop
ENROLL_DUPLICATE_SIM = 0.50    # face already matches a registered person this strongly


@app.route("/admin/people/check-face", methods=["POST"])
@admin_required
def check_enroll_face():
    import numpy as np
    if cv2 is None:
        return jsonify(ok=True, warning="OpenCV not available - shot accepted without checking.")
    upload = request.files.get("image")
    if not upload:
        return jsonify(ok=False, message="No image received."), 400
    data = np.frombuffer(upload.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        return jsonify(ok=False, message="Image could not be read."), 400
    try:
        from face_detection import get_face_app
        face_app = get_face_app()
    except Exception:
        face_app = None
    if face_app is None:
        # Model not available: accept the shot rather than block registration.
        return jsonify(ok=True, warning="Face model not loaded - shot accepted without checking.")
    try:
        faces = face_app.get(image)
    except Exception as exc:
        return jsonify(ok=True, warning=f"Face check failed ({exc}) - shot accepted without checking.")
    faces = [f for f in faces if float(getattr(f, "det_score", 1.0)) >= 0.45]
    if not faces:
        return jsonify(ok=False, message="No face found. Face the camera in good light.")
    if len(faces) > 1:
        return jsonify(ok=False, message="More than one face in view. Only the person being registered should be in frame.")
    face = faces[0]
    x1, y1, x2, y2 = [int(round(float(v))) for v in face.bbox]
    h_img, w_img = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    face_w = x2 - x1
    if face_w < ENROLL_MIN_FACE_PX:
        return jsonify(ok=False, message="Face is too small. Move closer to the camera.")
    if float(getattr(face, "det_score", 1.0)) < ENROLL_MIN_DET_SCORE:
        return jsonify(ok=False, message="Face not clear enough. Improve the lighting and hold still.")
    crop = image[y1:y2, x1:x2]
    sharp = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if crop.size else 0.0
    if sharp < ENROLL_MIN_SHARPNESS:
        return jsonify(ok=False, message="Image is blurred. Hold still and try again.")
    warning = ""
    exclude = (request.form.get("exclude_person_id") or "").strip()
    emb = getattr(face, "normed_embedding", None)
    if emb is not None and recognize_best_match is not None:
        try:
            best = recognize_best_match(emb)
        except Exception:
            best = None
        if best and float(best.get("similarity", 0.0)) >= ENROLL_DUPLICATE_SIM                 and str(best.get("person_id")) != exclude:
            warning = (f"This face looks like already-registered {best.get('name')} "
                       f"({best.get('person_id')}, {float(best['similarity']):.2f}).")
    return jsonify(ok=True, warning=warning, face_px=face_w, sharpness=round(sharp, 1))


@app.route("/admin/people/add", methods=["GET", "POST"])
@admin_required
def add_person():
    if request.method == "POST":
        person_id = request.form.get("person_id", "").strip()
        name = request.form.get("name", "").strip()
        department = request.form.get("department", "").strip()
        notes = request.form.get("notes", "").strip()
        status = request.form.get("status", "Authorized")
        if status not in ("Authorized", "Blocked", "Unknown"):
            status = "Authorized"
        if not person_id or not name:
            flash("Person ID saha Name required.", "error")
            return redirect(url_for("add_person"))

        photos = [f for f in request.files.getlist("photos") if f and f.filename]
        # Backward compatibility for older forms that submit a single 'photo' field.
        if not photos:
            legacy_photo = request.files.get("photo")
            if legacy_photo and legacy_photo.filename:
                photos = [legacy_photo]
        if len(photos) != 5:
            flash("Face recognition accuracy wadi karanna clear face images 5k select karanna.", "error")
            return redirect(url_for("add_person"))
        if any(not allowed_file(photo.filename) for photo in photos):
            flash("Images JPG, JPEG, PNG, WEBP format walin wenna oni.", "error")
            return redirect(url_for("add_person"))

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        person_folder = uuid.uuid4().hex
        target_dir = UPLOAD_DIR / person_folder
        target_dir.mkdir(parents=True, exist_ok=True)
        saved_names = []
        try:
            for index, photo in enumerate(photos, start=1):
                ext = secure_filename(photo.filename).rsplit(".", 1)[1].lower()
                filename = f"{index}.{ext}"
                photo.save(target_dir / filename)
                saved_names.append(f"{person_folder}/{filename}")
            # Keep the first image path in photo_filename for existing dashboard compatibility.
            photo_filename = saved_names[0]
            get_db().execute("INSERT INTO people(person_id,name,department,notes,photo_filename,status) VALUES(?,?,?,?,?,?)",
                (person_id, name, department, notes, photo_filename, status))
            get_db().commit()
            if invalidate_gallery:
                invalidate_gallery()
            invalidate_authorized_appearance_gallery()
        except sqlite3.IntegrityError:
            flash("Me Person ID eka already registered.", "error")
            return redirect(url_for("add_person"))
        except Exception as exc:
            flash(f"Person images save karanna bari una: {exc}", "error")
            return redirect(url_for("add_person"))
        flash("Person added with 5 face images.", "success")
        return redirect(url_for("admin_settings") + "#people")
    return render_template("add_person.html", user=g.user)


@app.route("/admin/people/<int:person_pk>/edit", methods=["GET", "POST"])
@admin_required
def edit_person(person_pk):
    person = get_db().execute("SELECT * FROM people WHERE id=?", (person_pk,)).fetchone()
    if not person:
        flash("Person not found.", "error")
        return redirect(url_for("admin_dashboard"))
    if request.method == "POST":
        person_id = request.form.get("person_id", "").strip()
        name = request.form.get("name", "").strip()
        department = request.form.get("department", "").strip()
        notes = request.form.get("notes", "").strip()
        status = request.form.get("status", "Authorized")
        photo_filename = person["photo_filename"]
        photos = [f for f in request.files.getlist("photos") if f and f.filename]
        if not photos:
            legacy_photo = request.files.get("photo")
            if legacy_photo and legacy_photo.filename:
                photos = [legacy_photo]
        if photos:
            if len(photos) != 5:
                flash("Images replace karanawanam images 5ma select karanna.", "error")
                return redirect(url_for("edit_person", person_pk=person_pk))
            if any(not allowed_file(photo.filename) for photo in photos):
                flash("Images JPG, JPEG, PNG, WEBP format walin wenna oni.", "error")
                return redirect(url_for("edit_person", person_pk=person_pk))
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            person_folder = uuid.uuid4().hex
            target_dir = UPLOAD_DIR / person_folder
            target_dir.mkdir(parents=True, exist_ok=True)
            saved_names = []
            for index, photo in enumerate(photos, start=1):
                ext = secure_filename(photo.filename).rsplit(".", 1)[1].lower()
                filename = f"{index}.{ext}"
                photo.save(target_dir / filename)
                saved_names.append(f"{person_folder}/{filename}")
            photo_filename = saved_names[0]
        if not person_id or not name or status not in ("Authorized", "Blocked", "Unknown"):
            flash("Required fields check karanna.", "error")
            return redirect(url_for("edit_person", person_pk=person_pk))
        try:
            old_person_id = person["person_id"]
            get_db().execute("UPDATE people SET person_id=?,name=?,department=?,notes=?,photo_filename=?,status=? WHERE id=?",
                (person_id, name, department, notes, photo_filename, status, person_pk))
            if old_person_id != person_id:
                # Carry every profile built under the old ID over to the new one
                # instead of silently losing it (Authorized Appearance Re-ID,
                # plus the Hybrid Re-ID shape/pose branches - same reasoning).
                get_db().execute("UPDATE authorized_appearance SET person_id=? WHERE person_id=?",
                                  (person_id, old_person_id))
                get_db().execute("UPDATE authorized_outfits SET person_id=? WHERE person_id=?",
                                  (person_id, old_person_id))
                get_db().execute("UPDATE body_shape_features SET person_id=? WHERE person_id=?",
                                  (person_id, old_person_id))
                get_db().execute("UPDATE pose_features SET person_id=? WHERE person_id=?",
                                  (person_id, old_person_id))
            get_db().commit()
            if invalidate_gallery:
                invalidate_gallery()
            invalidate_authorized_appearance_gallery()
            invalidate_body_shape_gallery()
            invalidate_pose_gallery()
        except sqlite3.IntegrityError:
            flash("Me Person ID eka already registered.", "error")
            return redirect(url_for("edit_person", person_pk=person_pk))
        flash("Person updated." + (" Face image set updated." if photos else ""), "success")
        return redirect(url_for("admin_settings") + "#people")
    appearance_row = get_db().execute(
        "SELECT samples, updated_at FROM authorized_appearance WHERE person_id=?",
        (person["person_id"],)).fetchone()
    shape_row = get_db().execute(
        "SELECT samples, quality, updated_at FROM body_shape_features WHERE person_id=?",
        (person["person_id"],)).fetchone()
    pose_row = get_db().execute(
        "SELECT samples, quality, updated_at FROM pose_features WHERE person_id=?",
        (person["person_id"],)).fetchone()
    return render_template("add_person.html", user=g.user, person=person, appearance=appearance_row,
                            shape_profile=shape_row, pose_profile=pose_row)


@app.route("/admin/people/<int:person_pk>/delete", methods=["POST"])
@admin_required
def delete_person(person_pk):
    row = get_db().execute("SELECT person_id FROM people WHERE id=?", (person_pk,)).fetchone()
    get_db().execute("DELETE FROM people WHERE id=?", (person_pk,))
    if row and row["person_id"]:
        get_db().execute("DELETE FROM authorized_appearance WHERE person_id=?", (row["person_id"],))
        get_db().execute("DELETE FROM authorized_outfits WHERE person_id=?", (row["person_id"],))
    get_db().commit()
    if invalidate_gallery:
        invalidate_gallery()
    invalidate_authorized_appearance_gallery()
    flash("Person deleted.", "success")
    return redirect(url_for("admin_settings") + "#people")


@app.route("/admin/events/toggle", methods=["POST"])
@admin_required
def toggle_event_logging():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid event logging state."), 400
    save_settings({"event_logging": "1" if enabled else "0"})
    return jsonify(ok=True, enabled=enabled,
                   message="Event logging enabled." if enabled else "Event logging disabled.")


@app.route("/admin/events/video-toggle", methods=["POST"])
@admin_required
def toggle_event_video_logging():
    payload = request.get_json(silent=True) or {}
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        return jsonify(ok=False, message="Invalid video saving state."), 400
    save_settings({"video_logging": "1" if enabled else "0"})
    return jsonify(ok=True, enabled=enabled,
                   message="Event video saving enabled." if enabled else "Event video saving disabled.")


def _clear_all_event_data():
    """Remove every event row and its saved event-face image files."""
    db = get_db()
    db.execute("DELETE FROM events")
    db.execute("DELETE FROM person_appearance")
    # Keep SQLite's autoincrement counter monotonic so live-dashboard polling cursors
    # continue to work correctly after clearing the table.
    db.commit()
    event_dir = os.path.join(app.static_folder or "static", "uploads", "events")
    removed_images = 0
    if os.path.isdir(event_dir):
        for filename in os.listdir(event_dir):
            path = os.path.join(event_dir, filename)
            try:
                if os.path.isfile(path):
                    os.remove(path)
                    removed_images += 1
            except OSError as exc:
                print("[EventLog] Could not remove image {}: {}".format(path, exc))
    return removed_images


@app.route("/admin/events/clear", methods=["POST"])
@admin_required
def clear_event_logs():
    removed_images = _clear_all_event_data()
    return jsonify(ok=True, message="All event logs and saved event images cleared.", removed_images=removed_images)


@app.route("/events")
@login_required
def events():
    rows = [dict(row) for row in get_db().execute("""
        SELECT e.*,
               COALESCE(NULLIF(e.person_id, ''), p.person_id, '') AS person_id,
               CASE WHEN e.person_name IS NULL OR e.person_name='' OR lower(e.person_name)='unknown'
                    THEN COALESCE(p.name, '-') ELSE e.person_name END AS person_name,
               COALESCE(NULLIF(e.image_filename, ''), '') AS image_filename,
               COALESCE(p.photo_filename, '') AS photo_filename
        FROM events e
        LEFT JOIN people p ON p.person_id = e.person_id
        ORDER BY e.id DESC LIMIT 200
    """).fetchall()]
    cameras = get_db().execute("SELECT DISTINCT camera_name FROM events WHERE COALESCE(camera_name,'')<>'' ORDER BY camera_name").fetchall()
    return render_template("events.html", events=rows, user=g.user, settings=get_settings(),
                           camera_names=[c[0] for c in cameras])


@app.route("/admin/events/<int:event_id>/delete", methods=["POST"])
@admin_required
def delete_event(event_id):
    db = get_db()
    db.execute("DELETE FROM events WHERE id=?", (event_id,))
    db.execute("DELETE FROM person_appearance WHERE event_id=?", (event_id,))
    db.commit()
    flash("Event log deleted.", "success")
    return redirect(url_for("events"))


@app.route("/event-videos")
@login_required
def event_videos():
    """Separate searchable page for saved Blocked/Unknown event clips."""
    rows = get_db().execute("""
        SELECT id, event_time, status, person_name, camera_name, video_filename
        FROM events
        WHERE COALESCE(video_filename, '') <> ''
          AND (lower(status) IN ('blocked','unknown','unauthorized','denied')
               OR lower(person_name) IN ('unknown',''))
        ORDER BY id DESC LIMIT 500
    """).fetchall()
    return render_template("event_videos.html", videos=rows, user=g.user, settings=get_settings())


@app.route("/event-videos/<int:event_id>")
@login_required
def play_event_video(event_id):
    """Open a single saved event clip on its own playback page."""
    video = get_db().execute("""
        SELECT id, event_time, status, person_name, camera_name, video_filename
        FROM events
        WHERE id=? AND COALESCE(video_filename, '') <> ''
    """, (event_id,)).fetchone()
    if not video:
        abort(404)
    # Stored paths are relative to Flask's static directory.
    filename = str(video["video_filename"] or "").replace("\\", "/").lstrip("/")
    if not filename or ".." in filename.split("/"):
        abort(404)
    return render_template("event_video_player.html", video=video,
                           video_url=url_for("static", filename=filename),
                           user=g.user, settings=get_settings())


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    db = get_db()
    if request.method == "POST":
        db.execute("UPDATE users SET full_name=?,email=?,department=? WHERE id=?",
            (request.form.get("full_name", "").strip(), request.form.get("email", "").strip(),
             request.form.get("department", "").strip(), g.user["id"]))
        message = "Profile updated."
        old_photo = (g.user["photo_filename"] if "photo_filename" in g.user.keys() else "") or ""
        photo = request.files.get("photo")
        if photo and photo.filename:
            saved = _save_profile_photo(photo, g.user["id"])
            if saved is None:
                db.rollback()
                flash("Profile photo must be a JPG, PNG or WEBP image (max 8 MB).", "error")
                return redirect(url_for("profile"))
            db.execute("UPDATE users SET photo_filename=? WHERE id=?", (saved, g.user["id"]))
            _remove_profile_photo(old_photo)
            message = "Profile and photo updated."
        elif request.form.get("remove_photo") == "1" and old_photo:
            db.execute("UPDATE users SET photo_filename='' WHERE id=?", (g.user["id"],))
            _remove_profile_photo(old_photo)
            message = "Profile updated. Photo removed."
        db.commit()
        flash(message, "success")
        return redirect(url_for("profile"))
    user = db.execute("SELECT * FROM users WHERE id=?", (g.user["id"],)).fetchone()
    return render_template("profile.html", user=user)


PROFILE_DIR = BASE_DIR / "static" / "uploads" / "profiles"


def _save_profile_photo(file_storage, user_id):
    """Decode, centre-crop to a square and save a 256x256 JPEG. Returns a static-relative path or None."""
    if cv2 is None or not allowed_file(file_storage.filename):
        return None
    import numpy as np
    data = np.frombuffer(file_storage.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        return None
    h, w = image.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    image = cv2.resize(image[top:top + side, left:left + side], (256, 256), interpolation=cv2.INTER_AREA)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    name = f"user_{int(user_id)}_{uuid.uuid4().hex[:10]}.jpg"
    if not cv2.imwrite(str(PROFILE_DIR / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        return None
    return "uploads/profiles/" + name


def _remove_profile_photo(relative_path):
    if relative_path and relative_path.startswith("uploads/profiles/"):
        try:
            (BASE_DIR / "static" / relative_path).unlink(missing_ok=True)
        except OSError:
            pass


@app.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    return redirect(url_for("home"))



@app.route("/admin/events/clear-all", methods=["POST"])
@login_required
def admin_clear_all_events():
    if not g.user or acting_role() != "admin":
        abort(403)
    removed_images = _clear_all_event_data()
    return jsonify(ok=True, message="All event logs and saved event images cleared.", removed_images=removed_images)


@app.route("/api/events/page")
@login_required
def api_events_page():
    """Paginated event logs for the Events page; admin-only clear-all."""
    try:
        page = max(1, int(request.args.get("page", "1")))
        per_page = int(request.args.get("per_page", "30"))
        if per_page not in (10, 30, 50, 100):
            per_page = 30
    except (TypeError, ValueError):
        page, per_page = 1, 30

    # Filters: q (search), status, camera, from/to (YYYY-MM-DD)
    where, params = [], []
    q = (request.args.get("q") or "").strip()
    if q:
        like = f"%{q}%"
        where.append("(e.person_name LIKE ? OR e.person_id LIKE ? OR e.camera_name LIKE ? OR e.status LIKE ? OR e.event_time LIKE ?"
                     " OR a.upper_color LIKE ? OR a.lower_color LIKE ? OR a.description LIKE ?)")
        params += [like] * 8
    gender = (request.args.get("gender") or "").strip().lower()
    if gender in ("male", "female"):
        where.append("lower(a.gender)=?")
        params.append(gender)
    status = (request.args.get("status") or "").strip().lower()
    if status == "authorized":
        where.append("lower(e.status)='authorized'")
    elif status == "blocked":
        where.append("lower(e.status) IN ('blocked','denied','unauthorized')")
    elif status == "unknown":
        where.append("(lower(e.status) IN ('unknown','not found','') OR e.status IS NULL)")
    elif status == "candidate":
        where.append("lower(e.status)='candidate'")
    camera = (request.args.get("camera") or "").strip()
    if camera:
        where.append("e.camera_name=?")
        params.append(camera)
    for key, op in (("from", ">="), ("to", "<=")):
        value = (request.args.get(key) or "").strip()
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            continue
        where.append(f"date(e.event_time) {op} ?")
        params.append(value)
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""

    db = get_db()
    join_sql = " LEFT JOIN person_appearance a ON a.event_id = e.id"
    total = db.execute(f"SELECT COUNT(*) FROM events e{join_sql}{where_sql}", params).fetchone()[0]
    all_total = db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    pages_count = max(1, (total + per_page - 1) // per_page)
    page = min(page, pages_count)
    offset = (page - 1) * per_page
    rows = db.execute(
        """SELECT e.id, e.event_time, e.status, e.person_name, e.person_id AS raw_person_id, e.camera_name, e.image_filename, e.video_filename, e.match_source,
                  COALESCE((
                    SELECT p.person_id FROM people p
                    WHERE TRIM(COALESCE(e.person_name, '')) <> ''
                      AND lower(TRIM(e.person_name)) NOT IN ('unknown', '-', 'none')
                      AND lower(trim(p.name)) = lower(trim(e.person_name))
                    ORDER BY p.person_id LIMIT 1
                  ), '-') AS display_person_id,
                  a.age, COALESCE(a.age_range,'') AS age_range, COALESCE(a.gender,'') AS gender,
                  COALESCE(a.upper_color,'') AS upper_color, COALESCE(a.upper_hex,'') AS upper_hex,
                  COALESCE(a.lower_color,'') AS lower_color, COALESCE(a.lower_hex,'') AS lower_hex
           FROM events e{join_sql}{where_sql} ORDER BY e.id DESC LIMIT ? OFFSET ?""".replace("{where_sql}", where_sql).replace("{join_sql}", join_sql),
        params + [per_page, offset]
    ).fetchall()
    return jsonify(ok=True, page=page, per_page=per_page, total=total, all_total=all_total,
                   pages=pages_count,
                   events=[{
                       "id": r["id"], "event_time": r["event_time"] or "",
                       "status": r["status"] or "Unknown",
                       "person_id": (r["raw_person_id"] if (r["display_person_id"] in (None, "", "-")
                                     and re.fullmatch(r"U\d+", r["raw_person_id"] or "")) else r["display_person_id"]) or "-",
                       "person_name": r["person_name"] or "-",
                       "camera_name": r["camera_name"] or "—", "image_url": ("/static/" + r["image_filename"].lstrip("/\\")) if r["image_filename"] else None, "video_url": ("/static/" + r["video_filename"].lstrip("/\\")) if r["video_filename"] else None,
                       # Used by the admin Events page to show "Save to Re-ID" only for a
                       # genuine face-confirmed, registered (Authorized/Blocked) event -
                       # same rule record_recognition_event already uses to teach the
                       # automatic profile, so manual saves never trust a body-only match.
                       "match_source": r["match_source"] or "face",
                       "can_save_to_reid": bool(
                           (r["match_source"] or "face") == "face"
                           and str(r["status"] or "").strip().lower() in ("authorized", "blocked", "denied", "unauthorized")
                           and str(r["raw_person_id"] or "").strip()
                           and r["image_filename"]),
                       "appearance": {
                           "age": r["age"], "age_range": r["age_range"], "gender": r["gender"],
                           "upper_color": r["upper_color"], "upper_hex": r["upper_hex"],
                           "lower_color": r["lower_color"], "lower_hex": r["lower_hex"],
                       } if (r["age_range"] or r["gender"] or r["upper_color"] or r["lower_color"]) else None
                   } for r in rows])


@app.route("/api/events/<int:event_id>/appearance")
@login_required
def api_event_appearance(event_id):
    """Appearance details for one event (used by the dashboard event details box)."""
    row = get_db().execute(
        """SELECT age, age_range, gender, upper_color, upper_hex, lower_color, lower_hex, description, age_samples
           FROM person_appearance WHERE event_id=?""", (event_id,)).fetchone()
    return jsonify(ok=True, appearance=dict(row) if row else None)

if __name__ == "__main__":
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with app.app_context():
        init_db()
    # Keep ONE connection open for the whole run. In WAL mode SQLite deletes the
    # -wal/-shm files whenever the last connection closes, and the next opener
    # has to rebuild them; another camera thread opening at that same moment can
    # briefly get "attempt to write a readonly database". With this connection
    # held open the WAL index always exists, so that window never happens.
    try:
        _DB_KEEPALIVE = sqlite3.connect(DB_PATH, timeout=5, check_same_thread=False)
        _DB_KEEPALIVE.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
    except sqlite3.Error as exc:
        print(f"[DB] Keep-alive connection not opened: {exc}")
    connect_esp32()
    start_esp32_watchdog()   # reconnects by itself if the port was busy / the USB is re-plugged
    # Restore the saved alarm state on startup so the ESP32 matches the dashboard setting.
    # apply_alarm_armed sets the in-memory armed flag too, so detection can trigger the
    # alarm even if the board is plugged in a little later.
    try:
        with app.app_context():
            saved_alarm = get_settings().get("alarm_enabled", "0") == "1"
        apply_alarm_armed(saved_alarm)
    except Exception as exc:
        print(f"[ESP32] Could not restore saved alarm state: {exc}")
    # Cameras are processed in the background from startup, even with no dashboard open.
    start_all_camera_workers()
    start_retention_thread()
    # 0.0.0.0 = reachable from other devices on the same network (laptop, phone) as
    # http://<this PC's IP>:<port>. Set HOST=127.0.0.1 to allow this PC only.
    host, port = os.environ.get("HOST", "0.0.0.0"), int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    if host == "0.0.0.0":
        lan_ips = set()
        try:
            import socket as _socket
            lan_ips.update(ai[4][0] for ai in _socket.getaddrinfo(_socket.gethostname(), None, _socket.AF_INET))
        except OSError:
            pass
        if os.name == "nt":  # gethostname() often lists only one adapter: read every IPv4 from ipconfig
            try:
                import subprocess as _sp
                out = _sp.run(["ipconfig"], capture_output=True, text=True, timeout=5).stdout
                lan_ips.update(re.findall(r"IPv4[^:]*:\s*([\d.]+)", out))
            except Exception:
                pass
        lan_ips = sorted(ip for ip in lan_ips if not ip.startswith(("127.", "169.254.")))
        print(f"[Server] This PC: http://127.0.0.1:{port}")
        for lan_ip in lan_ips:  # one per network this PC is on (Wi-Fi, Ethernet, hotspot)
            print(f"[Server] Other devices on the same network: http://{lan_ip}:{port}")
        print("[Server] Not opening on another device? Allow Python / port "
              f"{port} through Windows Firewall (Private network).")
    try:
        try:
            from waitress import serve as waitress_serve
        except ImportError:
            waitress_serve = None
        if waitress_serve is not None and not debug:
            # Production server: stable for 24/7 use. Live views (MJPEG streams) each hold
            # a thread, so plenty of threads are allowed.
            print(f"[Server] Waitress on http://{host}:{port}")
            waitress_serve(app, host=host, port=port, threads=int(os.environ.get("SERVER_THREADS", "24")),
                           channel_timeout=300, connection_limit=200, ident="SmartSecurity")
        else:
            if waitress_serve is None:
                print("[Server] Waitress not installed (pip install waitress); using the Flask development server.")
            # Debug mode adds the interactive debugger and template re-checks; keep it off
            # for daily use (set FLASK_DEBUG=1 while developing).
            app.run(host=host, port=port, debug=debug, use_reloader=False, threaded=True)
    finally:
        stop_all_camera_workers()
        try:
            set_esp32_led("UNKNOWN")
            if esp32_serial is not None and esp32_serial.is_open:
                esp32_serial.close()
        except Exception:
            pass
