"""System Settings: detection, tracking, ESP32 and alarm switches."""
import re as _re
import time
from flask import flash, g, jsonify, redirect, render_template, request, url_for
from smart_security.auth import admin_required, admin_setup_key, regenerate_admin_setup_key
from smart_security.crypto import decrypt_secret
from smart_security.web.invites import is_local_address, pending_invites
from smart_security.database import get_db, get_settings, PER_CAMERA_SETTINGS, save_settings
from smart_security.hardware.esp32 import _esp32_choice_cache, _esp32_status, apply_alarm_armed, connect_esp32, esp32_board_log, esp32_lock, send_esp32_command
from smart_security.app import (CROSS_CAM_MAX_MOVE_CHOICES, _MAX_MOVE_CACHE, _AUTO_SAVE_CACHE, _ai_usage_today, _mask_rtsp, _toggle_setting, ai_agent, app,
    AUTHORIZED_BODY_REID_THRESHOLD_CHOICES, AUTHORIZED_PROFILE_REFRESH_CHOICES, BODY_MATCH_THRESHOLD_CHOICES,
    body_shape_extractor, cross_cam_reid, database, DIRECT_ENTRY_AGE_CHOICES, esp32, feature_fusion,
    get_person_info, osnet_model_key, OSNET_MODELS, person_model_path, pose_estimator, reid_dataset,
    TRACK_LOCK_MARGIN_CHOICES)  # noqa: E402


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
                           ai_usage=_ai_usage_today(db),
                           admin_setup_key=admin_setup_key(),
                           invites=pending_invites(db), smtp=_smtp_view(get_settings()))


def _smtp_view(settings):
    """Email-sending details for the page. The saved password never goes to the browser."""
    return {"host": settings.get("smtp_host", ""), "port": settings.get("smtp_port", "587"),
            "security": settings.get("smtp_security", "starttls"), "user": settings.get("smtp_user", ""),
            "from": settings.get("smtp_from", ""), "has_password": bool(settings.get("smtp_password")),
            "ready": bool(settings.get("smtp_host") and settings.get("smtp_from")),
            "base_url": "" if is_local_address(settings.get("invite_base_url", "")) else settings.get("invite_base_url", "")}


@app.route("/admin/users/setup-key/regenerate", methods=["POST"])
@admin_required
def regenerate_setup_key():
    """New Admin Setup Key (the old one stops working at once). Admin only."""
    key = regenerate_admin_setup_key()
    print(f"[Security] Admin '{g.user['username']}' made a new Admin Setup Key")
    return jsonify(ok=True, key=key, message="New Admin Setup Key created. The old key no longer works.")


@app.route("/api/esp32-status")
@admin_required
def esp32_status_api():
    return jsonify(ok=True, alarm_enabled=get_settings().get("alarm_enabled", "0") == "1", **_esp32_status())


@app.route("/admin/esp32/reconnect", methods=["POST"])
@admin_required
def esp32_reconnect():
    """Re-open the ESP32 serial port (e.g. after plugging it in) and restore the saved alarm state."""
    with esp32_lock:
        if esp32.esp32_serial is not None:
            try:
                esp32.esp32_serial.close()
            except Exception:
                pass
            esp32.esp32_serial = None
    connect_esp32()
    status = _esp32_status()
    if status["connected"]:
        # Re-assert the saved armed state to the freshly connected board.
        apply_alarm_armed(get_settings().get("alarm_enabled", "0") == "1")
        return jsonify(ok=True, message=f"ESP32 connected on {esp32.esp32_port_in_use}.", **status)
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
    if esp32.esp32_serial is None or not getattr(esp32.esp32_serial, "is_open", False):
        return jsonify(ok=False, message="ESP32 not connected - press Reconnect first.", **_esp32_status()), 503
    esp32.esp32_test_until = time.monotonic() + 7.0
    was_armed = esp32.esp32_alarm_enabled
    start = esp32.esp32_board_seq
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
        esp32.esp32_last_status = None
        esp32.esp32_test_until = 0.0
    replies = [l for _, l, q in list(esp32_board_log) if q > start]
    ok = any("AUTHORIZED" in r for r in replies) and any("BLOCKED" in r for r in replies)
    return jsonify(ok=ok, replies=replies,
                   message=("Board confirmed: green, red, off." if ok else
                            "The board did not confirm the colours - check wiring / firmware."), **_esp32_status())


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
    connected = esp32.esp32_serial is not None and getattr(esp32.esp32_serial, "is_open", False)
    if enabled:
        message = ("Alarm is ON. A blocked face will trigger the alarm."
                   if connected else
                   "Alarm is ON and saved. It will activate when the ESP32 reconnects.")
    else:
        message = "Alarm is OFF."
    return jsonify(ok=True, enabled=enabled, connected=connected, message=message)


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


@app.route("/admin/person-detection/toggle", methods=["POST"])
@admin_required
def toggle_person_detection():
    payload = request.get_json(silent=True) or {}
    if payload.get("enabled") is True and not (person_model_path and person_model_path()):
        return jsonify(ok=False, message="Model file models/yolo11n-seg.onnx not found. Run export_yolo_model.bat first."), 400
    return _toggle_setting("person_detection", "Person detection enabled.", "Person detection disabled.")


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
        "result) - look at the console/terminal running run.py.",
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
                   message=f"Saved. RESTART run.py to switch to {OSNET_MODELS[key][0]}: saved clothing "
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


@app.route("/admin/tracking/body-handoff/toggle", methods=["POST"])
@admin_required
def toggle_cross_cam_body_handoff():
    return _toggle_setting(
        "cross_cam_body_handoff",
        "A faceless person can now keep their ID on the next camera by clothes alone (less accurate).",
        "Faceless people are linked between cameras only by face (recommended).")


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
    allowed = {"cross_cam_min_transit": ("0", "3", "10"),
               "cross_cam_max_move": tuple(str(v) for v in CROSS_CAM_MAX_MOVE_CHOICES)}
    if key not in allowed or value not in allowed[key]:
        return jsonify(ok=False, message="Invalid value."), 400
    save_settings({key: value})
    _MAX_MOVE_CACHE["t"] = -1e9   # take effect at once
    return jsonify(ok=True, key=key, value=value, message="Saved.")


@app.route("/admin/tracking/auto-profile-save/toggle", methods=["POST"])
@admin_required
def toggle_auto_profile_save():
    """Master switch: every automatic profile save, in the detection area and the tracking area."""
    resp = _toggle_setting(
        "auto_profile_save",
        "Automatic profile saving is ON (detection area and tracking area).",
        "Automatic profile saving is OFF - nothing is saved automatically. Saved profiles are still used "
        "for recognition, and the manual capture buttons still work.")
    _AUTO_SAVE_CACHE["t"] = -1e9   # take effect at once, not in 2 s
    return resp


@app.route("/admin/tracking/auto-view/toggle", methods=["POST"])
@admin_required
def toggle_auto_view_capture():
    return _toggle_setting(
        "auto_view_capture",
        "Front and back images of registered people are saved automatically and used to recognise them.",
        "Front / back images are no longer saved (the ones already saved are still used).")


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
    return jsonify(ok=True, **reid_dataset.readiness(reid_dataset.load_samples(database.DB_PATH)))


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
