"""Cameras, live view, ROI, counting lines, line counts."""
import json
import sqlite3
import time
from flask import Response, abort, flash, g, jsonify, redirect, render_template, request, url_for
from smart_security import app as core   # state the app rebinds: always read core.<name>
from smart_security.auth import admin_required, login_required
from smart_security.crypto import decrypt_secret, encrypt_secret
from smart_security.database import _coerce_setting_value, effective_setting, get_db, get_settings, PER_CAMERA_KEYS, save_settings
from smart_security.app import (_line_count_reset_key, _parse_count_lines, _payload_camera_id,
    _placeholder_jpeg, _valid_count_line, app, camera_worker_status, CAMERA_WORKERS, CAMERA_WORKERS_LOCK,
    cv2, DETECTION_FPS, ensure_camera_worker, get_face_runtime_info, get_liveness_info, get_person_info,
    OPENCV_THREADS, stop_camera_worker, VIDEO_HW_DECODE)  # noqa: E402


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
        "event_video_encoder": core.EVENT_VIDEO_ENCODER or "not used yet",
    })
    return jsonify(info)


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


@app.route("/admin/cameras/<int:camera_id>/status", methods=["POST"])
@admin_required
def set_camera_status(camera_id):
    # Status must be verified by the RTSP test endpoint, never manually forced.
    get_db().execute("UPDATE cameras SET status='Disconnected' WHERE id=?", (camera_id,))
    get_db().commit()
    flash("Use Test Connection to verify the real RTSP stream.", "error")
    return redirect(url_for("admin_settings") + "#cameras")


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
