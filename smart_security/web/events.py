"""Events, event videos, stored uploads and data retention."""
import re
from datetime import datetime
from flask import abort, flash, g, jsonify, redirect, render_template, request, send_from_directory, url_for
from smart_security.auth import acting_role, admin_required, login_required
from smart_security.database import get_db, get_settings, save_settings
from smart_security.app import (_appearance_embedding_from_event_image, _clear_all_event_data, _paths, app,
    cross_cam_reid, EVENT_CONFIRM_CHOICES, EVENT_RELOG_CHOICES, EVENT_VIDEO_CHOICES, EVENT_VIDEO_FPS_CHOICES,
    invalidate_authorized_appearance_gallery, media_url, RETENTION_CHOICES, run_retention_cleanup)  # noqa: E402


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
            "image_url": media_url(row["image_filename"]) if row["image_filename"] else None,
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


@app.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):
    """Stored images / videos (instance/uploads) - logged-in users only. They show people's faces,
    so they are never served as public static files. send_from_directory blocks path tricks
    and supports range requests (video seeking)."""
    return send_from_directory(_paths.UPLOADS_DIR, filename, conditional=True, max_age=300)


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
                           video_url=media_url(filename),
                           user=g.user, settings=get_settings())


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
                       "camera_name": r["camera_name"] or "—", "image_url": media_url(r["image_filename"]) if r["image_filename"] else None, "video_url": media_url(r["video_filename"]) if r["video_filename"] else None,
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
