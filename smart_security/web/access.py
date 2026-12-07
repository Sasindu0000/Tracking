"""Access History, Cross-Camera and Global Person Tracking pages."""
from datetime import datetime, timedelta
from flask import Response, abort, flash, g, jsonify, redirect, render_template, request, url_for
from smart_security import app as core   # state the app rebinds: always read core.<name>
from smart_security.auth import acting_role, admin_required, login_required
from smart_security.database import get_db, get_settings, save_settings
from smart_security.app import (_access_filters, _access_row_dict, _ACCESS_SELECT, _cross_cam_time_params,
    _cross_camera_moves, _delete_access_files, _toggle_setting, ACCESS_HISTORY_LOCK, app,
    CROSS_CAM_MAX_TRANSIT_DEFAULT, CROSS_CAM_MIN_TRANSIT_DEFAULT, cross_cam_reid, CROSS_CAMERA_PERIODS)  # noqa: E402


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
        m["from_image"] = core.media_url(m.get("from_image"))
        m["to_image"] = core.media_url(m.get("to_image"))
        key = f"{m['from_camera']} → {m['to_camera']}"
        routes[key] = routes.get(key, 0) + 1
    top = max(routes.items(), key=lambda kv: kv[1]) if routes else None
    mn, mx = _cross_cam_time_params(settings) or (CROSS_CAM_MIN_TRANSIT_DEFAULT, CROSS_CAM_MAX_TRANSIT_DEFAULT)
    return jsonify(ok=True, moves=moves, min_transit=mn, max_transit=mx,
                   stats={"total": len(moves),
                          "hand_offs": sum(1 for m in moves if m["verdict"] == "hand_off"),
                          "too_fast": sum(1 for m in moves if m["verdict"] == "too_fast"),
                          "top_route": top[0] if top else "", "top_route_count": top[1] if top else 0})


@app.route("/api/cross-camera/faceless")
@login_required
def api_cross_camera_faceless():
    """Faceless visitors (B-codes in Access History) with SUGGESTED matches on other cameras - never merged."""
    hours = CROSS_CAMERA_PERIODS.get(request.args.get("hours", "24"), 24)
    visits = core._faceless_visit_suggestions(get_db(), hours, get_settings())
    for v in visits:
        v["image"] = core.media_url(v.get("image"))
        for c in v["candidates"]:
            c["image"] = core.media_url(c.get("image"))
    return jsonify(ok=True, visits=visits, max_move=core.cross_cam_max_move(get_settings()))


@app.route("/admin/cross-camera/delete", methods=["POST"])
@admin_required
def delete_cross_camera():
    """Delete Cross-Camera moves (admin only). A move is one row of global_person_sightings (the sighting on the
    camera the person moved TO), so the same rows disappear from Global Person Tracking. Event photos, Access
    History and the identity tables are never touched.

    JSON: {mode: 'ids'|'older'|'all', ids: [...], days, dry_run: bool}
    """
    payload = request.get_json(silent=True) or {}
    mode = str(payload.get("mode") or "")
    db = get_db()
    if mode == "ids":
        try:
            ids = sorted({int(i) for i in payload.get("ids") or []})[:1000]
        except (TypeError, ValueError):
            return jsonify(ok=False, message="Invalid move IDs."), 400
        if not ids:
            return jsonify(ok=False, message="Select at least one move."), 400
        where, params = f"id IN ({','.join('?' * len(ids))})", ids
    elif mode == "older":
        try:
            days = max(1, min(3650, int(payload.get("days"))))
        except (TypeError, ValueError):
            return jsonify(ok=False, message="Choose how many days to keep."), 400
        where, params = "seen_at < datetime('now', ?)", [f"-{days} days"]
    elif mode == "all":
        where, params = "1=1", []
    else:
        return jsonify(ok=False, message="Unknown delete mode."), 400
    count = db.execute(f"SELECT COUNT(*) FROM global_person_sightings WHERE {where}", params).fetchone()[0]
    if payload.get("dry_run"):
        return jsonify(ok=True, count=count)
    # Their photos too: for one record, the photos of that person on that camera taken around it
    # (one photo per SIGHTING_SNAPSHOT_SECONDS, so these are that record's own photos).
    if mode == "all":
        photos = core.delete_sighting_snapshots(db, "1=1", [])
    elif mode == "older":
        photos = core.delete_sighting_snapshots(db, "taken_at < datetime('now', ?)", params)
    else:
        photos = 0
        win = int(core.SIGHTING_SNAPSHOT_SECONDS)
        for r in db.execute(f"SELECT global_id, camera_id, seen_at FROM global_person_sightings WHERE {where}",
                            params).fetchall():
            photos += core.delete_sighting_snapshots(
                db, "code = ? AND camera_id = ? AND abs(strftime('%s', taken_at) - strftime('%s', ?)) <= ?",
                [r[0], r[1], r[2], win])
    db.execute(f"DELETE FROM global_person_sightings WHERE {where}", params)
    db.commit()
    print(f"[CrossCamera] Admin {g.user['username']} deleted {count} sighting(s) and {photos} photo(s)")
    return jsonify(ok=True, deleted=count, photos_deleted=photos, message=f"Deleted {count} record(s).")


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
    with ACCESS_HISTORY_LOCK:
        core._unknown_gallery = None   # reload with the new memory period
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
    with ACCESS_HISTORY_LOCK:
        core._unknown_gallery = None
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
    with ACCESS_HISTORY_LOCK:
        core._unknown_gallery = None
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
