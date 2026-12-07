"""People, users, saved clothing profiles, walk / view recording."""
import sqlite3
import threading as _threading
import time
import uuid
from flask import Response, abort, flash, g, jsonify, redirect, render_template, request, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from smart_security.auth import acting_role, admin_required, login_required
from smart_security.database import get_db, get_settings
from smart_security.app import (media_url, osnet_model_key, _clear_outfit_views, _drop_orphan_outfit_samples, _admin_count, _appearance_embedding_from_upload,
    _authorized_session_profiles, _clear_walk_dataset, _direct_entry_max_age, _last_alt_persist,
    _last_authorized_persist, _last_continuous_profile_check, _outfit_validity, _password_problem,
    _pose_vector_from_upload, _shape_vector_from_upload, _USERNAME_RE, _utc_text_to_local,
    _VIDEO_ENROLL_ACTIVE, _VIDEO_ENROLL_JOBS, _VIDEO_ENROLL_LOCK, _video_enroll_public, _video_enroll_run,
    _view_capture_run, _write_current_outfit, allowed_file, app, AUTHORIZED_SESSION_LOCK,
    body_shape_extractor, cross_cam_reid, cv2, ENROLL_DUPLICATE_SIM, ENROLL_MIN_DET_SCORE,
    ENROLL_MIN_FACE_PX, ENROLL_MIN_SHARPNESS, ensure_camera_worker, invalidate_authorized_appearance_gallery,
    invalidate_body_shape_gallery, invalidate_gallery, invalidate_pose_gallery, MAX_SAVED_OUTFITS,
    OUTFIT_KEEP_DAYS, pose_estimator, pose_feature_extractor, recognize_best_match, UPLOAD_DIR,
    VIDEO_ENROLL_FACE_WAIT, VIDEO_ENROLL_SECONDS, VIEW_CAPTURE_SECONDS)  # noqa: E402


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
        _drop_orphan_outfit_samples(get_db())   # those outfits' front / back images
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
    removed["view_images"] = _clear_outfit_views(db, pid)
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
    views = {}   # (person_id, outfit_id or None) -> {"front": [url, ...], "back": [...]}: auto-saved images
    for r in db.execute("SELECT person_id, outfit_id, view, image FROM outfit_samples WHERE model=? AND image<>'' "
                        "ORDER BY id DESC", (osnet_model_key(),)):
        views.setdefault((r["person_id"], r["outfit_id"]), {"front": [], "back": []}).setdefault(
            r["view"], []).append(media_url(r["image"]))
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
                            "views": views.get((pid, None), {"front": [], "back": []}),
                            **_outfit_validity(cur["updated_at"], valid_hours)})
        for o in older.get(pid, []):
            outfits.append({"kind": "outfit", "key": str(o["id"]), "upper": o["upper_color"], "lower": o["lower_color"],
                            "back_upper": o["back_upper"], "back_lower": o["back_lower"],
                            "has_back": bool(o["has_back"]), "has_photo": bool(o["has_photo"]),
                            "saved": _utc_text_to_local(o["saved_at"]), "seen": _utc_text_to_local(o["last_seen_at"]),
                            "views": views.get((pid, o["id"]), {"front": [], "back": []}),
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
            _drop_orphan_outfit_samples(db)   # its front / back images
            msg = "Saved outfit deleted."
    elif kind == "current" and key:
        pid = key
        db.execute("DELETE FROM authorized_appearance WHERE person_id=?", (pid,))
        db.execute("DELETE FROM authorized_band_profiles WHERE person_id=?", (pid,))
        _clear_outfit_views(db, pid, current_only=True)   # its front / back images (earlier outfits keep theirs)
        newest = db.execute(
            "SELECT id, appearance_embedding, appearance_embedding_alt, upper_color, lower_color, snapshot, last_seen_at "
            "FROM authorized_outfits WHERE person_id=? ORDER BY last_seen_at DESC, id DESC LIMIT 1", (pid,)).fetchone()
        if newest is not None:
            _write_current_outfit(db, pid, newest[1], newest[2], newest[3], newest[4], newest[5])
            # Keep its real age: a promoted old outfit must not look freshly confirmed.
            db.execute("UPDATE authorized_appearance SET updated_at=? WHERE person_id=?", (newest[6], pid))
            db.execute("UPDATE outfit_samples SET outfit_id=NULL WHERE outfit_id=?", (newest[0],))   # its images too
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
        _clear_outfit_views(db, pid)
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
        from smart_security.vision.face_detection import get_face_app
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
                _clear_outfit_views(get_db(), old_person_id)   # filed under the old ID: collected again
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
        _clear_outfit_views(get_db(), row["person_id"])   # their front / back images
    get_db().commit()
    if invalidate_gallery:
        invalidate_gallery()
    invalidate_authorized_appearance_gallery()
    flash("Person deleted.", "success")
    return redirect(url_for("admin_settings") + "#people")
