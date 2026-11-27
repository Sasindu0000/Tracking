"""Admin and user dashboards."""
from flask import g, render_template, session
from smart_security.auth import admin_required, login_required, user_required
from smart_security.database import get_db, get_settings
from smart_security.app import (app, render_user_dashboard)  # noqa: E402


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
