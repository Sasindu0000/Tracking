"""Login, logout, own profile, theme, view switching."""
from flask import flash, g, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash
from smart_security.auth import _login_failed, _login_ok, _login_wait_seconds, current_user, in_user_view, login_required
from smart_security.database import get_db
from smart_security.app import (_remove_profile_photo, _save_profile_photo, app)  # noqa: E402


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


@app.route("/switch-admin-view")
@login_required
def switch_admin_view():
    """Leave the User View and return to the Admin Dashboard."""
    session.pop("view_mode", None)
    if g.user["role"] != "admin":
        return redirect(url_for("dashboard"))
    return redirect(url_for("admin_dashboard"))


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


@app.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    return redirect(url_for("home"))
