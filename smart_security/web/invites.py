"""Account invitations: an admin invites someone by email; they open the emailed link and create their own account.

User invite:  link only.
Admin invite: link + a one-time INVITE KEY that the admin sends by another channel (phone / chat), never in the email.
Optional email sending needs SMTP details (Settings > User Management > Email sending); without them the admin
copies the link and sends it themselves.
"""
import hashlib
import secrets
import smtplib
import sqlite3
import ssl
from datetime import datetime, timedelta
from email.message import EmailMessage

from flask import flash, g, jsonify, redirect, render_template, request, url_for
from werkzeug.security import generate_password_hash

from smart_security.auth import (_login_failed, _login_ok, _login_wait_seconds, _new_setup_key,
                                 _normalise_setup_key, admin_required)
from smart_security.crypto import decrypt_secret, encrypt_secret
from smart_security.database import get_db, get_settings, save_settings
from smart_security.app import _password_problem, _USERNAME_RE, app  # noqa: E402

INVITE_HOURS = (24, 48, 168)
INVITE_DEFAULT_HOURS = 48
_NOW_FMT = "%Y-%m-%d %H:%M:%S"


def _hash(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _now_text():
    return datetime.utcnow().strftime(_NOW_FMT)


def _good_email(text):
    text = str(text or "").strip()
    return 3 <= len(text) <= 254 and text.count("@") == 1 and "." in text.split("@")[1] and " " not in text


def is_local_address(url):
    """True for an address that only works on this PC (localhost / 127.x / 0.0.0.0): useless in an invitation."""
    host = str(url or "").split("//", 1)[-1].split("/", 1)[0].rsplit("@", 1)[-1]
    host = (host[1:].split("]", 1)[0] if host.startswith("[") else host.split(":", 1)[0]).lower()
    return host in ("localhost", "0.0.0.0", "::1") or host.startswith("127.")


def _good_base_url(text):
    text = str(text or "").strip().rstrip("/")
    return text if text.startswith(("http://", "https://")) and 8 < len(text) <= 200 and " " not in text else ""


def _find_invite(token):
    """The unused, unexpired invite row for this link token, or None."""
    if not token or len(token) > 200:
        return None
    row = get_db().execute("SELECT * FROM user_invites WHERE token_hash=?", (_hash(token),)).fetchone()
    if row is None or row["used_at"] or str(row["expires_at"]) < _now_text():
        return None
    return row


def pending_invites(db):
    return db.execute("SELECT id, email, role, created_by, created_at, expires_at FROM user_invites "
                      "WHERE used_at IS NULL AND expires_at > ? ORDER BY id DESC", (_now_text(),)).fetchall()


def smtp_configured(settings):
    return bool(settings.get("smtp_host") and settings.get("smtp_from"))


def send_mail(settings, to, subject, body):
    """Send one plain-text email with the saved SMTP details. Returns "" on success, else a short reason."""
    host, sender = settings.get("smtp_host", ""), settings.get("smtp_from", "")
    if not host or not sender:
        return "Email sending is not set up."
    try:
        port = int(settings.get("smtp_port") or 587)
    except ValueError:
        port = 587
    mode = settings.get("smtp_security", "starttls")
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = sender, to, subject
    msg.set_content(body)
    try:
        ctx = ssl.create_default_context()
        if mode == "ssl":
            server = smtplib.SMTP_SSL(host, port, timeout=15, context=ctx)
        else:
            server = smtplib.SMTP(host, port, timeout=15)
        with server:
            if mode == "starttls":
                server.starttls(context=ctx)
            user = settings.get("smtp_user", "")
            if user:
                server.login(user, decrypt_secret(settings.get("smtp_password", "")))
            server.send_message(msg)
        return ""
    except (smtplib.SMTPException, OSError, ssl.SSLError) as exc:
        print(f"[Invites] Email to {to} failed: {exc}")
        return f"The email server said: {str(exc)[:160]}"


@app.route("/admin/users/invite", methods=["POST"])
@admin_required
def create_invite():
    """JSON {email, role, hours, base_url, send_email} -> {link, key (admin invites), emailed, email_error, expires}."""
    p = request.get_json(silent=True) or {}
    email, role = str(p.get("email", "")).strip(), str(p.get("role", "user"))
    try:
        hours = int(p.get("hours", INVITE_DEFAULT_HOURS))
    except (TypeError, ValueError):
        hours = INVITE_DEFAULT_HOURS
    base = _good_base_url(p.get("base_url"))
    if role not in ("admin", "user"):
        return jsonify(ok=False, message="Invalid role."), 400
    if not _good_email(email):
        return jsonify(ok=False, message="Enter the person's email address."), 400
    if hours not in INVITE_HOURS:
        hours = INVITE_DEFAULT_HOURS
    if not base:
        return jsonify(ok=False, message="Enter the address people use to open Smart Security, "
                                         "for example http://100.109.24.111:5000"), 400
    if is_local_address(base):
        return jsonify(ok=False, message="That address (localhost / 127.0.0.1) only works on this PC, so the link "
                                         "would not open for the person you invite. Use the address they use, for "
                                         "example your Tailscale address http://100.109.24.111:5000"), 400
    db = get_db()
    if db.execute("SELECT 1 FROM users WHERE email=? COLLATE NOCASE AND email!=''", (email,)).fetchone():
        return jsonify(ok=False, message=f"An account with {email} already exists."), 409
    token = secrets.token_urlsafe(32)
    key = _new_setup_key() if role == "admin" else ""
    expires = (datetime.utcnow() + timedelta(hours=hours)).strftime(_NOW_FMT)
    # An older unused invite for the same address is replaced: one live link per person.
    db.execute("DELETE FROM user_invites WHERE email=? COLLATE NOCASE AND used_at IS NULL", (email,))
    db.execute("INSERT INTO user_invites(token_hash, role, email, key_hash, created_by, expires_at) VALUES(?,?,?,?,?,?)",
               (_hash(token), role, email, _hash(_normalise_setup_key(key)) if key else "", g.user["username"], expires))
    db.commit()
    save_settings({"invite_base_url": base})
    link = f"{base}{url_for('invite_signup', token=token)}"
    settings, emailed, email_error = get_settings(), False, ""
    if p.get("send_email") and smtp_configured(settings):
        email_error = send_mail(
            settings, email, "You're invited to Smart Security",
            f"Hello,\n\n{g.user['username']} invited you to create a {'administrator' if role == 'admin' else 'user'} "
            f"account on Smart Security.\n\nOpen this link to create your account:\n{link}\n\n"
            f"The link works once and expires in {hours // 24 if hours >= 24 else hours} "
            f"{'day(s)' if hours >= 24 else 'hour(s)'}.\n"
            + ("You will also need an invite key. It was NOT sent in this email: ask the person who invited you "
               "for it.\n" if role == "admin" else "")
            + "\nIf you did not expect this, ignore this email.\n")
        emailed = not email_error
    print(f"[Security] Admin '{g.user['username']}' invited {email} as {role} (expires {expires} UTC, emailed={emailed})")
    return jsonify(ok=True, link=link, key=key, emailed=emailed, email_error=email_error, expires=expires,
                   smtp=smtp_configured(settings))


@app.route("/admin/users/invite/<int:invite_id>/revoke", methods=["POST"])
@admin_required
def revoke_invite(invite_id):
    db = get_db()
    db.execute("DELETE FROM user_invites WHERE id=? AND used_at IS NULL", (invite_id,))
    db.commit()
    flash("Invitation cancelled. Its link no longer works.", "success")
    return redirect(url_for("admin_settings") + "#users")


@app.route("/admin/users/smtp", methods=["POST"])
@admin_required
def save_smtp_settings():
    """JSON {host, port, security, user, password, from}. An empty password keeps the saved one."""
    p = request.get_json(silent=True) or {}
    host, sender = str(p.get("host", "")).strip(), str(p.get("from", "")).strip()
    security = str(p.get("security", "starttls"))
    try:
        port = int(p.get("port") or 587)
    except (TypeError, ValueError):
        port = 0
    if host and (not 0 < port < 65536 or security not in ("starttls", "ssl", "none") or not _good_email(sender)):
        return jsonify(ok=False, message="Check the port, the security type and the 'From' email address."), 400
    values = {"smtp_host": host, "smtp_port": str(port or 587), "smtp_security": security,
              "smtp_user": str(p.get("user", "")).strip(), "smtp_from": sender}
    if p.get("password"):
        values["smtp_password"] = encrypt_secret(str(p["password"]))
    if not host:
        values["smtp_password"] = ""
    save_settings(values)
    return jsonify(ok=True, message="Email settings saved." if host else "Email sending turned off.")


@app.route("/admin/users/smtp/test", methods=["POST"])
@admin_required
def test_smtp_settings():
    to = g.user["email"] if "email" in g.user.keys() else ""
    p = request.get_json(silent=True) or {}
    to = str(p.get("to", "")).strip() or to
    if not _good_email(to):
        return jsonify(ok=False, message="Enter an email address to send the test to."), 400
    err = send_mail(get_settings(), to, "Smart Security test email", "Email sending works.")
    return jsonify(ok=not err, message=f"Test email sent to {to}." if not err else err)


@app.route("/invite/<token>", methods=["GET", "POST"])
def invite_signup(token):
    """The page the emailed link opens: create the invited account."""
    invite = _find_invite(token)
    if invite is None:
        return render_template("invite_signup.html", invite=None, form={}), 404
    form = {k: request.form.get(k, "").strip() for k in ("username", "full_name", "department")}
    if request.method == "POST":
        lock = f"__invite_{invite['id']}__"
        wait = _login_wait_seconds(lock)
        if wait:
            flash(f"Too many wrong attempts. Please wait {max(1, round(wait / 60))} minute(s) and try again.", "error")
            return render_template("invite_signup.html", invite=invite, form=form), 429
        username, password = form["username"], request.form.get("password", "")
        role = invite["role"]
        problem = None
        if not _USERNAME_RE.match(username):
            problem = "Username must be 3–32 characters: letters, numbers, dot, dash or underscore."
        elif get_db().execute("SELECT 1 FROM users WHERE username=? COLLATE NOCASE", (username,)).fetchone():
            problem = f"Username '{username}' already exists."
        else:
            problem = _password_problem(password, request.form.get("confirm_password", ""), role)
        if problem:   # before the key, so a typo here does not count as a wrong key
            flash(problem, "error")
            return render_template("invite_signup.html", invite=invite, form=form), 400
        if role == "admin" and not secrets.compare_digest(
                _hash(_normalise_setup_key(request.form.get("invite_key", ""))), invite["key_hash"]):
            _login_failed(lock)
            flash("The invite key is not correct. Ask the person who invited you for it.", "error")
            return render_template("invite_signup.html", invite=invite, form=form), 403
        db = get_db()
        # Take the invite first (atomic): two people opening the same link can't both create an account.
        taken = db.execute("UPDATE user_invites SET used_at=?, used_by=? WHERE id=? AND used_at IS NULL",
                           (_now_text(), username, invite["id"])).rowcount
        if not taken:
            db.rollback()
            return render_template("invite_signup.html", invite=None, form={}), 404
        try:
            db.execute("INSERT INTO users(username,password_hash,role,full_name,email,department) VALUES(?,?,?,?,?,?)",
                       (username, generate_password_hash(password), role, form["full_name"], invite["email"],
                        form["department"]))
            db.commit()
        except sqlite3.IntegrityError:
            db.rollback()
            flash(f"Username '{username}' already exists.", "error")
            return render_template("invite_signup.html", invite=invite, form=form), 400
        _login_ok(lock)
        print(f"[Security] Account '{username}' ({role}) created from an invitation to {invite['email']}")
        flash(f"Account '{username}' created. Please log in.", "success")
        return redirect(url_for("admin_login" if role == "admin" else "login"))
    return render_template("invite_signup.html", invite=invite, form=form)
