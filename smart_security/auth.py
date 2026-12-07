"""Login, roles and the login lockout.

  login_required / admin_required / user_required - route decorators
  acting_role()   - "admin", or "user" while an admin is looking at the User View
  _login_*        - lock an account / computer after repeated wrong passwords
"""
import hmac
import secrets
import threading
import time
from functools import wraps

from flask import flash, g, jsonify, redirect, request, session, url_for

from smart_security import paths as _paths
from smart_security.database import get_db


# ---- Admin Setup Key: required to create an admin account from the Admin Login page --------
# Kept in instance/keys/admin_setup_key.txt (never in the database, never sent anywhere). An admin
# sees it, and can make a new one, in Settings > User Management. Each key creates ONE admin: it is
# replaced as soon as it has been used, so a key that was passed around cannot be used again.
ADMIN_SETUP_KEY_FILE = "admin_setup_key.txt"
_SETUP_KEY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # no 0/O, 1/I: easy to read out and type
_SETUP_KEY_LOCK = threading.Lock()
SIGNUP_LOCK_NAME = "__admin_signup__"   # wrong keys share the login lockout (5 per computer / 10 min)


def _setup_key_path():
    return _paths.KEYS_DIR / ADMIN_SETUP_KEY_FILE


def _new_setup_key():
    """16 random characters in 4 groups (about 80 bits), e.g. K7QM-2HXR-W9PD-T4NB."""
    return "-".join("".join(secrets.choice(_SETUP_KEY_ALPHABET) for _ in range(4)) for _ in range(4))


def _normalise_setup_key(value):
    return "".join(ch for ch in str(value or "").upper() if ch.isalnum())


def admin_setup_key():
    """The current Admin Setup Key; created on first use."""
    with _SETUP_KEY_LOCK:
        path = _setup_key_path()
        try:
            key = path.read_text(encoding="utf-8").strip()
            if len(_normalise_setup_key(key)) == 16:
                return key
        except OSError:
            pass
        return _write_setup_key_locked()


def _write_setup_key_locked():
    key = _new_setup_key()
    path = _setup_key_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key + "\n", encoding="utf-8")
    print(f"[Security] New Admin Setup Key saved to {path} (also shown in Settings > User Management).")
    return key


def regenerate_admin_setup_key():
    """Replace the Admin Setup Key (the old one stops working at once). Returns the new key."""
    with _SETUP_KEY_LOCK:
        return _write_setup_key_locked()


def admin_setup_key_ok(value):
    """True when value is the current Admin Setup Key (case, spaces and dashes ignored)."""
    given = _normalise_setup_key(value)
    return len(given) == 16 and hmac.compare_digest(given, _normalise_setup_key(admin_setup_key()))


def consume_admin_setup_key(value):
    """Check the key and, when it is right, replace it in the same step - so one key creates one admin,
    even if two people send it at the same moment. True when the key was right (and is now used up)."""
    admin_setup_key()   # make sure a key exists before taking the lock
    with _SETUP_KEY_LOCK:
        try:
            current = _setup_key_path().read_text(encoding="utf-8").strip()
        except OSError:
            return False
        given = _normalise_setup_key(value)
        if len(given) != 16 or not hmac.compare_digest(given, _normalise_setup_key(current)):
            return False
        _write_setup_key_locked()
        return True


# Login lockout: 5 wrong passwords for one username (or 20 from one computer) in
# 10 minutes locks further attempts for 5 minutes.
LOGIN_FAILURES = {}


LOGIN_FAILURES_LOCK = threading.Lock()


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
