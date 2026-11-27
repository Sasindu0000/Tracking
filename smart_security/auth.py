"""Login, roles and the login lockout.

  login_required / admin_required / user_required - route decorators
  acting_role()   - "admin", or "user" while an admin is looking at the User View
  _login_*        - lock an account / computer after repeated wrong passwords
"""
import threading
import time
from functools import wraps

from flask import flash, g, jsonify, redirect, request, session, url_for

from smart_security.database import get_db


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
