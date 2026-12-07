"""Create Admin Account from the Admin Login page - only with the Admin Setup Key.
python -m unittest tests.test_admin_signup -v"""
import contextlib
import io
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from werkzeug.security import check_password_hash

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security import app as A  # noqa: E402
from smart_security import auth, paths as P  # noqa: E402

GOOD_PW = "correct-horse-battery"


class AdminSignup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.old_db = A.database.DB_PATH
        A.database.DB_PATH = str(root / "t.db")
        self.keys = mock.patch.object(P, "KEYS_DIR", root / "keys")
        self.keys.start()
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO users(username, password_hash, role) VALUES ('boss','x','admin'),('guest','x','user')")
            self.ids = dict(db.execute("SELECT username, id FROM users"))
        auth.LOGIN_FAILURES.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            self.key = auth.admin_setup_key()

    def tearDown(self):
        self.keys.stop()
        A.database.DB_PATH = self.old_db
        auth.LOGIN_FAILURES.clear()
        self.tmp.cleanup()

    def client(self, who=None):
        c = A.app.test_client()
        if who:
            with c.session_transaction() as s:
                s["user_id"] = self.ids[who]
        return c

    def signup(self, c=None, **over):
        form = {"setup_key": self.key, "username": "newadmin", "password": GOOD_PW, "confirm_password": GOOD_PW,
                "full_name": "New Admin", "email": "", "department": ""}
        form.update(over)
        with contextlib.redirect_stdout(io.StringIO()):
            return (c or self.client()).post("/admin-signup", data=form)

    def user(self, name):
        with sqlite3.connect(A.database.DB_PATH) as db:
            return db.execute("SELECT username, role, password_hash FROM users WHERE username=?", (name,)).fetchone()

    # --- the page ---------------------------------------------------------------------------------------
    def test_admin_login_links_to_signup_and_page_opens(self):
        self.assertIn(b"/admin-signup", self.client().get("/admin-login").data)
        page = self.client().get("/admin-signup")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Admin Setup Key", page.data)
        self.assertNotIn(self.key.encode(), page.data)        # the key itself is never on the public page

    def test_pages_send_browser_security_headers(self):
        for url in ("/admin-login", "/admin-signup", "/login"):
            h = self.client().get(url).headers
            self.assertEqual(h.get("X-Frame-Options"), "SAMEORIGIN", url)
            self.assertEqual(h.get("X-Content-Type-Options"), "nosniff", url)
            self.assertEqual(h.get("Referrer-Policy"), "same-origin", url)

    # --- creating an admin ------------------------------------------------------------------------------
    def test_right_key_creates_an_admin_and_the_key_changes(self):
        r = self.signup(setup_key=self.key.lower().replace("-", " "))   # case / spaces / dashes don't matter
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r.headers["Location"].endswith("/admin-login"))
        name, role, pw_hash = self.user("newadmin")
        self.assertEqual(role, "admin")
        self.assertTrue(check_password_hash(pw_hash, GOOD_PW))
        self.assertNotEqual(auth.admin_setup_key(), self.key)            # used up
        self.assertEqual(self.signup(username="second").status_code, 403)  # the old key no longer works
        self.assertIsNone(self.user("second"))

    def test_wrong_or_missing_key_creates_nothing(self):
        for bad in ("", "AAAA-BBBB-CCCC-DDDD", self.key[:-1]):
            self.assertEqual(self.signup(setup_key=bad).status_code, 403, bad)
        self.assertIsNone(self.user("newadmin"))
        self.assertEqual(auth.admin_setup_key(), self.key)               # a wrong try does not change the key

    def test_form_mistakes_do_not_use_up_the_key(self):
        cases = [dict(password="short", confirm_password="short"),          # admin needs 12+
                 dict(confirm_password=GOOD_PW + "x"),                        # mismatch
                 dict(username="a"),                                         # bad username
                 dict(username="BOSS")]                                      # taken (any case)
        for c in cases:
            self.assertEqual(self.signup(**c).status_code, 400, c)
        self.assertEqual(auth.admin_setup_key(), self.key)
        self.assertEqual(self.signup().status_code, 302)                   # the key still works afterwards

    def test_wrong_keys_lock_this_computer_out(self):
        c = self.client()
        for _ in range(auth.LOGIN_MAX_PER_USER):
            self.signup(c, setup_key="AAAA-BBBB-CCCC-DDDD")
        self.assertEqual(self.signup(c).status_code, 429)                  # even the right key waits now
        self.assertIsNone(self.user("newadmin"))

    def test_a_key_works_only_once_even_at_the_same_moment(self):
        first = auth.consume_admin_setup_key(self.key)
        second = auth.consume_admin_setup_key(self.key)
        self.assertEqual((first, second), (True, False))

    # --- the admin side ---------------------------------------------------------------------------------
    def test_admin_sees_the_key_and_can_make_a_new_one(self):
        self.assertIn(self.key.encode(), self.client("boss").get("/admin/settings").data)
        with contextlib.redirect_stdout(io.StringIO()):
            r = self.client("boss").post("/admin/users/setup-key/regenerate")
        new = r.get_json()["key"]
        self.assertTrue(r.get_json()["ok"])
        self.assertNotEqual(new, self.key)
        self.assertTrue(auth.admin_setup_key_ok(new))
        self.assertFalse(auth.admin_setup_key_ok(self.key))

    def test_only_an_admin_can_see_or_change_the_key(self):
        for who in (None, "guest"):
            c = self.client(who)
            self.assertNotIn(self.key.encode(), c.get("/admin/settings", follow_redirects=True).data)
            r = c.post("/admin/users/setup-key/regenerate")
            self.assertNotEqual(r.status_code, 200, who)
        self.assertEqual(auth.admin_setup_key(), self.key)


if __name__ == "__main__":
    unittest.main()
