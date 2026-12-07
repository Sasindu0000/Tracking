"""Account invitations: invite by email, accept the link, admin invites need their own key.
python -m unittest tests.test_invites -v"""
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
from smart_security import auth  # noqa: E402
from smart_security.web import invites  # noqa: E402

PW = "correct-horse-battery"
BASE = "http://100.109.24.111:5000"


class Invites(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = A.database.DB_PATH
        A.database.DB_PATH = str(Path(self.tmp.name) / "t.db")
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO users(username, password_hash, role) VALUES ('boss','x','admin'),('guest','x','user')")
            self.ids = dict(db.execute("SELECT username, id FROM users"))
        auth.LOGIN_FAILURES.clear()

    def tearDown(self):
        A.database.DB_PATH = self.old_db
        auth.LOGIN_FAILURES.clear()
        self.tmp.cleanup()

    def client(self, who=None):
        c = A.app.test_client()
        if who:
            with c.session_transaction() as s:
                s["user_id"] = self.ids[who]
        return c

    def invite(self, who="boss", **over):
        body = {"email": "new@example.com", "role": "user", "hours": 48, "base_url": BASE, "send_email": False}
        body.update(over)
        with contextlib.redirect_stdout(io.StringIO()):
            return self.client(who).post("/admin/users/invite", json=body)

    def token(self, link):
        return link.rsplit("/", 1)[1]

    def accept(self, link, c=None, **over):
        form = {"username": "newperson", "password": PW, "confirm_password": PW, "full_name": "New Person"}
        form.update(over)
        with contextlib.redirect_stdout(io.StringIO()):
            return (c or self.client()).post("/invite/" + self.token(link), data=form)

    def users(self):
        with sqlite3.connect(A.database.DB_PATH) as db:
            return db.execute("SELECT username, role, email FROM users WHERE username NOT IN ('boss','guest')").fetchall()

    # --- creating invitations ---------------------------------------------------------------------------
    def test_only_admins_can_invite(self):
        self.assertIn(self.invite("guest").status_code, (302, 403))                       # a plain user: sent away
        self.assertIn(self.client().post("/admin/users/invite", json={}).status_code, (302, 401, 403))   # not logged in
        with sqlite3.connect(A.database.DB_PATH) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM user_invites").fetchone()[0], 0)

    def test_user_invite_gives_a_link_and_no_key(self):
        d = self.invite().get_json()
        self.assertTrue(d["ok"])
        self.assertTrue(d["link"].startswith(BASE + "/invite/"))
        self.assertEqual(d["key"], "")
        self.assertFalse(d["emailed"])

    def test_admin_invite_gives_its_own_key_that_is_not_in_the_link(self):
        d = self.invite(role="admin").get_json()
        self.assertEqual(len(d["key"].replace("-", "")), 16)
        self.assertNotIn(d["key"].replace("-", ""), d["link"])
        with sqlite3.connect(A.database.DB_PATH) as db:        # only hashes are stored
            row = db.execute("SELECT token_hash, key_hash FROM user_invites").fetchone()
        self.assertNotIn(self.token(d["link"]), row)
        self.assertNotIn(d["key"], row)

    def test_bad_input_is_refused(self):
        self.assertEqual(self.invite(email="nope").status_code, 400)
        self.assertEqual(self.invite(role="root").status_code, 400)
        self.assertEqual(self.invite(base_url="javascript:alert(1)").status_code, 400)
        for local in ("http://127.0.0.1:5000", "http://localhost:5000", "http://0.0.0.0:5000", "https://[::1]:5000"):
            r = self.invite(base_url=local)                       # a link only this PC can open is refused
            self.assertEqual(r.status_code, 400, local)
            self.assertIn("only works on this PC", r.get_json()["message"])
        self.assertTrue(invites.is_local_address("http://user@127.0.0.1:5000/x"))
        self.assertFalse(invites.is_local_address("http://100.109.24.111:5000"))

    def test_a_new_invite_replaces_the_old_one_for_the_same_address(self):
        old = self.invite().get_json()["link"]
        new = self.invite().get_json()["link"]
        self.assertEqual(self.client().get("/invite/" + self.token(old)).status_code, 404)
        self.assertEqual(self.client().get("/invite/" + self.token(new)).status_code, 200)

    # --- accepting --------------------------------------------------------------------------------------
    def test_user_creates_their_account_from_the_link(self):
        link = self.invite().get_json()["link"]
        self.assertEqual(self.client().get("/invite/" + self.token(link)).status_code, 200)
        r = self.accept(link)
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.users(), [("newperson", "user", "new@example.com")])
        with sqlite3.connect(A.database.DB_PATH) as db:
            h = db.execute("SELECT password_hash FROM users WHERE username='newperson'").fetchone()[0]
        self.assertTrue(check_password_hash(h, PW))

    def test_a_link_works_only_once(self):
        link = self.invite().get_json()["link"]
        self.assertEqual(self.accept(link).status_code, 302)
        self.assertEqual(self.accept(link, username="another").status_code, 404)
        self.assertEqual(len(self.users()), 1)

    def test_expired_or_cancelled_links_do_not_work(self):
        link = self.invite().get_json()["link"]
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("UPDATE user_invites SET expires_at='2000-01-01 00:00:00'")
        self.assertEqual(self.accept(link).status_code, 404)
        link2 = self.invite(email="b@example.com").get_json()["link"]
        with sqlite3.connect(A.database.DB_PATH) as db:
            iid = db.execute("SELECT id FROM user_invites WHERE email='b@example.com'").fetchone()[0]
        self.client("boss").post(f"/admin/users/invite/{iid}/revoke")
        self.assertEqual(self.accept(link2).status_code, 404)
        self.assertEqual(self.users(), [])

    def test_admin_invite_needs_its_own_key(self):
        d = self.invite(role="admin").get_json()
        self.assertEqual(self.accept(d["link"], invite_key="AAAA-BBBB-CCCC-DDDD").status_code, 403)
        self.assertEqual(self.accept(d["link"], invite_key="").status_code, 403)
        self.assertEqual(self.users(), [])
        self.assertEqual(self.accept(d["link"], invite_key=d["key"].lower().replace("-", " ")).status_code, 302)
        self.assertEqual(self.users(), [("newperson", "admin", "new@example.com")])

    def test_the_global_admin_setup_key_does_not_open_an_admin_invite(self):
        d = self.invite(role="admin").get_json()
        with mock.patch.object(auth, "admin_setup_key", return_value="ABCD-EFGH-JKLM-NPQR"):
            self.assertEqual(self.accept(d["link"], invite_key="ABCD-EFGH-JKLM-NPQR").status_code, 403)

    def test_wrong_keys_lock_the_invite_for_a_while(self):
        d = self.invite(role="admin").get_json()
        for _ in range(auth.LOGIN_MAX_PER_USER):
            self.accept(d["link"], invite_key="AAAA-BBBB-CCCC-DDDD")
        self.assertEqual(self.accept(d["link"], invite_key=d["key"]).status_code, 429)

    def test_weak_password_or_taken_username_is_refused_without_using_the_link(self):
        d = self.invite(role="admin").get_json()
        self.assertEqual(self.accept(d["link"], invite_key=d["key"], password="short", confirm_password="short").status_code, 400)
        self.assertEqual(self.accept(d["link"], invite_key=d["key"], username="boss").status_code, 400)
        self.assertEqual(self.accept(d["link"], invite_key=d["key"]).status_code, 302)       # still valid

    def test_existing_email_cannot_be_invited_again(self):
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("UPDATE users SET email='new@example.com' WHERE username='guest'")
        self.assertEqual(self.invite().status_code, 409)

    # --- email ------------------------------------------------------------------------------------------
    def test_email_carries_the_link_and_never_the_admin_key(self):
        with A.app.app_context(), sqlite3.connect(A.database.DB_PATH) as db:
            db.executemany("INSERT INTO app_settings(setting_key, setting_value) VALUES(?,?)",
                           [("smtp_host", "mail.example.com"), ("smtp_from", "security@example.com")])
        sent = []
        with mock.patch.object(invites, "send_mail", side_effect=lambda s, to, subj, body: sent.append((to, body)) or ""):
            d = self.invite(role="admin", send_email=True).get_json()
        self.assertTrue(d["emailed"])
        to, body = sent[0]
        self.assertEqual(to, "new@example.com")
        self.assertIn(d["link"], body)
        self.assertNotIn(d["key"], body)
        self.assertNotIn(d["key"].replace("-", ""), body)

    def test_email_failure_still_gives_the_link(self):
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.executemany("INSERT INTO app_settings(setting_key, setting_value) VALUES(?,?)",
                           [("smtp_host", "mail.example.com"), ("smtp_from", "security@example.com")])
        with mock.patch.object(invites, "send_mail", return_value="The email server said: refused"):
            d = self.invite(send_email=True).get_json()
        self.assertTrue(d["ok"] and not d["emailed"])
        self.assertIn("refused", d["email_error"])
        self.assertTrue(d["link"])

    def test_smtp_password_is_stored_encrypted_and_never_shown(self):
        c = self.client("boss")
        r = c.post("/admin/users/smtp", json={"host": "mail.example.com", "port": 587, "security": "starttls",
                                               "from": "security@example.com", "user": "u", "password": "s3cret-pass"})
        self.assertTrue(r.get_json()["ok"])
        with sqlite3.connect(A.database.DB_PATH) as db:
            stored = db.execute("SELECT setting_value FROM app_settings WHERE setting_key='smtp_password'").fetchone()[0]
        self.assertTrue(stored.startswith("enc1:"))
        with contextlib.redirect_stdout(io.StringIO()):
            page = c.get("/admin/settings").get_data(as_text=True)
        self.assertNotIn("s3cret-pass", page)
        self.assertNotIn(stored, page)
        c.post("/admin/users/smtp", json={"host": "mail.example.com", "port": 587, "security": "starttls",
                                            "from": "security@example.com", "user": "u", "password": ""})
        with sqlite3.connect(A.database.DB_PATH) as db:                  # empty password keeps the saved one
            self.assertEqual(db.execute("SELECT setting_value FROM app_settings WHERE setting_key='smtp_password'").fetchone()[0], stored)

    def test_settings_page_lists_pending_invitations(self):
        self.invite()
        with contextlib.redirect_stdout(io.StringIO()):
            page = self.client("boss").get("/admin/settings").get_data(as_text=True)
        self.assertIn("Pending invitations", page)
        self.assertIn("new@example.com", page)


if __name__ == "__main__":
    unittest.main()
