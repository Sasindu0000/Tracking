"""Who can open what: login, admin-only pages, protected uploads, legacy data migration.
python -m unittest tests.test_routes_security -v"""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security import app as A  # noqa: E402
from smart_security import paths as P  # noqa: E402

ADMIN_PAGES = ["/admin/settings", "/admin/saved-profiles", "/admin/global-persons"]
ADMIN_POSTS = ["/admin/tracking/auto-walk/toggle", "/admin/tracking/faceless-authorized/toggle",
               "/admin/tracking/cross-camera-time/toggle"]
LOGIN_PAGES = ["/access-history", "/cross-camera", "/events", "/profile", "/api/access-history", "/api/cross-camera"]


class RoutesSecurity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.old_db = A.database.DB_PATH
        A.database.DB_PATH = str(root / "t.db")
        self.uploads = root / "uploads"
        (self.uploads / "access").mkdir(parents=True)
        (self.uploads / "access" / "a.jpg").write_bytes(b"\xff\xd8jpegdata")
        (root / "secret.txt").write_text("do not serve")
        self.patch = mock.patch.object(P, "UPLOADS_DIR", self.uploads)
        self.patch.start()
        self.keys_patch = mock.patch.object(P, "KEYS_DIR", root / "keys")   # Settings page reads the setup key
        self.keys_patch.start()
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        db = sqlite3.connect(A.database.DB_PATH)
        db.execute("INSERT INTO users(username, password_hash, role) VALUES ('boss','x','admin'),('guest','x','user')")
        db.commit()
        self.ids = dict(db.execute("SELECT username, id FROM users"))
        db.close()

    def tearDown(self):
        self.keys_patch.stop()
        self.patch.stop()
        A.database.DB_PATH = self.old_db
        self.tmp.cleanup()

    def client(self, who=None):
        c = A.app.test_client()
        if who:
            with c.session_transaction() as s:
                s["user_id"] = self.ids[who]
        return c

    def test_not_logged_in_gets_nothing(self):
        c = self.client()
        for url in LOGIN_PAGES + ADMIN_PAGES + ["/uploads/access/a.jpg"]:
            self.assertIn(c.get(url).status_code, (301, 302, 303, 401, 403), url)
        for url in ADMIN_POSTS:
            self.assertNotEqual(c.post(url, json={"enabled": True}).status_code, 200, url)

    def test_user_cannot_open_admin_pages_or_change_settings(self):
        c = self.client("guest")
        for url in LOGIN_PAGES:
            self.assertEqual(c.get(url).status_code, 200, url)
        for url in ADMIN_PAGES:
            self.assertNotEqual(c.get(url).status_code, 200, url)
        for url in ADMIN_POSTS:
            self.assertNotEqual(c.post(url, json={"enabled": False}).status_code, 200, url)

    def test_admin_can(self):
        c = self.client("boss")
        for url in LOGIN_PAGES + ADMIN_PAGES:
            self.assertEqual(c.get(url).status_code, 200, url)

    def test_uploads_are_private_and_safe(self):
        c = self.client("guest")
        r = c.get("/uploads/access/a.jpg")
        self.assertEqual((r.status_code, r.data), (200, b"\xff\xd8jpegdata"))
        r.close()   # Windows: the file can't be cleaned up while the response holds it
        self.assertEqual(c.get("/uploads/../secret.txt").status_code, 404)
        self.assertEqual(c.get("/uploads/%2e%2e/secret.txt").status_code, 404)
        self.assertEqual(c.get("/static/uploads/access/a.jpg").status_code, 404)   # no public copy any more

    def test_media_url(self):
        with A.app.test_request_context():
            self.assertEqual(A.media_url("uploads/access/a.jpg"), "/uploads/access/a.jpg")
            self.assertEqual(A.media_url("access/a.jpg"), "/uploads/access/a.jpg")
            self.assertEqual(A.media_url("\\uploads\\events\\e.mp4"), "/uploads/events/e.mp4")
            self.assertEqual(A.media_url("uploads/../keys/secret_key.txt"), "")
            self.assertEqual(A.media_url(""), "")


class LegacyMigration(unittest.TestCase):
    """Old layout (database, keys and static/uploads next to app.py) moves into instance/."""
    def test_moves_missing_never_overwrites(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "static" / "uploads" / "events").mkdir(parents=True)
            (root / "static" / "uploads" / "events" / "e.jpg").write_text("img")
            (root / "security.db").write_text("old db")
            (root / "secret_key.txt").write_text("old key")
            inst = root / "instance"
            (inst / "keys").mkdir(parents=True)
            (inst / "keys" / "secret_key.txt").write_text("new key")       # already migrated: keep
            with mock.patch.multiple(P, PROJECT_ROOT=root, INSTANCE_DIR=inst, DB_PATH=inst / "security.db",
                                     KEYS_DIR=inst / "keys", UPLOADS_DIR=inst / "uploads"):
                moved = P.migrate_legacy_layout(log=lambda *_: None)
                self.assertEqual(len(moved), 2)
                self.assertEqual((inst / "security.db").read_text(), "old db")
                self.assertEqual((inst / "uploads" / "events" / "e.jpg").read_text(), "img")
                self.assertEqual((inst / "keys" / "secret_key.txt").read_text(), "new key")
                self.assertTrue((root / "secret_key.txt").exists())        # not moved over the newer one
                self.assertEqual(P.migrate_legacy_layout(log=lambda *_: None), [])   # safe to run every start


if __name__ == "__main__":
    unittest.main()
