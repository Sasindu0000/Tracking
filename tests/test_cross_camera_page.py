"""Cross-Camera page: moves table, API and sidebar link for admin and user.
python -m unittest tests.test_cross_camera_page -v"""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security import app as A  # noqa: E402


class CrossCameraPage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = A.database.DB_PATH
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        self.db = sqlite3.connect(A.database.DB_PATH)
        self.db.executescript("""
            INSERT INTO cameras(id, name, rtsp_url, enabled) VALUES (72,'Main','x',0),(73,'back','x',0);
            INSERT INTO people(person_id, name, status) VALUES ('P001','Sasindu','Authorized');
        """)
        now = "datetime('now', '-%d seconds')"
        rows = [  # (global_id, kind, camera, seconds ago)
            ("P001", "known", 72, 600), ("P001", "known", 73, 570),    # 30 s walk: plausible
            ("U1001", "unknown", 72, 300), ("U1001", "unknown", 73, 299),   # 1 s: too fast
            ("B0001", "body", 73, 200), ("B0001", "body", 72, 20),    # 180 s boundary
            ("P001", "known", 73, 100),                                # same camera: not a move
            ("U2000", "unknown", 72, 9000), ("U2000", "unknown", 73, 5000),  # > 1 h later: new visit
            ("U3000", "unknown", 72, 1000), ("U3000", "unknown", 73, 400),   # 10 min: a "later" row
        ]
        for gid, kind, cam, ago in rows:
            self.db.execute(f"INSERT INTO global_person_sightings(global_id,kind,label,camera_id,camera_name,seen_at) "
                            f"VALUES (?,?,?,?,?,{now % ago})", (gid, kind, "", cam, "x"))
        self.db.commit()

    def tearDown(self):
        self.db.close()
        A.database.DB_PATH = self.old_db
        self.tmp.cleanup()

    def moves(self, **kw):
        self.db.row_factory = sqlite3.Row
        return A._cross_camera_moves(self.db, 24, **kw)

    def test_moves_and_verdicts(self):
        m = {x["person_id"]: x for x in self.moves()}
        self.assertEqual(set(m), {"P001", "U1001", "B0001"})          # same-camera and 1 h+ gaps are not moves
        self.assertEqual((m["P001"]["name"], m["P001"]["status"]), ("Sasindu", "Authorized"))
        self.assertEqual((m["P001"]["from_camera"], m["P001"]["to_camera"]), ("Main", "back"))
        self.assertEqual(m["P001"]["verdict"], "hand_off")
        self.assertEqual(m["U1001"]["verdict"], "too_fast")
        self.assertEqual(m["U1001"]["status"], "Unknown")
        self.assertEqual(m["B0001"]["verdict"], "hand_off")           # 180 s is still inside the window
        self.assertEqual((m["B0001"]["from_camera"], m["B0001"]["to_camera"]), ("back", "Main"))

    def test_long_gaps_hidden_unless_asked(self):
        self.assertNotIn("U3000", {x["person_id"] for x in self.moves()})
        later = {x["person_id"]: x for x in self.moves(include_later=True)}
        self.assertEqual(later["U3000"]["verdict"], "later")
        self.assertNotIn("U2000", later)                              # over an hour: still a new visit

    def test_type_filter_and_newest_first(self):
        self.assertEqual([x["person_id"] for x in self.moves(kind="known")], ["P001"])
        times = [x["time"] for x in self.moves()]
        self.assertEqual(times, sorted(times, reverse=True))

    def test_pages_and_api_for_admin_and_user(self):
        self.db.execute("INSERT INTO users(username, password_hash, role) VALUES ('boss','x','admin'),('guest','x','user')")
        self.db.commit()
        for username, role in (("boss", "admin"), ("guest", "user")):
            uid = self.db.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()[0]
            with A.app.test_client() as c:
                with c.session_transaction() as s:
                    s["user_id"] = uid
                page = c.get("/cross-camera")
                self.assertEqual(page.status_code, 200, role)
                html = page.get_data(as_text=True)
                self.assertIn("Cross-Camera", html)
                self.assertIn('href="/cross-camera"', html)             # the sidebar link is on its own page too
                api = c.get("/api/cross-camera?hours=24")
                self.assertEqual(api.status_code, 200, role)
                d = api.get_json()
                self.assertEqual(d["stats"]["total"], 3)
                self.assertEqual((d["stats"]["hand_offs"], d["stats"]["too_fast"]), (2, 1))
                self.assertEqual(c.get("/api/cross-camera?hours=junk&type=junk").status_code, 200)

    def test_login_required(self):
        with A.app.test_client() as c:
            self.assertIn(c.get("/cross-camera").status_code, (301, 302, 303, 307, 308))
            self.assertIn(c.get("/api/cross-camera").status_code, (301, 302, 303, 307, 308, 401))

    def test_sidebar_link_on_other_pages(self):
        self.db.execute("INSERT INTO users(username, password_hash, role) VALUES ('boss','x','admin'),('guest','x','user')")
        self.db.commit()
        for username in ("boss", "guest"):
            uid = self.db.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()[0]
            with A.app.test_client() as c:
                with c.session_transaction() as s:
                    s["user_id"] = uid
                self.assertIn('href="/cross-camera"', c.get("/access-history").get_data(as_text=True), username)


if __name__ == "__main__":
    unittest.main()
