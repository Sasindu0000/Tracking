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

    def test_long_gaps_follow_the_maximum_time(self):
        self.assertNotIn("U3000", {x["person_id"] for x in self.moves(include_later=True)})   # 10 min > 5 min default
        ten = {x["person_id"]: x for x in self.moves(settings={"cross_cam_max_move": "600"})}
        self.assertEqual(ten["U3000"]["verdict"], "hand_off")         # inside a 10 min limit: a normal move
        self.assertNotIn("U2000", ten)                                # over an hour: still a new visit

    def test_maximum_time_between_cameras_setting(self):
        later = lambda mm: {x["person_id"] for x in self.moves(include_later=True,
                                                                settings={"cross_cam_max_move": mm})}
        self.assertIn("U3000", later("600"))                          # 10 min gap, 10 min limit: counted
        self.assertNotIn("U3000", later("300"))                       # 5 min limit: never counted, even with the box
        self.assertIn("B0001", later("300"))                          # its 3 min walk still is
        self.assertNotIn("B0001", later("120"))
        self.assertNotIn("U2000", later("1800"))                      # over an hour: out at every choice
        self.assertEqual(A.cross_cam_max_move({"cross_cam_max_move": "7"}), A.CROSS_CAM_MAX_MOVE_DEFAULT)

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

    def test_delete_moves_admin_only(self):
        self.db.execute("INSERT INTO users(username, password_hash, role) VALUES ('boss','x','admin'),('guest','x','user')")
        self.db.commit()
        uid = lambda n: self.db.execute("SELECT id FROM users WHERE username=?", (n,)).fetchone()[0]
        count = lambda: self.db.execute("SELECT COUNT(*) FROM global_person_sightings").fetchone()[0]
        total = count()
        with A.app.test_client() as c, contextlib.redirect_stdout(io.StringIO()):
            with c.session_transaction() as s:
                s["user_id"] = uid("guest")
            r = c.post("/admin/cross-camera/delete", json={"mode": "all"})
            self.assertNotEqual(r.status_code, 200)                      # users cannot delete
            self.assertEqual(count(), total)
            with c.session_transaction() as s:
                s["user_id"] = uid("boss")
            move_id = c.get("/api/cross-camera").get_json()["moves"][0]["id"]
            r = c.post("/admin/cross-camera/delete", json={"mode": "ids", "ids": [move_id], "dry_run": True})
            self.assertEqual(r.get_json()["count"], 1)
            self.assertEqual(count(), total)                              # dry run deletes nothing
            r = c.post("/admin/cross-camera/delete", json={"mode": "ids", "ids": [move_id]})
            self.assertEqual(r.get_json()["deleted"], 1)
            self.assertEqual(count(), total - 1)
            self.assertEqual(c.post("/admin/cross-camera/delete", json={"mode": "ids", "ids": []}).status_code, 400)
            self.assertEqual(c.post("/admin/cross-camera/delete", json={"mode": "all"}).get_json()["deleted"], total - 1)
            self.assertEqual(count(), 0)

    def test_sighting_photos_shown_and_deleted(self):
        import numpy as np
        from pathlib import Path as _P
        old = (A._paths.UPLOADS_DIR, A.DATA_ROOT)
        A._paths.UPLOADS_DIR, A.DATA_ROOT = _P(self.tmp.name) / "uploads", _P(self.tmp.name)
        try:
            A._last_snapshot.clear()
            frame = np.full((400, 300, 3), 128, np.uint8)
            box = {"x1": 50, "y1": 40, "x2": 150, "y2": 380}
            A.save_sighting_snapshot(73, "B0001", box, frame)
            A.save_sighting_snapshot(73, "B0001", box, frame)          # throttled: still one photo
            A.save_sighting_snapshot(72, "B0001", box, frame)
            self.db.execute("UPDATE sighting_snapshots SET taken_at = datetime('now', '-200 seconds') WHERE camera_id = 73")
            self.db.execute("UPDATE sighting_snapshots SET taken_at = datetime('now', '-20 seconds') WHERE camera_id = 72")
            self.db.commit()
            self.assertEqual(self.db.execute("SELECT COUNT(*) FROM sighting_snapshots").fetchone()[0], 2)
            m = {x["person_id"]: x for x in self.moves()}["B0001"]       # B0001: cam 73 -> cam 72
            self.assertTrue(m["from_image"].startswith("uploads/sightings/B0001_73_"))
            self.assertTrue(m["to_image"].startswith("uploads/sightings/B0001_72_"))
            self.assertTrue((_P(self.tmp.name) / m["to_image"]).is_file())
            self.db.execute("INSERT INTO users(username, password_hash, role) VALUES ('boss','x','admin')")
            self.db.commit()
            uid = self.db.execute("SELECT id FROM users WHERE username='boss'").fetchone()[0]
            with A.app.test_client() as c, contextlib.redirect_stdout(io.StringIO()):
                with c.session_transaction() as sess:
                    sess["user_id"] = uid
                r = c.post("/admin/cross-camera/delete", json={"mode": "ids", "ids": [m["id"]]}).get_json()
            self.assertEqual(r["photos_deleted"], 1)                     # that record's own photo, on cam 72
            self.assertFalse((_P(self.tmp.name) / m["to_image"]).is_file())
            self.assertTrue((_P(self.tmp.name) / m["from_image"]).is_file())
        finally:
            A._paths.UPLOADS_DIR, A.DATA_ROOT = old


if __name__ == "__main__":
    unittest.main()
