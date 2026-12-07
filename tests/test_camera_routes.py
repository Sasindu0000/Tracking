"""Learned camera routes: real walking time per camera pair, used for Cross-Camera verdicts and to refuse
physically impossible cross-camera face matches.
python -m unittest tests.test_camera_routes -v"""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security import app as A  # noqa: E402

ENT, MAIN2 = 73, 77


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


class CameraRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (A.database.DB_PATH, A._unknown_gallery)
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        self.db = sqlite3.connect(A.database.DB_PATH)
        self.db.execute("INSERT INTO cameras(id, name, rtsp_url) VALUES (?, 'Entrance', ''), (?, 'Main-2', '')",
                        (ENT, MAIN2))
        self.db.commit()
        A._CAMERA_ROUTES.clear()
        A._LIVE_CODE_CAMERA.clear()
        A._unknown_gallery = []
        self.t0 = datetime.utcnow() - timedelta(hours=2)

    def tearDown(self):
        self.db.close()
        A.database.DB_PATH, A._unknown_gallery = self.old
        A._CAMERA_ROUTES.clear()
        A._LIVE_CODE_CAMERA.clear()
        self.tmp.cleanup()

    def sight(self, gid, kind, cam, t):
        self.db.execute("INSERT INTO global_person_sightings(global_id, kind, camera_id, camera_name, seen_at) "
                        "VALUES (?,?,?,?,?)", (gid, kind, cam, "", t.strftime("%Y-%m-%d %H:%M:%S")))

    def walks(self, n, gap_s, kind="known", start=0):
        """n people each seen 20 s on Entrance, then on Main-2 gap_s seconds after leaving."""
        for i in range(n):
            t = self.t0 + timedelta(minutes=start + 5 * i)
            gid = f"P{100 + start + i}" if kind == "known" else f"B{100 + start + i}"
            self.sight(gid, kind, ENT, t)
            self.sight(gid, kind, ENT, t + timedelta(seconds=20))
            self.sight(gid, kind, MAIN2, t + timedelta(seconds=20 + gap_s))
        self.db.commit()

    def learn(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return A.learn_camera_routes()

    # --- learning ---------------------------------------------------------------------------------------
    def test_walking_time_is_learned_from_face_confirmed_moves(self):
        self.walks(6, 40)
        routes = self.learn()
        r = A.camera_route(ENT, MAIN2)
        self.assertEqual(r["n"], 6)
        self.assertAlmostEqual(r["p50"], 40, delta=0.5)
        self.assertAlmostEqual(r["min"], 20, delta=0.5)          # half the fastest-ish walk
        self.assertIn((ENT, MAIN2), routes)
        self.assertEqual(self.db.execute("SELECT transits FROM camera_routes").fetchone()[0], 6)
        self.assertIsNone(A.camera_route(MAIN2, ENT))              # never walked that way

    def test_too_few_walks_or_body_only_moves_teach_nothing(self):
        self.walks(4, 40)                                           # below ROUTE_MIN_TRANSITS
        self.walks(10, 5, kind="body", start=100)                  # clothes-only B-codes are not proof
        self.learn()
        self.assertIsNone(A.camera_route(ENT, MAIN2))

    # --- Cross-Camera verdicts --------------------------------------------------------------------------
    def moves(self):
        self.db.row_factory = sqlite3.Row
        try:
            return A._cross_camera_moves(self.db, hours=24, include_later=True)
        finally:
            self.db.row_factory = None

    def test_verdict_uses_the_routes_own_walking_time(self):
        self.walks(6, 60)                                           # this staircase takes about a minute
        self.learn()
        now = datetime.utcnow()
        self.sight("U9", "unknown", ENT, now - timedelta(seconds=12))
        self.sight("U9", "unknown", MAIN2, now - timedelta(seconds=2))   # 10 s: fine for 3-180 s, not for this route
        self.db.commit()
        m = [x for x in self.moves() if x["person_id"] == "U9"][0]
        self.assertEqual(m["verdict"], "too_fast")
        self.assertIn("usually 1m 00s", m["expected"])

    def test_clothes_links_are_marked_and_never_teach_a_route(self):
        for i in range(6):                                        # 6 walks, but Main-2 only by clothes
            t = self.t0 + timedelta(minutes=5 * i)
            self.sight(f"U{200 + i}", "unknown", ENT, t)
            self.sight(f"U{200 + i}", "unknown", MAIN2, t + timedelta(seconds=30))
            self.db.execute("UPDATE global_person_sightings SET linked_by='clothes' WHERE id=last_insert_rowid()")
        self.db.commit()
        self.learn()
        self.assertIsNone(A.camera_route(ENT, MAIN2))
        self.assertTrue(all(m["link"] == "clothes" for m in self.moves()))

    def test_unlearned_route_keeps_the_settings_window(self):
        now = datetime.utcnow()
        self.sight("U9", "unknown", ENT, now - timedelta(seconds=12))
        self.sight("U9", "unknown", MAIN2, now - timedelta(seconds=2))
        self.db.commit()
        m = self.moves()[0]
        self.assertEqual((m["verdict"], m["expected"], m["link"]), ("hand_off", "", "face"))

    # --- faceless (B-code) visits: suggestions only --------------------------------------------------------
    def test_faceless_visit_lists_people_from_other_cameras_by_clothes(self):
        now = datetime.utcnow().replace(microsecond=0)
        local = lambda t: self.db.execute("SELECT datetime(?, 'localtime')", (t.strftime("%Y-%m-%d %H:%M:%S"),)).fetchone()[0]
        self.db.execute("INSERT INTO access_history(person_key, person_id, in_camera_id, in_time, in_snapshot) "
                        "VALUES('U:B0500', 'B0500', ?, ?, 'uploads/access/b.jpg')", (MAIN2, local(now)))
        self.sight("U0700", "unknown", ENT, now - timedelta(seconds=40))    # left Entrance 40 s before
        self.sight("U0701", "unknown", ENT, now - timedelta(seconds=30))
        self.sight("U0702", "unknown", ENT, now + timedelta(seconds=20))    # reached Entrance 20 s after
        self.sight("U0703", "unknown", ENT, now - timedelta(seconds=900))   # 15 min: outside the limit
        self.sight("U0704", "unknown", MAIN2, now - timedelta(seconds=10))  # same camera: not a candidate
        self.db.commit()
        rng = np.random.default_rng(9)
        base = unit(rng.normal(size=512))
        looks = {"B0500": base, "U0700": unit(base + 0.2 * unit(rng.normal(size=512))),
                 "U0701": unit(rng.normal(size=512)), "U0702": unit(base + 0.6 * unit(rng.normal(size=512)))}
        old_img, old_vec = A._nearest_move_image, A._photo_appearance
        A._nearest_move_image = lambda db, pid, cam, utc, loc: f"uploads/sightings/{pid}.jpg"
        A._photo_appearance = lambda rel: looks.get(Path(rel).stem)
        try:
            self.db.row_factory = sqlite3.Row
            v = A._faceless_visit_suggestions(self.db, 24, {"cross_cam_max_move": "300"})[0]
        finally:
            A._nearest_move_image, A._photo_appearance = old_img, old_vec
            self.db.row_factory = None
        self.assertEqual(v["person_id"], "B0500")
        got = [(c["person_id"], c["direction"]) for c in v["candidates"]]
        self.assertEqual(got, [("U0700", "from"), ("U0702", "to"), ("U0701", "from")])   # most alike clothes first
        self.assertEqual(v["candidates"][0]["gap_seconds"], 40)
        self.assertGreater(v["candidates"][0]["clothes"], 0.9)

    # --- veto on face matches ---------------------------------------------------------------------------
    def test_impossible_cross_camera_face_match_is_refused(self):
        self.walks(6, 60)
        self.learn()
        face = unit(np.random.default_rng(3).normal(size=512))
        A._unknown_gallery = [{"code": "U0001", "vec": face, "appearance": None}]
        self.db.execute("INSERT INTO unknown_faces(code, embedding) VALUES('U0001', ?)", (face.tobytes(),))
        self.db.commit()
        A._LIVE_CODE_CAMERA["U0001"] = (ENT, A.time.monotonic() - 5)       # on Entrance 5 s ago
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(A.assign_unknown_code(self.db, face, None, MAIN2, allow_new=False))
        A._LIVE_CODE_CAMERA["U0001"] = (ENT, A.time.monotonic() - 45)      # a real walk's time ago
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.assign_unknown_code(self.db, face, None, MAIN2, allow_new=False), "U0001")

    def test_without_a_learned_route_nothing_is_vetoed(self):
        face = unit(np.random.default_rng(4).normal(size=512))
        A._unknown_gallery = [{"code": "U0002", "vec": face, "appearance": None}]
        self.db.execute("INSERT INTO unknown_faces(code, embedding) VALUES('U0002', ?)", (face.tobytes(),))
        self.db.commit()
        A._LIVE_CODE_CAMERA["U0002"] = (ENT, A.time.monotonic() - 5)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.assign_unknown_code(self.db, face, None, MAIN2, allow_new=False), "U0002")


if __name__ == "__main__":
    unittest.main()
