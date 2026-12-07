"""One Unknown visitor = one ID in Event History, Access History and Cross-Camera.
python -m unittest tests.test_visitor_identity -v"""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security import app as A  # noqa: E402


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


class VisitorIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (A.database.DB_PATH, A._unknown_gallery, A.DATA_ROOT, A._paths.UPLOADS_DIR)
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        A.DATA_ROOT = Path(self.tmp.name)
        A._paths.UPLOADS_DIR = Path(self.tmp.name) / "uploads"
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        A._unknown_gallery = []
        A.BODY_TRACK_GALLERY.clear()
        A._last_sighting_write.clear()
        self.rng = np.random.default_rng(5)
        self.db = sqlite3.connect(A.database.DB_PATH)

    def tearDown(self):
        self.db.close()
        A.database.DB_PATH, A._unknown_gallery, A.DATA_ROOT, A._paths.UPLOADS_DIR = self.old
        A.BODY_TRACK_GALLERY.clear()
        A._last_sighting_write.clear()
        self.tmp.cleanup()

    def q(self, sql, *a):
        return self.db.execute(sql, a).fetchall()

    def face(self, size=80, score=0.8, turned=False):
        eye_y = 30.0
        nose_x = 60.0 if turned else 40.0      # nose far off the eye midpoint = side view
        return {"x1": 0, "y1": 0, "x2": size, "y2": size, "score": score, "embedding": unit(self.rng.normal(size=512)),
                "kps": [[30.0, eye_y], [50.0, eye_y], [nose_x, 45.0]]}

    # --- starting a new ID only from a clear face ---------------------------------------------------------
    def test_only_a_clear_face_starts_a_new_id(self):
        self.assertTrue(A.face_good_for_new_code(self.face()))
        self.assertFalse(A.face_good_for_new_code(self.face(size=24)))        # far away
        self.assertFalse(A.face_good_for_new_code(self.face(score=0.4)))      # unsure detection
        self.assertFalse(A.face_good_for_new_code(self.face(turned=True)))    # side view
        self.assertFalse(A.face_good_for_new_code(dict(self.face(), embedding=None)))

    def test_poor_face_joins_a_known_visitor_but_never_starts_one(self):
        v = unit(self.rng.normal(size=512))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(A.assign_unknown_code(self.db, v, allow_new=False))
            self.assertEqual(self.q("SELECT COUNT(*) FROM unknown_faces")[0][0], 0)
            code = A.assign_unknown_code(self.db, v, allow_new=True)
            again = A.assign_unknown_code(self.db, unit(v + 0.3 * unit(self.rng.normal(size=512))), allow_new=False)
        self.assertEqual(again, code)

    def _reentry_setup(self):
        A._LIVE_CODE_CAMERA.clear()
        face, clothes = unit(self.rng.normal(size=512)), unit(self.rng.normal(size=512))
        A._unknown_gallery = [{"code": "U0001", "vec": face, "appearance": clothes}]
        self.db.execute("INSERT INTO unknown_faces(code, embedding) VALUES('U0001', ?)", (face.tobytes(),))
        A._LIVE_CODE_CAMERA["U0001"] = (73, A.time.monotonic() - 10)   # left Entrance's view 10 s ago
        return face, clothes

    def like(self, base, sim):
        n = unit(self.rng.normal(size=base.size))
        n = unit(n - (n @ base) * base)
        return unit(sim * base + np.sqrt(1 - sim ** 2) * n)

    @unittest.skipIf(A.cross_cam_reid is None, "cross_cam_reid not available")
    def test_side_face_back_on_the_same_camera_keeps_its_id_by_clothes(self):
        face, clothes = self._reentry_setup()
        with contextlib.redirect_stdout(io.StringIO()):
            got = A.assign_unknown_code(self.db, self.like(face, 0.25), self.like(clothes, 0.88), 73, allow_new=False)
        self.assertEqual(got, "U0001")
        A._LIVE_CODE_CAMERA.clear()

    @unittest.skipIf(A.cross_cam_reid is None, "cross_cam_reid not available")
    def test_clothes_never_override_a_contradicting_face_or_another_camera(self):
        face, clothes = self._reentry_setup()
        with contextlib.redirect_stdout(io.StringIO()):
            other_face = A.assign_unknown_code(self.db, self.like(face, 0.02), self.like(clothes, 0.95), 73, allow_new=False)
            # 0.85: enough for the same-camera rule, below the ordinary face+clothes blend
            other_cam = A.assign_unknown_code(self.db, self.like(face, 0.25), self.like(clothes, 0.85), 75, allow_new=False)
            weak = A.assign_unknown_code(self.db, self.like(face, 0.25), self.like(clothes, 0.70), 73, allow_new=False)
            in_view = A.assign_unknown_code(self.db, self.like(face, 0.25), self.like(clothes, 0.85), 73,
                                            allow_new=False, in_view={"U0001"})
        self.assertEqual((other_face, other_cam, weak, in_view), (None, None, None, None))
        A._LIVE_CODE_CAMERA.clear()

    # --- cross-camera accuracy (2026-12-07) -------------------------------------------------------------------
    def _visitors(self, *codes, live=None):
        A._LIVE_CODE_CAMERA.clear()
        out = {}
        for code in codes:
            face, clothes = unit(self.rng.normal(size=512)), unit(self.rng.normal(size=512))
            A._unknown_gallery.append({"code": code, "vec": face, "appearance": clothes})
            self.db.execute("INSERT INTO unknown_faces(code, embedding) VALUES(?, ?)", (code, face.tobytes()))
            out[code] = (face, clothes)
        for code, (cam, ago) in (live or {}).items():
            A._LIVE_CODE_CAMERA[code] = (cam, A.time.monotonic() - ago)
        return out

    def assign(self, *a, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            return A.assign_unknown_code(self.db, *a, allow_new=False, **kw)

    @unittest.skipIf(A.cross_cam_reid is None, "cross_cam_reid not available")
    def test_clothes_do_not_lift_a_weak_face_on_another_camera(self):
        v = self._visitors("U0001", live={"U0001": (73, 30)})          # last seen on Entrance 30 s ago
        face, clothes = v["U0001"]
        probe = (self.like(face, 0.38), self.like(clothes, 0.95))      # stranger-level face, very alike clothes
        self.assertIsNone(self.assign(*probe, 77))                     # Main-2: the face alone decides -> no
        self.assertEqual(self.assign(*probe, 73), "U0001")             # Entrance itself: clothes may help
        A._LIVE_CODE_CAMERA.clear()

    def test_a_visitor_live_on_another_camera_is_not_taken(self):
        v = self._visitors("U0001", live={"U0001": (73, 1)})           # on Entrance's live track 1 s ago
        self.assertIsNone(self.assign(self.like(v["U0001"][0], 0.60), None, 77))
        A._LIVE_CODE_CAMERA["U0001"] = (73, A.time.monotonic() - 30)   # left 30 s ago: a real walk
        self.assertEqual(self.assign(self.like(v["U0001"][0], 0.60), None, 77), "U0001")
        A._LIVE_CODE_CAMERA.clear()

    def test_two_visitors_too_close_to_call_take_neither(self):
        v = self._visitors("U0001", "U0002")
        a, b = v["U0001"][0], v["U0002"][0]
        probe = unit(0.5 * a + 0.48 * b + 0.72 * unit(self.rng.normal(size=512)))   # ~0.50 vs ~0.48
        self.assertIsNone(self.assign(probe, None, 77))
        self.assertEqual(self.assign(self.like(a, 0.55), None, 77), "U0001")        # a clear lead is fine

    def test_two_ids_of_the_same_person_are_not_a_tie(self):
        face = unit(self.rng.normal(size=512))
        A._LIVE_CODE_CAMERA.clear()
        for code, vec in (("U0001", face), ("U0002", self.like(face, 0.80))):     # one person, two codes
            A._unknown_gallery.append({"code": code, "vec": vec, "appearance": None})
            self.db.execute("INSERT INTO unknown_faces(code, embedding) VALUES(?, ?)", (code, vec.tobytes()))
        self.assertIn(self.assign(self.like(face, 0.60), None, 77), ("U0001", "U0002"))

    def test_a_borderline_match_does_not_change_the_saved_face(self):
        v = self._visitors("U0001")
        saved = v["U0001"][0].copy()
        self.assertEqual(self.assign(self.like(saved, 0.44), None, 77), "U0001")
        self.assertTrue(np.allclose(A._unknown_gallery[0]["vec"], saved))           # 0.44 < 0.50: not learned
        self.assertEqual(self.assign(self.like(saved, 0.70), None, 77), "U0001")
        self.assertFalse(np.allclose(A._unknown_gallery[0]["vec"], saved))          # a strong match is

    # --- one ID everywhere ---------------------------------------------------------------------------------
    def test_body_code_records_become_the_face_code(self):
        self.db.execute("INSERT INTO events(person_name,camera_name,status,event_time,person_id,camera_id) "
                        "VALUES('Unknown','Entrance','Unknown',datetime('now','localtime','-1 minutes'),'B0007',73)")
        self.db.execute("INSERT INTO events(person_name,camera_name,status,event_time,person_id,camera_id) "
                        "VALUES('Unknown','Entrance','Unknown',datetime('now','localtime','-2 hours'),'B0007',73)")
        self.db.execute("INSERT INTO access_history(person_key,person_id,in_camera_id,in_time) "
                        "VALUES('U:B0007','B0007',73,datetime('now','localtime','-1 minutes'))")
        self.db.execute("INSERT INTO global_person_sightings(global_id,kind,camera_id) VALUES('B0007','body',75)")
        self.db.execute("INSERT INTO sighting_snapshots(code,camera_id,image) VALUES('B0007',75,'x.jpg')")
        self.db.commit()
        A.BODY_TRACK_GALLERY.append({"code": "B0007", "appearance": unit(np.ones(4)), "last_seen": 0, "camera_id": 75})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.merge_visitor_code("B0007", "U0042"), 3)
        self.assertEqual(sorted(r[0] for r in self.q("SELECT person_id FROM events")), ["B0007", "U0042"])  # old one kept
        self.assertEqual(self.q("SELECT person_key, person_id FROM access_history"), [("U:U0042", "U0042")])
        self.assertEqual(self.q("SELECT global_id, kind FROM global_person_sightings"), [("U0042", "unknown")])
        self.assertEqual(self.q("SELECT code FROM sighting_snapshots"), [("U0042",)])
        self.assertEqual(A.BODY_TRACK_GALLERY, [])

    def test_unknown_code_that_was_a_registered_person_moves_to_them(self):
        """Live 2026-12-02: Blocked P003 seen at an angle (face 0.40 < 0.42) was logged 14 times as U2146."""
        face = unit(self.rng.normal(size=512))
        A._unknown_gallery = [{"code": "U2146", "vec": face, "appearance": None}]
        self.db.execute("INSERT INTO unknown_faces(code, embedding) VALUES('U2146', ?)", (face.tobytes(),))
        self.db.execute("INSERT INTO events(person_name,camera_name,status,event_time,person_id,camera_id) "
                        "VALUES('Unknown','Entrance','Unknown',datetime('now','localtime','-2 minutes'),'U2146',73)")
        self.db.execute("INSERT INTO events(person_name,camera_name,status,event_time,person_id,camera_id) "
                        "VALUES('Unknown','Entrance','Unknown',datetime('now','localtime','-3 hours'),'U2146',73)")
        self.db.execute("INSERT INTO access_history(person_key,person_id,in_camera_id,in_time) "
                        "VALUES('U:U2146','U2146',73,datetime('now','localtime','-2 minutes'))")
        self.db.execute("INSERT INTO global_person_sightings(global_id,kind,camera_id) VALUES('U2146','unknown',73)")
        self.db.commit()
        with contextlib.redirect_stdout(io.StringIO()):
            since = self.q("SELECT datetime('now','localtime','-5 minutes')")[0][0]   # created on this track then
            self.assertEqual(A.retire_visitor_code("U2146", "P003", "Tharindu", since), 3)
        self.assertEqual(sorted(self.q("SELECT person_id, status FROM events")),
                         [("P003", "Candidate"), ("U2146", "Unknown")])          # only the recent one moves
        self.assertEqual(self.q("SELECT person_key, person_type, in_candidate, out_candidate FROM access_history"),
                         [("P:P003", "Candidate", 1, 0)])
        self.assertEqual(self.q("SELECT global_id, kind FROM global_person_sightings"), [("P003", "known")])
        self.assertEqual(self.q("SELECT COUNT(*) FROM unknown_faces")[0][0], 0)
        self.assertEqual(A._unknown_gallery, [])                                   # can't catch their face again

    def test_retire_only_takes_unknown_face_codes_made_on_the_track(self):
        self.assertEqual(A.retire_visitor_code("B0001", "P003", "x", "2026-01-01 00:00:00"), 0)
        self.assertEqual(A.retire_visitor_code("U0001", "", "x", "2026-01-01 00:00:00"), 0)
        # A code the track only JOINED has no creation time on it: nothing of it is ever moved.
        self.db.execute("INSERT INTO events(person_name,camera_name,status,event_time,person_id) "
                        "VALUES('Unknown','c','Unknown',datetime('now','localtime'),'U2124')")
        self.db.commit()
        self.assertEqual(A.retire_visitor_code("U2124", "P001", "Sasindu", None), 0)
        self.assertEqual(self.q("SELECT person_id FROM events"), [("U2124",)])

    def test_merge_is_only_body_to_face(self):
        self.assertEqual(A.merge_visitor_code("U0001", "U0002"), 0)
        self.assertEqual(A.merge_visitor_code("B0001", "B0002"), 0)
        self.assertEqual(A.merge_visitor_code("B0001", "B0001"), 0)


if __name__ == "__main__":
    unittest.main()
