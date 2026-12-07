"""Access History: one Unknown visitor = one visit, even when the entry and the exit crossing got different
U-/B-codes (face turned away on the way out), and the Cross-Camera page follows that visitor.
python -m unittest tests.test_access_unknown_pairing -v"""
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


@unittest.skipIf(A.cross_cam_reid is None, "cross_cam_reid not available")
class UnknownVisitPairing(unittest.TestCase):
    ENTRANCE, MAIN2 = 73, 75

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (A.database.DB_PATH, A._unknown_gallery)
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        A._unknown_gallery = []
        A.BODY_TRACK_GALLERY.clear()
        A._LIVE_CODE_CAMERA.clear()
        A._last_sighting_write.clear()
        self.rng = np.random.default_rng(11)
        self.base = unit(self.rng.normal(size=512))

    def tearDown(self):
        A.database.DB_PATH, A._unknown_gallery = self.old
        A.BODY_TRACK_GALLERY.clear()
        A._LIVE_CODE_CAMERA.clear()
        A._last_sighting_write.clear()
        self.tmp.cleanup()

    def like(self, sim, base=None):
        base = self.base if base is None else base
        n = unit(self.rng.normal(size=512))
        n = unit(n - (n @ base) * base)
        return unit(sim * base + np.sqrt(1 - sim ** 2) * n)

    def cross(self, direction, cam, track, at):
        with contextlib.redirect_stdout(io.StringIO()):
            return A.record_access_history(cam, f"Cam{cam}", direction, track, at=at, snapshot="")

    def rows(self):
        with sqlite3.connect(A.database.DB_PATH) as db:
            return db.execute("SELECT person_id, in_camera_id, in_time, out_camera_id, out_time, in_appearance "
                              "FROM access_history ORDER BY id").fetchall()

    # --- the reported case -------------------------------------------------------------------------------
    def test_screenshot_case_in_and_out_through_entrance_is_one_visit(self):
        """IN 15:35:10 (face seen) and OUT 15:37:26 (back turned, new code) on Entrance: clothes 0.84."""
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1504", "appearance": self.base}, "2026-11-30 15:35:10")
        out = {"unknown_code": "B1514", "appearance": self.like(0.84)}
        self.cross("OUT", self.ENTRANCE, out, "2026-11-30 15:37:26")
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        pid, in_cam, in_t, out_cam, out_t, vec = rows[0]
        self.assertEqual((pid, in_cam, out_cam, out_t), ("B1504", 73, 73, "2026-11-30 15:37:26"))
        self.assertIsNone(vec)                      # vector dropped once the visit is closed
        self.assertEqual(out["unknown_code"], "B1504")   # the exiting track now carries the visit's code

    def test_other_person_leaving_does_not_close_the_visit(self):
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2026-11-30 10:00:00")
        self.cross("OUT", self.ENTRANCE, {"unknown_code": "B2", "appearance": self.like(0.60)}, "2026-11-30 10:02:00")
        self.assertEqual(len(self.rows()), 2)       # stays Inside + an Exit Only for the other person

    def test_two_lookalike_open_visits_are_too_close_to_call(self):
        twin = unit(self.base + 0.02 * unit(self.rng.normal(size=512)))
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2026-11-30 10:00:00")
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B2", "appearance": twin}, "2026-11-30 10:00:30")
        self.cross("OUT", self.ENTRANCE, {"unknown_code": "B3", "appearance": self.like(0.85)}, "2026-11-30 10:02:00")
        self.assertEqual([r[4] for r in self.rows()], [None, None, "2026-11-30 10:02:00"])

    def test_never_paired_by_clothes_across_cameras(self):
        """Across cameras the same man scored 0.31-0.51 and a stranger 0.74: clothes can't decide there."""
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2026-11-30 10:00:00")
        self.cross("OUT", self.MAIN2, {"unknown_code": "B2", "appearance": self.like(0.95)}, "2026-11-30 10:02:00")
        self.assertEqual(len(self.rows()), 2)

    def test_weak_same_camera_match_is_not_paired(self):
        """0.78 - what a crowded doorway gave a woman IN vs a child OUT - stays two rows."""
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2026-11-30 10:00:00")
        self.cross("OUT", self.ENTRANCE, {"unknown_code": "B2", "appearance": self.like(0.78)}, "2026-11-30 10:00:21")
        self.assertEqual(len(self.rows()), 2)

    def _with_model(self, key):
        old = A._osnet_applied
        A._osnet_applied = key
        self.addCleanup(setattr, A, "_osnet_applied", old)

    def test_msmt17_pairs_a_typical_same_person_walk(self):
        """Face-labelled walks on this site: same person, same camera, median 0.87 (MSMT17)."""
        self._with_model("msmt17")
        self.assertEqual(A.access_unknown_pair_sim(), 0.80)
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2026-11-30 15:35:10")
        self.cross("OUT", self.ENTRANCE, {"unknown_code": "B2", "appearance": self.like(0.87)}, "2026-11-30 15:37:26")
        self.assertEqual(len(self.rows()), 1)

    def test_msmt17_rejects_a_stranger_at_the_90th_percentile(self):
        """Different people, same camera: 90% score below 0.74 - must not close someone else's visit."""
        self._with_model("msmt17")
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2026-11-30 10:42:28")
        self.cross("OUT", self.ENTRANCE, {"unknown_code": "B2", "appearance": self.like(0.74)}, "2026-11-30 10:42:49")
        self.assertEqual(len(self.rows()), 2)

    def test_imagenet_keeps_its_own_threshold(self):
        self._with_model("imagenet")
        self.assertEqual(A.access_unknown_pair_sim(), 0.80)
        self._with_model("some-future-model")
        self.assertEqual(A.access_unknown_pair_sim(), 0.80)   # unknown model: the strict value

    # --- hovering on the line --------------------------------------------------------------------------
    def test_back_in_within_seconds_reopens_the_visit(self):
        """Live 2026-12-02: OUT 12:07:55, IN :56, OUT :57 (umbrella on the line) was two visits."""
        tr = {"unknown_code": "U2150"}
        self.cross("IN", self.ENTRANCE, tr, "2026-12-02 12:07:39")
        self.cross("OUT", self.ENTRANCE, tr, "2026-12-02 12:07:55")
        self.cross("IN", self.ENTRANCE, tr, "2026-12-02 12:07:56")
        self.assertEqual([r[2:5] for r in self.rows()], [("2026-12-02 12:07:39", None, None)])   # inside again
        self.cross("OUT", self.ENTRANCE, tr, "2026-12-02 12:07:57")
        self.assertEqual([r[2:5] for r in self.rows()],
                         [("2026-12-02 12:07:39", self.ENTRANCE, "2026-12-02 12:07:57")])

    def test_coming_back_later_is_a_new_visit(self):
        tr = {"unknown_code": "U2150"}
        self.cross("IN", self.ENTRANCE, tr, "2026-12-02 12:00:00")
        self.cross("OUT", self.ENTRANCE, tr, "2026-12-02 12:05:00")
        self.cross("IN", self.ENTRANCE, tr, "2026-12-02 12:05:10")
        self.assertEqual(len(self.rows()), 2)

    def test_quick_in_through_another_door_is_a_new_visit(self):
        tr = {"unknown_code": "U2150"}
        self.cross("IN", self.ENTRANCE, tr, "2026-12-02 12:00:00")
        self.cross("OUT", self.ENTRANCE, tr, "2026-12-02 12:05:00")
        self.cross("IN", self.MAIN2, tr, "2026-12-02 12:05:01")
        self.assertEqual(len(self.rows()), 2)

    def test_visit_without_a_live_vector_is_not_paired_live(self):
        self.cross("IN", self.ENTRANCE, {"unknown_code": "U9"}, "2026-11-30 10:00:00")   # no clothing vector
        self.cross("OUT", self.ENTRANCE, {"unknown_code": "B2", "appearance": self.like(0.9)}, "2026-11-30 10:02:00")
        self.assertEqual(len(self.rows()), 2)

    def test_someone_still_in_view_is_not_the_one_leaving(self):
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2026-11-30 10:00:00")
        A._LIVE_CODE_CAMERA["B1"] = (self.ENTRANCE, A.time.monotonic())
        self.cross("OUT", self.ENTRANCE, {"unknown_code": "B2", "appearance": self.like(0.9)}, "2026-11-30 10:02:00")
        self.assertIsNone(self.rows()[0][4])

    def test_old_open_visit_is_not_paired_by_clothes(self):
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2026-11-30 05:00:00")
        self.cross("OUT", self.ENTRANCE, {"unknown_code": "B2", "appearance": self.like(0.9)}, "2026-11-30 10:00:00")
        self.assertIsNone(self.rows()[0][4])

    def test_registered_person_never_takes_an_unknown_visit(self):
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO people(person_id, name, status) VALUES('P001','Sasindu','Authorized')")
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2026-11-30 10:00:00")
        self.cross("OUT", self.ENTRANCE, {"recognized_id": "P001", "recognized_name": "Sasindu",
                                          "recognized_status": "Authorized", "appearance": self.like(0.95)},
                   "2026-11-30 10:02:00")
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0][4])
        self.assertIsNone(rows[1][5])               # no clothing vector stored for a registered person

    # --- codes for faceless crossings ---------------------------------------------------------------------
    def test_faceless_crossing_gets_a_body_code_not_an_empty_u_code(self):
        tr = {"appearance": self.base}
        self.cross("IN", self.ENTRANCE, tr, "2026-11-30 10:00:00")
        self.assertTrue(tr["unknown_code"].startswith("B"))
        with sqlite3.connect(A.database.DB_PATH) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM unknown_faces").fetchone()[0], 0)
            self.assertIsNotNone(db.execute("SELECT in_appearance FROM access_history").fetchone()[0])

    def test_face_code_takes_over_an_open_body_code_visit(self):
        tr = {"unknown_code": "B7", "appearance": self.base}
        rid = self.cross("IN", self.ENTRANCE, tr, "2026-11-30 10:00:00")
        self.assertTrue(A.rekey_open_access_visit(rid, "U0042"))
        self.cross("OUT", self.ENTRANCE, {"unknown_code": "U0042"}, "2026-11-30 10:01:00")
        self.assertEqual(self.rows()[0][0], "U0042")
        self.assertEqual(self.rows()[0][4], "2026-11-30 10:01:00")

    # --- Cross-Camera ---------------------------------------------------------------------------------------
    def _body_on_main2(self):
        A.BODY_TRACK_GALLERY.append({"code": "B0005", "appearance": self.base,
                                     "last_seen": A.time.monotonic(), "camera_id": self.MAIN2})
        A._LIVE_CODE_CAMERA["B0005"] = (self.MAIN2, A.time.monotonic() - 20)
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO global_person_sightings(global_id, kind, camera_id, camera_name, seen_at) "
                       "VALUES('B0005','body',?, 'Main-2', datetime('now','-20 seconds'))", (self.MAIN2,))

    def _handoff(self, on):
        old = dict(A._BODY_HANDOFF_CACHE)
        A._BODY_HANDOFF_CACHE.update(t=1e18, on=on)
        self.addCleanup(lambda: (A._BODY_HANDOFF_CACHE.clear(), A._BODY_HANDOFF_CACHE.update(old)))

    def test_faceless_person_is_not_linked_to_another_camera_by_clothes_by_default(self):
        """Live 2026-12-02: a woman on Main-2 (back turned) took the U-code of a man who had just left
        Entrance - clothes can't tell people apart between these cameras."""
        self._handoff(False)
        self._body_on_main2()
        tr = {"appearance": self.like(0.90), "_body_threshold": 0.80}
        self.cross("OUT", self.ENTRANCE, tr, "2026-11-30 10:02:00")
        self.assertNotEqual(tr["unknown_code"], "B0005")

    def test_with_the_setting_on_clothes_carry_the_code_to_the_next_camera(self):
        self._handoff(True)
        self._body_on_main2()
        tr = {"appearance": self.like(0.90), "_body_threshold": 0.80}
        self.cross("OUT", self.ENTRANCE, tr, "2026-11-30 10:02:00")
        self.assertEqual(tr["unknown_code"], "B0005")
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.row_factory = sqlite3.Row
            moves = A._cross_camera_moves(db, hours=24)
        self.assertEqual([(m["person_id"], m["from_camera"], m["to_camera"]) for m in moves],
                         [("B0005", "Main-2", "Cam73")])

    def test_same_camera_body_match_still_works_with_the_setting_off(self):
        self._handoff(False)
        A.BODY_TRACK_GALLERY.append({"code": "B0006", "appearance": self.base,
                                     "last_seen": A.time.monotonic(), "camera_id": self.ENTRANCE})
        A._LIVE_CODE_CAMERA["B0006"] = (self.ENTRANCE, A.time.monotonic() - 20)
        tr = {"appearance": self.like(0.90), "_body_threshold": 0.80}
        self.cross("OUT", self.ENTRANCE, tr, "2026-11-30 10:02:00")
        self.assertEqual(tr["unknown_code"], "B0006")

    # --- clean-up of rows written before the fix ------------------------------------------------------------
    def test_repair_proposes_from_photos_then_merges_only_what_is_applied(self):
        looks = {"in.jpg": self.base, "out.jpg": self.like(0.84), "her.jpg": self.like(0.40)}
        old_snap = A._snapshot_appearance
        A._snapshot_appearance = lambda p: looks.get(p)
        try:
            with sqlite3.connect(A.database.DB_PATH) as db:
                db.execute("INSERT INTO access_history(person_key,person_id,in_camera_id,in_camera_name,in_time,in_snapshot)"
                           " VALUES('U:U1826','U1826',73,'Entrance','2026-11-30 15:35:10','in.jpg')")
                db.execute("INSERT INTO access_history(person_key,person_id,out_camera_id,out_camera_name,out_time,out_snapshot)"
                           " VALUES('U:U1827','U1827',75,'Main-2','2026-11-30 15:36:59','her.jpg')")
                db.execute("INSERT INTO access_history(person_key,person_id,out_camera_id,out_camera_name,out_time,out_snapshot)"
                           " VALUES('U:U1828','U1828',73,'Entrance','2026-11-30 15:37:26','out.jpg')")
            proposals = A.propose_unknown_access_pairs("2026-11-30", "2026-11-30")
        finally:
            A._snapshot_appearance = old_snap
        self.assertEqual([p[:2] for p in proposals], [(1, 3)])
        self.assertEqual(len(self.rows()), 3)                  # proposing changes nothing
        self.assertTrue(A.merge_unknown_access_pair(1, 3))
        self.assertFalse(A.merge_unknown_access_pair(1, 2))    # already closed: refused
        with sqlite3.connect(A.database.DB_PATH) as db:
            rows = db.execute("SELECT person_id, in_time, out_time, out_snapshot FROM access_history ORDER BY id").fetchall()
        self.assertEqual(rows, [("U1826", "2026-11-30 15:35:10", "2026-11-30 15:37:26", "out.jpg"),
                                ("U1827", None, "2026-11-30 15:36:59", "her.jpg")])

    def test_purge_clears_clothing_vectors_of_closed_or_old_visits(self):
        self.cross("IN", self.ENTRANCE, {"unknown_code": "B1", "appearance": self.base}, "2000-01-01 10:00:00")
        with contextlib.redirect_stdout(io.StringIO()):
            A.purge_unknown_data()
        self.assertIsNone(self.rows()[0][5])


if __name__ == "__main__":
    unittest.main()
