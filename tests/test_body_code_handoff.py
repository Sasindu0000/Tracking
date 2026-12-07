"""Unknown (U-/B-code) identity across frames and cameras: assign_body_code keeps a track's code and hands
it to the next camera only after a plausible walk.
python -m unittest tests.test_body_code_handoff -v"""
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

WALK = (3.0, 180.0)   # default walking window: min / max seconds between cameras


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


class BodyCodeHandoff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (A.database.DB_PATH, A._unknown_gallery, A.time.monotonic, A._unknown_ttl_seconds)
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        A._unknown_gallery = []
        A.BODY_TRACK_GALLERY.clear()
        A._LIVE_CODE_CAMERA.clear()
        A._unknown_ttl_seconds = 180.0
        self.old_handoff = dict(A._BODY_HANDOFF_CACHE)
        A._BODY_HANDOFF_CACHE.update(t=1e18, on=True)   # these tests exercise the hand-off: switch it ON
        self.clock = 1000.0
        A.time.monotonic = lambda: self.clock
        rng = np.random.default_rng(7)
        self.base = unit(rng.normal(size=512))
        self.rng = rng

    def tearDown(self):
        A.database.DB_PATH, A._unknown_gallery, A.time.monotonic, A._unknown_ttl_seconds = self.old
        A._BODY_HANDOFF_CACHE.clear(); A._BODY_HANDOFF_CACHE.update(self.old_handoff)
        A.BODY_TRACK_GALLERY.clear()
        A._LIVE_CODE_CAMERA.clear()
        self.tmp.cleanup()

    def like(self, sim, base=None):
        """A vector whose cosine with `base` is exactly `sim`."""
        base = self.base if base is None else base
        n = unit(self.rng.normal(size=512))
        n = unit(n - (n @ base) * base)
        return unit(sim * base + np.sqrt(1 - sim ** 2) * n)

    def assign(self, vec, cam, current=None, walk=WALK):
        with contextlib.redirect_stdout(io.StringIO()):
            code = A.assign_body_code(vec, cam, "", threshold=0.80, current_code=current, time_params=walk)
        A._LIVE_CODE_CAMERA[code] = (cam, self.clock)   # what the camera worker does every cycle
        return code

    def test_code_is_kept_on_its_track(self):
        code = self.assign(self.base, 72)
        for sim in (0.56, 0.62, 0.70):   # single frames well under the 0.80 threshold
            self.clock += 1
            self.assertEqual(self.assign(self.like(sim), 72, current=code), code)
        self.assertEqual(len(A.BODY_TRACK_GALLERY), 1)   # nothing new minted

    def test_hand_off_after_a_plausible_walk(self):
        code = self.assign(self.base, 72)
        self.clock += 157                                  # longer than the old 60 s memory
        self.assertEqual(self.assign(self.like(0.75), 73), code)

    def test_hand_off_is_off_by_default(self):
        """Clothes alone can't tell people apart between these cameras: no hand-off unless switched on."""
        A._BODY_HANDOFF_CACHE.update(t=-1e18)            # re-read the setting: the test DB has the default
        code = self.assign(self.base, 72)
        self.clock += 30
        # 0.75: a hand-off score (>= 0.70) but under the normal 0.80 match, which works on any camera
        self.assertNotEqual(self.assign(self.like(0.75), 73), code)
        self.assertFalse(A.body_handoff_on())

    def test_no_hand_off_on_an_ordinary_clothing_score(self):
        """0.53 is what two DIFFERENT people score across these cameras - it must not link them."""
        code = self.assign(self.base, 72)
        self.clock += 30
        self.assertNotEqual(self.assign(self.like(0.53), 73), code)

    def test_not_a_person_gets_no_code(self):
        """A hand / a sign (pose finds no head or shoulder) never takes a code, not even a new one."""
        code = self.assign(self.base, 72)
        self.clock += 30
        with contextlib.redirect_stdout(io.StringIO()):
            got = A.assign_body_code(self.like(0.95), 73, "", threshold=0.80, time_params=WALK, body_ok=False)
        self.assertIsNone(got)
        self.assertEqual(len(A.BODY_TRACK_GALLERY), 1)
        with contextlib.redirect_stdout(io.StringIO()):   # a track that already has its code keeps it
            kept = A.assign_body_code(self.like(0.60), 72, "", threshold=0.80, current_code=code, body_ok=False)
        self.assertEqual(kept, code)

    def test_body_check_uses_head_or_shoulders(self):
        class Pose:
            def __init__(self, conf): self.conf = conf
            def estimate_pose_from_box(self, frame, box):
                if self.conf is None:
                    return None
                k = np.zeros((17, 3), np.float32); k[5, 2] = self.conf
                return {"keypoints": k}
        old = A.pose_estimator
        try:
            for conf, want in ((0.9, True), (0.2, False), (None, False)):
                A.pose_estimator = Pose(conf)
                self.assertEqual(A._reid_body_ok(np.zeros((10, 10, 3), np.uint8), {"x1": 0, "y1": 0, "x2": 9, "y2": 9}), want)
        finally:
            A.pose_estimator = old

    def test_no_hand_off_while_still_visible_on_the_other_camera(self):
        code = self.assign(self.base, 72)
        self.clock += 1                                    # faster than the minimum walk
        self.assertNotEqual(self.assign(self.like(0.95), 73), code)

    def test_no_hand_off_after_the_walking_window(self):
        code = self.assign(self.base, 72)
        self.clock += 400
        self.assertNotEqual(self.assign(self.like(0.53), 73), code)

    def test_time_check_off_still_uses_the_default_walking_window(self):
        code = self.assign(self.base, 72)
        self.clock += 30
        self.assertNotEqual(self.assign(self.like(0.53), 73, walk=None), code)   # weak clothes: never
        self.assertEqual(self.assign(self.like(0.90), 73, walk=None), code)      # strong, 30 s walk: linked

    def test_no_cross_camera_link_outside_the_walking_window_even_for_strong_clothes(self):
        code = self.assign(self.base, 72)
        self.clock += 1200                                 # 20 min later: a new visit, not a walk
        self.assertNotEqual(self.assign(self.like(0.90), 73), code)

    def test_clothes_link_is_a_possible_match_until_a_face_confirms_it(self):
        A._CLOTHES_LINKS.clear()
        code = self.assign(self.base, 72)
        self.clock += 30
        self.assertEqual(self.assign(self.like(0.75), 73), code)
        self.assertTrue(A._clothes_linked(code, 73))
        self.assertFalse(A._clothes_linked(code, 72))                       # its own camera is not a guess
        db = sqlite3.connect(A.database.DB_PATH)
        try:
            rows = db.execute("SELECT camera_id, linked_by FROM global_person_sightings WHERE global_id=? "
                              "ORDER BY id", (code,)).fetchall()
        finally:
            db.close()
        self.assertEqual(rows, [(72, ""), (73, "clothes")])
        self.assertFalse(A._clothes_linked(code, 73, by_face=True))       # face seen there: confirmed
        self.assertFalse(A._clothes_linked(code, 73))
        A._CLOTHES_LINKS.clear()

    def test_no_hand_off_for_weak_clothes(self):
        code = self.assign(self.base, 72)
        self.clock += 30
        self.assertNotEqual(self.assign(self.like(0.30), 73), code)

    def test_two_similar_candidates_is_too_close_to_call(self):
        other = unit(self.base + 0.01 * unit(self.rng.normal(size=512)))
        a = self.assign(self.base, 72)
        b = self.assign(self.like(0.30), 74)
        A.BODY_TRACK_GALLERY[-1]["appearance"] = other       # b dressed almost the same as a
        self.clock += 30
        code = self.assign(self.like(0.75), 73)
        self.assertNotIn(code, (a, b))

    def test_only_unknown_codes_are_ever_returned(self):
        """Clothes-only identity never becomes a registered person (design rule)."""
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO people(person_id, name, status) VALUES('P001','Sasindu','Authorized')")
        code = self.assign(self.base, 72)
        self.clock += 30
        handed = self.assign(self.like(0.75), 73)
        self.assertTrue(code.startswith("B") and handed.startswith("B"))
        with sqlite3.connect(A.database.DB_PATH) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM authorized_appearance").fetchone()[0], 0)

    def test_same_camera_reentry_gets_its_code_back(self):
        code = self.assign(self.base, 72)
        self.clock += 10                                   # stepped out of view, back 10 s later
        self.assertEqual(self.assign(self.like(0.74), 72), code)   # under 0.80, above the re-entry 0.70

    def test_reentry_is_not_blocked_by_an_earlier_fragment_of_the_same_person(self):
        first = self.assign(self.base, 74)
        self.clock += 2
        with contextlib.redirect_stdout(io.StringIO()):         # tracker split her: a second code
            second = A.assign_body_code(self.like(0.70), 74, "", threshold=0.80, time_params=WALK,
                                        in_view={first})
        A._LIVE_CODE_CAMERA[second] = (74, self.clock)
        self.assertNotEqual(first, second)
        A.BODY_TRACK_GALLERY[-1]["appearance"] = self.like(0.90)  # both stored looks are her
        self.clock += 2
        self.assertIn(self.assign(self.like(0.76), 74), (first, second))   # not a third code

    def test_no_reentry_for_weak_clothes(self):
        code = self.assign(self.base, 72)
        self.clock += 10
        self.assertNotEqual(self.assign(self.like(0.55), 72), code)

    def test_no_reentry_onto_someone_still_in_view(self):
        code = self.assign(self.base, 72)
        self.clock += 1                                    # that code is on a live track right now
        self.assertNotEqual(self.assign(self.like(0.75), 72), code)

    def test_reentry_from_a_track_lost_this_cycle(self):
        """The old box of the same person is still listed (missed this cycle) - its code is free."""
        code = self.assign(self.base, 72)
        self.clock += 0.5
        with contextlib.redirect_stdout(io.StringIO()):
            again = A.assign_body_code(self.like(0.72), 72, "", threshold=0.80, time_params=WALK,
                                       in_view=A._codes_in_view([{"body_code": code, "missed": 1}]))
        self.assertEqual(again, code)

    def test_no_reentry_onto_a_track_seen_this_cycle(self):
        code = self.assign(self.base, 72)
        self.clock += 20
        with contextlib.redirect_stdout(io.StringIO()):
            other = A.assign_body_code(self.like(0.75), 72, "", threshold=0.80, time_params=WALK,
                                       in_view=A._codes_in_view([{"body_code": code, "missed": 0}]))
        self.assertNotEqual(other, code)

    def test_no_reentry_after_the_memory_time(self):
        code = self.assign(self.base, 72)
        self.clock += A.SAME_CAM_REENTRY_SECONDS + 5
        self.assertNotEqual(self.assign(self.like(0.75), 72), code)

    def test_numbering_continues_after_the_purge(self):
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO global_person_sightings(global_id, kind, camera_id) VALUES('B0041','body',72)")
            A._next_body_track_code = 1
            A._seed_next_body_code(db)                     # body_persons is empty, as after a purge
        self.assertEqual(A._next_body_track_code, 42)

    def test_u_code_refresh_uses_local_time(self):
        """unknown_faces.last_seen is local time everywhere; a UTC write looked hours old to the purge."""
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO unknown_faces(code, embedding, appearance_embedding, last_seen) "
                       "VALUES('U001', ?, ?, '2000-01-01 00:00:00')", (self.base.tobytes(), self.base.tobytes()))
        A._unknown_gallery = [{"code": "U001", "vec": self.base, "appearance": self.base}]
        self.assertEqual(self.assign(self.base, 72), "U001")
        with sqlite3.connect(A.database.DB_PATH) as db:
            stale = db.execute("SELECT last_seen < datetime('now','localtime','-60 seconds') FROM unknown_faces "
                               "WHERE code='U001'").fetchone()[0]
        self.assertEqual(stale, 0)


if __name__ == "__main__":
    unittest.main()
