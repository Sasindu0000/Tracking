"""Camera-to-camera walking-time check for faceless bodies.   python -m unittest tests.test_cross_camera_time -v"""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security import app as A  # noqa: E402
from smart_security.reid import global_id_manager as G  # noqa: E402


class HandoffContext(unittest.TestCase):
    def setUp(self):
        G._presence.clear()
        G.note_presence("P001", 72, now=100.0)

    def ctx(self, cam, now, **kw):
        return G.handoff_context("P001", cam, now=now, **kw)["state"]

    def test_states(self):
        self.assertEqual(self.ctx(73, 101), "elsewhere_now")      # 1 s later on another camera: impossible
        self.assertEqual(self.ctx(73, 112), "hand_off")           # a plausible walk
        self.assertEqual(self.ctx(73, 400), "unseen")             # too long ago
        self.assertEqual(self.ctx(72, 150), "here")
        self.assertEqual(self.ctx(73, 101, min_transit=0), "hand_off")  # overlapping cameras: no minimum

    def test_seen_on_both_cameras_is_not_vetoed(self):
        G.note_presence("P001", 73, now=100.5)                    # an overlapping view: really on both
        self.assertEqual(self.ctx(73, 101), "here")

    def test_unknown_person_has_no_context(self):
        self.assertEqual(G.handoff_context("P999", 73, now=5.0)["state"], "unseen")


class Params(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(A._cross_cam_time_params({}), (3.0, 300.0))
        self.assertIsNone(A._cross_cam_time_params({"cross_cam_time_check": "0"}))
        self.assertEqual(A._cross_cam_time_params({"cross_cam_min_transit": "0", "cross_cam_max_move": "600"}), (0.0, 600.0))
        self.assertEqual(A._cross_cam_time_params({"cross_cam_max_move": "30"}), (3.0, 30.0))
        self.assertEqual(A._cross_cam_time_params({"cross_cam_min_transit": "junk"}), (3.0, 300.0))

    def test_apply(self):
        need, veto, note = A._apply_time_context(0.90, {"state": "hand_off", "from_camera_id": 72, "gap": 12.0})
        self.assertAlmostEqual(need, 0.90 - A.CROSS_CAM_HANDOFF_BONUS)
        self.assertFalse(veto)
        self.assertIn("camera 72", note)
        self.assertTrue(A._apply_time_context(0.9, {"state": "elsewhere_now", "from_camera_id": 72, "gap": 1.0})[1])
        self.assertEqual(A._apply_time_context(0.9, {"state": "unseen"}), (0.9, "", ""))


class FacelessAuthorized(unittest.TestCase):
    """When a hidden-face match may be shown as Authorized instead of Candidate."""
    def best(self, **kw):
        return dict({"fused": 0.93, "colour": 0.9, "ctx": {"state": "hand_off"}}, **kw)

    def ok(self, best=None, results=None, status="Authorized", settings=None, time_on=True):
        best = best or self.best()
        return A._faceless_authorized_ok(settings or {}, status, best, results or [best], time_on)

    def test_all_evidence_present(self):
        self.assertTrue(self.ok())
        self.assertTrue(self.ok(self.best(ctx={"state": "here"})))

    def test_each_missing_piece_keeps_candidate(self):
        self.assertFalse(self.ok(status="Blocked"))                                  # a Blocked person is never promoted
        self.assertFalse(self.ok(self.best(fused=0.86)))                             # score too low
        self.assertFalse(self.ok(self.best(colour=None)))                            # colours not read
        self.assertFalse(self.ok(self.best(ctx={"state": "unseen"})))                # no face vouched for them lately
        self.assertFalse(self.ok(self.best(ctx={"state": "elsewhere_now"})))
        self.assertFalse(self.ok(time_on=False))                                     # walking-time check is off
        self.assertFalse(self.ok(settings={"faceless_authorized": "0"}))             # switched off
        best = self.best()
        self.assertFalse(self.ok(best, [best, {"fused": 0.88}]))                     # a look-alike registered person is close
        self.assertTrue(self.ok(best, [best, {"fused": 0.70}]))


@unittest.skipIf(A.cross_cam_reid is None or A.feature_fusion is None, "re-id modules not available")
class FacelessMatch(unittest.TestCase):
    """A body that looks 0.92 like P001 - just short of the bar on its own."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db, self.old_gallery = A.database.DB_PATH, A._authorized_appearance_gallery
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO people(person_id, name, status) VALUES('P001','Sasindu','Authorized')")
        e0, e1 = np.zeros(512, np.float32), np.zeros(512, np.float32)
        e0[0], e1[1] = 1.0, 1.0
        A._authorized_appearance_gallery = {"P001": {
            "appearance": e0, "appearance_alt": None, "upper_color": "", "lower_color": "", "age_hours": 1.0,
            "loaded_at": time.monotonic(), "outfits": []}}
        self.body = (0.92 * e0 + np.sqrt(1 - 0.92 ** 2) * e1).astype(np.float32)
        G._presence.clear()
        self.settings = {"body_reid_direct_entry": "1", "body_reid_session_only": "1"}

    def tearDown(self):
        A.database.DB_PATH, A._authorized_appearance_gallery = self.old_db, self.old_gallery
        G._presence.clear()
        self.tmp.cleanup()

    def match(self, settings=None, camera=73):
        with contextlib.redirect_stdout(io.StringIO()):
            return A.identify_by_features(self.body, 0.85, None, None, dict(self.settings, **(settings or {})), camera)

    def test_borderline_body_needs_the_walk_to_be_plausible(self):
        self.assertIsNone(self.match())                                   # alone: 0.92 < the bar
        G.note_presence("P001", 72, now=time.monotonic() - 15)            # seen by face on camera 72, 15 s ago
        m = self.match()
        self.assertIsNotNone(m)
        self.assertEqual(m["status"], "Candidate")                        # still never Authorized
        self.assertIn("camera 72", m["hand_off"])

    def test_seen_on_another_camera_a_moment_ago_is_not_named(self):
        self.body = np.zeros(512, np.float32); self.body[0] = 1.0         # a perfect clothes match...
        self.assertIsNotNone(self.match())
        G.note_presence("P001", 72, now=time.monotonic() - 1)             # ...but he was on camera 72 1 s ago
        self.assertIsNone(self.match())
        self.assertIsNotNone(self.match({"cross_cam_min_transit": "0"}))  # overlapping cameras: allowed
        self.assertIsNotNone(self.match({"cross_cam_time_check": "0"}))   # check switched off

    def test_check_off_gives_no_bonus(self):
        G.note_presence("P001", 72, now=time.monotonic() - 15)
        self.assertIsNone(self.match({"cross_cam_time_check": "0"}))

    def test_too_long_ago_gives_no_bonus(self):
        G.note_presence("P001", 72, now=time.monotonic() - 900)
        self.assertIsNone(self.match())


if __name__ == "__main__":
    unittest.main()
