"""Automatic outfit walk + late naming of Access History crossings.
python -m unittest tests.test_auto_walk_and_late_name -v"""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security import app as A  # noqa: E402


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


class TempDb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = A.database.DB_PATH
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        self.db = sqlite3.connect(A.database.DB_PATH)
        self.db.execute("INSERT INTO people(person_id, name, status) VALUES('P003','Tharindu','Blocked')")
        self.db.commit()

    def tearDown(self):
        self.db.close()
        A.database.DB_PATH = self.old_db
        self.tmp.cleanup()

    def q(self, sql, *a):
        return self.db.execute(sql, a).fetchall()


@unittest.skipIf(A.cross_cam_reid is None, "cross_cam_reid not available")
class WalkSaveMerge(TempDb):
    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(3)
        self.front, self.back = unit(rng.normal(size=512)), unit(rng.normal(size=512))
        with contextlib.redirect_stdout(io.StringIO()):
            A._write_current_outfit(self.db, "P003", self.front.tobytes(), self.back.tobytes(), "green", "blue", None)
        self.db.execute("UPDATE authorized_appearance SET back_upper='green', back_lower='blue' WHERE person_id='P003'")
        self.db.execute("INSERT INTO authorized_band_profiles(person_id, split, near_samples, far_samples) "
                        "VALUES('P003', 0.5, 5, 5)")
        self.db.commit()
        self.rng = rng

    def walk(self, alt=None, bands=None):
        v = unit(self.front + 0.05 * self.rng.normal(size=512))   # the same outfit, seen again
        return {"appearance": {"ok": True, "vector": v, "alt": alt, "samples": 20, "upper": "green", "lower": "blue",
                               "bands": bands, "snapshot": None},
                "shape": {"ok": False}, "pose": {"ok": False}}

    def test_auto_walk_keeps_back_and_bands_it_did_not_see(self):
        with contextlib.redirect_stdout(io.StringIO()):
            A._video_enroll_save("P003", self.walk(), keep_existing=True)
        alt, bu = self.q("SELECT appearance_embedding_alt, back_upper FROM authorized_appearance")[0]
        self.assertEqual(alt, self.back.tobytes())
        self.assertEqual(bu, "green")
        self.assertEqual(len(self.q("SELECT 1 FROM authorized_band_profiles")), 1)
        self.assertEqual(len(self.q("SELECT 1 FROM authorized_outfits")), 0)   # same outfit: nothing archived

    def test_manual_walk_still_replaces(self):
        with contextlib.redirect_stdout(io.StringIO()):
            A._video_enroll_save("P003", self.walk(), keep_existing=False)
        self.assertIsNone(self.q("SELECT appearance_embedding_alt FROM authorized_appearance")[0][0])
        self.assertEqual(len(self.q("SELECT 1 FROM authorized_band_profiles")), 0)

    def test_different_outfit_does_not_inherit_old_back(self):
        res = self.walk()
        res["appearance"]["vector"] = unit(self.rng.normal(size=512))   # a new outfit
        with contextlib.redirect_stdout(io.StringIO()):
            A._video_enroll_save("P003", res, keep_existing=True)
        self.assertIsNone(self.q("SELECT appearance_embedding_alt FROM authorized_appearance")[0][0])
        self.assertEqual(len(self.q("SELECT 1 FROM authorized_outfits")), 1)  # the old one is kept as a saved outfit


class FakeWorker:
    name = "back"

    def __init__(self):
        self.stop_event = threading.Event()
        self.track_snapshot = {"t": time.time(), "tracks": [], "raw": None}


class AutoWalkTrigger(TempDb):
    def setUp(self):
        super().setUp()
        self.started = []
        self.old_run, self.old_workers = A._video_enroll_run, dict(A.CAMERA_WORKERS)
        A._video_enroll_run = lambda *a, **k: self.started.append((a, k))
        A.CAMERA_WORKERS.clear()
        A.CAMERA_WORKERS[73] = FakeWorker()
        A._AUTO_WALK_STATE.clear()
        A._VIDEO_ENROLL_JOBS.clear()
        A._write_current_outfit(self.db, "P003", unit(np.ones(512)).tobytes(), None, "", "", None)
        self.db.commit()

    def tearDown(self):
        A._video_enroll_run = self.old_run
        A.CAMERA_WORKERS.clear()
        A.CAMERA_WORKERS.update(self.old_workers)
        A._AUTO_WALK_STATE.clear()
        A._VIDEO_ENROLL_JOBS.clear()
        super().tearDown()

    def start(self, result=False):
        with contextlib.redirect_stdout(io.StringIO()):
            ok = A.maybe_start_auto_walk(73, "P003", "Tharindu", result, self.db)
        time.sleep(0.05)
        return ok

    def test_incomplete_outfit_starts_one_walk_then_waits(self):
        self.assertEqual(A._outfit_missing_views(self.db, "P003"), ["back view", "near/far views"])
        self.assertTrue(self.start())
        self.assertEqual(self.started[0][1]["auto"], True)
        A._VIDEO_ENROLL_JOBS.clear()                 # that walk finished
        self.assertFalse(self.start())               # cooldown: not every face sighting
        A._AUTO_WALK_STATE["P003"]["t"] -= A.AUTO_WALK_NEW_OUTFIT_RETRY + 1
        self.assertTrue(self.start("new_outfit"))    # a new outfit only waits a minute

    def test_complete_outfit_is_left_alone(self):
        self.db.execute("UPDATE authorized_appearance SET appearance_embedding_alt=appearance_embedding")
        self.db.execute("INSERT INTO authorized_band_profiles(person_id, split) VALUES('P003', 0.5)")
        self.assertFalse(self.start())
        self.assertTrue(self.start("new_outfit"))

    def test_setting_off_and_busy(self):
        self.db.execute("INSERT OR REPLACE INTO app_settings(setting_key, setting_value) VALUES('auto_walk_capture','0')")
        self.db.commit()
        self.assertFalse(self.start("new_outfit"))
        self.db.execute("UPDATE app_settings SET setting_value='1' WHERE setting_key='auto_walk_capture'")
        self.db.commit()
        A._VIDEO_ENROLL_JOBS[999] = {"state": "recording"}   # a manual recording is running
        self.assertFalse(self.start("new_outfit"))
        self.assertEqual(self.started, [])

    def test_no_body_tracker_no_walk(self):
        A.CAMERA_WORKERS[73].track_snapshot = None
        self.assertFalse(self.start("new_outfit"))


class LateNaming(TempDb):
    def cross(self, direction, track):
        with contextlib.redirect_stdout(io.StringIO()):
            return A.record_access_history(73, "back", direction, track)

    def rows(self):
        self.db.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in self.db.execute("SELECT * FROM access_history ORDER BY id")]
        finally:
            self.db.row_factory = None

    def relabel(self, track):
        acc = dict(track["_access_last"], t=0)
        with contextlib.redirect_stdout(io.StringIO()):
            return A.relabel_access_crossings(73, "back", [acc], "P003", "Tharindu")

    def test_unknown_in_named_later_pairs_with_out(self):
        tr = {"recognized_name": "Unknown", "unknown_code": "U9001"}
        self.assertTrue(self.cross("IN", tr))
        in_time, snap = tr["_access_last"]["time"], tr["_access_last"]["snapshot"]
        self.assertEqual(self.relabel(tr), 1)
        r = self.rows()
        self.assertEqual(len(r), 1)
        self.assertEqual((r[0]["person_key"], r[0]["person_type"], r[0]["in_candidate"]), ("P:P003", "Candidate", 1))
        self.assertEqual((r[0]["in_time"], r[0]["in_snapshot"]), (in_time, snap))   # its own time and photo
        self.cross("OUT", {"recognized_id": "P003", "recognized_name": "Tharindu", "recognized_status": "Candidate"})
        r = self.rows()
        self.assertEqual(len(r), 1)                                     # IN and OUT = one visit
        self.assertEqual((r[0]["in_candidate"], r[0]["out_candidate"]), (1, 1))

    def test_unknown_out_named_later_closes_candidate_in(self):
        self.cross("IN", {"recognized_id": "P003", "recognized_name": "Tharindu", "recognized_status": "Candidate"})
        tr = {"recognized_name": "Unknown", "unknown_code": "U9002"}
        self.cross("OUT", tr)
        self.assertEqual(len(self.rows()), 2)
        self.relabel(tr)
        r = self.rows()
        self.assertEqual(len(r), 1)
        self.assertTrue(r[0]["in_time"] and r[0]["out_time"])

    def test_already_paired_unknown_row_is_left(self):
        tr = {"recognized_name": "Unknown", "unknown_code": "U9003"}
        self.cross("IN", tr)
        acc_in = dict(tr["_access_last"], t=0)
        self.cross("OUT", tr)                                           # the same visitor already went out
        with contextlib.redirect_stdout(io.StringIO()):
            moved = A.relabel_access_crossings(73, "back", [acc_in], "P003", "Tharindu")
        self.assertEqual(moved, 0)
        self.assertEqual(self.rows()[0]["person_key"], "U:U9003")

    def test_late_name_is_never_authorized_on_its_own(self):
        tr = {"recognized_name": "Unknown", "unknown_code": "U9004"}
        self.cross("IN", tr)
        self.relabel(tr)
        self.assertEqual(self.rows()[0]["person_type"], "Candidate")


if __name__ == "__main__":
    unittest.main()
