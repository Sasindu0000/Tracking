"""ByteTrack (Ultralytics BYTETracker) as a Person Box Tracker engine.
python -m unittest tests.test_bytetrack_engine -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smart_security import database  # noqa: E402
from smart_security.tracking import bytetrack, body_tracker  # noqa: E402


def det(x, y=100.0, w=60.0, h=160.0, score=0.9):
    return {"x1": x, "y1": y, "x2": x + w, "y2": y + h, "score": score}


@unittest.skipUnless(bytetrack.available(), "ultralytics not installed")
class ByteTrackEngine(unittest.TestCase):
    def setUp(self):
        self.trk = bytetrack.ByteTrackTracker(body_tracker.TrackerConfig())

    def run_walk(self, steps, start=0.0, dt=1 / 3, people=((50.0, 12.0), (400.0, -12.0)), score=0.9):
        """people walking (x start, px per run); returns the detections of each run."""
        runs = []
        for i in range(steps):
            ds = [det(x0 + v * i, score=score) for x0, v in people]
            self.trk.update(ds, start + i * dt)
            runs.append(ds)
        return runs

    def test_each_person_keeps_one_number(self):
        runs = self.run_walk(10)
        a = {r[0].get("track_id") for r in runs[2:]}
        b = {r[1].get("track_id") for r in runs[2:]}
        self.assertEqual(len(a), 1)
        self.assertEqual(len(b), 1)
        self.assertNotEqual(a, b)
        rows = self.trk.boxes_at(10 / 3)
        self.assertEqual(sorted(r["track_id"] for r in rows), sorted(a | b))
        self.assertTrue(all(not r["predicted"] and r["state"] == "confirmed" for r in rows))
        # Every row must carry the same value types as the other engines (the camera loop float()s them):
        # a None reacquired_t crashed camera 73's stream ("float() argument ... not 'NoneType'").
        for r in rows:
            for key in ("x1", "y1", "x2", "y2", "score", "age", "since_update", "reacquired_t"):
                self.assertIsInstance(float(r[key]), float, key)

    def test_low_score_detection_keeps_the_track(self):
        """The ByteTrack idea: a half-hidden person (low detector score) still keeps their number."""
        runs = self.run_walk(5, people=((50.0, 10.0),))
        tid = runs[-1][0]["track_id"]
        half_hidden = det(50.0 + 10 * 5, score=0.25)                  # below high_thresh, above low_thresh
        self.trk.update([half_hidden], 5 / 3)
        self.assertEqual(half_hidden.get("track_id"), tid)

    def test_missed_person_is_shown_dashed_then_dropped(self):
        runs = self.run_walk(5, people=((50.0, 10.0),))
        tid = runs[-1][0]["track_id"]
        self.trk.update([], 5 / 3)                                       # detector missed them
        rows = self.trk.boxes_at(5 / 3 + 0.2)
        self.assertEqual([(r["track_id"], r["predicted"], r["state"]) for r in rows], [(tid, True, "lost")])
        self.assertEqual(self.trk.boxes_at(5 / 3 + 2.0), [])            # after "Keep Box When Missed" (1 s)

    def test_back_within_the_lost_time_gets_the_same_number(self):
        runs = self.run_walk(5, people=((50.0, 0.0),))
        tid = runs[-1][0]["track_id"]
        for i in range(3):                                               # 1 s unseen (< 3 s)
            self.trk.update([], (5 + i) / 3)
        back = det(50.0)
        self.trk.update([back], 8 / 3)
        self.assertEqual(back.get("track_id"), tid)

    def test_engine_is_a_setting_choice(self):
        self.assertIn("bytetrack", database.PER_CAMERA_SETTINGS["tracker_engine"][1])


if __name__ == "__main__":
    unittest.main()
