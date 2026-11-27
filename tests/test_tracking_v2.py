"""Tracker v2 (kalman2), MOT metrics and mask-aware NMS.   python -m unittest tests.test_tracking_v2 -v"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from smart_security.tracking import body_tracker  # noqa: E402
from smart_security.vision import person_detection  # noqa: E402
from smart_security.tracking import BodyTrackerV2, TrackerV2Config  # noqa: E402
from smart_security.tracking.appearance import Gallery, unit  # noqa: E402
from smart_security.tracking.metrics import evaluate  # noqa: E402
import mot_eval  # noqa: E402


class Metrics(unittest.TestCase):
    def test_perfect_tracking(self):
        gt = {f: [(1, f * 10, 0, f * 10 + 50, 100), (2, 400 - f * 10, 0, 450 - f * 10, 100)] for f in range(10)}
        m = evaluate(gt, gt)
        self.assertEqual((m["IDSW"], m["IDF1"], m["MOTA"]), (0, 1.0, 1.0))

    def test_swap_is_counted(self):
        gt = {f: [(1, 0, 0, 50, 100), (2, 200, 0, 250, 100)] for f in range(10)}
        pred = {f: [(1 if f < 5 else 2, 0, 0, 50, 100), (2 if f < 5 else 1, 200, 0, 250, 100)] for f in range(10)}
        m = evaluate(gt, pred)
        self.assertEqual(m["IDSW"], 2)
        self.assertLess(m["IDF1"], 0.6)


class GalleryTests(unittest.TestCase):
    def test_contaminated_sample_refused(self):
        rng = np.random.default_rng(1)
        a, b = unit(rng.normal(size=512)), unit(rng.normal(size=512))
        ga, gb = Gallery(), Gallery()
        ga.add(a, 0.0); gb.add(b, 0.0)
        mixed = unit(0.4 * a + 0.6 * b)          # a crop of A with B mostly in it
        self.assertFalse(ga.add(mixed, 1.0, others=[gb]))
        self.assertTrue(ga.add(unit(a + 0.05 * rng.normal(size=512)), 1.0, others=[gb]))

    def test_size_cap_keeps_first_samples(self):
        g = Gallery(max_size=4, min_gap=0.0)
        base = unit(np.ones(512))
        for i in range(10):
            g.add(unit(base + 0.01 * i), float(i))
        self.assertEqual(len(g), 4)
        self.assertEqual(g.times[:2], [0.0, 1.0])


class Interface(unittest.TestCase):
    def test_drop_in_for_body_tracker(self):
        trk = BodyTrackerV2(TrackerV2Config(min_hits=1))
        dets = [{"x1": 100, "y1": 100, "x2": 160, "y2": 300, "score": 0.9}]
        trk.update(dets, 0.0)
        self.assertEqual(dets[0]["track_id"], 1)        # written on the caller's dict, like body_tracker
        b = trk.boxes_at(0.05)[0]
        for k in ("track_id", "x1", "y1", "x2", "y2", "det_box", "predicted", "state", "score", "age",
                  "since_update", "reacquired_t", "mask", "track_state", "dbg"):
            self.assertIn(k, b)
        self.assertEqual(b["state"], "confirmed")

    def test_config_from_settings(self):
        cfg = TrackerV2Config.from_settings({"trk_max_lost_seconds": "5", "trk_w_app": "0.5"}.get)
        self.assertEqual((cfg.max_lost_seconds, cfg.w_app), (5.0, 0.5))


class CrossingRegression(unittest.TestCase):
    """The scenarios behind the upgrade: v2 must not swap IDs and must beat the old tracker."""
    def check(self, name, seeds=6):
        old = mot_eval.aggregate("kalman", [name], seeds)[name]
        new = mot_eval.aggregate("kalman2", [name], seeds)[name]
        self.assertEqual(new["IDSW"], 0, f"{name}: {new}")
        self.assertGreaterEqual(new["IDF1"] + 0.005, old["IDF1"], f"{name}: old {old} new {new}")
        return old, new

    def test_two_cross(self):
        self.check("two_cross")

    def test_three_cross(self):
        self.check("three_cross")

    def test_similar_clothes(self):
        old, new = self.check("similar_clothes_cross")
        self.assertGreater(old["IDSW"], 0)              # the old tracker swaps here

    def test_full_occlusion_keeps_id(self):
        _, new = self.check("full_occlusion")
        self.assertEqual(new["ids_per_person"], 1.0)

    def test_enter_leave(self):
        self.check("enter_leave")


class MaskAwareNms(unittest.TestCase):
    def test_crossing_people_kept_duplicate_removed(self):
        protos = np.full((2, 160, 160), -10.0, np.float32)
        protos[0, 20:140, 40:75] = 10.0      # body A (left)
        protos[1, 20:140, 76:110] = 10.0     # body B (right, behind A's box)
        coeffs = np.array([[1, 0], [0, 1], [1, 0]], np.float32)   # A, B, a second box of A
        xywh = np.array([[150, 80, 160, 480], [180, 80, 160, 480], [155, 85, 150, 470]], np.float32)  # all overlap > 0.5
        keep = person_detection._mask_aware_keep(xywh, np.array([0.9, 0.8, 0.7]), coeffs, protos, [0, 1, 2])
        self.assertEqual(keep, [0, 1])
        self.assertGreater(body_tracker.iou_matrix(np.array([[150, 80, 310, 560]]), np.array([[180, 80, 340, 560]]))[0, 0], 0.5)


if __name__ == "__main__":
    unittest.main()
