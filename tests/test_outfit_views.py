"""Automatic front / back images of a registered person's outfit.   python -m unittest tests.test_outfit_views -v"""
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

BOX = {"x1": 200.0, "y1": 100.0, "x2": 300.0, "y2": 400.0}   # 300 px tall, well inside a 640x480 frame


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


class FakePose:
    def __init__(self, view):
        self.view = view

    def estimate_pose_from_box(self, frame, box):
        return {"keypoints": self.view, "box_w": 100}


@unittest.skipIf(A.cross_cam_reid is None, "cross_cam_reid not available")
class OutfitViews(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.saved = {k: getattr(A, k) for k in ("DATA_ROOT", "AUTO_VIEW_DIR", "_osnet_applied", "pose_estimator",
                                                  "_view_from_pose", "AUTO_VIEW_INTERVAL")}
        self.old_db = A.database.DB_PATH
        A.database.DB_PATH = str(root / "t.db")
        A.DATA_ROOT, A.AUTO_VIEW_DIR = root, root / "uploads" / "outfit_views"
        A._osnet_applied = "msmt17"
        A.AUTO_VIEW_INTERVAL = 0.0
        A._view_from_pose = lambda keypoints, box_w: keypoints      # the fake pose carries the view
        A._auto_view_last.clear()
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        rng = np.random.default_rng(11)
        q, _ = np.linalg.qr(rng.normal(size=(512, 40)))
        self.dirs = [q[:, i].astype(np.float32) for i in range(40)]
        self.front = self.dirs[0]
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO people(person_id, name, status) VALUES('P001','Sasindu','Authorized')")
            A._write_current_outfit(db, "P001", self.front.tobytes(), None, "navy", "dark grey", None)
        self.frame = np.full((480, 640, 3), 120, np.uint8)
        self.k = 1

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(A, k, v)
        A.database.DB_PATH = self.old_db
        A._auto_view_last.clear()
        self.tmp.cleanup()

    def near_front(self, cos=0.85):
        """A new, different sample of the saved outfit (cos to the saved front)."""
        self.k += 1
        return unit(cos * self.front + np.sqrt(1 - cos * cos) * self.dirs[self.k])

    def take(self, view, emb, track=None, box=BOX):
        with contextlib.redirect_stdout(io.StringIO()):
            return A._auto_view_sample(73, "back", "P001", "Sasindu", view, self.frame, box, emb,
                                       track if track is not None else [emb])

    def rows(self, view=None):
        with sqlite3.connect(A.database.DB_PATH) as db:
            q = "SELECT view, image FROM outfit_samples" + (" WHERE view=?" if view else "")
            return db.execute(q, (view,) if view else ()).fetchall()

    def notifications(self):
        with sqlite3.connect(A.database.DB_PATH) as db:
            return [r[0] for r in db.execute("SELECT status FROM events WHERE match_source='profile_saved' ORDER BY id")]

    def test_front_images_saved_with_files_and_notification(self):
        for _ in range(4):
            self.assertGreater(self.take("front", self.near_front()), 0)
        rows = self.rows("front")
        self.assertEqual(len(rows), 4)
        self.assertTrue(all((A.DATA_ROOT / r[1]).is_file() for r in rows))
        self.assertEqual(self.notifications(), ["Front View Images Saved (4)"])

    def test_keeps_the_newest_twelve(self):
        for _ in range(15):
            self.take("front", self.near_front())
        self.assertEqual(len(self.rows("front")), 12)
        self.assertEqual(len(list((A.AUTO_VIEW_DIR / "P001" / "front").glob("*.jpg"))), 12)   # old files deleted
        self.assertIn("Front View Images Saved (12)", self.notifications())

    def test_near_duplicate_and_other_clothes_are_skipped(self):
        e = self.near_front()
        self.assertGreater(self.take("front", e), 0)
        self.assertEqual(self.take("front", e), 0)                     # nothing new
        self.assertEqual(self.take("front", self.near_front(0.60)), 0)  # another outfit: the face saves it first
        self.assertEqual(self.take("front", self.near_front(), box={**BOX, "y1": 330.0}), 0)   # too small / far

    def test_back_image_needs_the_pose_to_say_back(self):
        A.pose_estimator = FakePose("side")
        track = [self.near_front()]                                     # this body was face-proven in the saved outfit
        back = unit(self.dirs[30])                                      # a back view looks different from the front
        self.assertEqual(self.take("back", back, track), 0)
        A.pose_estimator = FakePose("back")
        self.assertGreater(self.take("back", back, track), 0)
        self.assertEqual(len(self.rows("back")), 1)

    def test_back_image_needs_the_track_to_wear_the_saved_outfit(self):
        A.pose_estimator = FakePose("back")
        other_clothes = [self.near_front(0.55)]
        self.assertEqual(self.take("back", unit(self.dirs[31]), other_clothes), 0)

    def test_images_are_used_for_recognition(self):
        A.pose_estimator = FakePose("back")
        backs = [unit(self.dirs[20] + 0.4 * self.dirs[21 + i]) for i in range(3)]   # distinct frames of his back
        for b in backs:
            self.take("back", b, [self.near_front()])
        A.invalidate_authorized_appearance_gallery()
        with contextlib.closing(sqlite3.connect(A.database.DB_PATH)) as db:
            gallery = A._load_authorized_appearance_gallery(db)
        entry = gallery["P001"]
        self.assertEqual(len(entry["samples"]), 3)
        live_back = unit(self.dirs[20] + 0.4 * self.dirs[25])         # him from behind, a new frame
        self.assertLess(A.cross_cam_reid.cosine(self.front, live_back), 0.2)   # the saved front alone can't match it
        sim, _ = A._best_outfit_match(entry, live_back)
        self.assertGreater(sim, 0.8)                                   # the back images do

    def archive(self):
        with contextlib.closing(sqlite3.connect(A.database.DB_PATH)) as db:
            A._archive_current_outfit(db, "P001")
            db.commit()
            return db.execute("SELECT MAX(id) FROM authorized_outfits").fetchone()[0]

    def outfit_ids(self):
        with sqlite3.connect(A.database.DB_PATH) as db:
            return [r[0] for r in db.execute("SELECT outfit_id FROM outfit_samples ORDER BY id")]

    def gallery(self):
        A.invalidate_authorized_appearance_gallery()
        with contextlib.closing(sqlite3.connect(A.database.DB_PATH)) as db:
            return A._load_authorized_appearance_gallery(db)["P001"]

    def test_new_outfit_keeps_the_old_outfits_images_with_it(self):
        for _ in range(3):
            self.take("front", self.near_front())
        oid = self.archive()
        self.assertEqual(self.outfit_ids(), [oid] * 3)                 # moved to the earlier outfit, not deleted
        self.assertEqual(len(list((A.AUTO_VIEW_DIR / "P001" / "front").glob("*.jpg"))), 3)
        with sqlite3.connect(A.database.DB_PATH) as db:                 # a new current outfit collects its own
            A._write_current_outfit(db, "P001", self.dirs[35].tobytes(), None, "red", "black", None)
        entry = self.gallery()
        self.assertNotIn("samples", entry)
        self.assertEqual(len(entry["outfits"][0]["samples"]), 3)        # ...and the old images still match

    def test_an_earlier_outfits_back_images_still_recognise_him(self):
        A.pose_estimator = FakePose("back")
        for i in range(3):                                              # his back in the OLD outfit
            self.take("back", unit(self.dirs[20] + 0.4 * self.dirs[21 + i]), [self.near_front()])
        self.archive()
        with sqlite3.connect(A.database.DB_PATH) as db:                 # today he wears something else
            A._write_current_outfit(db, "P001", self.dirs[35].tobytes(), None, "red", "black", None)
        entry = self.gallery()
        live_back = unit(self.dirs[20] + 0.4 * self.dirs[25])         # the old outfit again, from behind
        self.assertLess(max(A.cross_cam_reid.cosine(v["appearance"], live_back)
                            for v in A._gallery_variants(entry)), 0.2)   # no saved front photo matches it
        sim, variant = A._best_outfit_match(entry, live_back)
        self.assertGreater(sim, 0.8)                                    # the earlier outfit's back images do
        self.assertIn("outfit_id", variant)                             # ...and it is the earlier outfit

    def test_an_earlier_outfit_keeps_its_newest_ten_per_view(self):
        for _ in range(12):
            self.take("front", self.near_front())
        self.archive()
        self.assertEqual(len(self.rows("front")), A.ARCHIVED_VIEW_KEEP)
        self.assertEqual(len(list((A.AUTO_VIEW_DIR / "P001" / "front").glob("*.jpg"))), A.ARCHIVED_VIEW_KEEP)

    def test_deleting_the_outfit_deletes_its_images(self):
        for _ in range(3):
            self.take("front", self.near_front())
        oid = self.archive()
        with contextlib.closing(sqlite3.connect(A.database.DB_PATH)) as db:
            db.execute("DELETE FROM authorized_outfits WHERE id=?", (oid,))
            A._drop_orphan_outfit_samples(db)
            db.commit()
        self.assertEqual(self.rows(), [])
        self.assertEqual(list((A.AUTO_VIEW_DIR / "P001" / "front").glob("*.jpg")), [])

    def test_switched_off(self):
        self.assertEqual(A.database.get_settings.__name__, "get_settings")   # the hook reads auto_view_capture
        src = Path(A.__file__).read_text(encoding="utf-8")
        self.assertEqual(src.count('current_settings.get("auto_view_capture", "1") == "1"'), 2)


if __name__ == "__main__":
    unittest.main()
