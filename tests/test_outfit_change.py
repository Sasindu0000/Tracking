"""New-outfit detection (drives the automatic 20 s walk).   python -m unittest tests.test_outfit_change -v

Numbers come from this site's MSMT17 clothing model (2026-11-27): same outfit ~0.81, the same man
in another shirt ~0.69. The old fixed 0.55 limit called the new shirt "the same outfit", so no new
outfit was saved and no walk recording started."""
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


def vec_at(base, other, cos):
    """Unit vector whose cosine with `base` is `cos` (other must be orthogonal to base)."""
    v = cos * base + np.sqrt(1 - cos * cos) * other
    return (v / np.linalg.norm(v)).astype(np.float32)


@unittest.skipIf(A.cross_cam_reid is None, "cross_cam_reid not available")
class OutfitChange(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db, self.old_model = A.database.DB_PATH, A._osnet_applied
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        A._osnet_applied = "msmt17"
        A._outfit_change_seen.clear()
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        rng = np.random.default_rng(7)
        q, _ = np.linalg.qr(rng.normal(size=(512, 4)))
        self.front, self.back, self.o1, self.o2 = (q[:, i].astype(np.float32) for i in range(4))
        with sqlite3.connect(A.database.DB_PATH) as db:
            db.execute("INSERT INTO people(person_id, name, status) VALUES('P001','Sasindu','Authorized')")
            A._write_current_outfit(db, "P001", self.front.tobytes(), self.back.tobytes(), "navy", "dark grey", None)

    def tearDown(self):
        A.database.DB_PATH, A._osnet_applied = self.old_db, self.old_model
        A._outfit_change_seen.clear()
        self.tmp.cleanup()

    def sample(self, cos, side=None):
        base = self.front if side is None else side
        with contextlib.redirect_stdout(io.StringIO()):
            return A.maybe_refresh_authorized_profile("P001", vec_at(base, self.o1, cos), 73)

    def outfits(self):
        with sqlite3.connect(A.database.DB_PATH) as db:
            return db.execute("SELECT COUNT(*) FROM authorized_outfits").fetchone()[0]

    def test_threshold_follows_the_model(self):
        self.assertEqual(A.same_outfit_threshold(), 0.75)
        A._osnet_applied = "imagenet"
        self.assertEqual(A.same_outfit_threshold(), 0.55)

    def test_same_outfit_changes_nothing(self):
        for _ in range(5):
            self.assertFalse(self.sample(0.81))
        self.assertEqual(self.outfits(), 0)

    def test_new_shirt_is_saved_after_three_clean_samples(self):
        self.assertFalse(self.sample(0.69))          # one sample: not enough to replace a good outfit
        self.assertFalse(self.sample(0.68))
        self.assertEqual(self.sample(0.70), "new_outfit")
        self.assertEqual(self.outfits(), 1)          # the blue outfit is kept as an earlier outfit

    def test_one_odd_frame_never_replaces_the_outfit(self):
        self.assertFalse(self.sample(0.62))          # e.g. motion blur
        self.assertFalse(self.sample(0.82))          # the same outfit again: evidence cleared
        self.assertFalse(self.sample(0.63))
        self.assertFalse(self.sample(0.64))
        self.assertEqual(self.outfits(), 0)

    def test_back_view_of_the_same_outfit_is_not_a_new_outfit(self):
        for _ in range(4):
            self.assertFalse(self.sample(0.80, side=self.back))
        self.assertEqual(self.outfits(), 0)

    def test_new_outfit_starts_the_walk_recording(self):
        started = []
        old = A.maybe_start_auto_walk
        A.maybe_start_auto_walk = lambda cam, pid, name, saved, db: started.append(saved)
        try:
            for cos in (0.69, 0.68, 0.70):
                saved = self.sample(cos)
                A.maybe_start_auto_walk(73, "P001", "Sasindu", saved, None)
        finally:
            A.maybe_start_auto_walk = old
        self.assertEqual(started[-1], "new_outfit")


if __name__ == "__main__":
    unittest.main()
