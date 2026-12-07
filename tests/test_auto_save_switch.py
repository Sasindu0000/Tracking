"""One master switch for every automatic profile save.   python -m unittest tests.test_auto_save_switch -v"""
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

SAVE_FUNCTIONS = ["maybe_refresh_authorized_profile", "maybe_refresh_body_shape_profile", "maybe_refresh_pose_profile",
                  "maybe_learn_alt_view", "_maybe_save_back_view", "maybe_start_auto_walk", "_auto_view_sample"]


class MasterSwitch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = A.database.DB_PATH
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        self.old_keys = A._paths.KEYS_DIR
        A._paths.KEYS_DIR = Path(self.tmp.name) / "keys"   # the Settings page reads the Admin Setup Key
        A._AUTO_SAVE_CACHE["t"] = -1e9
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()
        with contextlib.closing(sqlite3.connect(A.database.DB_PATH)) as db:
            db.execute("INSERT INTO people(person_id, name, status) VALUES('P001','Sasindu','Authorized')")
            db.execute("INSERT INTO users(username, password_hash, role) VALUES ('boss','x','admin')")
            db.commit()

    def tearDown(self):
        A.database.DB_PATH = self.old_db
        A._paths.KEYS_DIR = self.old_keys
        A._AUTO_SAVE_CACHE["t"] = -1e9
        self.tmp.cleanup()

    def switch(self, on):
        c = A.app.test_client()
        with c.session_transaction() as s:
            s["user_id"] = 1
        r = c.post("/admin/tracking/auto-profile-save/toggle", json={"enabled": on})
        self.assertEqual(r.status_code, 200)

    def test_on_by_default(self):
        self.assertTrue(A.auto_profile_save_on())

    def test_every_save_function_checks_the_switch(self):
        src = Path(A.__file__).read_text(encoding="utf-8")
        for name in SAVE_FUNCTIONS:
            body = src.split(f"def {name}(", 1)[1].split("\ndef ", 1)[0]
            self.assertIn("if not auto_profile_save_on():", body, name)

    @unittest.skipIf(A.cross_cam_reid is None, "cross_cam_reid not available")
    def test_off_saves_nothing_and_on_takes_effect_at_once(self):
        vec = np.ones(512, np.float32) / np.sqrt(512)
        self.switch(False)
        self.assertFalse(A.auto_profile_save_on())                      # no 2 s wait
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(A.maybe_refresh_authorized_profile("P001", vec, 73))
            self.assertFalse(A.maybe_start_auto_walk(73, "P001", "Sasindu", "first", None))
            self.assertEqual(A._auto_view_sample(73, "back", "P001", "Sasindu", "front", np.zeros((480, 640, 3), np.uint8),
                                                 {"x1": 200, "y1": 100, "x2": 300, "y2": 400}, vec, [vec]), 0)
        with contextlib.closing(sqlite3.connect(A.database.DB_PATH)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM authorized_appearance").fetchone()[0], 0)
        self.switch(True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.maybe_refresh_authorized_profile("P001", vec, 73), "first")   # saving again

    def test_settings_page_has_the_switch(self):
        c = A.app.test_client()
        with c.session_transaction() as s:
            s["user_id"] = 1
        html = c.get("/admin/settings").get_data(as_text=True)
        self.assertIn("autoProfileSaveToggle", html)
        self.assertIn("Automatic Profile Saving (master switch)", html)


if __name__ == "__main__":
    unittest.main()
