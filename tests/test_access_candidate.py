"""Access History with Candidate crossings.   python -m unittest tests.test_access_candidate -v"""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security import app as A  # noqa: E402


def track(status, pid="P001", name="Sasindu"):
    return {"recognized_id": pid, "recognized_name": name, "recognized_status": status}


class CandidateVisits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = A.database.DB_PATH
        A.database.DB_PATH = os.path.join(self.tmp.name, "t.db")
        with A.app.app_context(), contextlib.redirect_stdout(io.StringIO()):
            A.init_db()

    def tearDown(self):
        A.database.DB_PATH = self.old_db
        self.tmp.cleanup()

    def cross(self, direction, status, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(A.record_access_history(73, "back", direction, track(status, **kw)))

    def rows(self):
        con = sqlite3.connect(A.database.DB_PATH)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(
                "SELECT person_key, person_type, in_time, out_time, in_candidate, out_candidate, status_note "
                "FROM access_history ORDER BY id")]
        finally:
            con.close()

    def test_in_as_candidate_out_authorized_is_one_visit(self):
        self.cross("IN", "Candidate")
        self.cross("OUT", "Authorized")
        r = self.rows()
        self.assertEqual(len(r), 1)
        self.assertEqual((r[0]["person_key"], r[0]["person_type"]), ("P:P001", "Authorized"))
        self.assertEqual((r[0]["in_candidate"], r[0]["out_candidate"]), (1, 0))
        self.assertTrue(r[0]["in_time"] and r[0]["out_time"])

    def test_in_authorized_out_as_candidate(self):
        self.cross("IN", "Authorized")
        self.cross("OUT", "Candidate")
        r = self.rows()
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["person_type"], "Authorized")            # never downgraded
        self.assertEqual((r[0]["in_candidate"], r[0]["out_candidate"]), (0, 1))

    def test_candidate_both_ways_is_never_authorized(self):
        self.cross("IN", "Candidate")
        self.cross("OUT", "Candidate")
        r = self.rows()
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["person_type"], "Candidate")
        self.assertEqual((r[0]["in_candidate"], r[0]["out_candidate"]), (1, 1))

    def test_candidate_in_does_not_close_a_confirmed_visit(self):
        self.cross("IN", "Authorized")          # the real Sasindu is inside
        self.cross("IN", "Candidate")           # someone who only looks like him enters
        r = self.rows()
        self.assertEqual(len(r), 2)
        self.assertEqual(r[0]["status_note"], "")        # Sasindu's visit is still open
        self.assertEqual(r[1]["person_type"], "Candidate")

    def test_out_only_as_candidate(self):
        self.cross("OUT", "Candidate")
        r = self.rows()
        self.assertEqual((r[0]["person_type"], r[0]["in_time"], r[0]["out_candidate"]), ("Candidate", None, 1))

    def test_page_row_and_filter(self):
        self.cross("IN", "Candidate")
        self.cross("OUT", "Authorized")
        con = sqlite3.connect(A.database.DB_PATH)
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT a.*, '' AS photo_filename FROM access_history a").fetchone()
        con.close()
        with A.app.test_request_context():
            d = A._access_row_dict(row)
            f = A._access_filters({"ptype": "candidate"})
        self.assertEqual((d["in_candidate"], d["out_candidate"], d["status"]), (True, False, "Completed"))
        self.assertIn("lower(a.person_type)=?", f["where"])


if __name__ == "__main__":
    unittest.main()
