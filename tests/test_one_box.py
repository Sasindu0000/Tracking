"""One box per registered person per camera.   python -m unittest tests.test_one_box -v"""
import io
import contextlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security import app as A  # noqa: E402


def item(tid, box, pid, prio):
    x1, y1, x2, y2 = box
    return {"b": {"track_id": tid, "x1": x1, "y1": y1, "x2": x2, "y2": y2}, "pid": pid, "prio": prio}


FACE, CARRIED, CANDIDATE = 3, 2, 1


class OneBoxPerPerson(unittest.TestCase):
    def modes(self, items):
        return {it["b"]["track_id"]: m for it, m, _ in A._one_box_per_person(items)}

    def test_two_people_two_names(self):
        m = self.modes([item(1, (0, 0, 100, 300), "P001", (FACE, 0, 0)),
                        item(2, (300, 0, 400, 300), "P003", (FACE, 0, 0))])
        self.assertEqual(m, {1: "keep", 2: "keep"})

    def test_same_name_elsewhere_becomes_unknown(self):
        """Tharindu (Blocked) by face on #1; a body far away carried his name -> Unknown."""
        m = self.modes([item(1, (0, 0, 100, 300), "P003", (FACE, 0, 0)),
                        item(2, (500, 0, 600, 300), "P003", (CARRIED, 5.0, 0))])
        self.assertEqual(m, {1: "keep", 2: "other"})

    def test_same_name_on_top_is_a_duplicate_box(self):
        """Whole-body and upper-body boxes of one person, both named: draw ONE."""
        m = self.modes([item(1, (0, 0, 100, 300), "P001", (CARRIED, 5.0, -3.0)),
                        item(2, (5, 2, 95, 150), "P001", (CARRIED, 4.0, -1.0))])
        self.assertEqual(m, {1: "keep", 2: "duplicate"})

    def test_fresh_face_beats_carried_name(self):
        m = self.modes([item(1, (0, 0, 100, 300), "P001", (CARRIED, 9.0, -10.0)),
                        item(2, (500, 0, 600, 300), "P001", (FACE, 1.0, -1.0))])
        self.assertEqual(m, {1: "other", 2: "keep"})

    def test_candidate_loses_to_carried(self):
        m = self.modes([item(1, (0, 0, 100, 300), "P001", (CANDIDATE, 9.0, 0)),
                        item(2, (500, 0, 600, 300), "P001", (CARRIED, 1.0, 0))])
        self.assertEqual(m, {1: "other", 2: "keep"})

    def test_unknowns_untouched(self):
        m = self.modes([item(1, (0, 0, 100, 300), "", (1, 0, 0)), item(2, (5, 0, 100, 300), "", (1, 0, 0))])
        self.assertEqual(m, {1: "keep", 2: "keep"})

    def test_three_boxes_one_name(self):
        m = self.modes([item(1, (0, 0, 100, 300), "P001", (FACE, 0, 0)),
                        item(2, (10, 5, 105, 290), "P001", (CARRIED, 0, 0)),
                        item(3, (700, 0, 800, 300), "P001", (CANDIDATE, 0, 0))])
        self.assertEqual(m, {1: "keep", 2: "duplicate", 3: "other"})


if __name__ == "__main__":
    unittest.main()
