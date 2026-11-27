"""ESP32 signal decision.   python -m unittest tests.test_esp32 -v"""
import contextlib, io, sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from smart_security.hardware import esp32 as A  # noqa: E402


class Esp32Decision(unittest.TestCase):
    def test_all_cameras_any_authorized_stays_green(self):
        self.assertEqual(A.esp32_decide({73: ("AUTHORIZED", 10), 72: ("UNKNOWN", 10)}, "all", 10.5), "AUTHORIZED")

    def test_blocked_beats_authorized(self):
        self.assertEqual(A.esp32_decide({73: ("AUTHORIZED", 10), 72: ("BLOCKED", 10)}, "all", 10.5), "BLOCKED")

    def test_selected_camera_only(self):
        self.assertEqual(A.esp32_decide({73: ("BLOCKED", 10), 72: ("UNKNOWN", 10)}, "72", 10.5), "UNKNOWN")
        self.assertEqual(A.esp32_decide({73: ("BLOCKED", 10), 72: ("UNKNOWN", 10)}, "73", 10.5), "BLOCKED")

    def test_stale_report_is_nothing(self):
        self.assertEqual(A.esp32_decide({73: ("BLOCKED", 5)}, "73", 10.5), "UNKNOWN")

    def test_no_reports(self):
        self.assertEqual(A.esp32_decide({}, "all", 1.0), "UNKNOWN")


class Esp32Hold(unittest.TestCase):
    def test_one_lost_frame_keeps_green(self):
        seen = {}
        self.assertEqual(A.esp32_held_status(seen, "AUTHORIZED", 10.0), "AUTHORIZED")
        self.assertEqual(A.esp32_held_status(seen, "UNKNOWN", 10.3), "AUTHORIZED")   # face turned for a frame
        self.assertEqual(A.esp32_held_status(seen, "UNKNOWN", 11.9), "AUTHORIZED")
        self.assertEqual(A.esp32_held_status(seen, "UNKNOWN", 12.5), "UNKNOWN")      # really gone: off

    def test_blocked_wins_over_held_green(self):
        seen = {}
        A.esp32_held_status(seen, "AUTHORIZED", 10.0)
        self.assertEqual(A.esp32_held_status(seen, "BLOCKED", 10.5), "BLOCKED")
        self.assertEqual(A.esp32_held_status(seen, "AUTHORIZED", 11.0), "BLOCKED")   # red holds, fail-safe

    def test_flicker_stays_steady(self):
        seen, out = {}, []
        for k in range(40):   # recognised on only every 3rd frame (~10 fps)
            out.append(A.esp32_held_status(seen, "AUTHORIZED" if k % 3 == 0 else "UNKNOWN", 10.0 + k * 0.1))
        self.assertEqual(set(out), {"AUTHORIZED"})


class Esp32EventBlink(unittest.TestCase):
    def new(self):
        return {"led": "UNKNOWN", "until": 0.0, "token": 0}

    def test_authorized_event_green_blocked_event_red(self):
        self.assertEqual(A.esp32_pulse_step(self.new(), "Authorized", 10.0), ("AUTHORIZED", True))
        self.assertEqual(A.esp32_pulse_step(self.new(), "Blocked", 10.0), ("BLOCKED", True))

    def test_unknown_and_candidate_events_do_not_blink(self):
        for st in ("Unknown", "Candidate", "Profile Saved", ""):
            self.assertEqual(A.esp32_pulse_step(self.new(), st, 10.0), (None, False))

    def test_blink_lasts_2s(self):
        s = self.new(); A.esp32_pulse_step(s, "Authorized", 10.0)
        self.assertAlmostEqual(s["until"], 12.0)

    def test_green_never_cuts_red_short(self):
        s = self.new(); A.esp32_pulse_step(s, "Blocked", 10.0)
        self.assertEqual(A.esp32_pulse_step(s, "Authorized", 11.0), (None, False))
        self.assertEqual(A.esp32_pulse_step(s, "Authorized", 12.5), ("AUTHORIZED", True))   # red finished

    def test_red_replaces_green(self):
        s = self.new(); A.esp32_pulse_step(s, "Authorized", 10.0)
        self.assertEqual(A.esp32_pulse_step(s, "Blocked", 10.5), ("BLOCKED", True))


if __name__ == "__main__":
    unittest.main()
