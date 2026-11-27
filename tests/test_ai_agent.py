"""AI assistant tools (no AI provider needed).   python -m unittest tests.test_ai_agent -v"""
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smart_security.ai import ai_agent as A  # noqa: E402

NOW = datetime.now()
TODAY = NOW.strftime("%Y-%m-%d")
YDAY = (NOW - timedelta(days=1)).strftime("%Y-%m-%d")


def build_db(path):
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE people(person_id TEXT, name TEXT, status TEXT, department TEXT, created_at TEXT);
    CREATE TABLE events(id INTEGER PRIMARY KEY, person_name TEXT, camera_name TEXT, status TEXT, event_time TEXT,
                        person_id TEXT, camera_id INTEGER, image_filename TEXT, video_filename TEXT, match_source TEXT);
    CREATE TABLE person_appearance(event_id INTEGER, age INTEGER, age_range TEXT, gender TEXT, upper_color TEXT, lower_color TEXT);
    CREATE TABLE line_crossings(id INTEGER PRIMARY KEY, event_time TEXT, direction TEXT, person_id TEXT, person_name TEXT,
                                status TEXT, camera_name TEXT);
    CREATE TABLE access_history(id INTEGER PRIMARY KEY, person_key TEXT, person_id TEXT, person_name TEXT, person_type TEXT,
                                in_camera_id INTEGER, in_camera_name TEXT, in_time TEXT, in_snapshot TEXT, out_camera_id INTEGER,
                                out_camera_name TEXT, out_time TEXT, out_snapshot TEXT, status_note TEXT, created_at TEXT);
    CREATE TABLE app_settings(setting_key TEXT, setting_value TEXT);
    CREATE TABLE cameras(id INTEGER, name TEXT, status TEXT, enabled INTEGER);
    """)
    con.executemany("INSERT INTO people VALUES(?,?,?,?,?)", [
        ("P001", "Sasindu", "Authorized", "IT", ""), ("P003", "Tharindu", "Blocked", "", "")])
    ev = [  # (name, camera, status, time, pid, image)
        ("Sasindu", "Main", "Authorized", f"{TODAY} 09:00:00", "P001", "a.jpg"),
        ("Tharindu", "back", "Blocked", f"{TODAY} 11:10:00", "P003", "b.jpg"),
        ("Unknown", "back", "Unknown", f"{TODAY} 11:20:00", "U007", "c.jpg"),
        ("Tharindu", "back", "Candidate", f"{TODAY} 11:30:00", "", ""),
        ("Sasindu", "back", "Back View Saved", f"{TODAY} 11:40:00", "P001", ""),      # profile marker
        ("Unknown", "Main", "Unknown", f"{YDAY} 23:30:00", "U008", "d.jpg"),          # last night
        ("Sasindu", "Main", "Authorized", f"{YDAY} 15:00:00", "P001", ""),
    ]
    con.executemany("INSERT INTO events(person_name,camera_name,status,event_time,person_id,image_filename,video_filename,match_source)"
                    " VALUES(?,?,?,?,?,?,'','face')", ev)
    con.execute("INSERT INTO person_appearance VALUES(1, 30, '28-34', 'Male', 'maroon', 'black')")
    con.executemany("INSERT INTO line_crossings(event_time,direction,person_id,person_name,status,camera_name) VALUES(?,?,?,?,?,?)", [
        (f"{TODAY} 09:01:00", "IN", "P001", "Sasindu", "Authorized", "back"),
        (f"{TODAY} 11:21:00", "IN", "U007", "Unknown", "Unknown", "back"),
        (f"{TODAY} 11:50:00", "OUT", "P001", "Sasindu", "Authorized", "back")])
    con.executemany("INSERT INTO access_history(person_id,person_name,person_type,in_time,out_time,status_note,in_snapshot) VALUES(?,?,?,?,?,?,'')", [
        ("P001", "Sasindu", "Authorized", f"{TODAY} 09:01:00", f"{TODAY} 11:50:00", ""),
        ("U007", "Unknown", "Unknown", f"{TODAY} 11:21:00", None, "")])
    con.executemany("INSERT INTO app_settings VALUES(?,?)", [("alarm_enabled", "1"), ("esp32_camera", "73")])
    con.executemany("INSERT INTO cameras VALUES(?,?,?,?)", [(72, "Main", "Connected", 1), (73, "back", "Disconnected", 1)])
    con.commit()
    con.close()


class AiTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.db = str(Path(cls.dir.name) / "t.db")
        build_db(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def run_tool(self, name, **args):
        r = A.run_tool(self.db, name, args)
        self.assertNotIn("error", r, r)
        return r

    def test_profile_markers_are_not_visitors(self):
        r = self.run_tool("search_events", date=TODAY)
        self.assertEqual(r["total_matching"], 4)
        self.assertNotIn("Back View Saved", {e["status"] for e in r["events"]})
        self.assertEqual(self.run_tool("daily_summary", date=TODAY)["events_total"], 4)

    def test_overnight_time_window(self):
        r = self.run_tool("search_events", time_from="22:00", time_to="06:00")
        self.assertEqual(r["total_matching"], 1)

    def test_last_night_exact_range(self):
        r = self.run_tool("security_check", start=f"{YDAY} 18:00", end=f"{TODAY} 06:00")
        self.assertEqual(r["unknown"]["events"], 1)
        self.assertEqual(r["blocked"]["events"], 0)
        self.assertNotIn("inside_now", r)   # a past period says nothing about who is inside now

    def test_security_check_today(self):
        r = self.run_tool("security_check")
        self.assertEqual(r["blocked"]["events"], 1)
        self.assertEqual(r["blocked"]["people"][0]["person"], "P003")
        self.assertEqual(r["unknown"]["events"], 1)
        self.assertEqual(r["candidate_events"], 1)
        self.assertEqual(r["unknown_entries_in"], 1)
        self.assertEqual(r["inside_now"]["unknown"], 1)
        self.assertFalse(r["all_clear"])

    def test_candidate_status_filter(self):
        self.assertEqual(self.run_tool("search_events", status="candidate")["total_matching"], 1)

    def test_unknown_code_summary_without_face_gallery(self):
        r = self.run_tool("person_summary", person="U007")
        self.assertFalse(r["registered"])
        self.assertEqual(r["events_total"], 1)
        self.assertEqual(r["last_seen_camera"], "back")

    def test_person_by_first_name(self):
        r = self.run_tool("person_summary", person="tharindu")
        self.assertEqual(r["status"], "Blocked")
        self.assertEqual(r["events_total"], 1)   # the Candidate row is not under his ID

    def test_camera_activity(self):
        cams = {c["camera"]: c for c in self.run_tool("camera_activity")["cameras"]}
        self.assertEqual(cams["back"]["events"], 3)
        self.assertEqual(cams["back"]["IN"], 2)

    def test_system_status_esp32_camera(self):
        self.assertEqual(self.run_tool("system_status")["esp32_lights_camera"], "back (camera 73)")

    def test_knowledge_topics(self):
        r = self.run_tool("explain_system", topic="alarm_esp32")
        self.assertIn("2 seconds", r["text"])
        self.assertIn("119", A.KNOWLEDGE["emergency"])

    def test_names_masked(self):
        r = self.run_tool("search_events", status="blocked")
        self.assertEqual(r["events"][0]["person"], "P003")

    def test_duration_text(self):
        self.assertEqual(A._duration_text("2026-01-01 10:00:00", "2026-01-01 10:00:32"), "32 sec")
        self.assertEqual(A._duration_text("2026-01-01 10:00:00", "2026-01-01 11:23:00"), "1 h 23 min")
        visits = self.run_tool("visit_history", person="P001")["visits"]
        self.assertEqual(visits[0]["duration"], "2 h 49 min")

    def test_times_are_written_for_people(self):
        now = datetime(2026, 11, 25, 15, 0)
        self.assertEqual(A.human_time("2026-11-25 14:24:20", now), "2:24 PM (today)")
        self.assertEqual(A.human_time("2026-11-24 23:30:00", now), "11:30 PM (yesterday)")
        self.assertEqual(A.human_time("2026-11-23 09:05:00", now), "9:05 AM (Mon 23 Nov 2026)")
        self.assertEqual(A.human_time("2026-11-25", now), "2026-11-25")      # plain dates untouched
        ev = self.run_tool("search_events", status="blocked")["events"][0]
        self.assertEqual(ev["time"], "11:10 AM (today)")

    def test_very_short_visit_is_flagged(self):
        con = sqlite3.connect(self.db)
        con.execute("INSERT INTO access_history(person_id,person_name,person_type,in_time,out_time,status_note,in_snapshot) "
                    "VALUES('P001','Sasindu','Authorized',?,?,'','')", (f"{TODAY} 12:00:00", f"{TODAY} 12:00:30"))
        con.commit()
        con.close()
        try:
            v = [v for v in self.run_tool("visit_history", person="P001")["visits"] if v["duration"] == "30 sec"][0]
            self.assertIn("very short", v["state"])
        finally:
            con = sqlite3.connect(self.db)
            con.execute("DELETE FROM access_history WHERE out_time=?", (f"{TODAY} 12:00:30",))
            con.commit()
            con.close()

    def test_overload_is_retried(self):
        calls = []
        real_once, real_sleep = A._http_json_once, A.time.sleep

        def flaky(url, payload, headers):
            calls.append(1)
            if len(calls) < 3:
                raise A._Overloaded("high demand")
            return {"ok": True}
        A._http_json_once, A.time.sleep = flaky, lambda s: None
        try:
            self.assertEqual(A._http_json("u", {}, {}), {"ok": True})
            calls.clear()
            A._http_json_once = lambda *a: (_ for _ in ()).throw(A._Overloaded("x"))
            with self.assertRaises(A.AgentError):
                A._http_json("u", {}, {})
        finally:
            A._http_json_once, A.time.sleep = real_once, real_sleep

    def test_tool_schemas_valid_for_gemini(self):
        for t in A.TOOLS:
            A._gemini_schema(t["parameters"])
            self.assertIn(t["name"], A.TOOL_MAP)


if __name__ == "__main__":
    unittest.main()
