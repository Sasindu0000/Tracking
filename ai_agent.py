"""Smart Security - AI Assistant (chat agent over security.db).

The assistant answers questions such as
    "Who came in after 10 am today wearing a red top?"
    "How many people went IN and OUT yesterday?"
    "Who is inside right now?"
by letting a language model call a small set of READ-ONLY tools. The model never
sees the database file and never writes SQL: each tool runs a fixed,
parameterised SELECT on a read-only SQLite connection and returns at most
MAX_ROWS rows.

Providers (Settings -> AI Assistant):
    gemini  - Google Gemini API (free tier available in Google AI Studio)
    openai  - OpenAI API (paid)
    ollama  - local Ollama server (free, offline; OpenAI-compatible endpoint)
    custom  - any other OpenAI-compatible endpoint
Only the Python standard library is used for HTTP, so nothing extra has to be
installed.

Privacy:
    * Registered people's names are replaced by their IDs (P001 ...) before
      anything is sent to the provider, and put back locally in the answer
      ("Hide names from the AI provider", ON by default).
    * Never sent: face embeddings, photos, passwords / users table, RTSP URLs,
      e-mail addresses, file paths.

API key: environment variable (GEMINI_API_KEY / OPENAI_API_KEY / AI_API_KEY)
or the local file ai_api_key.txt next to app.py (written from Settings).
The key is never stored in security.db.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
KEY_FILE = BASE_DIR / "ai_api_key.txt"
MAX_ROWS = 50
MAX_STEPS = 5            # model turns per question (tool rounds + final answer)
MAX_CALLS_PER_STEP = 4
HTTP_TIMEOUT = 60

PROVIDERS = {
    "gemini": {"label": "Google Gemini", "default_model": "gemini-flash-lite-latest", "key_env": ("GEMINI_API_KEY", "GOOGLE_API_KEY")},
    "openai": {"label": "OpenAI", "default_model": "gpt-4o-mini", "base_url": "https://api.openai.com/v1", "key_env": ("OPENAI_API_KEY",)},
    "ollama": {"label": "Ollama (local, offline)", "default_model": "qwen2.5:3b", "base_url": "http://localhost:11434/v1", "key_env": ()},
    "custom": {"label": "Custom (OpenAI-compatible)", "default_model": "", "base_url": "", "key_env": ()},
}


class AgentError(Exception):
    """An error that can be shown to the user as-is."""


# --------------------------------------------------------------------------- API key

def load_api_key(provider):
    for name in PROVIDERS.get(provider, {}).get("key_env", ()) + ("AI_API_KEY",):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    except (OSError, IndexError):
        return ""


def key_source(provider):
    for name in PROVIDERS.get(provider, {}).get("key_env", ()) + ("AI_API_KEY",):
        if os.environ.get(name, "").strip():
            return "environment variable " + name
    return "ai_api_key.txt" if load_api_key(provider) else ""


def save_api_key(key):
    key = (key or "").strip()
    if not key:
        try:
            KEY_FILE.unlink()
        except OSError:
            pass
        return
    if len(key) > 300 or any(ch.isspace() for ch in key):
        raise AgentError("That does not look like an API key.")
    KEY_FILE.write_text(key + "\n", encoding="utf-8")


def masked_key(provider):
    key = load_api_key(provider)
    if not key:
        return ""
    return key[:4] + "…" + key[-4:] if len(key) > 10 else "…" * 3


# --------------------------------------------------------------------------- database helpers

def _connect_ro(db_path):
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=3)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only = ON")
    return con


def _table_exists(con, name):
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _valid_date(value):
    try:
        return datetime.strptime(str(value).strip(), "%Y-%m-%d").strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return None


def _valid_time(value):
    text = str(value or "").strip()
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I %p", "%H"):
        try:
            return datetime.strptime(text.upper(), fmt).strftime("%H:%M:%S")
        except ValueError:
            continue
    return None


def _limit(value, default=20):
    try:
        return max(1, min(MAX_ROWS, int(value)))
    except (TypeError, ValueError):
        return default


STATUS_SQL = {
    "authorized": "lower({c})='authorized'",
    "blocked": "lower({c}) IN ('blocked','denied','unauthorized')",
    "unknown": "(lower(COALESCE({c},'')) IN ('unknown','not found',''))",
}


class People:
    """Registered people (for name <-> ID masking)."""

    def __init__(self, con):
        self.by_id, self.by_name = {}, {}
        for row in con.execute("SELECT person_id, name, status FROM people"):
            pid, name = str(row["person_id"] or "").strip(), str(row["name"] or "").strip()
            if pid and name:
                self.by_id[pid.upper()] = {"name": name, "status": row["status"] or ""}
                self.by_name[name.lower()] = pid.upper()
        # Unique first names also work ("Sasindu" for "Sasindu Perera").
        firsts = {}
        for name, pid in self.by_name.items():
            first = name.split()[0]
            firsts.setdefault(first, set()).add(pid)
        for first, pids in firsts.items():
            if len(pids) == 1 and first not in self.by_name:
                self.by_name[first] = next(iter(pids))

    def resolve(self, text):
        """Name or ID -> 'P001' (registered) / 'U007' (unknown code); other text is returned as-is."""
        value = str(text or "").strip()
        if not value:
            return None
        upper = value.upper()
        if upper in self.by_id or re.fullmatch(r"U\d+", upper):
            return upper
        return self.by_name.get(value.lower(), value)

    def mask_text(self, text):
        """Replace registered names in free text with their IDs."""
        if not text:
            return text
        for name in sorted(self.by_name, key=len, reverse=True):
            text = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", self.by_name[name], text, flags=re.IGNORECASE)
        return text

    def unmask_text(self, text):
        """P001 -> 'Sasindu (P001)' in the model's answer."""
        if not text or not self.by_id:
            return text
        pattern = r"\b(" + "|".join(re.escape(pid) for pid in sorted(self.by_id, key=len, reverse=True)) + r")\b"

        def repl(match):
            pid = match.group(1).upper()
            start = match.start()
            before = text[max(0, start - len(self.by_id[pid]["name"]) - 2):start]
            if self.by_id[pid]["name"].lower() in before.lower():
                return match.group(0)  # already "Name (P001)"
            return f"{self.by_id[pid]['name']} ({pid})"
        return re.sub(pattern, repl, text, flags=re.IGNORECASE)


def _who(row_id, row_name, people, mask):
    """Person label sent to the model."""
    pid = str(row_id or "").strip().upper()
    name = str(row_name or "").strip()
    if pid and pid in people.by_id:
        return pid if mask else f"{people.by_id[pid]['name']} ({pid})"
    if pid and re.fullmatch(r"U\d+", pid):
        return pid
    if not name or name.lower() in ("unknown", "none", "null", "-"):
        return "Unknown"
    resolved = people.by_name.get(name.lower())
    if resolved:
        return resolved if mask else f"{name} ({resolved})"
    return "Unknown"


def _person_filter(people, person, id_col, name_col):
    pid = people.resolve(person)
    if not pid:
        return None, []
    if pid in people.by_id:
        return f"(upper({id_col})=? OR lower({name_col})=?)", [pid, people.by_id[pid]["name"].lower()]
    if re.fullmatch(r"U\d+", pid):
        return f"upper({id_col})=?", [pid]
    if pid.lower() == "unknown":
        return f"lower(COALESCE({name_col},'')) IN ('unknown','')", []
    return f"lower({name_col}) LIKE ?", [f"%{pid.lower()}%"]


def _time_filters(args, col, where, params):
    d_from, d_to = _valid_date(args.get("date_from")), _valid_date(args.get("date_to"))
    if args.get("date") and not d_from and not d_to:
        d_from = d_to = _valid_date(args.get("date"))
    if d_from:
        where.append(f"date({col}) >= ?")
        params.append(d_from)
    if d_to:
        where.append(f"date({col}) <= ?")
        params.append(d_to)
    t_from, t_to = _valid_time(args.get("time_from")), _valid_time(args.get("time_to"))
    if t_from:
        where.append(f"time({col}) >= ?")
        params.append(t_from)
    if t_to:
        where.append(f"time({col}) <= ?")
        params.append(t_to)


# --------------------------------------------------------------------------- tools

def tool_search_events(con, people, mask, args):
    where, params = [], []
    _time_filters(args, "e.event_time", where, params)
    status = str(args.get("status") or "").lower()
    if status in STATUS_SQL:
        where.append(STATUS_SQL[status].format(c="e.status"))
    if args.get("person"):
        clause, p = _person_filter(people, args["person"], "e.person_id", "e.person_name")
        if clause:
            where.append(clause)
            params += p
    if args.get("camera"):
        where.append("lower(e.camera_name) LIKE ?")
        params.append(f"%{str(args['camera']).lower()}%")
    if str(args.get("gender") or "").lower() in ("male", "female"):
        where.append("lower(a.gender)=?")
        params.append(str(args["gender"]).lower())
    for key, op in (("age_min", ">="), ("age_max", "<=")):
        try:
            value = int(args[key])
        except (KeyError, TypeError, ValueError):
            continue
        where.append(f"a.age {op} ?")
        params.append(value)
    for key, col in (("top_color", "a.upper_color"), ("bottom_color", "a.lower_color")):
        if args.get(key):
            where.append(f"lower({col}) LIKE ?")
            params.append(f"%{str(args[key]).lower().strip()}%")
    sql_where = (" WHERE " + " AND ".join(where)) if where else ""
    base = f" FROM events e LEFT JOIN person_appearance a ON a.event_id=e.id{sql_where}"
    total = con.execute("SELECT COUNT(*)" + base, params).fetchone()[0]
    order = "ASC" if str(args.get("order") or "").lower() == "oldest" else "DESC"
    rows = con.execute(
        "SELECT e.id, e.event_time, e.status, e.person_id, e.person_name, e.camera_name, "
        "COALESCE(e.image_filename,'') <> '' AS has_image, COALESCE(e.video_filename,'') <> '' AS has_video, "
        "a.age_range, a.gender, a.upper_color, a.lower_color" + base + f" ORDER BY e.event_time {order}, e.id {order} LIMIT ?",
        params + [_limit(args.get("limit"))]).fetchall()
    return {"total_matching": total, "returned": len(rows), "events": [{
        "ref": f"E{r['id']}", "photo": bool(r["has_image"]), "video": bool(r["has_video"]),
        "time": r["event_time"], "status": r["status"], "person": _who(r["person_id"], r["person_name"], people, mask),
        "camera": r["camera_name"], "age": r["age_range"] or None, "gender": r["gender"] or None,
        "top_colour": r["upper_color"] or None, "bottom_colour": r["lower_color"] or None,
    } for r in rows]}


def _crossing_where(people, args):
    where, params = [], []
    _time_filters(args, "event_time", where, params)
    direction = str(args.get("direction") or "").upper()
    if direction in ("IN", "OUT"):
        where.append("direction=?")
        params.append(direction)
    status = str(args.get("status") or "").lower()
    if status in STATUS_SQL:
        where.append(STATUS_SQL[status].format(c="status"))
    if args.get("person"):
        clause, p = _person_filter(people, args["person"], "person_id", "person_name")
        if clause:
            where.append(clause)
            params += p
    if args.get("camera"):
        where.append("lower(camera_name) LIKE ?")
        params.append(f"%{str(args['camera']).lower()}%")
    return (" WHERE " + " AND ".join(where)) if where else "", params


def tool_count_crossings(con, people, mask, args):
    if not _table_exists(con, "line_crossings"):
        return {"error": "IN/OUT line counting has no data yet."}
    sql_where, params = _crossing_where(people, args)
    group = str(args.get("group_by") or "none").lower()
    totals = {r["direction"]: r["n"] for r in con.execute(
        f"SELECT direction, COUNT(*) n FROM line_crossings{sql_where} GROUP BY direction", params)}
    result = {"IN": totals.get("IN", 0), "OUT": totals.get("OUT", 0)}
    group_sql = {"hour": "strftime('%H:00', event_time)", "day": "date(event_time)",
                 "camera": "camera_name", "person": "COALESCE(NULLIF(person_id,''), person_name)"}.get(group)
    if group_sql:
        rows = con.execute(
            f"SELECT {group_sql} g, SUM(direction='IN') n_in, SUM(direction='OUT') n_out, MIN(person_name) pname "
            f"FROM line_crossings{sql_where} GROUP BY g ORDER BY " + ("g" if group in ("hour", "day") else "COUNT(*) DESC") + " LIMIT ?",
            params + [MAX_ROWS]).fetchall()
        result["groups"] = [{
            group: (_who(r["g"], r["pname"], people, mask) if group == "person" else r["g"]),
            "IN": r["n_in"] or 0, "OUT": r["n_out"] or 0} for r in rows]
    return result


def tool_list_crossings(con, people, mask, args):
    if not _table_exists(con, "line_crossings"):
        return {"error": "IN/OUT line counting has no data yet."}
    sql_where, params = _crossing_where(people, args)
    total = con.execute(f"SELECT COUNT(*) FROM line_crossings{sql_where}", params).fetchone()[0]
    order = "ASC" if str(args.get("order") or "").lower() == "oldest" else "DESC"
    rows = con.execute(f"SELECT event_time, direction, person_id, person_name, status, camera_name FROM line_crossings{sql_where} "
                       f"ORDER BY event_time {order}, id {order} LIMIT ?", params + [_limit(args.get("limit"))]).fetchall()
    return {"total_matching": total, "returned": len(rows), "crossings": [{
        "time": r["event_time"], "direction": r["direction"], "person": _who(r["person_id"], r["person_name"], people, mask),
        "status": r["status"], "camera": r["camera_name"]} for r in rows]}


def _pair_hours(con):
    try:
        row = con.execute("SELECT setting_value FROM app_settings WHERE setting_key='access_pair_hours'").fetchone()
        return max(1, min(168, int(row[0]))) if row else 24
    except (sqlite3.Error, TypeError, ValueError):
        return 24


def _minutes_between(start, end):
    try:
        a = datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
        b = datetime.strptime(end, "%Y-%m-%d %H:%M:%S") if end else datetime.now()
        return max(0, int((b - a).total_seconds() // 60))
    except (TypeError, ValueError):
        return None


def tool_who_is_inside(con, people, mask, args):
    if not _table_exists(con, "access_history"):
        return {"inside": [], "note": "Access History has no data yet."}
    hours = _pair_hours(con)
    since = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    rows = con.execute(
        """SELECT id, person_id, person_name, person_type, in_time, in_camera_name, COALESCE(in_snapshot,'') <> '' AS has_photo FROM access_history
           WHERE in_time IS NOT NULL AND out_time IS NULL AND COALESCE(status_note,'')='' AND in_time >= ?
           ORDER BY in_time DESC LIMIT ?""", (since, MAX_ROWS)).fetchall()
    return {"count": len(rows), "window_hours": hours, "inside": [{
        "ref": f"A{r['id']}", "photo": bool(r["has_photo"]),
        "person": _who(r["person_id"], r["person_name"], people, mask), "type": r["person_type"],
        "entered": r["in_time"], "minutes_inside": _minutes_between(r["in_time"], None), "camera": r["in_camera_name"],
    } for r in rows], "note": "Based on IN/OUT line crossings; someone who left without crossing the OUT line may still be listed."}


def tool_visit_history(con, people, mask, args):
    if not _table_exists(con, "access_history"):
        return {"visits": [], "note": "Access History has no data yet."}
    where, params = [], []
    _time_filters(args, "COALESCE(in_time, out_time)", where, params)
    if args.get("person"):
        clause, p = _person_filter(people, args["person"], "person_id", "person_name")
        if clause:
            where.append(clause)
            params += p
    ptype = str(args.get("person_type") or "").capitalize()
    if ptype in ("Authorized", "Blocked", "Unknown"):
        where.append("person_type=?")
        params.append(ptype)
    sql_where = (" WHERE " + " AND ".join(where)) if where else ""
    rows = con.execute(f"""SELECT id, person_id, person_name, person_type, in_time, out_time, in_camera_name, out_camera_name, status_note,
                                  (COALESCE(in_snapshot,'') <> '' OR COALESCE(out_snapshot,'') <> '') AS has_photo
                           FROM access_history{sql_where} ORDER BY COALESCE(in_time, out_time) DESC LIMIT ?""",
                       params + [MAX_ROWS * 4]).fetchall()
    visits = []
    try:
        min_minutes = int(args.get("min_minutes")) if args.get("min_minutes") not in (None, "") else None
    except (TypeError, ValueError):
        min_minutes = None
    for r in rows:
        minutes = _minutes_between(r["in_time"], r["out_time"]) if r["in_time"] else None
        if min_minutes is not None and (minutes is None or minutes < min_minutes):
            continue
        state = "inside" if r["in_time"] and not r["out_time"] and not r["status_note"] else (
            "left" if r["out_time"] and r["in_time"] else ("exit only" if r["out_time"] else "no exit recorded"))
        visits.append({"ref": f"A{r['id']}", "photo": bool(r["has_photo"]),
                       "person": _who(r["person_id"], r["person_name"], people, mask), "type": r["person_type"],
                       "in": r["in_time"], "out": r["out_time"], "minutes": minutes, "state": state,
                       "in_camera": r["in_camera_name"] or None, "out_camera": r["out_camera_name"] or None})
        if len(visits) >= _limit(args.get("limit")):
            break
    return {"returned": len(visits), "visits": visits}


def tool_person_summary(con, people, mask, args):
    pid = people.resolve(args.get("person"))
    if not pid:
        return {"error": "Give a person ID (P001), an unknown visitor code (U007) or a registered name."}
    out = {"person": pid}
    today = datetime.now().strftime("%Y-%m-%d")
    if pid in people.by_id:
        row = con.execute("SELECT person_id, status, department, created_at FROM people WHERE upper(person_id)=?", (pid,)).fetchone()
        out.update({"registered": True, "status": row["status"], "department": row["department"] or None})
        if not mask:
            out["name"] = people.by_id[pid]["name"]
        ev_where, ev_params = "(upper(e.person_id)=? OR lower(e.person_name)=?)", [pid, people.by_id[pid]["name"].lower()]
        ev = con.execute(f"SELECT COUNT(*) n, MAX(event_time) last FROM events e WHERE {ev_where}", ev_params).fetchone()
        last_ev = con.execute(f"""SELECT id, COALESCE(image_filename,'') <> '' AS has_image, COALESCE(video_filename,'') <> '' AS has_video
                                  FROM events e WHERE {ev_where} ORDER BY event_time DESC, id DESC LIMIT 1""", ev_params).fetchone()
        if last_ev:
            out["last_event"] = {"ref": f"E{last_ev['id']}", "photo": bool(last_ev["has_image"]), "video": bool(last_ev["has_video"])}
        ev_today = con.execute(f"SELECT COUNT(*) FROM events e WHERE {ev_where} AND date(event_time)=?", ev_params + [today]).fetchone()[0]
        out.update({"events_total": ev["n"], "events_today": ev_today, "last_seen": ev["last"]})
        last_app = con.execute(f"""SELECT a.age_range, a.gender, a.upper_color, a.lower_color, e.event_time
                                   FROM person_appearance a JOIN events e ON e.id=a.event_id WHERE {ev_where}
                                   ORDER BY e.id DESC LIMIT 1""", ev_params).fetchone()
        if last_app:
            out["last_appearance"] = {"time": last_app["event_time"], "age": last_app["age_range"] or None, "gender": last_app["gender"] or None,
                                      "top_colour": last_app["upper_color"] or None, "bottom_colour": last_app["lower_color"] or None}
        id_clause, id_params = "(upper(person_id)=? OR lower(person_name)=?)", ev_params
    elif re.fullmatch(r"U\d+", pid):
        row = con.execute("SELECT first_seen, last_seen FROM unknown_faces WHERE upper(code)=?", (pid,)).fetchone() \
            if _table_exists(con, "unknown_faces") else None
        if row is None:
            return {"person": pid, "error": "No unknown visitor with this code."}
        out.update({"registered": False, "type": "Unknown visitor", "first_seen": row["first_seen"], "last_seen": row["last_seen"]})
        id_clause, id_params = "upper(person_id)=?", [pid]
    else:
        return {"error": f"No registered person or visitor code matches '{args.get('person')}'."}
    if _table_exists(con, "line_crossings"):
        for direction in ("IN", "OUT"):
            r = con.execute(f"SELECT COUNT(*) n, MAX(event_time) last FROM line_crossings WHERE {id_clause} AND direction=?",
                            id_params + [direction]).fetchone()
            out[f"crossings_{direction.lower()}"] = r["n"]
            out[f"last_{direction.lower()}"] = r["last"]
    if _table_exists(con, "access_history"):
        r = con.execute(f"SELECT COUNT(*) n FROM access_history WHERE {id_clause} AND date(COALESCE(in_time,out_time))=?",
                        id_params + [today]).fetchone()
        out["visits_today"] = r["n"]
    return out


def tool_list_people(con, people, mask, args):
    where, params = "", []
    status = str(args.get("status") or "").capitalize()
    if status in ("Authorized", "Blocked", "Unknown"):
        where, params = " WHERE status=?", [status]
    rows = con.execute(f"SELECT person_id, name, status, department FROM people{where} ORDER BY person_id LIMIT ?",
                       params + [MAX_ROWS]).fetchall()
    return {"count": len(rows), "people": [{
        "person": r["person_id"] if mask else f"{r['name']} ({r['person_id']})", "status": r["status"],
        "department": r["department"] or None} for r in rows]}


def tool_daily_summary(con, people, mask, args):
    day = _valid_date(args.get("date")) or datetime.now().strftime("%Y-%m-%d")
    out = {"date": day}
    rows = con.execute("SELECT status, COUNT(*) n FROM events WHERE date(event_time)=? GROUP BY status", (day,)).fetchall()
    out["events_by_status"] = {r["status"]: r["n"] for r in rows}
    out["events_total"] = sum(out["events_by_status"].values())
    hours = {}
    for r in con.execute("SELECT strftime('%H', event_time) h, COUNT(*) n FROM events WHERE date(event_time)=? GROUP BY h", (day,)):
        hours[r["h"]] = hours.get(r["h"], 0) + r["n"]
    if _table_exists(con, "line_crossings"):
        c = {r["direction"]: r["n"] for r in con.execute(
            "SELECT direction, COUNT(*) n FROM line_crossings WHERE date(event_time)=? GROUP BY direction", (day,))}
        out["crossings"] = {"IN": c.get("IN", 0), "OUT": c.get("OUT", 0)}
        out["unknown_crossings_in"] = con.execute(
            "SELECT COUNT(*) FROM line_crossings WHERE date(event_time)=? AND direction='IN' AND lower(COALESCE(person_name,'')) IN ('unknown','')",
            (day,)).fetchone()[0]
        for r in con.execute("SELECT strftime('%H', event_time) h, COUNT(*) n FROM line_crossings WHERE date(event_time)=? GROUP BY h", (day,)):
            hours[r["h"]] = hours.get(r["h"], 0) + r["n"]
    if hours:
        busiest = max(hours, key=hours.get)
        out["busiest_hour"] = f"{busiest}:00-{busiest}:59"
    if _table_exists(con, "access_history"):
        out["visits"] = con.execute("SELECT COUNT(*) FROM access_history WHERE date(COALESCE(in_time,out_time))=?", (day,)).fetchone()[0]
    if _table_exists(con, "unknown_faces"):
        new = [r["code"] for r in con.execute("SELECT code FROM unknown_faces WHERE date(first_seen)=? ORDER BY id LIMIT ?", (day, MAX_ROWS))]
        out["new_unknown_visitors"] = new
    known = con.execute("""SELECT DISTINCT person_id, person_name FROM events WHERE date(event_time)=?
                           AND lower(COALESCE(person_name,'')) NOT IN ('unknown','')""", (day,)).fetchall()
    out["registered_people_seen"] = sorted({_who(r["person_id"], r["person_name"], people, mask) for r in known})
    return out


def tool_system_status(con, people, mask, args):
    settings = {r["setting_key"]: r["setting_value"] for r in con.execute("SELECT setting_key, setting_value FROM app_settings")}
    on = lambda key, default="0": settings.get(key, default) == "1"
    cameras = [{"camera": r["name"], "status": r["status"], "enabled": bool(r["enabled"])}
               for r in con.execute("SELECT name, status, enabled FROM cameras ORDER BY id")]
    return {"now": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "cameras": cameras,
            "alarm_on": on("alarm_enabled"), "face_detection": on("face_detection", "1"),
            "face_recognition": on("face_recognition", "1"), "anti_spoofing": on("anti_spoofing"),
            "person_detection": on("person_detection"), "event_logging": on("event_logging", "1"),
            "video_saving": on("video_logging"), "line_counting": on("line_counting"),
            "access_history": on("access_history"), "registered_people": len(people.by_id)}


_DATE = {"type": "string", "description": "Date YYYY-MM-DD (local time)."}
_TIME = {"type": "string", "description": "Time of day HH:MM, 24-hour (local time)."}
_PERSON = {"type": "string", "description": "Registered person ID like P001, unknown visitor code like U007, or 'Unknown'."}
_STATUS = {"type": "string", "enum": ["authorized", "blocked", "unknown"]}
_LIMIT = {"type": "integer", "description": f"Max rows (1-{MAX_ROWS}, default 20)."}

TOOLS = [
    {"name": "search_events", "fn": tool_search_events,
     "description": "Search face-recognition events (a person seen by a camera) with optional appearance filters: "
                    "estimated age, gender, top (shirt) colour and bottom (trousers) colour. Returns newest first.",
     "parameters": {"type": "object", "properties": {
         "date_from": _DATE, "date_to": _DATE, "time_from": _TIME, "time_to": _TIME, "status": _STATUS,
         "person": _PERSON, "camera": {"type": "string"}, "gender": {"type": "string", "enum": ["male", "female"]},
         "age_min": {"type": "integer"}, "age_max": {"type": "integer"},
         "top_color": {"type": "string", "description": "e.g. red, blue, navy, black, white, grey, green"},
         "bottom_color": {"type": "string"}, "order": {"type": "string", "enum": ["newest", "oldest"]}, "limit": _LIMIT}}},
    {"name": "count_crossings", "fn": tool_count_crossings,
     "description": "Count IN and OUT line crossings (people entering / leaving), optionally grouped by hour, day, person or camera.",
     "parameters": {"type": "object", "properties": {
         "date_from": _DATE, "date_to": _DATE, "time_from": _TIME, "time_to": _TIME,
         "direction": {"type": "string", "enum": ["IN", "OUT"]}, "status": _STATUS, "person": _PERSON,
         "camera": {"type": "string"}, "group_by": {"type": "string", "enum": ["none", "hour", "day", "person", "camera"]}}}},
    {"name": "list_crossings", "fn": tool_list_crossings,
     "description": "List individual IN/OUT line crossings with time, direction, person and camera.",
     "parameters": {"type": "object", "properties": {
         "date_from": _DATE, "date_to": _DATE, "time_from": _TIME, "time_to": _TIME,
         "direction": {"type": "string", "enum": ["IN", "OUT"]}, "status": _STATUS, "person": _PERSON,
         "camera": {"type": "string"}, "order": {"type": "string", "enum": ["newest", "oldest"]}, "limit": _LIMIT}}},
    {"name": "who_is_inside", "fn": tool_who_is_inside,
     "description": "People who are inside right now (crossed IN and not yet OUT), with entry time and minutes inside.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "visit_history", "fn": tool_visit_history,
     "description": "Visits from Access History: IN time, OUT time and duration in minutes for each visit.",
     "parameters": {"type": "object", "properties": {
         "person": _PERSON, "date_from": _DATE, "date_to": _DATE,
         "person_type": {"type": "string", "enum": ["Authorized", "Blocked", "Unknown"]},
         "min_minutes": {"type": "integer", "description": "Only visits at least this long."}, "limit": _LIMIT}}},
    {"name": "person_summary", "fn": tool_person_summary,
     "description": "Everything about one person: registered status, last seen, events today, IN/OUT counts, visits today, "
                    "last appearance (colours, age). Also works for unknown visitor codes (U007): first and last seen.",
     "parameters": {"type": "object", "properties": {"person": _PERSON}, "required": ["person"]}},
    {"name": "list_people", "fn": tool_list_people,
     "description": "List registered people with their ID and status (Authorized / Blocked).",
     "parameters": {"type": "object", "properties": {"status": {"type": "string", "enum": ["Authorized", "Blocked", "Unknown"]}}}},
    {"name": "daily_summary", "fn": tool_daily_summary,
     "description": "Summary of one day: events by status, IN/OUT counts, unknown entries, busiest hour, visits, "
                    "new unknown visitors and registered people seen. Call twice to compare two days.",
     "parameters": {"type": "object", "properties": {"date": _DATE}}},
    {"name": "system_status", "fn": tool_system_status,
     "description": "Current system status: cameras (connected or not), alarm on/off and which detection features are on.",
     "parameters": {"type": "object", "properties": {}}},
]
TOOL_MAP = {t["name"]: t for t in TOOLS}


def run_tool(db_path, name, args, mask=True):
    """Execute one tool on a read-only connection. Always returns a JSON-able dict."""
    tool = TOOL_MAP.get(name)
    if tool is None:
        return {"error": f"Unknown tool {name}."}
    try:
        con = _connect_ro(db_path)
        try:
            return tool["fn"](con, People(con), mask, dict(args or {}))
        finally:
            con.close()
    except sqlite3.Error as exc:
        return {"error": f"Database error: {exc}"}
    except Exception as exc:  # a broken tool must not crash the chat
        return {"error": f"Tool failed: {exc}"}


# --------------------------------------------------------------------------- providers

def _http_json(url, payload, headers):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:600]
        try:
            message = json.loads(body).get("error", {}).get("message", body)
        except (ValueError, AttributeError):
            message = body
        if exc.code == 429:
            raise AgentError("The AI provider's free limit was reached (too many requests). Try again later or tomorrow.")
        if exc.code in (401, 403):
            raise AgentError("The API key was rejected. Check it in System Settings → AI Assistant.")
        if exc.code == 404:
            raise AgentError(f"Model not found. Check the model name in System Settings → AI Assistant. ({message})")
        raise AgentError(f"AI provider error {exc.code}: {message}")
    except urllib.error.URLError as exc:
        raise AgentError(f"Cannot reach the AI provider ({exc.reason}). Check the internet connection"
                         " (or that Ollama is running for the local option).")
    except TimeoutError:
        raise AgentError("The AI provider did not answer in time. Try again.")


def _gemini_schema(schema):
    """JSON schema -> Gemini OpenAPI subset (upper-case types)."""
    out = {}
    for key, value in schema.items():
        if key == "type":
            out["type"] = str(value).upper()
        elif key == "properties":
            out["properties"] = {k: _gemini_schema(v) for k, v in value.items()}
        elif key in ("description", "enum", "required", "items"):
            out[key] = _gemini_schema(value) if key == "items" else value
    if out.get("type") == "OBJECT" and not out.get("properties"):
        out.pop("properties", None)
    return out


class GeminiProvider:
    """Google Gemini generateContent REST API with function calling."""

    def __init__(self, model, api_key):
        self.model, self.key = model, api_key
        self.contents = []

    def start(self, system, history, question):
        self.system = system
        for role, text in history:
            self.contents.append({"role": "user" if role == "user" else "model", "parts": [{"text": text}]})
        self.contents.append({"role": "user", "parts": [{"text": question}]})

    def step(self, use_tools=True):
        payload = {"systemInstruction": {"parts": [{"text": self.system}]}, "contents": self.contents,
                   "generationConfig": {"temperature": 0.2}}
        if use_tools:
            payload["tools"] = [{"functionDeclarations": [
                {"name": t["name"], "description": t["description"], "parameters": _gemini_schema(t["parameters"])}
                for t in TOOLS]}]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        data = _http_json(url, payload, {"x-goog-api-key": self.key})
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason")
            raise AgentError("The AI provider returned no answer" + (f" ({reason})." if reason else "."))
        content = candidates[0].get("content") or {"role": "model", "parts": []}
        content.setdefault("role", "model")
        # Keep the model turn exactly as returned (Gemini needs its thought signatures back).
        self.contents.append(content)
        calls, texts = [], []
        for part in content.get("parts") or []:
            if "functionCall" in part:
                fc = part["functionCall"]
                calls.append({"id": fc.get("id"), "name": fc.get("name"), "args": fc.get("args") or {}})
            elif part.get("text") and not part.get("thought"):
                texts.append(part["text"])
        return "".join(texts).strip(), calls

    def add_results(self, results):
        parts = []
        for call, result in results:
            response = {"name": call["name"], "response": {"result": result}}
            if call.get("id"):
                response["id"] = call["id"]
            parts.append({"functionResponse": response})
        self.contents.append({"role": "user", "parts": parts})


class OpenAICompatProvider:
    """OpenAI /chat/completions with tools (also Ollama and other compatible servers)."""

    def __init__(self, model, api_key, base_url):
        self.model, self.key = model, api_key
        self.base_url = (base_url or "").rstrip("/")
        self.messages = []

    def start(self, system, history, question):
        self.messages.append({"role": "system", "content": system})
        for role, text in history:
            self.messages.append({"role": "user" if role == "user" else "assistant", "content": text})
        self.messages.append({"role": "user", "content": question})

    def step(self, use_tools=True):
        payload = {"model": self.model, "messages": self.messages, "temperature": 0.2}
        if use_tools:
            payload["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in TOOLS]
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        data = _http_json(self.base_url + "/chat/completions", payload, headers)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise AgentError("The AI provider returned an unexpected answer.")
        self.messages.append({k: v for k, v in message.items() if k in ("role", "content", "tool_calls")})
        calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            calls.append({"id": tc.get("id"), "name": fn.get("name"), "args": args})
        return (message.get("content") or "").strip(), calls

    def add_results(self, results):
        for call, result in results:
            self.messages.append({"role": "tool", "tool_call_id": call.get("id") or call["name"],
                                  "content": json.dumps(result, ensure_ascii=False, default=str)})


def make_provider(config):
    provider = config.get("provider", "gemini")
    info = PROVIDERS.get(provider)
    if info is None:
        raise AgentError("Unknown AI provider.")
    model = (config.get("model") or info["default_model"]).strip()
    if not model:
        raise AgentError("Set a model name in System Settings → AI Assistant.")
    key = load_api_key(provider)
    if provider in ("gemini", "openai") and not key:
        raise AgentError("No API key yet. An admin can add it in System Settings → AI Assistant.")
    if provider == "gemini":
        return GeminiProvider(model, key)
    base_url = (config.get("base_url") or info.get("base_url") or "").strip()
    if not base_url:
        raise AgentError("Set the server URL in System Settings → AI Assistant.")
    return OpenAICompatProvider(model, key, base_url)


# --------------------------------------------------------------------------- agent loop

def system_prompt(mask):
    now = datetime.now()
    return f"""You are "Smart Assistant", the friendly helper inside a home security system (Smart Security) in Sri Lanka.
Current local date and time: {now:%A %Y-%m-%d %H:%M}. "Today" is {now:%Y-%m-%d}, "yesterday" is {(now - timedelta(days=1)):%Y-%m-%d}.

Personality: warm, calm and helpful, like a friendly security guard who knows the house well.
- Greet back when greeted (e.g. "Ayubowan! 😊"), and you may chat briefly, but stay on the topic of the home's security.
- Be reassuring: if nothing unusual happened, say so. If there was an Unknown or Blocked person, state it clearly and calmly, and suggest checking the snapshot or video.
- Keep answers short and easy to read; a short list for several items. One or two emojis at most.
- Answer in the same language and style the user writes in (English, Sinhala or Singlish).

Data (use ONLY these tools; always call one before answering a question about data, never invent people, times or numbers):
- search_events: people recognised by face (with estimated age, gender, top/bottom clothes colour)
- count_crossings / list_crossings: IN and OUT line crossings (entering / leaving)
- who_is_inside, visit_history: Access History visits (IN time, OUT time, duration)
- person_summary, list_people: one person / registered people
- daily_summary: one day's totals; system_status: cameras and alarm state
If a tool returns nothing, say kindly that there is no record for that.

People: P001 = registered person, U007 = unknown visitor (temporary code), "Unknown" = not recognised.
{"Names are hidden from you; refer to people by their ID exactly as given (the app shows their names)." if mask else ""}
Age and clothes colour are automatic estimates; say "about" for ages. All times are local; write them like 10:15 AM.

Photos and videos: tool rows have a "ref" (E152 = event, A12 = visit) and say whether a photo/video exists.
When it helps (the user asks to see someone, or you mention a specific Unknown/Blocked person), put the ref in square brackets
right after that item, e.g. "10:42 AM – Unknown person at Entrance [E152]". The app turns it into the photo / video.
Use only refs returned by the tools, at most 6 per answer. Never write file names or links.

You can only read data: you cannot change settings, delete anything or control the alarm."""


def ask(db_path, question, history=None, config=None, provider=None):
    """Answer one question. history = [(role, text), ...] of earlier turns (newest last).

    Returns {"answer", "tools": [names], "requests": n}.
    Raises AgentError with a user-readable message on configuration / provider problems.
    """
    config = dict(config or {})
    question = (question or "").strip()
    if not question:
        raise AgentError("Type a question first.")
    if len(question) > 1000:
        raise AgentError("The question is too long (max 1000 characters).")
    mask = str(config.get("mask_names", "1")) == "1"
    con = _connect_ro(db_path)
    try:
        people = People(con)
    finally:
        con.close()
    send = people.mask_text if mask else (lambda t: t)
    provider = provider or make_provider(config)
    provider.start(system_prompt(mask), [(r, send(t)) for r, t in (history or [])[-6:]], send(question))
    used, requests, seen = [], 0, {}
    for step in range(MAX_STEPS):
        last = step == MAX_STEPS - 1
        text, calls = provider.step(use_tools=not last)
        requests += 1
        if not calls:
            answer = text or "Sorry, I could not find an answer to that."
            answer, media = _extract_refs(answer, seen)
            return {"answer": people.unmask_text(answer) if mask else answer, "tools": used,
                    "requests": requests, "media": media}
        results = []
        for call in calls[:MAX_CALLS_PER_STEP]:
            used.append(call["name"])
            result = run_tool(db_path, call["name"], call.get("args"), mask)
            _collect_refs(result, seen)
            results.append((call, result))
        for call in calls[MAX_CALLS_PER_STEP:]:
            results.append((call, {"error": "Too many tool calls in one step; ask again more specifically."}))
        provider.add_results(results)
    return {"answer": "Sorry, that question needed too many steps. Please ask it in a simpler way.", "tools": used,
            "requests": requests, "media": []}


REF_PATTERN = re.compile(r"\[\s*((?:E|A)\d{1,10})\s*\]", re.IGNORECASE)
MAX_MEDIA = 6


def _collect_refs(result, seen):
    """Remember every ref a tool returned that has a photo or video (only these may be shown)."""
    if isinstance(result, dict):
        ref = result.get("ref")
        if isinstance(ref, str) and (result.get("photo") or result.get("video")):
            seen.setdefault(ref.upper(), True)
        for value in result.values():
            _collect_refs(value, seen)
    elif isinstance(result, list):
        for value in result:
            _collect_refs(value, seen)


def _extract_refs(answer, seen):
    """Pull [E152] / [A12] markers out of the answer.

    Returns (clean_answer, refs). Refs the tools did not return (or without media)
    are dropped, so the model cannot make the app show an unrelated record.
    When the model wrote no refs but the tools found only 1-3 records with media,
    those are attached so the user still sees the photo.
    """
    refs = []
    for match in REF_PATTERN.finditer(answer or ""):
        ref = match.group(1).upper()
        if ref in seen and ref not in refs and len(refs) < MAX_MEDIA:
            refs.append(ref)
    clean = REF_PATTERN.sub("", answer or "")
    clean = re.sub(r"[ \t]+([,.;:!?)])", r"\1", clean)
    clean = re.sub(r"[ \t]{2,}", " ", clean).strip()
    if not refs and 0 < len(seen) <= 3:
        refs = list(seen)[:3]
    return clean, refs


def test_connection(config):
    """Small request without tools to check the key / model / server."""
    provider = make_provider(config)
    started = time.monotonic()
    provider.start("Reply with the single word OK.", [], "Connection test")
    text, _ = provider.step(use_tools=False)
    return {"reply": (text or "")[:80], "seconds": round(time.monotonic() - started, 1)}
