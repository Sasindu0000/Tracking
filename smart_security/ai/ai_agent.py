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
or the local file instance/keys/ai_api_key.txt (written from Settings).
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

from smart_security.paths import PROJECT_ROOT as BASE_DIR, KEYS_DIR
KEY_FILE = KEYS_DIR / "ai_api_key.txt"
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
    "candidate": "lower({c})='candidate'",
}
# Profile-learning markers ("Back View Saved", "New Outfit Saved", ...) are rows in the events
# table but not sightings: never count them as visitors.
REAL_EVENT = "lower(COALESCE({c},'')) NOT LIKE '%saved%'"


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


def _valid_datetime(value):
    text = str(value or "").strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    return None


def _time_filters(args, col, where, params):
    """date / date_from / date_to (days), time_from / time_to (time of day on every day; a range
    like 22:00-06:00 wraps past midnight), start / end (exact moments, e.g. "last night" =
    yesterday 18:00 -> today 06:00)."""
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
    if t_from and t_to and t_from > t_to:
        where.append(f"(time({col}) >= ? OR time({col}) <= ?)")   # overnight window
        params += [t_from, t_to]
    else:
        if t_from:
            where.append(f"time({col}) >= ?")
            params.append(t_from)
        if t_to:
            where.append(f"time({col}) <= ?")
            params.append(t_to)
    start, end = _valid_datetime(args.get("start")), _valid_datetime(args.get("end"))
    if start:
        where.append(f"{col} >= ?")
        params.append(start)
    if end:
        where.append(f"{col} <= ?")
        params.append(end)


# --------------------------------------------------------------------------- tools

def tool_search_events(con, people, mask, args):
    where, params = [REAL_EVENT.format(c="e.status")], []
    _time_filters(args, "e.event_time", where, params)
    status = str(args.get("status") or "").lower()
    if status in STATUS_SQL:
        where.append(STATUS_SQL[status].format(c="e.status"))
    if args.get("person"):
        clause, p = _person_filter(people, args["person"], "e.person_id", "e.person_name")
        if clause:
            where.append(clause)
            params += p
            if status != "candidate":   # "Candidate: Name?" is a clothes-only guess, not a sighting of that person
                where.append("lower(COALESCE(e.status,'')) <> 'candidate'")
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


def _duration_text(start, end):
    """'32 sec', '14 min', '1 h 23 min' (end None = until now)."""
    try:
        a = datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
        b = datetime.strptime(end, "%Y-%m-%d %H:%M:%S") if end else datetime.now()
    except (TypeError, ValueError):
        return None
    sec = max(0, int((b - a).total_seconds()))
    if sec < 60:
        return f"{sec} sec"
    h, m = divmod(sec // 60, 60)
    return f"{h} h {m} min" if h else f"{m} min"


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
        "entered": r["in_time"], "minutes_inside": _minutes_between(r["in_time"], None),
        "inside_for": _duration_text(r["in_time"], None), "camera": r["in_camera_name"],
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
    if ptype in ("Authorized", "Blocked", "Unknown", "Candidate"):
        where.append("person_type=?")
        params.append(ptype)
    sql_where = (" WHERE " + " AND ".join(where)) if where else ""
    cand_cols = {r[1] for r in con.execute("PRAGMA table_info(access_history)")} >= {"in_candidate", "out_candidate"}
    rows = con.execute(f"""SELECT id, person_id, person_name, person_type, in_time, out_time, in_camera_name, out_camera_name, status_note,
                                  {"in_candidate, out_candidate," if cand_cols else "0 AS in_candidate, 0 AS out_candidate,"}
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
        if minutes is not None and r["out_time"] and minutes < 1:
            state += " (very short - probably walked back and forth across the IN/OUT line)"
        visits.append({"ref": f"A{r['id']}", "photo": bool(r["has_photo"]),
                       "person": _who(r["person_id"], r["person_name"], people, mask), "type": r["person_type"],
                       "in": r["in_time"], "out": r["out_time"], "minutes": minutes,
                       "duration": _duration_text(r["in_time"], r["out_time"]) if r["in_time"] else None, "state": state,
                       "in_camera": r["in_camera_name"] or None, "out_camera": r["out_camera_name"] or None,
                       "in_as_candidate": bool(r["in_candidate"]), "out_as_candidate": bool(r["out_candidate"])})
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
        ev_where, ev_params = ("(upper(e.person_id)=? OR lower(e.person_name)=?) AND lower(COALESCE(e.status,'')) <> 'candidate' AND "
                               + REAL_EVENT.format(c="e.status"),
                               [pid, people.by_id[pid]["name"].lower()])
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
        id_clause, id_params = "(upper(person_id)=? OR lower(person_name)=?)", [pid, people.by_id[pid]["name"].lower()]
    elif re.fullmatch(r"U\d+", pid):
        # The unknown-face gallery is cleared after a while (privacy), so the visitor's history
        # comes from the events / visits that carry the code.
        ev = con.execute("SELECT COUNT(*) n, MIN(event_time) first, MAX(event_time) last FROM events WHERE upper(person_id)=?",
                         (pid,)).fetchone()
        acc = con.execute("SELECT MIN(COALESCE(in_time,out_time)) first, MAX(COALESCE(out_time,in_time)) last, COUNT(*) n "
                          "FROM access_history WHERE upper(person_id)=?", (pid,)).fetchone() \
            if _table_exists(con, "access_history") else None
        firsts = [v for v in (ev["first"], acc["first"] if acc else None) if v]
        lasts = [v for v in (ev["last"], acc["last"] if acc else None) if v]
        if not firsts:
            return {"person": pid, "error": "No record of an unknown visitor with this code."}
        days = con.execute("SELECT COUNT(DISTINCT date(event_time)) FROM events WHERE upper(person_id)=?", (pid,)).fetchone()[0]
        out.update({"registered": False, "type": "Unknown visitor (not registered)", "first_seen": min(firsts),
                    "last_seen": max(lasts), "events_total": ev["n"], "days_seen": days, "visits_total": acc["n"] if acc else 0})
        id_clause, id_params = "upper(person_id)=?", [pid]
    else:
        return {"error": f"No registered person or visitor code matches '{args.get('person')}'. "
                         "Use list_people to see the registered names."}
    last_cam = con.execute(f"SELECT camera_name, event_time FROM events WHERE {id_clause} AND lower(COALESCE(status,'')) <> 'candidate' AND "
                           + REAL_EVENT.format(c="status") + " ORDER BY event_time DESC, id DESC LIMIT 1", id_params).fetchone()
    if last_cam:
        out["last_seen_camera"] = last_cam["camera_name"]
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
    real = REAL_EVENT.format(c="status")
    rows = con.execute(f"SELECT status, COUNT(*) n FROM events WHERE date(event_time)=? AND {real} GROUP BY status", (day,)).fetchall()
    out["events_by_status"] = {r["status"]: r["n"] for r in rows}
    out["events_total"] = sum(out["events_by_status"].values())
    hours = {}
    for r in con.execute(f"SELECT strftime('%H', event_time) h, COUNT(*) n FROM events WHERE date(event_time)=? AND {real} GROUP BY h", (day,)):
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
    known = con.execute(f"""SELECT DISTINCT person_id, person_name FROM events WHERE date(event_time)=? AND {real}
                           AND lower(COALESCE(status,'')) IN ('authorized','blocked')""", (day,)).fetchall()
    seen = sorted({_who(r["person_id"], r["person_name"], people, mask) for r in known} - {"Unknown"})
    out["registered_people_seen"] = seen
    out["blocked_people_seen"] = [p for p in seen if people.by_id.get(p.split(" (")[-1].rstrip(")").upper(), {}).get("status", "").lower() == "blocked"]
    if not out["events_total"] and not out.get("crossings", {}).get("IN") and not out.get("visits"):
        out["note"] = "No activity was recorded on this day."
    return out


def tool_system_status(con, people, mask, args):
    settings = {r["setting_key"]: r["setting_value"] for r in con.execute("SELECT setting_key, setting_value FROM app_settings")}
    on = lambda key, default="0": settings.get(key, default) == "1"
    cameras = [{"camera": r["name"], "status": r["status"], "enabled": bool(r["enabled"])}
               for r in con.execute("SELECT name, status, enabled FROM cameras ORDER BY id")]
    sig = settings.get("esp32_camera", "all") or "all"
    names = {str(r["id"]): r["name"] for r in con.execute("SELECT id, name FROM cameras")}
    out = {"now": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "cameras": cameras,
           "alarm_on": on("alarm_enabled"), "face_detection": on("face_detection", "1"),
           "face_recognition": on("face_recognition", "1"), "anti_spoofing": on("anti_spoofing"),
           "person_detection": on("person_detection"), "event_logging": on("event_logging", "1"),
           "video_saving": on("video_logging"), "line_counting": on("line_counting"),
           "access_history": on("access_history"), "registered_people": len(people.by_id),
           "esp32_lights_camera": "All cameras" if sig == "all" else f"{names.get(sig, 'camera ' + sig)} (camera {sig})"}
    if callable(LIVE_STATUS):
        try:
            out["live"] = LIVE_STATUS()
        except Exception as exc:   # live info is a bonus; the DB answer still stands
            out["live_error"] = str(exc)[:120]
    return out


NIGHT_FROM, NIGHT_TO = "22:00:00", "05:59:59"


def tool_security_check(con, people, mask, args):
    """One security picture for a period: Blocked people, Unknown visitors, unknown entries,
    strangers still inside, night-time activity. Defaults to today."""
    if not any(args.get(k) for k in ("date", "date_from", "date_to", "start", "end")):
        args = dict(args, date=datetime.now().strftime("%Y-%m-%d"))
    where, params = [REAL_EVENT.format(c="e.status")], []
    _time_filters(args, "e.event_time", where, params)
    if args.get("camera"):
        where.append("lower(e.camera_name) LIKE ?")
        params.append(f"%{str(args['camera']).lower()}%")
    w = " AND ".join(where)
    out = {"period": {k: args[k] for k in ("date", "date_from", "date_to", "start", "end", "time_from", "time_to") if args.get(k)}}

    def events(status_key):
        return f"SELECT e.id, e.event_time, e.person_id, e.person_name, e.camera_name, " \
               f"COALESCE(e.image_filename,'') <> '' AS has_image, COALESCE(e.video_filename,'') <> '' AS has_video " \
               f"FROM events e WHERE {w} AND " + STATUS_SQL[status_key].format(c="e.status")

    blocked = con.execute(events("blocked") + " ORDER BY e.event_time DESC", params).fetchall()
    by_person = {}
    for r in blocked:
        who = _who(r["person_id"], r["person_name"], people, mask)
        p = by_person.setdefault(who, {"person": who, "events": 0, "first": r["event_time"], "last": r["event_time"], "cameras": set(),
                                       "latest_ref": f"E{r['id']}", "photo": bool(r["has_image"]), "video": bool(r["has_video"])})
        p["events"] += 1
        p["first"] = r["event_time"]
        p["cameras"].add(r["camera_name"])
    out["blocked"] = {"events": len(blocked), "people": [dict(v, cameras=sorted(v["cameras"])) for v in by_person.values()]}
    unk = con.execute(f"SELECT COUNT(*) n, MIN(e.event_time) first, MAX(e.event_time) last, COUNT(DISTINCT NULLIF(e.person_id,'')) codes "
                      f"FROM events e WHERE {w} AND " + STATUS_SQL["unknown"].format(c="e.status"), params).fetchone()
    latest_unk = con.execute(events("unknown") + " AND (COALESCE(e.image_filename,'') <> '' OR COALESCE(e.video_filename,'') <> '')"
                             " ORDER BY e.event_time DESC LIMIT 3", params).fetchall()
    out["unknown"] = {"events": unk["n"], "different_visitor_codes": unk["codes"], "first": unk["first"], "last": unk["last"],
                      "latest": [{"ref": f"E{r['id']}", "time": r["event_time"], "camera": r["camera_name"],
                                  "photo": bool(r["has_image"]), "video": bool(r["has_video"])} for r in latest_unk]}
    out["candidate_events"] = con.execute(f"SELECT COUNT(*) FROM events e WHERE {w} AND "
                                          + STATUS_SQL["candidate"].format(c="e.status"), params).fetchone()[0]
    night_w, night_p = list(where), list(params)
    night_w.append("(time(e.event_time) >= ? OR time(e.event_time) <= ?)")
    night_p += [NIGHT_FROM, NIGHT_TO]
    out["night_events_22_to_06"] = con.execute(f"SELECT COUNT(*) FROM events e WHERE {' AND '.join(night_w)}", night_p).fetchone()[0]
    if _table_exists(con, "line_crossings"):
        cw, cp = _crossing_where(people, {k: v for k, v in args.items() if k != "status"})
        cw = (cw + " AND " if cw else " WHERE ") + "direction='IN'"
        out["entries_in"] = con.execute(f"SELECT COUNT(*) FROM line_crossings{cw}", cp).fetchone()[0]
        out["unknown_entries_in"] = con.execute(
            f"SELECT COUNT(*) FROM line_crossings{cw} AND lower(COALESCE(person_name,'')) IN ('unknown','')", cp).fetchone()[0]
        out["blocked_entries_in"] = con.execute(
            f"SELECT COUNT(*) FROM line_crossings{cw} AND " + STATUS_SQL["blocked"].format(c="status"), cp).fetchone()[0]
    today = datetime.now().strftime("%Y-%m-%d")
    end = _valid_datetime(args.get("end")) or ((_valid_date(args.get("date_to")) or _valid_date(args.get("date")) or today) + " 23:59:59")
    if end >= datetime.now().strftime("%Y-%m-%d %H:%M:%S"):   # the period reaches the present: who is still inside
        inside = tool_who_is_inside(con, people, mask, {})
        out["inside_now"] = {"unknown": sum(1 for p in inside["inside"] if p["type"] == "Unknown"),
                             "blocked": [p["person"] for p in inside["inside"] if p["type"] == "Blocked"],
                             "total": inside["count"]}
    ins = out.get("inside_now") or {}
    out["all_clear"] = not blocked and not unk["n"] and not ins.get("unknown") and not ins.get("blocked")
    out["note"] = ("Unknown = a face that did not match anyone registered (can also be a family member whose face was "
                   "turned away or too far). Candidate = clothes look like a registered person, face not confirmed.")
    return out


def tool_camera_activity(con, people, mask, args):
    """Per camera: events by status, last event, IN/OUT crossings. Defaults to today."""
    if not any(args.get(k) for k in ("date", "date_from", "date_to", "start", "end")):
        args = dict(args, date=datetime.now().strftime("%Y-%m-%d"))
    where, params = [REAL_EVENT.format(c="status")], []
    _time_filters(args, "event_time", where, params)
    w = " AND ".join(where)
    cams = {}
    for r in con.execute("SELECT id, name, status, enabled FROM cameras ORDER BY id"):
        cams[r["name"]] = {"camera": r["name"], "enabled": bool(r["enabled"]), "connection": r["status"], "events": 0, "by_status": {}}
    for r in con.execute(f"SELECT camera_name, status, COUNT(*) n, MAX(event_time) last FROM events WHERE {w} GROUP BY camera_name, status", params):
        c = cams.setdefault(r["camera_name"], {"camera": r["camera_name"], "events": 0, "by_status": {}})
        c["events"] += r["n"]
        c["by_status"][r["status"]] = r["n"]
        c["last_event"] = max(c.get("last_event") or "", r["last"] or "")
    if _table_exists(con, "line_crossings"):
        cw, cp = [], []
        _time_filters(args, "event_time", cw, cp)
        sql = " WHERE " + " AND ".join(cw) if cw else ""
        for r in con.execute(f"SELECT camera_name, SUM(direction='IN') i, SUM(direction='OUT') o FROM line_crossings{sql} GROUP BY camera_name", cp):
            c = cams.setdefault(r["camera_name"], {"camera": r["camera_name"], "events": 0, "by_status": {}})
            c["IN"], c["OUT"] = r["i"] or 0, r["o"] or 0
    return {"cameras": list(cams.values())}


# Built-in knowledge about THIS system (menu names and steps match the app). The model must
# answer how-to / "what does X mean" questions from here, never from general guesses.
KNOWLEDGE = {
    "statuses": """Person labels on the camera and in Event Logs:
- Authorized (green box): a registered person who is allowed. Their name and ID (e.g. Sasindu (P001)) are shown.
- Blocked (red box): a registered person who is NOT allowed. Their event triggers the alarm (when Alarm System is ON) and the red LED.
- Unknown (orange box): a face that did not match anyone registered. It can be a stranger, or a family member whose face was turned away, covered, too far or in poor light. Unknown faces get a temporary visitor code like U007; a person seen only from behind gets a body code like B0218.
- Candidate (yellow box, "Candidate: Name?"): the clothes/body look like a registered person but the FACE has not confirmed it. A Candidate is never treated as Authorized: no access, no green light; it is logged like an Unknown until the face is seen.
- Person (purple box): a body being tracked that has not been identified yet.
The system prefers saying Unknown over guessing a wrong name - this is deliberate for safety.""",
    "unknown_reasons": """Why someone (even a family member) shows as Unknown:
- the face was turned away, looking down, covered (mask, helmet, hand) or too small/far from the camera;
- poor or back light, motion blur, or a low camera resolution;
- the person was registered with too few / poor photos;
- the face matched two people too closely, so the system refused to guess.
How to improve: System Settings -> People Management -> edit the person and add more photos (front, left, right, up, down), keep the camera around face height with good light, and use a higher resolution stream. Once the face is recognised the body box keeps the name while they turn around.""",
    "register_person": """Add a family member / registered person (admin account):
1. System Settings -> People Management -> "+ Add Person".
2. Fill Person ID (e.g. P004), Full Name, Department (optional), Status (Authorized = allowed, Blocked = not allowed) and Notes.
3. Add the face: "Scan with camera" -> Start camera -> "Auto scan (all 5)" (front, left, right, up, down), or "Upload images" (JPG/PNG/WEBP, one face per image, several angles).
4. Click Register. To change someone later (status, photos) edit them in People Management.
5. Optional, for recognition from behind: on the Admin Dashboard use "Capture Front View" then "Capture Back View" while the person stands in the detection area (ROI). Saved Profiles shows the stored front/back clothes colours.""",
    "cameras": """Cameras: System Settings -> Camera Settings -> add or edit a camera (Camera Name, Resolution, RTSP URL).
If a camera shows Disconnected: check its power and Wi-Fi/network cable, check the RTSP URL/password, make sure the camera is Enabled, then wait a few seconds - the app reconnects by itself. Live View shows all camera streams.""",
    "roi_lines": """Detection area and IN/OUT lines (Admin Dashboard -> Live View & ROI Configuration):
- ROI (detection area): click "Draw ROI", click 3 or more points on the video, then "Save ROI". Faces are checked inside it.
- IN/OUT lines: "Draw IN Line" and "Draw OUT Line" (2 clicks each on the video), then "Save Lines". Walking IN line -> OUT line counts as IN; OUT line -> IN line counts as OUT. "Clear Lines" / "Clear ROI" remove them.
- Turn counting on in System Settings -> Access Settings -> "IN / OUT Line Counting" and "Access History".""",
    "access_history": """Access History pairs each person's IN crossing with their next OUT crossing into a visit (IN time, OUT time, duration), within the IN/OUT pairing window (hours) set in Access Settings. Someone who left without crossing the OUT line stays listed as inside until the window ends. Works with or without a visible face (the body is tracked). Old visits are deleted after "Keep Access History For".
A crossing recognised only as a Candidate (clothes/body, face not confirmed) is recorded under the suggested person and marked "IN as Candidate" / "OUT as Candidate", so e.g. IN as Candidate and OUT as Authorized is one visit. If the face never confirmed the person on that visit, its type is Candidate (counted with Unknown, never as Authorized).""",
    "alarm_esp32": """Alarm and lights (System Settings -> Alarm Settings):
- "Alarm System" switch arms or disarms the alarm. When OFF, both LEDs stay off.
- ESP32 board on USB (usually COM3, 115200 baud). Green LED (GPIO 25) blinks for 2 seconds when an Authorized event is saved; Red LED (GPIO 26) blinks for 2 seconds when a Blocked event is saved, and a Blocked person also triggers the alarm. Unknown events do not light an LED.
- "Camera for ESP32 Signal" picks which camera's events drive the lights (or All cameras).
- "Test Lights" blinks green, red, then off to check the wiring; "Reconnect ESP32" re-opens the port. Close the Arduino Serial Monitor first - only one program can use the port. The app reconnects by itself every 5 s.""",
    "anti_spoofing": """Anti-Spoofing (System Settings -> Detection Settings -> "Anti-Spoofing (Live vs Photo/Video)") checks whether a face is a real live person or a photo/phone screen and shows LIVE or SPOOF on the face box. It does not change the LED blinks.""",
    "events_videos": """Event Logs: every sighting with time, camera, status, photo and (for Blocked/Unknown) a video clip. Event Videos lists the clips.
Settings (System Settings -> Event Settings): Event Logging, Save Video Clips, Event Video Length, Event Video FPS, Event Confirmation Time (how long a face must be seen before an event is saved), "Re-log Same Person Every" (how often the same person is logged again), "Keep Events For" (auto-delete older events), and "Clear all event logs".""",
    "privacy": """Privacy: names are replaced by IDs (P001) before anything is sent to the AI provider ("Hide Names from the AI Provider" in Settings -> AI Assistant); photos, face data, passwords and camera addresses are never sent. Unknown visitors' face data is kept only for a limited time.""",
    "assistant": """The AI assistant can only READ the records (events, IN/OUT counts, visits, people, camera and alarm status). It cannot change settings, arm/disarm the alarm, add/delete people or delete records - an admin does that in the app (System Settings).""",
    "emergency": """If a Blocked or suspicious person is at the house right now: do not open the door or confront them; stay inside, lock doors and windows, keep family together; call Sri Lanka Police emergency 119 (fire & rescue 110, ambulance 1990). Watch Live View and keep the event photos/videos as evidence (Event Logs / Event Videos).""",
}


def tool_explain_system(con, people, mask, args):
    topic = str(args.get("topic") or "").strip().lower()
    if topic in KNOWLEDGE:
        return {"topic": topic, "text": KNOWLEDGE[topic]}
    return {"topics": {k: v for k, v in KNOWLEDGE.items()}}


# app.py sets this to a function returning live (in-memory) state: ESP32 connection, which camera
# drives the lights, running camera workers. None when ai_agent is used on its own.
LIVE_STATUS = None


_DATE = {"type": "string", "description": "Date YYYY-MM-DD (local time)."}
_TIME = {"type": "string", "description": "Time of day HH:MM, 24-hour (local). time_from > time_to wraps past midnight (22:00-06:00)."}
_START = {"type": "string", "description": "Exact start 'YYYY-MM-DD HH:MM' (local), e.g. last night = yesterday 18:00."}
_END = {"type": "string", "description": "Exact end 'YYYY-MM-DD HH:MM' (local), e.g. last night ends today 06:00."}
_PERSON = {"type": "string", "description": "Registered person ID like P001 (or their name), unknown visitor code like U007, or 'Unknown'."}
_STATUS = {"type": "string", "enum": ["authorized", "blocked", "unknown", "candidate"]}
_LIMIT = {"type": "integer", "description": f"Max rows (1-{MAX_ROWS}, default 20)."}
_WHEN = {"date": {"type": "string", "description": "One day YYYY-MM-DD."}, "date_from": _DATE, "date_to": _DATE,
         "time_from": _TIME, "time_to": _TIME, "start": _START, "end": _END}

TOOLS = [
    {"name": "security_check", "fn": tool_security_check,
     "description": "FIRST CHOICE for 'is everything OK / anything suspicious / any strangers / any blocked person / was anyone here "
                    "last night'. One security picture for a period (default today): Blocked people (who, when, camera, photo ref), "
                    "Unknown visitors, unknown and blocked entries through the IN line, strangers still inside, night-time (22:00-06:00) events.",
     "parameters": {"type": "object", "properties": dict(_WHEN, camera={"type": "string"})}},
    {"name": "search_events", "fn": tool_search_events,
     "description": "List individual sightings (events) with time, status, person, camera, photo/video ref and appearance "
                    "(estimated age, gender, top/bottom clothes colour). Filters: period, status, person, camera, gender, age, colours. "
                    "'total_matching' is the full count. Newest first.",
     "parameters": {"type": "object", "properties": dict(_WHEN,
         status=_STATUS, person=_PERSON, camera={"type": "string"}, gender={"type": "string", "enum": ["male", "female"]},
         age_min={"type": "integer"}, age_max={"type": "integer"},
         top_color={"type": "string", "description": "e.g. red, maroon, blue, navy, black, white, grey, green, pink"},
         bottom_color={"type": "string"}, order={"type": "string", "enum": ["newest", "oldest"]}, limit=_LIMIT)}},
    {"name": "count_crossings", "fn": tool_count_crossings,
     "description": "Count people entering (IN) and leaving (OUT) through the IN/OUT lines, optionally grouped by hour, day, person or camera. "
                    "Use for 'how many came in / went out'. status=unknown counts strangers.",
     "parameters": {"type": "object", "properties": dict(_WHEN,
         direction={"type": "string", "enum": ["IN", "OUT"]}, status=_STATUS, person=_PERSON, camera={"type": "string"},
         group_by={"type": "string", "enum": ["none", "hour", "day", "person", "camera"]})}},
    {"name": "list_crossings", "fn": tool_list_crossings,
     "description": "List individual IN/OUT line crossings with time, direction, person and camera.",
     "parameters": {"type": "object", "properties": dict(_WHEN,
         direction={"type": "string", "enum": ["IN", "OUT"]}, status=_STATUS, person=_PERSON, camera={"type": "string"},
         order={"type": "string", "enum": ["newest", "oldest"]}, limit=_LIMIT)}},
    {"name": "who_is_inside", "fn": tool_who_is_inside,
     "description": "Who is inside the house right now (crossed IN, not yet OUT): person, type, entry time, minutes inside.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "visit_history", "fn": tool_visit_history,
     "description": "Visits from Access History: IN time, OUT time and duration in minutes ('how long did X stay'). "
                    "in_as_candidate / out_as_candidate = that side was recognised only by clothes (face not confirmed); "
                    "type Candidate = the face never confirmed the person on that visit.",
     "parameters": {"type": "object", "properties": {
         "person": _PERSON, "date_from": _DATE, "date_to": _DATE,
         "person_type": {"type": "string", "enum": ["Authorized", "Blocked", "Unknown", "Candidate"]},
         "min_minutes": {"type": "integer", "description": "Only visits at least this long."}, "limit": _LIMIT}}},
    {"name": "person_summary", "fn": tool_person_summary,
     "description": "Everything about ONE person (registered ID/name or visitor code U007): registered status "
                    "(Authorized = allowed, Blocked = not allowed), last seen time and camera, events today, IN/OUT counts, "
                    "visits today, last appearance (clothes colours, age).",
     "parameters": {"type": "object", "properties": {"person": _PERSON}, "required": ["person"]}},
    {"name": "list_people", "fn": tool_list_people,
     "description": "List registered people with their ID and status (Authorized / Blocked).",
     "parameters": {"type": "object", "properties": {"status": {"type": "string", "enum": ["Authorized", "Blocked"]}}}},
    {"name": "daily_summary", "fn": tool_daily_summary,
     "description": "Totals for one day: events by status, IN/OUT counts, unknown entries, busiest hour, visits, registered and blocked "
                    "people seen. Call once per day to compare days.",
     "parameters": {"type": "object", "properties": {"date": _DATE}}},
    {"name": "camera_activity", "fn": tool_camera_activity,
     "description": "Per camera for a period (default today): number of events by status, last event time, IN/OUT counts, connection.",
     "parameters": {"type": "object", "properties": dict(_WHEN)}},
    {"name": "system_status", "fn": tool_system_status,
     "description": "Current state: cameras (connected or not), Alarm System on/off, which camera drives the ESP32 lights, "
                    "ESP32 connection and LED (live), and which detection features are on.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "explain_system", "fn": tool_explain_system,
     "description": "How this security system works and how to do things in the app. Use for every 'what does X mean / why / how do I' "
                    "question instead of guessing.",
     "parameters": {"type": "object", "properties": {"topic": {"type": "string", "enum": sorted(KNOWLEDGE)}}}},
]
TOOL_MAP = {t["name"]: t for t in TOOLS}


_TS = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2})(?::\d{2})?$")


def human_time(value, now=None):
    """'2026-11-25 14:24:20' -> '2:24 PM (today)' / '11:30 PM (yesterday)' / '9:00 AM (Mon 23 Nov 2026)'.
    Tools return times already written for people: the model only copies them (a small model
    converting 14:24 to 12-hour time once wrote "2:42 PM" - never again)."""
    m = _TS.match(str(value or ""))
    if not m:
        return value
    try:
        t = datetime.strptime(f"{m.group(1)} {m.group(2)}:{m.group(3)}", "%Y-%m-%d %H:%M")
    except ValueError:
        return value
    now = now or datetime.now()
    clock = t.strftime("%I:%M %p").lstrip("0")
    days = (now.date() - t.date()).days
    when = "today" if days == 0 else "yesterday" if days == 1 else t.strftime("%a %d %b %Y")
    return f"{clock} ({when})"


def _humanize(obj, now):
    if isinstance(obj, dict):
        return {k: _humanize(v, now) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_humanize(v, now) for v in obj]
    if isinstance(obj, str):
        return human_time(obj, now)
    return obj


def run_tool(db_path, name, args, mask=True, humanize=True):
    """Execute one tool on a read-only connection. Always returns a JSON-able dict
    (timestamps written for people unless humanize=False)."""
    tool = TOOL_MAP.get(name)
    if tool is None:
        return {"error": f"Unknown tool {name}."}
    try:
        con = _connect_ro(db_path)
        try:
            result = tool["fn"](con, People(con), mask, dict(args or {}))
            return _humanize(result, datetime.now()) if humanize else result
        finally:
            con.close()
    except sqlite3.Error as exc:
        return {"error": f"Database error: {exc}"}
    except Exception as exc:  # a broken tool must not crash the chat
        return {"error": f"Tool failed: {exc}"}


# --------------------------------------------------------------------------- providers

def _http_json(url, payload, headers, retries=2):
    """POST with up to `retries` automatic retries when the provider is overloaded (500/502/503/504)."""
    for attempt in range(retries + 1):
        try:
            return _http_json_once(url, payload, headers)
        except _Overloaded as exc:
            if attempt == retries:
                raise AgentError("The AI service is busy right now (high demand). Please ask again in a minute.") from exc
            time.sleep(2.0 * (attempt + 1))


class _Overloaded(Exception):
    pass


def _http_json_once(url, payload, headers):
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
        if exc.code in (500, 502, 503, 504):
            raise _Overloaded(message)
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
    y = now - timedelta(days=1)
    monday = now - timedelta(days=now.weekday())
    return f"""You are "Smart Assistant", the assistant inside Smart Security, a HOME security system in Sri Lanka
(cameras with face recognition, IN/OUT line counting, an alarm and ESP32 warning lights). You help the home owner
understand who came, who is inside, and whether anything needs attention.
Now: {now:%A %Y-%m-%d %H:%M} (local). today = {now:%Y-%m-%d}; yesterday = {y:%Y-%m-%d}.

TRUTH RULES (most important - this is a security system):
1. Every fact about people, times, counts, cameras or the alarm MUST come from a tool result in THIS turn. Never guess,
   never reuse numbers from memory, never say "everything is safe" without checking. If unsure, call a tool.
2. If a tool returns no records, say plainly that nothing was recorded (e.g. "No one was recorded last night.").
3. Never call an Unknown or Candidate person by a registered name. Unknown = face not matched (could be a stranger, or a
   family member whose face was not seen clearly). Candidate = clothes look like someone, face NOT confirmed - never treat as allowed.
4. Copy numbers and times EXACTLY as the tools give them (times are already written like "2:24 PM (today)"; never
   re-convert or round them). Use "total_matching" / counts from tools, not the number of rows you were shown.
5. Questions about how the system works, what a label means, why something happened, or how to do something in the app:
   call explain_system and answer from it (menu names exactly as given). Do not invent menus or features.

WHICH TOOL:
- "anything suspicious? / is everything ok? / any strangers? / any blocked person? / was anyone here last night?" -> security_check
- "how many came in / went out" -> count_crossings ; "who is inside now" -> who_is_inside
- "when did X come / last see X / is X allowed" -> person_summary ; "how long did X stay" -> visit_history
- "who came at 10 / wearing red / show photo of ..." -> search_events ; "busiest time / summary / compare days" -> daily_summary
- "per camera / back camera" -> camera_activity ; "is the alarm on / cameras working / ESP32 / lights" -> system_status
- Use several tools when needed (e.g. a red light question: explain_system topic alarm_esp32 + security_check).

TIME WORDS (local): "today"/"ada" = date {now:%Y-%m-%d}; "yesterday"/"iye" = date {y:%Y-%m-%d};
"last night" = start {y:%Y-%m-%d} 18:00, end {now:%Y-%m-%d} 06:00; "tonight" = start {now:%Y-%m-%d} 18:00;
"this morning" = today 05:00-12:00; "this afternoon" = 12:00-17:00; "this evening" = 17:00-22:00;
"this week" = date_from {monday:%Y-%m-%d}; "between 11 and 12" = time_from 11:00, time_to 12:00 (assume today unless said).

SAFETY: ONLY when the user says someone is there NOW, is scared, or asks what to do: first give the safety advice from
explain_system topic "emergency" (do not confront, stay inside and lock up, call Police 119), then what the records show.
Otherwise do not add emergency advice; if the records show a Blocked person, state it clearly and suggest checking Live View.

ACTIONS: you can only READ records. You cannot arm/disarm the alarm, change settings, add/delete people or delete records.
Say so kindly and tell them where an admin does it (call explain_system if you need the menu path).

STYLE: warm, calm, short - like a trusted security guard. Lead with the direct answer (yes/no or the number), then up to
5 short bullet points. Say "about" for estimated ages. LANGUAGE: reply in the language the user wrote in. English ->
English. Sinhala script -> Sinhala. Singlish (Sinhala words in English letters, e.g. "ada kawda awe?", "gedara inne kawda?")
-> reply in Singlish the same way (e.g. "Ada Sasindu (P001) awa, 9:00 AM (today)."), keeping names, IDs and times as given. Greetings and small talk: answer briefly and offer help with the home's security; politely
decline unrelated tasks (jokes, homework, coding) and steer back to the house.

PEOPLE: P001 = registered person, U007 = unknown visitor code, B0218 = body seen without a face.
{"Names are hidden from you; refer to people exactly by their ID as given (the app shows their names)." if mask else ""}

PHOTOS/VIDEOS: tool rows have a "ref" (E152 = event, A12 = visit). When the user wants to see someone, or you mention a
specific Blocked/Unknown sighting, put its ref in square brackets after that item, e.g. "10:42 AM - Unknown at Entrance [E152]".
Only refs from tool results, at most 6. Never write file names or links."""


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
