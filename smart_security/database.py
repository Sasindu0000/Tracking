"""The SQLite database: where it is, connections, schema (init_db) and settings.

DB_PATH is the ONE place the database location is kept. Code reads it at call time
(database.DB_PATH), so tests can point it at a temporary file.
"""
import json
import sqlite3

from flask import g

from smart_security import paths as _paths
from smart_security.crypto import encrypt_secret
try:
    from smart_security.reid import reid_dataset
except Exception:   # optional: labelled Re-ID samples
    reid_dataset = None

DB_PATH = _paths.DB_PATH


def connect(timeout=2, **kwargs):
    """A new connection to the database (for threads / code outside a web request)."""
    return sqlite3.connect(DB_PATH, timeout=timeout, **kwargs)


# ---- Per-camera settings -------------------------------------------------
# Keys that each camera may override. Any key NOT listed here is always global.
# A camera with no row in camera_settings for a key uses the global value, so
# existing single-camera setups keep working exactly as before.
# Each entry: key -> ("bool" | "float" | "int" | "enum", meta)
PER_CAMERA_SETTINGS = {
    # Detection
    "face_detection":      ("bool", None),
    "face_recognition":    ("bool", None),
    "anti_spoofing":       ("bool", None),
    "person_detection":    ("bool", None),
    "person_boxes":        ("bool", None),
    "face_boxes":          ("bool", None),
    "appearance_analysis": ("bool", None),
    "recognition_threshold": ("float", (0.25, 0.80)),
    "confidence":          ("float", (0.10, 0.95)),
    "min_person_size":     ("int", (10, 500)),
    "person_fps":          ("int", (1, 15)),
    "detection_area":      ("enum", ("ROI Only", "Full Frame")),
    "tracking_area":       ("enum", ("Outside ROI", "Full Area")),
    "event_confirm_seconds": ("enum", ("0", "1", "2", "3", "5")),   # 0 = Instant (same list as the global setting)
    "uncertain_margin":    ("enum", ("0", "0.08", "0.12", "0.16")),
    "head_crop_faces":     ("bool", None),
    # Person box tracker (body_tracker.py)
    "tracker_engine":      ("enum", ("legacy", "kalman", "kalman2", "bytetrack")),
    "trk_max_predict_seconds": ("enum", ("0.5", "1.0", "1.5", "2.0")),
    "trk_max_lost_seconds":    ("enum", ("2", "3", "5", "8")),
    "trk_min_hits":            ("enum", ("1", "2", "3")),
    "trk_smooth_tau":          ("enum", ("0", "0.04", "0.06", "0.10", "0.15", "0.20", "0.30")),
    # Event
    "event_logging":       ("bool", None),
    "video_logging":       ("bool", None),
    "event_relog_seconds": ("enum", ("5", "10", "20", "30", "60")),
    "event_video_seconds": ("enum", ("5", "10", "20", "30")),
    "event_video_fps":     ("enum", ("8", "10", "12", "15")),
    # Access
    "access_history":      ("bool", None),
    "line_counting":       ("bool", None),
    "access_pair_hours":   ("int", (1, 168)),
}


PER_CAMERA_KEYS = set(PER_CAMERA_SETTINGS)


def _coerce_setting_value(key, raw):
    """Validate/normalise a per-camera override value. Returns str or None if invalid."""
    spec = PER_CAMERA_SETTINGS.get(key)
    if not spec:
        return None
    kind, meta = spec
    try:
        if kind == "bool":
            return "1" if str(raw) in ("1", "true", "True", "on", "yes") else "0"
        if kind == "float":
            lo, hi = meta
            return f"{max(lo, min(hi, float(raw))):.2f}"
        if kind == "int":
            lo, hi = meta
            return str(max(lo, min(hi, int(float(raw)))))
        if kind == "enum":
            val = str(raw)
            return val if val in meta else None
    except (TypeError, ValueError):
        return None
    return None


def effective_setting(db, camera_id, key, default=None):
    """Per-camera override if set, else the global app_settings value, else default."""
    try:
        if camera_id is not None and key in PER_CAMERA_KEYS:
            row = db.execute(
                "SELECT setting_value FROM camera_settings WHERE camera_id=? AND setting_key=?",
                (camera_id, key)).fetchone()
            if row:
                return row[0]
        row = db.execute(
            "SELECT setting_value FROM app_settings WHERE setting_key=?", (key,)).fetchone()
        return row[0] if row else default
    except sqlite3.Error:
        return default


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def ensure_column(db, table, column, definition):
    columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
    if column not in columns:
        db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db():
    db = get_db()
    # WAL (Write-Ahead Logging) journal mode: a property of the database FILE
    # itself (set once here, persists across every future connection - every
    # sqlite3.connect(DB_PATH, ...) call elsewhere in this file does not need
    # to repeat it). Without this, SQLite's default rollback-journal mode only
    # ever allows ONE writer at a time across the whole app; with several
    # camera-worker threads each writing events/appearance/sightings at once
    # (e.g. two people recognised on different cameras in the same moment),
    # one writer can be left holding a half-written -journal file when a
    # write is interrupted or contended, and a LATER writer then sees
    # "attempt to write a readonly database" even though the .db file itself
    # is perfectly writable - exactly the error reported after busy, multi-
    # person moments. WAL lets one writer and many concurrent readers proceed
    # without blocking each other, which removes this class of error. This
    # changes nothing about recognition/tracking behaviour - purely how
    # SQLite serialises concurrent writers.
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=5000")
    except sqlite3.Error as exc:
        print(f"[DB] Could not enable WAL journal mode: {exc}")
    db.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user',
        full_name TEXT NOT NULL DEFAULT '', email TEXT NOT NULL DEFAULT '',
        department TEXT NOT NULL DEFAULT '')""")
    # Account invitations (Settings > User Management > Invite by email). Only SHA-256 hashes of the link token and of
    # the admin key are stored; a link works once, until expires_at (UTC), and an admin invite also needs its own key.
    db.execute("""CREATE TABLE IF NOT EXISTS user_invites (
        id INTEGER PRIMARY KEY AUTOINCREMENT, token_hash TEXT UNIQUE NOT NULL, role TEXT NOT NULL DEFAULT 'user',
        email TEXT NOT NULL DEFAULT '', key_hash TEXT NOT NULL DEFAULT '', created_by TEXT NOT NULL DEFAULT '',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP, expires_at TEXT NOT NULL, used_at TEXT, used_by TEXT NOT NULL DEFAULT '')""")
    db.execute("""CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, person_name TEXT NOT NULL DEFAULT 'Unknown',
        camera_name TEXT NOT NULL DEFAULT 'Camera 1', status TEXT NOT NULL DEFAULT 'Unknown',
        event_time TEXT DEFAULT CURRENT_TIMESTAMP)""")
    ensure_column(db, "events", "person_id", "TEXT NOT NULL DEFAULT ''")
    ensure_column(db, "events", "camera_id", "INTEGER")
    ensure_column(db, "events", "image_filename", "TEXT NOT NULL DEFAULT ''")
    ensure_column(db, "events", "video_filename", "TEXT NOT NULL DEFAULT ''")
    # 'face' = recognised the ordinary way (a face was seen and matched). 'body_reid' =
    # a REGISTERED person's name/status was carried over from clothing/body appearance
    # alone, with no face visible at all this time (see match_authorized_appearance()
    # below). Shown in Event Logs so the two are never confused with each other.
    ensure_column(db, "events", "match_source", "TEXT NOT NULL DEFAULT 'face'")
    ensure_column(db, "users", "photo_filename", "TEXT NOT NULL DEFAULT ''")
    db.execute("""CREATE TABLE IF NOT EXISTS people (
        id INTEGER PRIMARY KEY AUTOINCREMENT, person_id TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL, department TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '',
        photo_filename TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'Authorized',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("""CREATE TABLE IF NOT EXISTS cameras (
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
        rtsp_url TEXT NOT NULL, resolution TEXT NOT NULL DEFAULT '1920x1080',
        fps INTEGER NOT NULL DEFAULT 25, enabled INTEGER NOT NULL DEFAULT 1,
        status TEXT NOT NULL DEFAULT 'Disconnected', created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")

    # Migrate existing cameras table without deleting existing camera records.
    ensure_column(db, "cameras", "name", "TEXT NOT NULL DEFAULT 'Camera 1'")
    ensure_column(db, "cameras", "rtsp_url", "TEXT NOT NULL DEFAULT ''")
    ensure_column(db, "cameras", "resolution", "TEXT NOT NULL DEFAULT '1920x1080'")
    ensure_column(db, "cameras", "fps", "INTEGER NOT NULL DEFAULT 25")
    ensure_column(db, "cameras", "enabled", "INTEGER NOT NULL DEFAULT 1")
    ensure_column(db, "cameras", "status", "TEXT NOT NULL DEFAULT 'Disconnected'")
    ensure_column(db, "cameras", "created_at", "TEXT DEFAULT CURRENT_TIMESTAMP")

    db.execute("""CREATE TABLE IF NOT EXISTS app_settings (
        setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL)""")
    # Each camera stores its own ROI polygon; existing camera/settings data is preserved.
    db.execute("""CREATE TABLE IF NOT EXISTS camera_rois (
        camera_id INTEGER PRIMARY KEY,
        points_json TEXT NOT NULL DEFAULT '[]',
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(camera_id) REFERENCES cameras(id) ON DELETE CASCADE
    )""")
    # Per-camera setting overrides. A camera uses the global app_settings value
    # for any key it has no row here, so existing behaviour is unchanged until a
    # camera is explicitly given its own value.
    db.execute("""CREATE TABLE IF NOT EXISTS camera_settings (
        camera_id INTEGER NOT NULL,
        setting_key TEXT NOT NULL,
        setting_value TEXT NOT NULL,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY(camera_id, setting_key),
        FOREIGN KEY(camera_id) REFERENCES cameras(id) ON DELETE CASCADE
    )""")
    for col, definition in [
        ("role","TEXT NOT NULL DEFAULT 'user'"),("full_name","TEXT NOT NULL DEFAULT ''"),
        ("email","TEXT NOT NULL DEFAULT ''"),("department","TEXT NOT NULL DEFAULT ''")
    ]:
        ensure_column(db, "users", col, definition)
    for col, definition in [
        ("person_name","TEXT NOT NULL DEFAULT 'Unknown'"),("camera_name","TEXT NOT NULL DEFAULT 'Camera 1'"),
        ("status","TEXT NOT NULL DEFAULT 'Unknown'"),("event_time","TEXT DEFAULT CURRENT_TIMESTAMP"),
        ("person_id","TEXT NOT NULL DEFAULT ''"),("camera_id","INTEGER"),("image_filename","TEXT NOT NULL DEFAULT ''")
    ]:
        ensure_column(db, "events", col, definition)
    for col, definition in [
        ("department","TEXT NOT NULL DEFAULT ''"),("notes","TEXT NOT NULL DEFAULT ''"),
        ("photo_filename","TEXT NOT NULL DEFAULT ''"),("status","TEXT NOT NULL DEFAULT 'Authorized'")
    ]:
        ensure_column(db, "people", col, definition)
    defaults = {
        "face_detection":"1", "face_recognition":"1", "alarm_enabled":"0", "anti_spoofing":"0",
        "confidence":"0.40", "detection_area":"ROI Only", "min_person_size":"50",
        "roi_points":"[]", "theme_admin":"light", "theme_user":"light", "event_logging":"1", "video_logging":"0",
        "line_counting":"0", "access_history":"0",
        "access_user_view":"1", "access_pair_hours":"24", "unknown_memory_days":"30",
        "cross_cam_reid":"1", "cross_cam_reid_weight":"0.25", "body_tracking":"0",
        "body_match_threshold":"0.55", "reid_diagnostics":"0", "training_data_collection":"0",
        "auto_profile_save":"1", "auto_walk_capture":"1", "auto_view_capture":"1", "cross_cam_time_check":"1", "faceless_authorized":"1", "cross_cam_body_handoff":"0",
        "cross_cam_min_transit":"3", "cross_cam_max_move":"300",
        "authorized_body_reid":"1", "authorized_body_reid_threshold":"0.65",
        "authorized_profile_refresh_days":"1", "tracking_area":"Full Area",
        # Hybrid Re-ID Branch B (body-shape). Off by default: a new, experimental
        # signal that only ever rides alongside the existing face/appearance
        # pipeline (see body_shape_extractor.py) - never promotes an identity on
        # its own even once enabled (see feature_quality.py / the fusion step).
        "body_shape_reid":"0",
        # Hybrid Re-ID Branch C (pose). Same story as body_shape_reid - off by
        # default, additive, never promotes on its own (see pose_estimator.py).
        "pose_reid":"0",
        # Hybrid Re-ID fusion weights (w_a, w_b, w_p) - the spec's own initial,
        # experimental values. Only meaningful once feature_fusion.py is wired
        # into live matching (not yet - see the integration plan); harmless to
        # have in place now. CANDIDATE is the new third identity state; the
        # threshold is deliberately below the Authorized body-reid default
        # (0.65) since CANDIDATE is meant to be an easier, provisional bar.
        "fusion_weight_appearance":"0.40", "fusion_weight_body_shape":"0.35", "fusion_weight_pose":"0.25",
        "track_lock_margin":"0.08", "body_reid_session_only":"1",
        "body_reid_direct_entry":"1", "body_profile_max_age_hours":"24", "fusion_weight_colour":"0.20",
        "candidate_threshold":"0.45",
        "appearance_analysis":"1",
        "person_detection":"0", "person_fps":"3", "person_boxes":"1", "face_boxes":"0",
        "event_confirm_seconds":"2",
        "event_relog_seconds":"10",
        "event_video_seconds":"10",
        "event_video_fps":"12",
        "uncertain_margin":"0.12",
        "head_crop_faces":"1",
        "ai_enabled":"0", "ai_provider":"gemini", "ai_model":"gemini-flash-lite-latest", "ai_base_url":"",
        "ai_mask_names":"1", "ai_user_access":"1", "ai_daily_limit":"150",
        "recognition_threshold":"0.42", "retention_events_days":"0", "retention_access_days":"0"
    }
    # IN/OUT counting lines: one IN line and one OUT line per camera (normalized 0..1 coordinates).
    db.execute("""CREATE TABLE IF NOT EXISTS camera_lines (
        camera_id INTEGER PRIMARY KEY,
        line_in_json TEXT NOT NULL DEFAULT '',
        line_out_json TEXT NOT NULL DEFAULT '',
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Every counted crossing is kept; dashboard counts are calculated since the last reset.
    db.execute("""CREATE TABLE IF NOT EXISTS line_crossings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        camera_id INTEGER NOT NULL,
        camera_name TEXT NOT NULL DEFAULT '',
        direction TEXT NOT NULL,
        person_id TEXT NOT NULL DEFAULT '',
        person_name TEXT NOT NULL DEFAULT 'Unknown',
        status TEXT NOT NULL DEFAULT 'Unknown',
        event_time TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_line_crossings_cam_time ON line_crossings(camera_id, event_time)")
    # Access History: one row per visit (IN time + OUT time) for each detected person.
    db.execute("""CREATE TABLE IF NOT EXISTS access_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_key TEXT NOT NULL,
        person_id TEXT NOT NULL DEFAULT '',
        person_name TEXT NOT NULL DEFAULT 'Unknown',
        person_type TEXT NOT NULL DEFAULT 'Unknown',
        in_camera_id INTEGER, in_camera_name TEXT NOT NULL DEFAULT '',
        in_time TEXT, in_snapshot TEXT NOT NULL DEFAULT '',
        out_camera_id INTEGER, out_camera_name TEXT NOT NULL DEFAULT '',
        out_time TEXT, out_snapshot TEXT NOT NULL DEFAULT '',
        status_note TEXT NOT NULL DEFAULT '',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_access_history_key ON access_history(person_key, out_time)")
    # 1 = that side (IN / OUT) was recognised only as a Candidate (clothes/body, face not confirmed).
    ensure_column(db, "access_history", "in_candidate", "INTEGER NOT NULL DEFAULT 0")
    ensure_column(db, "access_history", "out_candidate", "INTEGER NOT NULL DEFAULT 0")
    # Clothing vector (OSNet) of an Unknown visitor's OPEN visit: their OUT is paired with it even when the
    # exit crossing got another U-/B-code (face turned away). Cleared as soon as the visit closes, and by the
    # Unknown purge after ACCESS_UNKNOWN_PAIR_HOURS - identity data is not kept with the record.
    ensure_column(db, "access_history", "in_appearance", "BLOB")
    # Learned camera routes: how long people really take from one camera's view to another's, from
    # face-confirmed moves (app.learn_camera_routes). Used for the Cross-Camera verdicts and to refuse
    # physically impossible cross-camera face matches.
    db.execute("""CREATE TABLE IF NOT EXISTS camera_routes (
        from_camera_id INTEGER NOT NULL, to_camera_id INTEGER NOT NULL,
        transits INTEGER NOT NULL, p10 REAL, p50 REAL, p90 REAL,
        min_seconds REAL NOT NULL, max_seconds REAL NOT NULL,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (from_camera_id, to_camera_id))""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_access_history_time ON access_history(in_time, out_time)")
    # Unknown visitors get a temporary ID (U001, U002, ...) so their IN and OUT can be paired.
    db.execute("""CREATE TABLE IF NOT EXISTS unknown_faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        code TEXT UNIQUE,
        embedding BLOB NOT NULL,
        first_seen TEXT DEFAULT CURRENT_TIMESTAMP,
        last_seen TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Clothing-appearance vector for the same Unknown visitor, used as a second signal
    # alongside the face vector above so the same person is still recognised across
    # cameras when the face match alone is borderline (Cross-Camera Matching setting).
    ensure_column(db, "unknown_faces", "appearance_embedding", "BLOB")
    # Body-only ("faceless") identities: same idea as unknown_faces above (a stable
    # short code for a person seen across cameras) but for someone never recognised
    # by face at all - matched purely on OSNet body/clothing appearance. Persisted
    # here (not just the in-memory BODY_TRACK_GALLERY) so a code survives an app
    # restart and shows up in the Global Person Tracking view. See assign_body_code().
    db.execute("""CREATE TABLE IF NOT EXISTS body_persons (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        code TEXT UNIQUE,
        appearance_embedding BLOB NOT NULL,
        first_seen TEXT DEFAULT CURRENT_TIMESTAMP,
        last_seen TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Authorized Appearance Re-ID: one running clothing/body (OSNet) vector per
    # REGISTERED person, built up automatically from their own genuine FACE
    # confirmations (never from an appearance-only match itself, so a borderline
    # body match can never reinforce or drift its own profile - see
    # update_authorized_appearance()). Looked up by match_authorized_appearance()
    # so a registered person keeps their real name/status/box-colour even when
    # their face is briefly not visible at all. name/status are read live via the
    # people table (JOIN on person_id), not duplicated here, so a rename or a
    # status change takes effect immediately (after invalidate_authorized_appearance_gallery()).
    # An unregistered visitor has no row here and so can never be matched this way -
    # appearance alone can only ever resolve to an identity someone's FACE already
    # confirmed, never invent a new one.
    db.execute("""CREATE TABLE IF NOT EXISTS authorized_appearance (
        person_id TEXT PRIMARY KEY,
        appearance_embedding BLOB NOT NULL,
        samples INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # A second, opportunistically-learned clothing/body view (e.g. this person's BACK)
    # alongside the primary (front) one above - see maybe_learn_alt_view(). Nullable:
    # most people only ever have the primary view until they're seen turning around
    # while already confirmed by face this visit.
    ensure_column(db, "authorized_appearance", "appearance_embedding_alt", "BLOB")
    # Dominant top/bottom clothing colour sampled at the SAME moment the profile
    # vector was last saved/refreshed (see maybe_refresh_authorized_profile and
    # appearance.sample_clothes_person) - an extra, human-checkable signal
    # alongside the OSNet silhouette vector. A stranger whose clothing happens to
    # have a similar texture/silhouette can still match the vector closely enough
    # to pass threshold; a genuinely different top/bottom colour is a much harder
    # thing to fake by accident, so tracking-time matching (see
    # match_authorized_appearance_verified) rejects a vector match whose current
    # colour clearly disagrees with what was saved. '' means "not sampled" (no
    # appearance.py, night/IR frame, or that part wasn't visible) - never treated
    # as a mismatch, only an actual named colour disagreement is.
    ensure_column(db, "authorized_appearance", "upper_color", "TEXT DEFAULT ''")
    ensure_column(db, "authorized_appearance", "lower_color", "TEXT DEFAULT ''")
    # Small JPEG of the person at the moment this outfit was saved - shown on the
    # admin "Saved Profiles" page so the admin can see WHICH outfit each vector is.
    ensure_column(db, "authorized_appearance", "snapshot", "BLOB")
    # Multiple outfits per person. authorized_appearance above holds each person's
    # CURRENT outfit (what every older code path reads/writes); when a clean, face-
    # confirmed sample shows a genuinely DIFFERENT outfit, the current one is moved
    # here instead of being thrown away, so matching still recognises the person in
    # any outfit they wore recently (see maybe_refresh_authorized_profile).
    db.execute("""CREATE TABLE IF NOT EXISTS authorized_outfits (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id TEXT NOT NULL,
        appearance_embedding BLOB NOT NULL,
        appearance_embedding_alt BLOB,
        upper_color TEXT DEFAULT '',
        lower_color TEXT DEFAULT '',
        snapshot BLOB,
        saved_at TEXT DEFAULT CURRENT_TIMESTAMP,
        last_seen_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_authorized_outfits_person ON authorized_outfits(person_id)")
    if reid_dataset is not None:
        reid_dataset.init_tables(db)
    # Distance-band profiles of the CURRENT outfit, from the walk-through enrollment: the
    # same clothes look different close to the camera and far away in the tracking area,
    # so a live body is compared with the NEAR or FAR front/back vectors that match its
    # own distance (box height / frame height vs `split`). Cleared when the outfit changes.
    db.execute("""CREATE TABLE IF NOT EXISTS authorized_band_profiles (
        person_id TEXT PRIMARY KEY,
        split REAL NOT NULL,
        near_front BLOB, near_back BLOB, far_front BLOB, far_back BLOB,
        near_samples INTEGER NOT NULL DEFAULT 0, far_samples INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Front / back view images of the CURRENT outfit, saved automatically while a face-confirmed
    # registered person walks in the camera view (app.py: _auto_view_sample). One row per image;
    # `model` is the clothing model that made `embedding`, so a model change never mixes vectors.
    db.execute("""CREATE TABLE IF NOT EXISTS outfit_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id TEXT NOT NULL,
        view TEXT NOT NULL,
        model TEXT NOT NULL DEFAULT '',
        embedding BLOB NOT NULL,
        image TEXT NOT NULL DEFAULT '',
        camera_id INTEGER,
        box_ratio REAL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_outfit_samples_person ON outfit_samples(person_id, view)")
    # NULL = an image of the person's CURRENT outfit; otherwise the authorized_outfits.id of the earlier outfit it
    # belongs to (its images are kept, shown and matched until that outfit is deleted).
    ensure_column(db, "outfit_samples", "outfit_id", "INTEGER")
    # Every colour name the camera gave the shirt / trousers during the walk (JSON list):
    # one pale shirt reads light blue, navy, blue or pink by light and angle.
    for col_ in ("upper_set", "lower_set"):
        try:
            db.execute(f"ALTER TABLE authorized_band_profiles ADD COLUMN {col_} TEXT")
        except sqlite3.OperationalError:
            pass
    # Exact colour values (hex, JSON list) the camera read on the CURRENT outfit's shirt /
    # trousers - compared by hue angle, which colour NAMES are too coarse for.
    for col_ in ("upper_hexes", "lower_hexes", "back_upper", "back_lower"):
        try:
            db.execute(f"ALTER TABLE authorized_appearance ADD COLUMN {col_} TEXT")
        except sqlite3.OperationalError:
            pass
    for col_ in ("back_upper", "back_lower"):   # colours read on the saved BACK view of an earlier outfit
        try:
            db.execute(f"ALTER TABLE authorized_outfits ADD COLUMN {col_} TEXT")
        except sqlite3.OperationalError:
            pass
    # Hybrid Re-ID Branch B (body-shape): one running silhouette-ratio vector per
    # REGISTERED person, same rule as authorized_appearance above - only ever
    # written from a genuine FACE confirmation (see maybe_refresh_authorized_profile),
    # never from a shape-only match, so a borderline shape match can never
    # reinforce its own profile. A separate table (not a column on
    # authorized_appearance) because this vector has a different shape/dimension
    # and its own, independent lifecycle - see body_shape_extractor.py.
    db.execute("""CREATE TABLE IF NOT EXISTS body_shape_features (
        person_id TEXT PRIMARY KEY,
        shape_vector BLOB NOT NULL,
        quality REAL NOT NULL DEFAULT 0,
        samples INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # Hybrid Re-ID Branch C (pose). Same rule again: only ever written from a
    # genuine face confirmation, own table (different vector shape/lifecycle),
    # independent of both the OSNet and body-shape profiles above.
    db.execute("""CREATE TABLE IF NOT EXISTS pose_features (
        person_id TEXT PRIMARY KEY,
        pose_vector BLOB NOT NULL,
        quality REAL NOT NULL DEFAULT 0,
        samples INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    # One row per sighting (throttled - not every frame) of ANY of the three kinds of
    # identity the live view can show: a registered person, a face-based Unknown
    # (U-code), or a faceless Body code (B-code). This is the light-weight version of
    # the "track_observations" / "camera history" idea - enough to answer "which
    # cameras has this person been seen on, and when" without a heavier per-frame log.
    db.execute("""CREATE TABLE IF NOT EXISTS global_person_sightings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        global_id TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'unknown',
        label TEXT NOT NULL DEFAULT '',
        camera_id INTEGER,
        camera_name TEXT NOT NULL DEFAULT '',
        seen_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_global_sightings_id_time ON global_person_sightings(global_id, seen_at)")
    # 'clothes' = on this camera the ID was carried over from another camera by clothes alone (no face yet):
    # shown as a "Possible match" on Cross-Camera and never used to learn walking times. '' = normal.
    ensure_column(db, "global_person_sightings", "linked_by", "TEXT NOT NULL DEFAULT ''")
    # A small body photo of an identity on a camera (at most one per SIGHTING_SNAPSHOT_SECONDS), so the
    # Cross-Camera page can show who it was on each side of a move - also for faceless people, who never
    # get an event photo. taken_at is UTC like seen_at above. Kept SIGHTING_SNAPSHOT_KEEP_DAYS at most.
    db.execute("""CREATE TABLE IF NOT EXISTS sighting_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        code TEXT NOT NULL,
        camera_id INTEGER,
        image TEXT NOT NULL,
        taken_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_sighting_snapshots ON sighting_snapshots(code, camera_id, taken_at)")
    # Hybrid Re-ID: the camera-to-camera hand-off timeline for a global ID -
    # global_person_sightings already has the where/when; this is the A->B
    # relationship between two consecutive sightings, written by
    # global_id_manager.note_sighting() via record_global_sighting() below.
    # "plausible"=0 flags a hand-off too fast to be a real walk between two
    # cameras (more likely a mismatch) - kept, not dropped, for the debug view.
    db.execute("""CREATE TABLE IF NOT EXISTS camera_transitions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        global_id TEXT NOT NULL,
        from_camera_id INTEGER,
        to_camera_id INTEGER,
        transit_seconds REAL NOT NULL DEFAULT 0,
        plausible INTEGER NOT NULL DEFAULT 1,
        observed_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_camera_transitions_id_time ON camera_transitions(global_id, observed_at)")
    # Hybrid Re-ID: the heavier, per-branch-score version of global_person_sightings -
    # feeds the dashboard debug view (Appearance/Body-Shape/Pose/Fused score +
    # decision). A separate, throttled table rather than widening the light one
    # above, so existing code reading global_person_sightings is untouched.
    # Not yet written by the live tracker loop (fusion isn't wired in there yet -
    # see the integration plan's phased build order); the table exists so that
    # wiring has somewhere to write to once it lands.
    db.execute("""CREATE TABLE IF NOT EXISTS track_observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        global_id TEXT NOT NULL,
        camera_id INTEGER,
        track_local_id INTEGER,
        appearance_score REAL,
        body_shape_score REAL,
        pose_score REAL,
        fused_score REAL,
        decision TEXT NOT NULL DEFAULT '',
        observed_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_track_observations_id_time ON track_observations(global_id, observed_at)")
    # Hybrid Re-ID: the CANDIDATE identity state (see identity_state_manager.py) -
    # a visitor the fused score suggests might be a specific registered person,
    # pending an actual face confirmation. Same "not yet written by the live
    # loop" note as track_observations above.
    db.execute("""CREATE TABLE IF NOT EXISTS identity_candidates (
        candidate_id TEXT PRIMARY KEY,
        first_seen TEXT DEFAULT CURRENT_TIMESTAMP,
        last_seen TEXT DEFAULT CURRENT_TIMESTAMP,
        best_similarity REAL NOT NULL DEFAULT 0,
        linked_person_id TEXT,
        status TEXT NOT NULL DEFAULT 'Candidate')""")
    # Audit trail of why a candidate was ever linked toward a person - which
    # branch (appearance/body_shape/pose/face) contributed, and its score.
    db.execute("""CREATE TABLE IF NOT EXISTS identity_associations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        candidate_id TEXT NOT NULL,
        person_id TEXT NOT NULL,
        evidence_type TEXT NOT NULL DEFAULT '',
        score REAL NOT NULL DEFAULT 0,
        observed_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_identity_assoc_candidate ON identity_associations(candidate_id)")
    # Appearance of the person in each event (Phase 1: age, gender, clothes colour).
    # The *_type / headwear / glasses / bag / mask columns are filled by Phase 2 (AI vision).
    db.execute("""CREATE TABLE IF NOT EXISTS person_appearance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id INTEGER UNIQUE,
        camera_id INTEGER,
        camera_name TEXT NOT NULL DEFAULT '',
        person_id TEXT NOT NULL DEFAULT '',
        person_name TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT '',
        seen_at TEXT,
        age INTEGER,
        age_range TEXT NOT NULL DEFAULT '',
        gender TEXT NOT NULL DEFAULT '',
        upper_color TEXT NOT NULL DEFAULT '',
        upper_hex TEXT NOT NULL DEFAULT '',
        lower_color TEXT NOT NULL DEFAULT '',
        lower_hex TEXT NOT NULL DEFAULT '',
        upper_visible INTEGER NOT NULL DEFAULT 0,
        lower_visible INTEGER NOT NULL DEFAULT 0,
        age_samples INTEGER NOT NULL DEFAULT 0,
        upper_type TEXT NOT NULL DEFAULT '',
        lower_type TEXT NOT NULL DEFAULT '',
        headwear TEXT NOT NULL DEFAULT '',
        glasses TEXT NOT NULL DEFAULT '',
        bag TEXT NOT NULL DEFAULT '',
        mask TEXT NOT NULL DEFAULT '',
        description TEXT NOT NULL DEFAULT '',
        source TEXT NOT NULL DEFAULT 'local',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_appearance_time ON person_appearance(seen_at)")
    # AI Assistant: chat history per user, and daily usage (free API limits).
    db.execute("""CREATE TABLE IF NOT EXISTS ai_chat_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        tools TEXT NOT NULL DEFAULT '',
        created_at TEXT DEFAULT (datetime('now','localtime')))""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_ai_chat_user ON ai_chat_messages(user_id, id)")
    ensure_column(db, "ai_chat_messages", "media", "TEXT NOT NULL DEFAULT ''")
    db.execute("""CREATE TABLE IF NOT EXISTS ai_usage (
        day TEXT PRIMARY KEY,
        questions INTEGER NOT NULL DEFAULT 0,
        requests INTEGER NOT NULL DEFAULT 0)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_appearance_person ON person_appearance(person_id)")
    for key, value in defaults.items():
        db.execute("INSERT OR IGNORE INTO app_settings(setting_key,setting_value) VALUES (?,?)", (key, value))
    _migrate_security_and_time(db)
    db.commit()


# Tables whose created_at column SQLite fills with CURRENT_TIMESTAMP (UTC). Everything
# else in the system uses Sri Lanka local time, so new rows are switched to local time
# by a trigger and old rows are converted once.
_LOCAL_TIME_COLUMNS = (("people", "created_at"), ("cameras", "created_at"), ("access_history", "created_at"),
                       ("person_appearance", "created_at"))


def _migrate_security_and_time(db):
    # 1. Camera URLs (with passwords) are stored encrypted.
    for row in db.execute("SELECT id, rtsp_url FROM cameras").fetchall():
        value = row["rtsp_url"] or ""
        if value and not value.startswith("enc1:"):
            db.execute("UPDATE cameras SET rtsp_url=? WHERE id=?", (encrypt_secret(value), row["id"]))
            print(f"[Security] Camera {row['id']}: RTSP URL encrypted in the database.")
    # 2. Local time for created_at columns.
    done = db.execute("SELECT setting_value FROM app_settings WHERE setting_key='local_time_migrated'").fetchone()
    for table, column in _LOCAL_TIME_COLUMNS:
        cols = {r["name"] for r in db.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            continue
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS trg_{table}_{column}_local AFTER INSERT ON {table}
                       BEGIN UPDATE {table} SET {column}=datetime('now','localtime') WHERE rowid=NEW.rowid; END""")
        if not done:
            db.execute(f"UPDATE {table} SET {column}=datetime({column}, 'localtime') WHERE {column} IS NOT NULL")
    if not done:
        db.execute("INSERT OR REPLACE INTO app_settings(setting_key, setting_value) VALUES('local_time_migrated', '1')")
    # 3. Old, unused and empty tables from earlier versions.
    for table in ("access_events", "face_embeddings"):
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if exists and db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0:
            db.execute(f"DROP TABLE {table}")
            print(f"[Database] Removed the old empty table '{table}'.")


def get_settings():
    rows = get_db().execute("SELECT setting_key,setting_value FROM app_settings").fetchall()
    settings = {r["setting_key"]: r["setting_value"] for r in rows}
    try:
        settings["roi_points_json"] = json.loads(settings.get("roi_points", "[]"))
    except (ValueError, TypeError):
        settings["roi_points_json"] = []
    return settings


def save_settings(values):
    db = get_db()
    for key, value in values.items():
        db.execute("""INSERT INTO app_settings(setting_key,setting_value) VALUES (?,?)
        ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value""", (key, str(value)))
    db.commit()
