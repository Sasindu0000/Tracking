# Architecture

## How a frame is processed

```
IP camera (RTSP)
  └─ camera worker thread (one per camera, smart_security/app.py: _camera_worker_loop)
       ├─ face detection + anti-spoof        vision/face_detection.py
       ├─ face recognition vs registered      vision/face_recognition.py
       ├─ person detection + body masks       vision/person_detection.py
       ├─ body tracker (kalman / kalman2)     tracking/body_tracker.py, tracking/tracker.py
       ├─ face → body linking: the name rides on the body box
       ├─ faceless body → registered person?  reid/cross_cam_reid.py (OSNet clothing vector)
       │     + colour, shape, pose            vision/appearance.py, vision/body_shape_extractor.py, vision/pose_*.py
       │     + fusion                          reid/feature_fusion.py
       │     + walking time between cameras    reid/global_id_manager.py
       ├─ events (+ image / video clip)       instance/uploads/events
       ├─ IN/OUT line crossing → Access History
       └─ ESP32 lights / alarm (USB serial)    hardware/esp32.py
Web UI (Flask + Waitress) ── web/*.py pages + JSON APIs, live MJPEG view, AI assistant (ai/ai_agent.py)
```

## Identity rules (home security: never call a stranger Authorized)

| Evidence | Shown as |
|---|---|
| Face recognised, Authorized person | **Authorized** |
| Face recognised, Blocked person | **Blocked** (alarm / red light) |
| Face seen, not registered | **Unknown** (visitor code U####) |
| Face hidden, clothes and body match a registered person | **Candidate** |
| Face hidden, very strong match AND a face saw this person recently (this camera, or another camera a plausible walk ago) | **Authorized** (setting "Show Authorized When Face Is Hidden"; never for Blocked) |
| Face hidden, no match | Unknown (body code B####) |

Other rules:

- A clothes-only match never trains a profile and never counts as a face sighting for the next camera.
- A Candidate-only visit in Access History is never counted as an Authorized visit.
- A person seen on another camera only seconds ago can't be matched here; set "Cameras Overlap?" if two views overlap.

## Clothing profiles

- A clean face-confirmed sample (full body, not crowded, in the detection area) saves or refreshes the
  person's **current outfit**.
- A new or incomplete outfit starts an automatic **20 s walk recording**, which collects front + back and
  near + far views.
- Earlier outfits are kept (up to 5, each for 30 days after it was last worn).
- Faceless matching only uses an outfit within "Saved Clothing Profile Valid For".

## Data

`smart_security/paths.py` is the only place that knows where files live:

- `instance/security.db`: SQLite, WAL mode. Columns are added in `init_db()` with `ensure_column`.
- `instance/keys/`: secrets. Environment variables override them.
- `instance/uploads/`: served by `uploaded_file()` at `/uploads/...` to logged-in users only.
  The database stores paths relative to `instance/` (for example `uploads/access/x.jpg`). Templates
  turn them into URLs with `media_url()`.
- On start-up, `paths.migrate_legacy_layout()` moves data from the old layout (next to `app.py`,
  uploads under `static/`) into `instance/`. It never overwrites.

## Module layers

Each module only imports from the layers above it (no import cycles):

```
paths            where files live
crypto           keys, encryption of stored secrets
database         DB_PATH, connections, schema (init_db), settings
auth             login, roles, lockout
hardware/esp32   lights and alarm
vision/ reid/ tracking/ ai/      recognition building blocks
app              camera workers, matching rules, events, access history, profiles
web/*            pages and APIs - registered on app.app by the LAST line of app.py
```

- `database.DB_PATH` is the only copy of the database location. Code reads it at call time, so
  tests set `database.DB_PATH` to a temporary file.
- Globals that `app.py` rebinds (galleries, caches) are read by the page modules as `core.<name>`
  (`from smart_security import app as core`), never imported by value. The same goes for the ESP32
  connection state: read it as `esp32.<name>`.
- URLs and endpoint names did not change when the pages moved into `web/`.

## Next refactoring steps

`smart_security/app.py` is now about 9,000 lines. What is left, in order of risk:

1. `access/`: Access History recording and Candidate pairing (well tested, low risk).
2. `profiles/`: clothing profile saving and the 20 s walk / view recording.
3. `reid` matching rules (`identify_by_features` and helpers). Tests patch
   `A._authorized_appearance_gallery`, so move those patches with the code.
4. The camera worker loop (`_camera_worker_loop`, about 2,500 lines, one function). Add tests
   around its pieces first, then split it into reader / detection / tracking / drawing stages.
5. Numbered database migrations in place of `ensure_column` calls.
