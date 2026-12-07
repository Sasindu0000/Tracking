# Smart Security: Full System Report

Report date: 2026-11-27 · Version: Smart_security_v3.0 (git `a60113a`)

## 1. Overview

Smart Security is a home security system for IP cameras. It runs on one Windows PC and is used from a web browser. It:

- recognises registered people by **face** and labels them **Authorized**, **Blocked** or **Unknown**;
- keeps following a person by **body and clothing** when the face is hidden, and shows them as **Candidate** unless the evidence is very strong;
- tracks people **across cameras**, using the walking time between cameras as a check;
- records **Access History** (IN / OUT visits) from counting lines drawn on each camera;
- records **events** with a snapshot and a short video clip;
- drives **ESP32** status lights and an alarm over USB;
- includes an **AI assistant** that answers questions about events and visits.

The design rule is that a stranger is never shown as Authorized. A clothes-only match never becomes a face sighting, never trains a profile, and never counts as an Authorized visit.

## 2. Technology

| Area | Technology |
|---|---|
| Language | Python 3 (virtual environment `.venv`) |
| Web | Flask 3.1.3, Jinja2, Werkzeug; served by Waitress 3.0.2 (24 threads by default) |
| Computer vision | OpenCV 4.11, NumPy 1.26, SciPy 1.15 |
| Face | InsightFace 2.1 (detection and recognition) plus an ONNX anti-spoofing model |
| Person, body, pose | YOLO11n-seg and YOLO11n-pose, in ONNX format |
| Clothing Re-ID | OSNet x0.25, in ONNX format |
| Runtime | onnxruntime-gpu 1.16.3 (CUDA 11.8 / cuDNN 8); falls back to CPU (`FORCE_CPU=1` or onnxruntime 1.16.3) |
| Database | SQLite in WAL mode (`instance/security.db`) |
| Hardware | ESP32 over USB serial (pyserial, default `COM3`, 115200 baud) |
| Front end | Server-rendered HTML templates, CSS, small JS files, live view as MJPEG |

## 3. Size and structure

| Item | Count |
|---|---|
| Application code (`smart_security/`) | about 19,600 lines of Python |
| Largest file | `app.py`, 9,302 lines (206 top-level functions and classes) |
| HTML pages | 25 templates |
| Web routes | about 150 (in `smart_security/web/`) |
| Database tables | 20+ |
| Unit and page tests | 115 tests in 14 files |
| Git history | 12 commits, tagged v1.0, v2.0 and v3.0 |

```
run.py                  start the system
smart_security/         the application
  app.py                camera workers, matching rules, events, access history, profiles
  web/                  pages and JSON APIs: account, dashboard, cameras, events,
                        access, people, settings, ai
  database.py           connections, schema, settings
  auth.py  crypto.py  paths.py
  vision/               face, person, pose, body shape, clothing colour
  reid/                 clothing Re-ID, feature fusion, global IDs, cross-camera time
  tracking/             body trackers (kalman, kalman2) and MOT metrics
  hardware/             ESP32 and GPU set-up
  ai/                   AI assistant
  templates/ static/    UI assets
instance/               runtime data, never in git (2.4 GB at the time of this report)
models/                 ONNX models, never in git (48 MB)
scripts/ tools/ training/ tests/ docs/
```

## 4. How a frame is processed

Each enabled camera has one worker thread (`_camera_worker_loop` in `app.py`), which starts with the system and keeps running even when no dashboard is open.

1. **Read** the RTSP stream.
2. **Face detection** with anti-spoofing (live / spoof check).
3. **Face recognition** against registered people.
4. **Person detection** with body masks (YOLO11n-seg).
5. **Body tracking** (Kalman-filter trackers) so each person keeps one box between frames.
6. **Face-to-body link**: the name found by the face is carried on the body box.
7. **Faceless matching**: a body with no visible face is compared to registered people using the clothing vector (OSNet), clothing colour, body shape and pose. These are combined (fusion), and the walking time since another camera is checked.
8. **Events**: an event is saved with an image and a video clip.
9. **Line crossing**: crossing the IN or OUT line writes an Access History visit.
10. **ESP32**: lights and alarm follow what the chosen camera sees.

## 5. Identity rules

| Evidence | Shown as |
|---|---|
| Face recognised, Authorized person | **Authorized** |
| Face recognised, Blocked person | **Blocked** (alarm and red light) |
| Face seen, not registered | **Unknown** (visitor code `U####`) |
| Face hidden, clothes and body match a registered person | **Candidate** |
| Face hidden, very strong match and a face saw this person recently (same camera, or another camera a plausible walk ago) | **Authorized** (setting "Show Authorized When Face Is Hidden"; never for Blocked) |
| Face hidden, no match | Unknown (body code `B####`) |

## 6. Clothing profiles

- A clean, face-confirmed sample (full body, not crowded, inside the detection area) saves or refreshes the person's **current outfit**.
- A new or incomplete outfit starts an automatic **20 second walk recording** that collects front and back views, near and far.
- Up to 5 earlier outfits are kept, each for 30 days after it was last worn.
- Faceless matching uses only an outfit that is within "Saved Clothing Profile Valid For".

## 7. Web application

| Area | Main pages and functions |
|---|---|
| Account | Login, admin login, profile, theme, switch between admin view and user view |
| Dashboard | Admin dashboard, user view, IN / OUT counts |
| Cameras | Add, edit, delete, enable, test; live view (MJPEG); detection area (ROI); IN / OUT counting lines; per-camera setting overrides |
| Events | Event logs, event videos and player, retention, save an event to the Re-ID data |
| People | Register people (face check, photo upload, video enrolment), users, clothing, body-shape and pose profiles, saved profiles |
| Access | Access History (page, CSV export, delete), cross-camera page, global persons |
| Settings | Face, anti-spoofing, person detection, tracking and Re-ID thresholds, feature weights, ESP32, alarm |
| AI assistant | Chat page and a widget on other pages; provider settings and API key |

### Roles and access control

- Two roles: **admin** and **user**. Admin-only routes sit under `/admin/...`.
- Login lockout: 5 wrong passwords for one username (or 20 from one computer) within 10 minutes locks further attempts for 5 minutes.
- Photos and videos are served at `/uploads/...` only to logged-in users. They are never public static files.
- `tests/test_routes_security.py` checks the route protections.

## 8. Database (SQLite)

| Group | Tables |
|---|---|
| Accounts and settings | `users`, `app_settings`, `camera_settings` |
| Cameras | `cameras`, `camera_rois`, `camera_lines`, `line_crossings` |
| People | `people`, `unknown_faces`, `body_persons` |
| Events and visits | `events`, `access_history`, `global_person_sightings` |
| Clothing and body profiles | `authorized_appearance`, `authorized_outfits`, `authorized_band_profiles`, `outfit_samples`, `body_shape_features`, `pose_features` |
| Re-ID data | tables created by `reid/reid_dataset.py` |

The schema is created in `init_db()`. New columns are added with `ensure_column`, so older databases are upgraded in place.

## 9. AI assistant

- The model answers questions such as "Who came in after 10 am today wearing a red top?" or "Who is inside right now?".
- It calls a small set of **read-only** tools. Each tool runs a fixed, parameterised SELECT on a read-only SQLite connection and returns a limited number of rows. The model never writes SQL and never sees the database file.
- Supported providers: Gemini, OpenAI, local Ollama (offline), or any OpenAI-compatible endpoint.
- Privacy: registered names are replaced by IDs (`P001` and so on) before anything is sent, and put back locally in the answer (on by default). Face vectors, photos, passwords, the users table, RTSP URLs, e-mail addresses and file paths are never sent.
- The API key comes from an environment variable or `instance/keys/ai_api_key.txt`. It is not stored in the database.

## 10. Hardware (ESP32)

- Connected over USB serial. The port is set with `ESP32_PORT` (default `COM3`).
- The light follows the people the chosen camera sees now. An Authorized event blinks green for 2 seconds and a Blocked event blinks red for 2 seconds.
- A Blocked person triggers the alarm. The alarm can be armed and disarmed from Settings, and the saved state is restored on start-up.
- A watchdog thread reconnects the board if the USB cable is re-plugged.
- `scripts/esp32_led.py` is a stand-alone tester.

## 11. Security and privacy

| Topic | How it is handled |
|---|---|
| Passwords | Stored as hashes |
| Camera passwords | Encrypted with `instance/keys/data_key.txt`. Without that key they cannot be read |
| Login cookies | Signed with `secret_key.txt` or the `SECRET_KEY` variable |
| Brute force | Login lockout (see section 7) |
| Media | Only for logged-in users |
| Retention | Old events and Access History are deleted automatically after the days set in Settings. Unknown visitors' face and clothing vectors are removed about a minute after they leave |
| Network | Listens on `0.0.0.0` by default (reachable on the local network). Set `HOST=127.0.0.1` to allow this PC only. There is no HTTPS, so use it only on a trusted network |
| Backups | Automatic database backups in `instance/backups/`. To move the system, copy `instance/` |

## 12. Testing and evaluation

- **Unit and page tests**: `python -m unittest discover -s tests`. Result when this report was written: **115 tests, all passed** (28 seconds).
- The tests cover Access History and Candidate pairing, the AI agent, cross-camera time, ESP32, feature fusion, outfit changes and views, tracking, one box per person, the cross-camera page, and route security.
- **Evaluation tools** (`tools/`): `mot_eval.py` and `mot_replay.py` for tracking quality, `reid_eval.py` for Re-ID readiness.
- **Research** (`training/fusion/`): a learned fusion model in PyTorch, with ONNX export. It needs `requirements-training.txt` in a separate environment.

## 13. Running and deployment

- Start with the batch file on the Desktop, or `python run.py`. It prints `http://127.0.0.1:5000` and the LAN addresses for other devices.
- First use: run `scripts\create_admin.py` to create an admin account.
- Settings are changed in the web UI. Optional variables are listed in `.env.example`: `HOST`, `PORT`, `SERVER_THREADS`, `FLASK_DEBUG`, `SMART_SECURITY_INSTANCE`, `SMART_SECURITY_MODELS`, `SECRET_KEY`, `GEMINI_API_KEY`, `FORCE_CPU`, `FACE_DET_SIZE`, `VIDEO_HW_DECODE`, `EVENT_VIDEO_ENCODER`, `ESP32_PORT`.
- Other devices may need Python and port 5000 allowed through Windows Firewall (Private network).

## 14. Strengths

- Clear privacy and identity rules, written down and covered by tests.
- Several signals are combined (face, clothing, colour, shape, pose, walking time), so one weak signal does not decide an identity.
- The AI assistant is read-only and hides names from the provider.
- Data is kept in one folder (`instance/`), which makes backup and moving simple.
- Works without a GPU, and has automatic retention and backups.

## 15. Risks and recommended improvements

| # | Issue | Suggestion |
|---|---|---|
| 1 | `app.py` is 9,302 lines, and `_camera_worker_loop` alone is about 2,500 lines in one function. It is hard to read, test and change safely | Follow the refactoring order in `docs/ARCHITECTURE.md`: `access/`, `profiles/`, Re-ID matching, then split the worker loop into reader, detection, tracking and drawing stages |
| 2 | Schema changes use `ensure_column` calls | Move to numbered database migrations |
| 3 | The server speaks plain HTTP on all network interfaces | Use it only on a trusted network, put it behind a reverse proxy with HTTPS if it is ever exposed, and keep `HOST=127.0.0.1` where remote access is not needed |
| 4 | `instance/` is 2.4 GB and holds personal data (faces, photos, videos) | Make sure it is never committed (it is in `.gitignore`), encrypt the disk, back it up, and keep the retention days short |
| 5 | The recommended clothing model (`osnet_x0_25_msmt17_combineall.onnx`) has no export script | Add a script so it can be rebuilt. At the last start-up the log showed the original ImageNet model (`osnet_x0_25.onnx`) in use |
| 6 | `models/` has leftovers (`.onnx.bak`, `.pt`, `.pth` files) | Remove what is not used, to keep it small and clear |
| 7 | The GPU stack is pinned to CUDA 11.8 / cuDNN 8 | Keep the pinned versions, and document how to switch to CPU for a new PC |
| 8 | The tests cover the matching rules but not the camera worker loop end to end | Add tests around its pieces as it is split (see item 1) |

## 16. Conclusion

The system is complete and working: all 115 tests pass, and every function in the original goals (face and body recognition, cross-camera tracking, Access History, ESP32 alarm and AI assistant) is implemented. The main long-term work is to split the very large `app.py` and to harden the network side before any use outside a trusted home network.
