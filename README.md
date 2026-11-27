# Smart Security

A home security system for IP cameras. It does the following:

- recognises registered people by **face** (Authorized / Blocked / Unknown)
- keeps following them by **body and clothing** when the face is hidden (shown as *Candidate* unless the evidence is strong)
- tracks people **across cameras**, using the walking time between cameras
- records **Access History** (IN / OUT visits) from counting lines
- drives **ESP32** status lights and an alarm
- includes an **AI assistant** that answers questions about events and visits

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python scripts\create_admin.py     # first admin account
.venv\Scripts\python run.py                      # http://127.0.0.1:5000
```

Other devices on the same network open `http://<this PC's IP>:5000`. The console prints the
address at start-up. If they can't connect, allow Python / port 5000 through Windows
Firewall (Private network).

### Models (`models/`, not in git)

| File | Used for | How to get it |
|---|---|---|
| `best_model_quantized.onnx` | face anti-spoofing | `scripts\download_liveness_model.bat` |
| `yolo11n-seg.onnx` | person detection + body masks | `scripts\export_yolo_model.bat` |
| `yolo11n-pose.onnx` | pose (front/back view, pose Re-ID) | `scripts\export_yolo_pose_onnx.py` |
| `osnet_x0_25.onnx` | clothing Re-ID (original) | `scripts\export_osnet_onnx.py` |
| `reid_candidates\osnet_x0_25_msmt17_combineall.onnx` | clothing Re-ID (recommended) | torchreid MSMT17 weights converted to ONNX (copy the existing file; no script yet) |

The export scripts need PyTorch. Install `requirements-training.txt` into a **separate**
environment so it never changes the app's versions.

## Project layout

```
run.py                     start the system (python run.py)
smart_security/            the application
  app.py                   camera workers, recognition / tracking / matching rules, events
  web/                     pages and JSON APIs, one module per area (account, dashboard,
                           cameras, events, access, people, settings, ai)
  database.py              database path, connections, schema, settings
  auth.py                  login, roles, login lockout
  crypto.py                secret keys, camera-password encryption
  paths.py                 where every file lives (instance/, models/)
  vision/                  face, person, pose, body-shape, clothing colour
  reid/                    clothing Re-ID, fusion, global IDs, cross-camera time
  tracking/                body trackers (kalman, kalman2) + MOT metrics
  hardware/                ESP32 lights and alarm, GPU set-up
  ai/                      AI assistant
  templates/  static/      HTML, CSS, JS, icons (code assets only)
instance/                  RUNTIME DATA - never in git (see below)
models/                    ONNX models - never in git
scripts/                   admin / user creation, model downloads and exports, ESP32 tester
tools/                     evaluation: MOT tracking, Re-ID readiness
training/                  research: learned fusion model (PyTorch)
tests/                     unit + page tests
docs/                      architecture and design notes
```

## Data and privacy

Everything the system writes is in `instance/`:

| Path | Contents |
|---|---|
| `instance/security.db` | people, face and clothing vectors, events, access history, settings |
| `instance/keys/` | `secret_key.txt` (login cookies), `data_key.txt` (encrypts camera passwords), `ai_api_key.txt` |
| `instance/uploads/` | face crops, access snapshots, event images and videos, body crops |
| `instance/backups/` | automatic database backups |

- Photos and videos are served only to logged-in users, at `/uploads/...`. They are never public static files.
- To back up or move the system, copy `instance/`. Without `data_key.txt` the saved camera passwords can't be read.
- Old events and Access History (with their photos) are deleted automatically after the number of
  days set in **Settings → "Keep Events For" / "Keep Access History For"**. Unknown visitors'
  face and clothing vectors are removed about a minute after they leave.
- **Never commit `instance/`** (it is in `.gitignore`).

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests
```

## Configuration

Settings are in the web UI (**System Settings**). Optional environment variables (port,
data folder, CPU-only, and so on) are listed in `.env.example`.
