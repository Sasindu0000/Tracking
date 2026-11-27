"""Where everything lives.

Code is in smart_security/ (in git). Everything the system WRITES at runtime lives in
instance/ (never in git): the database, the secret keys, every uploaded / captured image
and video, and backups. Models are downloaded/exported into models/ (not in git either).

Override with environment variables when the data must live elsewhere (another disk):
    SMART_SECURITY_INSTANCE=D:\security-data      SMART_SECURITY_MODELS=D:\models
"""
import os
import shutil
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
INSTANCE_DIR = Path(os.environ.get("SMART_SECURITY_INSTANCE") or PROJECT_ROOT / "instance").resolve()
MODELS_DIR = Path(os.environ.get("SMART_SECURITY_MODELS") or PROJECT_ROOT / "models").resolve()

DB_PATH = INSTANCE_DIR / "security.db"
KEYS_DIR = INSTANCE_DIR / "keys"            # secret_key.txt, data_key.txt, ai_api_key.txt
UPLOADS_DIR = INSTANCE_DIR / "uploads"      # access/, events/, people/, profiles/, body_dataset/
BACKUPS_DIR = INSTANCE_DIR / "backups"

# Paths stored in the database are relative to INSTANCE_DIR and start with "uploads/"
# (e.g. "uploads/access/access_73_....jpg"), so DATA_ROOT / stored_path is the file.
DATA_ROOT = INSTANCE_DIR


def ensure_dirs():
    for d in (INSTANCE_DIR, KEYS_DIR, UPLOADS_DIR, BACKUPS_DIR,
              UPLOADS_DIR / "people", UPLOADS_DIR / "events", UPLOADS_DIR / "access"):
        d.mkdir(parents=True, exist_ok=True)


def migrate_legacy_layout(log=print):
    """Move data from the OLD layout (everything next to app.py, uploads under static/) into
    instance/. Only moves what is missing in instance/ - never overwrites. Safe to run every start."""
    moved = []
    pairs = [(PROJECT_ROOT / "security.db", DB_PATH)]
    pairs += [(PROJECT_ROOT / ("security.db" + s), INSTANCE_DIR / ("security.db" + s)) for s in ("-wal", "-shm")]
    pairs += [(PROJECT_ROOT / k, KEYS_DIR / k) for k in ("secret_key.txt", "data_key.txt", "ai_api_key.txt")]
    pairs += [(PROJECT_ROOT / "static" / "uploads", UPLOADS_DIR)]
    for src, dst in pairs:
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved.append(f"{src.relative_to(PROJECT_ROOT)} -> {dst}")
    for line in moved:
        log(f"[Paths] Moved {line}")
    return moved
