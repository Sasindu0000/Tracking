import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from getpass import getpass

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root
from smart_security.paths import DB_PATH as _DB  # noqa: E402
DB_PATH = str(_DB)

username = input("Enter username: ").strip()
old_password = getpass("Current password: ")
new_password = getpass("New password: ")
confirm_password = getpass("Confirm new password: ")

if new_password != confirm_password:
    print("New passwords do not match.")
    raise SystemExit

if len(new_password) < 5:
    print("Use at least 10 characters.")
    raise SystemExit

with sqlite3.connect(DB_PATH) as db:
    row = db.execute(
        "SELECT id, password_hash FROM users WHERE username = ?",
        (username,)
    ).fetchone()

    if not row or not check_password_hash(row[1], old_password):
        print("Username or current password is incorrect.")
        raise SystemExit

    db.execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (generate_password_hash(new_password), row[0])
    )

print("Password changed successfully.")