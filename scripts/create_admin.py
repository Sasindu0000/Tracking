
import sqlite3
import getpass
from pathlib import Path
from werkzeug.security import generate_password_hash

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root
from smart_security.paths import DB_PATH  # noqa: E402
db_path = DB_PATH

username = input("Admin username: ").strip()
password = getpass.getpass("Admin password (minimum 12 characters): ")
confirm = getpass.getpass("Confirm password: ")

if not username or len(password) < 12:
    raise SystemExit("Enter a username and a password with at least 12 characters.")

if password != confirm:
    raise SystemExit("Passwords do not match.")

db = sqlite3.connect(db_path)

db.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'user',
        full_name TEXT NOT NULL DEFAULT '',
        email TEXT NOT NULL DEFAULT '',
        department TEXT NOT NULL DEFAULT ''
    )
""")

try:
    db.execute("""
        INSERT INTO users (username, password_hash, role, full_name)
        VALUES (?, ?, 'admin', 'Administrator')
    """, (username, generate_password_hash(password)))

    db.commit()
    print("Admin account created successfully.")

except sqlite3.IntegrityError:
    print("Username already exists.")

finally:
    db.close()
