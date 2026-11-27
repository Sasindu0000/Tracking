"""Secret keys and encryption of stored secrets (camera passwords).

Keys live in instance/keys/ (or come from environment variables) and are created on first run:
  secret_key.txt - signs login cookies (a new one only logs everybody out)
  data_key.txt   - encrypts camera passwords in security.db (needed to read them back)
"""
import base64
import hashlib
import hmac
import os
import secrets

from smart_security import paths as _paths


# ---------------- Security ----------------
def _load_key_file(filename, env_name=None):
    """Read a random key from a local file, creating it on first run.

    Keep these files with security.db when you back up or move the system:
      secret_key.txt - signs login cookies (a new one only logs everybody out)
      data_key.txt   - encrypts camera passwords in security.db (needed to read them)
    Never share them or upload them to GitHub.
    """
    if env_name and os.environ.get(env_name, "").strip():
        return os.environ[env_name].strip()
    _paths.KEYS_DIR.mkdir(parents=True, exist_ok=True)
    path = _paths.KEYS_DIR / filename
    try:
        key = path.read_text(encoding="utf-8").strip()
        if len(key) >= 32:
            return key
    except OSError:
        pass
    key = secrets.token_hex(32)
    try:
        path.write_text(key + "\n", encoding="utf-8")
        print(f"[Security] Created {filename} (keep it private and back it up with security.db).")
    except OSError as exc:
        print(f"[Security] Could not save {filename}: {exc}. A temporary key is used until restart.")
    return key


# Camera passwords: RTSP URLs are stored encrypted ("enc1:..." values) with
# data_key.txt, using HMAC-SHA256 as a stream cipher plus an HMAC tag
# (encrypt-then-MAC, standard library only).
_DATA_KEY = None


def _data_keys():
    global _DATA_KEY
    if _DATA_KEY is None:
        master = _load_key_file("data_key.txt").encode("utf-8")
        _DATA_KEY = (hmac.new(master, b"smart-security-enc", hashlib.sha256).digest(),
                     hmac.new(master, b"smart-security-mac", hashlib.sha256).digest())
    return _DATA_KEY


def _keystream(key, nonce, length):
    out, counter = bytearray(), 0
    while len(out) < length:
        out += hmac.new(key, nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest()
        counter += 1
    return bytes(out[:length])


def encrypt_secret(text):
    text = str(text or "")
    if not text or text.startswith("enc1:"):
        return text
    enc_key, mac_key = _data_keys()
    nonce = secrets.token_bytes(16)
    plain = text.encode("utf-8")
    cipher = bytes(a ^ b for a, b in zip(plain, _keystream(enc_key, nonce, len(plain))))
    tag = hmac.new(mac_key, nonce + cipher, hashlib.sha256).digest()[:16]
    return "enc1:" + base64.urlsafe_b64encode(nonce + tag + cipher).decode("ascii")


def decrypt_secret(value):
    """Plain text is returned unchanged (older databases); '' if it cannot be decrypted."""
    value = str(value or "")
    if not value.startswith("enc1:"):
        return value
    try:
        raw = base64.urlsafe_b64decode(value[5:].encode("ascii"))
        nonce, tag, cipher = raw[:16], raw[16:32], raw[32:]
        enc_key, mac_key = _data_keys()
        if not hmac.compare_digest(tag, hmac.new(mac_key, nonce + cipher, hashlib.sha256).digest()[:16]):
            raise ValueError("wrong key or damaged value")
        return bytes(a ^ b for a, b in zip(cipher, _keystream(enc_key, nonce, len(cipher)))).decode("utf-8")
    except Exception as exc:
        print(f"[Security] Could not decrypt a camera URL ({exc}). Was data_key.txt changed? Re-enter the camera URL.")
        return ""
