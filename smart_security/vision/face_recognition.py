"""Face recognition gallery for Smart Security, reusing face_detection.py's InsightFace model."""
from pathlib import Path
import sqlite3
import threading
import cv2
import numpy as np

from smart_security.paths import PROJECT_ROOT as BASE_DIR, DB_PATH, UPLOADS_DIR
PEOPLE_DIR = UPLOADS_DIR / "people"
_gallery = None
_gallery_lock = threading.Lock()

def invalidate_gallery():
    global _gallery
    with _gallery_lock:
        _gallery = None

def _normalise(embedding):
    if embedding is None:
        return None
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if arr.size and norm > 1e-8 else None

def rebuild_gallery(db_path=None):
    global _gallery
    from smart_security.vision.face_detection import get_face_app
    db_path = Path(db_path) if db_path else DB_PATH
    face_app = get_face_app()
    if face_app is None:
        raise RuntimeError("InsightFace model from face_detection.py is unavailable.")
    PEOPLE_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path), timeout=3) as con:
        con.row_factory = sqlite3.Row
        people = con.execute("""SELECT person_id,name,department,status,photo_filename
                                FROM people WHERE photo_filename IS NOT NULL AND photo_filename<>''""").fetchall()
    gallery = []
    for person in people:
        # New registrations store images in a per-person folder and keep the first
        # relative path in photo_filename. Legacy records with a single filename
        # remain supported without changing the existing SQLite schema.
        stored_path = Path(person["photo_filename"])
        first_path = PEOPLE_DIR / stored_path
        if not first_path.is_file():
            # Legacy safety: accept old basename-only values.
            first_path = PEOPLE_DIR / stored_path.name
        if not first_path.is_file():
            continue
        if first_path.parent != PEOPLE_DIR and first_path.parent.is_dir():
            image_paths = sorted(p for p in first_path.parent.iterdir()
                                 if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        else:
            image_paths = [first_path]
        for path in image_paths:
            image = cv2.imread(str(path))
            if image is None:
                continue
            try:
                faces = face_app.get(image)
                if not faces:
                    print(f"[FaceRecognition] No face found in registered photo: {path.name}")
                    continue
                # Use the largest detected face if an image accidentally contains more than one.
                face = max(faces, key=lambda f: float(max(0, f.bbox[2]-f.bbox[0]) * max(0, f.bbox[3]-f.bbox[1])))
                emb = _normalise(getattr(face, "normed_embedding", None))
                if emb is not None:
                    gallery.append({"person_id":person["person_id"], "name":person["name"],
                                    "department":person["department"] or "", "status":person["status"] or "Unknown",
                                    "embedding":emb})
            except Exception as exc:
                print(f"[FaceRecognition] Failed processing {path.name}: {exc}")
    with _gallery_lock:
        _gallery = gallery
    print(f"[FaceRecognition] Gallery ready: {len(gallery)} registered face(s).")
    return len(gallery)

def best_match(embedding):
    """Closest registered person with NO threshold applied (or None when the
    gallery is empty). app.py uses it for the three-band decision: a face just
    below the threshold is "uncertain" and does not turn a known person's track
    into a stranger. This function was missing, so app.py's import silently
    failed and every slightly-blurred/half-turned face counted as Unknown."""
    return recognize_embedding(embedding, threshold=-1.0)


def recognize_embedding(embedding, threshold=0.42):
    query = _normalise(embedding)
    if query is None:
        return None
    global _gallery
    if _gallery is None:
        rebuild_gallery()
    gallery = _gallery or []
    if not gallery:
        return None

    # Stack compatible normalized embeddings once per call and use a single
    # NumPy matrix operation instead of a Python loop for every detected face.
    compatible = [person for person in gallery
                  if person["embedding"].shape == query.shape]
    if not compatible:
        return None

    matrix = np.stack([person["embedding"] for person in compatible], axis=0)
    scores = matrix @ query
    best_index = int(np.argmax(scores))
    best_score = float(scores[best_index])
    if best_score < float(threshold):
        return None

    best = compatible[best_index]
    # Runner-up = the best score of any OTHER registered person (a person has several
    # photos; their own other photos are not a rival). app.py rejects a match that does
    # not beat the runner-up clearly - two similar faces must not be told apart by luck.
    second_score, second_id = -1.0, ""
    for idx, person in enumerate(compatible):
        if person["person_id"] != best["person_id"] and float(scores[idx]) > second_score:
            second_score, second_id = float(scores[idx]), person["person_id"]
    return {"person_id":best["person_id"], "name":best["name"], "department":best["department"],
            "status":best["status"], "similarity":best_score,
            "second_similarity":second_score, "second_id":second_id}
