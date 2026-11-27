"""Smart Security - helpers for far / small faces (pure functions, easy to test).

1. Three-band identity decision
   known      similarity >= threshold
   uncertain  threshold - margin <= similarity < threshold
              (looks like a registered person, but not clearly enough)
   unknown    similarity < threshold - margin
              (clearly not anyone registered)
   An "uncertain" frame is NOT counted as an Unknown vote. So a household
   member seen far away or blurred is not logged as a stranger; the system
   waits for a clearer frame instead.

2. Head-crop mosaic for faces the normal detector misses
   Face detection runs on a frame shrunk to 640 px wide, so a 45 px face in a
   1080p frame becomes ~15 px and is missed. For each YOLO person whose face
   was not found, the head area is cut from the FULL-RESOLUTION frame and
   enlarged. Up to four such crops are tiled into ONE 640x480 image, so the
   face model runs only once for all of them. Faces found in the mosaic are
   mapped back to frame coordinates and marked as lower-weight evidence.
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is a hard requirement of the project
    cv2 = None

BAND_KNOWN, BAND_UNCERTAIN, BAND_UNKNOWN = "known", "uncertain", "unknown"
UNCERTAIN_MARGIN_CHOICES = ("0", "0.08", "0.12", "0.16")

MOSAIC_W, MOSAIC_H = 640, 480     # matches the face model's det_size, so no extra resize
TILE_MARGIN = 8                   # grey gap between tiles so faces never touch a neighbour
MAX_TILES = 4
HEAD_MIN_PERSON_PX = 90           # person box shorter than this (full frame): too small even for a crop
HEAD_MAX_SCALE = 4.0              # never enlarge a crop more than this (blur adds nothing)
HEAD_MIN_FACE_PX = 24             # a recovered face must be at least this big in the full frame
HEAD_VOTE_WEIGHT = 0.6            # an enlarged face counts less than a clear one in identity voting


# ---------------------------------------------------------------- 3 bands ---

def classify_band(similarity, threshold, margin):
    """Return 'known' | 'uncertain' | 'unknown' for one face similarity."""
    try:
        s, t = float(similarity), float(threshold)
        m = float(margin or 0.0)
    except (TypeError, ValueError):
        return BAND_UNKNOWN
    if s >= t:
        return BAND_KNOWN
    if m > 0 and s >= t - m:
        return BAND_UNCERTAIN
    return BAND_UNKNOWN


def parse_margin(value, default=0.12):
    text = str(value if value is not None else "")
    return float(text) if text in UNCERTAIN_MARGIN_CHOICES else float(default)


def is_decisive(det):
    """True when this frame may vote for an identity (known or clearly unknown)."""
    return det.get("recognized_band", BAND_KNOWN) != BAND_UNCERTAIN


def vote_weight(det, quality):
    """Identity vote weight: frame quality x source weight (enlarged faces count less)."""
    try:
        q = float(quality)
    except (TypeError, ValueError):
        q = 0.0
    try:
        w = float(det.get("vote_weight", 1.0))
    except (TypeError, ValueError):
        w = 1.0
    return max(0.1, q) * max(0.05, w)


def holds_identity(det, track):
    """True when this detection must NOT overwrite a track that already has a name.

    An uncertain frame, or an enlarged head-crop face that came out Unknown, is
    weak evidence: it cannot turn a recognised household member into a stranger.
    """
    name = str(track.get("recognized_name") or "Unknown").strip().lower()
    if name in ("", "unknown", "none", "null"):
        return False
    band = det.get("recognized_band")
    weak = band == BAND_UNCERTAIN or (det.get("source") == "head_crop" and band == BAND_UNKNOWN)
    if not weak:
        return False
    # Weak evidence may only PROTECT the name when it is plausibly still the same
    # person. Without these checks, a different (unknown) person whose face got
    # associated with this track by position - the named person walked off, the
    # stranger stepped into the same spot - inherited the green Authorized box.
    if band == BAND_UNCERTAIN:
        candidate = str(det.get("candidate_id") or "").strip()
        track_id = str(track.get("recognized_id") or "").strip()
        if candidate and track_id and candidate != track_id:
            return False  # looks most like a DIFFERENT registered person
    return _same_face(det.get("embedding"), track.get("embedding"))


# Cosine between two face embeddings of the SAME person in consecutive frames is
# normally well above this; two different people are normally well below it.
SAME_FACE_MIN_SIM = 0.30


def _same_face(a, b):
    """True when two face embeddings plausibly belong to the same person, or when
    either is missing (cannot tell - keep the old behaviour)."""
    if a is None or b is None:
        return True
    try:
        a = np.asarray(a, dtype=np.float32).ravel()
        b = np.asarray(b, dtype=np.float32).ravel()
        if a.shape != b.shape:
            return True
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            return True
        return float(np.dot(a, b) / (na * nb)) >= SAME_FACE_MIN_SIM
    except Exception:
        return True


# ------------------------------------------------------------- head crops ---

def head_region(person, frame_shape):
    """Head-and-shoulders box (full-frame pixels) inside a person box, or None."""
    h, w = frame_shape[:2]
    px1, py1, px2, py2 = (float(person[k]) for k in ("x1", "y1", "x2", "y2"))
    bw, bh = px2 - px1, py2 - py1
    if bh < HEAD_MIN_PERSON_PX or bw < 8:
        return None
    cx = (px1 + px2) / 2.0
    # Standing body (tall box): head + shoulders is the top ~28 %.
    # Close person (box is mostly head and chest): the top ~55 %.
    share = 0.28 if bh >= 1.8 * bw else 0.55
    half = max(bw * 0.42, bh * share * 0.45)
    x1, x2 = int(max(0, cx - half)), int(min(w, cx + half))
    y1, y2 = int(max(0, py1 - 0.04 * bh)), int(min(h, py1 + share * bh))
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None
    return x1, y1, x2, y2


def _tile_layout(count):
    """(tile_w, tile_h, columns): one big tile for a single person, 2x2 otherwise."""
    if count <= 1:
        return MOSAIC_W, MOSAIC_H, 1
    if count == 2:
        return MOSAIC_W // 2, MOSAIC_H, 2
    return MOSAIC_W // 2, MOSAIC_H // 2, 2


def build_head_mosaic(frame, persons, existing_faces=(), face_in_person=None, max_tiles=MAX_TILES):
    """Tile the head areas of people without a found face into one 640x480 image.

    Returns (mosaic or None, tiles). Each tile records how to map points back:
    frame_x = (mosaic_x - ox) / scale + x1.
    """
    if cv2 is None or frame is None or not persons:
        return None, []
    candidates = []
    for person in persons:
        if face_in_person is not None:
            try:
                if any(face_in_person(f, person) is not None for f in existing_faces):
                    continue  # the normal detector already has this person's face
            except Exception:
                pass
        region = head_region(person, frame.shape)
        if region is not None:
            candidates.append((region, person))
    if not candidates:
        return None, []
    # Biggest people first: they are the most likely to give a usable face.
    candidates.sort(key=lambda c: float(c[1]["y2"]) - float(c[1]["y1"]), reverse=True)
    candidates = candidates[:max(1, int(max_tiles))]

    tile_w, tile_h, cols = _tile_layout(len(candidates))
    mosaic = np.full((MOSAIC_H, MOSAIC_W, 3), 114, dtype=np.uint8)
    tiles = []
    for i, ((x1, y1, x2, y2), person) in enumerate(candidates):
        crop = frame[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        if ch < 4 or cw < 4:
            continue
        scale = min((tile_w - 2 * TILE_MARGIN) / float(cw), (tile_h - 2 * TILE_MARGIN) / float(ch), HEAD_MAX_SCALE)
        nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(crop, (nw, nh), interpolation=interp)
        tx, ty = (i % cols) * tile_w, (i // cols) * tile_h
        ox, oy = tx + (tile_w - nw) // 2, ty + (tile_h - nh) // 2
        mosaic[oy:oy + nh, ox:ox + nw] = resized
        tiles.append({"ox": ox, "oy": oy, "w": nw, "h": nh, "scale": scale,
                      "x1": x1, "y1": y1, "person": person})
    if not tiles:
        return None, []
    return mosaic, tiles


def _iou(a, b):
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]))
    area_b = max(1.0, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
    return inter / (area_a + area_b - inter)


def map_mosaic_faces(faces, tiles, existing_faces=()):
    """Map faces found in the mosaic back to full-frame coordinates.

    Keeps at most one face per tile (the highest score), drops faces that are
    still too small or that duplicate a face the normal detector already found,
    and marks the rest as head-crop evidence with a lower vote weight.
    """
    best_per_tile = {}
    for face in faces or []:
        cx = (float(face["x1"]) + float(face["x2"])) / 2.0
        cy = (float(face["y1"]) + float(face["y2"])) / 2.0
        for index, tile in enumerate(tiles):
            if tile["ox"] <= cx < tile["ox"] + tile["w"] and tile["oy"] <= cy < tile["oy"] + tile["h"]:
                current = best_per_tile.get(index)
                if current is None or float(face.get("score", 0)) > float(current.get("score", 0)):
                    best_per_tile[index] = face
                break
    mapped = []
    for index, face in best_per_tile.items():
        tile = tiles[index]
        s = float(tile["scale"]) or 1.0
        item = dict(face)
        for key in ("x1", "x2"):
            item[key] = int(round((float(face[key]) - tile["ox"]) / s + tile["x1"]))
        for key in ("y1", "y2"):
            item[key] = int(round((float(face[key]) - tile["oy"]) / s + tile["y1"]))
        if face.get("kps"):
            item["kps"] = [[(float(p[0]) - tile["ox"]) / s + tile["x1"],
                            (float(p[1]) - tile["oy"]) / s + tile["y1"]] for p in face["kps"]]
        if max(item["x2"] - item["x1"], item["y2"] - item["y1"]) < HEAD_MIN_FACE_PX:
            continue
        if any(_iou(item, e) > 0.30 for e in existing_faces):
            continue
        # Liveness on an enlarged crop is not reliable: leave it unset so the
        # track keeps its earlier state (and the LED never trusts it alone).
        for key in ("liveness", "live_score", "print_score", "replay_score", "spoof_score"):
            item.pop(key, None)
        item["source"] = "head_crop"
        item["vote_weight"] = HEAD_VOTE_WEIGHT
        mapped.append(item)
    return mapped
