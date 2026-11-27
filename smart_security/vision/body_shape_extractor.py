"""Smart Security - body-shape (silhouette) Re-ID branch, "Branch B" of the
Hybrid Clothing-Resistant Re-ID design.

Turns a YOLO11n-seg person mask into a normalised vector of body-WIDTH
RATIOS at four standard levels (shoulder / chest / waist / hip), never
absolute pixels - the same two people photographed near and far must get
close to the same vector.

Important limitation (kept from the spec, not papered over): a segmentation
mask is the outline of a person's CLOTHING, not their skeleton. A loose
jacket changes the measured ratios; a different pose (arms out, crouching)
changes them too. This branch is therefore a WEAK, secondary signal, never
strong enough to assign an identity by itself - see feature_quality.py and
app.py's fusion (never promotes on its own, same rule as the existing OSNet
appearance branch in cross_cam_reid.py).

extract_shape_vector() returns None (no shape signal this frame) whenever:
  * there is no mask at all (box-only YOLO model, or box-only detection)
  * the box is too small/too far for the measurement to be meaningful
  * fewer than MIN_LEVELS of the 4 measurement rows have a usable width
It never raises - same contract as cross_cam_reid.extract_embedding().
"""
from __future__ import annotations

import numpy as np

# Measurement rows, as a fraction of the person box height - matched to
# appearance.py's PERSON_UPPER/PERSON_LOWER (0.20-0.50 shirt, 0.56-0.88
# trousers) so both branches agree on where the torso/legs actually are for
# a whole, uncut standing body.
SHOULDER_ROW = 0.14
CHEST_ROW = 0.28
WAIST_ROW = 0.48
HIP_ROW = 0.60
ROWS = {"shoulder": SHOULDER_ROW, "chest": CHEST_ROW, "waist": WAIST_ROW, "hip": HIP_ROW}

MIN_BOX_HEIGHT_PX = 90     # below this the mask is too coarse to measure reliable widths
MIN_LEVELS = 3             # need at least 3 of the 4 rows to have a usable width
MIN_ROW_WIDTH_PX = 4       # a measured run shorter than this is noise, not a body edge

# Vector layout: ratios against the hip width (the most stable, least-pose-sensitive
# level), plus overall elongation (box height / hip width). Order is fixed so
# every stored vector means the same thing.
VECTOR_KEYS = ("shoulder_hip", "chest_hip", "waist_hip", "height_hip")


def _row_width(mask_row):
    """Width in px of the longest run of mask pixels in one mask row, or 0."""
    if mask_row.size == 0 or not mask_row.any():
        return 0
    idx = np.flatnonzero(mask_row)
    # A clean silhouette row is one contiguous run; a noisy one (a gap from an
    # arm swinging in front of the torso) can have more than one - use the
    # full span end-to-end rather than the single longest run, since the body
    # is still that wide even with a notch cut out of the middle.
    return int(idx[-1] - idx[0] + 1)


def quality_of(box_h, levels_found):
    """0..1 confidence for a just-extracted vector - low box height or few
    usable levels both lower it; never a hard 0/1 cliff."""
    if levels_found < MIN_LEVELS:
        return 0.0
    size_q = min(1.0, max(0.0, (box_h - MIN_BOX_HEIGHT_PX) / (3.0 * MIN_BOX_HEIGHT_PX)))
    levels_q = levels_found / float(len(ROWS))
    return round(0.5 * size_q + 0.5 * levels_q, 3)


def extract_shape_vector(person):
    """(vector, quality) from one YOLO person detection with a mask, or (None, 0.0).

    `person` is a detection dict as person_detection.py returns it: needs
    'x1','y1','x2','y2' and, for any signal at all, 'mask' (uint8 0/255,
    box-sized - see person_detection.py's _box_mask()).
    """
    try:
        mask = person.get("mask")
        if mask is None:
            return None, 0.0
        x1, y1, x2, y2 = (float(person[k]) for k in ("x1", "y1", "x2", "y2"))
        box_w, box_h = x2 - x1, y2 - y1
        if box_w < 4 or box_h < MIN_BOX_HEIGHT_PX * 0.5:
            return None, 0.0
        mh, mw = mask.shape[:2]
        if mh < 4 or mw < 4:
            return None, 0.0
        widths = {}
        for name, frac in ROWS.items():
            row_idx = min(mh - 1, max(0, int(round(frac * mh))))
            w_px = _row_width(mask[row_idx] >= 128)
            if w_px >= MIN_ROW_WIDTH_PX:
                widths[name] = w_px
        levels_found = len(widths)
        quality = quality_of(box_h, levels_found)
        if quality <= 0.0 or "hip" not in widths:
            return None, 0.0
        hip = float(widths["hip"])
        vector = np.array([
            widths.get("shoulder", hip) / hip,
            widths.get("chest", hip) / hip,
            widths.get("waist", hip) / hip,
            float(mh) / hip,
        ], dtype=np.float32)
        return vector, quality
    except Exception as exc:  # a body-shape signal is a bonus, never worth the track
        print(f"[BodyShape] Extraction failed this frame ({exc}); no shape signal for it.")
        return None, 0.0


def cosine(a, b):
    """Cosine similarity between two shape vectors, 0.0 for anything missing/mismatched."""
    if a is None or b is None:
        return 0.0
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# Body proportions differ only a little between people, so cosine() of two
# ratio vectors is ~0.97-1.0 for almost ANY two people - useless for telling
# them apart, and it inflated fused scores. similarity() instead measures the
# average RELATIVE difference per ratio: 0 % -> 1.0, SIMILARITY_TOLERANCE or
# more -> 0.0. Use this for identity decisions.
SIMILARITY_TOLERANCE = 0.20


def similarity(a, b, tolerance=SIMILARITY_TOLERANCE):
    """0..1: how alike two shape vectors are (1.0 = identical proportions)."""
    if a is None or b is None:
        return 0.0
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    # Compare only the WIDTH ratios (shoulder/chest/waist vs hip). The last value,
    # height/hip, mostly measures how much of the body is in view (a half-visible
    # or cut-off person looks "short"), not who the person is.
    if a.size == len(VECTOR_KEYS):
        a, b = a[:3], b[:3]
    scale = np.maximum((np.abs(a) + np.abs(b)) / 2.0, 1e-6)
    rel = float(np.mean(np.abs(a - b) / scale))
    return max(0.0, 1.0 - rel / float(tolerance))


def blend_vectors(old, new, alpha=0.2):
    """Running average of a track's/person's shape vector, same convention as
    cross_cam_reid.blend_embeddings() - one odd frame (bad pose, loose coat)
    can't flip the stored profile on its own."""
    if new is None:
        return old
    new = np.asarray(new, dtype=np.float32)
    if old is None:
        return new
    old = np.asarray(old, dtype=np.float32)
    if old.shape != new.shape:
        return new
    return (1.0 - alpha) * old + alpha * new
