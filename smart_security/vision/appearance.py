"""Smart Security - local appearance analysis (Phase 1, no API).

For one detected face this module estimates:
  * age / gender          -> from InsightFace 'genderage' (face_detection.py)
  * top clothes colour    -> chest / shirt area below the face
  * bottom clothes colour -> trouser / skirt area, only when it is inside the frame

Colour accuracy steps (v2):
  1. Only person pixels are used. The camera worker keeps a background model
     (MOG2) of the fixed CCTV view; pixels that match the empty scene (wall,
     floor, door) are removed from the clothes area.
  2. Skin pixels (neck, arms, hands) are removed with a YCrCb skin test.
  3. Grey-world white balance removes the camera's yellow / blue colour cast.
  4. The colour is named in CIE Lab space against a palette of reference
     colours (perceptual distance), not with fixed HSV hue cut-offs.
  5. The final colour is a vote over many frames of the same person
     (done in app.py with vote_colors()), so one bad frame does not decide it.

Everything here is pure (no database access) so it is easy to test.
"""
from __future__ import annotations

import math
import os

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is a hard requirement of the project
    cv2 = None

# Body layout below the chin, in face heights (fh). An adult body is about 7-7.5
# face heights tall: shirt from the chin to ~2.2 fh (stops above the belt), trousers from ~3.1 fh to ~5.3 fh.
UPPER_ROWS = (0.35, 2.2)
LOWER_ROWS = (3.1, 5.3)
MIN_UPPER_ROWS = 0.45   # need at least ~half a face height of shirt visible
MIN_LOWER_ROWS = 0.80   # need at least ~one face height of trousers visible
UPPER_HALF_WIDTH = 0.95  # face-only mode: region width around the face centre (in face widths)
LOWER_HALF_WIDTH = 0.75
# Full-body person box (not cut by the frame): parts as a share of the box height.
PERSON_UPPER = (0.20, 0.50)
PERSON_LOWER = (0.56, 0.88)
MIN_REGION_PIXELS = 14 * 14      # ignore tiny regions (person far away)
MIN_CLOTH_PIXELS = 40            # after masking, at least this many pixels (at 48x48 sampling)
SAMPLE_SIZE = 48                 # region is resized to 48x48 before analysis
FG_MIN_SHARE = 0.20              # use the background mask only when >=20% of the region is foreground
GREYSCALE_FRAME_SATURATION = 18  # 98th-percentile HSV saturation below this => IR / night mode
SKIN_MAX_SHARE = 0.45            # if more of the region than this looks like skin, it is the clothes colour
DEBUG_DIR = os.environ.get("APPEARANCE_DEBUG_DIR", "")  # set to a folder to save sample crops

# Reference palette (sRGB). Several shades per name make the matching robust to light.
_PALETTE_RGB = {
    "red":        [(200, 30, 35), (230, 60, 60), (170, 20, 30)],
    "maroon":     [(120, 20, 35), (95, 25, 35), (140, 40, 55)],
    "pink":       [(240, 140, 180), (220, 90, 150), (250, 185, 205)],
    "orange":     [(240, 130, 30), (250, 160, 60), (220, 100, 20)],
    "brown":      [(120, 75, 40), (150, 100, 60), (90, 60, 40), (170, 125, 85)],
    "beige":      [(215, 195, 160), (200, 180, 140), (230, 215, 185)],
    "yellow":     [(240, 210, 40), (250, 230, 90), (220, 190, 30)],
    "olive":      [(110, 110, 40), (130, 130, 60), (90, 95, 45)],
    "green":      [(40, 150, 60), (70, 180, 80), (30, 120, 50), (120, 190, 100), (60, 120, 70)],
    "dark green": [(25, 70, 40), (35, 85, 45), (20, 55, 35)],
    "teal":       [(20, 120, 120), (40, 140, 140), (15, 95, 100)],
    "light blue": [(140, 190, 230), (110, 170, 220), (170, 205, 235)],
    "blue":       [(40, 90, 200), (60, 120, 220), (30, 70, 170), (70, 110, 180)],
    "navy":       [(25, 35, 80), (30, 45, 100), (20, 30, 60)],
    "purple":     [(110, 50, 150), (140, 80, 180), (80, 40, 110)],
    # muted / pale purples (a lilac shirt on camera is greyish, not the vivid purple above -
    # without these it was read as navy)
    "light purple": [(150, 130, 190), (170, 150, 205), (125, 110, 160), (105, 95, 135), (190, 170, 215)],
}


def _rgb_to_lab(rgb):
    """sRGB (0-255) -> CIE Lab (L 0-100, a/b about -128..127)."""
    pixel = np.float32([[[c / 255.0 for c in rgb]]])
    lab = cv2.cvtColor(pixel, cv2.COLOR_RGB2LAB)[0][0]
    return float(lab[0]), float(lab[1]), float(lab[2])


_PALETTE_LAB = None


def _palette():
    global _PALETTE_LAB
    if _PALETTE_LAB is None:
        _PALETTE_LAB = [(name, _rgb_to_lab(rgb)) for name, shades in _PALETTE_RGB.items() for rgb in shades]
    return _PALETTE_LAB


def age_range(age):
    """28 -> '24-32'. InsightFace age error is roughly +/- 4-8 years."""
    try:
        age = int(round(float(age)))
    except (TypeError, ValueError):
        return ""
    if age <= 0:
        return ""
    return f"{max(1, age - 3)}-{age + 3}"


def gender_label(value):
    """InsightFace returns sex 'M'/'F' (or gender 1/0)."""
    text = str(value if value is not None else "").strip().upper()
    if text in ("M", "1", "MALE"):
        return "Male"
    if text in ("F", "0", "FEMALE"):
        return "Female"
    return ""


def lab_color_name(L, a, b):
    """Name a colour given CIE Lab values (perceptual)."""
    chroma = math.hypot(a, b)
    # Achromatic: black / grey / white. Dark colours need less chroma to look coloured,
    # so a dark navy is still "navy" and not "black".
    if chroma < 10 or (L < 18 and chroma < 14) or (L > 80 and chroma < 15):
        if L < 22:
            return "black"
        if L < 45:
            return "dark grey"
        if L < 68:
            return "grey"
        if L < 84:
            return "light grey"
        return "white"
    best, best_d = "unknown", None
    for name, (pl, pa, pb) in _palette():
        # Lightness counts half: shadows change L much more than the hue.
        d = math.sqrt(0.5 * (L - pl) ** 2 + (a - pa) ** 2 + (b - pb) ** 2)
        if best_d is None or d < best_d:
            best, best_d = name, d
    return best


def color_name(bgr):
    """Name one BGR colour (kept for compatibility / tests)."""
    b, g, r = (int(v) for v in bgr)
    return lab_color_name(*_rgb_to_lab((r, g, b)))


def white_balance_gains(frame_bgr):
    """Partial grey-world gains (B, G, R) against the camera colour cast.

    Full grey-world over-corrects scenes that really are one colour (a beige wall
    makes white shirts look blue), so only half of the correction is applied and
    it is limited to about +/-18%.
    """
    small = cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
    means = small.mean(axis=0) + 1e-3
    full = float(means.mean()) / means
    return np.clip(1.0 + 0.5 * (full - 1.0), 0.85, 1.18).astype(np.float32)


def is_greyscale_frame(frame_bgr):
    """True for IR / night-mode frames, where clothes colour cannot be trusted."""
    # IR frames have almost no saturation anywhere. A normal colour frame of a grey
    # room still has some saturated pixels (skin, signs, clothes), so use a high
    # percentile instead of the mean.
    small = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA)
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1]
    return float(np.percentile(sat, 98)) < GREYSCALE_FRAME_SATURATION


def body_regions(frame_shape, face=None, person=None):
    """Decide which clothes parts are visible, from how much of the body is in view.

    Returns {'upper': (x1, y1, x2, y2) or None, 'lower': ... or None,
             'visible': 'head' | 'upper' | 'full' | ''}.

    * Face known: rows below the chin are measured in face heights. A person
      sitting close to the camera (only head + shoulders in view) gets no top
      colour until enough shirt is visible; trousers only when the legs are in view.
    * Person box without a face (back turned): a full, uncut box uses body
      proportions; a box cut by the frame estimates the head size from the box width.
    """
    fh_frame, fw_frame = frame_shape[:2]
    result = {"upper": None, "lower": None, "visible": ""}
    if person is not None:
        px1, py1, px2, py2 = (float(person[k]) for k in ("x1", "y1", "x2", "y2"))
        bw, bh = max(1.0, px2 - px1), max(1.0, py2 - py1)
        cut_bottom = py2 >= fh_frame - 2
        if face is None and not cut_bottom and bh >= 2.2 * bw:
            # Whole standing body in view: use body proportions of the box.
            result["upper"] = (px1, py1 + PERSON_UPPER[0] * bh, px2, py1 + PERSON_UPPER[1] * bh)
            result["lower"] = (px1, py1 + PERSON_LOWER[0] * bh, px2, py1 + PERSON_LOWER[1] * bh)
            result["visible"] = "full"
            return _clip_regions(result, frame_shape)
    if face is not None:
        fx1, fy1, fx2, fy2 = (float(face[k]) for k in ("x1", "y1", "x2", "y2"))
        fw, fh = max(1.0, fx2 - fx1), max(1.0, fy2 - fy1)
        chin, cx = fy2, (fx1 + fx2) / 2.0
    elif person is not None:
        head = bw / 2.4  # shoulders are about 2.4 head widths
        fw, fh = head * 0.8, head * 0.85
        chin, cx = py1 + head * 1.05, (px1 + px2) / 2.0
    else:
        return result
    bottom = float(fh_frame)
    if person is not None:
        bottom = min(bottom, py2)
        left, right = px1, px2
    for part, (top_rows, end_rows), min_rows, half in (
            ("upper", UPPER_ROWS, MIN_UPPER_ROWS, UPPER_HALF_WIDTH),
            ("lower", LOWER_ROWS, MIN_LOWER_ROWS, LOWER_HALF_WIDTH)):
        y1, y2 = chin + top_rows * fh, min(bottom, chin + end_rows * fh)
        if (y2 - y1) < min_rows * fh:
            continue
        if person is not None:
            x1, x2 = left, right
        else:
            x1, x2 = cx - half * fw, cx + half * fw
        result[part] = (x1, y1, x2, y2)
    result["visible"] = "full" if result["lower"] else ("upper" if result["upper"] else "head")
    return _clip_regions(result, frame_shape)


def _clip_regions(result, frame_shape):
    h, w = frame_shape[:2]
    for part in ("upper", "lower"):
        box = result.get(part)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))
        result[part] = (x1, y1, x2, y2) if (x2 - x1) * (y2 - y1) >= MIN_REGION_PIXELS else None
    if result["visible"] == "full" and result["lower"] is None:
        result["visible"] = "upper" if result["upper"] else "head"
    return result


def _skin_mask(crop_bgr):
    """True where a pixel looks like skin (YCrCb rule, works for most skin tones)."""
    ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    return (cr >= 136) & (cr <= 173) & (cb >= 77) & (cb <= 127) & (y >= 40)


def _cloth_pixels(frame_bgr, box, fg_mask, gains):
    """Return (Nx3 white-balanced BGR pixels of clothing, used_foreground_mask)."""
    x1, y1, x2, y2 = box
    crop = cv2.resize(frame_bgr[y1:y2, x1:x2], (SAMPLE_SIZE, SAMPLE_SIZE), interpolation=cv2.INTER_AREA)
    if gains is not None:
        crop = np.clip(crop.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    skin = _skin_mask(crop)
    # Maroon / brown / orange clothes can pass the skin test. When most of the area
    # looks like "skin" it is almost always the clothing, so keep those pixels.
    keep = ~skin if skin.mean() <= SKIN_MAX_SHARE else np.ones_like(skin)
    used_fg = False
    if fg_mask is not None:
        mh, mw = fg_mask.shape[:2]
        fh, fw = frame_bgr.shape[:2]
        sx, sy = mw / float(fw), mh / float(fh)
        mx1, my1 = int(x1 * sx), int(y1 * sy)
        mx2, my2 = max(mx1 + 1, int(round(x2 * sx))), max(my1 + 1, int(round(y2 * sy)))
        region = fg_mask[my1:my2, mx1:mx2]
        if region.size:
            region = cv2.resize(region, (SAMPLE_SIZE, SAMPLE_SIZE), interpolation=cv2.INTER_NEAREST) >= 200
            if region.mean() >= FG_MIN_SHARE and (keep & region).sum() >= MIN_CLOTH_PIXELS:
                keep &= region
                used_fg = True
    if not used_fg:
        # No usable background mask: weight the centre of the region (shirt front).
        yy, xx = np.mgrid[0:SAMPLE_SIZE, 0:SAMPLE_SIZE]
        centre = (np.abs(xx - SAMPLE_SIZE / 2) < SAMPLE_SIZE * 0.36)
        keep &= centre
    if keep.sum() < MIN_CLOTH_PIXELS:
        return None, used_fg, crop, keep
    return crop[keep], used_fg, crop, keep


SHADOW_MIN_SHARE = 0.12   # a cluster smaller than this never decides the colour on its own


def dominant_color(pixels_bgr, clusters=4):
    """(name, hex, share, lab) of the main clothing colour.

    The pixels are split into colour clusters and EACH cluster is named; clusters
    with the same name are then added together. One shirt is usually split by the
    light into a lit part and a shadowed part - picking only the single biggest
    cluster used to let a fold, a shadow or a bag win over the shirt itself.
    Very dark clusters (deep shadow, L < 15) only count when nothing else is big
    enough, because almost every garment has some of them."""
    data = pixels_bgr.reshape(-1, 3).astype(np.float32) / 255.0
    lab = cv2.cvtColor(data.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    k = max(1, min(clusters, len(lab)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.5)
    cv2.setRNGSeed(7)  # deterministic for the same pixels
    _, labels, _centers = cv2.kmeans(lab.astype(np.float32), k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    counts = np.bincount(labels, minlength=k)
    total = float(len(lab))
    clusters_info = []
    for c in range(k):
        if counts[c] == 0:
            continue
        # Median of a cluster is more robust than its mean (shadows / highlights).
        L, a, b = (float(v) for v in np.median(lab[labels == c], axis=0))
        clusters_info.append({"c": c, "name": lab_color_name(L, a, b), "share": counts[c] / total,
                              "lab": (L, a, b), "deep_shadow": L < 15})
    by_name = {}
    for ci in clusters_info:
        by_name.setdefault(ci["name"], []).append(ci)
    def score(name):
        items = by_name[name]
        share = sum(i["share"] for i in items)
        if all(i["deep_shadow"] for i in items):
            share *= 0.5   # deep shadow inside the garment, not its colour
        return share
    name = max(by_name, key=score)
    main = max(by_name[name], key=lambda i: i["share"])
    if score(name) < SHADOW_MIN_SHARE:
        main = max(clusters_info, key=lambda i: i["share"])
        name = main["name"]
    share = sum(i["share"] for i in by_name[name])
    sel = np.isin(labels, [i["c"] for i in by_name[name]])
    bgr = np.median(pixels_bgr.reshape(-1, 3)[sel], axis=0)
    hex_value = "#{:02x}{:02x}{:02x}".format(int(bgr[2]), int(bgr[1]), int(bgr[0]))
    return name, hex_value, float(share), main["lab"]


def sample_clothes(frame_bgr, face, fg_mask=None, gains=None, night=None):
    """Colour sample for one frame: {'upper': {...}|None, 'lower': {...}|None, 'night': bool}.

    Each part is {'name', 'hex', 'weight', 'fg'}; weight = pixels used (for voting).
    face coordinates must be in frame_bgr coordinates. fg_mask may be any size
    (it is scaled to the frame), 255 = moving person, 0 = background.
    """
    out = {"upper": None, "lower": None, "night": False, "upper_visible": 0, "lower_visible": 0}
    if frame_bgr is None or cv2 is None:
        return out
    try:
        night = is_greyscale_frame(frame_bgr) if night is None else night
        out["night"] = bool(night)
        if gains is None and not night:
            gains = white_balance_gains(frame_bgr)
        regions = body_regions(frame_bgr.shape, face=face)
        out["body_visible"] = regions["visible"]
        for part in ("upper", "lower"):
            if regions[part] is None:
                continue
            x1, y1, x2, y2 = regions[part]
            out[part + "_visible"] = 1
            if night:
                continue
            pixels, used_fg, crop, keep = _cloth_pixels(frame_bgr, (x1, y1, x2, y2), fg_mask, gains)
            if pixels is None:
                continue
            name, hex_value, share, _lab = dominant_color(pixels)
            out[part] = {"name": name, "hex": hex_value, "weight": int(len(pixels) * share), "fg": used_fg}
            if DEBUG_DIR:
                _save_debug(part, crop, keep, name)
    except Exception as exc:  # never let appearance analysis break event logging
        print(f"[Appearance] Colour sample failed: {exc}")
    return out


def sample_clothes_person(frame_bgr, person, face=None, gains=None, night=None):
    """Colour sample from a YOLO person box + segmentation mask (most accurate).

    Which parts are read depends on how much of the body is visible
    (body_regions): head only -> nothing, head + chest -> top only,
    legs in view -> top and bottom. Only pixels inside the person mask are used,
    so the wall / floor / door is never part of the colour.
    Same return format as sample_clothes(); 'fg' is True when a mask was used.
    """
    out = {"upper": None, "lower": None, "night": False, "upper_visible": 0, "lower_visible": 0, "body_visible": ""}
    if frame_bgr is None or cv2 is None:
        return out
    try:
        px1, py1, px2, py2 = (int(person[k]) for k in ("x1", "y1", "x2", "y2"))
        night = is_greyscale_frame(frame_bgr) if night is None else night
        out["night"] = bool(night)
        if gains is None and not night:
            gains = white_balance_gains(frame_bgr)
        mask = person.get("mask")
        if mask is not None and mask.shape[:2] == (py2 - py1, px2 - px1):
            # Shrink the mask edge: mask borders usually contain some background.
            mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        else:
            mask = None
        regions = body_regions(frame_bgr.shape, face=face, person=person)
        out["body_visible"] = regions["visible"]
        for part in ("upper", "lower"):
            if regions[part] is None:
                continue
            x1, y1, x2, y2 = regions[part]
            # Stay inside the person box (the mask only covers the box).
            x1, y1, x2, y2 = max(x1, px1), max(y1, py1), min(x2, px2), min(y2, py2)
            if (x2 - x1) * (y2 - y1) < MIN_REGION_PIXELS:
                continue
            out[part + "_visible"] = 1
            if night:
                continue
            crop = cv2.resize(frame_bgr[y1:y2, x1:x2], (SAMPLE_SIZE, SAMPLE_SIZE), interpolation=cv2.INTER_AREA)
            if gains is not None:
                crop = np.clip(crop.astype(np.float32) * gains, 0, 255).astype(np.uint8)
            if mask is not None:
                body = cv2.resize(mask[y1 - py1:y2 - py1, x1 - px1:x2 - px1], (SAMPLE_SIZE, SAMPLE_SIZE),
                                  interpolation=cv2.INTER_NEAREST) >= 128
            else:  # box-only model: keep the centre 60% of the box width
                yy, xx = np.mgrid[0:SAMPLE_SIZE, 0:SAMPLE_SIZE]
                body = np.abs(xx - SAMPLE_SIZE / 2) < SAMPLE_SIZE * 0.30
            skin = _skin_mask(crop) & body
            keep = body & ~skin if skin.sum() <= SKIN_MAX_SHARE * max(1, body.sum()) else body
            if keep.sum() < MIN_CLOTH_PIXELS:
                continue
            name, hex_value, share, _lab = dominant_color(crop[keep])
            out[part] = {"name": name, "hex": hex_value, "weight": int(keep.sum() * share), "fg": mask is not None}
            if DEBUG_DIR:
                _save_debug(part, crop, keep, name)
    except Exception as exc:
        print(f"[Appearance] Person colour sample failed: {exc}")
    return out


def vote_colors(samples, part):
    """Weighted vote over many frame samples -> (name, hex). Samples using the
    background mask count double because they contain far less background."""
    scores, hexes = {}, {}
    for s in samples:
        item = (s or {}).get(part)
        if not item:
            continue
        w = item["weight"] * (2.0 if item.get("fg") else 1.0)
        scores[item["name"]] = scores.get(item["name"], 0.0) + w
        hexes.setdefault(item["name"], []).append(item["hex"])
    if not scores:
        return "", ""
    name = max(scores, key=scores.get)
    options = sorted(hexes[name])
    return name, options[len(options) // 2]


def analyze_appearance(frame_bgr, face, fg_mask=None):
    """Appearance for one event, matching the person_appearance columns.

    Uses face['color_sample'] when the camera worker already sampled this frame
    (with the background mask); otherwise samples frame_bgr directly.
    Colour is '' when the region is not visible and 'unknown' in IR / night mode.
    """
    result = {
        "age": None, "age_range": "", "gender": "",
        "upper_color": "", "upper_hex": "", "lower_color": "", "lower_hex": "",
        "upper_visible": 0, "lower_visible": 0,
    }
    age = face.get("age")
    if age is not None:
        try:
            result["age"] = int(round(float(age)))
            result["age_range"] = age_range(age)
        except (TypeError, ValueError):
            pass
    result["gender"] = gender_label(face.get("gender"))
    sample = face.get("color_sample") or sample_clothes(frame_bgr, face, fg_mask)
    for part in ("upper", "lower"):
        result[part + "_visible"] = int(sample.get(part + "_visible", 0))
        if sample.get(part):
            result[part + "_color"] = sample[part]["name"]
            result[part + "_hex"] = sample[part]["hex"]
        elif sample.get("night") and result[part + "_visible"]:
            result[part + "_color"] = "unknown"
    return result


def describe(app):
    """Short readable sentence, e.g. 'Male, about 24-32, red top, blue bottom'."""
    parts = []
    if app.get("gender"):
        parts.append(app["gender"])
    if app.get("age_range"):
        parts.append("about " + app["age_range"])
    if app.get("upper_color"):
        parts.append(app["upper_color"] + " top")
    if app.get("lower_color"):
        parts.append(app["lower_color"] + " bottom")
    return ", ".join(parts)


_debug_count = 0


def _save_debug(part, crop, keep, name):
    """Save the sampled area (left) and the pixels actually used (right) for tuning."""
    global _debug_count
    try:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        used = crop.copy()
        used[~keep] = (255, 0, 255)  # magenta = ignored (background / skin / edges)
        both = np.hstack([crop, used])
        both = cv2.resize(both, (both.shape[1] * 3, both.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
        _debug_count = (_debug_count + 1) % 500  # keep at most 500 files
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{_debug_count:03d}_{part}_{name.replace(' ', '_')}.jpg"), both)
    except Exception:
        pass
