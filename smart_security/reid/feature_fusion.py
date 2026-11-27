"""Smart Security - combines the three Hybrid Re-ID branches (OSNet
appearance, body-shape, pose) into one S_final score.

S_final = w_a * S_appearance + w_b * S_body_shape + w_p * S_pose

Starting weights are the spec's own, explicitly-experimental placeholders -
tunable from Settings (fusion_weight_appearance/body_shape/pose), same
pattern as the existing "Appearance Influence" (cross_cam_reid_weight)
dropdown. The quality-aware redistribution (a missing/low-quality branch
never scored as 0) is feature_quality.fuse()'s job - this module's only
responsibility is turning raw per-branch similarities into the (score,
quality) pairs that function expects, and knowing the three branches by
name.

IMPORTANT - this module does NOT decide identity. S_final is one more
number alongside the existing face score; combining it WITH the face score
(face stays authoritative, exactly like cross_cam_reid.blend() does for
appearance alone today) and deciding what state that adds up to is
identity_state_manager.py's job, called separately. Nothing in this module
ever promotes a track to Authorized.
"""
from __future__ import annotations

try:
    from smart_security.reid import feature_quality
except Exception:
    feature_quality = None

BRANCHES = ("appearance", "colour", "body_shape", "pose")
# appearance = OSNet clothing/body texture, colour = top/bottom clothing colour,
# body_shape = silhouette width ratios, pose = skeleton proportions.
DEFAULT_WEIGHTS = {"appearance": 0.40, "colour": 0.20, "body_shape": 0.20, "pose": 0.20}
# Same spirit as cross_cam_reid's WEIGHT_CHOICES - a fixed menu of sane values,
# so a stored setting can never be parsed into something nonsensical.
WEIGHT_CHOICES = ("0", "0.10", "0.15", "0.20", "0.25", "0.30", "0.35", "0.40", "0.45", "0.50", "0.60")


def parse_weight(value, default):
    """One branch's weight from a stored setting value, with a safe fallback -
    same convention as cross_cam_reid.parse_weight()."""
    text = str(value if value is not None else "")
    try:
        return float(text) if text in WEIGHT_CHOICES else float(default)
    except (TypeError, ValueError):
        return float(default)


def weights_from_settings(get_setting, defaults=None):
    """Build the {branch: weight} dict from whatever `get_setting(key, default)`
    reads (app.py's effective_setting, or a plain dict.get in tests) - keeps
    this module from needing to know anything about app_settings/sqlite."""
    defaults = defaults or DEFAULT_WEIGHTS
    return {
        "appearance": parse_weight(get_setting("fusion_weight_appearance", str(defaults["appearance"])),
                                    defaults["appearance"]),
        "colour": parse_weight(get_setting("fusion_weight_colour", str(defaults["colour"])),
                                defaults["colour"]),
        "body_shape": parse_weight(get_setting("fusion_weight_body_shape", str(defaults["body_shape"])),
                                    defaults["body_shape"]),
        "pose": parse_weight(get_setting("fusion_weight_pose", str(defaults["pose"])),
                              defaults["pose"]),
    }


def compute_fused_score(appearance=None, body_shape=None, pose=None, weights=None, colour=None):
    """(fused_score, used_weights) from up to three (score, quality) pairs.

    Each of `appearance`/`body_shape`/`pose` is either None (that branch did
    not run or produced nothing usable this cycle - NOT the same as a 0 score)
    or a (score, quality) tuple, score and quality both 0..1. `weights`
    defaults to DEFAULT_WEIGHTS; pass weights_from_settings(...)'s result to
    honour the admin-configured values.

    Returns (None, {}) when nothing usable was supplied at all - callers must
    treat that as "no fusion signal this cycle", never as a confident 0.0.
    """
    if feature_quality is None:
        return None, {}
    weights = weights or DEFAULT_WEIGHTS
    scores = {}
    for name, value in (("appearance", appearance), ("colour", colour), ("body_shape", body_shape), ("pose", pose)):
        if value is not None:
            scores[name] = value
    return feature_quality.fuse(scores, weights)
