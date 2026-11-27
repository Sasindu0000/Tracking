"""Smart Security - quality-aware fusion of several Re-ID signals (OSNet
appearance, body-shape, pose, ...) into one score, for the Hybrid Re-ID
fusion step (see the integration plan's "Fusion, identity states & Global
Person ID Manager" section).

Core rule, taken straight from the spec and repeated here because it is the
one thing the whole fusion design depends on: a branch that is UNAVAILABLE
or LOW-QUALITY this cycle must never be treated as a 0 that silently drags
the fused score down. Instead its configured weight is redistributed,
proportionally, across whichever branches did produce something usable this
cycle. A branch that is simply missing (weight 0, e.g. the setting turns it
off) never takes part at all - that is a configuration choice, not a quality
problem, and is handled the same way.

This module has no model-specific knowledge (no OSNet, no masks) and no DB
access, so it can be reused unchanged by every present and future branch and
is easy to unit test on its own.
"""
from __future__ import annotations

MIN_QUALITY = 0.05  # a branch producing an almost-zero-quality score is treated as absent


def fuse(scores, weights, min_quality=MIN_QUALITY):
    """Combine several branch scores into one 0..1 fused score.

    `scores`: {branch_name: (score, quality)} for branches that ran this cycle
        (score 0..1, quality 0..1 - the branch's own confidence in that score,
        e.g. feature_quality's caller passes box-size/level-count quality for
        body-shape, or None if the branch quality is not meaningful here).
    `weights`: {branch_name: configured_weight} (e.g. w_a=0.40, w_b=0.35, w_p=0.25),
        read from settings - branches with weight <= 0 are configured OFF and
        never considered, even if a score was somehow supplied for them.

    Returns (fused_score, used_weights) - `used_weights` is the per-branch
    weight actually applied after redistribution, for the debug dashboard
    (see the integration plan's dashboard section) to show alongside the
    individual scores.
    """
    usable = {}
    for name, cfg_weight in weights.items():
        if cfg_weight <= 0:
            continue
        entry = scores.get(name)
        if entry is None:
            continue
        score, quality = entry if isinstance(entry, tuple) else (entry, 1.0)
        if score is None:
            continue
        if quality is not None and quality < min_quality:
            continue
        usable[name] = (max(0.0, min(1.0, float(score))), cfg_weight)
    if not usable:
        return None, {}
    total_weight = sum(w for _, w in usable.values())
    if total_weight <= 0:
        return None, {}
    used_weights = {name: w / total_weight for name, (_, w) in usable.items()}
    fused = sum(score * used_weights[name] for name, (score, _) in usable.items())
    return float(fused), used_weights


def is_incomplete(available_branches, configured_branches):
    """True when at least one configured (weight > 0) branch never produced a
    usable score - the dashboard/profile UI flags this ("profile incomplete")
    rather than silently acting as if that branch agreed with the others."""
    return bool(set(configured_branches) - set(available_branches))
