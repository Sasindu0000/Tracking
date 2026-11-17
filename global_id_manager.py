"""Smart Security - the Global Person ID Manager for the Hybrid Re-ID design.

This project already has a "global ID" in effect: a registered person's
person_id, a face-based U-code, or a faceless B-code - whichever one
identity a track currently carries, already shared across every camera
worker thread (see assign_body_code(), record_global_sighting()). What does
NOT exist yet is anything that watches that global ID move from one camera
to another and records the A -> B handoff, or sanity-checks whether that
handoff is even plausible - that is this module's one job.

This is also the ONLY place allowed to compare a sighting on one camera to a
sighting on another. Nowhere else should ever compare two cameras' local
track IDs directly against each other - they go through a global ID, and a
transition between cameras goes through this module.

Pure-ish: the only state is a small in-memory "where did we last see this
global ID" table (same pattern as the existing BODY_TRACK_GALLERY/
_unknown_gallery module-level galleries elsewhere in the project) - no DB
access here. app.py persists a detected transition to the camera_transitions
table; this module only ever decides IF a transition happened and whether it
looks plausible.
"""
from __future__ import annotations

import time

# Two sightings of the same global ID on two DIFFERENT cameras less than this
# many seconds apart are almost certainly the SAME physical instant (a mirror
# of POSITION_BRIDGE_SANITY_SIM's spirit: something this project already
# treats as a "too good to be true, probably a mismatch" sign) rather than a
# real walk between two cameras - no camera topology/distance data exists yet
# to judge a real transit time, so this is a simple, conservative floor.
MIN_PLAUSIBLE_TRANSIT_SECONDS = 1.0
# A gap longer than this between sightings is treated as a fresh arrival, not
# a continuation of the same visit - e.g. someone leaves and comes back hours
# later; same spirit as BODY_TRACK_MAX_AGE_SECONDS elsewhere in the project.
MAX_SIGHTING_GAP_SECONDS = 3600.0

_last_seen = {}   # {global_id: (camera_id, monotonic_time)}


def reset_state():
    """Clear all in-memory state - for tests, and for a clean app restart."""
    global _last_seen
    _last_seen = {}


def note_sighting(global_id, camera_id, now=None):
    """Record one sighting of `global_id` on `camera_id`, and return a
    transition dict when this sighting is on a DIFFERENT camera than the
    last one seen for this same global_id - otherwise None (same camera, or
    the very first sighting of this global_id - a transition needs two
    different cameras to compare).

    Returned dict: {"from_camera_id", "to_camera_id", "transit_seconds",
    "plausible"} - `plausible` is is_plausible_transition()'s verdict,
    already computed, so a caller never has to remember to check it
    separately before deciding whether to log/trust it.
    """
    if not global_id or camera_id is None:
        return None
    now = time.monotonic() if now is None else now
    key = str(global_id)
    previous = _last_seen.get(key)
    _last_seen[key] = (camera_id, now)
    if previous is None:
        return None
    prev_camera_id, prev_time = previous
    if prev_camera_id == camera_id:
        return None  # same camera - a continuity sighting, not a transition
    transit_seconds = now - prev_time
    if transit_seconds > MAX_SIGHTING_GAP_SECONDS:
        return None  # too long a gap to call this one continuous visit's transition
    return {
        "from_camera_id": prev_camera_id,
        "to_camera_id": camera_id,
        "transit_seconds": max(0.0, transit_seconds),
        "plausible": is_plausible_transition(transit_seconds),
    }


def is_plausible_transition(transit_seconds):
    """A cheap, conservative sanity check - not a claim about real walking
    time (no camera topology exists to judge that), only a floor below which
    two sightings this close together on different cameras are more likely a
    mismatch (e.g. two different faceless B-codes that happened to look
    similar enough to be merged) than a real walk between two places."""
    return transit_seconds >= MIN_PLAUSIBLE_TRANSIT_SECONDS


def known_global_ids():
    """The global IDs this manager currently has a last-seen camera for -
    mainly for tests/diagnostics."""
    return list(_last_seen.keys())
