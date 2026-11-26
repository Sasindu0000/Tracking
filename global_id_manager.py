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


# ---------------------------------------------------------------------------
# Time-aware hand-off between cameras (used to judge a FACELESS body)
#
# note_sighting() above only logs a camera A -> B move after it happened. The part
# below answers the question a faceless body on camera B needs: "was this registered
# person just seen on ANOTHER camera, and does the time since then fit a real walk?"
#   hand_off       seen on another camera min_transit..max_transit seconds ago - expected here
#   elsewhere_now  seen on another camera LESS than min_transit seconds ago (and not on this
#                  one): they cannot be here too, so this body is more likely someone else
#   here           seen on this very camera within max_transit seconds
#   unseen         not seen anywhere within max_transit seconds
# Only people whose NAME is carried by a face (face-proven or held from a face) are noted -
# a clothes-only Candidate is never noted, or a wrong match would vouch for itself.
# ---------------------------------------------------------------------------
import threading

_presence = {}                 # {global_id: {camera_id: monotonic time last present}}
_presence_lock = threading.Lock()
PRESENCE_KEEP_SECONDS = 3600.0


def note_presence(global_id, camera_id, now=None):
    """This person is visible on this camera right now (face-proven or face-named)."""
    if not global_id or camera_id is None:
        return
    now = time.monotonic() if now is None else now
    with _presence_lock:
        _presence.setdefault(str(global_id), {})[int(camera_id)] = now
        if len(_presence) > 500:   # tiny housekeeping; a home has a handful of people
            for gid in [g for g, cams in _presence.items() if all(now - t > PRESENCE_KEEP_SECONDS for t in cams.values())]:
                _presence.pop(gid, None)


def handoff_context(global_id, camera_id, now=None, min_transit=3.0, max_transit=180.0):
    """{"state": "hand_off"|"elsewhere_now"|"here"|"unseen", "from_camera_id", "gap"} for this
    person about to be matched on `camera_id`. gap = seconds since they were last present on
    from_camera_id (or on this camera for "here")."""
    now = time.monotonic() if now is None else now
    with _presence_lock:
        seen = dict(_presence.get(str(global_id), {}))
    here_gap = (now - seen[int(camera_id)]) if camera_id is not None and int(camera_id) in seen else None
    others = sorted((now - t, cam) for cam, t in seen.items() if camera_id is None or cam != int(camera_id))
    if others:
        gap, cam = others[0]
        if gap < min_transit and (here_gap is None or here_gap >= min_transit):
            return {"state": "elsewhere_now", "from_camera_id": cam, "gap": gap}
    if here_gap is not None and here_gap <= max_transit:
        return {"state": "here", "from_camera_id": int(camera_id), "gap": here_gap}
    for gap, cam in others:
        if min_transit <= gap <= max_transit:
            return {"state": "hand_off", "from_camera_id": cam, "gap": gap}
    return {"state": "unseen", "from_camera_id": None, "gap": None}
