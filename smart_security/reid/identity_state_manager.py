"""Smart Security - the AUTHORIZED / CANDIDATE / UNKNOWN identity-state rule
for the Hybrid Re-ID design.

Today's tracker (app.py) only ever shows two outcomes for a body: a
registered person's real name/status (Authorized or Blocked - set ONLY from
a face match, or carried forward from one via the existing appearance-
bridging logic), or "Unknown". CANDIDATE is the new state in between: "the
fused appearance/body-shape/pose score suggests this might be a specific
registered person, but no face has confirmed it yet". A CANDIDATE is shown
as its own, distinct thing - never silently merged into Authorized.

The one rule this whole module exists to enforce, taken directly from the
spec: a track can be CANDIDATE purely from fused evidence, but it can NEVER
become AUTHORIZED or BLOCKED from that evidence alone - only an actual face
match does that. However high the fused score climbs, however many branches
agree, that ceiling never lifts here.
"""
from __future__ import annotations

STATE_AUTHORIZED = "Authorized"
STATE_BLOCKED = "Blocked"
STATE_CANDIDATE = "Candidate"
STATE_UNKNOWN = "Unknown"

REGISTERED_STATES = (STATE_AUTHORIZED, STATE_BLOCKED)  # only ever reached via a face match
DEFAULT_CANDIDATE_THRESHOLD = 0.45  # deliberately below the Authorized body-reid threshold (0.65 default)


def can_promote_to_authorized(has_face_match):
    """The one rule, as a single, obviously-named, easily-tested function - call
    this instead of re-deriving it inline wherever a state transition happens.
    Fused appearance/shape/pose evidence, however strong, is never enough on
    its own; only a genuine face match (has_face_match=True) can promote."""
    return bool(has_face_match)


def transition(current_state, has_face_match, face_status=None, fused_score=None,
               candidate_threshold=DEFAULT_CANDIDATE_THRESHOLD):
    """The next identity state, given this cycle's evidence.

      - A face match this cycle always wins outright and sets the state to
        whatever that match's own status is (Authorized or Blocked) - face
        is authoritative, the same rule the existing appearance pipeline
        already follows.
      - Without a face match this cycle, a track that is ALREADY Authorized/
        Blocked (from an earlier face match this visit) stays there - fused
        evidence alone can only ever raise a track to CANDIDATE, never strip
        or grant Authorized/Blocked; how long a registered person can keep
        being shown with no face at all is the EXISTING position-only-bridge/
        retry-window logic in app.py, not this module's concern.
      - Without a face match and not already registered, the state is
        CANDIDATE when the fused score clears candidate_threshold, else
        UNKNOWN - and can move freely between those two as the fused score
        moves, since neither one is a biometric decision.
    """
    if has_face_match and face_status:
        return face_status
    if current_state in REGISTERED_STATES:
        return current_state
    if fused_score is not None and fused_score >= candidate_threshold:
        return STATE_CANDIDATE
    return STATE_UNKNOWN


def is_registered(state):
    """True for the two states a face match actually grants (Authorized,
    Blocked) - CANDIDATE and UNKNOWN are both "not yet a confirmed identity"."""
    return state in REGISTERED_STATES
