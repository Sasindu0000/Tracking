"""Occlusion-aware, appearance-assisted person tracking (engine "kalman2").

tracker.py     BodyTrackerV2 / TrackerV2Config - drop-in for body_tracker.BodyTracker
appearance.py  per-track gallery of clean OSNet samples
metrics.py     MOT metrics (IDSW, IDF1, MOTA, fragmentation, recall)
scenarios.py   synthetic crossing scenarios with ground truth (tools/mot_eval.py, tests)
"""
from .tracker import BodyTrackerV2, TrackerV2Config  # noqa: F401
