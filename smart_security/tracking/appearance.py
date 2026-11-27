"""Per-track clothing appearance gallery (OSNet 512-D, L2-normalised).

A track keeps several GOOD samples instead of one running average, so one bad crop (two
people in the box during a crossing) cannot pull the template towards the other person.
A sample is only added when the caller says the crop is clean and the match was confident,
and only when it looks more like this track than like any other live track (contamination
check). Matching uses the best of the stored samples (a front and a back view both count).
"""
import numpy as np


def unit(v):
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else None


class Gallery:
    __slots__ = ("samples", "times", "max_size", "min_gap")

    def __init__(self, max_size=10, min_gap=0.4):
        self.samples, self.times = [], []
        self.max_size, self.min_gap = max_size, min_gap

    def __len__(self):
        return len(self.samples)

    def similarity(self, e):
        """Best cosine similarity to a stored sample (None when there is nothing to compare)."""
        if e is None or not self.samples:
            return None
        return float(np.max(np.stack(self.samples) @ e))

    def mean(self):
        return unit(np.mean(np.stack(self.samples), axis=0)) if self.samples else None

    def add(self, e, t, others=(), min_self=0.45, margin=0.05, empty_block=0.85):
        """Add sample e at time t when it is consistent with this track. others = galleries of
        the other live tracks (contamination check). Returns True when stored."""
        e = unit(e)
        if e is None:
            return False
        if self.times and t - self.times[-1] < self.min_gap:
            return False
        own = self.similarity(e)
        if own is not None and own < min_self:
            return False   # far from everything this track has looked like: likely someone else
        for g in others:
            s = g.similarity(e)
            if s is None:
                continue
            if own is None:
                # First sample (the caller already excludes crops overlapping someone): refuse only a
                # crop that is practically another tracked person - look-alike outfits must still
                # get their own sample, or the two can never be told apart when they cross.
                if s >= empty_block:
                    return False
            elif s >= own - margin and s >= min_self:
                return False   # looks as much like another tracked person: not safe to learn
        if len(self.samples) >= self.max_size:
            # Keep the first two (the clean, early views) and drop the oldest of the rest.
            del self.samples[2]; del self.times[2]
        self.samples.append(e); self.times.append(t)
        return True
