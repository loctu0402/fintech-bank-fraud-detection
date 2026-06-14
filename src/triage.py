"""Score-tier mapping (clear / low / medium / high) plus the business action
each tier triggers.

Shared between the training notebook (M4), `predict.py`, and `api.py` so a
single change here propagates to every entry point.

The cuts here are starting values. Production tunes them against the real
cost matrix (C(FN) vs C(FP)) and the ops capacity ceiling.
"""

DEFAULT_THRESHOLD = 0.5

TIER_BOUNDS = [(0.30, "clear"), (0.50, "low"), (0.70, "medium")]
TIER_HIGH = "high"

TIER_ACTION = {
    "clear":  "auto-approve",
    "low":    "log",
    "medium": "step-up auth",
    "high":   "block + investigate",
}


def to_tier(p):
    """Return the tier name for a probability."""
    for upper, name in TIER_BOUNDS:
        if p < upper:
            return name
    return TIER_HIGH


def to_tier_action(p):
    """Return `(tier, action)` for a probability."""
    t = to_tier(p)
    return t, TIER_ACTION[t]
