"""Frozen link and continuation settings. All distances are in CT cells."""

from dataclasses import replace
from .join import Policy

TRACE = dict(hop=8, ahead=8, rot=2, gain=1.15)
REJECT_ABOVE = {64: 8.5, 128: 7.0}

# Distinct thresholds for proposing connections and for extending a free tip.
COMMON = Policy(
    mode="crosscheck",
    ceiling=3.8,
    margin=0.9,
    support=12.0,
    max_gap=96.0,
    blend=0.75,
    max_peak=18.0,
)
PROFILES = {
    "precise": replace(COMMON, ceiling=2.5, margin=1.1, max_peak=12.0),
    "balanced": COMMON,
    "explore": replace(COMMON, ceiling=5.4, margin=0.5, max_peak=35.0),
    "tangent": replace(COMMON, mode="geometry", ceiling=3.2, blend=0.0, max_peak=1e6),
    "bilateral": replace(COMMON, mode="bilateral", ceiling=5.2, blend=0.6, max_peak=1e6),
}
