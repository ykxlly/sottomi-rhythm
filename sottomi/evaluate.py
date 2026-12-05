"""Scoring: event sensitivity, detection delay and false alerts per household-month."""
from __future__ import annotations
import numpy as np


def score(cohort, detector, grace: int = 2, precomputed=None):
    """detector(X) -> list of alert day indices (or pass precomputed alert lists).

    An acute/decline event is detected if any alert falls in [start, end+grace].
    Any other alert is a false alert (this includes alerts during benign events).
    """
    tp = {"acute": 0, "decline": 0}
    n_ev = {"acute": 0, "decline": 0}
    delays = {"acute": [], "decline": []}
    false_alerts, benign_alerts, days = 0, 0, 0
    for i, (X, events) in enumerate(cohort):
        days += len(X)
        al = precomputed[i] if precomputed is not None else detector(X)
        real = [e for e in events if e["type"] in ("acute", "decline")]
        benign = [e for e in events if e["type"] == "benign"]
        used = set()
        for e in real:
            n_ev[e["type"]] += 1
            hits = [a for a in al if e["start"] <= a <= e["end"] + grace]
            if hits:
                tp[e["type"]] += 1
                delays[e["type"]].append(hits[0] - e["start"])
                used.update(hits)
        for a in al:
            if a in used:
                continue
            if any(e["start"] <= a <= e["end"] + grace for e in real):
                continue  # repeat alert inside a real event: not false, not counted
            false_alerts += 1
            if any(e["start"] <= a <= e["end"] + grace for e in benign):
                benign_alerts += 1
    months = days / 30.4
    out = {"households": len(cohort), "household_months": round(months, 1)}
    for t in ("acute", "decline"):
        out[f"{t}_events"] = n_ev[t]
        out[f"{t}_sensitivity"] = round(tp[t] / n_ev[t], 3) if n_ev[t] else None
        out[f"{t}_median_delay_days"] = float(np.median(delays[t])) if delays[t] else None
    out["false_alerts_per_household_month"] = round(false_alerts / (months / len(cohort)) / len(cohort), 3)
    out["false_alerts_on_benign_changes"] = benign_alerts
    return out


def bootstrap_ci(cohort, detector, key, n_boot=1000, seed=0):
    """Household-level bootstrap. The detector runs once; households are resampled."""
    rng = np.random.default_rng(seed)
    pre = [detector(X) for X, _ in cohort]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(cohort), len(cohort))
        v = score([cohort[i] for i in idx], None, precomputed=[pre[i] for i in idx])[key]
        if v is not None:
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]
