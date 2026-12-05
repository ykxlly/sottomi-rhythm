"""Synthetic household generator.

Each simulated household produces one row per day with five camera-free signals,
the same kind SottoMi derives from home sensors (motion, door, kettle/power):

  wake_min      first motion after 04:00, minutes after midnight
  night_trips   bathroom trips between bed and wake
  active_min    minutes with motion during the day
  kettle_min    first kettle/power use, minutes after midnight
  outings       door open-close sequences that look like leaving home

Ground-truth events are injected so detection can be scored:
  acute     illness-like change over 3-10 days (later wake, more night trips,
            less activity, later kettle, fewer outings)
  decline   slow drop in activity and outings over ~30 days
  benign    a single-signal shift with no health meaning (new hobby, visitor,
            schedule change). Alerting on it counts as a false alert.
Missing days (sensor dropout, travel) are also simulated.
"""
from __future__ import annotations
import numpy as np

SIGNALS = ["wake_min", "night_trips", "active_min", "kettle_min", "outings"]
# direction that would worry a family: +1 means "higher is worse"
CONCERN = {"wake_min": +1, "night_trips": +1, "active_min": -1, "kettle_min": +1, "outings": -1}


def make_household(rng: np.random.Generator, n_days: int = 180, p_acute: float = 0.6,
                   p_decline: float = 0.25, n_benign: int = 2, p_missing: float = 0.03):
    base = {
        "wake_min": rng.normal(390, 35),          # ~6:30
        "night_trips": rng.uniform(0.3, 2.0),
        "active_min": rng.normal(300, 60),
        "kettle_min": None,
        "outings": rng.uniform(0.4, 1.6),
    }
    base["kettle_min"] = base["wake_min"] + rng.normal(25, 8)
    sd = {
        "wake_min": rng.uniform(15, 35),
        "active_min": rng.uniform(25, 55),
        "kettle_min": rng.uniform(12, 30),
    }
    weekend_shift = rng.normal(20, 10)

    eff = {s: np.zeros(n_days) for s in SIGNALS}
    events = []
    burn_in = 35  # leave the first weeks for learning

    if rng.random() < p_acute:
        start = int(rng.integers(burn_in, n_days - 20))
        dur = int(rng.integers(3, 11))
        sev = rng.uniform(0.6, 1.4)
        ramp = np.clip(np.arange(dur) / 2.0 + 0.5, 0, 1)
        sl = slice(start, start + dur)
        eff["wake_min"][sl] += 60 * sev * ramp
        eff["night_trips"][sl] += 1.8 * sev * ramp
        eff["active_min"][sl] -= 110 * sev * ramp
        eff["kettle_min"][sl] += 70 * sev * ramp
        eff["outings"][sl] -= 0.8 * sev * ramp
        events.append({"type": "acute", "start": start, "end": start + dur - 1})

    if rng.random() < p_decline:
        start = int(rng.integers(burn_in, n_days - 40))
        dur = 30
        sev = rng.uniform(0.7, 1.3)
        ramp = np.linspace(0, 1, dur)
        eff["active_min"][start:start + dur] -= 120 * sev * ramp
        eff["outings"][start:start + dur] -= 0.9 * sev * ramp
        eff["active_min"][start + dur:] -= 120 * sev
        eff["outings"][start + dur:] -= 0.9 * sev
        events.append({"type": "decline", "start": start, "end": start + dur - 1})

    for _ in range(n_benign):
        start = int(rng.integers(burn_in, n_days - 10))
        dur = int(rng.integers(2, 8))
        sig = rng.choice(SIGNALS)
        mag = {"wake_min": 70, "night_trips": 2.0, "active_min": -120,
               "kettle_min": 80, "outings": 1.5}[sig] * rng.choice([1, -1])
        eff[sig][start:start + dur] += mag
        events.append({"type": "benign", "start": start, "end": start + dur - 1, "signal": str(sig)})

    rows = []
    for d in range(n_days):
        wk = (d % 7) in (5, 6)
        if rng.random() < p_missing:
            rows.append({s: np.nan for s in SIGNALS})
            continue
        w = base["wake_min"] + (weekend_shift if wk else 0) + rng.normal(0, sd["wake_min"]) + eff["wake_min"][d]
        k = w + (base["kettle_min"] - base["wake_min"]) + rng.normal(0, sd["kettle_min"]) + eff["kettle_min"][d] - eff["wake_min"][d]
        rows.append({
            "wake_min": w,
            "night_trips": rng.poisson(max(base["night_trips"] + eff["night_trips"][d], 0.05)),
            "active_min": max(base["active_min"] + rng.normal(0, sd["active_min"]) + eff["active_min"][d], 0),
            "kettle_min": k,
            "outings": rng.poisson(max(base["outings"] + eff["outings"][d], 0.02)),
        })
    X = np.array([[r[s] for s in SIGNALS] for r in rows], dtype=float)
    return X, events


def make_cohort(seed: int, n_households: int, n_days: int = 180):
    rng = np.random.default_rng(seed)
    return [make_household(rng, n_days) for _ in range(n_households)]
