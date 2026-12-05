"""Per-household rhythm baseline and stacked-change alerting.

The engine never compares a person with a population norm. For each household
and signal it keeps a rolling robust baseline (median and MAD over the last
`window` valid days, excluding days already flagged as unusual) and scores each
new day as a robust z-score in the direction that would worry a family.

A day is a candidate alert only when at least `min_signals` signals deviate
together (z >= k) within a `span`-day window. That restraint is the product:
single-signal changes (a visitor, a new hobby) stay quiet. After an alert the
engine waits `cooldown` days before alerting again.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .synth import SIGNALS, CONCERN

DIRECTION = np.array([CONCERN[s] for s in SIGNALS], dtype=float)
# smallest meaningful change per signal, so a very regular person does not
# alert on a 5-minute difference
FLOOR = np.array([20.0, 0.7, 25.0, 20.0, 0.5])


@dataclass
class Config:
    k: float = 2.5
    min_signals: int = 2
    span: int = 2
    window: int = 28
    warmup: int = 21
    cooldown: int = 7


def zscores(X: np.ndarray, cfg: Config, return_baseline: bool = False):
    n, m = X.shape
    Z = np.full((n, m), np.nan)
    MED = np.full((n, m), np.nan)
    SCALE = np.full((n, m), np.nan)
    flagged = np.zeros(n, dtype=bool)
    for d in range(n):
        past = [i for i in range(max(0, d - 60), d) if not flagged[i] and not np.isnan(X[i]).any()]
        past = past[-cfg.window:]
        if len(past) < cfg.warmup or np.isnan(X[d]).any():
            continue
        P = X[past]
        med = np.median(P, axis=0)
        mad = 1.4826 * np.median(np.abs(P - med), axis=0)
        scale = np.maximum(mad, FLOOR)
        Z[d] = DIRECTION * (X[d] - med) / scale
        MED[d], SCALE[d] = med, scale
        if (Z[d] >= cfg.k).sum() >= 1:
            flagged[d] = True  # keep unusual days out of the baseline
    if return_baseline:
        return Z, MED, SCALE
    return Z


def alerts(X: np.ndarray, cfg: Config) -> tuple[list[int], np.ndarray]:
    Z = zscores(X, cfg)
    hit = np.nan_to_num(Z, nan=-np.inf) >= cfg.k
    out, last = [], -10**9
    for d in range(len(X)):
        lo = max(0, d - cfg.span + 1)
        sigs = hit[lo:d + 1].any(axis=0)
        if hit[d].any() and sigs.sum() >= cfg.min_signals and d - last > cfg.cooldown:
            out.append(d)
            last = d
    return out, Z


def explain(day: int, X: np.ndarray, Z: np.ndarray, cfg: Config, name: str = "Mom") -> str:
    """One plain sentence for the family. Deterministic template, no LLM needed."""
    parts = []
    lo = max(0, day - cfg.span + 1)
    for j, s in enumerate(SIGNALS):
        win = np.nan_to_num(Z[lo:day + 1, j], nan=-np.inf)
        if win.max() >= cfg.k:
            v = X[lo + int(win.argmax()), j]  # value on the day that deviated
            if s == "wake_min":
                parts.append(f"got up at {int(v)//60}:{int(v)%60:02d}, later than usual")
            elif s == "night_trips":
                parts.append(f"went to the bathroom {int(v)} time{'s' if int(v) != 1 else ''} last night")
            elif s == "active_min":
                parts.append(f"moved around for only {int(v)} minutes")
            elif s == "kettle_min":
                parts.append("used the kettle much later than usual")
            elif s == "outings":
                parts.append("has not gone out")
    body = ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1]
    return f"Today {name} {body}. Not urgent, but please give her a call."
