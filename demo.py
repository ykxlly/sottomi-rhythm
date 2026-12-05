"""End-to-end demo on one simulated household.

Generates 180 days of camera-free signals, learns the household's own rhythm,
and prints every day the engine would message the family, with the message.
Usage: python demo.py [--seed 2026] [--household 0]
"""
import argparse
import numpy as np
from sottomi.synth import make_cohort, SIGNALS
from sottomi.engine import Config, alerts, explain


def pick(seed):
    for i, (X, ev) in enumerate(make_cohort(seed, 300)):
        if any(e["type"] == "acute" for e in ev) and any(e["type"] == "benign" for e in ev):
            return i, X, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--household", type=int, default=None)
    a = ap.parse_args()
    if a.household is None:
        i, X, ev = pick(a.seed)
    else:
        i = a.household; X, ev = make_cohort(a.seed, i + 1)[i]
    cfg = Config()
    al, Z = alerts(X, cfg)
    print(f"Household {i} (seed {a.seed}): {len(X)} days, signals = {', '.join(SIGNALS)}")
    print("Ground truth (hidden from the engine):")
    for e in ev:
        print(f"  {e['type']:8s} days {e['start']}-{e['end']}" + (f" ({e['signal']})" if 'signal' in e else ""))
    print(f"Engine sent {len(al)} family message(s) in {len(X)} days:")
    for d in al:
        print(f"  day {d}: {explain(d, X, Z, cfg)}")


if __name__ == "__main__":
    main()
