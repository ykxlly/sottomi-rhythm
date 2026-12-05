"""Reproduce the evaluation.

1. Generate a development cohort (dev_seed) and pick k for each method as the
   most sensitive value whose false-alert rate stays under the target.
2. Freeze k and score once on a held-out test cohort (test_seed) that was
   never used for tuning.
3. Write results/results.json, results/results.md and results/example_alert.txt.

Usage: python run_eval.py [--config configs/default.json]
"""
import argparse, json, os
import numpy as np
from sottomi.synth import make_cohort
from sottomi.engine import Config, alerts, explain
from sottomi.evaluate import score, bootstrap_ci


def alive_or_not(X):
    """Baseline used by many existing services: alert when no activity is seen
    for a day (missing data or under 30 active minutes)."""
    out, last = [], -10
    for d in range(len(X)):
        if (np.isnan(X[d]).any() or X[d, 2] < 30) and d - last > 7:
            out.append(d); last = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    args = ap.parse_args()
    C = json.load(open(args.config))
    os.makedirs("results", exist_ok=True)
    dev = make_cohort(C["dev_seed"], C["dev_households"], C["n_days"])
    test = make_cohort(C["test_seed"], C["test_households"], C["n_days"])

    methods = {"SottoMi stacked (>=2 signals)": C["engine"]["min_signals"],
               "Single-signal z-score": 1}
    tuned, rows = {}, []
    for name, ms in methods.items():
        best = None
        for k in C["k_grid"]:
            cfg = Config(k=k, **{**C["engine"], "min_signals": ms})
            s = score(dev, lambda X: alerts(X, cfg)[0])
            ok = s["false_alerts_per_household_month"] <= C["target_false_alerts_per_household_month"]
            if ok and (best is None or (s["acute_sensitivity"] or 0) > best[1]):
                best = (k, s["acute_sensitivity"] or 0)
        k = best[0] if best else max(C["k_grid"])
        tuned[name] = k
        cfg = Config(k=k, **{**C["engine"], "min_signals": ms})
        det = lambda X, cfg=cfg: alerts(X, cfg)[0]
        s = score(test, det)
        s["acute_sensitivity_95ci"] = bootstrap_ci(test, det, "acute_sensitivity")
        s["false_alerts_95ci"] = bootstrap_ci(test, det, "false_alerts_per_household_month")
        rows.append((name, k, s))
    s = score(test, alive_or_not)
    s["acute_sensitivity_95ci"] = bootstrap_ci(test, alive_or_not, "acute_sensitivity")
    s["false_alerts_95ci"] = bootstrap_ci(test, alive_or_not, "false_alerts_per_household_month")
    rows.append(("Alive-or-not (no activity in a day)", None, s))

    json.dump({"config": C, "tuned_k": tuned, "test": {r[0]: r[2] for r in rows}},
              open("results/results.json", "w"), indent=2)
    with open("results/results.md", "w") as f:
        f.write(f"Held-out test cohort: {C['test_households']} synthetic households x {C['n_days']} days "
                f"(seed {C['test_seed']}). k tuned on a separate dev cohort (seed {C['dev_seed']}) "
                f"to keep false alerts <= {C['target_false_alerts_per_household_month']} per household-month.\n\n")
        f.write("| Method | k | Acute sensitivity (95% CI) | Median delay (days) | Decline sensitivity | False alerts / household-month (95% CI) | Alerts on benign single-signal changes |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for name, k, s in rows:
            f.write(f"| {name} | {k if k is not None else '-'} | {s['acute_sensitivity']} {s['acute_sensitivity_95ci']} | "
                    f"{s['acute_median_delay_days']} | {s['decline_sensitivity']} | "
                    f"{s['false_alerts_per_household_month']} {s['false_alerts_95ci']} | {s['false_alerts_on_benign_changes']} |\n")
    # example family message from the first test household with an acute event
    cfg = Config(k=tuned["SottoMi stacked (>=2 signals)"], **C["engine"])
    for X, ev in test:
        ac = [e for e in ev if e["type"] == "acute"]
        al, Z = alerts(X, cfg)
        hit = [a for a in al if ac and ac[0]["start"] <= a <= ac[0]["end"] + 2]
        if hit:
            msg = explain(hit[0], X, Z, cfg)
            open("results/example_alert.txt", "w").write(
                f"event start day {ac[0]['start']}, alert day {hit[0]}\n{msg}\n")
            break
    print(open("results/results.md").read())
    print(open("results/example_alert.txt").read())


if __name__ == "__main__":
    main()
