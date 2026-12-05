Held-out test cohort: 300 synthetic households x 180 days (seed 2026). k tuned on a separate dev cohort (seed 1) to keep false alerts <= 0.5 per household-month.

| Method | k | Acute sensitivity (95% CI) | Median delay (days) | Decline sensitivity | False alerts / household-month (95% CI) | Alerts on benign single-signal changes |
|---|---|---|---|---|---|---|
| SottoMi stacked (>=2 signals) | 2.5 | 0.874 [0.825, 0.917] | 1.0 | 0.563 | 0.285 [0.256, 0.314] | 80 |
| Single-signal z-score | 3.5 | 0.83 [0.772, 0.88] | 1.0 | 0.704 | 0.355 [0.329, 0.381] | 142 |
| Alive-or-not (no activity in a day) | - | 0.264 [0.203, 0.332] | 3.0 | 0.732 | 0.731 [0.695, 0.767] | 96 |
