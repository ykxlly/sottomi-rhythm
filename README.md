# SottoMi rhythm engine

Camera-free monitoring for older adults who live alone. SottoMi learns one household's own daily rhythm from simple home sensors (motion, door, kettle/power) and messages the family **only when two or more signals change together**. No camera, no microphone, nothing to wear.

This repository contains the detection engine, a synthetic household simulator, and a held-out evaluation you can reproduce in about a minute on a laptop.

> Not a medical device. It flags changes in daily routine. It does not diagnose.

## Quick start

```bash
git clone https://github.com/ykxlly/sottomi-rhythm.git
cd sottomi-rhythm
pip install -r requirements.txt        # numpy, matplotlib (Python 3.10+)
python run_eval.py                     # held-out evaluation -> results/
python demo.py                         # one household, end to end, with family messages
python scripts/make_video.py           # optional: re-render the demo video (needs ffmpeg)
```

Everything is seeded. `configs/default.json` holds the seeds, cohort sizes, threshold grid and engine settings.

## What it does

| Step | What happens |
|---|---|
| Sense | Five daily signals: wake-up time, night bathroom trips, active minutes, first kettle use, outings. |
| Learn | Per household and per signal, a rolling robust baseline: median and MAD over the last 28 valid days, excluding days already flagged as unusual. A floor stops a very regular person from alerting on tiny changes. |
| Score | Each day gets a robust z-score in the direction that would worry a family (later wake-up, more night trips, less activity, later kettle, fewer outings). |
| Stay quiet | A day alerts only if at least 2 signals reach z >= k within a 2-day window, then a 7-day cooldown. Single-signal changes (a visitor, a new hobby) are ignored. |
| Speak | One plain sentence for the family, from a deterministic template, e.g. *"Today Mom got up at 7:58, later than usual, moved around for only 79 minutes, and used the kettle much later than usual. Not urgent, but please give her a call."* |

Code: `sottomi/engine.py` (baseline, scoring, alerting, message), `sottomi/synth.py` (simulator), `sottomi/evaluate.py` (metrics, bootstrap).

## Evaluation

**Data.** Synthetic. Each household has its own wake time, activity level, variability and weekend shift. Ground-truth events are injected after a 35-day learning period:
- *acute*: an illness-like change over 3-10 days (later wake-up, more night trips, less activity, later kettle, fewer outings), severity 0.6-1.4x;
- *decline*: activity and outings fall slowly over 30 days, then stay low;
- *benign*: two single-signal shifts of 2-7 days per household with no health meaning. Alerting on these counts as a false alert.
About 3% of days are missing (sensor dropout, travel).

**Protocol.** The threshold k for each method is chosen on a development cohort (seed 1, 60 households) as the most sensitive value with at most 0.5 false alerts per household-month. It is then frozen and scored once on a held-out test cohort (seed 2026, 300 households x 180 days). 95% confidence intervals use a household-level bootstrap (1,000 resamples).

**Metrics.**
- *Acute sensitivity*: share of acute events with at least one family message between the event's first day and 2 days after its last.
- *Median delay*: days from event start to the first message.
- *False alerts per household-month*: messages outside any acute/decline window, per 30.4 days. This is the number that decides whether families keep notifications on.

**Results (held-out test cohort).** Full table in `results/results.md` and `results/results.json`.

| Method | Acute illness caught (95% CI) | Median delay | Slow decline caught | False messages / household-month (95% CI) |
|---|---|---|---|---|
| **SottoMi stacked (>=2 signals)** | **0.874 [0.825, 0.917]** | 1 day | 0.563 | **0.285 [0.256, 0.314]** |
| Single-signal z-score | 0.830 [0.772, 0.880] | 1 day | 0.704 | 0.355 [0.329, 0.381] |
| Alive-or-not (no activity in a day) | 0.264 [0.203, 0.332] | 3 days | 0.732 | 0.731 [0.695, 0.767] |

Reading it honestly: stacking catches acute change at least as well as a single-signal threshold (the intervals overlap) with about 20% fewer false messages, and far more acute change than alive-or-not checks. It is clearly worse at slow decline, because a 28-day rolling baseline slowly absorbs a gradual change. A longer-window trend detector is the next piece of work.

## Who benefits, who could be harmed

- Benefits: older adults who want to stay at home without being watched; family members who live far away; municipalities that already fund monitoring for residents living alone.
- Harms: a missed change gives false reassurance (especially slow decline, see above). False messages cause worry and alert fatigue. Any home sensing can feel like surveillance if installed without the person's consent; SottoMi must be installed with the older adult's agreement and gives them a pause control.

## Limitations

- Results are on synthetic data whose event shapes I designed. Real routines are messier, and real illness does not follow these templates. The numbers show the method works as intended, not how it will perform in homes.
- The engine logic has run for 67 days in my family's home using phone-usage and power signals. That data is private and is **not** used here.
- No clinical validation. Thresholds are tuned for a false-alert budget, not for any clinical outcome.
- Single-occupant homes only; visitors and pets are modelled only as benign single-signal shifts.

## With another month

1. Calibrate the simulator against consented real households (start with my family's 67-day log, with consent, aggregated).
2. Add a trend detector (long-window change-point) for slow decline and report it separately.
3. Swap inputs to a 60 GHz radar module in a ceiling light (posture, walking, breathing rate) and re-run the same evaluation.
4. A field test with 5 households, reporting false messages per household-month and how many families still have notifications on after 8 weeks.

## Attribution

All code in this repository was written by the author, with help from an AI coding assistant. Libraries: [NumPy](https://numpy.org/) (BSD-3-Clause), [Matplotlib](https://matplotlib.org/) (PSF-based license), [FFmpeg](https://ffmpeg.org/) for the optional video. No external datasets or pretrained models are used. The robust z-score (median/MAD) is a standard statistical method.

## License

MIT
