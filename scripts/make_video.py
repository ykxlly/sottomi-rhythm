"""Render the demo video (results/sottomi_demo.mp4) from a real run of the engine.
Usage: python scripts/make_video.py   (needs ffmpeg on PATH)
"""
import os, sys, subprocess, tempfile, textwrap
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sottomi.synth import make_cohort, SIGNALS
from sottomi.engine import Config, alerts, zscores, explain

FPS = 10
W, H = 12.8, 7.2
BG, INK, MUTED, ACC, WARN = "#f4f1ea", "#1d2a2f", "#6b7a80", "#2f6f73", "#c2502f"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})
LABEL = {"wake_min": "Wake-up time (min)", "night_trips": "Night bathroom trips",
         "active_min": "Active minutes", "kettle_min": "First kettle use (min)", "outings": "Outings"}

frames_dir = tempfile.mkdtemp()
n = [0]


def save(fig, repeat=1):
    fig.savefig(f"{frames_dir}/_tmp.png", dpi=100, facecolor=BG)
    plt.close(fig)
    for _ in range(repeat):
        os.link(f"{frames_dir}/_tmp.png", f"{frames_dir}/f{n[0]:05d}.png"); n[0] += 1
    os.remove(f"{frames_dir}/_tmp.png")


def card(lines, secs, big=None):
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    y = 0.80
    if big:
        fig.text(0.07, y, big, fontsize=34, weight="bold", color=INK); y -= 0.13
    for t, size, col in lines:
        for wl in textwrap.wrap(t, 70):
            fig.text(0.07, y, wl, fontsize=size, color=col); y -= size / 310
        y -= 0.025
    fig.text(0.07, 0.06, "SottoMi  |  camera-free rhythm monitoring  |  synthetic data, reproducible", fontsize=11, color=MUTED)
    save(fig, int(secs * FPS))


# ---- data from a real engine run
cohort = make_cohort(2026, 300)
X, ev = cohort[0]
cfg = Config()
al, Z = alerts(X, cfg)
_, MED, SCALE = zscores(X, cfg, return_baseline=True)
days = np.arange(len(X))

card([("Older adults living alone are found too late. Monitoring exists, but people remove it: cameras feel like being watched, wearables must be worn and charged, and alerts that cry wolf get ignored.", 19, INK),
      ("SottoMi learns one household's own daily rhythm from camera-free home sensors and messages the family only when several signals change together.", 19, ACC)],
     8, big="SottoMi")
card([("1. Sense: motion, door and kettle/power events. No camera, no microphone, nothing to wear.", 18, INK),
      ("2. Learn: a rolling robust baseline (median + MAD, last 28 normal days) per signal, per household.", 18, INK),
      ("3. Stay quiet: a day alerts only if 2+ signals deviate (z >= 2.5) within 2 days. Single-signal changes are ignored.", 18, INK),
      ("4. Speak: one plain sentence to the family.", 18, INK),
      ("Next: one simulated household, 180 days, running through the engine live.", 18, ACC)],
     9, big="How it works")

# ---- animated timeline: 180 days in ~36 s
step = 1
msg = None
for upto in range(0, len(X), step):
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    gs = fig.add_gridspec(5, 2, width_ratios=[2.3, 1], left=0.15, right=0.97, top=0.9, bottom=0.08, hspace=0.35, wspace=0.12)
    fig.text(0.07, 0.94, f"Household 0  |  day {upto}", fontsize=16, weight="bold")
    fig.text(0.40, 0.94, "grey band = learned usual range   red = unusual   line = family message", fontsize=11, color=MUTED)
    for j, s in enumerate(SIGNALS):
        ax = fig.add_subplot(gs[j, 0]); ax.set_facecolor(BG)
        ax.set_xlim(0, len(X)); ax.set_ylabel(LABEL[s], fontsize=8, rotation=0, ha="right", va="center")
        ax.tick_params(labelsize=7)
        ok = days <= upto
        lo, hi = MED[:, j] - cfg.k * SCALE[:, j], MED[:, j] + cfg.k * SCALE[:, j]
        ax.fill_between(days[ok], lo[ok], hi[ok], color="#d8d3c8", lw=0)
        ax.plot(days[ok], X[ok, j], color=ACC, lw=1)
        bad = ok & (np.nan_to_num(Z[:, j], nan=-9) >= cfg.k)
        ax.scatter(days[bad], X[bad, j], color=WARN, s=10, zorder=3)
        allv = X[:, j][~np.isnan(X[:, j])]
        ax.set_ylim(np.percentile(allv, 0.5) - 0.1 * np.ptp(allv), np.percentile(allv, 99.5) + 0.1 * np.ptp(allv))
        for a in al:
            if a <= upto:
                ax.axvline(a, color=WARN, lw=1.2, alpha=0.8)
        if j < 4: ax.set_xticklabels([])
    # phone panel
    ax = fig.add_subplot(gs[:, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(plt.Rectangle((0.08, 0.02), 0.84, 0.96, fc="white", ec=INK, lw=1.5))
    ax.text(0.5, 0.92, "Family phone", ha="center", fontsize=13, weight="bold")
    sent = [a for a in al if a <= upto]
    if not sent:
        ax.text(0.5, 0.6, "No message.\nLife looks usual.", ha="center", fontsize=12, color=MUTED)
        if upto < cfg.warmup:
            ax.text(0.5, 0.45, "(learning this household's\nrhythm: first 3 weeks)", ha="center", fontsize=10, color=MUTED)
    y = 0.84
    for a in sent[-2:]:
        t = explain(a, X, Z, cfg)
        wl = textwrap.wrap(f"Day {a}: {t}", 30)
        ax.text(0.13, y, "\n".join(wl), fontsize=8.5, va="top", color=INK,
                bbox=dict(fc="#e6f0ef", ec="none", boxstyle="round,pad=0.4"))
        y -= 0.04 * len(wl) + 0.06
    ax.text(0.5, 0.05, f"{len(sent)} message(s) in {upto + 1} days", ha="center", fontsize=10, color=MUTED)
    save(fig, 2)

# reveal ground truth
fig = plt.figure(figsize=(W, H), facecolor=BG)
ax = fig.add_axes([0.07, 0.25, 0.88, 0.5]); ax.set_facecolor(BG); ax.set_xlim(0, len(X)); ax.set_yticks([])
for e in ev:
    c = WARN if e["type"] == "acute" else (ACC if e["type"] == "decline" else "#b9b2a3")
    ax.axvspan(e["start"], e["end"], color=c, alpha=0.35)
    ax.text((e["start"] + e["end"]) / 2, 0.85, e["type"] + (f"\n({e.get('signal','')})" if e["type"] == "benign" else ""), ha="center", fontsize=10)
for a in al:
    ax.axvline(a, color=WARN, lw=2); ax.text(a, 0.15, f"msg\nday {a}", ha="center", fontsize=9, color=WARN)
ax.set_xlabel("day")
fig.text(0.07, 0.86, "What really happened (hidden from the engine)", fontsize=20, weight="bold")
fig.text(0.07, 0.12, "Illness-like change (days 55-64) caught on day 55. Two back-to-back single-signal changes (days 116-127) stayed quiet.\nTwo false messages in 180 days (days 104 and 156).", fontsize=12, color=INK)
save(fig, 7 * FPS)

# results
res = open("results/results.md").read().splitlines()
rows = [r for r in res if r.startswith("| ") and not r.startswith("| Method") and not r.startswith("|---")]
fig = plt.figure(figsize=(W, H), facecolor=BG)
fig.text(0.07, 0.86, "Held-out evaluation: 300 synthetic households x 180 days", fontsize=20, weight="bold")
fig.text(0.07, 0.80, "Threshold tuned on a separate dev cohort (seed 1), scored once on test (seed 2026). 95% CI: household bootstrap.", fontsize=11, color=MUTED)
hdr = ["Method", "Acute illness caught", "False msgs / household-month", "Slow decline caught"]
y = 0.66
for i, h in enumerate(hdr):
    fig.text([0.07, 0.40, 0.60, 0.83][i], y, h, fontsize=12, weight="bold")
for r in rows:
    c = [x.strip() for x in r.strip("|").split("|")]
    y -= 0.10
    vals = [c[0], c[2], c[5], c[4]]
    for i, v in enumerate(vals):
        fig.text([0.07, 0.40, 0.60, 0.83][i], y, v, fontsize=12, color=ACC if r.startswith("| SottoMi") else INK)
fig.text(0.07, 0.18, "Stacking catches acute change at least as well as a single-signal threshold (CIs overlap) with ~20% fewer false messages,\nand far more than alive-or-not checks. It is worse at slow decline (0.56): that needs a longer-window trend detector, the next piece of work.", fontsize=12)
save(fig, 13 * FPS)

card([("Synthetic data only. The engine logic has run for 67 days in my family's home, but that data is private and not in this evaluation.", 17, INK),
      ("Not a medical device. It flags changes in routine; it does not diagnose. Missed slow declines and false messages are both real risks.", 17, INK),
      ("Next month: calibrate the simulator on consented real households, add a trend detector for slow decline, and test 60 GHz radar inputs.", 17, INK),
      ("Run it yourself:  pip install -r requirements.txt  &&  python run_eval.py  &&  python demo.py", 16, ACC)],
     9, big="Limits and next steps")

out = "results/sottomi_demo.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{frames_dir}/f%05d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=1280:720", out], check=True)
print(out, n[0] / FPS, "seconds")
