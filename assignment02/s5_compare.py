"""Step 5 - Results & analysis figures.

figures/fig3_tuning.png   : how the parameters were chosen on the DEV clips (cutoff sweep, gate, step ablation)
figures/fig4_results.png  : report videos, raw vs provided vs ours against the motion-capture ground truth
"""
import json

import numpy as np

import motionlib as m
from plotstyle import BAD, FLOOR, INK, MUTED, OURS, PROV, RAW, plt, save

R = m.RESULTS
met = json.load(open(R / "metrics.json"))
tun = json.load(open(R / "tuning.json"))
ch = tun["chosen"]

# =============================================================================== fig 3: tuning on DEV
fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.9), gridspec_kw=dict(wspace=0.55, width_ratios=[1.15, 0.8, 1.15]))
ax = axs[0]
cs = sorted(tun["cutoff"], key=float)
x = [float(c) for c in cs]
pose = [tun["cutoff"][c]["mean"]["pose error MPJPE (cm)"] for c in cs]
acc = [tun["cutoff"][c]["mean"]["acceleration error (m/s^2)"] for c in cs]
band = max(tun["band99"][n] for n in tun["dev"])
ax.axvspan(0, band, color=FLOOR, alpha=0.35, lw=0)
ax.text(band / 2, 2, "99 % of\ntrue motion", ha="center", fontsize=7, color=MUTED)
ax.plot(x, acc, color=OURS, marker="o", ms=4)
ax.axhline(tun["smoother"]["none"]["mean"]["acceleration error (m/s^2)"], color=OURS, lw=0.8, ls=":")
ax.text(10, tun["smoother"]["none"]["mean"]["acceleration error (m/s^2)"] - 1, "no smoothing", ha="right",
        va="top", fontsize=7, color=MUTED)
ax2 = ax.twinx()
ax2.plot(x, pose, color=PROV, marker="s", ms=3.5)
ax2.set_ylim(min(pose) - 3, min(pose) + 3)
ax2.spines["right"].set_visible(True); ax2.grid(False)
ax.axvline(ch["cutoff"], color=INK, lw=1)
ax.text(ch["cutoff"] + 0.2, 33, f"chosen {ch['cutoff']:g} Hz", fontsize=7.5)
ax.set_xlim(0, 10.5); ax.set_ylim(0, 45)
ax.set_xlabel("Butterworth cutoff (Hz)"); ax.set_ylabel("accel. error (m/s²)", color=OURS)
ax2.set_ylabel("pose error (cm)", color=PROV)
ax.set_title("a  Smoothing cutoff")

ax = axs[1]
gs = sorted(tun["gate"], key=float)
hip = [tun["gate"][g]["mean"]["hip height error (cm)"] for g in gs]
low = [tun["gate"][g]["mean"]["lowest joint height error (cm)"] for g in gs]
xi = np.arange(len(gs))
ax.bar(xi - 0.18, hip, 0.36, color=OURS, label="hip")
ax.bar(xi + 0.18, low, 0.36, color="#7FB2DA", label="lowest joint")
ax.set_xticks(xi, ["off" if float(g) == 0 else f"{float(g):.1f}" for g in gs])
ax.set_xlabel("visibility gate threshold"); ax.set_ylabel("height error (cm)")
ax.set_ylim(0, max(hip) * 1.35)
ax.legend(fontsize=7, loc="upper left", ncol=2)
ax.set_title("b  Ground: visibility gate")

ax = axs[2]
ab = {k: v["mean"] for k, v in tun["ablation"].items()}
rows = [("180° pass", "- 180 deg pass", "hip height error, upside-down (cm)", "hip err. upside-down"),
        ("despike", "- despike", "acceleration error (m/s^2)", "accel. error"),
        ("bone fix", "- bone fix", "bone length error (cm)", "bone length error"),
        ("smoothing", "- smoothing", "acceleration error (m/s^2)", "accel. error")]
for i, (lab, key, met_, mlab) in enumerate(rows):
    full, wo = ab["all steps"][met_], ab[key][met_]
    ch_ = (wo / full - 1) * 100
    ax.barh(i, ch_, color=OURS if ch_ > 0 else BAD, height=0.55)
    ax.text(ch_ + 4, i, f"+{ch_:.0f} %  {mlab}" if ch_ > 0 else f"{ch_:.0f} %", va="center", fontsize=7.5)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
ax.set_xlim(0, 260)
ax.set_xlabel("error increase when the step is removed (%)")
ax.set_title("c  What each step is for")
save(fig, "fig3_tuning.png")

# =============================================================================== fig 4: report videos vs truth
fig, axs = plt.subplots(1, 2, figsize=(9.6, 2.9), gridspec_kw=dict(wspace=0.22))
for ax, n in zip(axs, m.VIDEOS):
    d = m.load(n)
    t = np.arange(len(d["gt"])) / d["fps"]
    inv = np.where(d["inverted"])[0]
    ax.axvspan(t[inv[0]], t[inv[-1]], color=FLOOR, alpha=0.35, lw=0)
    ax.text((t[inv[0]] + t[inv[-1]]) / 2, 4, "upside-\ndown", ha="center", fontsize=7, color=MUTED)
    hip = lambda a: (a[:, 23, 1] + a[:, 24, 1]) / 2
    prov = np.load(R / f"{n}_provided.npy")
    kept = np.load(R / f"{n}_ours_stages.npz")["kept"]
    ours = np.load(R / f"{n}_ours.npy")
    ax.plot(t, hip(d["gt"]) * 100, color=INK, lw=2.2, label="ground truth")
    pv = np.full(len(t), np.nan); pv[kept] = hip(prov)
    ax.plot(t, pv * 100, color=PROV, lw=1.4, label="provided")
    ax.plot(t, hip(ours) * 100, color=OURS, lw=1.6, label="ours")
    g = met[n]["gt"]
    ax.set_title(f"{'ab'[list(m.VIDEOS).index(n)]}  {m.VIDEOS[n]}: hip height (error provided "
                 f"{g['provided']['hip height error (cm)']:.0f} → ours {g['ours']['hip height error (cm)']:.0f} cm)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("hip height (cm)")
    ax.set_xlim(0, t[-1]); ax.set_ylim(0, 150)
    ax.legend(loc="upper left", fontsize=7.2, ncol=3)
save(fig, "fig4_results.png")
