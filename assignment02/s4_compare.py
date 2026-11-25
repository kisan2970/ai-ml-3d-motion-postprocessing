"""Step 4 - Results & analysis.

figures/fig3_smoothing.png   : choice of smoothing filter (Butterworth vs Savitzky-Golay vs One-Euro) + stage ablation
figures/fig4_results.png     : raw vs provided vs ours (ground contact, jumps, clamping)
results/ablation.json, results/smoothing.json
"""
import json

import numpy as np

import motionlib as m
from plotstyle import BAD, FLOOR, INK, MUTED, OURS, PROV, RAW, plt, save, skeleton_side

R = m.RESULTS
met = json.load(open(R / "metrics.json"))


# =============================================================================== fig 3
def smoothing_sweep(name):
    d = m.load(name)
    fps = d["fps"]
    x, _ = m.remove_spikes(m.fill_gaps(d["world"]))
    flat = lambda a: a.reshape(len(a), -1)
    base_noise = m.jitter(x, fps)
    out = {}
    sweeps = {
        "Butterworth (zero-phase)": [(f"{c} Hz", lambda a, c=c: m.butter_lowpass(a, fps, c)) for c in (2, 3, 4, 5, 6, 8)],
        "Savitzky-Golay": [(f"w={w}", lambda a, w=w: m.savgol(a, fps, w, 3)) for w in (5, 7, 9, 13, 17, 21)],
        "One-Euro (causal)": [(f"fc={c}", lambda a, c=c: m.one_euro(a, fps, c, 0.5)) for c in (0.3, 0.5, 1, 2, 4)],
    }
    for k, lst in sweeps.items():
        rows = []
        for lab, f in lst:
            y = f(x)
            rows.append(dict(label=lab, noise=m.jitter(y, fps),
                             dev=float(np.sqrt(np.mean(np.sum((y - x) ** 2, -1))) * 1000),
                             lag=lag_frames(x, y)))
        out[k] = rows
    return out, base_noise


def lag_frames(x, y):
    """Delay (frames) that best aligns the filtered hip-to-wrist signal with the input."""
    a = (x[:, 15] - x[:, 23]).ravel() - (x[:, 15] - x[:, 23]).mean()
    b = (y[:, 15] - y[:, 23]).ravel() - (y[:, 15] - y[:, 23]).mean()
    best = max(range(0, 6), key=lambda s: np.dot(a[: len(a) - 3 * s], b[3 * s:]))
    return best


def ablation(name):
    d = m.load(name)
    fps = d["fps"]
    st = dict(np.load(R / f"{name}_ours_stages.npz"))
    raw, _ = m.provided_input(d["world"])
    stages = [("raw", raw), ("+ gap fill", st["gap_filled"]), ("+ despike", st["despiked"]),
              ("+ bones", st["bones_fixed"]), ("+ smooth", st["smoothed"]),
              ("(re-fix bones)", m.fix_bone_lengths(st["smoothed"]))]
    return [dict(stage=s, glitch=m.glitch_frames(x), jitter=m.jitter(x, fps), bone_cv=m.bone_cv(x))
            for s, x in stages]


sweep, base = smoothing_sweep("dance_reel")
abl = {n: ablation(n) for n in m.VIDEOS}
json.dump(dict(sweep=sweep, unfiltered_noise=base), open(R / "smoothing.json", "w"), indent=2)
json.dump(abl, open(R / "ablation.json", "w"), indent=2)

fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw=dict(wspace=0.3, width_ratios=[1.15, 1]))
ax = axs[0]
styles = {"Butterworth (zero-phase)": (OURS, "o"), "Savitzky-Golay": (PROV, "s"), "One-Euro (causal)": ("#5B8C3A", "^")}
for k, rows in sweep.items():
    col, mk = styles[k]
    ax.plot([r["dev"] for r in rows], [r["noise"] for r in rows], color=col, marker=mk, ms=5, lw=1.4, label=k)
chosen = next(r for r in sweep["Butterworth (zero-phase)"] if r["label"] == "4 Hz")
ax.scatter([chosen["dev"]], [chosen["noise"]], s=160, facecolor="none", edgecolor=INK, lw=1.4, zorder=5)
ax.annotate("chosen: 4 Hz", (chosen["dev"], chosen["noise"]), xytext=(12, 10), textcoords="offset points", fontsize=8)
oe = sweep["One-Euro (causal)"][2]
ax.annotate(f"causal: lag {oe['lag']} frame", (oe["dev"], oe["noise"]), xytext=(-40, 14), textcoords="offset points",
            fontsize=7.5, color="#5B8C3A")
ax.axhline(base, color=RAW, ls="--", lw=1.2)
ax.text(1, base + 0.6, f"before smoothing {base:.1f} m/s²", fontsize=7.5, color=MUTED)
ax.set_xlabel("change from input (mm RMS)  ->  less faithful")
ax.set_ylabel("jitter: mean |acceleration| (m/s²)")
ax.set_ylim(0, base * 1.2)
ax.legend(loc="center right", fontsize=7.5)
ax.set_title("a  Smoothing trade-off (dance, all joints)")

ax = axs[1]
rows = abl["dance_reel"]
labels = [r["stage"] for r in rows]
xs = np.arange(len(rows))
ax.bar(xs - 0.2, [r["glitch"] for r in rows], 0.38, color=PROV, label="glitch frames")
ax2 = ax.twinx()
ax.bar(xs + 0.2, [r["bone_cv"] * 10 for r in rows], 0.38, color=OURS, label="bone-length CV x10 (%)")
ax2.set_visible(False)
for x_, r in zip(xs, rows):
    ax.text(x_ - 0.2, r["glitch"] + 4, str(r["glitch"]), ha="center", fontsize=7, color=INK)
    ax.text(x_ + 0.2, r["bone_cv"] * 10 + 4, f"{r['bone_cv']:.1f}", ha="center", fontsize=7, color=INK)
NL = chr(10)
ax.set_xticks(xs, [l.replace("+ ", "+" + NL).replace("(re-fix bones)", "re-fix" + NL + "bones*") for l in labels], fontsize=7.5)
ax.legend(loc="upper right", fontsize=7.5)
ax.set_title("b  What each step removes (dance)")
save(fig, "fig3_smoothing.png")


# =============================================================================== fig 4
jr = {k: np.load(R / f"mixkit_725_{k}.npy") for k in ("raw", "provided", "ours")}
dn = {k: np.load(R / f"dance_reel_{k}.npy") for k in ("raw", "provided", "ours")}
dn_kept = np.load(R / "dance_reel_ours_stages.npz")["kept"]
fps = met["mixkit_725"]["fps"]

fig = plt.figure(figsize=(9.6, 5.4))
gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.32, width_ratios=[1.35, 1.35, 1])

ax = fig.add_subplot(gs[0, :2])
t = np.arange(len(jr["ours"])) / fps
ax.plot(t, jr["provided"][:, :, 1].min(1) * 100, color=PROV, lw=1.8, label="provided: lowest foot forced to 0")
ax.plot(t, jr["ours"][:, :, 1].min(1) * 100, color=OURS, lw=1.6, label="ours: clearance measured in video")
ax.set_xlim(0, 8); ax.set_ylim(-3, 25)
ax.set_ylabel("lowest joint height (cm)")
ax.text(0.05, 18.3, f"raw: {met['mixkit_725']['raw']['lowest joint |height| median (cm)']:.0f} cm BELOW floor (off scale)",
        fontsize=7.5, color=MUTED)
ax.legend(loc="upper right", fontsize=7.5, ncol=2)
ax.set_title("a  Jump rope: flight phases come back")

ax = fig.add_subplot(gs[1, :2])
hip = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2 * 100
ax.plot(t, hip(jr["raw"]), color=RAW, ls="--", lw=1.6, label="raw")
ax.plot(t, hip(jr["provided"]), color=PROV, lw=1.6, label="provided")
ax.plot(t, hip(jr["ours"]), color=OURS, lw=1.6, label="ours")
ax.set_xlim(0, 8)
ax.set_xlabel("time (s)"); ax.set_ylabel("hip height (cm)")
ax.legend(loc="center right", fontsize=7.5, ncol=3, bbox_to_anchor=(1, 0.42))
mj = met["mixkit_725"]
ax.set_title(f"b  Hip trajectory: provided {mj['provided']['hip height range (cm)']:.0f} cm range vs ours "
             f"{mj['ours']['hip height range (cm)']:.0f} cm (video {json.load(open(R / 'problems.json'))['jr_hip_range_video_cm']:.0f} cm)")

pre = dn["raw"].copy()
pre[:, :, 1] -= np.minimum(pre[:, 31, 1], pre[:, 32, 1])[:, None]
clm = pre[:, :, 1] < 0
fp = int(np.argmax(clm.sum(1)))                     # frame with most clamped joints
fv = int(dn_kept[fp])
import cv2
cap = cv2.VideoCapture(str(m.ROOT / "data" / "raw_videos" / "dance_reel.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, fv)
ok, im = cap.read()
ax = fig.add_subplot(gs[0, 2])
h, w_ = im.shape[:2]
ax.imshow(im[int(h * 0.35):int(h * 0.85), :, ::-1]); ax.axis("off")
ax.set_title(f"c  Dance frame {fv}: provided method", fontsize=9.5)
ax = fig.add_subplot(gs[1, 2])
skeleton_side(ax, dn["provided"][fp], PROV, lw=1.8)
cl = np.where(clm[fp])[0]
ax.scatter(dn["provided"][fp, cl, 0], dn["provided"][fp, cl, 1], s=55, facecolor="none", edgecolor=BAD, lw=1.4, zorder=5)
ax.axhline(0, color=FLOOR, lw=3, zorder=0)
names = {29: "heel", 30: "heel", 27: "ankle", 28: "ankle", 25: "knee", 26: "knee", 18: "hand", 20: "hand"}
cnt = {}
for j in np.where(clm.any(0))[0]:
    cnt[names.get(int(j), str(j))] = cnt.get(names.get(int(j), str(j)), 0) + int(clm[:, j].sum())
txt = ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]))
ax.text(-1.05, 1.2, "o = pushed up to\nthe floor (clamp)", fontsize=8, color=BAD, va="top")
ax.set_xlim(-1.1, 0.75); ax.set_ylim(-0.1, 1.3); ax.set_aspect("equal"); ax.set_xticks([])
ax.set_ylabel("height (m)")
save(fig, "fig4_results.png")
print(json.dumps(abl, indent=1))
print("chosen", chosen, "base", base)
