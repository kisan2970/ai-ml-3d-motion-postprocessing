"""Step 2 - Problem identification on the raw BlazePose output.

Figure figures/fig2_problems.png  (4 panels)
  a) where the raw skeleton sits relative to the floor plane (y = 0) of the viewer
  b) jump rope: raw hip height vs the hip motion that is visible in the video
  c) dance: per-frame max joint speed, missing frames and glitches
  d) dance: limb bone lengths change over time (a rigid body should not)
"""
import json

import numpy as np

import motionlib as m
from plotstyle import BAD, FLOOR, INK, MUTED, OURS, RAW, floor_line, plt, save, skeleton_side

jr, dn = m.load("mixkit_725"), m.load("dance_reel")
fps = jr["fps"]
summary = {}

fig, axs = plt.subplots(2, 2, figsize=(9.6, 5.6), gridspec_kw=dict(hspace=0.5, wspace=0.28))

# a) raw skeleton vs floor ---------------------------------------------------------
ax = axs[0, 0]
for k, (seq, x_off) in enumerate(((jr["world"], 0.0), (dn["world"], 1.1))):
    f = np.nanargmax(np.nanmin(seq[:, :, 1], 1)) if k == 0 else 300
    skeleton_side(ax, seq[f], RAW, x_off=x_off)
    low = np.nanmin(seq[f, :, 1])
    ax.annotate("", xy=(x_off + 0.35, low), xytext=(x_off + 0.35, 0),
                arrowprops=dict(arrowstyle="<->", color=BAD, lw=1.2))
    ax.text(x_off + 0.38, low / 2, f"{-low * 100:.0f} cm\nbelow", color=BAD, fontsize=8, va="center")
ax.axhline(0, color=FLOOR, lw=3, zorder=0)
ax.text(1.82, 0.04, "viewer floor y = 0", fontsize=7.5, color=MUTED, ha="right")
ax.scatter([0, 1.1], [0, 0], marker="x", color=INK, s=30, zorder=4)
ax.text(0.55, -0.97, "x = origin (hip centre)", fontsize=7.5, color=MUTED, ha="center")
ax.set_xlim(-0.6, 1.85); ax.set_ylim(-1.05, 0.8); ax.set_aspect("equal")
ax.set_xticks([]); ax.set_ylabel("height y (m)")
ax.set_title("a  Raw pose sits below the floor")
for xo, lab in ((0.0, "jump rope"), (1.1, "dance")):
    ax.text(xo, 0.72, lab, ha="center", fontsize=8, color=MUTED)
summary["raw_lowest_joint_cm"] = {n: float(-np.nanmedian(np.nanmin(d["world"][:, :, 1], 1)) * 100)
                                  for n, d in (("mixkit_725", jr), ("dance_reel", dn))}

# b) jump rope hip height raw vs video ----------------------------------------------
ax = axs[0, 1]
t = np.arange(len(jr["world"])) / fps
hip_raw = (jr["world"][:, 23, 1] + jr["world"][:, 24, 1]) / 2
root_video, _ = m.root_height_from_image(jr["image"], jr["world"], fps)
ax.plot(t, root_video * 100, color=OURS, lw=1.4, label="hip motion seen in video")
ax.plot(t, hip_raw * 100, color=RAW, ls="--", lw=1.8, label="raw 3D hip height")
ax.set_xlim(0, 6); ax.set_ylim(-14, 14)
ax.set_xlabel("time (s)"); ax.set_ylabel("hip height (cm)")
ax.legend(loc="upper right", fontsize=7.5, ncol=2)
ax.set_title("b  Jump rope: hip bounce is lost")
summary["jr_hip_range_raw_cm"] = float(np.ptp(hip_raw) * 100)
summary["jr_hip_range_video_cm"] = float((np.percentile(root_video, 98) - np.percentile(root_video, 2)) * 100)

# c) dance: missing frames + one-frame glitches (zoom) -------------------------------
ax = axs[1, 0]
w = dn["world"]
t = np.arange(len(w)) / dn["fps"]
sl = slice(int(7.8 * dn["fps"]), int(10.8 * dn["fps"]))
for j, col, lab in ((15, "#C8641A", "left wrist"), (27, "#006CB8", "left ankle")):
    ax.plot(t[sl], w[sl, j, 1], color=col, lw=1.3, marker="o", ms=2.2, label=lab)
    # same definition as motionlib.glitch_frames: leaves the line between its neighbours by > 10 cm
    d2 = np.full(len(w), np.nan)
    d2[1:-1] = np.linalg.norm(w[:-2, j] - 2 * w[1:-1, j] + w[2:, j], axis=1) / 2
    g = np.where(np.nan_to_num(d2) > 0.10)[0]
    g = g[(g >= sl.start) & (g < sl.stop)]
    ax.scatter(t[g], w[g, j, 1], s=40, facecolor="none", edgecolor=BAD, lw=1.3, zorder=4,
               label="glitch (>10 cm pop)" if j == 15 else None)
miss = np.where(np.isnan(w[:, 0, 0]))[0]
for f in miss:
    ax.axvspan(t[f] - 0.5 / dn["fps"], t[f] + 0.5 / dn["fps"], color=BAD, alpha=0.18, lw=0)
ax.text(t[226] + 0.06, -0.3, "4 frames\nno detection", ha="left", fontsize=7.5, color=BAD)
ax.set_xlim(t[sl.start], t[sl.stop]); ax.set_ylim(-1.0, 0.95)
ax.set_xlabel("time (s)"); ax.set_ylabel("joint height y (m)")
ax.legend(loc="lower left", fontsize=7.5, ncol=3)
ax.set_title("c  Dance: missing frames and one-frame glitches")
summary["dn_missing"] = miss.tolist()
summary["dn_glitch_frames"] = m.glitch_frames(m.fill_gaps(w))

# d) dance bone lengths ----------------------------------------------------------------
ax = axs[1, 1]
names = {(25, 27): "left shin", (13, 15): "left forearm", (23, 25): "left thigh"}
cols = ["#006CB8", "#C8641A", "#5B8C3A"]
for (p, c), col in zip(names, cols):
    L = np.linalg.norm(w[:, c] - w[:, p], axis=1)
    ax.plot(t, L / np.nanmedian(L) * 100, color=col, lw=1.1, label=names[(p, c)])
ax.axhline(100, color=INK, lw=0.8)
ax.set_xlim(0, t[-1]); ax.set_ylim(20, 190)
ax.set_xlabel("time (s)"); ax.set_ylabel("length / median (%)")
ax.legend(loc="upper left", fontsize=7.5, ncol=3, bbox_to_anchor=(0, 1.02))
ax.set_title(f"d  Dance: bone lengths vary (mean CV {m.bone_cv(w):.1f} %)")
summary["bone_cv_raw"] = {"mixkit_725": m.bone_cv(jr["world"]), "dance_reel": m.bone_cv(w)}

save(fig, "fig2_problems.png")
json.dump(summary, open(m.RESULTS / "problems.json", "w"), indent=2)
print(json.dumps(summary, indent=1))
