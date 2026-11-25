"""Shared helpers: loading, the provided post-processing, our extra post-processing steps, metrics.

Coordinates: BlazePose world landmarks, metres, y up (already flipped), origin = hip centre.
All sequences are (T, 33, 3).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, filtfilt, savgol_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
RESULTS = HERE / "results"
FIGS = HERE / "figures"
for d in (RESULTS, FIGS):
    d.mkdir(exist_ok=True)

VIDEOS = {"mixkit_725": "Jump rope", "dance_reel": "Contemporary dance"}

L_HIP, R_HIP, L_SH, R_SH = 23, 24, 11, 12
FOOT = [27, 28, 29, 30, 31, 32]  # ankles, heels, foot index
BONES = [  # (parent, child) - also the kinematic tree used for bone-length fixing
    (L_HIP, 25), (25, 27), (27, 29), (27, 31),
    (R_HIP, 26), (26, 28), (28, 30), (28, 32),
    (L_HIP, L_SH), (L_SH, 13), (13, 15),
    (R_HIP, R_SH), (R_SH, 14), (14, 16),
]
LIMB_BONES = [(23, 25), (25, 27), (24, 26), (26, 28), (11, 13), (13, 15), (12, 14), (14, 16)]
DRAW_BONES = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
              (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32), (27, 31), (28, 32)]


# ----------------------------------------------------------------------------- loading
def load(name):
    d = np.load(DATA / f"{name}.npz")
    return dict(world=d["world"], image=d["image"], vis=d["vis"], fps=float(d["fps"]), size=d["size"])


def provided_input(world):
    """What the reference loader (p1_2_post_processing.load_raw_keypoints) produces:
    frames without detection are simply missing -> the sequence is shorter and time jumps."""
    keep = ~np.isnan(world[:, 0, 0])
    return world[keep], np.where(keep)[0]


# ----------------------------------------------------------------------------- provided method
def provided_height_correction(raw_seq):
    """Exact copy of create_height_corrected_target() in scripts/p1_2_post_processing.py
    (imported there it would also start the viser server, so the 6 lines are repeated here)."""
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


# ----------------------------------------------------------------------------- bonus steps
def fill_gaps(x):
    """Cubic-spline interpolation over NaN frames (per joint / coordinate). x: (T, ...)"""
    x = x.copy()
    flat = x.reshape(len(x), -1)
    t = np.arange(len(x))
    ok = ~np.isnan(flat[:, 0])
    if ok.all():
        return x
    flat[~ok] = CubicSpline(t[ok], flat[ok], axis=0)(t[~ok])
    return flat.reshape(x.shape)


def remove_spikes(x, win=7, k=4.0, min_dev=0.04):
    """Hampel-style filter: a joint whose distance from its running median is > k*MAD (and > min_dev m)
    is treated as a tracking glitch, removed and re-interpolated. Returns (clean, mask (T,J))."""
    med = median_filter(x, size=(win, 1, 1), mode="nearest")
    dev = np.linalg.norm(x - med, axis=-1)                      # (T, J)
    mad = np.median(np.abs(dev - np.median(dev, 0)), 0) * 1.4826 + 1e-6
    bad = (dev > np.median(dev, 0) + k * mad) & (dev > min_dev)
    out = x.copy()
    t = np.arange(len(x))
    for j in range(x.shape[1]):
        b = bad[:, j]
        if b.any() and (~b).sum() > 3:
            out[b, j] = CubicSpline(t[~b], x[~b, j], axis=0)(t[b])
    return out, bad


def butter_lowpass(x, fps, cutoff=4.0, order=4):
    b, a = butter(order, cutoff / (fps / 2))
    return filtfilt(b, a, x, axis=0, padtype="odd", padlen=min(3 * max(len(a), len(b)), len(x) - 1))


def savgol(x, fps, window=9, poly=3):
    return savgol_filter(x, window, poly, axis=0, mode="interp")


def one_euro(x, fps, min_cutoff=1.0, beta=0.5, d_cutoff=1.0):
    """Causal One-Euro filter (Casiez et al. 2012), applied per joint/coordinate."""
    def alpha(c):
        tau = 1.0 / (2 * np.pi * c)
        return 1.0 / (1.0 + tau * fps)
    out = np.empty_like(x)
    out[0] = x[0]
    dx = np.zeros_like(x[0])
    for t in range(1, len(x)):
        d = (x[t] - out[t - 1]) * fps
        dx = dx + alpha(d_cutoff) * (d - dx)
        a = alpha(min_cutoff + beta * np.abs(dx))
        out[t] = out[t - 1] + a * (x[t] - out[t - 1])
    return out


def fix_bone_lengths(x):
    """Keep every bone direction, but force its length to the sequence median (forward kinematics from the hips)."""
    out = x.copy()
    for p, c in BONES:  # BONES is ordered parent-before-child
        L = np.median(np.linalg.norm(x[:, c] - x[:, p], axis=1))
        d = x[:, c] - x[:, p]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        shift = out[:, p] + L * d - x[:, c]
        out[:, c] = x[:, c] + shift
        # hands follow the wrist, face follows the shoulders
        if c in (15, 16):
            for h in ((17, 19, 21) if c == 15 else (18, 20, 22)):
                out[:, h] = x[:, h] + shift
    neck_shift = (out[:, L_SH] + out[:, R_SH] - x[:, L_SH] - x[:, R_SH]) / 2
    out[:, :11] = x[:, :11] + neck_shift[:, None]
    return out


def root_height_from_image(image, world, fps, slow_window_s=3.0):
    """Vertical root (hip-centre) motion that the hip-centred world landmarks cannot contain.
    Image hip displacement (px) -> metres using the torso length as a ruler (px/m)."""
    hip_px = (image[:, L_HIP] + image[:, R_HIP]) / 2
    sh_px = (image[:, L_SH] + image[:, R_SH]) / 2
    torso_px = np.linalg.norm(sh_px - hip_px, axis=1)
    torso_m = np.linalg.norm((world[:, L_SH] + world[:, R_SH]) / 2 - (world[:, L_HIP] + world[:, R_HIP]) / 2, axis=1)
    win = int(slow_window_s * fps) | 1
    px_per_m = median_filter(torso_px / torso_m, size=win, mode="nearest")   # changes slowly (depth only)
    return -(hip_px[:, 1] - np.median(hip_px[:, 1])) / px_per_m, px_per_m


def clearance_from_image(image, px_per_m, fps, window_s=2.0, pct=95):
    """How far the lowest body point is above the floor, measured in the video.
    floor line (px) = slowly varying low envelope of the lowest image point (rolling 95th pct of max-y, 2 s),
    so it follows the person moving towards / away from the camera but not jumps (< 0.5 s)."""
    low_px = image[:, :, 1].max(1)                                     # image y grows downwards
    win = int(window_s * fps) | 1
    pad = np.pad(low_px, win // 2, mode="edge")
    floor_px = np.array([np.percentile(pad[i:i + win], pct) for i in range(len(low_px))])
    floor_px = uniform_filter1d(floor_px, win, mode="nearest")
    return np.clip((floor_px - low_px) / px_per_m, 0, None), floor_px


def gate_by_visibility(clearance, image, vis, fps, min_vis=0.5):
    """Trust the video measurement only where the lowest body point is actually visible
    (e.g. feet hidden under a long skirt -> fall back to 'on the floor', like the provided method)."""
    lowest = image[:, :, 1].argmax(1)
    v = vis[np.arange(len(vis)), lowest]
    v = uniform_filter1d(v, 5, mode="nearest")
    w = np.clip((v - min_vis) / 0.2, 0, 1)                              # soft gate 0.5 .. 0.7
    return clearance * w, w


def ground_with_clearance(x, clearance, fps=24.0, snap_cm=3.0):
    """Ours: like the provided method the lowest joint is used as the reference, but
       * every joint is a candidate (knees / hands touch the floor when kneeling or lying)
       * the lowest joint is placed at the clearance measured in the video instead of always at 0
         -> jumps / flight phases survive
       * no clamp -> no joint is flattened onto the floor, bone lengths stay intact."""
    y = x.copy()
    low = y[:, :, 1].min(1)
    c = np.where(clearance < snap_cm / 100, 0.0, clearance)          # contact -> exactly on the floor
    # the lowest joint can switch (left/right foot), which makes a kink -> smooth the vertical offset itself
    offset = butter_lowpass(c - low, fps, cutoff=5.0)
    y[:, :, 1] += offset[:, None]
    return y, clearance < snap_cm / 100


def contact_aware_ground(x, root_y, fps, window_s=2.0, pct=5, snap_cm=3.0):
    """Ours: put the root back, then define the floor ONCE per time-window instead of per frame.
      1. absolute pose = hip-centred pose + recovered root height
      2. lowest joint (any joint: feet, knees or hands may touch the floor) per frame -> L(t)
      3. floor(t) = slowly varying low envelope of L(t) (rolling 5th percentile, 2 s) -> removes camera/depth
         drift but keeps fast events such as jumps (< 0.5 s)
      4. small soft snap: when the lowest joint is within 3 cm of the floor it is treated as a contact and
         the residual is removed with a smooth correction (no hard clamp, no bone distortion)."""
    y = x.copy()
    y[:, :, 1] += root_y[:, None]
    low = y[:, :, 1].min(1)
    win = int(window_s * fps) | 1
    pad = np.pad(low, win // 2, mode="edge")
    floor = np.array([np.percentile(pad[i:i + win], pct) for i in range(len(low))])
    floor = uniform_filter1d(floor, win, mode="nearest")
    y[:, :, 1] -= floor[:, None]
    low = y[:, :, 1].min(1)
    contact = low < snap_cm / 100
    corr = np.where(contact, low, np.minimum(low, 0))         # pull contacts onto the floor, lift penetrations
    corr = uniform_filter1d(corr, 3, mode="nearest")
    y[:, :, 1] -= corr[:, None]
    return y, contact, floor


def ours(d, smoother="butter"):
    """Full bonus pipeline. Returns dict of every intermediate stage."""
    fps = d["fps"]
    st = {}
    w = fill_gaps(d["world"]); img = fill_gaps(d["image"])
    st["gap_filled"] = w
    w, spikes = remove_spikes(w)
    st["despiked"], st["spike_mask"] = w, spikes
    w = fix_bone_lengths(w)          # before smoothing: on noisy data a foreshortened bone has a noisy direction,
    st["bones_fixed"] = w            # smoothing afterwards removes that noise (bones then stay within ~1-2 %)
    w = {"butter": butter_lowpass, "savgol": savgol, "oneeuro": one_euro}[smoother](w, fps)
    st["smoothed"] = w
    img = butter_lowpass(remove_spikes(np.dstack([img, np.zeros(img.shape[:2])]))[0][..., :2], fps)
    _, ppm = root_height_from_image(img, w, fps)
    clr, floor_px = clearance_from_image(img, ppm, fps)
    st["clearance_raw"] = clr
    clr, gate = gate_by_visibility(clr, img, fill_gaps(np.where(np.isnan(d["world"][:, :, 0]), np.nan, d["vis"])), fps)
    st["clearance"], st["gate"], st["px_per_m"], st["floor_px"] = clr, gate, ppm, floor_px
    final, contact = ground_with_clearance(w, clr, fps)
    st["final"], st["contact"] = final, contact
    return st


# ----------------------------------------------------------------------------- metrics
def joint_speed(x, fps):
    return np.linalg.norm(np.diff(x, axis=0), axis=-1) * fps          # (T-1, J) m/s


def jitter(x, fps, joints=None):
    """Mean acceleration magnitude (m/s^2) - high-frequency shaking. Lower = smoother."""
    j = slice(None) if joints is None else joints
    a = np.diff(x[:, j], n=2, axis=0) * fps ** 2
    return float(np.nanmean(np.linalg.norm(a, axis=-1)))


def bone_cv(x):
    """Mean coefficient of variation of the 8 limb bone lengths (%). 0 = rigid bones."""
    cvs = []
    for p, c in LIMB_BONES:
        L = np.linalg.norm(x[:, c] - x[:, p], axis=1)
        cvs.append(np.nanstd(L) / np.nanmean(L))
    return float(np.mean(cvs) * 100)


def glitch_frames(x, thr=0.10):
    """Frames where some joint 'pops': it leaves the line between its neighbours by > 10 cm
    (|x[t-1] - 2x[t] + x[t+1]| / 2 > 0.10 m, i.e. acceleration > 115 m/s^2 at 24 fps - not reachable by a human limb)."""
    d2 = np.linalg.norm(x[:-2] - 2 * x[1:-1] + x[2:], axis=-1) / 2
    return int((np.nan_to_num(d2).max(1) > thr).sum())


def hf_noise(sig, fps, cutoff=8.0):
    """RMS (mm) of the content above 8 Hz - human motion is mostly < 6 Hz, so this is tracking noise."""
    b, a = butter(4, cutoff / (fps / 2), btype="high")
    return float(np.sqrt(np.mean(filtfilt(b, a, sig, axis=0) ** 2)) * 1000)


def metrics(x, fps, n_missing=0, clamped=None):
    low = np.nanmin(x[:, :, 1], axis=1)
    hip_y = (x[:, L_HIP, 1] + x[:, R_HIP, 1]) / 2
    return {
        "missing frames": n_missing,
        "glitch frames (>10cm pop)": glitch_frames(x),
        "jitter all joints (m/s^2)": jitter(x, fps),
        "noise >8Hz all joints (mm)": hf_noise(x.reshape(len(x), -1), fps),
        "hip vertical noise >8Hz (mm)": hf_noise(hip_y, fps),
        "bone length CV (%)": bone_cv(x),
        "lowest joint |height| median (cm)": float(np.nanmedian(np.abs(low)) * 100),
        "below floor >2cm (% frames)": float(np.mean(low < -0.02) * 100),
        "hip height range (cm)": float((np.nanpercentile(hip_y, 98) - np.nanpercentile(hip_y, 2)) * 100),
        "airborne frames (lowest >3cm, %)": float(np.mean(low > 0.03) * 100),
        "clamped joint values": int(clamped) if clamped is not None else 0,
    }
