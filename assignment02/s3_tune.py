"""Step 3a - choose the post-processing parameters on separate DEV clips (never on the reported videos).

The DEV clips are other CMU motions rendered the same way (other subjects / other tricks / other mannequin colour),
so the ground truth can be used to pick parameters without touching the two report videos.

  * smoothing cutoff: the pose error hardly depends on it (it is dominated by BlazePose's own error) and the
    acceleration error keeps falling the lower the cutoff, so neither can pick it alone. Rule: keep the frequency
    band of the TRUE motion -> cutoff = the frequency below which 99 % of the true joint-motion energy lies,
    taken over the DEV clips (and rounded up to the sweep grid).
  * smoothing filter (Butterworth, Savitzky-Golay, One-Euro, none)
  * visibility gate of the ground step (0 = off, 0.3, 0.5)
  * ablation: what each step adds (180-degree pass, despike, bone-length fix, smoothing, gate)

Outputs: results/tuning.json, results/params.json (read by motionlib.ours)
"""
import json

import numpy as np

import motionlib as m

CUTOFFS = [1, 1.5, 2, 3, 4, 6, 8, 10]          # Nyquist = 12 Hz at 24 fps
GATES = [0.0, 0.3, 0.5]


def motion_band(name, energy=0.99):
    """Frequency (Hz) below which `energy` of the true hip-centred joint motion lies."""
    d = m.load(name)
    A = m._hip_centred(d["gt"]).reshape(len(d["gt"]), -1)
    A = A - A.mean(0)
    P = (np.abs(np.fft.rfft(A * np.hanning(len(A))[:, None], axis=0)) ** 2).sum(1)
    f = np.fft.rfftfreq(len(A), 1 / d["fps"])
    return float(f[np.searchsorted(np.cumsum(P) / P.sum(), energy)])


def evaluate(names, rescue=True, **kw):
    per = {}
    for n in names:
        d = m.load(n, rescue=rescue)
        per[n] = m.gt_metrics(m.ours(d, **kw)["final"], d)
    mean = {k: float(np.nanmean([p[k] for p in per.values()])) for k in next(iter(per.values()))}
    return dict(score=float(np.mean([m.score(p) for p in per.values()])), mean=mean, per=per)


if __name__ == "__main__":
    dev = list(m.DEV)
    out = {"dev": dev, "cutoff": {}, "gate": {}, "smoother": {}}
    for c in CUTOFFS:
        out["cutoff"][c] = evaluate(dev, cutoff=c, min_vis=0.0)
        r = out["cutoff"][c]
        print(f"cutoff {c:4.0f} Hz  score {r['score']:5.2f}  pose {r['mean']['pose error MPJPE (cm)']:5.1f}  "
              f"acc {r['mean']['acceleration error (m/s^2)']:5.1f}")
    out["band99"] = {n: motion_band(n) for n in list(m.DEV) + list(m.VIDEOS)}     # report clips: info only
    need = max(out["band99"][n] for n in dev)
    best_c = min(c for c in CUTOFFS if c >= need)
    print("99 % energy band:", {k: round(v, 2) for k, v in out["band99"].items()}, "-> cutoff", best_c)
    for g in GATES:
        out["gate"][g] = evaluate(dev, cutoff=best_c, min_vis=g)
        r = out["gate"][g]
        print(f"gate {g:.1f}  score {r['score']:5.2f}  hip {r['mean']['hip height error (cm)']:5.1f}  "
              f"lowest {r['mean']['lowest joint height error (cm)']:5.1f}")
    best_g = min(GATES, key=lambda g: out["gate"][g]["score"])
    for s in ("none", "butter", "savgol", "oneeuro"):
        out["smoother"][s] = evaluate(dev, smoother=s, cutoff=best_c, min_vis=best_g)
    print({s: round(r["score"], 2) for s, r in out["smoother"].items()})

    # ablation on DEV with the chosen parameters: remove one step at a time
    base = dict(cutoff=best_c, min_vis=best_g)
    abl = {"all steps": evaluate(dev, **base),
           "- 180 deg pass": evaluate(dev, rescue=False, **base),
           "- despike": evaluate(dev, despike=False, **base),
           "- bone fix": evaluate(dev, bones=False, **base),
           "- smoothing": evaluate(dev, smoother="none", min_vis=best_g)}
    out["ablation"] = abl
    for k, r in abl.items():
        print(f"{k:16s} score {r['score']:5.2f}")
    out["chosen"] = {"cutoff": best_c, "min_vis": best_g}
    json.dump(out, open(m.RESULTS / "tuning.json", "w"), indent=1)
    json.dump(out["chosen"], open(m.RESULTS / "params.json", "w"), indent=1)
    print("chosen", out["chosen"])
