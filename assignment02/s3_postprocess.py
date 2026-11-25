"""Step 3 - Post-processing.

  provided : scripts/p1_2_post_processing.py  create_height_corrected_target()  (per-frame foot = 0, clamp)
  ours     : gap fill -> spike removal -> Butterworth 4 Hz -> bone-length fix -> video-measured ground clearance

Outputs (results/):
  <name>_raw.npy, <name>_provided.npy, <name>_ours.npy      (T,33,3)
  <name>_provided_unity.csv, <name>_ours_unity.csv          same format as export_unity_csv() in the reference code
  metrics.json
"""
import json

import numpy as np
import pandas as pd

import motionlib as m


def export_unity_csv(motion, path):
    """Same columns as the reference export_unity_csv(): frame, landmark, x, y, z, visibility."""
    T, J, _ = motion.shape
    df = pd.DataFrame({"frame": np.repeat(np.arange(T), J), "landmark": np.tile(np.arange(J), T),
                       "x": motion[..., 0].ravel(), "y": motion[..., 1].ravel(), "z": motion[..., 2].ravel(),
                       "visibility": 1.0})
    df.to_csv(path, index=False)


def run(name):
    d = m.load(name)
    fps = d["fps"]
    n_missing = int(np.isnan(d["world"][:, 0, 0]).sum())

    raw, kept = m.provided_input(d["world"])              # what the reference pipeline sees
    pre = raw.copy()
    pre[:, :, 1] -= np.minimum(pre[:, 31, 1], pre[:, 32, 1])[:, None]
    clamped = int((pre[:, :, 1] < 0).sum())                 # values the clamp will flatten to 0
    provided = m.provided_height_correction(raw)
    st = m.ours(d)

    np.save(m.RESULTS / f"{name}_raw.npy", raw)
    np.save(m.RESULTS / f"{name}_provided.npy", provided)
    np.save(m.RESULTS / f"{name}_ours.npy", st["final"])
    np.savez(m.RESULTS / f"{name}_ours_stages.npz", **{k: v for k, v in st.items()}, kept=kept)
    export_unity_csv(provided, m.RESULTS / f"{name}_provided_unity.csv")
    export_unity_csv(st["final"], m.RESULTS / f"{name}_ours_unity.csv")

    res = {
        "fps": fps, "frames_video": len(d["world"]), "frames_provided": len(raw),
        "spike_values_replaced": int(st["spike_mask"].sum()),
        "contact_frames_pct": float(st["contact"].mean() * 100),
        "raw": m.metrics(raw, fps, n_missing),
        "provided": m.metrics(provided, fps, n_missing, clamped),
        "ours": m.metrics(st["final"], fps, 0),
    }
    return res


if __name__ == "__main__":
    out = {n: run(n) for n in m.VIDEOS}
    json.dump(out, open(m.RESULTS / "metrics.json", "w"), indent=2)
    for n, r in out.items():
        print(f"\n== {n} ({m.VIDEOS[n]}): {r['frames_video']} video frames, provided pipeline keeps {r['frames_provided']}")
        print(f"{'metric':38s}{'raw':>10s}{'provided':>10s}{'ours':>10s}")
        for k in r["raw"]:
            print(f"{k:38s}" + "".join(f"{r[s][k]:10.2f}" for s in ("raw", "provided", "ours")))
