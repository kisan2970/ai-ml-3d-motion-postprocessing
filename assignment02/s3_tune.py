"""3단계: DEV 클립으로 파라미터 고르기. 결과는 results/tuning.json, results/params.json

평가 영상은 쓰지 않는다. 스무딩 차단 주파수, visibility 게이트, 필터 종류를 비교하고
단계를 하나씩 빼 보는 실험(ablation)도 여기서 한다.
"""
import json

import numpy as np

import motionlib as m

CUTOFFS = [1, 1.5, 2, 3, 4, 6, 8, 10]          # 24 fps라서 최대 12 Hz
GATES = [0.0, 0.3, 0.5]


def motion_band(name, energy=0.99):
    """정답 관절 움직임 에너지의 energy(99 %)가 들어가는 주파수 (Hz)."""
    d = m.load(name)
    A = m._hip_centred(d["gt"]).reshape(len(d["gt"]), -1)
    A = A - A.mean(0)
    P = (np.abs(np.fft.rfft(A * np.hanning(len(A))[:, None], axis=0)) ** 2).sum(1)
    f = np.fft.rfftfreq(len(A), 1 / d["fps"])
    return float(f[np.searchsorted(np.cumsum(P) / P.sum(), energy)])


def filter_distortion(name, cutoff):
    """깨끗한 정답에 같은 필터를 걸었을 때 바뀌는 정도 (cm)."""
    d = m.load(name)
    A = m._hip_centred(d["gt"])
    return float(np.linalg.norm(m.butter_lowpass(A, d["fps"], cutoff) - A, axis=-1).mean() * 100)


# 여러 클립에 개선 방법을 돌리고 정답 대비 오차 평균 내기
def evaluate(names, rescue="both", **kw):
    per = {}
    for n in names:
        d = m.load(n, rescue=rescue)
        per[n] = m.gt_metrics(m.ours(d, **kw)["final"], d)
    mean = {k: float(np.nanmean([p[k] for p in per.values()])) for k in next(iter(per.values()))}
    return dict(score=float(np.mean([m.score(p) for p in per.values()])), mean=mean, per=per)


if __name__ == "__main__":
    dev = list(m.DEV)
    out = {"dev": dev, "cutoff": {}, "gate": {}, "smoother": {}}
    # 1) 차단 주파수 바꿔 보기
    for c in CUTOFFS:
        out["cutoff"][c] = evaluate(dev, cutoff=c, min_vis=0.0)
        r = out["cutoff"][c]
        print(f"cutoff {c:4.0f} Hz  score {r['score']:5.2f}  pose {r['mean']['pose error MPJPE (cm)']:5.1f}  "
              f"acc {r['mean']['acceleration error (m/s^2)']:5.1f}")
    out["band99"] = {n: motion_band(n) for n in list(m.DEV) + list(m.VIDEOS)}     # 평가 클립은 참고로만
    need = max(out["band99"][n] for n in dev)
    best_c = min(c for c in CUTOFFS if c >= need)  # DEV 정답 99 % 대역보다 큰 값 중 가장 작은 것
    print("99 % energy band:", {k: round(v, 2) for k, v in out["band99"].items()}, "-> cutoff", best_c)
    # 2) visibility 게이트
    for g in GATES:
        out["gate"][g] = evaluate(dev, cutoff=best_c, min_vis=g)
        r = out["gate"][g]
        print(f"gate {g:.1f}  score {r['score']:5.2f}  hip {r['mean']['hip height error (cm)']:5.1f}  "
              f"lowest {r['mean']['lowest joint height error (cm)']:5.1f}")
    best_g = min(GATES, key=lambda g: out["gate"][g]["score"])
    # 3) 필터 종류 비교
    for s in ("none", "butter", "savgol", "oneeuro"):
        out["smoother"][s] = evaluate(dev, smoother=s, cutoff=best_c, min_vis=best_g)
    print({s: round(r["score"], 2) for s, r in out["smoother"].items()})

    # 4) 단계를 하나씩 빼 보기
    base = dict(cutoff=best_c, min_vis=best_g)
    abl = {"all steps": evaluate(dev, **base),
           "- second pass": evaluate(dev, rescue="none", **base),
           "second pass: plain only": evaluate(dev, rescue="plain", **base),
           "second pass: rotated only": evaluate(dev, rescue="rotated", **base),
           "- despike": evaluate(dev, despike=False, **base),
           "- bone fix": evaluate(dev, bones=False, **base),
           "- smoothing": evaluate(dev, smoother="none", min_vis=best_g),
           "- image clearance": evaluate(dev, clearance=False, **base),
           "+ left/right fix": evaluate(dev, lr_fix=True, **base)}
    out["ablation"] = abl
    for k, r in abl.items():
        print(f"{k:26s} score {r['score']:5.2f}  pose {r['mean']['pose error MPJPE (cm)']:5.2f}  "
              f"hip {r['mean']['hip height error (cm)']:5.2f}  hip upside-down {r['mean']['hip height error, upside-down (cm)']:5.2f}  "
              f"L/R swapped {r['mean']['left/right swapped (% frames)']:5.1f}%")
    # 필터가 깨끗한 정답을 얼마나 바꾸는지
    out["filter_distortion_cm"] = {n: filter_distortion(n, best_c) for n in list(m.DEV) + list(m.VIDEOS)}
    print("filter distortion on clean truth (cm):", {k: round(v, 2) for k, v in out["filter_distortion_cm"].items()})
    # 좌우 재표기는 DEV 자세 오차가 0.5 cm 넘게 줄 때만 채택
    gain = abl["all steps"]["mean"]["pose error MPJPE (cm)"] - abl["+ left/right fix"]["mean"]["pose error MPJPE (cm)"]
    out["chosen"] = {"cutoff": best_c, "min_vis": best_g, "lr_fix": bool(gain > 0.5), "lr_fix_gain_cm": float(gain)}
    json.dump(out, open(m.RESULTS / "tuning.json", "w"), indent=1)
    json.dump({k: v for k, v in out["chosen"].items() if k in ("cutoff", "min_vis", "lr_fix")},
              open(m.RESULTS / "params.json", "w"), indent=1)
    print("chosen", out["chosen"])
