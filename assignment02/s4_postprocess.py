"""4단계: 수업 방법과 개선 방법 적용. 결과는 results/ (npy, Unity CSV, metrics.json)"""
import json

import numpy as np
import pandas as pd

import motionlib as m


def export_unity_csv(motion, path):
    """참고 코드 export_unity_csv()와 같은 형식으로 저장."""
    T, J, _ = motion.shape
    df = pd.DataFrame({"frame": np.repeat(np.arange(T), J), "landmark": np.tile(np.arange(J), T),
                       "x": motion[..., 0].ravel(), "y": motion[..., 1].ravel(), "z": motion[..., 2].ravel(),
                       "visibility": 1.0})
    df.to_csv(path, index=False)


# 클립 하나 처리하고 지표 계산
def run(name, min_vis=None):
    d = m.load(name)
    fps = d["fps"]
    n_missing = int(np.isnan(d["world_plain"][:, 0, 0]).sum())

    raw, kept = m.provided_input(d["world_plain"])  # 수업 코드처럼 놓친 프레임은 빼고 시작
    # clamp에 잘리는 값 세기
    pre = raw.copy()
    pre[:, :, 1] -= np.minimum(pre[:, 31, 1], pre[:, 32, 1])[:, None]
    clamped = int((pre[:, :, 1] < 0).sum())                 # 0으로 잘리는 값 개수
    provided = m.provided_height_correction(raw)
    st = m.ours(d, min_vis=min_vis)  # 개선 방법

    # 결과 저장
    np.save(m.RESULTS / f"{name}_raw.npy", raw)
    np.save(m.RESULTS / f"{name}_provided.npy", provided)
    np.save(m.RESULTS / f"{name}_ours.npy", st["final"])
    np.savez(m.RESULTS / f"{name}_ours_stages.npz", **{k: v for k, v in st.items()}, kept=kept)
    export_unity_csv(provided, m.RESULTS / f"{name}_provided_unity.csv")
    export_unity_csv(st["final"], m.RESULTS / f"{name}_ours_unity.csv")

    lost_mask = np.isnan(d["world_plain"][:, 0, 0])
    # 정답 없이 계산하는 지표 (raw, 수업 방법은 연속 프레임만 사용)
    res = {
        "fps": fps, "frames_video": len(d["world"]), "frames_provided": len(raw), "missing": n_missing,
        "rescued_plain": int((d["rescue_via"] == 1).sum()), "rescued_rotated": int((d["rescue_via"] == 2).sum()),
        "rescued_total": int(d["rescued"].sum()), "gap_filled": int(lost_mask.sum() - d["rescued"].sum()),
        "spike_values_replaced": int(st["spike_mask"].sum()),
        "contact_frames_pct": float(st["contact"].mean() * 100),
        "raw": m.metrics(raw, fps, n_missing, idx=kept),
        "provided": m.metrics(provided, fps, n_missing, clamped, idx=kept),
        "ours": m.metrics(st["final"], fps, 0),
    }
    res["frames_with_pose_pct"] = {"raw": 100 * len(kept) / len(d["world_plain"]), "provided": 100 * len(kept) / len(d["world_plain"]),
                                   "ours": 100 * float((~np.isnan(st["final"][:, 0, 0])).mean())}
    if "gt" in d:
        # 정답 비교: 세 방법 모두 트래커가 찾은 같은 프레임에서 채점
        lost = np.setdiff1d(np.arange(len(d["gt"])), kept)
        res["upside_down_frames"] = int(d["inverted"].sum())
        res["gt"] = {"raw": m.gt_metrics(raw, d, kept), "provided": m.gt_metrics(provided, d, kept),
                     "ours": m.gt_metrics(st["final"][kept], d, kept)}
        if len(lost):
            # 개선 방법에만 있는 프레임(트래커가 놓친 프레임)은 따로 채점. 회전은 위와 같은 것 사용
            R = m.pose_rotation(st["final"][kept], d, kept)
            res["gt_recovered"] = m.gt_metrics(st["final"][lost], d, lost, R=R)
            for lab, sel in (("redetected", d["rescued"][lost]), ("interpolated", ~d["rescued"][lost])):
                if sel.any():
                    res[f"gt_recovered_{lab}"] = {"frames": int(sel.sum()), "pose error MPJPE (cm)":
                                                  m.gt_metrics(st["final"][lost[sel]], d, lost[sel], R=R)["pose error MPJPE (cm)"]}
        res["gt_hip"] = ((d["gt"][:, 23, 1] + d["gt"][:, 24, 1]) / 2).tolist()
    return res


def summarise(out, names):
    """평가 영상 전체의 평균, 표준편차, 개선 방법이 더 나은 영상 수."""
    keys = list(out[names[0]]["gt"]["raw"])
    summ = {"clips": names, "n": len(names)}
    for k in keys:
        row = {}
        for s in ("raw", "provided", "ours"):
            v = np.array([out[n]["gt"][s][k] for n in names], float)
            row[s] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "n": int((~np.isnan(v)).sum())}
        a = np.array([out[n]["gt"]["ours"][k] for n in names], float)
        b = np.array([out[n]["gt"]["provided"][k] for n in names], float)
        ok = ~np.isnan(a) & ~np.isnan(b)
        row["ours_better_than_provided"] = f"{int((a[ok] < b[ok] - 1e-9).sum())}/{int(ok.sum())}"
        summ[k] = row
    rec = [out[n]["gt_recovered"]["pose error MPJPE (cm)"] for n in names if "gt_recovered" in out[n]]
    summ["recovered_frames"] = {"clips_with_lost_frames": len(rec), "pose_error_mean": float(np.mean(rec)) if rec else None,
                                "frames_total": int(sum(out[n]["missing"] for n in names))}
    return summ


if __name__ == "__main__":
    # 평가 영상과 실제 영상 전부 처리
    out = {n: run(n) for n in m.TEST + list(m.REAL) if (m.DATA / f"{n}.npz").exists()}
    out["_summary"] = summarise(out, [n for n in m.TEST if n in out])
    out["_params"] = m.PARAMS
    json.dump(out, open(m.RESULTS / "metrics.json", "w"), indent=2)
    for n, r in out.items():
        if n.startswith("_"):
            continue
        print(f"\n== {n}: {r['frames_video']} frames, missing {r['missing']}, found again {r['rescued_total']} (plain {r['rescued_plain']}, rotated {r['rescued_rotated']})")
        if "gt" in r:
            print(f"{'vs ground truth (same frames)':42s}{'raw':>9s}{'provided':>9s}{'ours':>9s}")
            for k in r["gt"]["raw"]:
                print(f"{k:42s}" + "".join(f"{r['gt'][s][k]:9.1f}" for s in ("raw", "provided", "ours")))
        else:
            for k in r["raw"]:
                print(f"{k:42s}" + "".join(f"{r[s][k]:9.2f}" for s in ("raw", "provided", "ours")))
    s = out["_summary"]
    print(f"\n== summary over {s['n']} evaluation videos: mean (std), ours < provided")
    for k, row in s.items():
        if isinstance(row, dict) and "raw" in row:
            print(f"{k:42s}" + "".join(f"{row[t]['mean']:7.1f} ({row[t]['std']:4.1f})" for t in ("raw", "provided", "ours"))
                  + f"   {row['ours_better_than_provided']}")
