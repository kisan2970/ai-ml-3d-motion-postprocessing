"""README.md의 결과 표를 results/*.json 값으로 채운다 (<!-- results:... --> 표시 사이)."""
import json
import re

import motionlib as m

M = json.load(open(m.RESULTS / "metrics.json"))
T = json.load(open(m.RESULTS / "tuning.json"))
P = json.load(open(m.RESULTS / "problems.json"))
S = M["_summary"]

# 표에 넣을 지표 (README에 쓰는 이름, json 키)
ROWS = [("hip height error (cm)", "hip height error (cm)"),
        ("… upside-down (cm)", "hip height error, upside-down (cm)"),
        ("lowest joint height error (cm)", "lowest joint height error (cm)"),
        ("pose error MPJPE (cm)", "pose error MPJPE (cm)"),
        ("left/right swapped (% frames)", "left/right swapped (% frames)"),
        ("bone length error (cm)", "bone length error (cm)"),
        ("acceleration error (m/s²)", "acceleration error (m/s^2)"),
        ("frames below floor >2 cm (%)", "below floor >2cm (% frames)")]


def f(v, d=1):
    return "–" if v is None or v != v else f"{v:.{d}f}"


# 가장 작은 값은 굵게
def bold_min(vals):
    best = min(v for v in vals if v == v)
    return [f"**{f(v)}**" if v == best else f(v) for v in vals]


# 보고서 영상 2개 표
def main_table():
    head = "| metric | CW raw | CW provided | CW improved | BF raw | BF provided | BF improved |\n|---|---|---|---|---|---|---|\n"
    lines = []
    fr = [M[n]["frames_with_pose_pct"][s] for n in ("acro_cartwheel", "acro_backflip") for s in ("raw", "provided", "ours")]
    lines.append("| frames with a pose (%) | " + " | ".join(f(v, 0) for v in fr) + " |")
    for lab, k in ROWS:
        cells = []
        for n in ("acro_cartwheel", "acro_backflip"):
            cells += bold_min([M[n]["gt"][s][k] for s in ("raw", "provided", "ours")])
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    rec = [M[n].get("gt_recovered", {}).get("pose error MPJPE (cm)") for n in ("acro_cartwheel", "acro_backflip")]
    rd = sum(M[n].get("gt_recovered_redetected", {}).get("frames", 0) for n in m.TEST)
    ip = sum(M[n].get("gt_recovered_interpolated", {}).get("frames", 0) for n in m.TEST)
    note = (f"\n\n모든 방법을 트래커가 찾은 같은 프레임에서 채점했다(굵게 = 최선). 트래커가 놓쳐서 개선 방법만 가진 프레임의 자세 오차는 "
            f"같은 클립 회전으로 계산해 옆돌기 {f(rec[0])} cm, 백플립 {f(rec[1])} cm다. 평가 영상 12개에서 이런 프레임 "
            f"{rd + ip}개 중 {rd}개는 두 번째 검출로 다시 찾았고 {ip}개는 보간으로 채웠다.")
    return head + "\n".join(lines) + note


# 평가 영상 12개 평균 표
def summary_table():
    head = (f"| metric (mean ± std over {S['n']} videos) | raw | provided | improved | improved < provided |\n"
            "|---|---|---|---|---|\n")
    lines = []
    for lab, k in ROWS:
        r = S[k]
        vals = [r[s]["mean"] for s in ("raw", "provided", "ours")]
        best = min(vals)
        cells = [(f"**{f(r[s]['mean'])} ± {f(r[s]['std'])}**" if r[s]["mean"] == best else f"{f(r[s]['mean'])} ± {f(r[s]['std'])}")
                 for s in ("raw", "provided", "ours")]
        nv = r["ours"]["n"]
        note = f" ({nv} videos with upside-down frames)" if nv < S["n"] else ""
        lines.append(f"| {lab}{note} | " + " | ".join(cells) + f" | {r['ours_better_than_provided']} |")
    return head + "\n".join(lines)


# 실제 영상 표
def real_table():
    head = ("| clip | camera | frames | lost by tracker | found again (plain / 180°) | >10 cm pops raw → improved | jitter raw → improved (m/s²) "
            "| bone CV raw → improved (%) | values clamped (provided) | lowest joint, median (improved, cm) |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for n, lab in m.REAL.items():
        if n not in M:
            continue
        r = M[n]
        cam = "fixed" if "_nm_" in m.HMDB_FILES[n] else "moving"
        lines.append(f"| {lab} | {cam} | {r['frames_video']} | {r['missing']} | {r['rescued_total']} ({r['rescued_plain']} / {r['rescued_rotated']}) |"
                     f"{r['raw']['glitch frames (>10cm pop)']} → {r['ours']['glitch frames (>10cm pop)']} | "
                     f"{f(r['raw']['jitter all joints (m/s^2)'])} → {f(r['ours']['jitter all joints (m/s^2)'])} | "
                     f"{f(r['raw']['bone length CV (%)'])} → {f(r['ours']['bone length CV (%)'])} | "
                     f"{r['provided']['clamped joint values']} | {f(r['ours']['lowest joint |height| median (cm)'])} |")
    note = ("\n\n튐(>10 cm)과 jitter는 원래 영상에서 연속한 세 프레임만으로 계산했다(raw에서 빠진 프레임을 건너뛰어 잇지 않음). "
            "10 cm 기준은 아주 빠른 실제 동작에서도 넘을 수 있어(백플립 정답도 넘는다) 오류의 신호로만 읽는다. 카메라가 고정된 물구나무에서는 최저 관절(손)이 바닥에 붙어 있지만, 카메라가 사람을 따라 움직인 두 영상에서는 영상 속 바닥선 "
            "추정이 흔들려 최저 관절이 바닥에서 떠 있다. 바닥 높이 측정은 고정 카메라를 가정한다(한계).")
    return head + "\n".join(lines) + note


# 파라미터 선택 결과 문장
def tuning_text():
    ch, ab = T["chosen"], {k: v["mean"] for k, v in T["ablation"].items()}
    inc = lambda k, mt: (ab[k][mt] / ab["all steps"][mt] - 1) * 100
    band = max(T["band99"][n] for n in T["dev"])
    HU = "hip height error, upside-down (cm)"
    fd = T["filter_distortion_cm"]
    return "\n".join([
        f"- 차단 주파수: DEV 정답에서 관절 운동 에너지의 99 %가 {band:.1f} Hz 아래 → **{ch['cutoff']:g} Hz**. "
        f"양방향 Butterworth는 차단 주파수에서 진폭을 절반으로 줄이므로 실제 동작도 조금 깎는다: 깨끗한 정답에 같은 필터를 걸면 "
        f"DEV에서 {min(fd[n] for n in T['dev']):.1f}~{max(fd[n] for n in T['dev']):.1f} cm, 빠른 백플립(평가 클립)에서 "
        f"{fd['acro_backflip']:.1f} cm 움직인다. Savitzky-Golay는 DEV 자세 오차가 비슷하지만 가속도 오차가 더 커서 Butterworth를 썼다.",
        f"- 가시도 게이트: **{'끔' if ch['min_vis'] == 0 else ch['min_vis']}** (DEV 골반 높이 오차: "
        + ", ".join(f"{'끔' if float(g) == 0 else g} {T['gate'][g]['mean']['hip height error (cm)']:.1f} cm" for g in sorted(T['gate'], key=float)) + ")",
        f"- 한 단계씩 빼기(DEV): 영상 이격 측정(최저 관절을 바닥에 붙이기만 함) → 뒤집힌 구간 골반 오차 "
        f"{ab['all steps'][HU]:.1f} → {ab['- image clearance'][HU]:.1f} cm, 스무딩 → 가속도 오차 +{inc('- smoothing', 'acceleration error (m/s^2)'):.0f} %, "
        f"뼈 고정 → 뼈 길이 오차 +{inc('- bone fix', 'bone length error (cm)'):.0f} %, "
        f"despike → 가속도 오차 +{inc('- despike', 'acceleration error (m/s^2)'):.0f} %, "
        f"두 번째 검출 → 뒤집힌 구간 골반 오차 {ab['all steps'][HU]:.1f} → {ab['- second pass'][HU]:.1f} cm "
        f"(그대로만 {ab['second pass: plain only'][HU]:.1f}, 180°만 {ab['second pass: rotated only'][HU]:.1f} cm)",
        f"- 좌우 재표기(시험): DEV 자세 오차 {ab['all steps']['pose error MPJPE (cm)']:.2f} → "
        f"{ab['+ left/right fix']['pose error MPJPE (cm)']:.2f} cm (개선 {ch['lr_fix_gain_cm']:.2f} cm) → "
        f"**{'채택' if ch['lr_fix'] else '미채택'}**"])


# 문제점 요약 문장
def problems_text():
    e, mr = P["eval_videos"], P["mirror"]
    return (f"평가 영상 {e['n']}개(프레임의 {e['upside_down_frames_pct']:.0f} %가 뒤집힌 자세)에서 raw 출력은 바로 선 프레임의 "
            f"{e['missing_upright_pct']:.1f} %, 뒤집힌 프레임의 {e['missing_upside_pct']:.1f} %를 놓치고, 좌우를 바로 선 프레임의 "
            f"{e['lr_swapped_upright_pct']:.0f} %, 뒤집힌 프레임의 {e['lr_swapped_upside_pct']:.0f} %에서 뒤바꾼다. 팔다리 길이 변동계수 "
            f"{e['bone_cv_pct']:.0f} %. 거울상을 바로잡으면 렌더 클립 {mr['clips']}개 중 {mr['lower_when_fixed']}개에서 자세 오차가 "
            f"줄었다(평균 {mr['mean_gain_cm']:.1f} cm, 최대 {mr['max_gain_cm']:.0f} cm).")


# 표시 사이 내용을 새로 만든 표로 바꿈
blocks = {"main": main_table(), "summary": summary_table(), "real": real_table(), "tuning": tuning_text(),
          "problems": problems_text()}
text = open(m.HERE / "README.md", encoding="utf-8").read()
for k, v in blocks.items():
    text, n = re.subn(rf"(<!-- results:{k} -->\n).*?(<!-- /results:{k} -->)", lambda mt: mt.group(1) + v + "\n" + mt.group(2),
                      text, flags=re.S)
    print(k, "updated" if n else "MARKER MISSING")
open(m.HERE / "README.md", "w", encoding="utf-8").write(text)
