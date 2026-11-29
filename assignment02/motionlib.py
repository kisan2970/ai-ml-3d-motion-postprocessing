"""공통 함수 모음: 데이터 불러오기, 후처리, 평가.

모든 시퀀스는 (프레임 수, 33관절, 3) 모양이고 단위는 m, y축이 위쪽, 골반 중심이 원점.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, filtfilt, savgol_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
RESULTS = HERE / "results"
FIGS = HERE / "figures"
for d in (RESULTS, FIGS):
    d.mkdir(exist_ok=True)

# 렌더링 영상 (CMU 모션캡처라서 정답 관절이 있음)
VIDEOS = {"acro_cartwheel": "Cartwheel", "acro_backflip": "Back flip"}
# DEV: 파라미터 고를 때만 쓰는 클립
DEV = {"dev_cartwheel": "Cartwheel (other subject)", "dev_backroll": "Back roll", "dev_handstand": "Handstand",
       "dev_jumpturn": "Jump turn"}
# 평가용 영상 12개 (동작 4개 x 카메라 각도 3개)
TEST = ["acro_cartwheel", "test_cartwheel_az45", "test_cartwheel_az90", "acro_backflip", "test_backflip_az0",
        "test_backflip_az45", "test_handstand_az0", "test_handstand_az45", "test_handstand_az90",
        "test_jumpturn_az0", "test_jumpturn_az45", "test_jumpturn_az90"]
# 실제 사람 영상 (HMDB51), 정답 없음
REAL = {"real_cartwheel": "Cartwheel (real)", "real_handstand": "Handstand (real)",
        "real_backhandspring": "Back handspring (real)"}
# HMDB51 안에서의 원본 파일 경로
HMDB_FILES = {"real_cartwheel": "cartwheel/Bodenturnen_im_sportunterricht_cartwheel_f_cm_np1_ri_med_4.avi",
              "real_handstand": "handstand/handstand_tutorial___how_to_do_a_handstand_basic_breakdance_handstand_f_nm_np1_ri_med_1.avi",
              "real_backhandspring": "flic_flac/6_Flick_Flacks_flic_flac_f_cm_np1_ri_med_0.avi"}
ALL_CLIPS = list(dict.fromkeys(TEST + list(DEV) + list(REAL)))
GT_J = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]   # 모션캡처 뼈대에 있는 관절 번호 (얼굴, 손가락은 없음)

L_HIP, R_HIP, L_SH, R_SH = 23, 24, 11, 12
FOOT = [27, 28, 29, 30, 31, 32]  # 발목, 뒤꿈치, 발끝
BONES = [  # (부모, 자식) 순서. 뼈 길이 고정할 때 이 순서대로 내려감
    (L_HIP, 25), (25, 27), (27, 29), (27, 31),
    (R_HIP, 26), (26, 28), (28, 30), (28, 32),
    (L_HIP, L_SH), (L_SH, 13), (13, 15),
    (R_HIP, R_SH), (R_SH, 14), (14, 16),
]
# 팔다리 뼈 8개 (뼈 길이 변동 계산용)
LIMB_BONES = [(23, 25), (25, 27), (24, 26), (26, 28), (11, 13), (13, 15), (12, 14), (14, 16)]
# 그림 그릴 때 잇는 뼈
DRAW_BONES = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
              (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32), (27, 31), (28, 32)]


# 데이터 불러오기
def load(name, rescue="both"):
    """s1에서 저장한 npz를 불러온다.

    트래커가 놓친 프레임은 2차 검출 결과로 채운다. rescue로 어떤 결과를 쓸지 고름:
    'both' = 그대로 다시 검출한 것 먼저, 없으면 180° 돌려서 찾은 것 / 'plain' / 'rotated' / 'none'.
    world_plain에는 트래커가 처음 낸 결과만 그대로 둔다 (raw, 수업 방법에 사용).
    """
    rescue = {True: "both", False: "none"}.get(rescue, rescue)
    d = np.load(DATA / f"{name}.npz")
    world, image, vis = d["world"].copy(), d["image"].copy(), d["vis"].copy()
    lost = np.isnan(world[:, 0, 0])  # 트래커가 사람을 못 찾은 프레임
    via = np.zeros(len(world), int)                                  # 0 = 못 찾음, 1 = 그대로 다시 검출, 2 = 180° 돌려서 검출
    # 놓친 프레임만 2차 검출 결과로 채움 (그대로 찾은 것 먼저, 그다음 180° 돌려서 찾은 것)
    for k, code in (("plain", 1), ("rot", 2)):
        if rescue not in ("both", {"plain": "plain", "rot": "rotated"}[k]) or f"retry_{k}_world" not in d:
            continue
        got = lost & (via == 0) & ~np.isnan(d[f"retry_{k}_world"][:, 0, 0])
        world[got], image[got], vis[got] = d[f"retry_{k}_world"][got], d[f"retry_{k}_image"][got], d[f"retry_{k}_vis"][got]
        via[got] = code
    out = dict(world=world, image=image, vis=vis, world_plain=d["world"], fps=float(d["fps"]), size=d["size"],
               rescued=via > 0, rescue_via=via)
    if "gt_zup" in d:                                   # 정답: Blender는 z가 위라서 y가 위가 되게 바꾸고 바닥을 0으로 맞춤
        g = d["gt_zup"]
        out["gt"] = np.stack([g[..., 0], g[..., 2] - float(d["floor_z"]), -g[..., 1]], -1)
        out["head_minus_hip"] = d["head_minus_hip"]
        out["inverted"] = d["head_minus_hip"] < 0  # 머리가 골반보다 낮으면 뒤집힌 프레임
    return out


def provided_input(world):
    """참고 코드 load_raw_keypoints()처럼 검출 안 된 프레임을 빼고 이어 붙인다. 남은 프레임 번호도 같이 돌려줌."""
    keep = ~np.isnan(world[:, 0, 0])
    return world[keep], np.where(keep)[0]


# 수업 방법
def provided_height_correction(raw_seq):
    """수업 코드 create_height_corrected_target()과 같은 내용.

    매 프레임 발끝 높이를 0으로 맞추고, 바닥 아래(음수)는 0으로 자른다.
    """
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


# 개선 방법의 단계별 함수
def interp_inside(t_ok, v_ok, t_new):
    """PCHIP 보간. 값이 앞뒤 값보다 튀어 나가지 않음. 양 끝 바깥은 가장 가까운 값을 그대로 씀."""
    out = PchipInterpolator(t_ok, v_ok, axis=0)(t_new)
    out[t_new < t_ok[0]] = v_ok[0]
    out[t_new > t_ok[-1]] = v_ok[-1]
    return out


def fill_gaps(x):
    """NaN 프레임(놓친 프레임)을 관절, 좌표마다 PCHIP으로 채운다."""
    x = x.copy()
    flat = x.reshape(len(x), -1)
    t = np.arange(len(x))
    bad = np.isnan(flat)
    if not bad.any():
        return x
    for cols in {tuple(np.where((bad == b[:, None]).all(0))[0]) for b in bad.T}:   # NaN 위치가 같은 열끼리 묶어서 한 번에 보간
        cols = list(cols)
        ok = ~bad[:, cols[0]]
        if ok.sum() == 0 or ok.all():
            continue
        # 값이 하나뿐이면 그 값으로 채움
        flat[np.ix_(~ok, cols)] = (np.repeat(flat[ok][:, cols], (~ok).sum(), 0) if ok.sum() == 1
                                   else interp_inside(t[ok], flat[np.ix_(ok, cols)], t[~ok]))
    return flat.reshape(x.shape)


def remove_spikes(x, win=7, k=4.0, min_dev=0.04):
    """튀는 값 제거 (Hampel 필터).

    이동 중앙값에서 k*MAD 넘게 벗어난 관절은 지우고 주변 값으로 다시 보간한다.
    돌려주는 값: (정리된 시퀀스, 지운 위치 마스크)
    """
    med = median_filter(x, size=(win, 1, 1), mode="nearest")  # 앞뒤 win 프레임의 중앙값
    dev = np.linalg.norm(x - med, axis=-1)                      # 중앙값에서 떨어진 거리 (프레임, 관절)
    mad = np.median(np.abs(dev - np.median(dev, 0)), 0) * 1.4826 + 1e-6
    bad = (dev > np.median(dev, 0) + k * mad) & (dev > min_dev)  # 너무 작은 흔들림(min_dev)은 무시
    out = x.copy()
    t = np.arange(len(x))
    for j in range(x.shape[1]):
        b = bad[:, j]
        if b.any() and (~b).sum() > 3:
            out[b, j] = interp_inside(t[~b], x[~b, j], t[b])
    return out, bad


# Butterworth 저역통과 필터. filtfilt로 앞뒤로 두 번 걸어서 지연이 없음
def butter_lowpass(x, fps, cutoff=4.0, order=4):
    b, a = butter(order, cutoff / (fps / 2))
    return filtfilt(b, a, x, axis=0, padtype="odd", padlen=min(3 * max(len(a), len(b)), len(x) - 1))


# Savitzky-Golay 필터 (필터 비교용)
def savgol(x, fps, window=9, poly=3):
    return savgol_filter(x, window, poly, axis=0, mode="interp")


def one_euro(x, fps, min_cutoff=1.0, beta=0.5, d_cutoff=1.0):
    """One-Euro 필터 (Casiez et al. 2012), 필터 비교용."""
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
    """뼈 길이를 클립 전체 중앙값으로 고정한다.

    방향은 그대로 두고 골반에서부터 차례로(FK) 관절 위치를 다시 계산.
    """
    out = x.copy()
    for p, c in BONES:  # 부모 관절이 먼저 나오게 정렬되어 있음
        L = np.median(np.linalg.norm(x[:, c] - x[:, p], axis=1))  # 이 뼈의 목표 길이
        d = x[:, c] - x[:, p]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        # 부모가 옮겨진 위치에서 같은 방향으로 L만큼 떨어진 곳
        shift = out[:, p] + L * d - x[:, c]
        out[:, c] = x[:, c] + shift
        # 손가락 점들은 손목을 따라 같이 옮김
        if c in (15, 16):
            for h in ((17, 19, 21) if c == 15 else (18, 20, 22)):
                out[:, h] = x[:, h] + shift
    # 얼굴 점들은 양 어깨가 움직인 만큼 같이 옮김
    neck_shift = (out[:, L_SH] + out[:, R_SH] - x[:, L_SH] - x[:, R_SH]) / 2
    out[:, :11] = x[:, :11] + neck_shift[:, None]
    return out


def root_height_from_image(image, world, fps, slow_window_s=3.0):
    """영상 속 골반 위치로 실제 골반 높이 변화를 구한다.

    몸통 길이(어깨~골반)를 자처럼 써서 px를 m로 바꿈. px_per_m도 같이 돌려줌.
    """
    hip_px = (image[:, L_HIP] + image[:, R_HIP]) / 2
    sh_px = (image[:, L_SH] + image[:, R_SH]) / 2
    torso_px = np.linalg.norm(sh_px - hip_px, axis=1)
    torso_m = np.linalg.norm((world[:, L_SH] + world[:, R_SH]) / 2 - (world[:, L_HIP] + world[:, R_HIP]) / 2, axis=1)
    win = int(slow_window_s * fps) | 1
    px_per_m = median_filter(torso_px / torso_m, size=win, mode="nearest")  # 3초 중앙값으로 천천히 변하게
    return -(hip_px[:, 1] - np.median(hip_px[:, 1])) / px_per_m, px_per_m


def clearance_from_image(image, px_per_m, fps, window_s=2.0, pct=95):
    """영상에서 몸의 가장 낮은 점이 바닥선에서 얼마나 떠 있는지 (m).

    바닥선 = 최저점 y의 2초 구간 95 백분위. 사람이 카메라 쪽으로 오가도 바닥선이 따라감.
    """
    low_px = image[:, :, 1].max(1)                                     # 이미지 y는 아래로 갈수록 커짐
    win = int(window_s * fps) | 1
    pad = np.pad(low_px, win // 2, mode="edge")
    floor_px = np.array([np.percentile(pad[i:i + win], pct) for i in range(len(low_px))])
    floor_px = uniform_filter1d(floor_px, win, mode="nearest")
    # 바닥선보다 위에 있는 만큼이 이격 높이
    return np.clip((floor_px - low_px) / px_per_m, 0, None), floor_px


def gate_by_visibility(clearance, image, vis, fps, min_vis=0.5):
    """가장 낮은 관절의 visibility가 낮으면 영상에서 잰 값을 덜 믿도록 가중치를 곱한다."""
    lowest = image[:, :, 1].argmax(1)
    v = vis[np.arange(len(vis)), lowest]
    v = uniform_filter1d(v, 5, mode="nearest")
    w = np.clip((v - min_vis) / 0.2, 0, 1)                              # visibility가 min_vis에서 min_vis+0.2 사이일 때 0에서 1로
    return clearance * w, w


def ground_with_clearance(x, clearance, fps=24.0, snap_cm=3.0):
    """바닥 맞추기: 가장 낮은 관절(손, 머리 포함)을 영상에서 잰 높이에 둔다.

    수업 방법과 달리 0으로 자르지 않아서 뒤집히거나 공중에 떠 있어도 됨.
    """
    y = x.copy()
    low = y[:, :, 1].min(1)
    c = np.where(clearance < snap_cm / 100, 0.0, clearance)          # 3 cm 안이면 바닥에 닿은 걸로 보고 0
    # 가장 낮은 관절이 바뀌는 순간 값이 꺾여서 보정량을 부드럽게 함
    offset = butter_lowpass(c - low, fps, cutoff=5.0)
    y[:, :, 1] += offset[:, None]
    return y, clearance < snap_cm / 100


def fix_left_right(x, penalty=0.02):
    """좌우 라벨 다시 붙이기 (Viterbi). s3에서 시험만 하고 최종에는 안 씀.

    프레임마다 좌우를 그대로 둘지 바꿀지 중에서 몸이 가장 덜 움직이는 쪽을 고른다.
    penalty = 좌우를 바꿀 때 드는 비용 (m).
    """
    body = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
    ok = np.where(~np.isnan(x[:, 0, 0]))[0]
    if len(ok) < 2:
        return x.copy(), np.zeros(len(x), bool)
    hc = lambda a: (a - (a[[L_HIP]] + a[[R_HIP]]) / 2)[body]  # 골반 기준 몸통, 팔다리 관절
    P = [(hc(x[i]), hc(x[i][LR_SWAP])) for i in ok]
    cost, back = np.array([0.0, penalty]), np.zeros((len(ok), 2), int)
    for k in range(1, len(ok)):
        step = np.array([[np.linalg.norm(P[k][s] - P[k - 1][p], axis=1).mean() for p in (0, 1)] for s in (0, 1)])
        tot = cost[None, :] + step                                   # [현재 상태, 이전 상태]
        back[k] = tot.argmin(1)
        cost = tot.min(1) + np.array([0.0, penalty])
    s, state = int(cost.argmin()), np.zeros(len(ok), int)
    # 뒤에서부터 거슬러 올라가며 가장 좋은 경로 찾기
    for k in range(len(ok) - 1, -1, -1):
        state[k], s = s, back[k, s]
    swapped = np.zeros(len(x), bool)
    swapped[ok] = state == 1
    out = x.copy()
    out[swapped] = x[swapped][:, LR_SWAP]
    return out, swapped


PARAMS = dict(cutoff=4.0, min_vis=0.5)  # 기본값. s3에서 고른 값(params.json)이 있으면 덮어씀
if (RESULTS / "params.json").exists():
    import json as _json
    PARAMS.update(_json.load(open(RESULTS / "params.json")))


def ours(d, smoother="butter", cutoff=None, min_vis=None, bones=True, despike=True, lr_fix=None, clearance=True):
    """개선 방법 전체: 빈 프레임 보간, 튐 제거, 뼈 길이 고정, 스무딩, 바닥 맞추기.

    인자로 단계를 끄거나 바꿀 수 있음 (s3 비교 실험용). 단계별 결과를 dict로 돌려줌.
    """
    fps = d["fps"]
    cutoff = PARAMS["cutoff"] if cutoff is None else cutoff
    min_vis = PARAMS["min_vis"] if min_vis is None else min_vis
    lr_fix = PARAMS.get("lr_fix", False) if lr_fix is None else lr_fix
    st = {}
    if lr_fix:  # 좌우 재표기 (기본은 안 씀)
        world, sw = fix_left_right(d["world"])
        d = dict(d, world=world, image=np.where(sw[:, None, None], d["image"][:, LR_SWAP], d["image"]),
                 vis=np.where(sw[:, None], d["vis"][:, LR_SWAP], d["vis"]))
    # ① 빈 프레임 보간 (⓪ 2차 검출은 load에서 이미 적용됨)
    w = fill_gaps(d["world"]); img = fill_gaps(d["image"])
    st["gap_filled"] = w
    # ② 튐 제거
    w, spikes = remove_spikes(w) if despike else (w, np.zeros(w.shape[:2], bool))
    st["despiked"], st["spike_mask"] = w, spikes
    # ③ 뼈 길이 고정
    if bones:
        w = fix_bone_lengths(w)
    st["bones_fixed"] = w
    # ④ 스무딩 (기본 Butterworth)
    if smoother == "butter":
        w = butter_lowpass(w, fps, cutoff)
    elif smoother != "none":
        w = {"savgol": savgol, "oneeuro": one_euro}[smoother](w, fps)
    st["smoothed"] = w
    # 영상 좌표도 튐 제거와 스무딩 (단위가 px라 기준을 5 px로)
    img = butter_lowpass(remove_spikes(np.dstack([img, np.zeros(img.shape[:2])]), min_dev=5.0)[0][..., :2], fps)
    # ⑤ 바닥: 영상에서 최저점이 바닥에서 떠 있는 높이를 재서 맞춤
    _, ppm = root_height_from_image(img, w, fps)
    clr, floor_px = clearance_from_image(img, ppm, fps)
    st["clearance_raw"] = clr
    vis = fill_gaps(np.where(np.isnan(d["world"][:, :, 0]), np.nan, d["vis"]))
    clr, gate = gate_by_visibility(clr, img, vis, fps, min_vis) if min_vis > 0 else (clr, np.ones_like(clr))
    if not clearance:                                # 비교 실험용: 이격 없이 가장 낮은 관절을 바닥에 붙이기만 함
        clr = np.zeros_like(clr)
    st["clearance"], st["gate"], st["px_per_m"], st["floor_px"] = clr, gate, ppm, floor_px
    final, contact = ground_with_clearance(w, clr, fps)
    st["final"], st["contact"] = final, contact
    return st


# 평가 지표
def triples(n, idx=None):
    """연속한 세 프레임인 위치만 True. 빠진 프레임을 건너뛴 가속도는 빼려고 씀."""
    if idx is None:
        return np.ones(max(n - 2, 0), bool)
    c = np.diff(np.asarray(idx)) == 1
    return c[:-1] & c[1:]


def jitter(x, fps, joints=None, idx=None):
    """연속 프레임에서 관절 가속도 크기의 평균 (m/s^2). 작을수록 덜 떨림."""
    j = slice(None) if joints is None else joints
    a = np.diff(x[:, j], n=2, axis=0) * fps ** 2
    return float(np.nanmean(np.linalg.norm(a, axis=-1)[triples(len(x), idx)]))


def bone_cv(x):
    """팔다리 뼈 8개 길이의 변동계수 평균 (%). 0이면 길이가 일정."""
    cvs = []
    for p, c in LIMB_BONES:
        L = np.linalg.norm(x[:, c] - x[:, p], axis=1)
        cvs.append(np.nanstd(L) / np.nanmean(L))
    return float(np.mean(cvs) * 100)


def glitch_frames(x, thr=0.10, idx=None):
    """한 관절이 앞뒤 프레임을 이은 선에서 thr(m) 넘게 벗어난 프레임 수 (튐)."""
    d2 = np.linalg.norm(x[:-2] - 2 * x[1:-1] + x[2:], axis=-1) / 2
    return int(((np.nan_to_num(d2).max(1) > thr) & triples(len(x), idx)).sum())


def hf_noise(sig, fps, cutoff=8.0):
    """8 Hz 위 성분의 RMS (mm). 떨림 정도."""
    b, a = butter(4, cutoff / (fps / 2), btype="high")
    return float(np.sqrt(np.mean(filtfilt(b, a, sig, axis=0) ** 2)) * 1000)


def metrics(x, fps, n_missing=0, clamped=None, idx=None):
    """정답 없이 데이터만으로 계산하는 지표 (실제 영상용)."""
    low = np.nanmin(x[:, :, 1], axis=1)
    hip_y = (x[:, L_HIP, 1] + x[:, R_HIP, 1]) / 2
    return {
        "missing frames": n_missing,
        "glitch frames (>10cm pop)": glitch_frames(x, idx=idx),
        "consecutive triples": int(triples(len(x), idx).sum()),
        "jitter all joints (m/s^2)": jitter(x, fps, idx=idx),
        "noise >8Hz all joints (mm)": hf_noise(x.reshape(len(x), -1), fps),
        "hip vertical noise >8Hz (mm)": hf_noise(hip_y, fps),
        "bone length CV (%)": bone_cv(x),
        "lowest joint |height| median (cm)": float(np.nanmedian(np.abs(low)) * 100),
        "below floor >2cm (% frames)": float(np.mean(low < -0.02) * 100),
        "hip height range (cm)": float((np.nanpercentile(hip_y, 98) - np.nanpercentile(hip_y, 2)) * 100),
        "airborne frames (lowest >3cm, %)": float(np.mean(low > 0.03) * 100),
        "clamped joint values": int(clamped) if clamped is not None else 0,
    }


# 정답과 비교
# 골반 중심 기준 좌표 (정답에 있는 관절만)
def _hip_centred(x):
    return x[:, GT_J] - (x[:, [L_HIP]] + x[:, [R_HIP]]) / 2


def _kabsch(A, B):
    """A R이 B와 가장 가까워지는 회전 R (Kabsch)."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


# 참고 코드는 (x, -y, z)로 저장해서 몸이 거울상이 됨. 정답과 비교할 땐 z도 뒤집음
MIRROR = np.array([1.0, 1.0, -1.0])
# 좌우 관절 번호 맞바꾸기 (왼팔과 오른팔 등)
LR_SWAP = np.arange(33)
for _a, _b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
               (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
    LR_SWAP[_a], LR_SWAP[_b] = _b, _a


def gt_metrics(x, d, idx=None, R=None):
    """정답(모션캡처)과 비교한 오차 (cm).

    idx = 각 행이 영상의 몇 번째 프레임인지, R = 클립 회전 (없으면 여기서 구함).
    높이는 그대로 비교하고, 자세는 골반 위치와 클립 전체 회전 하나만 맞춘 뒤 비교한다.
    """
    idx = np.arange(len(x)) if idx is None else np.asarray(idx)
    g, inv = d["gt"][idx], d["inverted"][idx]
    ok = ~np.isnan(x[:, 0, 0])
    x, g, inv, idx = x[ok], g[ok], inv[ok], idx[ok]
    hip = lambda a: (a[:, L_HIP, 1] + a[:, R_HIP, 1]) / 2
    e_hip = np.abs(hip(x) - hip(g)) * 100  # 골반 높이 오차
    e_low = np.abs(x[:, GT_J, 1].min(1) - g[:, GT_J, 1].min(1)) * 100  # 가장 낮은 관절 높이 오차
    # 자세 비교: 거울상 되돌리고 골반 기준으로
    A, B = _hip_centred(x * MIRROR), _hip_centred(g)
    if R is None:
        R = _kabsch(A.reshape(-1, 3), B.reshape(-1, 3))
    e_pose = np.linalg.norm(A @ R - B, axis=-1).mean(1) * 100  # 자세 오차 MPJPE
    # 좌우를 바꿨을 때 정답과 더 맞으면 좌우가 뒤바뀐 프레임
    e_swap = np.linalg.norm(_hip_centred((x * MIRROR)[:, LR_SWAP]) @ R - B, axis=-1).mean(1) * 100
    lr = e_swap < e_pose
    # 뼈 길이 오차
    e_bone = np.mean([np.abs(np.linalg.norm(x[:, c] - x[:, p], axis=1) - np.linalg.norm(g[:, c] - g[:, p], axis=1))
                      for p, c in LIMB_BONES], 0) * 100
    fps = d["fps"]
    # 가속도 오차: 연속한 세 프레임에서만, 골반 기준 관절 가속도
    consecutive = np.diff(idx) == 1
    c3 = consecutive[:-1] & consecutive[1:]
    acc = lambda a: (a[:-2] - 2 * a[1:-1] + a[2:]) * fps ** 2
    e_acc = np.linalg.norm(acc(A @ R) - acc(B), axis=-1).mean(1)[c3]
    low_all = x[:, :, 1].min(1)
    T = len(d["gt"])
    return {
        "frames used (%)": 100 * len(x) / T,
        "hip height error (cm)": float(e_hip.mean()),
        "hip height error, upside-down (cm)": float(e_hip[inv].mean()) if inv.any() else float("nan"),
        "lowest joint height error (cm)": float(e_low.mean()),
        "pose error MPJPE (cm)": float(e_pose.mean()),
        "pose error, upside-down (cm)": float(e_pose[inv].mean()) if inv.any() else float("nan"),
        "left/right swapped (% frames)": float(lr.mean() * 100),
        "left/right swapped, upright (% frames)": float(lr[~inv].mean() * 100) if (~inv).any() else float("nan"),
        "left/right swapped, upside-down (% frames)": float(lr[inv].mean() * 100) if inv.any() else float("nan"),
        "bone length error (cm)": float(e_bone.mean()),
        "acceleration error (m/s^2)": float(e_acc.mean()),
        "below floor >2cm (% frames)": float(np.mean(low_all < -0.02) * 100),
    }


def pose_rotation(x, d, idx=None):
    """gt_metrics에서 쓰는 클립 회전만 따로 구함 (놓친 프레임 채점할 때 같은 회전을 쓰려고)."""
    idx = np.arange(len(x)) if idx is None else np.asarray(idx)
    ok = ~np.isnan(x[:, 0, 0])
    A, B = _hip_centred((x * MIRROR)[ok]), _hip_centred(d["gt"][idx][ok])
    return _kabsch(A.reshape(-1, 3), B.reshape(-1, 3))


def score(gm):
    """DEV에서 파라미터 고를 때 쓰는 점수: 높이, 자세, 뼈 길이 오차의 평균 (cm)."""
    return (gm["hip height error (cm)"] + gm["lowest joint height error (cm)"] + gm["pose error MPJPE (cm)"]
            + gm["bone length error (cm)"]) / 4


def gt_camera_yaw(d, x):
    """그림 그릴 때 정답이 BlazePose 결과와 같은 방향을 보도록 수직축으로 돌린다."""
    g = d["gt"]
    ok = ~np.isnan(x[:, 0, 0])
    A, B = _hip_centred(g[ok])[..., [0, 2]].reshape(-1, 2), _hip_centred((x * MIRROR)[ok])[..., [0, 2]].reshape(-1, 2)
    a = np.arctan2((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum(), (A * B).sum())
    c, s = np.cos(a), np.sin(a)
    out = g.copy()
    out[..., 0], out[..., 2] = c * g[..., 0] - s * g[..., 2], s * g[..., 0] + c * g[..., 2]
    return out * MIRROR
