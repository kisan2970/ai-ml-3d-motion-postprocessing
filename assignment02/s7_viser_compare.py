"""viser 3D 비교 뷰어: 정답, raw, 수업, 개선 방법을 한 바닥에 나란히 재생.

바닥에 닿은 관절은 초록, 바닥 아래로 들어간 관절은 빨강.
실행: python s7_viser_compare.py [클립] [시작 프레임]  (http://localhost:8080)
"""
import sys
import time

import numpy as np
import viser

import motionlib as m

# 뼈대 색과 좌우 위치
COL = {"truth": (0.17, 0.17, 0.17), "raw": (0.55, 0.55, 0.55), "provided": (0.78, 0.39, 0.10),
       "ours": (0.0, 0.42, 0.72)}
OFFSET = {"truth": -1.95, "raw": -0.65, "provided": 0.65, "ours": 1.95}
SHOWN = {"truth": "truth", "raw": "raw", "provided": "provided", "ours": "improved"}


def truth_skeleton(g):
    """정답 관절을 33관절 배열로 바꿈 (없는 얼굴, 뒤꿈치는 어깨, 발목으로 채움)."""
    p = g.copy()
    p[:, 29], p[:, 30] = p[:, 27], p[:, 28]
    hip = np.nanmean(p[:, [23, 24]], 1)
    p = np.where(np.isnan(p), hip[:, None], p)
    up = p[:, [11, 12]].mean(1) - hip
    p[:, 0] = p[:, [11, 12]].mean(1) + 0.22 * up / np.linalg.norm(up, axis=1, keepdims=True)
    return p


# 네 가지 결과를 같은 프레임 축으로 맞춰서 불러오기
def load(name):
    kept = np.load(m.RESULTS / f"{name}_ours_stages.npz")["kept"]
    ours = np.load(m.RESULTS / f"{name}_ours.npy")
    # raw, 수업 방법은 놓친 프레임에 바로 전 프레임을 보여줌
    idx = np.clip(np.searchsorted(kept, np.arange(len(ours)), side="right") - 1, 0, len(kept) - 1)
    seqs = {k: np.load(m.RESULTS / f"{name}_{k}.npy") for k in ("raw", "provided")}
    seqs = {k: v[idx] for k, v in seqs.items()}
    seqs["ours"] = ours
    d = m.load(name)
    # 실제 영상은 정답이 없어서 점 하나로
    seqs["truth"] = truth_skeleton(m.gt_camera_yaw(d, ours)) if "gt" in d else np.zeros_like(ours)
    for k in seqs:  # 거울상 되돌리고 각자 자기 자리(x 위치)에 놓기
        seqs[k] = seqs[k] * m.MIRROR
        c = (seqs[k][:, 23] + seqs[k][:, 24]) / 2
        seqs[k] = seqs[k] - np.stack([c[:, 0], np.zeros(len(c)), c[:, 2]], 1)[:, None] + np.array([OFFSET[k], 0, 0])
    held = np.where(np.isin(np.arange(len(ours)), kept), -1, kept[idx])  # 대신 보여주는 프레임 번호 (-1이면 원래 프레임)
    return seqs, held


# 뷰어 실행
def main(name, start_frame=None):
    server = viser.ViserServer()
    server.scene.set_up_direction("+y")
    # 바닥 격자
    g = np.arange(-2.4, 2.41, 0.2)
    lines = [[[x, 0, -1], [x, 0, 1]] for x in g] + [[[-2.4, 0, z], [2.4, 0, z]] for z in np.arange(-1, 1.01, 0.2)]
    server.scene.add_line_segments("/floor", np.array(lines), colors=(0.75, 0.82, 0.88), line_width=1.5)
    for k in COL:
        server.scene.add_label(f"/label_{k}", SHOWN[k], position=(OFFSET[k], 1.75, 0))


    seqs0, held0 = load(name)
    state = {"name": name, "seqs": seqs0, "held": held0}
    T = lambda: len(state["seqs"]["ours"])
    # 화면 오른쪽 메뉴 (영상 선택, 재생, 속도, 프레임)
    gui_video = server.gui.add_dropdown("video", tuple(m.TEST + list(m.REAL)), initial_value=name)
    gui_play = server.gui.add_checkbox("play", start_frame is None)
    gui_speed = server.gui.add_slider("speed", 0.1, 2.0, 0.1, 1.0)
    gui_frame = server.gui.add_slider("frame", 0, T() - 1, 1, start_frame or 0)
    gui_low = server.gui.add_markdown("")
    gui_shot = server.gui.add_button("save screenshot")

    # 스크린샷 저장 버튼
    @gui_shot.on_click
    def _(event):
        import imageio.v3 as iio
        img = event.client.get_render(height=900, width=1600)
        path = m.FIGS / f"viser_{gui_video.value}_{int(gui_frame.value)}.png"
        iio.imwrite(path, img)
        print("saved", path, flush=True)

    # 다른 영상을 고르면 다시 불러오기
    @gui_video.on_update
    def _(_):
        state["seqs"], state["held"] = load(gui_video.value)
        gui_frame.max = T() - 1
        gui_frame.value = 0

    handles = {}
    for k in COL:
        handles[k] = (server.scene.add_point_cloud(f"/{k}/joints", np.zeros((33, 3)), colors=COL[k], point_size=0.035),
                      server.scene.add_line_segments(f"/{k}/bones", np.zeros((len(m.DRAW_BONES), 2, 3)), colors=COL[k],
                                                     line_width=4.0))
    print(f"open http://localhost:{server.get_port()}")
    # 매 프레임 뼈대 갱신
    while True:
        f = int(gui_frame.value)
        text = []
        for k, (pts_h, bone_h) in handles.items():
            p = state["seqs"][k][f]
            c = np.tile(np.array(COL[k]), (33, 1))
            c[p[:, 1] < 0.03] = (0.18, 0.55, 0.34)    # 바닥에 닿음 (초록)
            c[p[:, 1] < -0.02] = (0.8, 0.1, 0.1)      # 바닥 아래 (빨강)
            pts_h.points, pts_h.colors = p, c
            bone_h.points = np.array([[p[a], p[b]] for a, b in m.DRAW_BONES])
            text.append(f"**{SHOWN[k]}** hip {np.mean(p[[23, 24], 1]) * 100:.0f} cm")
        h = state["held"][f]
        if h >= 0:
            text.append(f"*raw / provided: no detection, showing frame {h}*")
        gui_low.content = " · ".join(text)
        if gui_play.value:
            gui_frame.value = (f + 1) % T()
        time.sleep(1 / (24 * gui_speed.value))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "acro_cartwheel",       # 두 번째 인자를 주면 그 프레임에서 멈춘 채로 시작
         int(sys.argv[2]) if len(sys.argv) > 2 else None)
