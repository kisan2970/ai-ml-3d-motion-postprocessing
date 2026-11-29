"""1단계: 모든 클립에서 BlazePose 키포인트 뽑기. 결과는 data/<클립>.npz

참고 코드(p1_create_raw_keypoints.py)와 설정은 같고, 추가로
- 이미지 좌표, visibility, 놓친 프레임(NaN)도 저장
- 놓친 프레임은 한 번 더 검출 (그대로 / 180° 돌려서, 두 결과 모두 저장)
- 렌더링 영상이면 정답 관절도 같이 저장

실행: python s1_extract.py [클립 이름 ...]
"""
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HERE = Path(__file__).resolve().parent
VIDEO_DIR = HERE.parent / "data" / "raw_videos"
OUT_DIR = HERE / "data"
OUT_DIR.mkdir(exist_ok=True)


# MediaPipe 결과를 numpy 배열로 (world 좌표, 이미지 좌표, visibility)
def to_arrays(res, w, h):
    world = [[l.x, -l.y, l.z] for l in res.pose_world_landmarks.landmark]        # y를 뒤집어서 위가 +
    image = [[l.x * w, l.y * h] for l in res.pose_landmarks.landmark]
    vis = [l.visibility for l in res.pose_world_landmarks.landmark]
    return np.array(world), np.array(image), np.array(vis)


def extract(video: Path):
    # 참고 코드와 같은 설정의 트래커 (영상 모드)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    still = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2)   # 놓친 프레임 다시 검출할 때 쓰는 사진 모드
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    empty = lambda: (np.full((33, 3), np.nan), np.full((33, 2), np.nan), np.zeros(33))  # 못 찾은 프레임은 NaN
    world, image, vis = [], [], []
    retry = {"plain": ([], [], []), "rot": ([], [], [])}  # 2차 검출 결과 (그대로 / 180° 회전)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        a = to_arrays(res, w, h) if res.pose_world_landmarks else empty()  # 못 찾아도 자리는 남겨 둠
        for lst, v in zip((world, image, vis), a):
            lst.append(v)
        got = {"plain": empty(), "rot": empty()}
        if not res.pose_world_landmarks:
            # 1) 같은 프레임을 사진 모드로 다시 검출
            rp = still.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if rp.pose_world_landmarks:
                got["plain"] = to_arrays(rp, w, h)
            # 2) 180° 돌려서 다시 검출 (거꾸로 선 사람을 잘 못 찾음)
            rr = still.process(cv2.cvtColor(cv2.rotate(frame, cv2.ROTATE_180), cv2.COLOR_BGR2RGB))
            if rr.pose_world_landmarks:
                wo, im, vi = to_arrays(rr, w, h)
                wo[:, :2] *= -1                                   # 원래 방향으로 되돌림 (x, y 부호 반대)
                got["rot"] = (wo, np.array([w, h]) - im, vi)  # 이미지 좌표도 되돌림
        for k in retry:
            for lst, v in zip(retry[k], got[k]):
                lst.append(v)
    cap.release()
    pose.close()
    still.close()
    arr = lambda x: np.asarray(x, dtype=np.float64)
    out = dict(world=arr(world), image=arr(image), vis=arr(vis), fps=fps, size=np.array([w, h]))
    for k, (wl, il, vl) in retry.items():
        out.update({f"retry_{k}_world": arr(wl), f"retry_{k}_image": arr(il), f"retry_{k}_vis": arr(vl)})
    pl, ro = ~np.isnan(out["retry_plain_world"][:, 0, 0]), ~np.isnan(out["retry_rot_world"][:, 0, 0])
    out["rescue_pass"] = np.where(pl, 1, np.where(ro, 2, 0))       # 0 = 못 찾음, 1 = 그대로 찾음, 2 = 돌려서 찾음
    rescued = out["rescue_pass"] > 0
    meta = video.with_suffix(".json")
    if meta.exists():                                             # 렌더링 영상이면 json에 있는 정답 관절 저장
        m = json.load(open(meta))
        gt = np.full((len(m["gt_world_zup"]), 33, 3), np.nan)
        for t, fr in enumerate(m["gt_world_zup"]):
            for j, p in fr.items():
                gt[t, int(j)] = p
        n = min(len(gt), len(out["world"]))
        out.update(gt_zup=gt[:n], floor_z=m["floor_z"], head_minus_hip=np.array(m["head_minus_hip"][:n]),
                   body_lowest_z=np.array(m["body_lowest_z"][:n]))
    np.savez(OUT_DIR / f"{video.stem}.npz", **out)
    missing = np.isnan(out["world"][:, 0, 0])
    print(f"{video.stem}: {len(missing)} frames @ {fps:.2f} fps, tracker lost {missing.sum()}, second pass found "
          f"{int(pl.sum())} plain / {int(ro.sum())} rotated / {int(rescued.sum())} either, "
          f"still missing {int(missing.sum() - rescued.sum())}")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    from motionlib import ALL_CLIPS
    names = sys.argv[1:] or ALL_CLIPS
    lost = []
    for n in names:
        # 영상이 있으면 추출하고, 없으면 저장된 npz 사용
        video = next((VIDEO_DIR / f"{n}{ext}" for ext in (".mp4", ".avi") if (VIDEO_DIR / f"{n}{ext}").exists()), None)
        if video is not None:
            extract(video)
        elif (OUT_DIR / f"{n}.npz").exists():
            print(f"{n}: no video, using the saved keypoints data/{n}.npz")
        else:
            lost.append(n)
    if lost:
        sys.exit(f"missing video AND keypoints for {lost} (see README: render/make_videos.py, render/get_hmdb_clips.py)")
