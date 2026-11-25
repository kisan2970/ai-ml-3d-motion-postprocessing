# Assignment 02: 3D Motion Data Post-Processing

BlazePose 3D 모션 데이터를 추출하고, 문제를 찾고, 수업에서 받은 후처리(`scripts/p1_2_post_processing.py`)를 적용한 뒤 전후를 비교한다.
보너스로 5단계 후처리 파이프라인과 비교 시각화(3D 키프레임, GIF, viser 뷰어)를 추가했다.

![jump rope comparison](figures/compare_mixkit_725.gif)

보고서: [ppt/Assignment02_3D_motion_최재석.pptx](ppt/) · 수업 참고 코드는 저장소 루트의 `scripts/`, `utils/`에 있다.

## 실행

```bat
run_all.bat
```

또는 단계별로 실행한다 (env `ai_ml_pose`: Python 3.10, mediapipe 0.10.21, numpy 1.26, scipy 1.15, viser 1.1).

| 단계 | 스크립트 | 결과 |
|---|---|---|
| 1. 데이터 획득 | `s1_extract.py` | `data/<video>.npz`: world 33×3, 이미지 좌표, visibility (검출 실패 프레임은 NaN으로 유지) |
| 2. 문제 발견 | `s2_analyze_raw.py` | `figures/fig2_problems.png`, `results/problems.json` |
| 3. 후처리 | `s3_postprocess.py` | `results/<video>_{raw,provided,ours}.npy`, Unity CSV, `results/metrics.json` |
| 4. 결과 비교 | `s4_compare.py` | `figures/fig3_smoothing.png`, `figures/fig4_results.png` |
| 보너스: 시각화 | `s5_visualize.py`, `s6_viser_compare.py` | `figures/fig5_keyframes.png`, `figures/compare_*.gif`, viser 뷰어 (http://localhost:8080) |
| 보고서 | `ppt/fill_template.py` | `ppt/Assignment02_3D_motion_최재석.pptx`: 수업 템플릿에 결과 수치를 자동으로 채운다 |

영상(`../data/raw_videos/*.mp4`, Mixkit 무료 영상)은 저장소에 넣지 않았다. 같은 이름으로 넣으면 1단계부터 다시 만들 수 있다.

## 영상

| | Jump rope (`mixkit_725`) | Contemporary dance (`dance_reel`) |
|---|---|---|
| 프레임 | 337 @ 24 fps, 1280×720 | 490 @ 23.98 fps, 720×1280 |
| 고른 이유 | 반복되는 점프, 공중 구간 | 무릎 꿇기, 빠른 회전, 긴 치마에 발이 가려짐 |

## 발견한 문제 (raw)

1. **바닥 기준이 없다.** world landmark는 골반이 원점이라 몸이 뷰어 바닥(y=0) 아래 76~84 cm에 있다.
2. **점프가 사라진다.** 영상 속 골반은 21 cm 오르내리는데, raw 3D 골반 높이 변화는 0.1 cm다.
3. **시간축 결함.** 댄스에서 5프레임 검출에 실패했다. 참고 로더는 이 프레임을 지워서 시간이 건너뛴다. 10 cm 넘게 튀는 프레임도 233개다.
4. **뼈 길이가 변한다.** 팔다리 길이 변동계수(CV)가 댄스 19.8 %, 줄넘기 6.2 %다.

## 후처리

**수업 방법 (provided).** 매 프레임 `foot_y = min(y[31], y[32])`를 빼고 `max(y, 0)`으로 자른다.

**우리 방법 (ours, `motionlib.ours`).**

1. Gap fill: 빈 프레임을 cubic spline으로 보간한다.
2. Despike: 7프레임 중앙값에서 4·MAD 넘게 벗어난 값을 지우고 다시 보간한다 (Hampel).
3. Bone length: 뼈 길이를 시퀀스 중앙값으로 고정하고 방향은 유지한다 (골반부터 forward kinematics).
4. Smoothing: Butterworth 4 Hz 저역통과를 앞뒤 양방향(filtfilt)으로 적용해 위상 지연이 없다.
5. Ground: 영상에서 최저 관절이 바닥에서 떠 있는 높이(clearance)를 직접 잰다. px→m 환산은 몸통 길이, 바닥선은 2초 이동 95 백분위로 정한다. 최저 관절을 0이 아니라 이 높이에 둔다. 최저점의 visibility가 0.5 미만이면 0으로 대체한다. clamp는 쓰지 않는다.

필터와 순서를 고른 근거는 `figures/fig3_smoothing.png`에 있다.
- 같은 변형량에서 Butterworth의 jitter가 가장 낮다. One-Euro는 1프레임 지연된다.
- 뼈 길이를 스무딩 뒤에 다시 고정하면 튐이 4프레임에서 32프레임으로 늘어서 고정 → 스무딩 순서로 했다.

## 결과 (`results/metrics.json`)

| metric | JR raw | JR provided | JR ours | Dance raw | Dance provided | Dance ours |
|---|---|---|---|---|---|---|
| missing frames | 0 | 0 | 0 | 5 | 5 | **0** |
| glitch frames (>10 cm pop) | 8 | 8 | **0** | 233 | 236 | **5** |
| jitter, mean \|acc\| (m/s²) | 14.5 | 15.9 | **8.4** | 47.9 | 51.0 | **13.6** |
| bone length CV (%) | 6.2 | 6.2 | **0.8** | 19.8 | 19.8 | **5.4** |
| frames below floor (%) | 100 | 0 | 0 | 100 | 0 | 0.4 |
| values clamped to 0 | 0 | 9 | 0 | 0 | 235 | 0 |
| hip height range (cm) | 0.1 | 8.5 | **22.2** (video 21) | 0.4 | 39.2 | 27.9 |
| airborne frames (%) | 0 | 0 | **57** | 0 | 0 | 12 |

- **수업 방법:** 바닥 관통은 해결한다. 하지만 공중 구간이 0 %가 되고, 발끝 노이즈가 몸 전체로 퍼져 jitter가 오히려 늘었다. 댄스에서는 뒤꿈치, 발목, 무릎, 손 값 235개를 바닥으로 밀어 올렸다.
- **우리 방법:** 관통 0 %를 유지하면서 점프 높이(영상 21 cm, ours 22 cm)를 되살리고 튐, jitter, 뼈 길이 변동을 줄였다.

## 한계

- 수평 이동(x, z)은 복원하지 않았다. 골반 원점 그대로다.
- 고정 카메라와 보이는 발이 필요하다. 발이 안 보이면 0으로 대체한다.
- 사람이 앞뒤로 움직이면 원근 때문에 이격 측정에 오차가 생긴다.

## 파일

```
motionlib.py        로드, 수업 방법, 우리 방법 각 단계, 지표
plotstyle.py        그림 스타일, 스켈레톤 그리기
s1 ~ s6             단계별 실행 스크립트
ppt/                템플릿 원본, 채우기 스크립트, 썸네일
```
