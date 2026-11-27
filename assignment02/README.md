# Assignment 02: 3D Motion Data Post-Processing

기말 프로젝트(가상 캐릭터로 학습한 분류기가 실제 사람의 곡예를 알아보는가)에 쓸 곡예 영상에서 BlazePose 3D 모션을 추출하고, 문제를 찾고, 수업 후처리(`scripts/p1_2_post_processing.py`)를 적용해 전후를 비교한다.

학습 영상은 CMU 모션캡처를 Blender로 렌더링해 만들었다. 그래서 **프레임마다 정답 3D가 있고**, 후처리 효과를 "보기 좋아졌다"가 아니라 "정답에 몇 cm 가까워졌다"로 잴 수 있다. 보너스로 6단계 후처리(180° 재검출 포함)와 비교 시각화(3D 키프레임, GIF, viser 뷰어)를 추가했다.

![cartwheel comparison](figures/compare_acro_cartwheel.gif)

보고서: [ppt/Assignment02_3D_motion_최재석.pptx](ppt/) · 수업 참고 코드는 저장소 루트의 `scripts/`, `utils/`에 있다.

## 실행

```bat
conda activate ai_ml_pose          :: Python 3.10, pip install -r requirements.txt
python render\make_videos.py       :: 1회: BVH 다운로드 + Blender 5.1 렌더링 -> ..\data\raw_videos\
run_all.bat                        :: s1 ~ s6 + 슬라이드
run_all.bat viser                  :: 3D 비교 뷰어 (http://localhost:8080)
```

- 렌더링에는 Blender 5.1이 필요하다. 경로가 다르면 `python render\make_videos.py <blender.exe 경로>`로 실행한다.
- 다른 파이썬을 쓰려면 `set PY=<python.exe 경로>`를 먼저 실행한다.
- 슬라이드 단계는 수업 템플릿이 `ppt/template_src.pptx`에 있어야 한다(저장소에는 넣지 않음). 다른 위치라면 `set TEMPLATE=<경로>`를 쓴다.

| 단계 | 스크립트 | 결과 |
|---|---|---|
| 0. 영상 만들기 | `render/make_videos.py`, `render/render_bvh.py` | `../data/raw_videos/<clip>.mp4` + `.json`(프레임별 정답 관절) |
| 1. 데이터 획득 | `s1_extract.py` | `data/<clip>.npz`: world 33×3, 이미지 좌표, visibility, 검출 실패 프레임(NaN), 180° 재검출 결과, 정답 |
| 2. 문제 발견 | `s2_analyze_raw.py` | `figures/fig2_problems.png`, `results/problems.json` |
| 3. 파라미터 선택 | `s3_tune.py` | DEV 클립 4개로만 결정 → `results/tuning.json`, `results/params.json` |
| 4. 후처리 | `s4_postprocess.py` | `results/<clip>_{raw,provided,ours}.npy`, Unity CSV, `results/metrics.json` |
| 5. 결과 비교 | `s5_compare.py` | `figures/fig3_tuning.png`, `figures/fig4_results.png` |
| 보너스: 시각화 | `s6_visualize.py`, `s7_viser_compare.py` | `figures/fig5_keyframes.png`, `figures/compare_*.gif`, viser 뷰어 |
| 보고서 | `ppt/fill_template.py` | 결과 json의 수치로 수업 템플릿을 자동으로 채운다 |

## 데이터

| 용도 | 클립 | CMU trial | 카메라 |
|---|---|---|---|
| **평가(보고서)** | `acro_cartwheel` 옆돌기, 157 f | 90_02 | 정면 |
| **평가(보고서)** | `acro_backflip` 백플립, 50 f | 87_03 | 측면 |
| 파라미터 선택(DEV) | 옆돌기(다른 피험자), 뒤로 구르기, 물구나무, 점프 회전 | 49_06, 90_01, 85_05, 105_60 | 다른 마네킹 색 |
| 실제 영상 점검(정답 없음) | 줄넘기 `mixkit_725`, 댄스 `dance_reel` | Mixkit 무료 영상 | 고정 |

- 렌더링: 뼈마다 캡슐을 붙인 마네킹, 24 fps, 640×480, 골반을 따라가는 측면 이동 카메라(높이·방향 고정). 바닥은 가장 낮은 몸 지점의 5번째 백분위다.
- 정답: 렌더링한 프레임마다 모션캡처 관절 14개(어깨·팔꿈치·손목·골반·무릎·발목·발끝)의 3D 위치를 저장한다.
- CMU 데이터는 연구·교육용으로 무료다. BVH와 렌더링 영상은 저장소에 넣지 않았다(`render/make_videos.py`로 다시 만든다).

## 발견한 문제 (raw)

1. **바닥 기준이 없다.** world landmark는 골반이 원점이라 몸이 바닥 아래 83~84 cm에 있다. 백플립의 실제 골반은 75 cm 오르내리는데, raw 골반 높이 변화는 0.2 cm다.
2. **뒤집히면 자세가 무너진다.** 옆돌기 자세 오차(정답 대비 MPJPE)는 바로 섰을 때 24 cm, 뒤집혔을 때 71 cm다.
3. **검출에 실패한다.** 옆돌기 4프레임, 백플립 5프레임이며 대부분 뒤집힌 순간이다. 참고 로더는 이 프레임을 지워서 시간이 건너뛴다.
4. **뼈 길이가 변한다.** 길이 변동계수가 15 %이고, 팔·정강이가 정답보다 짧다(정강이 39 vs 45 cm).

## 후처리

**수업 방법 (provided).** 매 프레임 `foot_y = min(y[31], y[32])`를 빼고 `max(y, 0)`으로 자른다. 곡예에서는 발이 위로 가기 때문에, 뒤집히면 몸이 바닥 밑으로 내려가 clamp에 눌린다(골반 0 cm).

**우리 방법 (ours, `motionlib.ours`).**

0. 180° pass: 트래커가 놓친 프레임을 180° 돌려 다시 검출하고, 결과를 되돌린다(world x, y 부호 반전, 이미지 좌표 반전).
1. Gap fill: PCHIP 보간을 쓴다. 3차 스플라인과 달리 넘침이 없고, 클립 양끝은 외삽하지 않고 가장 가까운 값을 유지한다.
2. Despike: 7프레임 중앙값에서 4·MAD 넘게 벗어난 값을 지우고 다시 보간한다(Hampel). 이미지 좌표는 5 px 문턱을 쓴다.
3. Bone length: 뼈 길이를 시퀀스 중앙값으로 고정하고 방향은 유지한다(골반부터 forward kinematics).
4. Smoothing: Butterworth 3 Hz를 앞뒤 양방향(filtfilt)으로 적용해 위상 지연이 없다.
5. Ground: 발이 아니라 가장 낮은 관절(손·머리 포함)을 기준으로 한다. 0에 붙이지 않고, 영상에서 잰 "최저 관절이 바닥에서 떠 있는 높이"에 둔다. px→m 환산은 몸통 길이, 바닥선은 2초 이동 95 백분위로 정한다. clamp는 쓰지 않는다.

### 근거 (DEV 클립 4개, `figures/fig3_tuning.png`)

- **차단 주파수.** 자세 오차는 1~10 Hz에서 0.5 cm 안으로 거의 그대로이고, 가속도 오차는 낮출수록 계속 준다. 그래서 숫자만으로는 고를 수 없다. DEV 정답에서 실제 관절 운동 에너지의 99 %가 2.9 Hz 아래에 있으므로 이를 보존하는 3 Hz를 골랐다.
- **visibility 게이트.** 발이 가려진 영상(치마)용으로 만든 게이트는 곡예에서 실제 공중 구간까지 지워 높이 오차를 키운다(off 10.6 cm, 0.5일 때 11.6 cm). 곡예 영상에서는 끄고, 실제 댄스 영상에만 켠다.
- **단계별 제거.** 각 단계를 빼면 그 단계가 겨냥한 오차가 늘어난다. 스무딩을 빼면 가속도 오차 +182 %, 뼈 고정을 빼면 길이 오차 +37 %, despike를 빼면 가속도 오차 +12 %, 180°를 빼면 뒤집힌 구간 골반 오차 +12 %다.
- **대가.** 대신 뼈 고정과 180° 재검출은 자세 오차를 0.6 cm, 0.1 cm 늘린다.

## 결과 (`results/metrics.json`, 정답 대비, 낮을수록 좋음)

| metric | CW raw | CW provided | CW ours | BF raw | BF provided | BF ours |
|---|---|---|---|---|---|---|
| frames with a pose (%) | 97 | 97 | **100** | 90 | 90 | **100** |
| hip height error (cm) | 90.7 | 12.1 | **6.8** | 85.0 | 13.1 | **10.3** |
| … when upside-down (cm) | 98.2 | 36.1 | **8.2** | 125.9 | 125.9 | **29.3** |
| lowest joint height error (cm) | 87.9 | 8.3 | **6.6** | 89.9 | 14.5 | **12.1** |
| pose error MPJPE (cm) | **29.9** | **29.9** | 30.5 | **23.2** | 23.5 | 25.9 |
| bone length error (cm) | 5.6 | 5.7 | **5.1** | 4.0 | 4.2 | **3.5** |
| acceleration error (m/s²) | 63.8 | 63.5 | **9.9** | 80.9 | 83.6 | **55.9** |
| frames below floor (%) | 100 | **0** | **0** | 98 | **0** | 2 |

CW = 옆돌기, BF = 백플립. 자세 오차는 골반 위치와 클립 전체 회전 1개만 맞춘 뒤 계산한다(뒤집혀 나온 프레임은 그대로 오답). 가속도 오차는 추정과 정답의 관절 가속도 차이로, 떨림과 튐을 잰다.

- **수업 방법:** 서 있을 때는 잘 맞는다. 하지만 뒤집히면 발끝이 기준이 되어 골반이 바닥까지 내려간다.
- **우리 방법:** 뒤집힌 구간의 골반 오차가 4배 줄었고(36 → 8 cm, 126 → 29 cm), 가속도 오차도 64 → 10 m/s²로 줄었다. 모든 프레임에 자세가 있다.
- **실패:** 백플립 최고점은 늦고 낮다. MediaPipe가 공중 프레임(34~37)을 연달아 놓쳐 보간으로 채웠고, 이 동작은 DEV보다 빠르다(99 % 대역 8 Hz). 자세 오차는 후처리 뒤 오히려 늘었다. 후처리는 MediaPipe가 틀린 자세 자체를 고치지 못한다.
- **실제 영상 점검:** 줄넘기 영상에서 잰 골반 진폭은 21 cm, 우리 방법은 22 cm, 수업 방법은 9 cm다.

## 한계 → 기말 프로젝트에서

- 뒤집힌 자세 자체가 MediaPipe 오류다(정답 대비 ~71 cm). 분류기 입력에도 180° 재검출과 회전 정규화가 필요하다.
- 빠른 공중 동작은 놓친 프레임이 길어서 보간에 한계가 있다. 수평 이동(x, z)은 복원하지 않았다.
- 가상 영상으로만 검증했다. 실제 촬영 영상(기말 테스트 세트)에서 다시 확인한다.

## 파일

```
motionlib.py        로드, 수업 방법, 우리 방법 각 단계, 지표, 정답 비교
plotstyle.py        그림 스타일
s1 ~ s7             단계별 실행 스크립트
render/             BVH 다운로드 + Blender 렌더링 (정답 저장)
ppt/                템플릿 채우기 스크립트 (템플릿 원본은 포함하지 않음)
```
