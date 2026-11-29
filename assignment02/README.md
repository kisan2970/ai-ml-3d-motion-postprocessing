# Assignment 02: 3D Motion Data Post-Processing

기말 프로젝트(가상 캐릭터 영상으로 학습한 분류기가 실제 사람의 곡예를 알아보는가)에 쓸 곡예 영상에서 BlazePose 3D 모션을 추출하고, 문제를 찾고, 수업 후처리(`scripts/p1_2_post_processing.py`)를 적용해 전후를 비교한다.

- **가상 영상**: CMU 모션캡처를 Blender로 렌더링했다. 프레임마다 **정답 3D**가 있어서 후처리 효과를 "정답에 몇 cm 가까워졌나"로 잰다.
- **실제 영상**: 기말 프로젝트의 실제 영상 세트(HMDB51)에서 옆돌기, 물구나무, 백핸드스프링 3개. 정답은 없으므로 데이터 지표로 확인한다.

보너스로 6단계 후처리(놓친 프레임 2차 검출 포함)와 비교 시각화(3D 키프레임, GIF, 정답까지 4줄로 보는 viser 뷰어)를 추가했다.

![cartwheel comparison](figures/compare_acro_cartwheel.gif)

보고서: [ppt/Assignment02_3D_motion_최재석.pptx](ppt/) (영어판 `_EN.pptx`) · 수업 참고 코드는 저장소 루트의 `scripts/`, `utils/`에 있다. 아래 결과 표는 `s8_readme_tables.py`가 `results/*.json`에서 자동으로 채운다.

## 실행

```bat
conda activate ai_ml_pose                     :: Python 3.10, pip install -r requirements.txt
python render\make_videos.py                  :: 1회: CMU BVH 다운로드 + Blender 5.1 렌더링 -> ..\data\raw_videos\
python render\get_hmdb_clips.py <HMDB51 폴더>  :: 1회: 실제 영상 3개 복사 (HMDB51, CC BY 4.0)
run_all.bat                                   :: s1 ~ s8 + 슬라이드
run_all.bat viser                             :: 3D 비교 뷰어 (http://localhost:8080)
```

- **영상 없이 재현하기:** 추출한 키포인트(`data/*.npz`, 19개 클립, 정답 포함)가 저장소에 있다. 영상이 없으면 `s1_extract.py`가 저장된 키포인트를 그대로 쓰므로 `run_all.bat`만으로 표·그림·README 수치가 다시 나온다(영상도 키포인트도 없으면 오류로 멈춘다).
- 렌더링에는 Blender 5.1이 필요하다. 경로가 다르면 `python render\make_videos.py <blender.exe 경로>`.
- 다른 파이썬은 `set PY=<python.exe 경로>`. 슬라이드 단계는 수업 템플릿을 `ppt/template_src.pptx`에 두거나 `set TEMPLATE=<경로>` (저장소에는 넣지 않음). 템플릿이 없으면 이 단계만 건너뛴다.
- HMDB51: https://serre.lab.brown.edu/hmdb51.html (공식 Google Drive, 또는 그 페이지에 있는 Hugging Face 미러 `jili5044/hmdb51`).

| 단계 | 스크립트 | 결과 |
|---|---|---|
| 0. 영상 | `render/make_videos.py`, `render/render_bvh.py`, `render/get_hmdb_clips.py` | `../data/raw_videos/<clip>.mp4/.avi` + 렌더 영상의 프레임별 정답(`.json`) |
| 1. 데이터 획득 | `s1_extract.py` | `data/<clip>.npz`: world 33×3, 이미지 좌표, visibility, 검출 실패 프레임(NaN), 2차 검출 결과(그대로 / 180° 회전), 정답 |
| 2. 문제 발견 | `s2_analyze_raw.py` | `figures/fig2_problems.png`, `results/problems.json` |
| 3. 파라미터 선택 | `s3_tune.py` | DEV 클립 4개로만 결정 → `results/tuning.json`, `results/params.json` |
| 4. 후처리 | `s4_postprocess.py` | `results/<clip>_{raw,provided,ours}.npy`, Unity CSV, `results/metrics.json` |
| 5. 결과 비교 | `s5_compare.py` | `figures/fig3_tuning.png`, `figures/fig4_results.png` |
| 보너스: 시각화 | `s6_visualize.py`, `s7_viser_compare.py` | `figures/fig5_keyframes.png`, `figures/fig6_real.png`, `figures/compare_*.gif`, viser 뷰어 |
| 표·보고서 | `s8_readme_tables.py`, `ppt/fill_template.py` | 이 README의 결과 표, 슬라이드 |

## 데이터

| 용도 | 클립 | 출처 | 비고 |
|---|---|---|---|
| 보고서 상세 | `acro_cartwheel` 옆돌기(정면), `acro_backflip` 백플립(측면) | CMU 90_02, 87_03 | 정답 있음 |
| 평가 전체 (12개) | 위 2개 + 같은 동작의 다른 각도, 물구나무(89_05), 점프 회전(91_46) × 0°/45°/90° | CMU | 파라미터 선택에 쓰지 않음 |
| 파라미터 선택 (DEV) | 옆돌기(다른 피험자), 뒤로 구르기, 물구나무, 점프 회전 | CMU 49_06, 90_01, 85_05, 105_60 | 다른 마네킹 색 |
| 실제 사람 | 옆돌기, 물구나무, 백핸드스프링 | HMDB51 | 정답 없음, 30 fps, 320~416×240 |

렌더링: 뼈마다 캡슐을 붙인 마네킹, 24 fps, 640×480, 골반을 따라가는 이동 카메라(높이·방향 고정, 물구나무처럼 키가 커지면 조준점을 올림). 정답은 렌더링한 프레임마다 모션캡처 관절 14개(어깨·팔꿈치·손목·골반·무릎·발목·발끝)의 3D 위치. 원본 영상과 BVH는 저장소에 넣지 않았다.

## 발견한 문제 (raw)

1. **바닥 기준이 없다.** world landmark는 골반이 원점이라 몸이 바닥 아래 80 cm 정도에 있고, 점프·공중 구간의 높이 변화가 0이다.
2. **뒤집히면 무너진다.** 검출 실패, 좌우 뒤바뀜, 자세 오차가 모두 뒤집힌 구간에 몰린다.
3. **뼈 길이가 변한다.** 팔다리 길이가 프레임마다 흔들리고 정답보다 짧다.
4. **좌표가 거울상이다.** MediaPipe world 좌표는 오른손 좌표계(x 오른쪽, y 아래, z 카메라에서 멀어짐)인데, 참고 코드는 y만 뒤집는다(`(x, -y, z)`). 축 하나만 뒤집으면 몸이 거울상이 되어 왼팔이 오른쪽에 그려진다. 높이만 쓰는 수업 후처리에는 영향이 없지만 3D 자세를 실제와 비교할 때는 z도 뒤집어야 한다(`motionlib.MIRROR`). 이걸 빼면 거울상과 실제를 비교하게 되어 자세 오차 자체가 틀린다.

<!-- results:problems -->
평가 영상 12개(프레임의 24 %가 뒤집힌 자세)에서 raw 출력은 바로 선 프레임의 2.8 %, 뒤집힌 프레임의 26.1 %를 놓치고, 좌우를 바로 선 프레임의 21 %, 뒤집힌 프레임의 50 %에서 뒤바꾼다. 팔다리 길이 변동계수 14 %. 거울상을 바로잡으면 렌더 클립 16개 중 15개에서 자세 오차가 줄었다(평균 6.4 cm, 최대 16 cm).
<!-- /results:problems -->

## 후처리

**수업 방법 (provided).** 매 프레임 `foot_y = min(y[31], y[32])`를 빼고 `max(y, 0)`으로 자른다. 곡예에서는 발이 위로 가기 때문에 뒤집히면 몸이 바닥 밑으로 내려가 clamp에 눌린다.

**개선 방법 (improved, `motionlib.ours`).**

0. 2차 검출: 트래커가 놓친 프레임을 정지 영상 검출기로 다시 찾는다. 그대로 한 번, 못 찾으면 180° 돌려서 한 번(찾으면 좌표를 되돌림). 트래커는 사람을 놓친 뒤 다시 잡는 데 시간이 걸리고, BlazePose는 바로 선 사람 위주로 학습되어 뒤집힌 몸을 놓친다.
1. Gap fill: PCHIP 보간(넘침 없음), 클립 양끝은 외삽하지 않는다.
2. Despike: 7프레임 중앙값에서 4·MAD 넘게 벗어난 값을 지우고 다시 보간한다(이미지 좌표는 5 px 문턱).
3. Bone length: 뼈 길이를 시퀀스 중앙값으로 고정, 방향 유지(골반부터 FK).
4. Smoothing: Butterworth, 앞뒤 양방향(filtfilt), 지연 0.
5. Ground: 발이 아니라 가장 낮은 관절(손·머리 포함)을 기준으로, 영상에서 잰 "최저 관절이 바닥에서 떠 있는 높이"에 둔다. px→m는 몸통 길이, 바닥선은 2초 이동 95 백분위. clamp 없음.

### 파라미터를 고른 근거 (DEV 클립 4개, `figures/fig3_tuning.png`)

처음에는 높이·자세·뼈 오차의 평균 하나로 고르려 했지만, 차단 주파수를 1~10 Hz로 바꿔도 이 값이 거의 변하지 않았다(자세 오차는 MediaPipe 자체 오차가 지배). 가속도 오차는 낮출수록 계속 줄어서 그것만으로도 고를 수 없다. 그래서 "실제 동작은 지우지 않는다"를 기준으로, DEV 정답에서 관절 운동 에너지의 99 %가 들어 있는 대역을 쟀다.

<!-- results:tuning -->
- 차단 주파수: DEV 정답에서 관절 운동 에너지의 99 %가 2.9 Hz 아래 → **3 Hz**. 양방향 Butterworth는 차단 주파수에서 진폭을 절반으로 줄이므로 실제 동작도 조금 깎는다: 깨끗한 정답에 같은 필터를 걸면 DEV에서 0.8~1.2 cm, 빠른 백플립(평가 클립)에서 6.2 cm 움직인다. Savitzky-Golay는 DEV 자세 오차가 비슷하지만 가속도 오차가 더 커서 Butterworth를 썼다.
- 가시도 게이트: **끔** (DEV 골반 높이 오차: 끔 10.5 cm, 0.3 10.9 cm, 0.5 11.6 cm)
- 한 단계씩 빼기(DEV): 영상 이격 측정(최저 관절을 바닥에 붙이기만 함) → 뒤집힌 구간 골반 오차 7.7 → 19.2 cm, 스무딩 → 가속도 오차 +193 %, 뼈 고정 → 뼈 길이 오차 +36 %, despike → 가속도 오차 +12 %, 두 번째 검출 → 뒤집힌 구간 골반 오차 7.7 → 8.9 cm (그대로만 8.4, 180°만 7.7 cm)
- 좌우 재표기(시험): DEV 자세 오차 18.23 → 18.06 cm (개선 0.18 cm) → **미채택**
<!-- /results:tuning -->

## 결과

### 보고서 상세 클립 (정답 대비, 낮을수록 좋음, CW = 옆돌기, BF = 백플립)

<!-- results:main -->
| metric | CW raw | CW provided | CW improved | BF raw | BF provided | BF improved |
|---|---|---|---|---|---|---|
| frames with a pose (%) | 97 | 97 | 100 | 90 | 90 | 100 |
| hip height error (cm) | 90.7 | 13.6 | **6.2** | 85.0 | 13.1 | **10.2** |
| … upside-down (cm) | 98.4 | 46.9 | **8.3** | 125.9 | 125.9 | **54.7** |
| lowest joint height error (cm) | 88.3 | 8.3 | **5.8** | 89.9 | 14.5 | **7.1** |
| pose error MPJPE (cm) | 37.4 | 37.8 | **36.2** | **19.3** | 19.7 | 20.4 |
| left/right swapped (% frames) | 36.8 | 36.8 | **28.9** | 37.8 | 37.8 | **33.3** |
| bone length error (cm) | 5.6 | 5.8 | **5.1** | 4.0 | 4.2 | **3.6** |
| acceleration error (m/s²) | 81.8 | 83.1 | **11.2** | 82.5 | 85.3 | **39.9** |
| frames below floor >2 cm (%) | 100.0 | **0.0** | **0.0** | 97.8 | **0.0** | 2.2 |

모든 방법을 트래커가 찾은 같은 프레임에서 채점했다(굵게 = 최선). 트래커가 놓쳐서 개선 방법만 가진 프레임의 자세 오차는 같은 클립 회전으로 계산해 옆돌기 46.5 cm, 백플립 31.3 cm다. 평가 영상 12개에서 이런 프레임 151개 중 108개는 두 번째 검출로 다시 찾았고 43개는 보간으로 채웠다.
<!-- /results:main -->

### 평가 영상 12개 전체

<!-- results:summary -->
| metric (mean ± std over 12 videos) | raw | provided | improved | improved < provided |
|---|---|---|---|---|
| hip height error (cm) | 92.5 ± 14.1 | 21.1 ± 17.6 | **9.7 ± 4.6** | 11/12 |
| … upside-down (cm) (9 videos with upside-down frames) | 127.1 ± 23.5 | 99.3 ± 39.4 | **26.8 ± 16.2** | 9/9 |
| lowest joint height error (cm) | 95.9 ± 14.2 | 18.0 ± 14.5 | **8.6 ± 5.8** | 12/12 |
| pose error MPJPE (cm) | **21.5 ± 7.1** | 22.3 ± 7.3 | 21.7 ± 6.6 | 9/12 |
| left/right swapped (% frames) | 23.7 ± 13.6 | 23.7 ± 13.6 | **21.1 ± 13.4** | 11/12 |
| bone length error (cm) | 4.6 ± 0.9 | 5.0 ± 1.0 | **4.1 ± 0.9** | 11/12 |
| acceleration error (m/s²) | 57.8 ± 14.6 | 58.5 ± 15.5 | **19.9 ± 12.1** | 12/12 |
| frames below floor >2 cm (%) | 99.2 ± 1.4 | **0.0 ± 0.0** | 0.6 ± 1.0 | 0/12 |
<!-- /results:summary -->

자세 오차는 골반 위치와 클립 전체 회전 1개만 맞춘 뒤 계산한다(거울상 보정 후). 그래서 MediaPipe가 몸을 뒤집거나 돌려 놓은 프레임은 그대로 오답이다. 가속도 오차는 추정과 정답의 관절 가속도 차이(떨림·튐).

### 실제 사람 영상 (HMDB51, 정답 없음, `figures/fig6_real.png`)

<!-- results:real -->
| clip | camera | frames | lost by tracker | found again (plain / 180°) | >10 cm pops raw → improved | jitter raw → improved (m/s²) | bone CV raw → improved (%) | values clamped (provided) | lowest joint, median (improved, cm) |
|---|---|---|---|---|---|---|---|---|---|
| Cartwheel (real) | moving | 97 | 2 | 2 (2 / 0) |42 → 0 | 80.8 → 14.9 | 16.5 → 6.8 | 354 | 12.7 |
| Handstand (real) | fixed | 115 | 0 | 0 (0 / 0) |24 → 0 | 38.1 → 4.6 | 10.8 → 1.2 | 1595 | 0.0 |
| Back handspring (real) | moving | 67 | 4 | 4 (4 / 0) |39 → 0 | 200.5 → 27.9 | 23.0 → 19.8 | 307 | 16.1 |

튐(>10 cm)과 jitter는 원래 영상에서 연속한 세 프레임만으로 계산했다(raw에서 빠진 프레임을 건너뛰어 잇지 않음). 10 cm 기준은 아주 빠른 실제 동작에서도 넘을 수 있어(백플립 정답도 넘는다) 오류의 신호로만 읽는다. 카메라가 고정된 물구나무에서는 최저 관절(손)이 바닥에 붙어 있지만, 카메라가 사람을 따라 움직인 두 영상에서는 영상 속 바닥선 추정이 흔들려 최저 관절이 바닥에서 떠 있다. 바닥 높이 측정은 고정 카메라를 가정한다(한계).
<!-- /results:real -->

## 한계 → 기말 프로젝트에서

- 뒤집힌 자세 자체(몸이 반대로 돌아간 것, 좌우 뒤바뀜)는 MediaPipe 오류라서 시간 연속성만으로는 거의 못 고친다(좌우 재표기 시험 결과 위 참고). 분류기 입력에도 2차 검출과 회전 정규화가 필요하다.
- 빠른 공중 동작은 놓친 프레임이 길어서 보간에 한계가 있다. 수평 이동(x, z)은 복원하지 않았다.
- 바닥 높이 측정은 고정 카메라를 가정한다. HMDB처럼 카메라가 움직이면 바닥선 추정이 흔들린다.
- MediaPipe 관절과 모션캡처 관절은 위치 정의가 조금 달라서, 자세 오차에는 수 cm의 고정 차이가 섞여 있다. 방법 간 비교는 같은 기준이라 공정하지만 절댓값은 그만큼 크게 나온다.

## 파일

```
motionlib.py        로드, 수업 방법, 개선 방법 각 단계, 지표, 정답 비교
plotstyle.py        그림 스타일
s1 ~ s8             단계별 실행 스크립트
render/             CMU 렌더링(정답 저장), HMDB 클립 복사
ppt/                템플릿 채우기 스크립트 (템플릿 원본은 포함하지 않음)
```
