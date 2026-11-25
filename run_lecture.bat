@echo off
rem Lecture flow: 01 raw keypoints -> 02 height target -> 03 MLP -> 04 viser
rem Uses the ai_ml_pose python directly (no conda activate needed).
rem   run_lecture.bat         01~04
rem   run_lecture.bat train   01~03 only
rem   run_lecture.bat 04      viser only
set PYTHONUTF8=1
set "PY=C:\Users\wotjr\miniconda3\envs\ai_ml_pose\python.exe"
cd /d "%~dp0"
if /i "%~1"=="04" goto viser
echo ===== 01 create raw keypoints =====
"%PY%" scripts\p1_create_raw_keypoints.py
if errorlevel 1 goto fail
echo ===== 02 process height dataset =====
"%PY%" scripts\02_process_height_dataset.py
if errorlevel 1 goto fail
echo ===== 03 train height MLP =====
"%PY%" scripts\03_train_height_mlp.py
if errorlevel 1 goto fail
if /i "%~1"=="train" goto end
:viser
echo ===== 04 viser: open http://localhost:8080  (Ctrl+C to stop) =====
"%PY%" scripts\04_visualize_height.py
goto end
:fail
echo [ERROR] step failed - copy the error message above.
:end
