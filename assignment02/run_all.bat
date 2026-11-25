@echo off
rem Assignment 02 pipeline: extract -> problems -> post-process -> compare -> visualize -> slides
rem   run_all.bat          all steps
rem   run_all.bat viser    only the interactive viser comparison (http://localhost:8080)
set PYTHONUTF8=1
set "PY=C:\Users\wotjr\miniconda3\envs\ai_ml_pose\python.exe"
cd /d "%~dp0"
if /i "%~1"=="viser" goto viser
"%PY%" s1_extract.py        || goto fail
"%PY%" s2_analyze_raw.py    || goto fail
"%PY%" s3_postprocess.py    || goto fail
"%PY%" s4_compare.py        || goto fail
"%PY%" s5_visualize.py      || goto fail
python ppt\fill_template.py || goto fail
echo done.
goto end
:viser
"%PY%" s6_viser_compare.py mixkit_725
goto end
:fail
echo [ERROR] step failed - see the message above.
:end
