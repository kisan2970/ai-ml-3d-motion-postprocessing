@echo off
rem Assignment 02 pipeline: extract -> problems -> tune (DEV clips) -> post-process -> compare -> visualize -> slides
rem   run_all.bat          all steps (videos must be in ..\data\raw_videos, see README)
rem   run_all.bat viser    only the interactive viser comparison (http://localhost:8080)
rem Python: set PY to your interpreter, e.g.  set PY=C:\path\to\envs\ai_ml_pose\python.exe
rem         (default: "python" on PATH, i.e. the activated conda env)
set PYTHONUTF8=1
if not defined PY set "PY=python"
cd /d "%~dp0"
if /i "%~1"=="viser" goto viser
"%PY%" s1_extract.py        || goto fail
"%PY%" s2_analyze_raw.py    || goto fail
"%PY%" s3_tune.py           || goto fail
"%PY%" s4_postprocess.py    || goto fail
"%PY%" s5_compare.py        || goto fail
"%PY%" s6_visualize.py      || goto fail
"%PY%" s8_readme_tables.py  || goto fail
rem slides need the course template (not redistributed): ppt\template_src.pptx or set TEMPLATE=path
if not defined TEMPLATE set "TEMPLATE=%~dp0ppt\template_src.pptx"
if exist "%TEMPLATE%" (
    "%PY%" ppt\fill_template.py || goto fail
    "%PY%" ppt\fill_template.py --en || goto fail
) else (
    echo [skip] slides: course template not found ^(%TEMPLATE%^) - all results, figures and README tables are done.
)
echo done.
goto end
:viser
"%PY%" s7_viser_compare.py acro_cartwheel
goto end
:fail
echo [ERROR] step failed - see the message above.
:end
