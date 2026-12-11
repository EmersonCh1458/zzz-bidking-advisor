@echo off
setlocal
chcp 936 >nul
title ZZZ Auction Playtest Collector
cd /d "%~dp0.."
set "ROOT=%CD%"
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [playtest] .venv\Scripts\python.exe not found.
    echo [playtest] Run the normal launcher once to create .venv; this script never runs uv sync.
    pause
    exit /b 1
)

if not exist "%ROOT%\playtest\runs" mkdir "%ROOT%\playtest\runs"
if not exist "%ROOT%\playtest\logs" mkdir "%ROOT%\playtest\logs"

for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"`) do set "RUN_ID=%%i"
if not defined RUN_ID set "RUN_ID=%RANDOM%"

set "ZZZ_PLAYTEST_RUN_ID=%RUN_ID%"
set "ZZZ_SETTLEMENT_LOG=%ROOT%\playtest\runs\settlements.jsonl"
set "ZZZ_PLAYTEST_MODE=1"
if not defined ZZZ_HUD_CAPTURE_VISIBLE set "ZZZ_HUD_CAPTURE_VISIBLE=0"
set "ZZZ_PLAYTEST_LOG=%ROOT%\playtest\logs\run_%RUN_ID%.log"
set "PYTHONPATH=%ROOT%\src"

echo [playtest] run_id: %RUN_ID%
echo [playtest] settlements: %ZZZ_SETTLEMENT_LOG%
echo [playtest] log: %ZZZ_PLAYTEST_LOG%
if "%ZZZ_HUD_CAPTURE_VISIBLE%"=="1" (
    echo [playtest] HUD capture-visible mode: place it outside the board recognition area.
) else (
    echo [playtest] HUD stays invisible to screen capture.
)

"%VENV_PY%" "%ROOT%\playtest\run_with_tee.py"
set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo [playtest] exited with code %EXIT_CODE%
echo [playtest] settlements: %ZZZ_SETTLEMENT_LOG%
echo [playtest] log: %ZZZ_PLAYTEST_LOG%
pause
exit /b %EXIT_CODE%
