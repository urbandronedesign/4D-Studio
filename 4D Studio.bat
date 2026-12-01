@echo off
rem Launch 4D Studio: starts Docker Desktop if needed, then the app (http://127.0.0.1:7870/).
rem   "4D Studio.bat"          local only
rem   "4D Studio.bat" -Lan     also reachable from other devices on the local network (no password)
rem Close this window (or press Ctrl+C) to stop the app. A capture that is processing keeps running in Docker
rem and is picked up again the next time the app starts.
setlocal
title 4D Studio
cd /d "%~dp0"

rem Already running? Just open it.
curl -s -o nul -m 3 http://127.0.0.1:7870/api/jobs && (
  echo 4D Studio is already running.
  start "" http://127.0.0.1:7870/
  exit /b 0
)

where node >nul 2>nul || (
  echo Node.js was not found. Install Node.js 18 or newer from https://nodejs.org and try again.
  pause & exit /b 1
)

rem Docker is needed to process captures (the library and player work without it).
docker info >nul 2>nul && goto run
echo Starting Docker Desktop...
if exist "%ProgramFiles%\Docker\Docker\Docker Desktop.exe" (
  start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
) else (
  echo Docker Desktop was not found. Captures cannot be processed until it is installed and running.
  goto run
)
set /a tries=0
:waitdocker
timeout /t 5 /nobreak >nul
docker info >nul 2>nul && (echo Docker is ready. & goto run)
set /a tries+=1
if %tries% lss 36 goto waitdocker
echo Docker did not start within 3 minutes. The app starts anyway; start Docker Desktop before processing a capture.

:run
echo Starting 4D Studio. Keep this window open; close it to stop the app.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0app\start.ps1" %*
echo.
echo 4D Studio has stopped.
pause
