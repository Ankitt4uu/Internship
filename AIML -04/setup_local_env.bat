@echo off
setlocal enabledelayedexpansion

echo ==========================================================
echo  Autonomous Driving Perception - Local Setup Utility
echo ==========================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_local_env.ps1"

pause
