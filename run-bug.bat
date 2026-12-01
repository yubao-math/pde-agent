@echo off
rem Double-click to run: python run.py --bug
chcp 65001 >nul
cd /d "%~dp0"
python run.py --bug
echo.
echo ----------------------------------------
echo Exit code: %ERRORLEVEL%
pause
