@echo off
rem Double-click this file to run the project.
rem Console is switched to UTF-8 so Chinese output displays correctly.
chcp 65001 >nul
cd /d "%~dp0"
python run.py %*
echo.
echo ----------------------------------------
echo Exit code: %ERRORLEVEL%
pause
