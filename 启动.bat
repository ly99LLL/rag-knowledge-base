@echo off
title RAG Knowledge Base
cd /d "%~dp0"

echo.
echo   RAG Knowledge Base
echo   Starting...
echo.

:: Check if python exists
python --version >/dev/null 2>&1
if errorlevel 1 (
    echo   [ERROR] Python not found!
    echo   Please install Python 3.9+ from https://python.org
    pause
    exit /b 1
)

:: Run the launcher
python launch.py
pause
