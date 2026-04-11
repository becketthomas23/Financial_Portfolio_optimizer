@echo off
title Generational Wealth Portfolio Builder
echo.
echo  ================================================================
echo   💎  Generational Wealth Portfolio Builder
echo   Starting application...
echo  ================================================================
echo.

cd /d "%~dp0"

set VENV_PIP=%~dp0.venv\Scripts\pip.exe
set VENV_STREAMLIT=%~dp0.venv\Scripts\streamlit.exe

echo  [1/2] Installing / updating dependencies...
"%VENV_PIP%" install -r requirements.txt -q

echo  [2/2] Launching Streamlit app...
echo.
echo  App will open at: http://localhost:8501
echo  Press Ctrl+C to stop the server.
echo.
"%VENV_STREAMLIT%" run app.py --server.port 8501

pause
