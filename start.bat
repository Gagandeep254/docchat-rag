@echo off
REM Starts the API (port 8000) and the web UI (port 8501) in two windows.
cd /d "%~dp0"
start "DocChat API" cmd /k ".venv\Scripts\activate.bat && uvicorn docchat.api:app --port 8000"
timeout /t 8 /nobreak >nul
start "DocChat UI" cmd /k ".venv\Scripts\activate.bat && streamlit run app\streamlit_app.py"
