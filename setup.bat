@echo off
REM One-time setup: virtual env, dependencies, sample documents indexed.
cd /d "%~dp0"
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e ".[dev]"
if not exist .env copy .env.example .env
echo.
echo Indexing the sample documents (first run downloads ~200 MB of models)...
docchat ingest data\docs
echo.
echo Done. Choose an LLM in .env (free Gemini key, or Ollama with no key), then run start.bat
pause
