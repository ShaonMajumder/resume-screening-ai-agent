@echo off
setlocal
cd /d "%~dp0"

if not exist ".env" if exist ".env.example" (
    echo Copying .env.example to .env...
    copy /Y ".env.example" ".env" >nul
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
    call ".venv\Scripts\activate.bat"
    pip install -r requirements.txt
) else (
    call ".venv\Scripts\activate.bat"
)

start "" http://127.0.0.1:8000
uvicorn app:app --host 127.0.0.1 --port 8000
pause