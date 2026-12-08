@echo off
setlocal

set "PROJECT_DIR=E:\localAI\agents\resume-screening-ai-agent"
set "LLM_DIR=E:\localAI\llm"
set "LLAMAFILE=llamafile-0.10.5.exe"
set "MODEL_FILE=Qwen3.5-2B-Q4_K_M.gguf"
set "HOST=127.0.0.1"
set "PORT=8080"
set "THREADS=4"
set "CTX_SIZE=4096"

if not exist "%LLM_DIR%\%LLAMAFILE%" (
    echo [ERROR] Missing %LLM_DIR%\%LLAMAFILE%
    echo Tip: Place your llamafile or llama-server binary in %LLM_DIR% or update LLM_DIR/LLAMAFILE in start_llm.bat.
    pause
    exit /b 1
)

if not exist "%LLM_DIR%\%MODEL_FILE%" (
    echo [ERROR] Missing %LLM_DIR%\%MODEL_FILE%
    pause
    exit /b 1
)

cd /d "%LLM_DIR%" || exit /b 1
echo Starting %MODEL_FILE% on http://%HOST%:%PORT% (single-slot serial mode) ...
start "ResumeRank-LLM" /min ".\%LLAMAFILE%" -m %MODEL_FILE% --server --host %HOST% --port %PORT% -t %THREADS% -c %CTX_SIZE%

cd /d "%PROJECT_DIR%"
echo Switched back to project directory: %PROJECT_DIR%
endlocal
