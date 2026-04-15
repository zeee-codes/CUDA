@echo off
setlocal
cd /d "%~dp0"

set START_MODE=full
if /I "%~1"=="quick" set START_MODE=quick
if /I "%~1"=="full" set START_MODE=full

echo ==========================================
echo CUDA v10 one-click startup ^(%START_MODE%^)
echo ==========================================

if /I "%START_MODE%"=="full" (
  echo [1/6] Installing Python dependencies...
  python -m pip install --disable-pip-version-check -q -r requirements.txt
  if errorlevel 1 (
    echo Failed to install Python dependencies.
    exit /b 1
  )

  if exist "cuda-ui\package.json" (
    echo [2/6] Installing cuda-ui dependencies...
    pushd "cuda-ui"
    npm install --no-audit --no-fund --silent
    if errorlevel 1 (
      popd
      echo Failed to install cuda-ui dependencies.
      exit /b 1
    )
    popd
  ) else (
    echo [2/6] cuda-ui not found, skipping UI dependency install.
  )
) else (
  echo [1/6] Quick mode selected: skipping dependency install.
)

echo [3/6] Validating local voice runtime...
if not exist "piper\piper.exe" (
  echo WARNING: Piper executable missing at piper\piper.exe
)
if not exist "piper\voice.onnx" (
  echo WARNING: Piper model missing at piper\voice.onnx
)

echo [4/6] Checking Ollama installation...
where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama is not installed or not in PATH.
  echo Install from: https://ollama.com/download
  exit /b 1
)

echo [5/6] Ensuring Ollama server is running...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ok=$false; try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; $ok=$true } catch {}; if(-not $ok){ Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden; Start-Sleep -Seconds 3 }"

if /I "%START_MODE%"=="full" (
  echo [6/6] Ensuring primary model is available...
  ollama list | findstr /I "qwen2.5:3b-instruct" >nul
  if errorlevel 1 (
    ollama pull qwen2.5:3b-instruct
    if errorlevel 1 (
      echo Failed to pull qwen2.5:3b-instruct
      exit /b 1
    )
  )
) else (
  echo [6/6] Quick mode: skipping model pull.
)

echo Starting CUDA backend...
start "CUDA Backend" cmd /k "cd /d ""%~dp0"" && call run_cuda.bat"

if exist "cuda-ui\package.json" (
  echo Starting CUDA UI...
  start "CUDA UI" cmd /k "cd /d ""%~dp0cuda-ui"" && npm run dev"
) else (
  echo cuda-ui not found. Backend started without React UI.
)

echo Startup sequence complete.
echo Backend/UI windows are left open so errors stay visible.
echo Use start_cuda_v10.bat quick for faster boot when dependencies are already installed.

endlocal

