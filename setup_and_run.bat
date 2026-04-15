@echo off
setlocal
cd /d "%~dp0"

set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set TOKENIZERS_PARALLELISM=false
set CUDA_VAD_MODE=2
set CUDA_MIN_RMS=240
set CUDA_MIN_SPEECH_FRAMES=3
set CUDA_SILENCE_MS=700
set CUDA_PRE_SPEECH_MS=240
set CUDA_MAX_SEGMENT_MS=5000
set CUDA_MIN_SEGMENT_MS=500
set CUDA_MIN_VOICED_MS=500
set CUDA_AUDIO_QUEUE_SIZE=512
set CUDA_WAKEWORD_PHRASE=hey CUDA
set CUDA_WAKEWORD_ALIASES=hey CUDA,ok CUDA,CUDA
set CUDA_WAKEWORD_STT_FALLBACK=true
set CUDA_WAKEWORD_STT_COOLDOWN=0.8
set CUDA_COMMAND_LISTEN_TIMEOUT=8
set CUDA_CONVERSATION_HOLD_SECONDS=15
set CUDA_ENABLE_MEMORY=true
set CUDA_ENABLE_LONG_TERM_MEMORY=false
set CUDA_OLLAMA_MODEL=qwen2.5:3b-instruct
set CUDA_OLLAMA_SMALL_MODEL=qwen2.5:3b-instruct
set CUDA_OLLAMA_LARGE_MODEL=qwen2.5:32b-instruct-q4_K_M
set CUDA_AUTO_SELECT_MODEL=false
set CUDA_STT_MODEL=small.en
set CUDA_STT_BEAM_SIZE=5
set CUDA_STT_BEST_OF=5
set CUDA_STT_MIN_CONFIDENCE=0.40
set CUDA_STT_MAX_NO_SPEECH_PROB=0.90
set CUDA_STT_ENABLE_PARTIALS=false
set CUDA_STT_PARTIAL_MIN_MS=1200
set CUDA_WAKEWORD_REPLY=
set CUDA_TTS_TEST_PHRASE=Voice output test successful.
set CUDA_TTS_BACKEND=piper
set CUDA_TTS_FALLBACK_BACKEND=piper
set CUDA_PIPER_BIN=%~dp0piper\piper.exe
set CUDA_PIPER_MODEL=%~dp0piper\voice.onnx
set CUDA_ASSISTANT_NAME=CUDA
set CUDA_USER_NAME=Zaid

echo [1/7] Installing Python dependencies...
python -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
  echo Dependency installation failed.
  exit /b 1
)

echo [2/7] Downloading wake-word models (one-time)...
python -c "import openwakeword; openwakeword.utils.download_models()"
if errorlevel 1 (
  echo Wake-word model download failed.
  echo Check internet once for setup, then rerun.
  exit /b 1
)

echo [3/7] Preloading faster-whisper model cache...
python -c "from pathlib import Path; from config import AppConfig; from faster_whisper import WhisperModel; cfg=AppConfig.load(Path('.').resolve()); WhisperModel(cfg.stt.model_size, device=cfg.stt.device, compute_type=cfg.stt.compute_type); print('STT cache ready')"
if errorlevel 1 (
  echo STT model preload failed.
  exit /b 1
)

echo [4/7] Checking Ollama installation...
where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama is not installed or not in PATH.
  echo Install from: https://ollama.com/download
  exit /b 1
)

echo [5/7] Ensuring Ollama server is running...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ok=$false; try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; $ok=$true } catch {}; if(-not $ok){ Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden; Start-Sleep -Seconds 3 }"

echo [6/7] Ensuring primary Ollama model is available...
ollama list | findstr /I "qwen2.5:3b-instruct" >nul
if errorlevel 1 (
  ollama pull qwen2.5:3b-instruct
  if errorlevel 1 (
    echo Failed to pull qwen2.5:3b-instruct model.
    exit /b 1
  )
)

echo [7/7] Starting CUDA (web UI only)...
python main.py --wake-word --wake-threshold 0.30 --web-only


