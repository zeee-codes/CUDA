# CUDA Offline v1

Fully local CUDA-style assistant focused on **truthful execution**, **low latency**, and **clean UX**.

## What this version guarantees

- **No fake action confirmations**: system actions are executed by deterministic Python functions, then confirmed only on real success.
- **Offline runtime**: STT, LLM, and TTS run locally (Ollama + faster-whisper + Piper).
- **Low-latency response loop**: streamed LLM output with async non-blocking TTS dispatch.
- **Wake-triggered record/process flow**: wake -> full utterance recording -> fast STT pass with adaptive accuracy fallback -> execute -> speak.
- **Task continuation flow**: `continue where we left off` restores active task context and can execute the next safe step automatically.
- **Universal Windows app launcher**: mapped executables + system `start` search fallback for broad app coverage.
- **Live internet answers**: DuckDuckGo web search results are injected into source-grounded response prompts.
- **Live internet context extraction**: top search results are fetched and parsed into real paragraph context before answering.
- **Interruptible speech (barge-in)**: user speech can stop TTS immediately and return to listening.
- **Fast daily conversation profile**: 3B default model for routine chat with larger model fallback for deep reasoning.
- **Adaptive proactive suggestions**: route-aware optional next-step prompts with safety phrasing and anti-spam gating.
- **Improved STT accuracy defaults**:
  - model: `small.en` (better recognition quality)
  - `beam_size=5`
  - `best_of=5`
  - `vad_filter=True`
  - sentence-level finalization with silence gating (no mid-speech transcription)
  - recorder listens for longer command windows (1.5s silence threshold, 2s minimum capture, 7s cap)
- **Humanized voice pipeline**:
  - layered processing: text prep -> emotion tagging -> prosody -> synthesis -> playback
  - adaptive speech modes: `normal`, `calm`, `alert`, `assistant`, `question`
  - subtle phrase/rhythm variation to reduce robotic repetition
- Piper-first TTS with startup runtime validation and smoother playback start (lead-in silence + pre-play delay)
- **Audio feedback + interruption balance**:
  - cooldown and barge-in thresholding to reduce self-triggering
  - immediate interruption path when user starts speaking
- **Futuristic minimal UI**:
  - center orb interface with circumference wave animation
  - state visualization: `IDLE`, `LISTENING`, `THINKING`, `EXECUTING`, `SPEAKING`
- **v4/v5 control panel support**:
  - wake phrase toggle (`OK CUDA` on/off) via websocket control channel
  - live Ollama model dropdown with runtime switch
  - cinematic orb state panel, subtle live waveform, and collapsible transcript/response details

---

## Architecture

Each module is independently testable and isolated by responsibility:

1. `audio/input_engine.py` + `audio/recorder.py` — wake monitoring + full-command recording with silence-based finalize.
2. `stt/engine.py` — faster-whisper transcription + post-processing normalization.
3. `core/command_normalization.py` — STT cleanup and command normalization.
4. `core/intent_parser.py` — deterministic executable intent extraction.
5. `core/router.py` — decision routing and query classification (`action` / `web` / `resume` / `multi_step` / `chat`).
6. `core/execution.py` — deterministic command execution (no LLM execution control).
7. `llm/brain.py` + `llm/client.py` — detailed CUDA chat prompting + streamed generation + dual-model selection.
8. `tools/web_search.py` + `tools/network.py` — live web search fetch + snippet extraction used for source-grounded online answers.
9. `memory/manager.py` — layered local memory for short/session/task continuity and resume context.
10. `core/suggestions.py` + `core/response_engine.py` + `core/speech_style.py` — adaptive proactive suggestion shaping, response formatting, UI update, and TTS dispatch.
11. `core/state.py` — centralized state + amplitude/response snapshot management.
12. `ui/realtime.py` + `ui/web/index.html` — realtime websocket dashboard and control channel (state stream + wake/model control actions).
13. `tts/piper_engine.py` + `tts/async_speak.py` — Piper synthesis + asynchronous playback dispatch with clipping-resistant startup.

---

## Quick start (Windows)

### First run
```bat
setup_and_run.bat
```

### Daily run
```bat
run_cuda.bat
```

### One-click smart startup (v5)
```bat
start_cuda_v10.bat
```

Quick mode (skip installs/model pull):
```bat
start_cuda_v10.bat quick
```

### One-click desktop launch
```text
C:\Users\zaids\Desktop\Start_CUDA.bat
```

### Web UI only (no terminal logs)
```bat
python main.py --web-only
```

Both `setup_and_run.bat` and `run_cuda.bat` now use `--web-only` by default (web UI, no terminal output).
They also apply an accuracy-focused STT profile (`small.en` + tuned VAD/noise gating).

### Manual
```bat
python main.py --wake-word
```

### Higher accuracy STT
```bat
python main.py --medium-stt
```

### STT-only test mode (no LLM/TTS)
```bat
python main.py --stt-test
```

### Text-only mode
```bat
python main.py --text
```

---

## Realtime UI

When UI is enabled, open:

```text
http://127.0.0.1:8766
```

WebSocket feed defaults to:

```text
ws://127.0.0.1:8765
```

Override ports:

```bat
python main.py --ui-http-port 9000 --ui-ws-port 9001
```

Disable UI:

```bat
python main.py --disable-ui
```

### v4/v5 React control UI (`cuda-ui`)

The optional React UI can now control runtime settings through the same websocket:

- toggle wake-word mode
- select active Ollama model from detected local models
- visualize live runtime state with cinematic orb + waveform + collapsible details
- designed to pair with `start_cuda_v10.bat` one-click startup

Run:

```bat
cd cuda-ui
npm run dev
```

Open:

```text
http://localhost:3000/demo
```

By default it connects to:

```text
ws://127.0.0.1:8765
```

Override websocket target with:

```text
NEXT_PUBLIC_CUDA_WS_URL=ws://<host>:<port>
```

---

## Supported deterministic commands (minimum)

- `open notepad`
- `open chrome`
- `open file explorer`
- `open C:\some\path`
- `what time is it`
- `what date is it`
- `system status`

The assistant confirms execution **only after** the command engine returns success.

---

## Command normalization examples

- `open node pad` -> `open notepad`
- `open note pad` -> `open notepad`
- `open chromee` -> `open chrome`
- `CUDA, could you please launch notepad for me` -> `open notepad`
- `open chrome and then search for python tutorials` -> chained execution flow

---

## Environment configuration

Core:

- `CUDA_OLLAMA_MODEL` (default: `qwen2.5:3b-instruct`)
- `CUDA_OLLAMA_SMALL_MODEL` (default: `qwen2.5:3b-instruct`)
- `CUDA_OLLAMA_LARGE_MODEL` (default: `qwen2.5:32b-instruct-q4_K_M`)
- `CUDA_OLLAMA_STREAM` (default: `true`)
- `CUDA_AUTO_SELECT_MODEL` (default: `true`, best installed <=10B)
- `CUDA_ENABLE_MEMORY` (default: `true`, short-term conversation context)
- `CUDA_ENABLE_LONG_TERM_MEMORY` (reserved for future; currently ignored in runtime flow)
- `CUDA_ASSISTANT_NAME` (default: `CUDA`)
- `CUDA_USER_NAME` (default: `Zaid`)

STT:

- `CUDA_STT_MODEL` (default: `small.en`)
- `CUDA_STT_ADAPTIVE_ENABLED` (default: `true`, enables auto medium.en accuracy pass)
- `CUDA_STT_ADAPTIVE_MODEL` (default: `medium.en`)
- `CUDA_STT_ADAPTIVE_RETRY_ON_ERROR` (default: `true`, retries failed pass with adaptive model)
- `CUDA_STT_BEAM_SIZE` (default: `5`)
- `CUDA_STT_BEST_OF` (default: `5`)
- `CUDA_STT_VAD_FILTER` (default: `true`)
- `CUDA_STT_MIN_CONFIDENCE` (default: `0.4`)
- `CUDA_STT_MAX_NO_SPEECH_PROB` (default: `0.9`)
- `CUDA_STT_PARTIAL_INTERVAL` (default: `1.0`)
- `CUDA_STT_PARTIAL_MIN_MS` (default: `1200`)
- `CUDA_STT_ENABLE_PARTIALS` (default: `false`)

TTS:

- `CUDA_TTS_BACKEND` (default: `piper`)
- `CUDA_TTS_FALLBACK_BACKEND` (default: `piper`)
- `CUDA_TTS_RATE` (default: `185`)
- `CUDA_TTS_SENTENCE_PAUSE` (default: `0.2`)
- `CUDA_TTS_COMMA_PAUSE` (default: `0.1`)
- `CUDA_TTS_RATE_JITTER` (default: `10`)
- `CUDA_TTS_PRE_SPEECH_DELAY` (default: `0.1`)
- `CUDA_TTS_QUEUE_SIZE` (default: `12`)
- `CUDA_TTS_VARIATION` (default: `true`)
- `CUDA_SPEAKING_COOLDOWN` (default: `0.3`)
- `CUDA_PIPER_BIN` (default: `<project>\piper\piper.exe`)
- `CUDA_PIPER_MODEL` (default: `<project>\piper\voice.onnx`)
- `CUDA_PIPER_SPEAKER` (optional speaker id, default: `-1`)
- `CUDA_TTS_INTERRUPTIBLE` (default: `true`)

### Voice backend setup

Piper (primary):

1. Install Piper binary and add it to PATH.
2. Ensure the model and its config JSON exist together:
    - `voice.onnx`
    - `voice.onnx.json`
3. Optional override:
    - `CUDA_PIPER_MODEL=C:\path\to\voice.onnx`

Audio + state:

- `CUDA_SAMPLE_RATE` (default: `16000`)
- `CUDA_MIN_RMS`
- `CUDA_AUDIO_QUEUE_SIZE`
- `CUDA_SILENCE_THRESHOLD`
- `CUDA_MIN_SEGMENT_MS`
- `CUDA_MAX_SEGMENT_MS`
- `CUDA_MIN_VOICED_MS`
- `CUDA_NOISE_GATE_MULTIPLIER`
- `CUDA_NOISE_FLOOR_DECAY`
- `CUDA_AMPLITUDE_SMOOTHING`

Wake/session:

- `CUDA_WAKEWORD_THRESHOLD` (default: `0.4`)
- `CUDA_WAKEWORD_PATIENCE` (default: `1`)
- `CUDA_WAKEWORD_STT_COOLDOWN` (default: `0.8`)
- `CUDA_COMMAND_LISTEN_TIMEOUT` (default: `10`)
- `CUDA_CONVERSATION_HOLD_SECONDS` (default: `15`)

UI:

- `CUDA_UI_ENABLED` (default: `true`)
- `CUDA_UI_HOST` (default: `127.0.0.1`)
- `CUDA_UI_WS_PORT` (default: `8765`)
- `CUDA_UI_HTTP_PORT` (default: `8766`)

Online answer mode:

- CUDA stays local by default and uses internet sources only when explicitly asked.
- Example triggers: `search web ...`, `latest news from BBC`, `from internet ...`.

---

## Integration guide

### Add a new deterministic command

1. Add normalization rules in `core/command_normalization.py`.
2. Add intent mapping in `core/intent_parser.py`.
3. Add executor implementation in `core/execution.py`.
4. Add tests in `tests/` for normalization, intent parsing, and execution result handling.

### Add new UI state behavior

1. Add enum value in `core/state.py`.
2. Push updates from runtime in `main.py`.
3. Style/animate that state in `ui/web/index.html`.

---

## Test suite

Run all tests:

```bat
python -m unittest discover -s tests -p "test_*.py"
```


