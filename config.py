from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

ENABLE_MEMORY = True


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    stripped = value.strip()
    return stripped if stripped else default


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    parts = tuple(item.strip() for item in value.split(",") if item.strip())
    return parts if parts else default


@dataclass(slots=True)
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    frame_ms: int = 20
    vad_mode: int = 2
    silence_ms: int = 700
    pre_speech_ms: int = 240
    max_segment_ms: int = 5000
    min_segment_ms: int = 500
    queue_size: int = 512
    min_rms: int = 260
    min_speech_frames: int = 3
    min_voiced_ms: int = 500
    noise_gate_multiplier: float = 1.6
    noise_floor_decay: float = 0.98
    silence_threshold: float = 0.03
    amplitude_smoothing: float = 0.76

    @property
    def frame_size(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)

    @property
    def frame_bytes(self) -> int:
        return self.frame_size * 2


@dataclass(slots=True)
class STTConfig:
    model_size: str = "small.en"
    adaptive_enabled: bool = True
    adaptive_model_size: str = "medium.en"
    adaptive_retry_on_error: bool = True
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "en"
    beam_size: int = 5
    best_of: int = 5
    vad_filter: bool = True
    min_confidence: float = 0.4
    max_no_speech_prob: float = 0.9
    partial_interval_seconds: float = 1.0
    partial_min_audio_ms: int = 1200
    partial_transcripts_enabled: bool = False
    preload_on_startup: bool = True


@dataclass(slots=True)
class MemoryConfig:
    enabled: bool = ENABLE_MEMORY
    persist_dir: Path = field(default_factory=lambda: Path("data") / "memory")
    collection_name: str = "CUDA_memory"
    embedding_model: str = "all-MiniLM-L6-v2"
    short_term_turns: int = 5
    long_term_enabled: bool = False
    retrieval_k: int = 4
    embedding_cache_size: int = 1024
    preload_on_startup: bool = False
    relevance_filter_enabled: bool = True
    workflow_state_limit: int = 8
    metadata_filename: str = "layered_state.json"
    persist_layered_metadata: bool = True


@dataclass(slots=True)
class LLMConfig:
    endpoint: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b-instruct"
    small_model: str = "qwen2.5:3b-instruct"
    large_model: str = "qwen2.5:32b-instruct-q4_K_M"
    timeout_seconds: int = 120
    temperature: float = 0.2
    max_tokens: int = 320
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    stream_responses: bool = True
    auto_select_under_10b: bool = True


@dataclass(slots=True)
class ToolConfig:
    workspace_root: Path = field(default_factory=Path.cwd)
    shell_timeout_seconds: int = 20
    read_max_chars: int = 8000
    network_timeout_seconds: int = 12
    web_search_max_results: int = 5


@dataclass(slots=True)
class TTSConfig:
    enabled: bool = True
    rate: int = 185
    volume: float = 1.0
    backend: str = "piper"
    fallback_backend: str = "piper"
    startup_test_phrase: str = ""
    natural_mode: bool = True
    sentence_pause_seconds: float = 0.2
    comma_pause_seconds: float = 0.1
    rate_jitter: int = 10
    chunk_max_chars: int = 140
    pre_speech_delay_seconds: float = 0.1
    queue_max_size: int = 12
    variation_enabled: bool = True
    speaking_cooldown_seconds: float = 0.3
    piper_binary: str = "piper"
    piper_model_path: str = ""
    piper_speaker_id: int = -1
    coqui_model_name: str = ""
    coqui_speaker_wav: str = ""
    coqui_language: str = "en"
    interruptible: bool = True


@dataclass(slots=True)
class WakeWordConfig:
    enabled: bool = True
    phrase: str = "hey CUDA"
    model_name: str = "hey CUDA"
    aliases: tuple[str, ...] = ("ok CUDA", "hey CUDA", "CUDA")
    threshold: float = 0.4
    patience: int = 1
    chunk_ms: int = 80
    inference_framework: str = "onnx"
    activation_reply: str = ""
    fallback_stt_enabled: bool = True
    fallback_cooldown_seconds: float = 0.8
    command_listen_timeout_seconds: int = 10
    conversation_hold_seconds: int = 15
    timeout_reply: str = "I did not hear a command. Please try again."


@dataclass(slots=True)
class UIConfig:
    enabled: bool = True
    web_only: bool = False
    websocket_host: str = "127.0.0.1"
    websocket_port: int = 8765
    http_port: int = 8766
    fps_hint: int = 60


@dataclass(slots=True)
class AppConfig:
    root_dir: Path
    audio: AudioConfig
    stt: STTConfig
    memory: MemoryConfig
    llm: LLMConfig
    tools: ToolConfig
    tts: TTSConfig
    wakeword: WakeWordConfig
    ui: UIConfig
    assistant_name: str
    user_name: str
    startup_greeting: str
    debug: bool

    @classmethod
    def load(cls, root_dir: Path | None = None) -> "AppConfig":
        resolved_root = (root_dir or Path(__file__).resolve().parent).resolve()
        memory_dir = Path(
            os.getenv("CUDA_MEMORY_DIR", str(resolved_root / "data" / "memory"))
        ).resolve()
        workspace_root = Path(
            os.getenv("CUDA_WORKSPACE", str(resolved_root))
        ).resolve()

        config = cls(
            root_dir=resolved_root,
            audio=AudioConfig(
                sample_rate=_env_int("CUDA_SAMPLE_RATE", 16000),
                channels=_env_int("CUDA_CHANNELS", 1),
                frame_ms=_env_int("CUDA_FRAME_MS", 20),
                vad_mode=_env_int("CUDA_VAD_MODE", 2),
                silence_ms=_env_int("CUDA_SILENCE_MS", 700),
                pre_speech_ms=_env_int("CUDA_PRE_SPEECH_MS", 240),
                max_segment_ms=_env_int("CUDA_MAX_SEGMENT_MS", 5000),
                min_segment_ms=_env_int("CUDA_MIN_SEGMENT_MS", 500),
                queue_size=_env_int("CUDA_AUDIO_QUEUE_SIZE", 512),
                min_rms=_env_int("CUDA_MIN_RMS", 260),
                min_speech_frames=_env_int("CUDA_MIN_SPEECH_FRAMES", 3),
                min_voiced_ms=_env_int("CUDA_MIN_VOICED_MS", 500),
                noise_gate_multiplier=_env_float("CUDA_NOISE_GATE_MULTIPLIER", 1.6),
                noise_floor_decay=_env_float("CUDA_NOISE_FLOOR_DECAY", 0.98),
                silence_threshold=_env_float("CUDA_SILENCE_THRESHOLD", 0.03),
                amplitude_smoothing=_env_float("CUDA_AMPLITUDE_SMOOTHING", 0.76),
            ),
            stt=STTConfig(
                model_size=os.getenv("CUDA_STT_MODEL", "small.en"),
                adaptive_enabled=_env_bool("CUDA_STT_ADAPTIVE_ENABLED", True),
                adaptive_model_size=_env_str("CUDA_STT_ADAPTIVE_MODEL", "medium.en"),
                adaptive_retry_on_error=_env_bool(
                    "CUDA_STT_ADAPTIVE_RETRY_ON_ERROR", True
                ),
                device=os.getenv("CUDA_STT_DEVICE", "cpu"),
                compute_type=os.getenv("CUDA_STT_COMPUTE_TYPE", "int8"),
                language=os.getenv("CUDA_STT_LANGUAGE", "en"),
                beam_size=_env_int("CUDA_STT_BEAM_SIZE", 5),
                best_of=_env_int("CUDA_STT_BEST_OF", 5),
                vad_filter=_env_bool("CUDA_STT_VAD_FILTER", True),
                min_confidence=_env_float("CUDA_STT_MIN_CONFIDENCE", 0.4),
                max_no_speech_prob=_env_float("CUDA_STT_MAX_NO_SPEECH_PROB", 0.9),
                partial_interval_seconds=_env_float("CUDA_STT_PARTIAL_INTERVAL", 1.0),
                partial_min_audio_ms=_env_int("CUDA_STT_PARTIAL_MIN_MS", 1200),
                partial_transcripts_enabled=_env_bool("CUDA_STT_ENABLE_PARTIALS", False),
                preload_on_startup=_env_bool("CUDA_STT_PRELOAD", True),
            ),
            memory=MemoryConfig(
                enabled=_env_bool("CUDA_ENABLE_MEMORY", ENABLE_MEMORY),
                persist_dir=memory_dir,
                collection_name=os.getenv("CUDA_MEMORY_COLLECTION", "CUDA_memory"),
                embedding_model=os.getenv(
                    "CUDA_EMBEDDING_MODEL", "all-MiniLM-L6-v2"
                ),
                short_term_turns=_env_int("CUDA_SHORT_TERM_TURNS", 5),
                long_term_enabled=_env_bool("CUDA_ENABLE_LONG_TERM_MEMORY", False),
                retrieval_k=_env_int("CUDA_RETRIEVAL_K", 4),
                embedding_cache_size=_env_int("CUDA_EMBED_CACHE_SIZE", 1024),
                preload_on_startup=_env_bool("CUDA_MEMORY_PRELOAD", False),
                relevance_filter_enabled=_env_bool(
                    "CUDA_MEMORY_RELEVANCE_FILTER",
                    True,
                ),
                workflow_state_limit=_env_int("CUDA_MEMORY_WORKFLOW_STATE_LIMIT", 8),
                metadata_filename=_env_str(
                    "CUDA_MEMORY_METADATA_FILE",
                    "layered_state.json",
                ),
                persist_layered_metadata=_env_bool(
                    "CUDA_MEMORY_PERSIST_METADATA",
                    True,
                ),
            ),
            llm=LLMConfig(
                endpoint=os.getenv("CUDA_OLLAMA_ENDPOINT", "http://127.0.0.1:11434"),
                model=os.getenv("CUDA_OLLAMA_MODEL", "qwen2.5:3b-instruct"),
                small_model=os.getenv("CUDA_OLLAMA_SMALL_MODEL", "qwen2.5:3b-instruct"),
                large_model=os.getenv(
                    "CUDA_OLLAMA_LARGE_MODEL",
                    "qwen2.5:32b-instruct-q4_K_M",
                ),
                timeout_seconds=_env_int("CUDA_OLLAMA_TIMEOUT", 120),
                temperature=_env_float("CUDA_OLLAMA_TEMPERATURE", 0.2),
                max_tokens=_env_int("CUDA_OLLAMA_MAX_TOKENS", 320),
                max_retries=_env_int("CUDA_OLLAMA_MAX_RETRIES", 3),
                retry_backoff_seconds=_env_float(
                    "CUDA_OLLAMA_BACKOFF_SECONDS", 1.0
                ),
                stream_responses=_env_bool("CUDA_OLLAMA_STREAM", True),
                auto_select_under_10b=_env_bool("CUDA_AUTO_SELECT_MODEL", True),
            ),
            tools=ToolConfig(
                workspace_root=workspace_root,
                shell_timeout_seconds=_env_int("CUDA_SHELL_TIMEOUT", 20),
                read_max_chars=_env_int("CUDA_READ_MAX_CHARS", 8000),
                network_timeout_seconds=_env_int("CUDA_NETWORK_TIMEOUT", 12),
                web_search_max_results=_env_int("CUDA_WEB_MAX_RESULTS", 5),
            ),
            tts=TTSConfig(
                enabled=_env_bool("CUDA_TTS_ENABLED", True),
                rate=_env_int("CUDA_TTS_RATE", 185),
                volume=_env_float("CUDA_TTS_VOLUME", 1.0),
                backend=_env_str(
                    "CUDA_TTS_BACKEND",
                    "piper",
                ).lower(),
                fallback_backend=_env_str("CUDA_TTS_FALLBACK_BACKEND", "piper").lower(),
                startup_test_phrase=_env_str("CUDA_TTS_TEST_PHRASE", ""),
                natural_mode=_env_bool("CUDA_TTS_NATURAL", True),
                sentence_pause_seconds=_env_float("CUDA_TTS_SENTENCE_PAUSE", 0.2),
                comma_pause_seconds=_env_float("CUDA_TTS_COMMA_PAUSE", 0.1),
                rate_jitter=_env_int("CUDA_TTS_RATE_JITTER", 10),
                chunk_max_chars=_env_int("CUDA_TTS_CHUNK_MAX_CHARS", 140),
                pre_speech_delay_seconds=_env_float("CUDA_TTS_PRE_SPEECH_DELAY", 0.1),
                queue_max_size=_env_int("CUDA_TTS_QUEUE_SIZE", 12),
                variation_enabled=_env_bool("CUDA_TTS_VARIATION", True),
                speaking_cooldown_seconds=_env_float(
                    "CUDA_SPEAKING_COOLDOWN", 0.3
                ),
                piper_binary=_env_str(
                    "CUDA_PIPER_BIN",
                    str((resolved_root / "piper" / "piper.exe").resolve()),
                ),
                piper_model_path=_env_str(
                    "CUDA_PIPER_MODEL",
                    str((resolved_root / "piper" / "voice.onnx").resolve()),
                ),
                piper_speaker_id=_env_int("CUDA_PIPER_SPEAKER", -1),
                coqui_model_name=_env_str("CUDA_COQUI_MODEL", ""),
                coqui_speaker_wav=_env_str("CUDA_COQUI_VOICE", ""),
                coqui_language=_env_str("CUDA_COQUI_LANGUAGE", "en"),
                interruptible=_env_bool("CUDA_TTS_INTERRUPTIBLE", True),
            ),
            wakeword=WakeWordConfig(
                enabled=_env_bool("CUDA_WAKEWORD_ENABLED", True),
                phrase=_env_str("CUDA_WAKEWORD_PHRASE", "hey CUDA"),
                model_name=_env_str("CUDA_WAKEWORD_MODEL", "hey CUDA"),
                aliases=_env_list(
                    "CUDA_WAKEWORD_ALIASES",
                    ("ok CUDA", "hey CUDA", "CUDA"),
                ),
                threshold=_env_float("CUDA_WAKEWORD_THRESHOLD", 0.4),
                patience=_env_int("CUDA_WAKEWORD_PATIENCE", 1),
                chunk_ms=_env_int("CUDA_WAKEWORD_CHUNK_MS", 80),
                inference_framework=_env_str(
                    "CUDA_WAKEWORD_INFERENCE", "onnx"
                ).lower(),
                activation_reply=_env_str(
                    "CUDA_WAKEWORD_REPLY", ""
                ),
                fallback_stt_enabled=_env_bool(
                    "CUDA_WAKEWORD_STT_FALLBACK", True
                ),
                fallback_cooldown_seconds=_env_float(
                    "CUDA_WAKEWORD_STT_COOLDOWN", 0.8
                ),
                command_listen_timeout_seconds=_env_int(
                    "CUDA_COMMAND_LISTEN_TIMEOUT", 10
                ),
                conversation_hold_seconds=_env_int(
                    "CUDA_CONVERSATION_HOLD_SECONDS", 15
                ),
                timeout_reply=_env_str(
                    "CUDA_COMMAND_TIMEOUT_REPLY",
                    "I did not hear a command. Please try again.",
                ),
            ),
            ui=UIConfig(
                enabled=_env_bool("CUDA_UI_ENABLED", True),
                web_only=_env_bool("CUDA_WEB_ONLY", False),
                websocket_host=_env_str("CUDA_UI_HOST", "127.0.0.1"),
                websocket_port=_env_int("CUDA_UI_WS_PORT", 8765),
                http_port=_env_int("CUDA_UI_HTTP_PORT", 8766),
                fps_hint=_env_int("CUDA_UI_FPS", 60),
            ),
            assistant_name=_env_str("CUDA_ASSISTANT_NAME", "CUDA"),
            user_name=_env_str("CUDA_USER_NAME", "Zaid"),
            startup_greeting=_env_str(
                "CUDA_STARTUP_GREETING", ""
            ),
            debug=_env_bool("CUDA_DEBUG", False),
        )
        config.prepare_paths()
        return config

    def prepare_paths(self) -> None:
        if self.memory.enabled:
            self.memory.persist_dir.mkdir(parents=True, exist_ok=True)


