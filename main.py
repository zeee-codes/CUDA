from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
from datetime import datetime
import logging
from pathlib import Path
import re
from threading import RLock
import time
import xml.etree.ElementTree as ET
import numpy as np

from audio.input_engine import AudioInputEngine
from audio.recorder import CommandRecorder
from audio.vad import VoiceActivitySegmenter
from audio.wake_utils import detect_wake_and_command, normalize_aliases
from audio.wakeword import WakeWordDetector
from config import AppConfig
from core.command_normalization import normalize_command
from core.execution import CommandExecutionEngine, ExecutionResult
from core.intent_parser import IntentParser, ParsedIntent
from core.multistep import MultiStepOrchestrator, WorkflowResult, WorkflowStep
from core.response_engine import ResponseEngine
from core.router import classify_query, route as route_intent
from core.state import AssistantState, StateManager
from llm.brain import AssistantBrain
from llm.client import OllamaClient
from memory.manager import MemoryManager
from stt.engine import FasterWhisperSTT
from tools.network import NetworkTools
from tts.async_speak import interrupt_speech, last_error as tts_last_error
from tts.async_speak import speak_async, speaking_now, wait_until_idle
from tts.piper_engine import check_piper_ready
from ui.realtime import RealtimeUI
from ui.terminal import TerminalUI
import requests

LOGGER = logging.getLogger(__name__)


class CUDAAssistant:
    def __init__(
        self,
        config: AppConfig,
        text_mode: bool = False,
        stt_test_mode: bool = False,
    ) -> None:
        self.config = config
        self.text_mode = text_mode
        self._stt_test_mode = stt_test_mode
        self._wake_enabled = (
            (not self.text_mode)
            and (not self._stt_test_mode)
            and self.config.wakeword.enabled
        )
        self._wake_aliases = normalize_aliases(self.config.wakeword.aliases)
        self._runtime_lock = RLock()
        self._waiting_for_wake_word = self._wake_enabled
        self._is_speaking = False
        self._ignore_mic_until = 0.0
        self._next_wake_fallback_at = 0.0
        self._pending_state_after_speech: AssistantState | None = None
        self._barge_in_run = 0
        self._barge_in_peak = 0.0
        self._session_active_until: float | None = None
        self._pending_intent_confirmation: ParsedIntent | None = None
        self._pending_intent_expires_at = 0.0
        self._partial_intent_signature = ""
        self._partial_intent_at = 0.0
        self._last_open_app: str | None = None
        self._recent_commands: deque[str] = deque(maxlen=3)
        self._next_partial_transcribe_at = 0.0
        self._last_partial_transcript = ""
        self._active_speech_text = ""
        self._interrupted_response_marker: dict[str, str] | None = None
        self._session_id = f"session-{datetime.now().strftime('%Y%m%d%H%M%S')}"

        self._state = StateManager()
        self._ui = (
            TerminalUI(config.assistant_name, debug=config.debug)
            if not config.ui.web_only
            else None
        )
        self._realtime_ui = (
            RealtimeUI(config.ui, command_handler=self._handle_ui_command)
            if config.ui.enabled
            else None
        )

        self._ollama = OllamaClient(config.llm)
        self._brain = AssistantBrain(self._ollama)
        self._intent_parser = IntentParser()
        self._multistep = MultiStepOrchestrator(
            classify_step=self._classify_multistep_step,
        )
        self._executor = CommandExecutionEngine(config.tools.workspace_root)
        self._network = NetworkTools(config.tools)
        self._response_engine = ResponseEngine(
            update_ui=self._set_response,
            speak_async=self._dispatch_speech_async,
        )

        self._memory = MemoryManager(config.memory)
        if self.config.memory.enabled:
            self._memory.set_active_session_context(session_id=self._session_id)
        # Temporarily disabled to prioritize core action/web/memory reliability.
        self._suggestions_enabled = False

        self._audio: AudioInputEngine | None = None
        self._recorder: CommandRecorder | None = None
        self._segmenter: VoiceActivitySegmenter | None = None
        self._wake_segmenter: VoiceActivitySegmenter | None = None
        self._stt: FasterWhisperSTT | None = None
        self._wakeword: WakeWordDetector | None = None
        if not self.text_mode:
            self._audio = AudioInputEngine(config.audio)
            self._recorder = CommandRecorder(
                config.audio,
                debug_wav_path=(self.config.root_dir / "temp" / "last_command.wav"),
            )
            self._segmenter = VoiceActivitySegmenter(config.audio)
            self._wake_segmenter = VoiceActivitySegmenter(config.audio)
            self._stt = FasterWhisperSTT(config.stt)
            if self._wake_enabled:
                try:
                    self._wakeword = WakeWordDetector(config.audio, config.wakeword)
                except (RuntimeError, ValueError) as exc:
                    self._wakeword = None
                    LOGGER.warning("Wake-word model disabled: %s", exc)

    def run(self) -> None:
        if not self._stt_test_mode:
            self._auto_select_best_model_under_10b()
            self._ollama.assert_ready()
        if self.config.ui.enabled:
            self._realtime_ui.start()
        if self.config.debug and self._ui is not None:
            self._ui.system(f"Realtime UI: {self._realtime_ui.dashboard_url if self._realtime_ui else 'disabled'}")
            self._log_audio_devices()
        if self._ui is not None:
            self._ui.boot(
                wake_enabled=self._wake_enabled,
                wake_phrase=self.config.wakeword.phrase,
            )
        self._warmup_local_models()
        self._push_runtime_settings()
        if not self._stt_test_mode:
            greeting = self.config.startup_greeting.strip() or "Hello boss... CUDA is online."
            if greeting:
                self._emit(greeting, mode="confident")
        try:
            if self._stt_test_mode:
                self._run_stt_test_loop()
            elif self.text_mode:
                self._run_text_loop()
            else:
                self._run_voice_loop()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self._audio is not None:
            self._audio.stop()
        wait_until_idle(timeout=3.0)
        self._refresh_speaking_state()
        if self._realtime_ui is not None:
            self._realtime_ui.stop()

    def _set_state(self, state: AssistantState) -> None:
        self._state.set_state(state)
        if self._ui is not None:
            self._ui.set_state(state.value)
        if self._realtime_ui is not None:
            self._realtime_ui.push(state=state.value)

    def _set_amplitude(self, amplitude: float) -> None:
        self._state.set_amplitude(amplitude)
        if self._realtime_ui is not None:
            self._realtime_ui.push(amplitude=amplitude)

    def _set_transcript(self, transcript: str) -> None:
        self._state.set_transcript(transcript)
        if self._realtime_ui is not None:
            self._realtime_ui.push(transcript=transcript)

    def _set_response(self, response: str) -> None:
        self._state.set_response(response)
        if self._realtime_ui is not None:
            self._realtime_ui.push(response=response)

    def _wake_flags(self) -> tuple[bool, bool]:
        with self._runtime_lock:
            return self._wake_enabled, self._waiting_for_wake_word

    def _set_waiting_for_wake_word(self, waiting: bool | None = None) -> None:
        with self._runtime_lock:
            if waiting is None:
                self._waiting_for_wake_word = self._wake_enabled
            else:
                self._waiting_for_wake_word = bool(waiting)

    def _push_runtime_settings(self, *, models: list[str] | None = None) -> None:
        if self._realtime_ui is None:
            return
        with self._runtime_lock:
            wake_enabled = self._wake_enabled
            model_value = self.config.llm.model
        self._realtime_ui.push(
            wake_word_enabled=wake_enabled,
            model=model_value,
            models=models,
        )

    def _set_wake_mode(self, enabled: bool) -> None:
        desired = bool(enabled)
        with self._runtime_lock:
            self.config.wakeword.enabled = desired
            self._wake_enabled = (
                desired
                and (not self.text_mode)
                and (not self._stt_test_mode)
            )
            self._waiting_for_wake_word = self._wake_enabled
            self._next_wake_fallback_at = 0.0
        if self._wake_segmenter is not None:
            self._wake_segmenter.reset()
        if self._wakeword is not None:
            self._wakeword.reset()
        elif self._wake_enabled and self._audio is not None:
            try:
                self._wakeword = WakeWordDetector(self.config.audio, self.config.wakeword)
            except (RuntimeError, ValueError) as exc:
                self._wakeword = None
                LOGGER.warning("Wake-word model could not be enabled at runtime: %s", exc)
        wake_enabled, _waiting = self._wake_flags()
        self._set_state_after_speech(
            AssistantState.IDLE if wake_enabled else AssistantState.LISTENING
        )

    def _handle_ui_command(self, payload: dict[str, object]) -> dict[str, object] | None:
        def _safe_models() -> list[str]:
            try:
                return self._ollama.list_models()
            except RuntimeError:
                return []

        action = str(payload.get("action", "")).strip().lower()
        if not action:
            return {"ok": False, "error": "Missing action."}

        if action == "get_settings":
            models = _safe_models()
            self._push_runtime_settings(models=models)
            wake_enabled, _waiting = self._wake_flags()
            with self._runtime_lock:
                model_name = self.config.llm.model
            return {
                "ok": True,
                "wake_word_enabled": wake_enabled,
                "model": model_name,
                "models": models,
            }

        if action == "list_models":
            models = _safe_models()
            self._push_runtime_settings(models=models)
            return {"ok": True, "models": models}

        if action == "set_wake_word":
            enabled = bool(payload.get("enabled", False))
            self._set_wake_mode(enabled)
            self._push_runtime_settings()
            wake_enabled, _waiting = self._wake_flags()
            return {"ok": True, "wake_word_enabled": wake_enabled}

        if action == "set_model":
            requested_model = str(payload.get("model", "")).strip()
            if not requested_model:
                return {"ok": False, "error": "Model name is required."}
            try:
                installed = self._ollama.has_model(requested_model)
            except RuntimeError as exc:
                return {"ok": False, "error": str(exc)}
            if not installed:
                models = _safe_models()
                self._push_runtime_settings(models=models)
                return {
                    "ok": False,
                    "error": f"Model {requested_model} is not installed.",
                    "models": models,
                }
            try:
                self._ollama.set_model(requested_model)
            except RuntimeError as exc:
                return {"ok": False, "error": str(exc)}
            with self._runtime_lock:
                self.config.llm.model = requested_model
                self.config.llm.auto_select_under_10b = False
            models = _safe_models()
            self._push_runtime_settings(models=models)
            return {
                "ok": True,
                "model": requested_model,
                "models": models,
            }

        return {"ok": False, "error": f"Unsupported action: {action}"}

    def _dispatch_speech_async(self, text: str, mode: str) -> None:
        self._queue_speech_chunk(text, mode=mode)

    def _warmup_local_models(self) -> None:
        self._set_state(AssistantState.THINKING)
        if self._stt is not None and self.config.stt.preload_on_startup:
            try:
                self._stt.preload()
            except RuntimeError as exc:
                if self._ui is not None:
                    self._ui.error(f"STT warmup failed: {exc}")
                raise

        if (
            not self._stt_test_mode
            and self.config.memory.enabled
            and self.config.memory.preload_on_startup
        ):
            self._memory.warmup()

        if self.config.tts.enabled:
            ready, message = check_piper_ready(
                piper_path=self.config.tts.piper_binary,
                model_path=self.config.tts.piper_model_path,
            )
            if ready:
                print("[TTS] Piper ready")
            else:
                print(message)
                self.config.tts.enabled = False
                if self._ui is not None:
                    self._ui.error(message)
        self._set_state(AssistantState.IDLE)

    def _run_text_loop(self) -> None:
        self._set_state(AssistantState.IDLE)
        if self._ui is not None:
            self._ui.system("Text mode enabled. Type 'exit' to quit.")
        while True:
            self._refresh_speaking_state()
            try:
                user_text = input("You: ").strip()
            except EOFError:
                break
            if not user_text:
                continue

            self._set_transcript(user_text)
            if self._ui is not None:
                self._ui.user(user_text)
            if self._is_exit_phrase(user_text):
                self._emit("Goodbye.", mode="calm")
                break
            self._process_user_text(user_text)

    def _run_stt_test_loop(self) -> None:
        assert self._audio is not None
        assert self._segmenter is not None
        print("[STT TEST] Running STT-only mode. Press Ctrl+C to stop.")

        self._audio.start()
        self._set_state(AssistantState.LISTENING)

        while True:
            packet = self._audio.read_packet(timeout=0.25)
            if packet is None:
                continue
            self._set_amplitude(packet.amplitude)

            was_recording = self._segmenter.in_speech
            segment = self._segmenter.consume(packet.frame)
            if not was_recording and self._segmenter.in_speech:
                self._log_stt_recording_started()

            if segment is None:
                continue

            transcript = self._transcribe_final_segment(
                segment,
                segmenter=self._segmenter,
                min_voiced_ms=self.config.audio.min_voiced_ms,
            )
            if not transcript:
                continue
            self._set_transcript(transcript)
            print(f"[STT TEST] {transcript}")

    def _segment_duration_seconds(self, segment: bytes) -> float:
        return len(segment) / float(max(1, self.config.audio.sample_rate) * 2)

    @staticmethod
    def _log_stt_recording_started() -> None:
        print("[STT] Recording started")

    @staticmethod
    def _log_stt_recording_stopped(duration_seconds: float) -> None:
        print("[STT] Recording stopped")
        print(f"[STT] Duration: {duration_seconds:.2f} sec")

    @staticmethod
    def _log_stt_transcribed(text: str) -> None:
        print(f"[STT] Transcribed: \"{text}\"")

    @staticmethod
    def _looks_like_short_command(normalized_text: str) -> bool:
        if not normalized_text:
            return False
        if normalized_text.startswith(("open ", "launch ", "run ", "start ")):
            return True
        if normalized_text in {"what time is it", "what date is it", "system status"}:
            return True
        return False

    def _transcribe_final_segment(
        self,
        segment: bytes | None,
        *,
        segmenter: VoiceActivitySegmenter,
        min_voiced_ms: int,
    ) -> str:
        if not segment:
            return ""

        duration_ms = segmenter.last_segment_duration_ms
        voiced_ms = segmenter.last_segment_voiced_ms
        if duration_ms <= 0:
            duration_ms = int(round(self._segment_duration_seconds(segment) * 1000.0))
        if voiced_ms <= 0:
            voiced_ms = duration_ms

        self._log_stt_recording_stopped(duration_ms / 1000.0)

        text = self._transcribe_segment(segment)
        if not text:
            return ""

        normalized = normalize_command(text)
        if voiced_ms < max(0, min_voiced_ms) and not self._looks_like_short_command(normalized):
            return ""

        self._log_stt_transcribed(text)
        return text

    def _run_voice_loop(self) -> None:
        assert self._audio is not None
        assert self._wake_segmenter is not None
        assert self._stt is not None
        assert self._recorder is not None

        self._audio.start()
        self._set_waiting_for_wake_word()
        with self._runtime_lock:
            self._next_wake_fallback_at = 0.0
        self._session_active_until = None

        wake_enabled, _waiting = self._wake_flags()
        self._set_state(AssistantState.IDLE if wake_enabled else AssistantState.LISTENING)

        while True:
            self._refresh_speaking_state()
            packet = self._audio.read_packet(timeout=0.25)
            if packet is None:
                continue
            now = time.monotonic()
            self._set_amplitude(packet.amplitude)

            if self._is_speaking:
                if self.config.tts.interruptible:
                    self._handle_barge_in(
                        packet.amplitude,
                        is_silent=packet.is_silent,
                    )
                continue

            if now < self._ignore_mic_until:
                continue

            frame = packet.frame
            inline_command: str | None = None
            wake_enabled, waiting_for_wake = self._wake_flags()
            if wake_enabled and waiting_for_wake:
                activated, inline_command = self._check_wake_activation(frame)
                if not activated:
                    continue
                self._set_waiting_for_wake_word(False)
                self._wake_segmenter.reset()

            if not wake_enabled and packet.is_silent:
                continue

            command_text = inline_command
            if not command_text:
                print("[SYS] Recording started...")
                print("🎤 Listening...")
                self._set_state(AssistantState.LISTENING)
                try:
                    recorded_audio = self._record_command_audio()
                except RuntimeError as exc:
                    LOGGER.error("Recording failed: %s", exc)
                    self._set_waiting_for_wake_word()
                    wake_enabled, _waiting = self._wake_flags()
                    self._set_state(
                        AssistantState.IDLE if wake_enabled else AssistantState.LISTENING
                    )
                    continue
                if recorded_audio is None:
                    self._set_waiting_for_wake_word()
                    wake_enabled, _waiting = self._wake_flags()
                    self._set_state(AssistantState.IDLE if wake_enabled else AssistantState.LISTENING)
                    continue

                print("⚡ Processing...")
                self._set_state(AssistantState.THINKING)
                command_text = self._transcribe_recorded_audio(recorded_audio)
                if not command_text:
                    self._set_waiting_for_wake_word()
                    wake_enabled, _waiting = self._wake_flags()
                    self._set_state(AssistantState.IDLE if wake_enabled else AssistantState.LISTENING)
                    continue
            else:
                self._log_stt_transcribed(command_text)
                self._set_state(AssistantState.THINKING)

            self._set_transcript(command_text)
            if self._ui is not None:
                self._ui.user(command_text)
            if self._is_exit_phrase(command_text):
                self._emit("Goodbye.", mode="calm")
                break

            self._process_user_text(command_text)
            self._set_waiting_for_wake_word()
            wake_enabled, _waiting = self._wake_flags()
            self._set_state_after_speech(AssistantState.IDLE if wake_enabled else AssistantState.LISTENING)

    def _record_command_audio(self) -> "np.ndarray | None":
        assert self._audio is not None
        assert self._recorder is not None
        self._audio.stop()
        try:
            return self._recorder.record_command()
        finally:
            self._audio.start()

    def _transcribe_recorded_audio(self, audio: "np.ndarray") -> str:
        clipped = np.clip(audio, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        text = self._transcribe_segment(pcm16.tobytes())
        if text:
            print(f"[STT] \"{text}\"")
        return text

    def _transcribe_segment(self, segment: bytes | None) -> str:
        if not segment:
            return ""
        assert self._stt is not None
        last_error: RuntimeError | None = None
        for _attempt in range(2):
            try:
                result = self._stt.transcribe_with_meta(segment, partial=False)
                return result.text
            except RuntimeError as exc:
                last_error = exc
                continue
        if last_error is not None:
            LOGGER.debug("STT final transcription failed: %s", last_error)
        return ""

    def _maybe_publish_partial_transcript(self) -> bool:
        if self._segmenter is None or self._stt is None:
            return False

        now = time.monotonic()
        if now < self._next_partial_transcribe_at:
            return False

        active_segment = self._segmenter.peek_active_segment(
            min_audio_ms=self.config.stt.partial_min_audio_ms
        )
        if not active_segment:
            return False

        self._next_partial_transcribe_at = now + max(
            0.4, self.config.stt.partial_interval_seconds
        )
        try:
            partial = self._stt.transcribe_partial_pcm16(active_segment)
        except RuntimeError:
            return False

        if not partial or partial == self._last_partial_transcript:
            return False
        self._last_partial_transcript = partial
        self._set_transcript(partial)
        return self._maybe_handle_partial_intent(partial)

    def _maybe_handle_partial_intent(self, partial_text: str) -> bool:
        normalized = normalize_command(partial_text)
        if not normalized:
            self._partial_intent_signature = ""
            return False

        parsed = self._intent_parser.parse(normalized)
        if not parsed.actionable or parsed.confidence < 0.90:
            self._partial_intent_signature = ""
            return False

        signature = f"{parsed.action}:{parsed.target or ''}"
        now = time.monotonic()
        if (
            signature == self._partial_intent_signature
            and (now - self._partial_intent_at) <= 1.2
        ):
            assert self._segmenter is not None
            self._segmenter.reset()
            self._partial_intent_signature = ""
            self._execute_intent(parsed)
            return True

        self._partial_intent_signature = signature
        self._partial_intent_at = now
        return False

    def _handle_barge_in(self, amplitude: float, *, is_silent: bool = False) -> bool:
        if not self.config.tts.interruptible:
            return False
        threshold = max(0.08, self.config.audio.silence_threshold * 4.0)
        if is_silent or amplitude < threshold:
            self._barge_in_run = 0
            self._barge_in_peak = 0.0
            return False

        self._barge_in_run += 1
        self._barge_in_peak = max(self._barge_in_peak, amplitude)

        if self._barge_in_run < 3 or self._barge_in_peak < (threshold * 1.05):
            return False

        self._barge_in_run = 0
        self._barge_in_peak = 0.0
        if not interrupt_speech():
            return False
        self._finalize_speaking(interrupted=True)
        return True

    def _check_wake_activation(self, frame: bytes) -> tuple[bool, str | None]:
        if self._wakeword is not None and self._wakeword.consume(frame):
            return True, None

        if not self.config.wakeword.fallback_stt_enabled:
            return False, None
        if time.monotonic() < self._next_wake_fallback_at:
            return False, None

        assert self._wake_segmenter is not None
        was_recording = self._wake_segmenter.in_speech
        wake_segment = self._wake_segmenter.consume(frame)
        if not was_recording and self._wake_segmenter.in_speech:
            self._log_stt_recording_started()
        if wake_segment is None:
            return False, None

        self._next_wake_fallback_at = (
            time.monotonic() + self.config.wakeword.fallback_cooldown_seconds
        )
        wake_text = self._transcribe_final_segment(
            wake_segment,
            segmenter=self._wake_segmenter,
            min_voiced_ms=max(400, self.config.audio.min_voiced_ms - 100),
        )
        if not wake_text:
            return False, None

        activated, inline_command = detect_wake_and_command(
            transcript=wake_text,
            aliases=self._wake_aliases,
        )
        return activated, inline_command

    def _process_user_text(self, user_text: str) -> None:
        self._set_state(AssistantState.THINKING)
        normalized_text = normalize_command(user_text)

        if self._is_low_signal_utterance(normalized_text):
            wake_enabled, _waiting = self._wake_flags()
            if self.text_mode:
                fallback_state = AssistantState.IDLE
            elif (
                wake_enabled
                and self._session_active_until is not None
                and time.monotonic() < self._session_active_until
            ):
                fallback_state = AssistantState.ACTIVE
            else:
                fallback_state = AssistantState.LISTENING
            self._set_state_after_speech(fallback_state)
            return

        try:
            model_switch_reply = self._maybe_switch_model(normalized_text)
            if model_switch_reply is not None:
                self._emit(model_switch_reply, mode="assistant")
                return

            decision = classify_query(normalized_text)
            if decision.kind == "memory" and self._handle_memory_request(normalized_text):
                return
            if decision.kind == "multi_step" and self._handle_multi_step(normalized_text):
                return

            if decision.kind == "execution":
                if self._is_multi_step_query(normalized_text) and self._handle_multi_step(normalized_text):
                    return
                execution_text = self._normalize_execution_query(normalized_text)
                parsed = self._intent_parser.parse(execution_text)
                if parsed.actionable:
                    self._handle_actionable_intent(parsed)
                else:
                    self._emit(
                        "I couldn't parse that executable command. Try 'open <app>' or 'open <url>'.",
                        mode="assistant",
                        route_label="COMMAND",
                    )
                return

            if decision.kind == "web":
                self._answer_with_online_sources(normalized_text)
                return

            route_label = decision.route_label or "SMALL_LLM"
            context_block = self._memory.build_context_block(normalized_text)
            selected_model = self._brain.resolve_model_for_route_label(route_label)
            LOGGER.debug(
                "LLM route=%s model=%s",
                route_label,
                selected_model,
            )

            if self.config.llm.stream_responses and not self.text_mode:
                response = self._stream_chat_response(
                    normalized_text,
                    context_block,
                    model=selected_model,
                    voice_mode="friendly",
                    route_label=route_label,
                )
            else:
                assistant_text = self._brain.chat(
                    normalized_text,
                    context_block,
                    model=selected_model,
                )
                response = self._extract_response_text(assistant_text)
                self._emit(
                    response,
                    mode="friendly",
                    route_label=route_label,
                )

            if self.config.memory.enabled and response:
                self._memory.remember_turn(user_text=normalized_text, assistant_text=response)
        except Exception as exc:
            LOGGER.exception("Command processing failure: %s", exc)
            self._emit("I hit an internal error while processing that.", mode="alert")

    @staticmethod
    def _classify_multistep_step(step_text: str) -> tuple[str, str]:
        decision = classify_query(step_text)
        return decision.kind, decision.route_label

    def _handle_multi_step(self, normalized_text: str) -> bool:
        workflow = self._multistep.execute(
            normalized_text,
            execute_step=self._execute_multistep_step,
        )
        if not workflow.plan.is_multistep:
            return False

        self._record_multistep_workflow(workflow)
        pending_next_step = self._infer_next_step_from_workflow_result(workflow)
        mode = "focused" if workflow.summary.all_succeeded else "assistant"
        self._emit(
            workflow.response,
            mode=mode,
            suggestion_context={
                "route_kind": "multi_step",
                "user_text": normalized_text,
                "confidence": 0.84,
                "metadata": {
                    "pending_next_step": pending_next_step,
                    "completed_steps": workflow.summary.completed_steps,
                    "total_steps": workflow.summary.total_steps,
                    "all_succeeded": workflow.summary.all_succeeded,
                },
            },
        )
        if self.config.memory.enabled and workflow.response:
            self._memory.remember_turn(
                user_text=normalized_text,
                assistant_text=workflow.response,
            )
        return True

    def _record_multistep_workflow(self, workflow: WorkflowResult) -> None:
        if not self.config.memory.enabled:
            return

        task_name = workflow.plan.input_text.strip() or workflow.plan.understood_text.strip()
        self._remember_task_context(
            task_name,
            topic="multi_step",
            metadata={
                "status": "in_progress",
                "route": "multi_step",
            },
        )

        self._memory.add_workflow_state(
            "understand",
            status="done",
            details={
                "input": workflow.plan.input_text,
                "normalized": workflow.plan.understood_text,
            },
        )
        self._memory.add_workflow_state(
            "decide",
            status="done",
            details={
                "steps": [step.text for step in workflow.plan.steps],
                "step_count": len(workflow.plan.steps),
            },
        )
        for observation in workflow.observations:
            status = "done" if observation.success else "blocked"
            self._memory.add_workflow_state(
                "observe",
                status=status,
                details={
                    "step": observation.step.index,
                    "kind": observation.step.kind,
                    "instruction": observation.step.text,
                    "success": observation.success,
                    "output": observation.output[:220],
                },
            )
        self._memory.add_workflow_state(
            "respond",
            status="done",
            details={
                "completed_steps": workflow.summary.completed_steps,
                "total_steps": workflow.summary.total_steps,
                "all_succeeded": workflow.summary.all_succeeded,
            },
        )

        pending_next_step = self._infer_next_step_from_workflow_result(workflow)
        final_status = "done" if workflow.summary.all_succeeded else "blocked"
        workflow_metadata: dict[str, Any] = {
            "status": final_status,
            "route": "multi_step",
            "completed_steps": workflow.summary.completed_steps,
            "total_steps": workflow.summary.total_steps,
            "all_succeeded": workflow.summary.all_succeeded,
            "pending_next_step": pending_next_step,
        }
        self._remember_task_context(
            task_name,
            topic="multi_step",
            metadata=workflow_metadata,
        )

    def _execute_multistep_step(self, step: WorkflowStep) -> tuple[bool, str]:
        normalized_step = normalize_command(step.text)
        if not normalized_step:
            return False, "That step was empty."

        try:
            model_switch_reply = self._maybe_switch_model(normalized_step)
            if model_switch_reply is not None:
                return True, model_switch_reply

            if step.kind == "memory":
                matches = self._memory.retrieve(normalized_step, top_k=3)
                memory_response = self._format_memory_retrieval(matches)
                if not memory_response:
                    return False, "I don't have that in memory yet."
                return True, memory_response

            if step.kind == "web" or self._should_use_online_mode(normalized_step):
                response = self._build_online_answer(normalized_step)
                if not response:
                    return False, "I couldn't gather online sources for that step."
                if response.strip() == "I couldn't access the internet.":
                    return False, response
                return True, response

            rewritten_step = self._apply_contextual_command_memory(normalized_step)
            parsed = self._intent_parser.parse(rewritten_step)
            if parsed.actionable:
                if parsed.confidence < 0.55:
                    phrase = self._intent_phrase(parsed)
                    return False, f"I wasn't confident enough to execute {phrase}."
                result = self._execute_intent_result(parsed)
                return result.success, result.response

            route_label = step.route_label or route_intent(rewritten_step)
            if route_label == "COMMAND":
                return False, "That step looked like a command, but it was not actionable."

            response = self._build_chat_answer(
                rewritten_step,
                route_label=route_label,
            )
            if not response:
                return False, "I couldn't generate a response for that step."
            return True, response
        except Exception as exc:
            LOGGER.exception(
                "Multi-step execution failure on step %s: %s",
                step.index,
                exc,
            )
            return False, f"I hit an internal error while running step {step.index}."

    def _handle_actionable_intent(self, parsed: ParsedIntent) -> None:
        self._pending_intent_confirmation = None
        self._execute_intent(parsed)

    def _handle_pending_confirmation(self, normalized_text: str) -> bool:
        _ = normalized_text
        return False

    @staticmethod
    def _normalize_execution_query(normalized_text: str) -> str:
        if normalized_text.startswith("launch "):
            return f"open {normalized_text[7:].strip()}".strip()
        if normalized_text.startswith("start "):
            return f"open {normalized_text[6:].strip()}".strip()
        return normalized_text

    def _handle_memory_request(self, normalized_text: str) -> bool:
        if not self.config.memory.enabled:
            self._emit("I don't have that in memory yet.", mode="assistant")
            return True

        continuation_markers = ("continue", "resume", "where we left off")
        if any(marker in normalized_text for marker in continuation_markers):
            return self._handle_resume_request(normalized_text)

        matches = self._memory.retrieve(normalized_text, top_k=3)
        response = self._format_memory_retrieval(matches)
        if not response:
            response = "I don't have that in memory yet."
        self._emit(response, mode="assistant")
        self._memory.remember_turn(user_text=normalized_text, assistant_text=response)
        return True

    @staticmethod
    def _format_memory_retrieval(matches: Sequence[object]) -> str:
        if not matches:
            return ""
        lines: list[str] = ["From memory:"]
        for idx, item in enumerate(matches[:3], start=1):
            user_text = str(getattr(item, "user_text", "")).strip()
            assistant_text = str(getattr(item, "assistant_text", "")).strip()
            if not user_text and not assistant_text:
                continue
            compact_assistant = " ".join(assistant_text.split())
            if len(compact_assistant) > 150:
                compact_assistant = f"{compact_assistant[:147].rstrip()}..."
            lines.append(
                f"{idx}. You asked: {user_text} | I answered: {compact_assistant}"
            )
        return "\n".join(lines).strip() if len(lines) > 1 else ""

    def _handle_resume_request(self, normalized_text: str) -> bool:
        if not self.config.memory.enabled:
            self._emit("I can only continue tasks when memory is enabled.", mode="assistant")
            return True

        active_context = self._memory.get_active_session_context()
        last_task_context = self._memory.get_last_active_task_context()
        recent_workflow = self._memory.get_recent_workflow_state(limit=8)
        recent_turns = self._memory.recent_turns()

        candidate, clarification = self._select_resume_candidate(
            normalized_text,
            active_context=active_context,
            last_task_context=last_task_context if isinstance(last_task_context, dict) else {},
        )
        if clarification:
            self._emit(clarification, mode="assistant")
            return True
        if candidate is None:
            memory_summary = self._build_recent_memory_summary(recent_turns)
            if memory_summary:
                self._emit(memory_summary, mode="assistant")
            else:
                self._emit("I don't have that in memory yet.", mode="assistant")
            return True

        task_name = str(candidate.get("task", "")).strip()
        topic = str(candidate.get("topic", "")).strip() or "task"
        metadata_value = candidate.get("metadata")
        metadata = deepcopy(metadata_value) if isinstance(metadata_value, dict) else {}

        summary = self._build_continuation_summary(
            task_name=task_name,
            topic=topic,
            metadata=metadata,
            workflow_state=recent_workflow,
            active_context=active_context,
        )
        next_step = self._infer_resume_next_step(
            task_name=task_name,
            metadata=metadata,
            workflow_state=recent_workflow,
        )

        execution_result: ExecutionResult | None = None
        executed_step = ""
        if next_step:
            execution_result = self._execute_safe_resume_step(next_step)
            if execution_result is not None:
                executed_step = next_step

        lines = [f"Continuing {task_name}."]
        if summary:
            lines.append(summary)
        if execution_result is not None and executed_step:
            lines.append(f"Executed next step: {executed_step}.")
            lines.append(execution_result.response)
            if execution_result.success:
                metadata["pending_next_step"] = ""
                metadata["status"] = "in_progress"
            else:
                metadata["pending_next_step"] = executed_step
                metadata["status"] = "blocked"
        elif next_step:
            metadata["pending_next_step"] = next_step
            lines.append(f"Next safe step: {next_step}.")
        else:
            lines.append("Context restored. Share the next instruction when ready.")

        metadata["last_resume_command"] = normalized_text
        self._remember_task_context(
            task_name,
            topic=topic,
            metadata=metadata,
        )

        response = "\n".join(lines).strip()
        mode = "focused" if execution_result is not None and execution_result.success else "assistant"
        route_label = "COMMAND" if execution_result is not None else None
        self._emit(
            response,
            mode=mode,
            route_label=route_label,
            suggestion_context={
                "route_kind": "resume",
                "user_text": normalized_text,
                "confidence": 0.88,
                "metadata": {
                    "task_name": task_name,
                    "pending_next_step": metadata.get("pending_next_step", ""),
                    "completed_steps": metadata.get("completed_steps"),
                    "total_steps": metadata.get("total_steps"),
                    "all_succeeded": metadata.get("all_succeeded"),
                    "direct_completion": bool(
                        execution_result is not None and execution_result.success
                    ),
                },
            },
        )
        self._memory.remember_turn(user_text=normalized_text, assistant_text=response)
        return True

    @staticmethod
    def _extract_resume_hint(normalized_text: str) -> str:
        hint = normalized_text.strip()
        hint = re.sub(r"^(?:continue|resume|pick up)\s*", "", hint)
        hint = re.sub(r"^(?:where we left off|from where we left off)\b", "", hint).strip()
        hint = re.sub(r"^(?:on|with|about)\s+", "", hint)
        hint = re.sub(r"^(?:the\s+)?(?:project|task|work)\b", "", hint).strip()
        hint = re.sub(r"\bwhere we left off\b", "", hint).strip()
        return hint.strip(" .")

    @staticmethod
    def _task_hint_score(task_name: str, hint: str) -> int:
        normalized_task = " ".join(task_name.lower().split())
        normalized_hint = " ".join(hint.lower().split())
        if not normalized_task or not normalized_hint:
            return 0

        score = 0
        if normalized_hint in normalized_task:
            score += 3
        hint_tokens = set(normalized_hint.split())
        task_tokens = set(normalized_task.split())
        score += len(hint_tokens & task_tokens)
        return score

    @staticmethod
    def _parse_iso_timestamp(value: object) -> datetime | None:
        if not isinstance(value, str):
            return None
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            return None

    @staticmethod
    def _build_resume_clarification(candidates: Sequence[dict[str, Any]]) -> str:
        options = [str(item.get("task", "")).strip() for item in candidates]
        options = [item for item in options if item]
        if not options:
            return "I found multiple recent tasks. Which one should I continue?"
        listing = ", ".join(options[:3])
        return f"I found multiple recent tasks: {listing}. Which one should I continue?"

    @staticmethod
    def _build_recent_memory_summary(turns: Sequence[Any]) -> str:
        recent_pairs: list[tuple[str, str]] = []
        for turn in tuple(turns)[-3:]:
            user_text = str(getattr(turn, "user_text", "")).strip()
            assistant_text = str(getattr(turn, "assistant_text", "")).strip()
            if not user_text or not assistant_text:
                continue
            recent_pairs.append((user_text, assistant_text))
        if not recent_pairs:
            return ""

        last_user, last_assistant = recent_pairs[-1]
        brief = " ".join(last_assistant.split())
        if len(brief) > 180:
            brief = f"{brief[:177].rstrip()}..."
        return (
            "From memory, your last topic was: "
            f"{last_user}. My latest response was: {brief}"
        )

    @staticmethod
    def _collect_resume_candidates(
        *,
        active_context: dict[str, Any],
        last_task_context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []

        def upsert_candidate(
            *,
            task: str,
            topic: str,
            updated_at: object,
            metadata: object,
            source: str,
        ) -> None:
            cleaned_task = task.strip()
            if not cleaned_task:
                return

            existing = next(
                (
                    item
                    for item in candidates
                    if str(item.get("task", "")).strip().lower() == cleaned_task.lower()
                ),
                None,
            )
            metadata_dict = deepcopy(metadata) if isinstance(metadata, dict) else {}
            if existing is None:
                candidates.append(
                    {
                        "task": cleaned_task,
                        "topic": topic.strip(),
                        "updated_at": updated_at,
                        "metadata": metadata_dict,
                        "source": source,
                    }
                )
                return

            if source == "active":
                existing["source"] = source
            if topic and not existing.get("topic"):
                existing["topic"] = topic.strip()
            if updated_at and not existing.get("updated_at"):
                existing["updated_at"] = updated_at
            merged_metadata = deepcopy(existing.get("metadata", {}))
            if isinstance(merged_metadata, dict):
                merged_metadata.update(metadata_dict)
                existing["metadata"] = merged_metadata

        if isinstance(active_context, dict):
            upsert_candidate(
                task=str(active_context.get("active_task", "")),
                topic=str(active_context.get("active_topic", "")),
                updated_at=active_context.get("updated_at"),
                metadata=active_context.get("metadata"),
                source="active",
            )
        if isinstance(last_task_context, dict):
            upsert_candidate(
                task=str(last_task_context.get("task", "")),
                topic=str(last_task_context.get("topic", "")),
                updated_at=last_task_context.get("updated_at"),
                metadata=last_task_context.get("metadata"),
                source="last",
            )
        return candidates

    def _select_resume_candidate(
        self,
        normalized_text: str,
        *,
        active_context: dict[str, Any],
        last_task_context: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None]:
        candidates = self._collect_resume_candidates(
            active_context=active_context,
            last_task_context=last_task_context,
        )
        if not candidates:
            return None, None

        hint = self._extract_resume_hint(normalized_text)
        if hint:
            scored = [
                (self._task_hint_score(str(item.get("task", "")), hint), item)
                for item in candidates
            ]
            best_score = max(score for score, _candidate in scored)
            if best_score > 0:
                winners = [candidate for score, candidate in scored if score == best_score]
                if len(winners) == 1:
                    return winners[0], None
                return None, self._build_resume_clarification(winners)
            return None, self._build_resume_clarification(candidates)

        if len(candidates) == 1:
            return candidates[0], None

        first, second = candidates[0], candidates[1]
        if str(first.get("task", "")).strip().lower() == str(second.get("task", "")).strip().lower():
            return first, None

        first_ts = self._parse_iso_timestamp(first.get("updated_at"))
        second_ts = self._parse_iso_timestamp(second.get("updated_at"))
        if first_ts is not None and second_ts is not None and first_ts != second_ts:
            return (first if first_ts > second_ts else second), None
        if first_ts is not None and second_ts is None:
            return first, None
        if second_ts is not None and first_ts is None:
            return second, None
        return None, self._build_resume_clarification(candidates)

    @staticmethod
    def _latest_relevant_workflow_state(
        task_name: str,
        workflow_state: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        normalized_task = task_name.strip().lower()
        for entry in reversed(tuple(workflow_state)):
            if not isinstance(entry, dict):
                continue
            entry_task = str(entry.get("active_task", "")).strip().lower()
            if entry_task and normalized_task and entry_task != normalized_task:
                continue
            return entry
        return None

    def _build_continuation_summary(
        self,
        *,
        task_name: str,
        topic: str,
        metadata: dict[str, Any],
        workflow_state: Sequence[dict[str, Any]],
        active_context: dict[str, Any],
    ) -> str:
        summary_parts: list[str] = []
        if topic:
            summary_parts.append(f"Topic: {topic}.")

        completed_steps = metadata.get("completed_steps")
        total_steps = metadata.get("total_steps")
        if isinstance(completed_steps, int) and isinstance(total_steps, int) and total_steps > 0:
            summary_parts.append(f"Progress: {completed_steps}/{total_steps} steps.")

        latest_workflow = self._latest_relevant_workflow_state(task_name, workflow_state)
        if latest_workflow is not None:
            state_value = str(latest_workflow.get("state", "")).strip() or "unknown"
            status_value = str(latest_workflow.get("status", "")).strip() or "unknown"
            summary_parts.append(f"Last state: {state_value} ({status_value}).")

        interrupted_marker = None
        if isinstance(active_context, dict):
            context_metadata = active_context.get("metadata")
            if isinstance(context_metadata, dict):
                interrupted_marker = context_metadata.get("interrupted_response")
        if isinstance(interrupted_marker, dict):
            interrupted_text = str(interrupted_marker.get("response", "")).strip()
            compact = " ".join(interrupted_text.split())
            if compact:
                if len(compact) > 120:
                    compact = f"{compact[:117].rstrip()}..."
                summary_parts.append(f"Interrupted reply: {compact}")

        return " ".join(summary_parts).strip()

    @staticmethod
    def _infer_resume_next_step(
        *,
        task_name: str,
        metadata: dict[str, Any],
        workflow_state: Sequence[dict[str, Any]],
    ) -> str:
        pending = metadata.get("pending_next_step")
        if isinstance(pending, str) and pending.strip():
            return pending.strip()

        normalized_task = task_name.strip().lower()
        for entry in reversed(tuple(workflow_state)):
            if not isinstance(entry, dict):
                continue
            entry_task = str(entry.get("active_task", "")).strip().lower()
            if entry_task and normalized_task and entry_task != normalized_task:
                continue

            status = str(entry.get("status", "")).strip().lower()
            if status not in {"blocked", "in_progress", "running"}:
                continue

            details = entry.get("details")
            if not isinstance(details, dict):
                continue
            for key in ("next_step", "instruction", "command"):
                value = details.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return ""

    def _execute_safe_resume_step(self, step_text: str) -> ExecutionResult | None:
        parsed = self._intent_parser.parse(step_text)
        if not parsed.actionable or parsed.confidence < 0.90:
            return None
        return self._execute_intent_result(parsed)

    @staticmethod
    def _infer_next_step_from_workflow_result(workflow: WorkflowResult) -> str:
        if workflow.summary.failed_step_index is not None:
            for observation in workflow.observations:
                if observation.step.index == workflow.summary.failed_step_index:
                    return observation.step.text.strip()
        if workflow.summary.completed_steps < workflow.summary.total_steps:
            next_index = workflow.summary.completed_steps + 1
            for step in workflow.plan.steps:
                if step.index == next_index:
                    return step.text.strip()
        return ""

    def _remember_task_context(
        self,
        task: str,
        *,
        topic: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self.config.memory.enabled:
            return
        task_name = task.strip()
        if not task_name:
            return
        payload = deepcopy(metadata) if metadata is not None else {}
        self._memory.set_active_session_context(
            session_id=self._session_id,
            active_task=task_name,
            active_topic=topic.strip(),
            metadata=payload,
        )
        self._memory.set_last_active_task_context(
            task_name,
            topic=topic.strip(),
            session_id=self._session_id,
            metadata=payload,
        )

    @staticmethod
    def _split_compound_commands(normalized_text: str) -> list[str]:
        return MultiStepOrchestrator.split_chain(normalized_text)

    def _is_multi_step_query(self, normalized_text: str) -> bool:
        return len(self._split_compound_commands(normalized_text)) > 1

    def _apply_contextual_command_memory(self, normalized_text: str) -> str:
        if normalized_text.startswith("search for "):
            query = normalized_text[len("search for ") :].strip()
        elif normalized_text.startswith("search "):
            query = normalized_text[len("search ") :].strip()
        else:
            return normalized_text

        if not query:
            return normalized_text
        encoded_query = query.replace(" ", "+")
        return f"open https://www.google.com/search?q={encoded_query}"

    @staticmethod
    def _intent_phrase(parsed: ParsedIntent) -> str:
        target = parsed.target or ""
        if parsed.action == "open_app":
            return f"open {target}".strip()
        if parsed.action == "open_path":
            return f"open path {target}".strip()
        if parsed.action == "open_url":
            return f"open {target}".strip()
        if parsed.action == "system_query":
            return f"system {target}".strip()
        return parsed.normalized_text or parsed.action

    @staticmethod
    def _is_low_signal_utterance(normalized_text: str) -> bool:
        tokens = normalized_text.split()
        if not tokens:
            return True

        filler_tokens = {
            "a",
            "and",
            "boss",
            "do",
            "hey",
            "hmm",
            "just",
            "let",
            "lets",
            "like",
            "ok",
            "okay",
            "please",
            "so",
            "soo",
            "then",
            "to",
            "uh",
            "um",
            "well",
            "yeah",
            "yes",
        }
        if len(tokens) <= 3 and all(token in filler_tokens for token in tokens):
            return True
        return False

    def _apply_proactive_suggestions(
        self,
        response: str,
        *,
        route_label: str | None = None,
        suggestion_context: dict[str, object] | None = None,
    ) -> str:
        _ = route_label
        _ = suggestion_context
        # Temporarily bypass suggestions during recovery to keep core execution flow deterministic.
        return response

    def _stream_chat_response(
        self,
        normalized_text: str,
        context_block: str,
        *,
        model: str,
        voice_mode: str,
        route_label: str | None = None,
        suggestion_context: dict[str, object] | None = None,
    ) -> str:
        assembled = ""
        saw_token = False

        for token in self._brain.chat_stream(normalized_text, context_block, model=model):
            if not token:
                continue
            saw_token = True
            assembled += token
            response_so_far = self._extract_response_text(assembled)
            if response_so_far:
                self._set_response(
                    self._response_engine.style(
                        response_so_far,
                        mode=voice_mode,
                        route_label=route_label,
                        finalize=False,
                    )
                )

        if not saw_token:
            fallback = "I could not generate a reply right now."
            self._emit(fallback, mode="alert")
            return fallback

        final_response = self._extract_response_text(assembled)
        if not final_response:
            final_response = "I could not generate a reply right now."
        final_response = self._apply_proactive_suggestions(
            final_response,
            route_label=route_label,
            suggestion_context=suggestion_context,
        )

        final_response = self._response_engine.respond(
            final_response,
            mode=voice_mode,
            speak=self.config.tts.enabled,
            route_label=route_label,
        )
        if self._ui is not None:
            self._ui.assistant(final_response)
        if not self.config.tts.enabled:
            self._set_state(AssistantState.IDLE)
        return final_response

    @staticmethod
    def _extract_speakable_chunks(buffer: str) -> tuple[list[str], str]:
        working = buffer.strip()
        if not working:
            return [], ""

        ready: list[str] = []
        while True:
            match = re.search(r"[.!?](?:\s+|$)", working)
            if match is None:
                break
            candidate = working[: match.end()].strip()
            if len(candidate) < 20 and not candidate.endswith("?"):
                break
            ready.append(candidate)
            working = working[match.end() :].strip()

        if len(working) > 180:
            split_points = [working.rfind(", "), working.rfind("; "), working.rfind(": ")]
            split_at = max(split_points)
            if split_at > 40:
                ready.append(working[: split_at + 1].strip())
                working = working[split_at + 1 :].strip()

        return ready, working

    def _queue_speech_chunk(self, text: str, *, mode: str) -> None:
        _ = mode
        message = text.strip()
        if not message:
            return
        if not self.config.tts.enabled:
            return

        if self._is_speaking:
            if self.config.tts.interruptible and interrupt_speech():
                self._finalize_speaking(interrupted=True)
            else:
                if not wait_until_idle(timeout=30.0):
                    if self._ui is not None:
                        self._ui.error("TTS error: previous speech did not finish in time.")
                    return
                self._refresh_speaking_state()
                if self._is_speaking:
                    return

        if not self._is_speaking:
            self._pending_state_after_speech = AssistantState.IDLE
            self._is_speaking = True
            if self._audio is not None and not self.config.tts.interruptible:
                self._audio.set_muted(True)
            self._set_state(AssistantState.SPEAKING)

        started = speak_async(message)
        if not started:
            if self._ui is not None:
                self._ui.error(f"TTS error: {tts_last_error() or 'speech already active'}")
            self._finalize_speaking(interrupted=True)
            return
        self._active_speech_text = message

    def _execute_intent_result(self, intent: ParsedIntent) -> ExecutionResult:
        self._set_state(AssistantState.EXECUTING)
        result = self._executor.execute(intent)
        normalized = intent.normalized_text or f"{intent.action}:{intent.target or ''}"
        if result.success:
            self._recent_commands.append(normalized)
            if intent.action == "open_app" and intent.target:
                self._last_open_app = intent.target
        if self.config.memory.enabled:
            status = "done" if result.success else "blocked"
            task_metadata: dict[str, Any] = {
                "status": status,
                "route": "action",
                "last_action": normalized,
                "pending_next_step": "" if result.success else normalized,
            }
            self._remember_task_context(
                normalized,
                topic="command",
                metadata=task_metadata,
            )
            self._memory.add_workflow_state(
                "execute",
                status=status,
                details={
                    "instruction": normalized,
                    "success": result.success,
                    "output": result.response[:220],
                },
            )
        return result

    def _execute_intent(self, intent: ParsedIntent) -> None:
        result = self._execute_intent_result(intent)
        user_text = intent.normalized_text or self._intent_phrase(intent)
        self._emit(
            result.response,
            mode="focused" if result.success else "alert",
            route_label="COMMAND",
            suggestion_context={
                "route_kind": "action",
                "user_text": user_text,
                "confidence": intent.confidence,
                "metadata": {
                    "success": result.success,
                    "action": result.action,
                    "target": result.target or "",
                    "direct_completion": bool(result.success),
                },
            },
        )
        if self.config.memory.enabled and result.response:
            self._memory.remember_turn(user_text=user_text, assistant_text=result.response)

    def _maybe_switch_model(self, normalized_text: str) -> str | None:
        match = re.match(
            r"^\s*(?:switch|change)\s+model\s+to\s+([a-zA-Z0-9_.:-]+)\s*$",
            normalized_text,
            flags=re.IGNORECASE,
        )
        if match is None:
            return None

        requested_model = match.group(1).strip()
        if self._ollama.has_model(requested_model):
            self._ollama.set_model(requested_model)
            with self._runtime_lock:
                self.config.llm.model = requested_model
                self.config.llm.auto_select_under_10b = False
            self._push_runtime_settings()
            return f"Switched model to {requested_model}."

        available = self._ollama.list_models()
        self._push_runtime_settings(models=available)
        if not available:
            return "No local Ollama models are available."
        listing = ", ".join(available[:12])
        return (
            f"Model {requested_model} is not installed. "
            f"Available models: {listing}."
        )

    def _emit(
        self,
        text: str,
        mode: str = "normal",
        route_label: str | None = None,
        suggestion_context: dict[str, object] | None = None,
    ) -> None:
        response = self._extract_response_text(text)
        if not response:
            return
        if suggestion_context is None:
            response = self._response_engine.respond(
                response,
                mode=mode,
                speak=self.config.tts.enabled,
                route_label=route_label,
            )
        else:
            response = self._response_engine.style(
                response,
                mode=mode,
                route_label=route_label,
            )
            response = self._apply_proactive_suggestions(
                response,
                route_label=route_label,
                suggestion_context=suggestion_context,
            )
            if not response:
                return
            self._set_response(response)
            if self.config.tts.enabled:
                self._dispatch_speech_async(response, mode)

        if self._ui is not None:
            self._ui.assistant(response)

        if not self.config.tts.enabled:
            wake_enabled, _waiting = self._wake_flags()
            if self.text_mode:
                self._set_state(AssistantState.IDLE)
            elif (
                wake_enabled
                and self._session_active_until is not None
                and time.monotonic() < self._session_active_until
            ):
                self._set_state(AssistantState.ACTIVE)
            else:
                self._set_state(AssistantState.LISTENING)
            return

        if self.text_mode:
            self._finalize_speaking()

    def _default_startup_greeting(self) -> str:
        hour = datetime.now().hour
        if hour < 12:
            part_of_day = "morning"
        elif hour < 17:
            part_of_day = "afternoon"
        else:
            part_of_day = "evening"
        return (
            f"Good {part_of_day}, boss {self.config.user_name}. "
            f"{self.config.assistant_name} is online and ready."
        )

    @staticmethod
    def _should_use_online_mode(normalized_text: str) -> bool:
        explicit_keywords = (
            "current",
            "current events",
            "internet",
            "latest",
            "online",
            "web",
            "bbc",
            "news",
            "latest news",
            "news update",
            "today",
            "what is happening",
            "what's happening",
            "happening in the world",
            "search web",
        )
        return any(keyword in normalized_text for keyword in explicit_keywords)

    def _answer_with_online_sources(self, normalized_text: str) -> None:
        decision = classify_query(normalized_text)
        route_label = decision.route_label
        if route_label == "COMMAND":
            route_label = "SMALL_LLM"
        response = self._build_online_answer(normalized_text)
        self._emit(
            response,
            mode="friendly",
            route_label=route_label,
        )
        if self.config.memory.enabled and response:
            self._memory.remember_turn(user_text=normalized_text, assistant_text=response)

    def _build_chat_answer(self, normalized_text: str, *, route_label: str) -> str:
        context_block = self._memory.build_context_block(normalized_text)
        selected_model = self._brain.resolve_model_for_route_label(route_label)
        LOGGER.debug(
            "LLM route=%s model=%s",
            route_label,
            selected_model,
        )
        assistant_text = self._brain.chat(
            normalized_text,
            context_block,
            model=selected_model,
        )
        return self._extract_response_text(assistant_text)

    def _build_online_answer(self, normalized_text: str) -> str:
        query = self._strip_online_directives(normalized_text)
        if not query:
            query = normalized_text

        sources: list[dict[str, str]] = []
        web_context = ""
        effective_query = query
        try:
            if "bbc" in normalized_text:
                try:
                    sources.extend(self._fetch_bbc_latest(limit=3))
                except (requests.RequestException, ET.ParseError) as exc:
                    LOGGER.warning("BBC feed fetch failed: %s", exc)

            search_result = self._network.web_search(query=query, max_results=5)
            payload = search_result.data or {}
            raw_results = payload.get("results", [])
            effective_query = str(payload.get("effective_query", query)).strip() or query
            web_context = str(payload.get("context", "")).strip()
            for item in raw_results:
                title = str(item.get("title", "")).strip()
                url = str(item.get("url", "")).strip()
                snippet = str(item.get("snippet", "")).strip()
                if title and url:
                    sources.append({"title": title, "url": url, "snippet": snippet})
        except (RuntimeError, requests.RequestException, ET.ParseError) as exc:
            LOGGER.warning("Online source fetch failed: %s", exc)
            return "I couldn't access the internet."

        deduped_sources: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for source in sources:
            url = source["url"]
            if url in seen_urls:
                continue
            seen_urls.add(url)
            deduped_sources.append(source)
        sources = deduped_sources[:5]

        if not sources:
            return (
                "I couldn't retrieve live web results for that query right now. "
                "Please try again in a moment."
            )

        if not web_context and sources:
            context_blocks = []
            for idx, source in enumerate(sources[:3], start=1):
                snippet = source.get("snippet", "").strip()
                if not snippet:
                    continue
                context_blocks.append(
                    f"[Page {idx}] {source['title']}\nURL: {source['url']}\n{snippet}"
                )
            web_context = "\n\n".join(context_blocks).strip()

        citation_footer = "Sources:\n" + "\n".join(
            f"[{idx}] {item['url']}" for idx, item in enumerate(sources[:3], start=1)
        )

        route_label = classify_query(normalized_text).route_label
        if route_label == "COMMAND":
            route_label = "SMALL_LLM"
        model = self._brain.resolve_model_for_route_label(route_label)

        if not web_context:
            return (
                "I found live links but could not extract enough page content to summarize yet. "
                f"{citation_footer}"
            )

        summary_messages = [
            {
                "role": "system",
                "content": (
                    "You are CUDA.\n\n"
                    "Use the following real-world information to answer the question clearly.\n"
                    "Answer in 3 to 6 sentences, calm and confident in tone.\n"
                    "Use concrete details from context and cite source ids like [1], [2]."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{web_context}\n\n"
                    f"Question:\n{normalized_text}\n\n"
                    f"Search query used:\n{effective_query}"
                ),
            },
        ]
        try:
            summary = self._ollama.chat(
                messages=summary_messages,
                json_mode=False,
                model=model,
            )
            response = self._extract_response_text(summary)
        except RuntimeError:
            return (
                "I retrieved live sources but couldn't summarize them right now. "
                f"{citation_footer}"
            )

        return f"{response}\n\n{citation_footer}"

    @staticmethod
    def _strip_online_directives(normalized_text: str) -> str:
        stripped = normalized_text
        for marker in ("from internet", "from the internet", "online", "web", "search web"):
            stripped = stripped.replace(marker, " ")
        compact = " ".join(stripped.split())
        return compact if compact else normalized_text

    def _fetch_bbc_latest(self, limit: int = 5) -> list[dict[str, str]]:
        response = requests.get(
            "https://feeds.bbci.co.uk/news/rss.xml",
            timeout=self.config.tools.network_timeout_seconds,
            headers={"User-Agent": "CUDAOffline/1.0"},
        )
        response.raise_for_status()
        root = ET.fromstring(response.text)

        items: list[dict[str, str]] = []
        for item in root.findall("./channel/item"):
            if len(items) >= max(1, limit):
                break
            title = (item.findtext("title") or "").strip()
            url = (item.findtext("link") or "").strip()
            description = (item.findtext("description") or "").strip()
            snippet = re.sub(r"<[^>]+>", " ", description)
            snippet = " ".join(snippet.split())
            if title and url:
                items.append(
                    {
                        "title": title,
                        "url": url,
                        "snippet": snippet[:220],
                    }
                )
        return items

    def _set_state_after_speech(self, state: AssistantState) -> None:
        if self._is_speaking and state != AssistantState.SPEAKING:
            self._pending_state_after_speech = state
            return
        self._set_state(state)

    def _refresh_speaking_state(self) -> None:
        if not self._is_speaking:
            return
        if speaking_now():
            return
        self._finalize_speaking()

    def _finalize_speaking(self, *, interrupted: bool = False) -> None:
        if not self._is_speaking:
            return
        interrupted_text = self._active_speech_text if interrupted else ""
        self._active_speech_text = ""
        self._is_speaking = False
        self._barge_in_run = 0
        self._barge_in_peak = 0.0
        if interrupted_text:
            self._remember_interrupted_response(interrupted_text)
        if self._audio is not None:
            self._audio.set_muted(False)
        if self._segmenter is not None:
            self._segmenter.reset()
        if self._wake_segmenter is not None:
            self._wake_segmenter.reset()
        if self._wakeword is not None:
            self._wakeword.reset()
        cooldown = 0.0 if interrupted else max(0.0, self.config.tts.speaking_cooldown_seconds)
        self._ignore_mic_until = time.monotonic() + cooldown
        target_state = self._pending_state_after_speech
        if interrupted and not self.text_mode:
            target_state = AssistantState.LISTENING
        if target_state is None:
            wake_enabled, _waiting = self._wake_flags()
            if self.text_mode:
                target_state = AssistantState.IDLE
            elif (
                wake_enabled
                and self._session_active_until is not None
                and time.monotonic() < self._session_active_until
            ):
                target_state = AssistantState.ACTIVE
            elif wake_enabled:
                target_state = AssistantState.IDLE
            else:
                target_state = AssistantState.LISTENING
        self._pending_state_after_speech = None
        self._set_state(target_state)

    def _remember_interrupted_response(self, response: str) -> None:
        marker_text = " ".join(response.split()).strip()
        if not marker_text:
            return
        marker = {
            "response": marker_text,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        self._interrupted_response_marker = marker
        self._memory.set_active_session_context(
            session_id=self._session_id,
            metadata={"interrupted_response": marker}
        )

    def _is_exit_phrase(self, user_text: str) -> bool:
        normalized = normalize_command(user_text)
        return normalized in {"exit", "quit", "stop", "CUDA stop", "CUDA exit"}

    def _extract_response_text(self, text: str) -> str:
        stripped = text.strip()
        if not stripped:
            return ""

        response_match = re.search(
            r"Response:\s*(.+)",
            stripped,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if response_match:
            value = response_match.group(1).strip()
            if value:
                return value

        lines = [
            line.strip()
            for line in stripped.splitlines()
            if line.strip() and not line.strip().lower().startswith("reasoning:")
        ]
        return "\n".join(lines) if lines else stripped

    def _auto_select_best_model_under_10b(self) -> None:
        if not self.config.llm.auto_select_under_10b:
            return
        try:
            available = self._ollama.list_models()
        except RuntimeError:
            return

        selected = self._pick_best_model_under_10b(available)
        if selected is None:
            return
        if selected.lower() == self.config.llm.model.lower():
            return

        self._ollama.set_model(selected)
        self.config.llm.model = selected

    def _pick_best_model_under_10b(self, models: list[str]) -> str | None:
        capped = [
            name
            for name in models
            if (size := self._model_size_in_billions(name)) is not None and size <= 10.0
        ]
        if not capped:
            return None

        preferred_order = (
            "qwen2.5:3b-instruct",
            "phi3:3.8b",
            "qwen:4b",
            "qwen2.5:7b-instruct",
            "deepseek-coder:6.7b-instruct",
            "qwen2.5-coder:7b-instruct-q4_k_m",
            "llama3.1:8b",
        )
        lower_to_original = {name.lower(): name for name in capped}
        for preferred in preferred_order:
            chosen = lower_to_original.get(preferred.lower())
            if chosen is not None:
                return chosen

        return max(
            capped,
            key=lambda name: self._model_size_in_billions(name) or 0.0,
        )

    @staticmethod
    def _model_size_in_billions(model_name: str) -> float | None:
        match = re.search(r"(\d+(?:\.\d+)?)b", model_name.lower())
        if match is None:
            return None
        try:
            return float(match.group(1))
        except ValueError:
            return None

    def _log_audio_devices(self) -> None:
        try:
            import sounddevice as sd
        except Exception:
            if self._ui is not None:
                self._ui.system("sounddevice unavailable; skipping audio device diagnostics.")
            return
        try:
            default_input, default_output = sd.default.device
            devices = sd.query_devices()
            input_name = (
                devices[default_input]["name"]
                if isinstance(default_input, int) and default_input >= 0
                else "default input not set"
            )
            output_name = (
                devices[default_output]["name"]
                if isinstance(default_output, int) and default_output >= 0
                else "default output not set"
            )
            if self._ui is not None:
                self._ui.system(f"Audio input device: {input_name}")
                self._ui.system(f"Audio output device: {output_name}")
        except Exception as exc:  # noqa: BLE001
            if self._ui is not None:
                self._ui.error(f"Audio device query failed: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline local-first CUDA assistant")
    parser.add_argument("--text", action="store_true", help="Run text-only mode")
    parser.add_argument("--no-tts", action="store_true", help="Disable voice output")
    parser.add_argument("--debug", action="store_true", help="Enable debug logs and traces")
    parser.add_argument("--enable-memory", action="store_true", help="Enable short-term memory context")
    parser.add_argument("--disable-ui", action="store_true", help="Disable realtime web UI")
    parser.add_argument("--web-only", action="store_true", help="Web UI only (no terminal output)")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Workspace root for executable path actions",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ollama model override (e.g. llama3.1:8b)",
    )
    parser.add_argument(
        "--stt-model",
        type=str,
        default=None,
        help="faster-whisper model override (e.g. small.en, medium.en)",
    )
    parser.add_argument(
        "--medium-stt",
        action="store_true",
        help="Switch STT model to medium.en for higher accuracy.",
    )
    parser.add_argument(
        "--stt-test",
        action="store_true",
        help="Run STT-only continuous transcription test mode (no LLM/TTS).",
    )
    parser.add_argument(
        "--wake-word",
        action="store_true",
        help="Force-enable wake-word mode in voice mode.",
    )
    parser.add_argument(
        "--no-wake-word",
        action="store_true",
        help="Disable wake-word mode and keep always-listening behavior.",
    )
    parser.add_argument(
        "--wake-threshold",
        type=float,
        default=None,
        help="Wake-word score threshold override (default: 0.5).",
    )
    parser.add_argument(
        "--greeting",
        type=str,
        default=None,
        help="Startup greeting to speak on boot.",
    )
    parser.add_argument(
        "--ui-ws-port",
        type=int,
        default=None,
        help="Realtime UI websocket port override.",
    )
    parser.add_argument(
        "--ui-http-port",
        type=int,
        default=None,
        help="Realtime UI HTTP port override.",
    )
    return parser.parse_args()


def configure_logging(debug: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for logger_name in (
        "httpx",
        "httpcore",
        "urllib3",
        "comtypes",
        "comtypes.client._code_cache",
        "huggingface_hub",
        "faster_whisper",
    ):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def main() -> None:
    args = parse_args()
    configure_logging(debug=args.debug)
    config = AppConfig.load(root_dir=Path(__file__).resolve().parent)
    config.debug = config.debug or args.debug

    if args.no_tts:
        config.tts.enabled = False
    if args.enable_memory:
        config.memory.enabled = True
        config.prepare_paths()
    if args.disable_ui:
        config.ui.enabled = False
    if args.web_only:
        config.ui.web_only = True
    if args.ui_ws_port is not None:
        config.ui.websocket_port = args.ui_ws_port
    if args.ui_http_port is not None:
        config.ui.http_port = args.ui_http_port
    if args.workspace is not None:
        config.tools.workspace_root = args.workspace.resolve()
    if args.model:
        config.llm.model = args.model
        config.llm.auto_select_under_10b = False
    if args.stt_model:
        config.stt.model_size = args.stt_model
    if args.medium_stt:
        config.stt.model_size = "medium.en"
    if args.wake_word:
        config.wakeword.enabled = True
    if args.no_wake_word:
        config.wakeword.enabled = False
    if args.wake_threshold is not None:
        config.wakeword.threshold = args.wake_threshold
    if args.greeting:
        config.startup_greeting = args.greeting
    if args.stt_test:
        config.tts.enabled = False
        config.wakeword.enabled = False
        config.ui.enabled = False

    assistant = CUDAAssistant(
        config=config,
        text_mode=args.text,
        stt_test_mode=args.stt_test,
    )
    try:
        assistant.run()
    except KeyboardInterrupt:
        assistant.shutdown()
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Fatal runtime failure: %s", exc)
        print(f"Fatal runtime error: {exc}")


if __name__ == "__main__":
    main()


