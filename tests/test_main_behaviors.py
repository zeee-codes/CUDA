from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from config import AppConfig
from core.execution import ExecutionResult
from core.state import AssistantState
from llm.brain import AssistantBrain
from main import CUDAAssistant


class _StubOllamaClient:
    def __init__(self) -> None:
        self.config = type(
            "StubConfig",
            (),
            {
                "model": "qwen2.5:3b-instruct",
                "small_model": "qwen2.5:3b-instruct",
                "large_model": "qwen2.5:32b-instruct-q4_K_M",
            },
        )()

    def has_model(self, _: str) -> bool:
        return True


class MainBehaviorTests(unittest.TestCase):
    def setUp(self) -> None:
        config = AppConfig.load(root_dir=Path(__file__).resolve().parents[1])
        config.tts.enabled = False
        self.assistant = CUDAAssistant(config=config, text_mode=True)

    @staticmethod
    def _script_env(script_name: str) -> dict[str, str]:
        script_path = Path(__file__).resolve().parents[1] / script_name
        values: dict[str, str] = {}
        for raw_line in script_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line.lower().startswith("set "):
                continue
            key_value = line[4:]
            if "=" not in key_value:
                continue
            key, value = key_value.split("=", 1)
            values[key.strip()] = value.strip()
        return values

    def test_extract_response_text_prefers_response_block(self) -> None:
        raw = "Reasoning: short thought\nResponse: Final answer."
        self.assertEqual(self.assistant._extract_response_text(raw), "Final answer.")

    def test_extract_response_text_strips_reasoning_lines(self) -> None:
        raw = "Reasoning: hidden\nThe actual reply."
        self.assertEqual(self.assistant._extract_response_text(raw), "The actual reply.")

    def test_model_picker_prefers_fast_3b_default(self) -> None:
        models = [
            "qwen2.5:3b-instruct",
            "llama3.1:8b",
            "deepseek-coder:6.7b-instruct",
            "qwen2.5:14b",
        ]
        self.assertEqual(
            self.assistant._pick_best_model_under_10b(models),
            "qwen2.5:3b-instruct",
        )

    def test_model_picker_returns_highest_when_no_preferred_match(self) -> None:
        models = ["model-a:4b", "model-b:9b", "model-c:12b"]
        self.assertEqual(self.assistant._pick_best_model_under_10b(models), "model-b:9b")

    def test_balanced_profile_defaults_to_8b_and_32b_target(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            config = AppConfig.load(root_dir=Path(__file__).resolve().parents[1])
        self.assertEqual(config.llm.model, "qwen2.5:3b-instruct")
        self.assertEqual(config.llm.small_model, "qwen2.5:3b-instruct")
        self.assertEqual(config.llm.large_model, "qwen2.5:32b-instruct-q4_K_M")

    def test_big_llm_route_prefers_large_model_target(self) -> None:
        brain = AssistantBrain(_StubOllamaClient())
        self.assertEqual(
            brain.resolve_model_for_route_label("BIG_LLM"),
            "qwen2.5:32b-instruct-q4_K_M",
        )
        self.assertEqual(
            brain.resolve_model_for_route_label("SMALL_LLM"),
            "qwen2.5:3b-instruct",
        )

    def test_extract_speakable_chunks_splits_on_sentence(self) -> None:
        ready, remainder = self.assistant._extract_speakable_chunks(
            "I can help you with that task right now. continuing draft"
        )
        self.assertEqual(ready, ["I can help you with that task right now."])
        self.assertEqual(remainder, "continuing draft")

    def test_online_mode_detection_requires_explicit_keyword(self) -> None:
        self.assertTrue(self.assistant._should_use_online_mode("latest news from bbc"))
        self.assertTrue(self.assistant._should_use_online_mode("what is happening in the world today"))
        self.assertFalse(self.assistant._should_use_online_mode("what is artificial intelligence"))

    def test_low_signal_utterance_filter(self) -> None:
        self.assertTrue(self.assistant._is_low_signal_utterance("so lets"))
        self.assertTrue(self.assistant._is_low_signal_utterance("um okay boss"))
        self.assertFalse(self.assistant._is_low_signal_utterance("open notepad"))

    def test_split_compound_commands(self) -> None:
        parts = self.assistant._split_compound_commands(
            "open chrome and then search for python tutorials"
        )
        self.assertEqual(parts, ["open chrome", "search for python tutorials"])

    def test_split_compound_commands_multiple_steps(self) -> None:
        parts = self.assistant._split_compound_commands(
            "open chrome and then open notepad then open calculator"
        )
        self.assertEqual(parts, ["open chrome", "open notepad", "open calculator"])

    def test_multistep_emits_single_workflow_response(self) -> None:
        with patch.object(
            self.assistant._executor,
            "execute",
            return_value=ExecutionResult(
                success=True,
                response="Opening chrome...",
                action="open_app",
                target="chrome",
            ),
        ) as execute_mock:
            with patch.object(
                self.assistant,
                "_build_online_answer",
                return_value="AI news summary from web.",
            ) as web_mock:
                with patch.object(self.assistant, "_emit") as emit_mock:
                    self.assistant._process_user_text("open chrome and then search web for ai news")

        execute_mock.assert_called_once()
        web_mock.assert_called_once()
        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0]
        self.assertIn("Workflow summary:", emitted_text)
        self.assertIn("Step 1 (open chrome)", emitted_text)
        self.assertIn("Step 2 (search web for ai news)", emitted_text)
        self.assertIn("Completed 2/2 steps.", emitted_text)

    def test_multistep_stops_after_failed_step(self) -> None:
        with patch.object(
            self.assistant._executor,
            "execute",
            side_effect=[
                ExecutionResult(
                    success=True,
                    response="Opening chrome...",
                    action="open_app",
                    target="chrome",
                ),
                ExecutionResult(
                    success=False,
                    response="I couldn't open notepad.",
                    action="open_app",
                    target="notepad",
                    error="launch failed",
                ),
                ExecutionResult(
                    success=True,
                    response="Opening calculator...",
                    action="open_app",
                    target="calculator",
                ),
            ],
        ) as execute_mock:
            with patch.object(self.assistant, "_emit") as emit_mock:
                self.assistant._process_user_text(
                    "open chrome and then open notepad and then open calculator"
                )

        self.assertEqual(execute_mock.call_count, 2)
        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0]
        self.assertIn("Workflow summary:", emitted_text)
        self.assertIn("Completed 1/3 steps.", emitted_text)
        self.assertIn("Stopped at step 2.", emitted_text)

    def test_multistep_web_offline_stops_following_steps(self) -> None:
        with patch.object(
            self.assistant._network,
            "web_search",
            side_effect=RuntimeError("offline"),
        ) as web_mock:
            with patch.object(self.assistant._executor, "execute") as execute_mock:
                with patch.object(self.assistant, "_emit") as emit_mock:
                    self.assistant._process_user_text("search latest ai news then open notepad")

        web_mock.assert_called_once()
        execute_mock.assert_not_called()
        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0].lower()
        self.assertIn("couldn't access the internet", emitted_text)
        self.assertIn("stopped at step 1", emitted_text)

    def test_single_step_action_does_not_use_workflow_summary(self) -> None:
        with patch.object(
            self.assistant._executor,
            "execute",
            return_value=ExecutionResult(
                success=True,
                response="Opening notepad...",
                action="open_app",
                target="notepad",
            ),
        ) as execute_mock:
            with patch.object(self.assistant, "_emit") as emit_mock:
                self.assistant._process_user_text("open notepad")

        execute_mock.assert_called_once()
        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0]
        self.assertEqual(emitted_text, "Opening notepad...")
        self.assertNotIn("Workflow summary:", emitted_text)

    def test_resume_executes_safe_next_step(self) -> None:
        self.assistant._memory.set_active_session_context(
            session_id="session-42",
            active_task="release prep",
            active_topic="multi_step",
            metadata={"pending_next_step": "open notepad", "status": "blocked"},
        )
        self.assistant._memory.set_last_active_task_context(
            task="release prep",
            topic="multi_step",
            session_id="session-42",
            metadata={"pending_next_step": "open notepad", "status": "blocked"},
        )

        with patch.object(
            self.assistant._executor,
            "execute",
            return_value=ExecutionResult(
                success=True,
                response="Opening notepad...",
                action="open_app",
                target="notepad",
            ),
        ) as execute_mock:
            with patch.object(self.assistant, "_emit") as emit_mock:
                self.assistant._process_user_text("continue where we left off")

        execute_mock.assert_called_once()
        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0]
        self.assertIn("Continuing release prep.", emitted_text)
        self.assertIn("Executed next step: open notepad.", emitted_text)
        self.assertIn("Opening notepad...", emitted_text)

    def test_resume_without_saved_task_returns_fallback(self) -> None:
        self.assistant._memory.clear_last_active_task_context()
        self.assistant._memory.clear_recent_workflow_state()
        self.assistant._memory.set_active_session_context(
            session_id="session-99",
            active_task="",
            active_topic="",
            metadata={"pending_next_step": ""},
        )

        with patch.object(self.assistant, "_emit") as emit_mock:
            self.assistant._process_user_text("continue project")

        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0].lower()
        self.assertIn("don't have that in memory yet", emitted_text)

    def test_resume_with_ambiguous_task_asks_clarification(self) -> None:
        active_context = {
            "active_task": "website redesign",
            "active_topic": "project",
            "updated_at": "",
            "metadata": {},
        }
        last_task_context = {
            "task": "website migration",
            "topic": "project",
            "updated_at": "",
            "metadata": {},
        }

        with patch.object(
            self.assistant._memory,
            "get_active_session_context",
            return_value=active_context,
        ):
            with patch.object(
                self.assistant._memory,
                "get_last_active_task_context",
                return_value=last_task_context,
            ):
                with patch.object(self.assistant._executor, "execute") as execute_mock:
                    with patch.object(self.assistant, "_emit") as emit_mock:
                        self.assistant._process_user_text("continue project website")

        execute_mock.assert_not_called()
        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0].lower()
        self.assertIn("multiple recent tasks", emitted_text)
        self.assertIn("website redesign", emitted_text)
        self.assertIn("website migration", emitted_text)

    def test_resume_memory_query_without_history_is_honest(self) -> None:
        self.assistant._memory.clear_last_active_task_context()
        self.assistant._memory.clear_recent_workflow_state()
        self.assistant._memory.set_active_session_context(
            session_id="session-100",
            active_task="",
            active_topic="",
            metadata={"pending_next_step": ""},
        )
        with patch.object(self.assistant, "_emit") as emit_mock:
            self.assistant._process_user_text("what were we discussing")

        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0].lower()
        self.assertIn("don't have that in memory yet", emitted_text)

    def test_memory_query_without_match_uses_honest_fallback_with_history(self) -> None:
        self.assistant._memory.remember_turn(
            user_text="open notepad for release notes",
            assistant_text="Opening notepad.",
        )

        with patch.object(self.assistant, "_emit") as emit_mock:
            self.assistant._process_user_text("what were we discussing about weather in paris")

        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0].lower()
        self.assertIn("don't have that in memory yet", emitted_text)
        self.assertNotIn("from memory, your last topic was", emitted_text)

    def test_contextual_search_rewrite(self) -> None:
        rewritten = self.assistant._apply_contextual_command_memory("search python tutorials")
        self.assertEqual(
            rewritten,
            "open https://www.google.com/search?q=python+tutorials",
        )

    def test_emit_does_not_append_proactive_suggestion_when_disabled(self) -> None:
        with patch.object(
            self.assistant._response_engine,
            "style",
            side_effect=lambda text, **_kwargs: text,
        ):
            with patch.object(self.assistant._ui, "assistant"):
                self.assistant._emit(
                    "Latest summary with cited sources.",
                    mode="friendly",
                    route_label="BIG_LLM",
                    suggestion_context={
                        "route_kind": "web",
                        "user_text": "latest ai market updates",
                        "confidence": 0.62,
                    },
                )

        payload = self.assistant._state.snapshot().response
        self.assertNotIn("Would you like me to", payload)

    def test_emit_skips_suggestion_for_clear_command_completion(self) -> None:
        with patch.object(
            self.assistant._response_engine,
            "style",
            side_effect=lambda text, **_kwargs: text,
        ):
            with patch.object(self.assistant._ui, "assistant"):
                self.assistant._emit(
                    "Opening notepad...",
                    mode="focused",
                    route_label="COMMAND",
                    suggestion_context={
                        "route_kind": "action",
                        "user_text": "open notepad",
                        "confidence": 0.99,
                        "metadata": {"success": True, "direct_completion": True},
                    },
                )

        payload = self.assistant._state.snapshot().response
        self.assertNotIn("Would you like me to", payload)

    def test_open_edge_executes_without_confirmation_loop(self) -> None:
        with patch.object(
            self.assistant._executor,
            "execute",
            return_value=ExecutionResult(
                success=True,
                response="Opening edge...",
                action="open_app",
                target="edge",
            ),
        ) as execute_mock:
            with patch.object(self.assistant, "_emit") as emit_mock:
                self.assistant._process_user_text("open edge")

        execute_mock.assert_called_once()
        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0].lower()
        self.assertIn("opening edge", emitted_text)

    def test_web_route_strictly_calls_online_path(self) -> None:
        with patch.object(self.assistant, "_answer_with_online_sources") as online_mock:
            self.assistant._process_user_text("search latest ai news")
        online_mock.assert_called_once_with("search latest ai news")

    def test_open_invalid_app_returns_proper_error(self) -> None:
        with patch.object(
            self.assistant._executor,
            "execute",
            return_value=ExecutionResult(
                success=False,
                response="Trying system search... I couldn't open unknownapp.",
                action="open_app",
                target="unknownapp",
                error="launch failed",
            ),
        ) as execute_mock:
            with patch.object(self.assistant, "_emit") as emit_mock:
                self.assistant._process_user_text("open unknownapp")

        execute_mock.assert_called_once()
        emit_mock.assert_called_once()
        emitted_text = emit_mock.call_args.args[0].lower()
        self.assertIn("couldn't open unknownapp", emitted_text)

    def test_web_failure_returns_explicit_internet_error(self) -> None:
        with patch.object(self.assistant._network, "web_search", side_effect=RuntimeError("offline")):
            response = self.assistant._build_online_answer("search latest ai news")
        self.assertEqual(response, "I couldn't access the internet.")

    def test_default_greeting_is_time_aware_and_personalized(self) -> None:
        for hour, expected_part in ((8, "morning"), (14, "afternoon"), (20, "evening")):
            with self.subTest(hour=hour):
                with patch("main.datetime") as mocked_datetime:
                    mocked_datetime.now.return_value = datetime(2024, 1, 1, hour, 0, 0)
                    greeting = self.assistant._default_startup_greeting()
                lowered = greeting.lower()
                self.assertIn(f"good {expected_part}", lowered)
                self.assertIn("boss", lowered)
                self.assertIn(self.assistant.config.user_name.lower(), lowered)
                self.assertIn(self.assistant.config.assistant_name.lower(), lowered)

    def test_startup_scripts_match_balanced_profile_defaults(self) -> None:
        expected = {
            "CUDA_OLLAMA_MODEL": "qwen2.5:3b-instruct",
            "CUDA_OLLAMA_SMALL_MODEL": "qwen2.5:3b-instruct",
            "CUDA_OLLAMA_LARGE_MODEL": "qwen2.5:32b-instruct-q4_K_M",
        }
        for script_name in ("run_cuda.bat", "setup_and_run.bat"):
            with self.subTest(script=script_name):
                script_env = self._script_env(script_name)
                for key, expected_value in expected.items():
                    self.assertEqual(script_env.get(key), expected_value)

    def test_ui_command_get_settings(self) -> None:
        with patch.object(self.assistant._ollama, "list_models", return_value=["qwen2.5:3b-instruct"]):
            payload = self.assistant._handle_ui_command({"action": "get_settings"})
        assert payload is not None
        self.assertTrue(payload["ok"])
        self.assertIn("models", payload)

    def test_ui_command_set_model(self) -> None:
        with patch.object(self.assistant._ollama, "has_model", return_value=True):
            with patch.object(self.assistant._ollama, "set_model") as set_model_mock:
                with patch.object(
                    self.assistant._ollama,
                    "list_models",
                    return_value=["qwen2.5:3b-instruct", "llama3.1:8b"],
                ):
                    payload = self.assistant._handle_ui_command(
                        {"action": "set_model", "model": "llama3.1:8b"}
                    )
        assert payload is not None
        self.assertTrue(payload["ok"])
        self.assertEqual(self.assistant.config.llm.model, "llama3.1:8b")
        set_model_mock.assert_called_once_with("llama3.1:8b")

    def test_ui_command_set_wake_word_updates_config(self) -> None:
        self.assistant.config.wakeword.enabled = True
        payload = self.assistant._handle_ui_command({"action": "set_wake_word", "enabled": False})
        assert payload is not None
        self.assertTrue(payload["ok"])
        self.assertFalse(self.assistant.config.wakeword.enabled)
        wake_enabled, waiting = self.assistant._wake_flags()
        self.assertFalse(wake_enabled)
        self.assertFalse(waiting)

    def test_barge_in_ignores_sparse_or_silent_noise(self) -> None:
        self.assistant.config.tts.interruptible = True
        self.assistant._is_speaking = True
        with patch("main.interrupt_speech", return_value=True) as interrupt_mock:
            self.assertFalse(self.assistant._handle_barge_in(0.20, is_silent=True))
            self.assertFalse(self.assistant._handle_barge_in(0.20, is_silent=False))
            self.assertFalse(self.assistant._handle_barge_in(0.05, is_silent=False))
            self.assertFalse(self.assistant._handle_barge_in(0.20, is_silent=False))
            self.assertFalse(self.assistant._handle_barge_in(0.05, is_silent=False))
            self.assertFalse(self.assistant._handle_barge_in(0.20, is_silent=False))
        interrupt_mock.assert_not_called()

    def test_barge_in_interrupts_and_marks_response_context(self) -> None:
        self.assistant.config.tts.interruptible = True
        self.assistant.text_mode = False
        self.assistant._is_speaking = True
        self.assistant._active_speech_text = "Here is the answer so far."

        with patch.object(self.assistant._memory, "set_active_session_context") as context_mock:
            with patch("main.interrupt_speech", return_value=True) as interrupt_mock:
                self.assertFalse(self.assistant._handle_barge_in(0.20, is_silent=False))
                self.assertFalse(self.assistant._handle_barge_in(0.20, is_silent=False))
                self.assertTrue(self.assistant._handle_barge_in(0.20, is_silent=False))

        interrupt_mock.assert_called_once()
        context_mock.assert_called_once()
        marker = self.assistant._interrupted_response_marker
        self.assertIsNotNone(marker)
        assert marker is not None
        self.assertEqual(marker["response"], "Here is the answer so far.")
        saved_metadata = context_mock.call_args.kwargs["metadata"]["interrupted_response"]
        self.assertEqual(saved_metadata["response"], "Here is the answer so far.")
        self.assertEqual(self.assistant._state.snapshot().state, AssistantState.LISTENING)

    def test_barge_in_respects_non_interruptible_mode(self) -> None:
        self.assistant.config.tts.interruptible = False
        self.assistant._is_speaking = True
        with patch("main.interrupt_speech", return_value=True) as interrupt_mock:
            self.assertFalse(self.assistant._handle_barge_in(0.50, is_silent=False))
        interrupt_mock.assert_not_called()

    def test_v10_startup_script_exists(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "start_cuda_v10.bat"
        self.assertTrue(script_path.exists())
        content = script_path.read_text(encoding="utf-8").lower()
        self.assertIn("start_cuda_v10.bat quick", content)


if __name__ == "__main__":
    unittest.main()

