from __future__ import annotations

import unittest

from core.state import AssistantState, StateManager


class StateManagerTests(unittest.TestCase):
    def test_state_updates_and_listener(self) -> None:
        manager = StateManager()
        seen: list[tuple[str, float]] = []

        def listener(snapshot) -> None:
            seen.append((snapshot.state.value, snapshot.amplitude))

        manager.subscribe(listener)
        manager.set_state(AssistantState.LISTENING)
        manager.set_amplitude(0.42)

        snapshot = manager.snapshot()
        self.assertEqual(snapshot.state, AssistantState.LISTENING)
        self.assertAlmostEqual(snapshot.amplitude, 0.42, places=2)
        self.assertGreaterEqual(len(seen), 2)


if __name__ == "__main__":
    unittest.main()
