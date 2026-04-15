from __future__ import annotations

import unittest

from tools.safety import SafetyGuard


class SafetyGuardTests(unittest.TestCase):
    def test_delete_always_requires_confirmation(self) -> None:
        guard = SafetyGuard()
        self.assertTrue(guard.requires_confirmation("delete_file", {"path": "x.txt"}))

    def test_safe_shell_command_does_not_require_confirmation(self) -> None:
        guard = SafetyGuard()
        self.assertFalse(guard.requires_confirmation("run_shell", {"command": "Get-Location"}))

    def test_destructive_shell_command_requires_confirmation(self) -> None:
        guard = SafetyGuard()
        self.assertTrue(
            guard.requires_confirmation(
                "run_shell", {"command": "Remove-Item -Recurse -Force .\\temp"}
            )
        )


if __name__ == "__main__":
    unittest.main()

