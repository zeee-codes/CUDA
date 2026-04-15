from __future__ import annotations


class SafetyGuard:
    _dangerous_tokens = (
        " remove-item ",
        " remove-item -recurse",
        " remove-item -force",
        " rm -rf",
        " del ",
        " rd /s",
        " format ",
        " shutdown ",
        " reboot ",
        " reg delete ",
        " diskpart",
        " bcdedit ",
    )

    def requires_confirmation(self, tool_name: str, arguments: dict[str, object]) -> bool:
        normalized = tool_name.strip().lower()
        if normalized == "delete_file":
            return True
        if normalized == "run_shell":
            command = str(arguments.get("command", ""))
            return self.is_potentially_destructive_command(command)
        return False

    def is_potentially_destructive_command(self, command: str) -> bool:
        if not command.strip():
            return False
        padded = f" {command.lower()} "
        return any(token in padded for token in self._dangerous_tokens)

