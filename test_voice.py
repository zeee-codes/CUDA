from __future__ import annotations

import logging
from pathlib import Path
import time

from tts.async_speak import last_error, speak_async, speaking_now, wait_until_idle
from tts.piper_engine import PiperError, validate_piper_runtime


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    project_root = Path(__file__).resolve().parent

    print("[TTS] Validating Piper runtime...")
    try:
        output_path = validate_piper_runtime(project_root)
    except PiperError as exc:
        print(f"[TTS] Runtime validation failed: {exc}")
        raise SystemExit(1) from exc

    print(f"[TTS] Runtime validation WAV: {output_path}")
    started = speak_async("Hello boss, CUDA is online")
    if not started:
        err = last_error() or "speech did not start"
        print(f"[TTS] Speech start failed: {err}")
        raise SystemExit(1)

    deadline = time.monotonic() + 5.0
    while not speaking_now() and time.monotonic() < deadline:
        time.sleep(0.02)
    if not speaking_now():
        err = last_error() or "silent failure"
        print(f"[TTS] No audio activity detected: {err}")
        raise SystemExit(1)

    wait_until_idle(timeout=90.0)
    if last_error():
        print(f"[TTS] Playback completed with error: {last_error()}")
        raise SystemExit(1)

    print("[TTS] Voice test completed successfully.")


if __name__ == "__main__":
    main()


