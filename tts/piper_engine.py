from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Event
import time
import wave

LOGGER = logging.getLogger(__name__)


class PiperError(RuntimeError):
    pass


class PiperInterrupted(PiperError):
    pass


@dataclass(slots=True, frozen=True)
class PiperPaths:
    binary: Path
    model: Path
    config: Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_binary_path() -> Path:
    binary_name = "piper.exe" if os.name == "nt" else "piper"
    return _project_root() / "piper" / binary_name


def _default_model_path() -> Path:
    return _project_root() / "piper" / "voice.onnx"


def _default_model_config_path(model_path: Path) -> Path:
    return model_path.with_suffix(model_path.suffix + ".json")


def resolve_piper_paths(
    *,
    piper_path: str | None = None,
    model_path: str | None = None,
) -> PiperPaths:
    binary_text = (piper_path or os.getenv("CUDA_PIPER_BIN", "")).strip()
    model_text = (model_path or os.getenv("CUDA_PIPER_MODEL", "")).strip()

    binary = Path(binary_text) if binary_text else _default_binary_path()
    model = Path(model_text) if model_text else _default_model_path()
    binary = binary.expanduser().resolve()
    model = model.expanduser().resolve()
    config = _default_model_config_path(model).expanduser().resolve()

    if not binary.exists():
        raise PiperError(f"Piper executable not found: {binary}")
    if not model.exists():
        raise PiperError(f"Piper model not found: {model}")
    if not config.exists():
        alternate_configs = sorted(model.parent.glob("*.onnx.json"))
        if alternate_configs:
            config = alternate_configs[0].resolve()
    if not config.exists():
        raise PiperError(
            "Piper model config not found: "
            f"{config}. Expected a JSON config next to the model file."
        )
    return PiperPaths(binary=binary, model=model, config=config)


def check_piper_ready(
    *,
    piper_path: str | None = None,
    model_path: str | None = None,
) -> tuple[bool, str]:
    try:
        paths = resolve_piper_paths(piper_path=piper_path, model_path=model_path)
    except PiperError as exc:
        return False, f"[TTS] Piper not ready: {exc}"
    return True, f"[TTS] Piper ready ({paths.binary}, {paths.model}, {paths.config})"


def _run_piper(
    *,
    text: str,
    output_file: Path,
    paths: PiperPaths,
    length_scale: float,
    noise_scale: float,
    speaker_id: int = -1,
    timeout: int = 90,
) -> None:
    command = [
        str(paths.binary),
        "--model",
        str(paths.model),
        "--config",
        str(paths.config),
        "--output_file",
        str(output_file),
        "--length_scale",
        f"{max(0.7, min(1.4, length_scale)):.2f}",
        "--noise_scale",
        f"{max(0.1, min(1.5, noise_scale)):.2f}",
    ]
    espeak_dir = paths.binary.parent / "espeak-ng-data"
    if espeak_dir.exists():
        command.extend(["--espeak_data", str(espeak_dir)])
    if speaker_id >= 0:
        command.extend(["--speaker", str(speaker_id)])

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = process.communicate(input=text, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        _stdout, _stderr = process.communicate()
        raise PiperError(
            f"Piper timed out after {timeout}s. stderr={_stderr.strip()}"
        ) from exc

    if process.returncode != 0:
        detail = (stderr or stdout or "unknown Piper failure").strip()
        raise PiperError(f"Piper failed with code {process.returncode}: {detail}")

    if not output_file.exists() or output_file.stat().st_size <= 44:
        raise PiperError(f"Piper did not generate valid WAV output at {output_file}")


def _wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
        if rate <= 0:
            return 0.0
        return float(frames) / float(rate)


def _ensure_wav_ready(path: Path, *, timeout_seconds: float = 1.2) -> None:
    deadline = time.monotonic() + max(0.2, timeout_seconds)
    stable_reads = 0
    last_size = -1
    while time.monotonic() < deadline:
        if path.exists():
            size = path.stat().st_size
            if size > 44 and size == last_size:
                stable_reads += 1
                if stable_reads >= 2:
                    return
            else:
                stable_reads = 0
            last_size = size
        time.sleep(0.03)
    raise PiperError(f"WAV output was not ready for playback: {path}")


def _prepend_lead_in_silence(path: Path, *, lead_in_ms: int = 50) -> None:
    if lead_in_ms <= 0:
        return
    temp_path = path.with_suffix(path.suffix + ".lead.tmp")
    try:
        with wave.open(str(path), "rb") as wav_in:
            channels = wav_in.getnchannels()
            sample_width = wav_in.getsampwidth()
            sample_rate = wav_in.getframerate()
            frames = wav_in.readframes(wav_in.getnframes())

        silence_frames = int(sample_rate * (lead_in_ms / 1000.0))
        if silence_frames <= 0:
            return
        silence = b"\x00" * (silence_frames * channels * sample_width)

        with wave.open(str(temp_path), "wb") as wav_out:
            wav_out.setnchannels(channels)
            wav_out.setsampwidth(sample_width)
            wav_out.setframerate(sample_rate)
            wav_out.writeframes(silence)
            wav_out.writeframes(frames)
        temp_path.replace(path)
    except OSError as exc:
        raise PiperError(f"Failed to add lead-in silence to WAV output: {exc}") from exc
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _play_wav(path: Path, *, stop_event: Event | None = None) -> bool:
    if os.name != "nt":
        raise PiperError("Piper playback is implemented for Windows only in this project.")
    try:
        import winsound

        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        duration = _wav_duration_seconds(path)
        deadline = time.monotonic() + max(0.15, duration + 0.08)
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                winsound.PlaySound(None, winsound.SND_PURGE)
                raise PiperInterrupted("Speech interrupted by user.")
            time.sleep(0.02)
        winsound.PlaySound(None, winsound.SND_PURGE)
        return True
    except PiperInterrupted:
        raise
    except Exception:
        raise PiperError("Audio playback failed with winsound.")


def stop_active_playback() -> None:
    if os.name != "nt":
        return
    try:
        import winsound

        winsound.PlaySound(None, winsound.SND_PURGE)
    except Exception:
        return


def speak_piper(
    text: str,
    *,
    piper_path: str | None = None,
    model_path: str | None = None,
    speaker_id: int = -1,
    length_scale: float = 0.9,
    noise_scale: float = 0.6,
    stop_event: Event | None = None,
) -> None:
    message = " ".join(text.strip().split())
    if not message:
        raise PiperError("Cannot speak empty text.")
    if stop_event is not None and stop_event.is_set():
        raise PiperInterrupted("Speech interrupted before synthesis.")

    paths = resolve_piper_paths(piper_path=piper_path, model_path=model_path)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_file:
        wav_path = Path(wav_file.name)

    LOGGER.info("[TTS] Piper speaking...")
    print("[TTS] Piper speaking...")
    try:
        try:
            _run_piper(
                text=message,
                output_file=wav_path,
                paths=paths,
                length_scale=length_scale,
                noise_scale=noise_scale,
                speaker_id=speaker_id,
            )
        except PiperError as first_error:
            LOGGER.error("[TTS] Primary Piper synthesis failed: %s", first_error)
            LOGGER.info("[TTS] Retrying with safe Piper parameters...")
            _run_piper(
                text=message,
                output_file=wav_path,
                paths=paths,
                length_scale=1.0,
                noise_scale=0.667,
                speaker_id=speaker_id,
            )

        if stop_event is not None and stop_event.is_set():
            raise PiperInterrupted("Speech interrupted before playback.")
        _ensure_wav_ready(wav_path)
        _prepend_lead_in_silence(wav_path, lead_in_ms=50)
        LOGGER.info("[TTS] Output saved: %s", wav_path)
        print(f"[TTS] Output saved: {wav_path}")
        time.sleep(0.1)
        _play_wav(wav_path, stop_event=stop_event)
    except PiperInterrupted:
        stop_active_playback()
        raise
    except PiperError:
        raise
    except OSError as exc:
        raise PiperError(f"Audio playback failed for {wav_path}: {exc}") from exc
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass


def validate_piper_runtime(
    project_root: Path,
    *,
    piper_path: str | None = None,
    model_path: str | None = None,
) -> Path:
    target = (project_root / "test.wav").resolve()
    try:
        target.unlink(missing_ok=True)
    except OSError:
        pass

    paths = resolve_piper_paths(piper_path=piper_path, model_path=model_path)
    probe_text = "Hello boss... CUDA is online."
    LOGGER.info("[TTS] Piper speaking...")
    print("[TTS] Piper speaking...")
    try:
        try:
            _run_piper(
                text=probe_text,
                output_file=target,
                paths=paths,
                length_scale=0.9,
                noise_scale=0.6,
            )
        except PiperError as first_error:
            LOGGER.error("[TTS] Primary runtime probe failed: %s", first_error)
            LOGGER.info("[TTS] Retrying runtime probe with safe parameters...")
            _run_piper(
                text=probe_text,
                output_file=target,
                paths=paths,
                length_scale=1.0,
                noise_scale=0.667,
            )

        LOGGER.info("[TTS] Output saved: %s", target)
        print(f"[TTS] Output saved: {target}")
        _ensure_wav_ready(target)
        _prepend_lead_in_silence(target, lead_in_ms=50)
        time.sleep(0.1)
        played_sync = _play_wav(target)
        if not played_sync:
            duration = _wav_duration_seconds(target)
            time.sleep(max(0.2, duration + 0.15))
    except PiperError:
        raise
    except OSError as exc:
        raise PiperError(f"Runtime probe playback failed: {exc}") from exc

    if not target.exists() or target.stat().st_size <= 44:
        raise PiperError(f"Runtime probe did not create valid WAV output: {target}")
    return target

