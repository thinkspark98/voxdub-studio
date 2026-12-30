import json
import subprocess
from pathlib import Path

from backend.app.core.config import (
    WHISPER_EXECUTABLE,
    WHISPER_MODEL_PATH,
)

from backend.app.providers.asr.base import (
    ASRProvider,
    TranscriptionResult,
    TranscriptionSegment,
)


class WhisperCppProvider(ASRProvider):
    def __init__(
        self,
        executable: str = WHISPER_EXECUTABLE,
        model_path: str = WHISPER_MODEL_PATH,
    ):
        self.executable = executable
        self.model_path = model_path

    def transcribe(
        self,
        audio_path: str,
        language: str = "auto",
    ) -> TranscriptionResult:
        audio = Path(audio_path)

        if not audio.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        model = Path(self.model_path)

        if not model.is_file():
            raise FileNotFoundError(
                f"Whisper model not found: {self.model_path}"
            )

        output_prefix = audio.with_suffix("")
        json_path = Path(f"{output_prefix}.json")

        command = [
            self.executable,
            "-m", str(model),
            "-f", str(audio),
            "-t", "2",
            "-oj",
            "-of", str(output_prefix),
            "-l", language,
        ]

        try:
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
            )

            if not json_path.is_file():
                raise RuntimeError(
                    "Whisper completed without producing JSON output"
                )

            data = json.loads(
                json_path.read_text(encoding="utf-8")
            )

        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Whisper transcription failed: {exc.stderr[-2000:]}"
            ) from exc

        finally:
            json_path.unlink(missing_ok=True)

        detected_language = data.get("result", {}).get(
            "language",
            language,
        )

        segments = []

        for item in data.get("transcription", []):
            text = item.get("text", "").strip()
            offsets = item.get("offsets", {})

            start = offsets.get("from", 0) / 1000
            end = offsets.get("to", 0) / 1000

            if text and end >= start:
                segments.append(
                    TranscriptionSegment(
                        start_time=start,
                        end_time=end,
                        text=text,
                    )
                )

        return TranscriptionResult(
            language=detected_language,
            segments=segments,
        )
