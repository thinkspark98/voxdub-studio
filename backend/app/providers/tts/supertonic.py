
import os
import sys
import wave
from array import array
from pathlib import Path

from backend.app.core.config import PROJECT_ROOT
from backend.app.providers.sherpa_runtime import load_sherpa
from backend.app.providers.tts.base import TTSProvider, TTSResult


MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "tts"
    / "supertonic3"
    / "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
)

DEFAULT_SPEED = 0.90
DEFAULT_NUM_STEPS = 8
NUM_THREADS = 2


def _load_sherpa():
    """Backward-compatible wrapper for the shared Sherpa loader."""
    return load_sherpa()


class SupertonicTTSProvider(TTSProvider):
    """Local Hindi TTS provider using Supertonic 3 INT8."""

    _tts = None
    _sherpa = None

    def __init__(
        self,
        voice_id: str = "supertonic-0",
        speed: float = DEFAULT_SPEED,
        num_steps: int = DEFAULT_NUM_STEPS,
    ):
        if not 0.5 <= speed <= 2.0:
            raise ValueError("Speed must be between 0.5 and 2.0")

        if num_steps < 1:
            raise ValueError("num_steps must be at least 1")

        self.voice_id = voice_id
        self.speed = speed
        self.num_steps = num_steps
        self.sid = self._parse_voice_id(voice_id)

        if not 0 <= self.sid < 10:
            raise ValueError("Supertonic supports speaker IDs from 0 to 9")

        self._ensure_model()

    @staticmethod
    def _parse_voice_id(voice_id: str) -> int:
        prefix = "supertonic-"

        if not voice_id.startswith(prefix):
            raise ValueError(
                "Voice ID must use the format supertonic-0 to supertonic-9"
            )

        try:
            return int(voice_id[len(prefix):])
        except ValueError as exc:
            raise ValueError("Invalid Supertonic voice ID") from exc

    @classmethod
    def _ensure_model(cls):
        """Load the model once and reuse it."""

        if cls._tts is not None:
            return

        if not MODEL_DIR.is_dir():
            raise FileNotFoundError(
                f"Supertonic model directory not found: {MODEL_DIR}"
            )

        required_files = [
            "duration_predictor.int8.onnx",
            "text_encoder.int8.onnx",
            "vector_estimator.int8.onnx",
            "vocoder.int8.onnx",
            "tts.json",
            "unicode_indexer.bin",
            "voice.bin",
        ]

        for filename in required_files:
            path = MODEL_DIR / filename

            if not path.is_file():
                raise FileNotFoundError(
                    f"Supertonic model file missing: {path}"
                )

        sherpa = _load_sherpa()

        config = sherpa.OfflineTtsConfig(
            model=sherpa.OfflineTtsModelConfig(
                supertonic=sherpa.OfflineTtsSupertonicModelConfig(
                    duration_predictor=str(
                        MODEL_DIR / "duration_predictor.int8.onnx"
                    ),
                    text_encoder=str(
                        MODEL_DIR / "text_encoder.int8.onnx"
                    ),
                    vector_estimator=str(
                        MODEL_DIR / "vector_estimator.int8.onnx"
                    ),
                    vocoder=str(MODEL_DIR / "vocoder.int8.onnx"),
                    tts_json=str(MODEL_DIR / "tts.json"),
                    unicode_indexer=str(
                        MODEL_DIR / "unicode_indexer.bin"
                    ),
                    voice_style=str(MODEL_DIR / "voice.bin"),
                ),
                num_threads=NUM_THREADS,
                debug=False,
            )
        )

        if not config.validate():
            raise RuntimeError(
                "Invalid Supertonic model configuration"
            )

        cls._sherpa = sherpa
        cls._tts = sherpa.OfflineTts(config)

    def synthesize(
        self,
        text: str,
        output_path: str,
        language: str = "hi-IN",
        voice_id: str | None = None,
    ) -> TTSResult:

        text = (text or "").strip()

        if not text:
            raise ValueError("Cannot synthesize empty text")

        normalized_language = language.lower().replace("_", "-")

        if normalized_language not in ("hi", "hi-in"):
            raise ValueError(
                f"Supertonic provider currently supports Hindi, not {language}"
            )

        selected_voice = voice_id or self.voice_id
        sid = self._parse_voice_id(selected_voice)

        if not 0 <= sid < 10:
            raise ValueError(
                "Supertonic supports speaker IDs from 0 to 9"
            )

        generation = self._sherpa.GenerationConfig()
        generation.sid = sid
        generation.num_steps = self.num_steps
        generation.speed = self.speed
        generation.extra["lang"] = "hi"

        audio = self._tts.generate(text, generation)

        samples = audio.samples

        if len(samples) == 0:
            raise RuntimeError("Supertonic generated empty audio")

        sample_rate = int(audio.sample_rate)

        if sample_rate <= 0:
            raise RuntimeError("Invalid generated audio sample rate")

        pcm = array(
            "h",
            (
                int(max(-1.0, min(1.0, float(sample))) * 32767.0)
                for sample in samples
            ),
        )

        if sys.byteorder != "little":
            pcm.byteswap()

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = destination.with_name(
            destination.name + ".tmp"
        )

        try:
            with wave.open(str(temporary_path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(pcm.tobytes())

            os.replace(temporary_path, destination)

        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

        duration = len(samples) / sample_rate

        return TTSResult(
            audio_path=str(destination),
            duration=duration,
            language="hi-IN",
            voice_id=selected_voice,
        )
