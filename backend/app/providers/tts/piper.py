import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

from backend.app.core.config import (
    PIPER_ESPEAK_EXECUTABLE,
    PIPER_MODELS,
)
from backend.app.providers.tts.base import (
    TTSProvider,
    TTSResult,
)


class PiperTTSProvider(TTSProvider):
    def __init__(self, voice_id: str = "hi-IN-rohan", speed: float = 0.83):
        if voice_id not in PIPER_MODELS:
            raise ValueError(f"Unsupported Piper voice: {voice_id}")

        paths = PIPER_MODELS[voice_id]

        if not 0.5 <= speed <= 2.0:
            raise ValueError("Speed must be between 0.5 and 2.0")

        self.voice_id = voice_id
        self.speed = speed
        self.model_path = Path(paths["model"])
        self.config_path = Path(paths["config"])

        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)

        if not self.config_path.is_file():
            raise FileNotFoundError(self.config_path)

        self.config = json.loads(
            self.config_path.read_text(encoding="utf-8")
        )

        self.sample_rate = self.config["audio"]["sample_rate"]
        self.inference = self.config["inference"]
        self.phoneme_map = self.config["phoneme_id_map"]

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )

    def _text_to_phonemes(self, text: str) -> str:
        try:
            result = subprocess.run(
                [
                    PIPER_ESPEAK_EXECUTABLE,
                    "-q",
                    "--ipa=3",
                    "-v",
                    "hi",
                    text,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "eSpeak NG executable was not found"
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"eSpeak NG failed: {exc.stderr[-1000:]}"
            ) from exc

        phonemes = " ".join(result.stdout.split())

        if not phonemes:
            raise ValueError("eSpeak NG returned no phonemes")

        return phonemes

    def _phonemes_to_ids(self, phonemes: str) -> list[int]:
        ids = list(self.phoneme_map["^"])

        for symbol in phonemes:
            if symbol not in self.phoneme_map:
                raise ValueError(
                    f"Unsupported Piper phoneme: {symbol!r}"
                )

            ids.extend(self.phoneme_map[symbol])
            ids.extend(self.phoneme_map["_"])

        ids.extend(self.phoneme_map["$"])

        return ids

    def synthesize(
        self,
        text: str,
        output_path: str,
        language: str = "hi-IN",
        voice_id: str | None = None,
    ) -> TTSResult:
        text = text.strip()

        if not text:
            raise ValueError("Text cannot be empty")

        if language not in ("hi", "hi-IN"):
            raise ValueError(
                f"Unsupported language for this model: {language}"
            )

        if voice_id and voice_id != self.voice_id:
            raise ValueError(
                "Create a provider with the requested voice_id"
            )

        phonemes = self._text_to_phonemes(text)
        ids = self._phonemes_to_ids(phonemes)

        input_ids = np.array([ids], dtype=np.int64)
        input_lengths = np.array([len(ids)], dtype=np.int64)

        scales = np.array(
            [
                self.inference["noise_scale"],
                self.inference["length_scale"] / self.speed,
                self.inference["noise_w"],
            ],
            dtype=np.float32,
        )

        try:
            result = self.session.run(
                None,
                {
                    "input": input_ids,
                    "input_lengths": input_lengths,
                    "scales": scales,
                },
            )[0].squeeze()

            audio = np.asarray(result, dtype=np.float32)

            if audio.size == 0 or not np.isfinite(audio).all():
                raise RuntimeError("Piper generated invalid audio")

            audio = np.clip(audio, -1.0, 1.0)
            pcm = (audio * 32767).astype(np.int16)

            destination = Path(output_path)
            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with wave.open(str(destination), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(self.sample_rate)
                wav.writeframes(pcm.tobytes())

        except Exception:
            Path(output_path).unlink(missing_ok=True)
            raise

        duration = len(pcm) / self.sample_rate

        return TTSResult(
            audio_path=str(destination),
            duration=duration,
            language="hi-IN",
            voice_id=self.voice_id,
        )
