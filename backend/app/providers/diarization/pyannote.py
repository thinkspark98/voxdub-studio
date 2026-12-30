"""Offline speaker diarization using Sherpa-ONNX and Pyannote."""

import gc
import sys
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path

from backend.app.core.config import PROJECT_ROOT
from backend.app.providers.sherpa_runtime import load_sherpa


MODEL_DIR = PROJECT_ROOT / "models" / "diarization"

SEGMENTATION_MODEL = (
    MODEL_DIR
    / "sherpa-onnx-pyannote-segmentation-3-0"
    / "model.int8.onnx"
)

EMBEDDING_MODEL = MODEL_DIR / "3dspeaker.onnx"

SAMPLE_RATE = 16000
NUM_THREADS = 1


@dataclass(frozen=True)
class DiarizationInterval:
    speaker: int
    start: float
    end: float
    confidence: float


class PyannoteDiarizationProvider:
    """Generate speaker intervals from 16 kHz mono PCM audio."""

    _sherpa = None
    _diarizer = None

    def __init__(self):
        self._ensure_engine()

    @classmethod
    def _ensure_engine(cls):
        if cls._diarizer is not None:
            return

        for model_path in (SEGMENTATION_MODEL, EMBEDDING_MODEL):
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Diarization model not found: {model_path}"
                )

        sherpa = load_sherpa()

        segmentation = sherpa.OfflineSpeakerSegmentationModelConfig(
            pyannote=(
                sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(SEGMENTATION_MODEL),
                    window_shift_ratio=0.1,
                )
            ),
            num_threads=NUM_THREADS,
            provider="cpu",
        )

        embedding = sherpa.SpeakerEmbeddingExtractorConfig(
            model=str(EMBEDDING_MODEL),
            num_threads=NUM_THREADS,
            provider="cpu",
        )

        clustering = sherpa.FastClusteringConfig(
            num_clusters=-1,
            threshold=0.5,
            compute_confidence=True,
        )

        config = sherpa.OfflineSpeakerDiarizationConfig(
            segmentation=segmentation,
            embedding=embedding,
            clustering=clustering,
            min_duration_on=0.3,
            min_duration_off=0.5,
        )

        if not config.validate():
            raise RuntimeError(
                "Invalid Pyannote diarization configuration"
            )

        diarizer = sherpa.OfflineSpeakerDiarization(config)

        if int(diarizer.sample_rate) != SAMPLE_RATE:
            raise RuntimeError(
                f"Expected diarization sample rate {SAMPLE_RATE}, "
                f"got {diarizer.sample_rate}"
            )

        cls._sherpa = sherpa
        cls._diarizer = diarizer

    def diarize(self, audio_path: str) -> list[DiarizationInterval]:
        """Return chronologically ordered speaker intervals."""

        path = Path(audio_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {path}"
            )

        with wave.open(str(path), "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            frames = wav.readframes(wav.getnframes())

        if (
            sample_rate != SAMPLE_RATE
            or channels != 1
            or sample_width != 2
        ):
            raise ValueError(
                "Expected 16 kHz mono 16-bit PCM audio; "
                f"got {sample_rate} Hz, {channels} channels, "
                f"{sample_width * 8}-bit"
            )

        pcm = array("h")
        pcm.frombytes(frames)

        if sys.byteorder != "little":
            pcm.byteswap()

        del frames

        samples = [sample / 32768.0 for sample in pcm]

        del pcm
        gc.collect()

        if not samples:
            raise ValueError("Cannot diarize empty audio")

        result = self._diarizer.process(samples)

        del samples
        gc.collect()

        intervals = []

        for segment in result.sort_by_start_time():
            start = float(segment.start)
            end = float(segment.end)
            confidence = float(segment.confidence)
            speaker = int(segment.speaker)

            if (
                speaker < 0
                or start < 0
                or end <= start
                or not all(
                    map(
                        lambda value: value == value
                        and abs(value) != float("inf"),
                        (start, end, confidence),
                    )
                )
            ):
                continue

            intervals.append(
                DiarizationInterval(
                    speaker=speaker,
                    start=start,
                    end=end,
                    confidence=confidence,
                )
            )

        return intervals
