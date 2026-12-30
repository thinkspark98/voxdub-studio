from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class TranscriptionSegment:
    start_time: float
    end_time: float
    text: str
    speaker_id: str | None = None


@dataclass
class TranscriptionResult:
    language: str
    segments: list[TranscriptionSegment]


class ASRProvider(ABC):
    @abstractmethod
    def transcribe(
        self,
        audio_path: str,
        language: str = "auto",
    ) -> TranscriptionResult:
        """Convert audio speech into timestamped text segments."""
        raise NotImplementedError
