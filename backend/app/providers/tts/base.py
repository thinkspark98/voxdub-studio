from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class TTSResult:
    audio_path: str
    duration: float | None = None
    language: str = "hi-IN"
    voice_id: str | None = None


class TTSProvider(ABC):
    @abstractmethod
    def synthesize(
        self,
        text: str,
        output_path: str,
        language: str = "hi-IN",
        voice_id: str | None = None,
    ) -> TTSResult:
        """Generate speech audio from translated text."""
        raise NotImplementedError
