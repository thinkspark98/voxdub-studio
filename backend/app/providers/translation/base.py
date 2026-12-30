from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class TranslationResult:
    translated_text: str
    source_language: str
    target_language: str


class TranslationProvider(ABC):

    @abstractmethod
    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str = "hi",
    ) -> TranslationResult:
        """Translate text between supported languages."""
        raise NotImplementedError
