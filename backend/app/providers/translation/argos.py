import os

# Android environment may not have Stanza installed.
os.environ.setdefault("ARGOS_CHUNK_TYPE", "NONE")

import argostranslate.translate

from backend.app.providers.translation.base import (
    TranslationProvider,
    TranslationResult,
)


class ArgosTranslationProvider(TranslationProvider):
    """Free offline translation using installed Argos language packages."""

    SUPPORTED_TARGETS = {"hi", "hi-in"}

    def __init__(self):
        languages = argostranslate.translate.get_installed_languages()
        self.languages = {language.code: language for language in languages}

    def _get_route(self, source: str, target: str):
        source_language = self.languages.get(source)
        target_language = self.languages.get(target)

        if source_language is None or target_language is None:
            raise ValueError(
                f"Argos language package unavailable: {source} -> {target}"
            )

        translation = source_language.get_translation(target_language)

        if translation is None:
            raise ValueError(
                f"Argos translation package unavailable: {source} -> {target}"
            )

        return translation

    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str = "hi",
    ) -> TranslationResult:

        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        source = source_language.lower().replace("-cn", "").replace("-in", "")
        target = target_language.lower()

        if target not in self.SUPPORTED_TARGETS:
            raise ValueError("Argos provider currently supports Hindi output only")

        target = "hi"

        if source == "zh":
            first_stage = self._get_route("zh", "en")
            second_stage = self._get_route("en", "hi")

            english_text = first_stage.translate(text.strip())
            translated_text = second_stage.translate(english_text)

        elif source == "en":
            translated_text = self._get_route("en", "hi").translate(text.strip())

        else:
            raise ValueError(
                f"Unsupported source language for Argos Hindi translation: {source}"
            )

        if not translated_text or not translated_text.strip():
            raise RuntimeError("Argos returned an empty translation")

        return TranslationResult(
            translated_text=translated_text.strip(),
            source_language=source,
            target_language="hi",
        )
