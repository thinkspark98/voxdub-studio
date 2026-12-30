import os

import httpx

from backend.app.providers.translation.base import (
    TranslationProvider,
    TranslationResult,
)


class SarvamTranslationProvider(TranslationProvider):

    API_URL = "https://api.sarvam.ai/translate"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("SARVAM_API_KEY")

        if not self.api_key:
            raise ValueError("SARVAM_API_KEY environment variable is missing")

    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str = "hi",
    ) -> TranslationResult:

        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        if len(text) > 1000:
            raise ValueError("Mayura translation input cannot exceed 1000 characters")

        if source_language.lower() not in ("en", "en-in"):
            raise ValueError(
                "Sarvam Mayura provider currently supports English input only "
                "in this integration. Mandarin requires another provider."
            )

        if target_language.lower() not in ("hi", "hi-in"):
            raise ValueError("This provider currently supports Hindi output only")

        payload = {
            "input": text.strip(),
            "source_language_code": "en-IN",
            "target_language_code": "hi-IN",
            "model": "mayura:v1",
            "mode": "modern-colloquial",
        }

        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }

        try:
            response = httpx.post(
                self.API_URL,
                json=payload,
                headers=headers,
                timeout=30.0,
            )
            response.raise_for_status()
            data = response.json()

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Sarvam translation API returned HTTP {exc.response.status_code}"
            ) from exc

        except httpx.RequestError as exc:
            raise RuntimeError("Could not connect to Sarvam translation API") from exc

        translated_text = data.get("translated_text")

        if not translated_text or not translated_text.strip():
            raise RuntimeError("Sarvam returned an empty translation")

        return TranslationResult(
            translated_text=translated_text.strip(),
            source_language=data.get("source_language_code", "en-IN"),
            target_language="hi-IN",
        )
