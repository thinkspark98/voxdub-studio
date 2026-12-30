import pytest

from backend.app.providers.translation.argos import ArgosTranslationProvider


@pytest.fixture
def provider():
    return ArgosTranslationProvider()


def test_chinese_to_hindi(provider):
    result = provider.translate("你好", source_language="zh")

    assert result.translated_text
    assert result.target_language == "hi"
    assert result.source_language == "zh"


def test_english_to_hindi(provider):
    result = provider.translate(
        "Hello, how are you?",
        source_language="en",
    )

    assert result.translated_text
    assert result.target_language == "hi"
    assert result.source_language == "en"


def test_rejects_empty_text(provider):
    with pytest.raises(ValueError, match="Text cannot be empty"):
        provider.translate("", source_language="zh")


def test_rejects_unsupported_source(provider):
    with pytest.raises(ValueError, match="Unsupported source language"):
        provider.translate("こんにちは", source_language="ja")


def test_rejects_unsupported_target(provider):
    with pytest.raises(ValueError, match="Hindi output only"):
        provider.translate(
            "Hello",
            source_language="en",
            target_language="fr",
        )
