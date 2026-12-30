import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base
from backend.app.models import (
    Project,
    TranscriptSegment,
    TranslationSegment,
    VoiceSegment,
)
from backend.app.providers.translation.base import TranslationResult
from backend.app.services.translation import translate_project


class MockTranslationProvider:
    def translate(self, text, source_language, target_language="hi"):
        return TranslationResult(
            translated_text=f"हिंदी: {text}",
            source_language=source_language,
            target_language="hi-IN",
        )


class FailingTranslationProvider:
    def translate(self, text, source_language, target_language="hi"):
        raise RuntimeError("Translation provider failed")


@pytest.fixture
def translation_db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()

    project = Project(
        owner_id="test-user",
        name="Translation Test Project",
        source_language="en",
        target_language="hi",
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    db.add_all([
        TranscriptSegment(
            project_id=project.id,
            segment_index=0,
            start_time=0.0,
            end_time=2.0,
            text="Hello",
            language="en",
        ),
        TranscriptSegment(
            project_id=project.id,
            segment_index=1,
            start_time=2.0,
            end_time=4.0,
            text="How are you?",
            language="en",
        ),
    ])
    db.commit()

    yield db, project.id

    db.close()
    engine.dispose()


def test_translate_project_saves_all_segments(translation_db):
    db, project_id = translation_db

    result = translate_project(
        db,
        project_id,
        MockTranslationProvider(),
    )

    saved = (
        db.query(TranslationSegment)
        .filter_by(project_id=project_id, target_language="hi")
        .order_by(TranslationSegment.segment_index)
        .all()
    )

    assert result["segment_count"] == 2
    assert len(saved) == 2
    assert saved[0].translated_text == "हिंदी: Hello"
    assert saved[1].translated_text == "हिंदी: How are you?"
    assert saved[0].start_time == 0.0
    assert saved[1].end_time == 4.0


def test_translation_failure_preserves_old_translations(translation_db):
    db, project_id = translation_db

    old_translation = TranslationSegment(
        project_id=project_id,
        segment_index=0,
        start_time=0.0,
        end_time=2.0,
        source_text="Hello",
        translated_text="पुराना अनुवाद",
        source_language="en",
        target_language="hi",
    )
    db.add(old_translation)
    db.commit()

    with pytest.raises(RuntimeError, match="provider failed"):
        translate_project(
            db,
            project_id,
            FailingTranslationProvider(),
        )

    saved = (
        db.query(TranslationSegment)
        .filter_by(project_id=project_id, target_language="hi")
        .all()
    )

    assert len(saved) == 1
    assert saved[0].translated_text == "पुराना अनुवाद"


def test_translate_project_rejects_missing_transcript(translation_db):
    db, project_id = translation_db

    db.query(TranscriptSegment).filter_by(
        project_id=project_id
    ).delete()
    db.commit()

    with pytest.raises(ValueError, match="No transcript"):
        translate_project(
            db,
            project_id,
            MockTranslationProvider(),
        )


def test_translate_project_rejects_unsupported_language(translation_db):
    db, project_id = translation_db

    with pytest.raises(ValueError, match="Only Hindi"):
        translate_project(
            db,
            project_id,
            MockTranslationProvider(),
            target_language="bn",
        )



def test_retranslation_invalidates_old_voice_but_preserves_other_languages(
    translation_db,
    tmp_path,
    monkeypatch,
):
    from backend.app.services import translation

    db, project_id = translation_db

    hindi = TranslationSegment(
        project_id=project_id,
        segment_index=0,
        start_time=0,
        end_time=2,
        source_text="Hello",
        translated_text="पुराना अनुवाद",
        source_language="en",
        target_language="hi",
    )

    bengali = TranslationSegment(
        project_id=project_id,
        segment_index=0,
        start_time=0,
        end_time=2,
        source_text="Hello",
        translated_text="পুরানো অনুবাদ",
        source_language="en",
        target_language="bn",
    )

    db.add_all([hindi, bengali])
    db.flush()

    audio_path = tmp_path / "storage" / "generated_audio" / project_id / "old_voice.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"old generated audio")

    db.add(
        VoiceSegment(
            project_id=project_id,
            translation_segment_id=hindi.id,
            segment_index=0,
            speaker_id="speaker-1",
            start_time=0,
            end_time=2,
            audio_path=str(audio_path),
            duration=2,
            provider="supertonic",
            voice_id="supertonic-0",
            sample_rate=44100,
        )
    )
    db.commit()

    translation.PROJECT_ROOT = tmp_path

    translate_project(
        db,
        project_id,
        MockTranslationProvider(),
    )

    db.expire_all()

    hindi_rows = db.query(TranslationSegment).filter_by(
        project_id=project_id,
        target_language="hi",
    ).all()

    bengali_rows = db.query(TranslationSegment).filter_by(
        project_id=project_id,
        target_language="bn",
    ).all()

    voice_rows = db.query(VoiceSegment).filter_by(
        project_id=project_id,
    ).all()

    assert len(hindi_rows) == 2
    assert len(bengali_rows) == 1
    assert bengali_rows[0].translated_text == "পুরানো অনুবাদ"
    assert len(voice_rows) == 0
    assert not audio_path.exists()


def test_cancellation_preserves_old_translations(translation_db):
    import threading

    db, project_id = translation_db
    cancel_event = threading.Event()

    old_translation = TranslationSegment(
        project_id=project_id,
        segment_index=0,
        start_time=0.0,
        end_time=2.0,
        source_text="Hello",
        translated_text="पुराना अनुवाद",
        source_language="en",
        target_language="hi",
    )
    db.add(old_translation)
    db.commit()

    class CancellingProvider:
        def translate(self, text, source_language, target_language="hi"):
            cancel_event.set()
            return TranslationResult(
                translated_text=f"हिंदी: {text}",
                source_language=source_language,
                target_language="hi-IN",
            )

    with pytest.raises(RuntimeError, match="Translation cancelled"):
        translate_project(
            db,
            project_id,
            CancellingProvider(),
            cancel_event=cancel_event,
        )

    db.expire_all()

    saved = (
        db.query(TranslationSegment)
        .filter_by(project_id=project_id, target_language="hi")
        .all()
    )

    assert len(saved) == 1
    assert saved[0].translated_text == "पुराना अनुवाद"
