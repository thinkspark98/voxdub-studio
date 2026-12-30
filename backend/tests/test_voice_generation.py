import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base
from backend.app.models import (
    Project,
    TranscriptSegment,
    TranslationSegment,
    SpeakerVoice,
    VoiceSegment,
)
from backend.app.services import voice_generation


class MockTTSProvider:
    def __init__(self):
        self.calls = []

    def synthesize(self, text, output_path, language="hi-IN", voice_id=None):
        self.calls.append({
            "text": text,
            "language": language,
            "voice_id": voice_id,
        })

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with wave.open(str(output_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * 16000)

        return SimpleNamespace(
            audio_path=str(output_path),
            duration=1.0,
            voice_id=voice_id,
        )


@pytest.fixture
def voice_db(tmp_path, monkeypatch):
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
        name="Voice Test Project",
        source_language="en",
        target_language="hi",
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    transcript = TranscriptSegment(
        project_id=project.id,
        segment_index=0,
        start_time=1.5,
        end_time=3.5,
        text="Hello friends",
        language="en",
        speaker_id="speaker_1",
    )
    db.add(transcript)
    db.commit()
    db.refresh(transcript)

    translation = TranslationSegment(
        project_id=project.id,
        transcript_segment_id=transcript.id,
        segment_index=0,
        start_time=1.5,
        end_time=3.5,
        source_text="Hello friends",
        translated_text="नमस्ते दोस्तों",
        source_language="en",
        target_language="hi",
    )
    db.add(translation)

    assignment = SpeakerVoice(
        project_id=project.id,
        speaker_id="speaker_1",
        speaker_name="Speaker 1",
        voice_id="supertonic-0",
        voice_name="Supertonic Voice 0",
        provider="supertonic",
        language="hi-IN",
        is_active=True,
        settings='{"speed": 0.90}',
    )
    db.add(assignment)
    db.commit()

    mock_provider = MockTTSProvider()

    monkeypatch.setattr(
        voice_generation,
        "AUDIO_DIR",
        tmp_path / "generated_audio",
    )
    monkeypatch.setattr(
        voice_generation,
        "_create_provider",
        lambda provider, voice_id, speed: mock_provider,
    )

    yield db, project.id, mock_provider

    db.close()
    engine.dispose()


def test_generates_audio_from_translated_text(voice_db):
    db, project_id, provider = voice_db

    result = voice_generation.generate_voice_project(
        db,
        project_id,
        target_language="hi",
    )

    assert result["segment_count"] == 1
    assert provider.calls[0]["text"] == "नमस्ते दोस्तों"
    assert provider.calls[0]["text"] != "Hello friends"
    assert provider.calls[0]["voice_id"] == "supertonic-0"

    saved = db.query(VoiceSegment).filter_by(
        project_id=project_id
    ).one()

    assert Path(saved.audio_path).is_file()
    assert saved.provider == "supertonic"
    assert saved.voice_id == "supertonic-0"
    assert saved.speaker_id == "speaker_1"


def test_preserves_original_timestamps(voice_db):
    db, project_id, provider = voice_db

    voice_generation.generate_voice_project(
        db,
        project_id,
        target_language="hi",
    )

    saved = db.query(VoiceSegment).filter_by(
        project_id=project_id
    ).one()

    assert saved.start_time == 1.5
    assert saved.end_time == 3.5
    assert saved.segment_index == 0
    assert saved.duration == 1.0
    assert saved.sample_rate == 16000


def test_rerun_updates_existing_voice_segment(voice_db):
    db, project_id, provider = voice_db

    voice_generation.generate_voice_project(
        db,
        project_id,
        target_language="hi",
    )

    first = db.query(VoiceSegment).filter_by(
        project_id=project_id
    ).one()

    first_id = first.id
    first_audio = first.audio_path

    voice_generation.generate_voice_project(
        db,
        project_id,
        target_language="hi",
    )

    saved = db.query(VoiceSegment).filter_by(
        project_id=project_id
    ).all()

    assert len(saved) == 1
    assert saved[0].id == first_id
    assert saved[0].audio_path != first_audio
    assert Path(saved[0].audio_path).is_file()
    assert not Path(first_audio).exists()
    assert len(provider.calls) == 2


def test_cancellation_cleans_new_audio_and_preserves_old_voice(voice_db):
    import threading

    db, project_id, provider = voice_db
    cancel_event = threading.Event()

    translation = db.query(TranslationSegment).filter_by(
        project_id=project_id,
        target_language="hi",
    ).one()

    old_audio = voice_generation.AUDIO_DIR / project_id / "old_voice.wav"
    old_audio.parent.mkdir(parents=True, exist_ok=True)
    old_audio.write_bytes(b"old audio")

    old_voice = VoiceSegment(
        project_id=project_id,
        translation_segment_id=translation.id,
        segment_index=0,
        speaker_id="speaker_1",
        start_time=1.5,
        end_time=3.5,
        audio_path=str(old_audio),
        duration=1.0,
        provider="supertonic",
        voice_id="supertonic-0",
        sample_rate=16000,
    )
    db.add(old_voice)
    db.commit()
    old_voice_id = old_voice.id

    original_synthesize = provider.synthesize

    def synthesize_then_cancel(*args, **kwargs):
        result = original_synthesize(*args, **kwargs)
        cancel_event.set()
        return result

    provider.synthesize = synthesize_then_cancel

    with pytest.raises(RuntimeError, match="Voice generation cancelled"):
        voice_generation.generate_voice_project(
            db,
            project_id,
            target_language="hi",
            cancel_event=cancel_event,
        )

    db.expire_all()

    saved = db.query(VoiceSegment).filter_by(
        project_id=project_id
    ).all()

    assert len(saved) == 1
    assert saved[0].id == old_voice_id
    assert saved[0].audio_path == str(old_audio)
    assert old_audio.is_file()

    generated_files = list(
        voice_generation.AUDIO_DIR.glob("**/*.wav")
    )
    assert generated_files == [old_audio]
