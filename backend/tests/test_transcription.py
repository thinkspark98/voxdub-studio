from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database import Base
from backend.app.models import Project, TranscriptSegment, TranslationSegment, VoiceSegment, SpeakerVoice
from backend.app.providers.asr.base import (
    TranscriptionResult,
    TranscriptionSegment as ASRSegment,
)
from backend.app.services import transcription


@pytest.fixture
def transcription_setup(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'transcription.db'}",
        connect_args={"check_same_thread": False},
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)

    monkeypatch.setattr(
        transcription,
        "AUDIO_DIR",
        tmp_path / "audio",
    )

    db = TestingSessionLocal()

    project = Project(
        owner_id="test-user",
        name="Transcription Test",
        source_language="auto",
        target_language="hi",
    )

    db.add(project)
    db.commit()
    db.refresh(project)

    video_path = tmp_path / "test-video.mp4"
    video_path.write_bytes(b"test video")

    def fake_extract_audio(video, output):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"fake wav audio")
        return output

    monkeypatch.setattr(
        transcription,
        "extract_audio",
        fake_extract_audio,
    )

    result = {
        "session": TestingSessionLocal,
        "project_id": project.id,
        "video_path": str(video_path),
        "audio_dir": tmp_path / "audio",
    }

    db.close()

    yield result

    engine.dispose()


class MockASRProvider:
    def transcribe(self, audio_path, language="auto"):
        assert Path(audio_path).is_file()
        assert language == "auto"

        return TranscriptionResult(
            language="en",
            segments=[
                ASRSegment(0.0, 2.0, "Hello everyone."),
                ASRSegment(2.0, 4.0, "Welcome to VoxDub."),
            ],
        )


def test_transcribe_project_saves_segments(transcription_setup):
    db = transcription_setup["session"]()

    try:
        result = transcription.transcribe_project(
            db,
            transcription_setup["project_id"],
            transcription_setup["video_path"],
            MockASRProvider(),
        )

        assert result["language"] == "en"
        assert result["segment_count"] == 2

        segments = (
            db.query(TranscriptSegment)
            .filter(
                TranscriptSegment.project_id
                == transcription_setup["project_id"]
            )
            .order_by(TranscriptSegment.segment_index)
            .all()
        )

        assert len(segments) == 2
        assert segments[0].text == "Hello everyone."
        assert segments[1].text == "Welcome to VoxDub."
        assert segments[0].start_time == 0.0
        assert segments[1].end_time == 4.0

        project = db.get(Project, transcription_setup["project_id"])
        assert project.source_language == "en"

        assert list(transcription_setup["audio_dir"].glob("*.wav")) == []

    finally:
        db.close()


def test_transcription_replaces_old_segments(transcription_setup):
    db = transcription_setup["session"]()

    try:
        project_id = transcription_setup["project_id"]

        db.add(
            TranscriptSegment(
                project_id=project_id,
                segment_index=0,
                start_time=0,
                end_time=1,
                text="Old transcript",
                language="en",
            )
        )
        db.commit()

        transcription.transcribe_project(
            db,
            project_id,
            transcription_setup["video_path"],
            MockASRProvider(),
        )

        segments = (
            db.query(TranscriptSegment)
            .filter(TranscriptSegment.project_id == project_id)
            .all()
        )

        assert len(segments) == 2
        assert all(s.text != "Old transcript" for s in segments)

    finally:
        db.close()


def test_failed_asr_preserves_old_transcript(transcription_setup):
    db = transcription_setup["session"]()

    class FailedProvider:
        def transcribe(self, audio_path, language="auto"):
            raise RuntimeError("ASR failed")

    try:
        project_id = transcription_setup["project_id"]

        db.add(
            TranscriptSegment(
                project_id=project_id,
                segment_index=0,
                start_time=0,
                end_time=1,
                text="Keep this transcript",
                language="en",
            )
        )
        db.commit()

        with pytest.raises(RuntimeError, match="ASR failed"):
            transcription.transcribe_project(
                db,
                project_id,
                transcription_setup["video_path"],
                FailedProvider(),
            )

        db.expire_all()

        segments = (
            db.query(TranscriptSegment)
            .filter(TranscriptSegment.project_id == project_id)
            .all()
        )

        assert len(segments) == 1
        assert segments[0].text == "Keep this transcript"

        assert list(transcription_setup["audio_dir"].glob("*.wav")) == []

    finally:
        db.close()


def test_invalid_timestamps_preserve_old_transcript(transcription_setup):
    db = transcription_setup["session"]()

    class InvalidProvider:
        def transcribe(self, audio_path, language="auto"):
            return TranscriptionResult(
                language="en",
                segments=[
                    ASRSegment(5.0, 2.0, "Invalid timing"),
                ],
            )

    try:
        project_id = transcription_setup["project_id"]

        db.add(
            TranscriptSegment(
                project_id=project_id,
                segment_index=0,
                start_time=0,
                end_time=1,
                text="Existing transcript",
                language="en",
            )
        )
        db.commit()

        with pytest.raises(ValueError, match="Invalid timestamps"):
            transcription.transcribe_project(
                db,
                project_id,
                transcription_setup["video_path"],
                InvalidProvider(),
            )

        db.expire_all()

        segments = (
            db.query(TranscriptSegment)
            .filter(TranscriptSegment.project_id == project_id)
            .all()
        )

        assert len(segments) == 1
        assert segments[0].text == "Existing transcript"

    finally:
        db.close()


def test_successful_retranscription_invalidates_old_translations_and_voice(
    transcription_setup,
    tmp_path,
):
    db = transcription_setup["session"]()

    try:
        project_id = transcription_setup["project_id"]

        transcript = TranscriptSegment(
            project_id=project_id,
            segment_index=0,
            start_time=0,
            end_time=2,
            text="Old transcript",
            speaker_id="speaker-1",
            language="en",
        )
        db.add(transcript)
        db.flush()

        translation = TranslationSegment(
            project_id=project_id,
            transcript_segment_id=transcript.id,
            segment_index=0,
            start_time=0,
            end_time=2,
            source_text="Old transcript",
            translated_text="पुराना अनुवाद",
            source_language="en",
            target_language="hi",
        )
        db.add(translation)
        db.flush()

        audio_path = tmp_path / "generated_audio" / "old_voice.wav"
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        audio_path.write_bytes(b"old generated audio")

        db.add(
            VoiceSegment(
                project_id=project_id,
                translation_segment_id=translation.id,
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

        assignment = SpeakerVoice(
            project_id=project_id,
            speaker_id="speaker-1",
            speaker_name="Speaker 1",
            voice_id="supertonic-0",
            voice_name="Supertonic Voice 1",
            provider="supertonic",
            language="hi-IN",
            is_active=True,
        )
        db.add(assignment)
        db.commit()

        transcription.transcribe_project(
            db,
            project_id,
            transcription_setup["video_path"],
            MockASRProvider(),
        )

        db.expire_all()

        assert db.query(TranslationSegment).filter(
            TranslationSegment.project_id == project_id
        ).count() == 0

        assert db.query(VoiceSegment).filter(
            VoiceSegment.project_id == project_id
        ).count() == 0

        assert not audio_path.exists()

        assert db.query(SpeakerVoice).filter(
            SpeakerVoice.project_id == project_id
        ).count() == 1

    finally:
        db.close()


def test_cancellation_preserves_old_transcript(transcription_setup):
    import threading

    db = transcription_setup["session"]()
    cancel_event = threading.Event()
    cancel_event.set()

    try:
        project_id = transcription_setup["project_id"]

        db.add(
            TranscriptSegment(
                project_id=project_id,
                segment_index=0,
                start_time=0,
                end_time=1,
                text="Keep this transcript",
                language="en",
            )
        )
        db.commit()

        with pytest.raises(
            RuntimeError,
            match="Transcription cancelled",
        ):
            transcription.transcribe_project(
                db,
                project_id,
                transcription_setup["video_path"],
                MockASRProvider(),
                cancel_event=cancel_event,
            )

        db.expire_all()

        segments = (
            db.query(TranscriptSegment)
            .filter(TranscriptSegment.project_id == project_id)
            .all()
        )

        assert len(segments) == 1
        assert segments[0].text == "Keep this transcript"
        assert list(transcription_setup["audio_dir"].glob("*.wav")) == []

    finally:
        db.close()


def test_diarization_assigns_aligned_speaker_ids(transcription_setup):
    from backend.app.providers.diarization.pyannote import (
        DiarizationInterval,
    )

    db = transcription_setup["session"]()

    class SpeakerASR:
        def transcribe(self, audio_path, language="auto"):
            return TranscriptionResult(
                language="en",
                segments=[
                    ASRSegment(0.0, 2.0, "First speaker.", "speaker-original-1"),
                    ASRSegment(2.0, 4.0, "Second speaker.", "speaker-original-2"),
                ],
            )

    class MockDiarization:
        def diarize(self, audio_path):
            return [
                DiarizationInterval(1, 0.0, 2.0, 0.90),
                DiarizationInterval(0, 2.0, 4.0, 0.90),
            ]

    try:
        transcription.transcribe_project(
            db,
            transcription_setup["project_id"],
            transcription_setup["video_path"],
            SpeakerASR(),
            diarization_provider=MockDiarization(),
        )

        segments = (
            db.query(TranscriptSegment)
            .filter(
                TranscriptSegment.project_id
                == transcription_setup["project_id"]
            )
            .order_by(TranscriptSegment.segment_index)
            .all()
        )

        assert [s.speaker_id for s in segments] == [
            "speaker-1",
            "speaker-0",
        ]

    finally:
        db.close()


def test_empty_diarization_preserves_asr_speaker_ids(transcription_setup):
    db = transcription_setup["session"]()

    class SpeakerASR:
        def transcribe(self, audio_path, language="auto"):
            return TranscriptionResult(
                language="en",
                segments=[
                    ASRSegment(0.0, 2.0, "First speaker.", "speaker-original-1"),
                    ASRSegment(2.0, 4.0, "Second speaker.", "speaker-original-2"),
                ],
            )

    class EmptyDiarization:
        def diarize(self, audio_path):
            return []

    try:
        transcription.transcribe_project(
            db,
            transcription_setup["project_id"],
            transcription_setup["video_path"],
            SpeakerASR(),
            diarization_provider=EmptyDiarization(),
        )

        segments = (
            db.query(TranscriptSegment)
            .filter(
                TranscriptSegment.project_id
                == transcription_setup["project_id"]
            )
            .order_by(TranscriptSegment.segment_index)
            .all()
        )

        assert [s.speaker_id for s in segments] == [
            "speaker-original-1",
            "speaker-original-2",
        ]

    finally:
        db.close()


def test_failed_diarization_preserves_asr_speaker_ids(transcription_setup):
    db = transcription_setup["session"]()

    class SpeakerASR:
        def transcribe(self, audio_path, language="auto"):
            return TranscriptionResult(
                language="en",
                segments=[
                    ASRSegment(0.0, 2.0, "First speaker.", "speaker-original-1"),
                    ASRSegment(2.0, 4.0, "Second speaker.", "speaker-original-2"),
                ],
            )

    class FailedDiarization:
        def diarize(self, audio_path):
            raise RuntimeError("Diarization unavailable")

    try:
        transcription.transcribe_project(
            db,
            transcription_setup["project_id"],
            transcription_setup["video_path"],
            SpeakerASR(),
            diarization_provider=FailedDiarization(),
        )

        segments = (
            db.query(TranscriptSegment)
            .filter(
                TranscriptSegment.project_id
                == transcription_setup["project_id"]
            )
            .order_by(TranscriptSegment.segment_index)
            .all()
        )

        assert [s.speaker_id for s in segments] == [
            "speaker-original-1",
            "speaker-original-2",
        ]

    finally:
        db.close()


def test_cancellation_during_diarization_preserves_old_transcript(
    transcription_setup,
):
    import threading

    from backend.app.providers.diarization.pyannote import (
        DiarizationInterval,
    )

    db = transcription_setup["session"]()
    cancel_event = threading.Event()
    project_id = transcription_setup["project_id"]

    class MockDiarization:
        def diarize(self, audio_path):
            cancel_event.set()
            return [
                DiarizationInterval(1, 0.0, 2.0, 0.90),
            ]

    try:
        db.add(
            TranscriptSegment(
                project_id=project_id,
                segment_index=0,
                start_time=0,
                end_time=1,
                text="Keep this transcript",
                language="en",
            )
        )
        db.commit()

        with pytest.raises(
            RuntimeError,
            match="Transcription cancelled",
        ):
            transcription.transcribe_project(
                db,
                project_id,
                transcription_setup["video_path"],
                MockASRProvider(),
                cancel_event=cancel_event,
                diarization_provider=MockDiarization(),
            )

        db.expire_all()

        segments = (
            db.query(TranscriptSegment)
            .filter(TranscriptSegment.project_id == project_id)
            .all()
        )

        assert len(segments) == 1
        assert segments[0].text == "Keep this transcript"

    finally:
        db.close()


def test_transcription_creates_automatic_piper_assignment(
    transcription_setup, monkeypatch
):
    from backend.app.providers.diarization.pyannote import DiarizationInterval

    monkeypatch.setattr(
        transcription,
        "profile_speakers",
        lambda *args: {
            "speaker-1": {
                "voice": "feminine",
                "confidence": 0.90,
                "median_pitch_hz": 230.0,
            }
        },
    )

    class MockDiarization:
        def diarize(self, audio_path):
            return [DiarizationInterval(1, 0.0, 2.0, 0.95)]

    db = transcription_setup["session"]()
    try:
        transcription.transcribe_project(
            db,
            transcription_setup["project_id"],
            transcription_setup["video_path"],
            MockASRProvider(),
            diarization_provider=MockDiarization(),
        )

        assignment = db.query(SpeakerVoice).filter(
            SpeakerVoice.project_id == transcription_setup["project_id"],
            SpeakerVoice.speaker_id == "speaker-1",
            SpeakerVoice.is_active.is_(True),
        ).one()

        assert assignment.provider == "piper"
        assert assignment.voice_id == "hi-IN-priyamvada"
        assert '"assignment_mode": "auto"' in assignment.settings
    finally:
        db.close()


def test_transcription_preserves_manual_voice_assignment(
    transcription_setup, monkeypatch
):
    from backend.app.providers.diarization.pyannote import DiarizationInterval

    monkeypatch.setattr(
        transcription,
        "profile_speakers",
        lambda *args: {
            "speaker-1": {
                "voice": "feminine",
                "confidence": 0.90,
                "median_pitch_hz": 230.0,
            }
        },
    )

    db = transcription_setup["session"]()
    try:
        manual = SpeakerVoice(
            project_id=transcription_setup["project_id"],
            speaker_id="speaker-1",
            speaker_name="Speaker 1",
            voice_id="hi-IN-rohan",
            voice_name="Rohan",
            provider="piper",
            language="hi-IN",
            is_active=True,
            settings='{"speed": 1.0}',
        )
        db.add(manual)
        db.commit()

        class MockDiarization:
            def diarize(self, audio_path):
                return [DiarizationInterval(1, 0.0, 2.0, 0.95)]

        transcription.transcribe_project(
            db,
            transcription_setup["project_id"],
            transcription_setup["video_path"],
            MockASRProvider(),
            diarization_provider=MockDiarization(),
        )

        assignments = db.query(SpeakerVoice).filter(
            SpeakerVoice.project_id == transcription_setup["project_id"],
            SpeakerVoice.speaker_id == "speaker-1",
            SpeakerVoice.is_active.is_(True),
        ).all()

        assert len(assignments) == 1
        assert assignments[0].voice_id == "hi-IN-rohan"
        assert assignments[0].settings == '{"speed": 1.0}'
    finally:
        db.close()
