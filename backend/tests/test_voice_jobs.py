import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db
from backend.app.models import (
    Project,
    ProcessingJob,
    JobStatus,
    JobType,
    TranscriptSegment,
    TranslationSegment,
    SpeakerVoice,
    Preview,
)


@pytest.fixture
def voice_job_env():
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

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    db = TestingSessionLocal()

    project = Project(
        owner_id="test-user",
        name="Voice Job Test",
        source_language="en",
        target_language="hi",
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    transcript = TranscriptSegment(
        project_id=project.id,
        segment_index=0,
        start_time=0.0,
        end_time=2.0,
        text="Hello friends",
        language="en",
        speaker_id="speaker_1",
    )
    db.add(transcript)
    db.commit()
    db.refresh(transcript)

    db.add(
        TranslationSegment(
            project_id=project.id,
            transcript_segment_id=transcript.id,
            segment_index=0,
            start_time=0.0,
            end_time=2.0,
            source_text="Hello friends",
            translated_text="नमस्ते दोस्तों",
            source_language="en",
            target_language="hi",
        )
    )

    db.add(
        SpeakerVoice(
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
    )

    db.commit()
    project_id = project.id
    db.close()

    client = TestClient(app)

    yield client, project_id, TestingSessionLocal

    client.close()
    app.dependency_overrides.clear()
    engine.dispose()


def test_create_voice_generation_job(voice_job_env):
    client, project_id, session_factory = voice_job_env

    response = client.post(
        f"/api/projects/{project_id}/generate-voice",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 202

    data = response.json()
    assert data["project_id"] == project_id
    assert data["job_type"] == "generate_voice"
    assert data["status"] == "queued"
    assert data["progress"] == 0

    db = session_factory()
    try:
        job = db.query(ProcessingJob).filter_by(
            project_id=project_id,
            job_type=JobType.GENERATE_VOICE,
        ).one()

        assert job.owner_id == "test-user"
        assert job.status == JobStatus.QUEUED
    finally:
        db.close()


def test_voice_generation_requires_active_assignment(voice_job_env):
    client, project_id, session_factory = voice_job_env

    db = session_factory()
    try:
        db.query(SpeakerVoice).filter_by(
            project_id=project_id,
            speaker_id="speaker_1",
        ).delete()
        db.commit()
    finally:
        db.close()

    response = client.post(
        f"/api/projects/{project_id}/generate-voice",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 400
    assert "No active voice assignment" in response.json()["detail"]


def test_voice_generation_requires_complete_translations(voice_job_env):
    client, project_id, session_factory = voice_job_env

    db = session_factory()
    try:
        db.query(TranslationSegment).filter_by(
            project_id=project_id,
            target_language="hi",
        ).delete()
        db.commit()
    finally:
        db.close()

    response = client.post(
        f"/api/projects/{project_id}/generate-voice",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 400
    assert "Hindi translations are incomplete" in response.json()["detail"]


def test_duplicate_voice_generation_returns_existing_job(voice_job_env):
    client, project_id, session_factory = voice_job_env

    url = f"/api/projects/{project_id}/generate-voice"
    headers = {"X-Voxdub-User": "test-user"}

    first = client.post(url, headers=headers)
    second = client.post(url, headers=headers)

    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["id"] == second.json()["id"]

    db = session_factory()
    try:
        count = db.query(ProcessingJob).filter_by(
            project_id=project_id,
            job_type=JobType.GENERATE_VOICE,
        ).count()

        assert count == 1
    finally:
        db.close()


def test_voice_generation_rejects_unidentified_speaker(voice_job_env):
    client, project_id, session_factory = voice_job_env

    db = session_factory()
    try:
        transcript = db.query(TranscriptSegment).filter_by(
            project_id=project_id,
        ).one()
        transcript.speaker_id = None
        db.commit()
    finally:
        db.close()

    response = client.post(
        f"/api/projects/{project_id}/generate-voice",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 400
    assert "Speaker ID missing" in response.json()["detail"]

def _create_test_voice_segment(
    session_factory,
    project_id,
    audio_path,
):
    from backend.app.models import (
        TranslationSegment,
        VoiceSegment,
    )

    db = session_factory()
    try:
        translation = db.query(TranslationSegment).filter_by(
            project_id=project_id,
            target_language="hi",
        ).one()

        segment = VoiceSegment(
            project_id=project_id,
            translation_segment_id=translation.id,
            segment_index=0,
            speaker_id="speaker_1",
            start_time=0.0,
            end_time=2.0,
            audio_path=str(audio_path),
            duration=1.0,
            provider="supertonic",
            voice_id="supertonic-0",
            sample_rate=16000,
        )

        db.add(segment)
        db.commit()
        db.refresh(segment)

        return segment.id
    finally:
        db.close()


def test_list_voice_segments(voice_job_env, tmp_path, monkeypatch):
    from backend.app.api import voices

    client, project_id, session_factory = voice_job_env

    monkeypatch.setattr(
        voices,
        "AUDIO_DIR",
        tmp_path / "generated_audio",
    )

    audio_dir = voices.AUDIO_DIR / project_id
    audio_dir.mkdir(parents=True)

    audio_path = audio_dir / "segment_0.wav"
    audio_path.write_bytes(b"test wav data")

    _create_test_voice_segment(
        session_factory,
        project_id,
        audio_path,
    )

    response = client.get(
        f"/api/projects/{project_id}/voice-segments",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200

    data = response.json()
    assert len(data) == 1
    assert data[0]["segment_index"] == 0
    assert data[0]["speaker_id"] == "speaker_1"
    assert data[0]["audio_available"] is True
    assert data[0]["audio_url"].endswith("/audio")


def test_stream_voice_segment(voice_job_env, tmp_path, monkeypatch):
    from backend.app.api import voices

    client, project_id, session_factory = voice_job_env

    monkeypatch.setattr(
        voices,
        "AUDIO_DIR",
        tmp_path / "generated_audio",
    )

    audio_dir = voices.AUDIO_DIR / project_id
    audio_dir.mkdir(parents=True)

    audio_content = b"test wav audio content"
    audio_path = audio_dir / "segment_0.wav"
    audio_path.write_bytes(audio_content)

    segment_id = _create_test_voice_segment(
        session_factory,
        project_id,
        audio_path,
    )

    response = client.get(
        f"/api/projects/{project_id}/voice-segments/"
        f"{segment_id}/audio",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content == audio_content


def test_voice_audio_rejects_other_owner(
    voice_job_env,
):
    client, project_id, session_factory = voice_job_env

    response = client.get(
        f"/api/projects/{project_id}/voice-segments",
        headers={"X-Voxdub-User": "other-user"},
    )

    assert response.status_code == 404


def test_voice_audio_rejects_path_outside_project_directory(
    voice_job_env,
    tmp_path,
    monkeypatch,
):
    from backend.app.api import voices

    client, project_id, session_factory = voice_job_env

    monkeypatch.setattr(
        voices,
        "AUDIO_DIR",
        tmp_path / "generated_audio",
    )

    outside_path = tmp_path / "outside.wav"
    outside_path.write_bytes(b"private file")

    segment_id = _create_test_voice_segment(
        session_factory,
        project_id,
        outside_path,
    )

    list_response = client.get(
        f"/api/projects/{project_id}/voice-segments",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert list_response.status_code == 200
    assert list_response.json()[0]["audio_available"] is False

    audio_response = client.get(
        f"/api/projects/{project_id}/voice-segments/"
        f"{segment_id}/audio",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert audio_response.status_code == 404


def test_voice_regeneration_invalidates_old_preview(voice_job_env, tmp_path):
    client, project_id, session_factory = voice_job_env

    db = session_factory()
    preview = Preview(
        project_id=project_id,
        storage_path=str(tmp_path / "old-preview.mp4"),
        file_size=100,
        duration=2.0,
        voice_segment_count=1,
        status="ready",
    )
    db.add(preview)
    db.commit()
    db.refresh(preview)
    preview_id = preview.id
    db.close()

    response = client.post(
        f"/api/projects/{project_id}/voice-segments/"
        f"{_get_translation_id(session_factory, project_id)}/regenerate",
        headers={"X-Voxdub-User": "test-user"},
    )
    assert response.status_code == 202

    db = session_factory()
    try:
        updated = db.query(Preview).filter_by(id=preview_id).one()
        assert updated.status == "stale"
    finally:
        db.close()

    headers = {"X-Voxdub-User": "test-user"}
    play = client.get(
        f"/api/projects/{project_id}/previews/{preview_id}/play",
        headers=headers,
    )
    approve = client.post(
        f"/api/projects/{project_id}/previews/{preview_id}/approve",
        headers=headers,
    )

    assert play.status_code == 409
    assert approve.status_code == 409


def _get_translation_id(session_factory, project_id):
    db = session_factory()
    try:
        return db.query(TranslationSegment).filter_by(
            project_id=project_id,
            target_language="hi",
        ).one().id
    finally:
        db.close()
