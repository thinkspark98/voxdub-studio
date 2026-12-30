import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db
from backend.app.models import (
    Project,
    TranslationSegment,
    TranscriptSegment,
    ProcessingJob,
    JobType,
    JobStatus,
)


@pytest.fixture
def translation_test_env():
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
        name="Translation Test Project",
        source_language="en",
        target_language="hi",
    )

    db.add(project)
    db.commit()
    db.refresh(project)

    project_id = project.id

    db.add_all([
        TranscriptSegment(
            project_id=project_id,
            segment_index=0,
            start_time=0.0,
            end_time=2.0,
            text="First segment",
            language="en",
        ),
        TranscriptSegment(
            project_id=project_id,
            segment_index=1,
            start_time=2.0,
            end_time=4.0,
            text="Second segment",
            language="en",
        ),
        TranscriptSegment(
            project_id=project_id,
            segment_index=2,
            start_time=4.0,
            end_time=6.0,
            text="Third segment",
            language="en",
        ),
    ])

    db.add_all([
        TranslationSegment(
            project_id=project_id,
            segment_index=1,
            start_time=2.0,
            end_time=4.0,
            source_text="Second segment",
            translated_text="दूसरा वाक्य",
            source_language="en",
            target_language="hi",
        ),
        TranslationSegment(
            project_id=project_id,
            segment_index=0,
            start_time=0.0,
            end_time=2.0,
            source_text="First segment",
            translated_text="पहला वाक्य",
            source_language="en",
            target_language="hi",
        ),
        TranslationSegment(
            project_id=project_id,
            segment_index=2,
            start_time=4.0,
            end_time=6.0,
            source_text="Third segment",
            translated_text="तीसरा वाक्य",
            source_language="en",
            target_language="hi",
        ),
    ])

    db.commit()
    db.close()

    client = TestClient(app)

    yield client, project_id, TestingSessionLocal

    client.close()
    app.dependency_overrides.clear()
    engine.dispose()


def test_get_translations(translation_test_env):
    client, project_id, session_factory = translation_test_env

    response = client.get(
        f"/api/projects/{project_id}/translations",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200

    segments = response.json()

    assert len(segments) == 3
    assert segments[0]["source_text"] == "First segment"
    assert segments[1]["source_text"] == "Second segment"
    assert segments[2]["source_text"] == "Third segment"
    assert segments[0]["translated_text"] == "पहला वाक्य"


def test_translation_pagination(translation_test_env):
    client, project_id, session_factory = translation_test_env

    response = client.get(
        f"/api/projects/{project_id}/translations?limit=1&offset=1",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["source_text"] == "Second segment"


def test_translation_owner_isolation(translation_test_env):
    client, project_id, session_factory = translation_test_env

    response = client.get(
        f"/api/projects/{project_id}/translations",
        headers={"X-Voxdub-User": "another-user"},
    )

    assert response.status_code == 404



def test_create_translation_queues_background_job(translation_test_env):
    client, project_id, session_factory = translation_test_env

    response = client.post(
        f"/api/projects/{project_id}/translate",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 202

    job_data = response.json()

    assert job_data["project_id"] == project_id
    assert job_data["job_type"] == "translate"
    assert job_data["status"] == "queued"
    assert job_data["progress"] == 0

    db = session_factory()
    try:
        job = (
            db.query(ProcessingJob)
            .filter(ProcessingJob.project_id == project_id)
            .one()
        )
        assert job.job_type == JobType.TRANSLATE
        assert job.status == JobStatus.QUEUED
        assert job.owner_id == "test-user"
    finally:
        db.close()


def test_create_translation_rejects_missing_transcript(translation_test_env):
    client, project_id, session_factory = translation_test_env

    db = session_factory()
    try:
        db.query(TranscriptSegment).filter(
            TranscriptSegment.project_id == project_id
        ).delete()
        db.commit()
    finally:
        db.close()

    response = client.post(
        f"/api/projects/{project_id}/translate",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 400
    assert "No transcript segments" in response.json()["detail"]

def test_duplicate_translation_returns_existing_job(translation_test_env):
    client, project_id, session_factory = translation_test_env

    headers = {"X-Voxdub-User": "test-user"}
    url = f"/api/projects/{project_id}/translate"

    first = client.post(url, headers=headers)
    second = client.post(url, headers=headers)

    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["id"] == second.json()["id"]

    db = session_factory()
    try:
        count = (
            db.query(ProcessingJob)
            .filter(
                ProcessingJob.project_id == project_id,
                ProcessingJob.job_type == JobType.TRANSLATE,
            )
            .count()
        )
        assert count == 1
    finally:
        db.close()


def test_running_translation_job_prevents_duplicate(translation_test_env):
    client, project_id, session_factory = translation_test_env

    db = session_factory()
    try:
        job = ProcessingJob(
            owner_id="test-user",
            project_id=project_id,
            job_type=JobType.TRANSLATE,
            status=JobStatus.RUNNING,
            attempts=1,
            max_attempts=3,
        )
        db.add(job)
        db.commit()
        existing_id = job.id
    finally:
        db.close()

    response = client.post(
        f"/api/projects/{project_id}/translate",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 202
    assert response.json()["id"] == existing_id


def test_completed_translation_allows_new_job(translation_test_env):
    client, project_id, session_factory = translation_test_env

    db = session_factory()
    try:
        job = ProcessingJob(
            owner_id="test-user",
            project_id=project_id,
            job_type=JobType.TRANSLATE,
            status=JobStatus.COMPLETED,
            attempts=1,
            max_attempts=3,
        )
        db.add(job)
        db.commit()
    finally:
        db.close()

    response = client.post(
        f"/api/projects/{project_id}/translate",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
