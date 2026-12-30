import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db
from backend.app.models import Project, TranscriptSegment


@pytest.fixture
def transcript_test_env():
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
        name="Transcript Test Project",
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
            segment_index=1,
            start_time=2.0,
            end_time=4.0,
            text="Second segment",
            language="en",
        ),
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
            segment_index=2,
            start_time=4.0,
            end_time=6.0,
            text="Third segment",
            language="en",
        ),
    ])

    db.commit()
    db.close()

    client = TestClient(app)

    yield client, project_id

    client.close()
    app.dependency_overrides.clear()
    engine.dispose()


def test_get_transcript(transcript_test_env):
    client, project_id = transcript_test_env

    response = client.get(
        f"/api/projects/{project_id}/transcript",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200

    segments = response.json()

    assert len(segments) == 3
    assert segments[0]["text"] == "First segment"
    assert segments[1]["text"] == "Second segment"
    assert segments[2]["text"] == "Third segment"


def test_transcript_pagination(transcript_test_env):
    client, project_id = transcript_test_env

    response = client.get(
        f"/api/projects/{project_id}/transcript?limit=1&offset=1",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["text"] == "Second segment"


def test_transcript_owner_isolation(transcript_test_env):
    client, project_id = transcript_test_env

    response = client.get(
        f"/api/projects/{project_id}/transcript",
        headers={"X-Voxdub-User": "another-user"},
    )

    assert response.status_code == 404
