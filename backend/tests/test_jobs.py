import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db
from backend.app.models import Project, ProcessingJob, JobStatus, JobType


@pytest.fixture
def job_test_env():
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
        name="Job Test Project",
        source_language="en",
        target_language="hi",
    )

    db.add(project)
    db.commit()
    db.refresh(project)

    project_id = project.id
    db.close()

    client = TestClient(app)

    yield client, project_id, TestingSessionLocal

    client.close()
    app.dependency_overrides.clear()
    engine.dispose()


def test_create_job(job_test_env):
    client, project_id, _ = job_test_env

    response = client.post(
        f"/api/projects/{project_id}/jobs",
        headers={"X-Voxdub-User": "test-user"},
        json={
            "job_type": "transcribe",
            "max_attempts": 3,
        },
    )

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert response.json()["progress"] == 0
    assert response.json()["job_type"] == "transcribe"


def test_list_jobs(job_test_env):
    client, project_id, _ = job_test_env

    client.post(
        f"/api/projects/{project_id}/jobs",
        headers={"X-Voxdub-User": "test-user"},
        json={"job_type": "transcribe"},
    )

    response = client.get(
        f"/api/projects/{project_id}/jobs",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_get_job(job_test_env):
    client, project_id, _ = job_test_env

    created = client.post(
        f"/api/projects/{project_id}/jobs",
        headers={"X-Voxdub-User": "test-user"},
        json={"job_type": "translate"},
    )

    job_id = created.json()["id"]

    response = client.get(
        f"/api/projects/{project_id}/jobs/{job_id}",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert response.json()["id"] == job_id


def test_cancel_job(job_test_env):
    client, project_id, _ = job_test_env

    created = client.post(
        f"/api/projects/{project_id}/jobs",
        headers={"X-Voxdub-User": "test-user"},
        json={"job_type": "transcribe"},
    )

    job_id = created.json()["id"]

    response = client.post(
        f"/api/projects/{project_id}/jobs/{job_id}/cancel",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"


def test_retry_failed_job(job_test_env):
    client, project_id, TestingSessionLocal = job_test_env

    db = TestingSessionLocal()

    job = ProcessingJob(
        owner_id="test-user",
        project_id=project_id,
        job_type=JobType.TRANSCRIBE,
        status=JobStatus.FAILED,
        progress=0,
        attempts=1,
        max_attempts=3,
        error_message="Test failure",
    )

    db.add(job)
    db.commit()
    db.refresh(job)

    job_id = job.id
    db.close()

    response = client.post(
        f"/api/projects/{project_id}/jobs/{job_id}/retry",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert response.json()["error_message"] is None


def test_job_owner_isolation(job_test_env):
    client, project_id, _ = job_test_env

    created = client.post(
        f"/api/projects/{project_id}/jobs",
        headers={"X-Voxdub-User": "test-user"},
        json={"job_type": "transcribe"},
    )

    job_id = created.json()["id"]

    response = client.get(
        f"/api/projects/{project_id}/jobs/{job_id}",
        headers={"X-Voxdub-User": "another-user"},
    )

    assert response.status_code == 404


def test_generic_endpoint_rejects_voice_generation(job_test_env):
    client, project_id, _ = job_test_env

    response = client.post(
        f"/api/projects/{project_id}/jobs",
        headers={"X-Voxdub-User": "test-user"},
        json={"job_type": "generate_voice"},
    )

    assert response.status_code == 400
    assert "dedicated" in response.json()["detail"]
    assert "generate-voice" in response.json()["detail"]
