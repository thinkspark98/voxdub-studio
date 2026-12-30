import subprocess

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import Project


@pytest.fixture
def test_environment(tmp_path, monkeypatch):
    from backend.app.api import uploads

    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestSession = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=test_engine,
    )

    Base.metadata.create_all(bind=test_engine)

    db = TestSession()

    project = Project(
        owner_id="test-user",
        name="Upload Test Project",
        source_language="en",
        target_language="hi",
    )

    db.add(project)
    db.commit()
    db.refresh(project)

    project_id = project.id

    storage = tmp_path / "originals"
    storage.mkdir()

    monkeypatch.setattr(uploads, "STORAGE_DIR", storage)

    def override_get_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    client = TestClient(app)

    yield client, project_id, storage

    client.close()
    app.dependency_overrides.clear()
    db.close()
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


@pytest.fixture
def valid_video(tmp_path):
    video_path = tmp_path / "valid-test.mp4"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "lavfi",
            "-i", "color=c=blue:s=320x240:d=2",
            "-f", "lavfi",
            "-i", "anullsrc=r=44100:cl=stereo",
            "-t", "2",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-shortest",
            str(video_path),
        ],
        check=True,
        timeout=30,
    )

    return video_path


def test_valid_mp4_upload(test_environment, valid_video):
    client, project_id, storage = test_environment

    with valid_video.open("rb") as video:
        response = client.post(
            f"/api/projects/{project_id}/uploads",
            headers={"X-Voxdub-User": "test-user"},
            files={
                "file": (
                    "valid-test.mp4",
                    video,
                    "video/mp4",
                )
            },
        )

    assert response.status_code == 201
    assert response.json()["filename"] == "valid-test.mp4"
    assert len(list(storage.iterdir())) == 1


def test_fake_mp4_is_rejected(test_environment):
    client, project_id, storage = test_environment

    response = client.post(
        f"/api/projects/{project_id}/uploads",
        headers={"X-Voxdub-User": "test-user"},
        files={
            "file": (
                "fake.mp4",
                b"This is not a real video",
                "video/mp4",
            )
        },
    )

    assert response.status_code == 400
    assert "valid video" in response.json()["detail"]
    assert list(storage.iterdir()) == []


def test_unsupported_extension(test_environment):
    client, project_id, storage = test_environment

    response = client.post(
        f"/api/projects/{project_id}/uploads",
        headers={"X-Voxdub-User": "test-user"},
        files={
            "file": (
                "document.txt",
                b"test content",
                "video/mp4",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported video format"
    assert list(storage.iterdir()) == []


def test_invalid_mime_type(test_environment):
    client, project_id, storage = test_environment

    response = client.post(
        f"/api/projects/{project_id}/uploads",
        headers={"X-Voxdub-User": "test-user"},
        files={
            "file": (
                "video.mp4",
                b"test content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid video MIME type"
    assert list(storage.iterdir()) == []


def test_other_user_cannot_upload(test_environment, valid_video):
    client, project_id, storage = test_environment

    with valid_video.open("rb") as video:
        response = client.post(
            f"/api/projects/{project_id}/uploads",
            headers={"X-Voxdub-User": "another-user"},
            files={
                "file": (
                    "valid-test.mp4",
                    video,
                    "video/mp4",
                )
            },
        )

    assert response.status_code == 404
    assert response.json()["detail"] == "Project not found"
    assert list(storage.iterdir()) == []



def test_list_uploaded_media(test_environment, valid_video):
    client, project_id, storage = test_environment

    with valid_video.open("rb") as video:
        upload = client.post(
            f"/api/projects/{project_id}/uploads",
            headers={"X-Voxdub-User": "test-user"},
            files={
                "file": ("video.mp4", video, "video/mp4")
            },
        )

    assert upload.status_code == 201

    response = client.get(
        f"/api/projects/{project_id}/uploads",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["filename"] == "video.mp4"


def test_get_uploaded_media(test_environment, valid_video):
    client, project_id, storage = test_environment

    with valid_video.open("rb") as video:
        upload = client.post(
            f"/api/projects/{project_id}/uploads",
            headers={"X-Voxdub-User": "test-user"},
            files={
                "file": ("video.mp4", video, "video/mp4")
            },
        )

    media_id = upload.json()["media_id"]

    response = client.get(
        f"/api/projects/{project_id}/uploads/{media_id}",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert response.json()["id"] == media_id
    assert response.json()["filename"] == "video.mp4"


def test_delete_uploaded_media(test_environment, valid_video):
    client, project_id, storage = test_environment

    with valid_video.open("rb") as video:
        upload = client.post(
            f"/api/projects/{project_id}/uploads",
            headers={"X-Voxdub-User": "test-user"},
            files={
                "file": ("video.mp4", video, "video/mp4")
            },
        )

    media_id = upload.json()["media_id"]

    response = client.delete(
        f"/api/projects/{project_id}/uploads/{media_id}",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert response.json()["media_id"] == media_id
    assert list(storage.iterdir()) == []

    check = client.get(
        f"/api/projects/{project_id}/uploads/{media_id}",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert check.status_code == 404


def test_stream_uploaded_video(test_environment, valid_video):
    client, project_id, storage = test_environment

    with valid_video.open("rb") as video:
        upload = client.post(
            f"/api/projects/{project_id}/uploads",
            headers={"X-Voxdub-User": "test-user"},
            files={"file": ("video.mp4", video, "video/mp4")},
        )

    assert upload.status_code == 201
    media_id = upload.json()["media_id"]

    response = client.get(
        f"/api/projects/{project_id}/uploads/{media_id}/stream",
        headers={"X-Voxdub-User": "test-user"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("video/mp4")
    assert response.headers["accept-ranges"] == "bytes"
    assert len(response.content) > 0


def test_stream_video_supports_range_requests(
    test_environment,
    valid_video,
):
    client, project_id, storage = test_environment

    with valid_video.open("rb") as video:
        upload = client.post(
            f"/api/projects/{project_id}/uploads",
            headers={"X-Voxdub-User": "test-user"},
            files={"file": ("video.mp4", video, "video/mp4")},
        )

    media_id = upload.json()["media_id"]

    response = client.get(
        f"/api/projects/{project_id}/uploads/{media_id}/stream",
        headers={
            "X-Voxdub-User": "test-user",
            "Range": "bytes=0-99",
        },
    )

    assert response.status_code == 206
    assert response.headers["content-range"].startswith("bytes 0-99/")
    assert len(response.content) == 100


def test_other_user_cannot_stream_video(
    test_environment,
    valid_video,
):
    client, project_id, storage = test_environment

    with valid_video.open("rb") as video:
        upload = client.post(
            f"/api/projects/{project_id}/uploads",
            headers={"X-Voxdub-User": "test-user"},
            files={"file": ("video.mp4", video, "video/mp4")},
        )

    media_id = upload.json()["media_id"]

    response = client.get(
        f"/api/projects/{project_id}/uploads/{media_id}/stream",
        headers={"X-Voxdub-User": "another-user"},
    )

    assert response.status_code == 404
