from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)

USER_HEADERS = {
    "X-Voxdub-User": "test-user"
}


def test_create_project():
    response = client.post(
        "/api/projects",
        headers=USER_HEADERS,
        json={
            "name": "Hindi Dubbing Test",
            "description": "Test project",
            "source_language": "en",
            "target_language": "hi",
        },
    )

    assert response.status_code == 201
    assert response.json()["name"] == "Hindi Dubbing Test"
    assert response.json()["target_language"] == "hi"


def test_list_projects():
    response = client.get(
        "/api/projects",
        headers=USER_HEADERS,
    )

    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_project_owner_isolation():
    response = client.get(
        "/api/projects",
        headers={"X-Voxdub-User": "another-user"},
    )

    assert response.status_code == 200
    assert response.json() == []
