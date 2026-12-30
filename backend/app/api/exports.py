from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy.orm import Session
from starlette.responses import FileResponse

from backend.app.database import get_db
from backend.app.models import Export, Project

router = APIRouter(prefix="/api/projects", tags=["Exports"])


def get_owner_id(
    x_voxdub_user: str = Header(..., alias="X-Voxdub-User"),
):
    if not x_voxdub_user.strip():
        raise HTTPException(status_code=400, detail="User ID cannot be empty")
    return x_voxdub_user.strip()


def get_owned_project(db, project_id, owner_id):
    project = (
        db.query(Project)
        .filter(
            Project.id == project_id,
            Project.owner_id == owner_id,
        )
        .first()
    )

    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")

    return project


@router.get("/{project_id}/exports")
def list_exports(
    project_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(db, project_id, owner_id)

    exports = (
        db.query(Export)
        .filter(Export.project_id == project_id)
        .order_by(Export.created_at.desc())
        .all()
    )

    return [
        {
            "id": item.id,
            "project_id": item.project_id,
            "file_type": item.file_type,
            "file_size": item.file_size,
            "status": item.status,
            "created_at": item.created_at,
            "download_url": f"/api/projects/{project_id}/exports/{item.id}/download",
        }
        for item in exports
    ]


@router.get("/{project_id}/exports/{export_id}/download")
def download_export(
    project_id: str,
    export_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(db, project_id, owner_id)

    export = (
        db.query(Export)
        .filter(
            Export.id == export_id,
            Export.project_id == project_id,
            Export.status == "completed",
        )
        .first()
    )

    if export is None:
        raise HTTPException(status_code=404, detail="Completed export not found")

    file_path = Path(export.storage_path).resolve()

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Export file not found")

    return FileResponse(
        path=str(file_path),
        media_type="video/mp4",
        filename=f"voxdub-{export.id}.mp4",
    )
