import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy.orm import Session
from starlette.responses import FileResponse

from backend.app.core.config import PROJECT_ROOT
from backend.app.database import get_db
from backend.app.models import Export, Preview, Project

router = APIRouter(prefix="/api/projects", tags=["Previews"])

PREVIEW_DIR = (PROJECT_ROOT / "storage" / "previews").resolve()
EXPORT_DIR = (PROJECT_ROOT / "storage" / "exports").resolve()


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


def get_preview(db, project_id, preview_id):
    preview = (
        db.query(Preview)
        .filter(
            Preview.id == preview_id,
            Preview.project_id == project_id,
        )
        .first()
    )
    if preview is None:
        raise HTTPException(status_code=404, detail="Preview not found")
    if preview.status not in ("ready", "approved"):
        raise HTTPException(status_code=409, detail="Preview is not ready")
    return preview


def get_preview_file(preview):
    path = Path(preview.storage_path).resolve()
    if not path.is_relative_to(PREVIEW_DIR) or not path.is_file():
        raise HTTPException(status_code=404, detail="Preview video not found")
    return path


@router.get("/{project_id}/previews")
def list_previews(
    project_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(db, project_id, owner_id)
    previews = (
        db.query(Preview)
        .filter(Preview.project_id == project_id)
        .order_by(Preview.created_at.desc())
        .all()
    )
    return [
        {
            "id": item.id,
            "project_id": item.project_id,
            "file_size": item.file_size,
            "duration": item.duration,
            "voice_segment_count": item.voice_segment_count,
            "status": item.status,
            "created_at": item.created_at,
            "playback_url": (
                f"/api/projects/{project_id}/previews/{item.id}/play"
            ),
            "approval_url": (
                f"/api/projects/{project_id}/previews/{item.id}/approve"
            ),
        }
        for item in previews
    ]


@router.get("/{project_id}/previews/{preview_id}/play")
def play_preview(
    project_id: str,
    preview_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(db, project_id, owner_id)
    preview = get_preview(db, project_id, preview_id)
    path = get_preview_file(preview)
    return FileResponse(
        path=str(path),
        media_type="video/mp4",
        filename=f"voxdub-preview-{preview.id}.mp4",
    )


@router.post("/{project_id}/previews/{preview_id}/approve")
def approve_preview(
    project_id: str,
    preview_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(db, project_id, owner_id)
    preview = get_preview(db, project_id, preview_id)
    source_path = get_preview_file(preview)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    export_id = str(uuid.uuid4())
    output_path = EXPORT_DIR / f"{project_id}-{export_id}.mp4"

    try:
        shutil.copy2(source_path, output_path)

        export = Export(
            id=export_id,
            project_id=project_id,
            file_type="mp4",
            storage_path=str(output_path),
            file_size=output_path.stat().st_size,
            status="completed",
        )
        db.add(export)
        preview.status = "approved"
        db.commit()
        db.refresh(export)

        return {
            "export_id": export.id,
            "project_id": project_id,
            "file_size": export.file_size,
            "status": export.status,
            "download_url": (
                f"/api/projects/{project_id}/exports/{export.id}/download"
            ),
        }
    except Exception:
        db.rollback()
        output_path.unlink(missing_ok=True)
        raise
