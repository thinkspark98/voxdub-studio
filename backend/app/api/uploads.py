import json
import subprocess

import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    Header,
    HTTPException,
    UploadFile,
)
from sqlalchemy.orm import Session
from starlette.responses import FileResponse

from backend.app.database import get_db
from backend.app.models import Project, MediaFile

router = APIRouter(prefix="/api/projects", tags=["Uploads"])

STORAGE_DIR = Path(__file__).resolve().parents[3] / "storage" / "originals"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 500 * 1024 * 1024

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv"}
ALLOWED_MIME_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/x-matroska",
}

def validate_video_file(file_path: Path):
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration:stream=codec_type",
                "-of", "json",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )

        metadata = json.loads(result.stdout)

        streams = metadata.get("streams", [])
        has_video = any(
            stream.get("codec_type") == "video"
            for stream in streams
        )

        duration = float(
            metadata.get("format", {}).get("duration", 0)
        )

        if not has_video or duration <= 0:
            return False

        return True

    except (
        subprocess.SubprocessError,
        ValueError,
        json.JSONDecodeError,
        OSError,
    ):
        return False


def get_owner_id(
    x_voxdub_user: str = Header(..., alias="X-Voxdub-User"),
):
    if not x_voxdub_user.strip():
        raise HTTPException(status_code=400, detail="User ID cannot be empty")
    return x_voxdub_user.strip()


@router.post("/{project_id}/uploads", status_code=201)
def upload_video(
    project_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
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

    original_name = Path(file.filename or "video").name
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=400, detail="Invalid video MIME type")

    stored_name = f"{uuid.uuid4()}{extension}"
    destination = STORAGE_DIR / stored_name

    total_size = 0

    try:
        with destination.open("wb") as output:
            while True:
                chunk = file.file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds 500 MB limit",
                    )

                output.write(chunk)

        if total_size == 0:
            raise HTTPException(status_code=400, detail="Empty video file")


        if not validate_video_file(destination):
            raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid video",
        )



        media = MediaFile(
            project_id=project.id,
            file_type="video",
            original_filename=original_name,
            storage_path=str(destination),
            mime_type=file.content_type,
            size_bytes=total_size,
        )

        db.add(media)
        db.commit()
        db.refresh(media)

        return {
            "message": "Video uploaded successfully",
            "media_id": media.id,
            "project_id": project.id,
            "filename": original_name,
            "size_bytes": total_size,
        }

    except Exception:
        destination.unlink(missing_ok=True)
        db.rollback()
        raise

    finally:
        file.file.close()


@router.get("/{project_id}/uploads")
def list_uploads(
    project_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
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

    media_files = (
        db.query(MediaFile)
        .filter(MediaFile.project_id == project_id)
        .order_by(MediaFile.created_at.desc())
        .all()
    )

    return [
        {
            "id": media.id,
            "project_id": media.project_id,
            "filename": media.original_filename,
            "file_type": media.file_type,
            "mime_type": media.mime_type,
            "size_bytes": media.size_bytes,
            "created_at": media.created_at,
        }
        for media in media_files
    ]


@router.get("/{project_id}/uploads/{media_id}")
def get_upload(
    project_id: str,
    media_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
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

    media = (
        db.query(MediaFile)
        .filter(
            MediaFile.id == media_id,
            MediaFile.project_id == project_id,
        )
        .first()
    )

    if media is None:
        raise HTTPException(status_code=404, detail="Media not found")

    return {
        "id": media.id,
        "project_id": media.project_id,
        "filename": media.original_filename,
        "storage_path": media.storage_path,
        "file_type": media.file_type,
        "mime_type": media.mime_type,
        "size_bytes": media.size_bytes,
        "created_at": media.created_at,
    }


@router.delete("/{project_id}/uploads/{media_id}")
def delete_upload(
    project_id: str,
    media_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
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

    media = (
        db.query(MediaFile)
        .filter(
            MediaFile.id == media_id,
            MediaFile.project_id == project_id,
        )
        .first()
    )

    if media is None:
        raise HTTPException(status_code=404, detail="Media not found")

    media_path = Path(media.storage_path).resolve()

    try:
        media_path.relative_to(STORAGE_DIR.resolve())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid media storage path",
        )

    db.delete(media)
    db.commit()

    media_path.unlink(missing_ok=True)

    return {
        "message": "Media deleted successfully",
        "media_id": media_id,
    }

@router.get("/{project_id}/uploads/{media_id}/stream")
def stream_upload(
    project_id: str,
    media_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    project = (
        db.query(Project)
        .filter(
            Project.id == project_id,
            Project.owner_id == owner_id,
        )
        .first()
    )

    if project is None:
        raise HTTPException(
            status_code=404,
            detail="Project not found",
        )

    media = (
        db.query(MediaFile)
        .filter(
            MediaFile.id == media_id,
            MediaFile.project_id == project_id,
        )
        .first()
    )

    if media is None:
        raise HTTPException(
            status_code=404,
            detail="Media not found",
        )

    media_path = Path(media.storage_path).resolve()

    try:
        media_path.relative_to(STORAGE_DIR.resolve())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid media storage path",
        )

    if not media_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Video file not found",
        )

    if media.file_type != "video":
        raise HTTPException(
            status_code=400,
            detail="Media is not a video",
        )

    return FileResponse(
        path=media_path,
        media_type=media.mime_type or "application/octet-stream",
        filename=media.original_filename,
        content_disposition_type="inline",
    )
