from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import Project, TranscriptSegment
from backend.app.api.projects import get_owner_id
from backend.app.schemas.transcript import TranscriptSegmentResponse


router = APIRouter(
    prefix="/api/projects",
    tags=["Transcripts"],
)


@router.get(
    "/{project_id}/transcript",
    response_model=list[TranscriptSegmentResponse],
)
def get_transcript(
    project_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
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
        from fastapi import HTTPException
        raise HTTPException(
            status_code=404,
            detail="Project not found",
        )

    return (
        db.query(TranscriptSegment)
        .filter(TranscriptSegment.project_id == project_id)
        .order_by(TranscriptSegment.segment_index.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )
