from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import (
    Project,
    ProcessingJob,
    JobStatus,
    JobType,
    TranscriptSegment,
    TranslationSegment,
)
from backend.app.api.projects import get_owner_id
from backend.app.schemas.translation import TranslationSegmentResponse
from backend.app.schemas.job import JobResponse


router = APIRouter(
    prefix="/api/projects",
    tags=["Translations"],
)


def get_owned_project(project_id: str, owner_id: str, db: Session):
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

    return project

@router.post(
    "/{project_id}/translate",
    response_model=JobResponse,
    status_code=202,
)
def create_translation(
    project_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    try:
        # Prevent simultaneous requests from creating duplicate jobs.
        db.connection().exec_driver_sql("BEGIN IMMEDIATE")

        get_owned_project(project_id, owner_id, db)

        existing_job = (
            db.query(ProcessingJob)
            .filter(
                ProcessingJob.project_id == project_id,
                ProcessingJob.owner_id == owner_id,
                ProcessingJob.job_type == JobType.TRANSLATE,
                ProcessingJob.status.in_([
                    JobStatus.QUEUED,
                    JobStatus.RUNNING,
                ]),
            )
            .order_by(ProcessingJob.created_at.asc())
            .first()
        )

        if existing_job is not None:
            db.commit()
            db.refresh(existing_job)
            return existing_job

        transcript_exists = (
            db.query(TranscriptSegment.id)
            .filter(
                TranscriptSegment.project_id == project_id
            )
            .first()
        )

        if transcript_exists is None:
            raise HTTPException(
                status_code=400,
                detail="No transcript segments found. Transcribe the video first.",
            )

        job = ProcessingJob(
            owner_id=owner_id,
            project_id=project_id,
            job_type=JobType.TRANSLATE,
            status=JobStatus.QUEUED,
            progress=0,
            attempts=0,
            max_attempts=3,
        )

        db.add(job)
        db.commit()
        db.refresh(job)

        return job

    except Exception:
        db.rollback()
        raise


@router.get(
    "/{project_id}/translations",
    response_model=list[TranslationSegmentResponse],
)
def get_translations(
    project_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    return (
        db.query(TranslationSegment)
        .filter(
            TranslationSegment.project_id == project_id,
            TranslationSegment.target_language == "hi",
        )
        .order_by(TranslationSegment.segment_index.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )


from backend.app.schemas.translation import TranslationSegmentUpdate


@router.patch(
    "/{project_id}/translations/{segment_id}",
    response_model=TranslationSegmentResponse,
)
def update_translation_segment(
    project_id: str,
    segment_id: str,
    data: TranslationSegmentUpdate,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    segment = (
        db.query(TranslationSegment)
        .filter(
            TranslationSegment.id == segment_id,
            TranslationSegment.project_id == project_id,
            TranslationSegment.target_language == "hi",
        )
        .first()
    )

    if segment is None:
        raise HTTPException(
            status_code=404,
            detail="Hindi translation segment not found",
        )

    segment.translated_text = data.translated_text.strip()
    segment.start_time = data.start_time
    segment.end_time = data.end_time

    db.commit()
    db.refresh(segment)

    return segment
