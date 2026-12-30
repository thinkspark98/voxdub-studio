from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import Project, ProcessingJob, JobStatus, JobType
from backend.app.api.projects import get_owner_id
from backend.app.schemas import JobCreate, JobResponse

router = APIRouter(
    prefix="/api/projects",
    tags=["Jobs"],
)


def get_owned_project(
    project_id: str,
    owner_id: str,
    db: Session,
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

    return project


def get_project_job(
    project_id: str,
    job_id: str,
    owner_id: str,
    db: Session,
):
    job = (
        db.query(ProcessingJob)
        .filter(
            ProcessingJob.id == job_id,
            ProcessingJob.project_id == project_id,
            ProcessingJob.owner_id == owner_id,
        )
        .first()
    )

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Job not found",
        )

    return job


@router.post(
    "/{project_id}/jobs",
    response_model=JobResponse,
    status_code=202,
)
def create_job(
    project_id: str,
    data: JobCreate,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    if data.job_type == JobType.GENERATE_VOICE:
        raise HTTPException(
            status_code=400,
            detail=(
                "Voice generation must use the dedicated "
                "'/generate-voice' endpoint."
            ),
        )

    job = ProcessingJob(
        owner_id=owner_id,
        project_id=project_id,
        job_type=data.job_type,
        status=JobStatus.QUEUED,
        progress=0,
        attempts=0,
        max_attempts=data.max_attempts,
    )

    db.add(job)
    db.commit()
    db.refresh(job)

    return job


@router.get(
    "/{project_id}/jobs",
    response_model=list[JobResponse],
)
def list_jobs(
    project_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    return (
        db.query(ProcessingJob)
        .filter(
            ProcessingJob.project_id == project_id,
            ProcessingJob.owner_id == owner_id,
        )
        .order_by(ProcessingJob.created_at.desc())
        .all()
    )


@router.get(
    "/{project_id}/jobs/{job_id}",
    response_model=JobResponse,
)
def get_job(
    project_id: str,
    job_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    return get_project_job(
        project_id,
        job_id,
        owner_id,
        db,
    )


@router.post(
    "/{project_id}/jobs/{job_id}/retry",
    response_model=JobResponse,
)
def retry_job(
    project_id: str,
    job_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    job = get_project_job(
        project_id,
        job_id,
        owner_id,
        db,
    )

    if job.status != JobStatus.FAILED:
        raise HTTPException(
            status_code=409,
            detail="Only failed jobs can be retried",
        )

    if job.attempts >= job.max_attempts:
        raise HTTPException(
            status_code=409,
            detail="Maximum retry attempts reached",
        )

    job.status = JobStatus.QUEUED
    job.progress = 0
    job.error_message = None
    job.locked_by = None
    job.locked_until = None

    db.commit()
    db.refresh(job)

    return job


@router.post(
    "/{project_id}/jobs/{job_id}/cancel",
    response_model=JobResponse,
)
def cancel_job(
    project_id: str,
    job_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    job = get_project_job(
        project_id,
        job_id,
        owner_id,
        db,
    )

    if job.status != JobStatus.QUEUED:
        raise HTTPException(
            status_code=409,
            detail="Only queued jobs can be cancelled",
        )

    job.status = JobStatus.CANCELLED

    db.commit()
    db.refresh(job)

    return job
