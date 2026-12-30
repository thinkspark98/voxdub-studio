
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, update
from sqlalchemy.orm import Session

from backend.app.models import ProcessingJob, JobStatus


def claim_next_job(
    db: Session,
    worker_id: str,
    lease_seconds: int = 300,
):
    if not worker_id or not worker_id.strip():
        raise ValueError("Worker ID cannot be empty")

    if lease_seconds < 1:
        raise ValueError("Lease duration must be positive")

    worker_id = worker_id.strip()
    now = datetime.now(timezone.utc)
    lease_until = now + timedelta(seconds=lease_seconds)

    eligible = or_(
        ProcessingJob.status == JobStatus.QUEUED,
        and_(
            ProcessingJob.status == JobStatus.RUNNING,
            ProcessingJob.locked_until.is_not(None),
            ProcessingJob.locked_until <= now,
        ),
    )

    try:
        # Acquire SQLite write reservation before selecting a job.
        db.connection().exec_driver_sql("BEGIN IMMEDIATE")

        candidate_id = (
            db.query(ProcessingJob.id)
            .filter(
                eligible,
                ProcessingJob.attempts < ProcessingJob.max_attempts,
            )
            .order_by(ProcessingJob.created_at.asc())
            .limit(1)
            .scalar()
        )

        if candidate_id is None:
            db.rollback()
            return None

        result = db.execute(
            update(ProcessingJob)
            .where(
                ProcessingJob.id == candidate_id,
                eligible,
                ProcessingJob.attempts < ProcessingJob.max_attempts,
            )
            .values(
                status=JobStatus.RUNNING,
                locked_by=worker_id,
                locked_until=lease_until,
                attempts=ProcessingJob.attempts + 1,
            )
            .execution_options(synchronize_session=False)
        )

        if result.rowcount != 1:
            db.rollback()
            return None

        db.commit()

        return (
            db.query(ProcessingJob)
            .filter(
                ProcessingJob.id == candidate_id,
                ProcessingJob.locked_by == worker_id,
                ProcessingJob.status == JobStatus.RUNNING,
            )
            .first()
        )

    except Exception:
        db.rollback()
        raise


def renew_job_lease(
    db: Session,
    job_id: str,
    worker_id: str,
    lease_seconds: int = 300,
):
    if not worker_id or not worker_id.strip():
        raise ValueError("Worker ID cannot be empty")

    if lease_seconds < 1:
        raise ValueError("Lease duration must be positive")

    now = datetime.now(timezone.utc)

    try:
        result = db.execute(
            update(ProcessingJob)
            .where(
                ProcessingJob.id == job_id,
                ProcessingJob.status == JobStatus.RUNNING,
                ProcessingJob.locked_by == worker_id.strip(),
                ProcessingJob.locked_until > now,
            )
            .values(
                locked_until=now + timedelta(seconds=lease_seconds),
            )
            .execution_options(synchronize_session=False)
        )

        db.commit()
        return result.rowcount == 1

    except Exception:
        db.rollback()
        raise


def complete_job(
    db: Session,
    job_id: str,
    worker_id: str,
):
    now = datetime.now(timezone.utc)

    try:
        result = db.execute(
            update(ProcessingJob)
            .where(
                ProcessingJob.id == job_id,
                ProcessingJob.status == JobStatus.RUNNING,
                ProcessingJob.locked_by == worker_id,
                ProcessingJob.locked_until > now,
            )
            .values(
                status=JobStatus.COMPLETED,
                progress=100,
                error_message=None,
                locked_by=None,
                locked_until=None,
            )
            .execution_options(synchronize_session=False)
        )

        db.commit()
        return result.rowcount == 1

    except Exception:
        db.rollback()
        raise


def fail_job(
    db: Session,
    job_id: str,
    worker_id: str,
    error_message: str,
):
    now = datetime.now(timezone.utc)

    try:
        result = db.execute(
            update(ProcessingJob)
            .where(
                ProcessingJob.id == job_id,
                ProcessingJob.status == JobStatus.RUNNING,
                ProcessingJob.locked_by == worker_id,
                ProcessingJob.locked_until > now,
            )
            .values(
                status=JobStatus.FAILED,
                error_message=error_message[:5000],
                locked_by=None,
                locked_until=None,
            )
            .execution_options(synchronize_session=False)
        )

        db.commit()
        return result.rowcount == 1

    except Exception:
        db.rollback()
        raise

def update_job_progress(
    db: Session,
    job_id: str,
    worker_id: str,
    progress: int,
):
    if not worker_id or not worker_id.strip():
        raise ValueError("Worker ID cannot be empty")

    if (
        isinstance(progress, bool)
        or not isinstance(progress, int)
        or not 0 <= progress <= 99
    ):
        raise ValueError("Progress must be an integer between 0 and 99")

    now = datetime.now(timezone.utc)

    try:
        result = db.execute(
            update(ProcessingJob)
            .where(
                ProcessingJob.id == job_id,
                ProcessingJob.status == JobStatus.RUNNING,
                ProcessingJob.locked_by == worker_id.strip(),
                ProcessingJob.locked_until > now,
                ProcessingJob.progress <= progress,
            )
            .values(progress=progress)
            .execution_options(synchronize_session=False)
        )

        db.commit()
        return result.rowcount == 1

    except Exception:
        db.rollback()
        raise
