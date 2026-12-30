import inspect
import logging
import threading
from pathlib import Path
from typing import Callable

from sqlalchemy.orm import Session

from backend.app.database import SessionLocal
from backend.app.models import (
    JobType,
    MediaFile,
    ProcessingJob,
    Project,
)
from backend.app.services.job_queue import (
    claim_next_job,
    renew_job_lease,
    complete_job,
    fail_job,
)

logger = logging.getLogger(__name__)

JobProcessor = Callable[
    [Session, ProcessingJob, Project, MediaFile | None],
    None,
]


def _start_heartbeat(
    job_id: str,
    worker_id: str,
    lease_seconds: int,
    stop_event: threading.Event,
    lost_event: threading.Event,
    interval: float,
):
    def heartbeat():
        while not stop_event.wait(interval):
            db = SessionLocal()

            try:
                renewed = renew_job_lease(
                    db,
                    job_id,
                    worker_id,
                    lease_seconds,
                )

                if not renewed:
                    logger.error(
                        "Worker %s lost lease for job %s",
                        worker_id,
                        job_id,
                    )
                    lost_event.set()
                    return

            except Exception:
                logger.exception(
                    "Heartbeat failed for job %s",
                    job_id,
                )
                lost_event.set()
                return

            finally:
                db.close()

    thread = threading.Thread(
        target=heartbeat,
        name=f"heartbeat-{job_id}",
        daemon=True,
    )
    thread.start()
    return thread


def run_once(
    worker_id: str,
    handlers: dict[JobType, JobProcessor],
    lease_seconds: int = 300,
    heartbeat_interval: float | None = None,
) -> bool:

    if lease_seconds < 1:
        raise ValueError("Lease duration must be positive")

    interval = (
        heartbeat_interval
        if heartbeat_interval is not None
        else lease_seconds / 3
    )

    if interval <= 0 or interval >= lease_seconds:
        raise ValueError(
            "Heartbeat interval must be positive and shorter than lease"
        )

    db = SessionLocal()

    try:
        job = claim_next_job(
            db=db,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
        )

        if job is None:
            return False

        job_id = job.id

        logger.info(
            "Worker %s claimed job %s (%s)",
            worker_id,
            job_id,
            job.job_type.value,
        )

        stop_event = threading.Event()
        lost_event = threading.Event()

        heartbeat_thread = _start_heartbeat(
            job_id,
            worker_id,
            lease_seconds,
            stop_event,
            lost_event,
            interval,
        )

        try:
            project = (
                db.query(Project)
                .filter(Project.id == job.project_id)
                .first()
            )

            if project is None:
                raise RuntimeError("Job project was not found")

            processor = handlers.get(job.job_type)

            if processor is None:
                raise NotImplementedError(
                    f"No processor registered for {job.job_type.value}"
                )

            media = None

            video_job_types = {
                JobType.TRANSCRIBE,
                JobType.RENDER,
                JobType.FULL_DUBBING,
            }

            if job.job_type in video_job_types:
                media = (
                    db.query(MediaFile)
                    .filter(
                        MediaFile.project_id == project.id,
                        MediaFile.file_type == "video",
                    )
                    .order_by(MediaFile.created_at.desc())
                    .first()
                )

                if media is None:
                    raise RuntimeError("No uploaded video found")

                video_path = Path(media.storage_path).resolve()

                if not video_path.is_file():
                    raise FileNotFoundError(
                        f"Uploaded video does not exist: {video_path}"
                    )

            parameters = inspect.signature(processor).parameters

            accepts_cancel_event = (
                "cancel_event" in parameters
                or any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters.values()
                )
            )

            if accepts_cancel_event:
                processor(
                    db,
                    job,
                    project,
                    media,
                    cancel_event=lost_event,
                )
            else:
                processor(db, job, project, media)

        except Exception as exc:
            logger.exception("Job %s failed", job_id)

            stop_event.set()
            heartbeat_thread.join()

            if not lost_event.is_set():
                try:
                    failed = fail_job(
                        db,
                        job_id,
                        worker_id,
                        str(exc),
                    )

                    if not failed:
                        logger.warning(
                            "Could not mark job %s as failed",
                            job_id,
                        )

                except Exception:
                    logger.exception(
                        "Could not record failure for job %s",
                        job_id,
                    )

            return True

        else:
            stop_event.set()
            heartbeat_thread.join()

            if lost_event.is_set():
                logger.error(
                    "Job %s finished after its lease was lost. "
                    "It will not be marked completed.",
                    job_id,
                )
                return True

            completed = complete_job(
                db,
                job_id,
                worker_id,
            )

            if not completed:
                logger.warning(
                    "Could not complete job %s: lease may have expired",
                    job_id,
                )

            return True

        finally:
            stop_event.set()
            heartbeat_thread.join()

    finally:
        db.close()


def run_worker(
    worker_id: str,
    handlers: dict[JobType, JobProcessor],
    poll_interval: float = 2.0,
    lease_seconds: int = 300,
    heartbeat_interval: float | None = None,
    shutdown_event: threading.Event | None = None,
) -> None:
    if not worker_id or not worker_id.strip():
        raise ValueError("Worker ID cannot be empty")

    if poll_interval <= 0:
        raise ValueError("Poll interval must be positive")

    if shutdown_event is None:
        shutdown_event = threading.Event()

    logger.info("Worker %s started", worker_id)

    while not shutdown_event.is_set():
        try:
            processed = run_once(
                worker_id=worker_id,
                handlers=handlers,
                lease_seconds=lease_seconds,
                heartbeat_interval=heartbeat_interval,
            )

            if not processed:
                shutdown_event.wait(poll_interval)

        except Exception:
            logger.exception(
                "Worker %s encountered an unexpected error",
                worker_id,
            )
            shutdown_event.wait(poll_interval)

    logger.info("Worker %s stopped", worker_id)
