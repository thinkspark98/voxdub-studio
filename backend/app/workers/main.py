import logging
import os
import signal
import threading

from backend.app.database import SessionLocal
from backend.app.services.job_queue import update_job_progress
from backend.app.models import JobType
from backend.app.providers.asr.whisper import WhisperCppProvider
from backend.app.providers.diarization.pyannote import PyannoteDiarizationProvider
from backend.app.services.transcription import transcribe_project
from backend.app.providers.translation.argos import ArgosTranslationProvider
from backend.app.services.translation import translate_project
from backend.app.services.voice_generation import generate_voice_project
from backend.app.services.rendering import render_project
from backend.app.workers.runner import run_worker


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

WORKER_ID = os.getenv(
    "VOXDUB_WORKER_ID",
    "voxdub-worker-1",
)
POLL_INTERVAL = float(
    os.getenv("VOXDUB_POLL_INTERVAL", "2")
)
LEASE_SECONDS = int(
    os.getenv("VOXDUB_LEASE_SECONDS", "300")
)

shutdown_event = threading.Event()


def handle_shutdown(signum, frame):
    logger.info("Shutdown signal received")
    shutdown_event.set()


def transcribe_job(db, job, project, media, *, cancel_event=None):
    logger.info(
        "Starting transcription for project %s",
        project.id,
    )

    provider = WhisperCppProvider()

    diarization_provider = None
    try:
        diarization_provider = PyannoteDiarizationProvider()
    except Exception:
        logger.exception(
            "Pyannote diarization unavailable; continuing with Whisper only: "
            "project=%s",
            project.id,
        )

    def report_progress(progress):
        if job.job_type == JobType.FULL_DUBBING:
            progress = min(24, int(progress * 0.25))

        progress_db = SessionLocal()
        try:
            updated = update_job_progress(
                progress_db,
                job.id,
                job.locked_by,
                progress,
            )
        finally:
            progress_db.close()

        if not updated:
            if cancel_event is not None:
                cancel_event.set()

            raise RuntimeError(
                "Transcription stopped: worker lease lost"
            )

        logger.info(
            "Transcription progress: project=%s progress=%s%%",
            project.id,
            progress,
        )

    result = transcribe_project(
        db=db,
        project_id=project.id,
        video_path=media.storage_path,
        provider=provider,
        cancel_event=cancel_event,
        diarization_provider=diarization_provider,
        progress_callback=report_progress,
    )

    logger.info(
        "Transcription completed: project=%s language=%s segments=%s",
        project.id,
        result["language"],
        result["segment_count"],
    )




def translate_job(db, job, project, media, *, cancel_event=None):
    logger.info(
        "Starting Hindi translation for project %s",
        project.id,
    )

    provider = ArgosTranslationProvider()

    def report_progress(completed, total):
        progress = min(99, int(completed * 100 / total))

        if job.job_type == JobType.FULL_DUBBING:
            progress = 25 + min(24, int(progress * 0.24))

        progress_db = SessionLocal()
        try:
            updated = update_job_progress(
                progress_db,
                job.id,
                job.locked_by,
                progress,
            )
        finally:
            progress_db.close()

        if not updated:
            if cancel_event is not None:
                cancel_event.set()

            raise RuntimeError(
                "Translation stopped: worker lease lost"
            )

        logger.info(
            "Translation progress: project=%s progress=%s%%",
            project.id,
            progress,
        )

    result = translate_project(
        db=db,
        project_id=project.id,
        provider=provider,
        target_language="hi",
        cancel_event=cancel_event,
        progress_callback=report_progress,
        segment_id=job.target_segment_id,
    )

    logger.info(
        "Translation completed: project=%s segments=%s",
        project.id,
        result["segment_count"],
    )


def generate_voice_job(db, job, project, media, *, cancel_event=None):
    logger.info(
        "Starting Hindi voice generation for project %s",
        project.id,
    )

    def report_progress(completed, total):
        progress = 50 + min(24, int(completed * 24 / total))

        progress_db = SessionLocal()
        try:
            updated = update_job_progress(
                progress_db,
                job.id,
                job.locked_by,
                progress,
            )
        finally:
            progress_db.close()

        if not updated:
            if cancel_event is not None:
                cancel_event.set()
            raise RuntimeError(
                "Voice generation stopped: worker lease lost"
            )

        logger.info(
            "Voice generation progress: project=%s progress=%s%%",
            project.id,
            progress,
        )

    result = generate_voice_project(
        db=db,
        project_id=project.id,
        target_language="hi",
        cancel_event=cancel_event,
        progress_callback=report_progress,
    )

    logger.info(
        "Voice generation completed: project=%s segments=%s",
        project.id,
        result["segment_count"],
    )



def render_job(db, job, project, media, *, cancel_event=None):
    logger.info(
        "Starting dubbed-video preview rendering for project %s",
        project.id,
    )

    if media is None:
        raise RuntimeError("Rendering requires an uploaded video")

    def report_progress(progress):
        progress_db = SessionLocal()
        try:
            updated = update_job_progress(
                progress_db,
                job.id,
                job.locked_by,
                progress,
            )
        finally:
            progress_db.close()

        if not updated:
            if cancel_event is not None:
                cancel_event.set()
            raise RuntimeError(
                "Preview rendering stopped: worker lease lost"
            )

        logger.info(
            "Preview rendering progress: project=%s progress=%s%%",
            project.id,
            progress,
        )

    result = render_project(
        db=db,
        project=project,
        media=media,
        cancel_event=cancel_event,
        preview_only=True,
        progress_callback=report_progress,
    )

    logger.info(
        "Preview rendering completed: project=%s preview=%s size=%s",
        project.id,
        result["preview_id"],
        result["file_size"],
    )


def full_dubbing_job(db, job, project, media, *, cancel_event=None):
    if media is None:
        raise RuntimeError("Full dubbing requires an uploaded video")

    logger.info("Starting complete Hindi dubbing: project=%s", project.id)

    stages = (
        ("transcription", transcribe_job),
        ("Hindi translation", translate_job),
        ("Hindi voice generation", generate_voice_job),
        ("dubbed-video preview", render_job),
    )

    for stage_name, handler in stages:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError(
                f"Full dubbing cancelled before {stage_name}"
            )

        logger.info(
            "Full dubbing stage started: project=%s stage=%s",
            project.id,
            stage_name,
        )

        handler(
            db,
            job,
            project,
            media,
            cancel_event=cancel_event,
        )

        logger.info(
            "Full dubbing stage completed: project=%s stage=%s",
            project.id,
            stage_name,
        )

    logger.info(
        "Full Hindi dubbing preview is ready for project %s",
        project.id,
    )


def main():
    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    handlers = {
        JobType.TRANSCRIBE: transcribe_job,
        JobType.TRANSLATE: translate_job,
        JobType.GENERATE_VOICE: generate_voice_job,
        JobType.RENDER: render_job,
        JobType.FULL_DUBBING: full_dubbing_job,
    }

    logger.info("Starting VOXDUB worker: %s", WORKER_ID)

    run_worker(
        worker_id=WORKER_ID,
        handlers=handlers,
        poll_interval=POLL_INTERVAL,
        lease_seconds=LEASE_SECONDS,
        shutdown_event=shutdown_event,
    )


if __name__ == "__main__":
    main()
