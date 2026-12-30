from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database import Base
from backend.app.models import (
    Project,
    ProcessingJob,
    TranscriptSegment,
    TranslationSegment,
    JobType,
    JobStatus,
)
from backend.app.providers.translation.base import TranslationResult
from backend.app.services.job_queue import update_job_progress
from backend.app.services.translation import translate_project


class MockTranslationProvider:
    def translate(self, text, source_language, target_language="hi"):
        return TranslationResult(
            translated_text=f"हिंदी: {text}",
            source_language=source_language,
            target_language="hi-IN",
        )


def test_translation_and_progress_updates_use_independent_sessions(tmp_path):
    database_file = tmp_path / "translation_progress_concurrency.db"

    engine = create_engine(
        f"sqlite:///{database_file}",
        connect_args={
            "check_same_thread": False,
            "timeout": 15,
        },
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)

    setup_db = TestingSessionLocal()

    try:
        project = Project(
            owner_id="test-user",
            name="Progress Concurrency Test",
            source_language="en",
            target_language="hi",
        )
        setup_db.add(project)
        setup_db.commit()
        setup_db.refresh(project)

        setup_db.add_all([
            TranscriptSegment(
                project_id=project.id,
                segment_index=0,
                start_time=0.0,
                end_time=2.0,
                text="Hello",
                language="en",
            ),
            TranscriptSegment(
                project_id=project.id,
                segment_index=1,
                start_time=2.0,
                end_time=4.0,
                text="How are you?",
                language="en",
            ),
        ])

        job = ProcessingJob(
            owner_id="test-user",
            project_id=project.id,
            job_type=JobType.TRANSLATE,
            status=JobStatus.RUNNING,
            progress=0,
            attempts=1,
            max_attempts=3,
            locked_by="worker-A",
            locked_until=datetime.now(timezone.utc) + timedelta(minutes=5),
        )

        setup_db.add(job)
        setup_db.commit()
        setup_db.refresh(job)

        project_id = project.id
        job_id = job.id

    finally:
        setup_db.close()

    translation_db = TestingSessionLocal()
    progress_db = TestingSessionLocal()

    try:
        # Session B commits progress while Session A is translating.
        def report_progress(completed, total):
            progress = min(99, int(completed * 100 / total))

            assert update_job_progress(
                progress_db,
                job_id,
                "worker-A",
                progress,
            ) is True

        # Session A performs the actual translation.
        result = translate_project(
            translation_db,
            project_id,
            MockTranslationProvider(),
            progress_callback=report_progress,
        )

        assert result["segment_count"] == 2

        saved_translations = (
            translation_db.query(TranslationSegment)
            .filter_by(
                project_id=project_id,
                target_language="hi",
            )
            .order_by(TranslationSegment.segment_index.asc())
            .all()
        )

        assert len(saved_translations) == 2
        assert saved_translations[0].translated_text == "हिंदी: Hello"
        assert saved_translations[1].translated_text == "हिंदी: How are you?"

    finally:
        translation_db.close()
        progress_db.close()

    verification_db = TestingSessionLocal()

    try:
        saved_job = verification_db.get(ProcessingJob, job_id)

        assert saved_job is not None
        assert saved_job.progress == 99
        assert saved_job.status == JobStatus.RUNNING
        assert saved_job.locked_by == "worker-A"

    finally:
        verification_db.close()
        engine.dispose()
