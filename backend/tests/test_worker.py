import threading
import time
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database import Base
from backend.app.models import (
    Project,
    ProcessingJob,
    MediaFile,
    JobType,
    JobStatus,
)
from backend.app.workers import runner


@pytest.fixture
def worker_setup(tmp_path, monkeypatch):
    database_file = tmp_path / "worker_test.db"

    engine = create_engine(
        f"sqlite:///{database_file}",
        connect_args={"check_same_thread": False},
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)

    monkeypatch.setattr(
        runner,
        "SessionLocal",
        TestingSessionLocal,
    )

    db = TestingSessionLocal()

    project = Project(
        owner_id="test-user",
        name="Worker Test",
        source_language="en",
        target_language="hi",
    )

    db.add(project)
    db.commit()
    db.refresh(project)

    video_path = tmp_path / "test-video.mp4"
    video_path.write_bytes(b"test video")

    media = MediaFile(
        project_id=project.id,
        file_type="video",
        original_filename="test-video.mp4",
        storage_path=str(video_path),
        mime_type="video/mp4",
        size_bytes=11,
    )

    job = ProcessingJob(
        owner_id="test-user",
        project_id=project.id,
        job_type=JobType.TRANSCRIBE,
        status=JobStatus.QUEUED,
        attempts=0,
        max_attempts=3,
    )

    db.add_all([media, job])
    db.commit()
    db.refresh(job)

    result = {
        "session": TestingSessionLocal,
        "project_id": project.id,
        "job_id": job.id,
        "video_path": video_path,
    }

    db.close()

    yield result

    engine.dispose()


def test_worker_processes_job_successfully(worker_setup):
    calls = []

    def mock_processor(db, job, project, media):
        calls.append({
            "job_id": job.id,
            "project_id": project.id,
            "media_id": media.id,
        })

    result = runner.run_once(
        "worker-test",
        {JobType.TRANSCRIBE: mock_processor},
    )

    assert result is True
    assert len(calls) == 1
    assert calls[0]["job_id"] == worker_setup["job_id"]

    db = worker_setup["session"]()

    try:
        job = db.get(ProcessingJob, worker_setup["job_id"])

        assert job.status == JobStatus.COMPLETED
        assert job.progress == 100
        assert job.locked_by is None
    finally:
        db.close()


def test_worker_fails_when_video_is_missing(worker_setup):
    worker_setup["video_path"].unlink()

    result = runner.run_once(
        "worker-test",
        {JobType.TRANSCRIBE: lambda *args: None},
    )

    assert result is True

    db = worker_setup["session"]()

    try:
        job = db.get(ProcessingJob, worker_setup["job_id"])

        assert job.status == JobStatus.FAILED
        assert "does not exist" in job.error_message
        assert job.locked_by is None
    finally:
        db.close()


def test_worker_fails_without_registered_processor(worker_setup):
    result = runner.run_once(
        "worker-test",
        {},
    )

    assert result is True

    db = worker_setup["session"]()

    try:
        job = db.get(ProcessingJob, worker_setup["job_id"])

        assert job.status == JobStatus.FAILED
        assert "No processor registered" in job.error_message
    finally:
        db.close()


def test_worker_returns_false_when_queue_is_empty(worker_setup):
    db = worker_setup["session"]()

    try:
        db.query(ProcessingJob).delete()
        db.commit()
    finally:
        db.close()

    result = runner.run_once(
        "worker-test",
        {},
    )

    assert result is False


def test_worker_renews_lease_during_long_running_job(worker_setup):
    calls = []

    def slow_processor(db, job, project, media):
        calls.append(job.id)
        time.sleep(3)

    result = runner.run_once(
        worker_id="heartbeat-worker",
        handlers={JobType.TRANSCRIBE: slow_processor},
        lease_seconds=2,
        heartbeat_interval=0.4,
    )

    assert result is True
    assert len(calls) == 1

    db = worker_setup["session"]()

    try:
        job = db.get(ProcessingJob, worker_setup["job_id"])

        assert job.status == JobStatus.COMPLETED
        assert job.progress == 100
        assert job.locked_by is None
        assert job.locked_until is None
    finally:
        db.close()


def test_continuous_worker_processes_multiple_jobs(worker_setup):
    db = worker_setup["session"]()

    try:
        second_job = ProcessingJob(
            owner_id="test-user",
            project_id=worker_setup["project_id"],
            job_type=JobType.TRANSCRIBE,
            status=JobStatus.QUEUED,
            attempts=0,
            max_attempts=3,
        )
        db.add(second_job)
        db.commit()
        second_job_id = second_job.id
    finally:
        db.close()

    calls = []
    shutdown_event = threading.Event()

    def mock_processor(db, job, project, media):
        calls.append(job.id)

        if len(calls) == 2:
            shutdown_event.set()

    runner.run_worker(
        worker_id="continuous-test-worker",
        handlers={JobType.TRANSCRIBE: mock_processor},
        poll_interval=0.05,
        shutdown_event=shutdown_event,
    )

    assert len(calls) == 2
    assert set(calls) == {
        worker_setup["job_id"],
        second_job_id,
    }

    db = worker_setup["session"]()

    try:
        jobs = (
            db.query(ProcessingJob)
            .filter(
                ProcessingJob.id.in_(calls)
            )
            .all()
        )

        assert len(jobs) == 2
        assert all(job.status == JobStatus.COMPLETED for job in jobs)
    finally:
        db.close()


def test_continuous_worker_stops_gracefully(worker_setup):
    db = worker_setup["session"]()

    try:
        db.query(ProcessingJob).delete()
        db.commit()
    finally:
        db.close()

    shutdown_event = threading.Event()

    worker_thread = threading.Thread(
        target=runner.run_worker,
        kwargs={
            "worker_id": "shutdown-test-worker",
            "handlers": {},
            "poll_interval": 0.05,
            "shutdown_event": shutdown_event,
        },
    )

    worker_thread.start()
    time.sleep(0.2)
    shutdown_event.set()
    worker_thread.join(timeout=3)

    assert not worker_thread.is_alive()


def test_translation_worker_calls_translation_service(monkeypatch):
    from types import SimpleNamespace
    from backend.app.workers import main as worker_main

    calls = []

    class FakeTranslationProvider:
        pass

    def fake_translate_project(
        db,
        project_id,
        provider,
        target_language,
        cancel_event=None,
        progress_callback=None,
    ):
        calls.append({
            "project_id": project_id,
            "provider": provider,
            "target_language": target_language,
        })
        return {
            "project_id": project_id,
            "segment_count": 3,
        }

    monkeypatch.setattr(
        worker_main,
        "ArgosTranslationProvider",
        FakeTranslationProvider,
    )
    monkeypatch.setattr(
        worker_main,
        "translate_project",
        fake_translate_project,
    )

    project = SimpleNamespace(id="translation-test-project")

    worker_main.translate_job(
        db=None,
        job=SimpleNamespace(id="translation-test-job"),
        project=project,
        media=None,
    )

    assert len(calls) == 1
    assert calls[0]["project_id"] == project.id
    assert isinstance(calls[0]["provider"], FakeTranslationProvider)
    assert calls[0]["target_language"] == "hi"


def test_translation_job_runs_without_uploaded_video(worker_setup):
    db = worker_setup["session"]()

    try:
        job = db.get(ProcessingJob, worker_setup["job_id"])
        job.job_type = JobType.TRANSLATE

        db.query(MediaFile).filter(
            MediaFile.project_id == worker_setup["project_id"]
        ).delete(synchronize_session=False)

        db.commit()
    finally:
        db.close()

    calls = []

    def mock_processor(db, job, project, media):
        calls.append(media)

    result = runner.run_once(
        "translation-test-worker",
        {JobType.TRANSLATE: mock_processor},
    )

    assert result is True
    assert calls == [None]

    db = worker_setup["session"]()

    try:
        job = db.get(ProcessingJob, worker_setup["job_id"])
        assert job.status == JobStatus.COMPLETED
    finally:
        db.close()


def test_processor_receives_cancellation_when_lease_is_lost(
    worker_setup,
    monkeypatch,
):
    started = threading.Event()
    cancelled = threading.Event()

    def fake_renew_job_lease(
        db,
        job_id,
        worker_id,
        lease_seconds,
    ):
        return False

    monkeypatch.setattr(
        runner,
        "renew_job_lease",
        fake_renew_job_lease,
    )

    def processor(
        db,
        job,
        project,
        media,
        *,
        cancel_event,
    ):
        started.set()

        if cancel_event.wait(timeout=2):
            cancelled.set()

    result = runner.run_once(
        worker_id="lease-loss-test-worker",
        handlers={
            JobType.TRANSCRIBE: processor,
        },
        lease_seconds=3,
        heartbeat_interval=0.05,
    )

    assert started.is_set()
    assert cancelled.is_set()
    assert result is True

    db = worker_setup["session"]()

    try:
        job = db.get(ProcessingJob, worker_setup["job_id"])
        assert job.status != JobStatus.COMPLETED
    finally:
        db.close()


def test_transcription_worker_passes_diarization_provider(monkeypatch):
    from types import SimpleNamespace
    from backend.app.workers import main as worker_main

    calls = []

    class FakeWhisperProvider:
        pass

    class FakeDiarizationProvider:
        pass

    monkeypatch.setattr(
        worker_main,
        "WhisperCppProvider",
        FakeWhisperProvider,
    )
    monkeypatch.setattr(
        worker_main,
        "PyannoteDiarizationProvider",
        FakeDiarizationProvider,
    )

    def fake_transcribe_project(**kwargs):
        calls.append(kwargs)
        return {"language": "zh", "segment_count": 5}

    monkeypatch.setattr(
        worker_main,
        "transcribe_project",
        fake_transcribe_project,
    )

    project = SimpleNamespace(id="diarization-test-project")
    media = SimpleNamespace(storage_path="/tmp/test-video.mp4")

    worker_main.transcribe_job(
        db=None,
        job=SimpleNamespace(id="test-job"),
        project=project,
        media=media,
    )

    assert len(calls) == 1
    assert isinstance(calls[0]["provider"], FakeWhisperProvider)
    assert isinstance(
        calls[0]["diarization_provider"],
        FakeDiarizationProvider,
    )
    assert calls[0]["project_id"] == project.id


def test_transcription_worker_falls_back_when_diarization_unavailable(
    monkeypatch,
):
    from types import SimpleNamespace
    from backend.app.workers import main as worker_main

    calls = []

    class FakeWhisperProvider:
        pass

    def unavailable_diarization():
        raise RuntimeError("Test diarization unavailable")

    def fake_transcribe_project(**kwargs):
        calls.append(kwargs)
        return {"language": "zh", "segment_count": 5}

    monkeypatch.setattr(
        worker_main,
        "WhisperCppProvider",
        FakeWhisperProvider,
    )
    monkeypatch.setattr(
        worker_main,
        "PyannoteDiarizationProvider",
        unavailable_diarization,
    )
    monkeypatch.setattr(
        worker_main,
        "transcribe_project",
        fake_transcribe_project,
    )

    project = SimpleNamespace(id="fallback-test-project")
    media = SimpleNamespace(storage_path="/tmp/test-video.mp4")

    worker_main.transcribe_job(
        db=None,
        job=SimpleNamespace(id="test-job"),
        project=project,
        media=media,
    )

    assert len(calls) == 1
    assert isinstance(calls[0]["provider"], FakeWhisperProvider)
    assert calls[0]["diarization_provider"] is None
    assert calls[0]["project_id"] == project.id
