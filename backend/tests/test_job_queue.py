from backend.app.services.job_queue import (
    claim_next_job,
    renew_job_lease,
    complete_job,
    fail_job,
    update_job_progress,
)

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from datetime import datetime, timedelta, timezone

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base
from backend.app.models import Project, ProcessingJob, JobType, JobStatus
from backend.app.services.job_queue import claim_next_job


@pytest.fixture
def queue_db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()

    project = Project(
        owner_id="test-user",
        name="Worker Test Project",
        source_language="en",
        target_language="hi",
    )

    db.add(project)
    db.commit()
    db.refresh(project)

    project_id = project.id

    yield db, project_id

    db.close()
    engine.dispose()


def create_job(db, project_id, **kwargs):
    job = ProcessingJob(
        owner_id="test-user",
        project_id=project_id,
        job_type=JobType.TRANSCRIBE,
        **kwargs,
    )

    db.add(job)
    db.commit()
    db.refresh(job)

    return job


def test_worker_claims_queued_job(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)

    claimed = claim_next_job(db, "worker-A")

    assert claimed is not None
    assert claimed.id == job.id
    assert claimed.status == JobStatus.RUNNING
    assert claimed.locked_by == "worker-A"
    assert claimed.attempts == 1


def test_second_worker_cannot_claim_same_job(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)

    first = claim_next_job(db, "worker-A")
    second = claim_next_job(db, "worker-B")

    assert first is not None
    assert first.id == job.id
    assert second is None


def test_expired_lease_can_be_recovered(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)

    job.status = JobStatus.RUNNING
    job.locked_by = "worker-A"
    job.locked_until = datetime.now(timezone.utc) - timedelta(seconds=10)
    job.attempts = 1

    db.commit()

    recovered = claim_next_job(db, "worker-B")

    assert recovered is not None
    assert recovered.id == job.id
    assert recovered.locked_by == "worker-B"
    assert recovered.status == JobStatus.RUNNING
    assert recovered.attempts == 2


def test_exhausted_job_cannot_be_claimed(queue_db):
    db, project_id = queue_db

    create_job(
        db,
        project_id,
        attempts=3,
        max_attempts=3,
    )

    claimed = claim_next_job(db, "worker-A")

    assert claimed is None


def test_empty_queue_returns_none(queue_db):
    db, _ = queue_db

    claimed = claim_next_job(db, "worker-A")

    assert claimed is None




def test_worker_can_renew_lease(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    result = renew_job_lease(
        db, job.id, "worker-A", lease_seconds=600
    )

    assert result is True


def test_wrong_worker_cannot_renew_lease(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    result = renew_job_lease(
        db, job.id, "worker-B"
    )

    assert result is False


def test_worker_can_complete_job(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    result = complete_job(db, job.id, "worker-A")

    db.refresh(job)

    assert result is True
    assert job.status == JobStatus.COMPLETED
    assert job.progress == 100
    assert job.locked_by is None



def test_worker_can_fail_job(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    result = fail_job(
        db,
        job.id,
        "worker-A",
        "Transcription failed",
    )

    db.refresh(job)

    assert result is True
    assert job.status == JobStatus.FAILED
    assert job.error_message == "Transcription failed"
    assert job.locked_by is None
    assert job.locked_until is None


def test_wrong_worker_cannot_fail_job(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    result = fail_job(
        db,
        job.id,
        "worker-B",
        "Unauthorized failure",
    )

    db.refresh(job)

    assert result is False
    assert job.status == JobStatus.RUNNING
    assert job.locked_by == "worker-A"


def test_expired_worker_cannot_fail_job(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    job.locked_until = (
        datetime.now(timezone.utc) - timedelta(seconds=10)
    )
    db.commit()

    result = fail_job(
        db,
        job.id,
        "worker-A",
        "Late failure",
    )

    db.refresh(job)

    assert result is False
    assert job.status == JobStatus.RUNNING
    assert job.locked_by == "worker-A"



def test_expired_worker_cannot_complete_job(queue_db):
    db, project_id = queue_db

    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    job.locked_until = (
        datetime.now(timezone.utc) - timedelta(seconds=10)
    )
    db.commit()

    result = complete_job(db, job.id, "worker-A")

    db.refresh(job)

    assert result is False
    assert job.status == JobStatus.RUNNING
    assert job.locked_by == "worker-A"


def test_two_concurrent_workers_cannot_claim_same_job(tmp_path):
    database_file = tmp_path / "concurrent_test.db"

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
            name="Concurrent Worker Project",
            source_language="en",
            target_language="hi",
        )

        setup_db.add(project)
        setup_db.commit()
        setup_db.refresh(project)

        job = create_job(setup_db, project.id)
        job_id = job.id

    finally:
        setup_db.close()

    barrier = Barrier(2)

    def worker_claim(worker_id):
        db = TestingSessionLocal()

        try:
            barrier.wait(timeout=10)
            return claim_next_job(db, worker_id)
        finally:
            db.close()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_a = executor.submit(worker_claim, "worker-A")
            future_b = executor.submit(worker_claim, "worker-B")

            result_a = future_a.result(timeout=30)
            result_b = future_b.result(timeout=30)

        successful_claims = [
            result for result in (result_a, result_b)
            if result is not None
        ]

        assert len(successful_claims) == 1
        assert successful_claims[0].id == job_id

        verification_db = TestingSessionLocal()

        try:
            saved_job = verification_db.get(
                ProcessingJob,
                job_id,
            )

            assert saved_job.status == JobStatus.RUNNING
            assert saved_job.attempts == 1
            assert saved_job.locked_by in ("worker-A", "worker-B")

        finally:
            verification_db.close()

    finally:
        engine.dispose()


def test_worker_can_update_job_progress(queue_db):
    db, project_id = queue_db
    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    result = update_job_progress(
        db, job.id, "worker-A", 45
    )

    db.refresh(job)

    assert result is True
    assert job.progress == 45


def test_wrong_worker_cannot_update_progress(queue_db):
    db, project_id = queue_db
    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    result = update_job_progress(
        db, job.id, "worker-B", 45
    )

    db.refresh(job)

    assert result is False
    assert job.progress == 0


def test_expired_worker_cannot_update_progress(queue_db):
    db, project_id = queue_db
    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    job.locked_until = (
        datetime.now(timezone.utc) - timedelta(seconds=10)
    )
    db.commit()

    result = update_job_progress(
        db, job.id, "worker-A", 45
    )

    db.refresh(job)

    assert result is False
    assert job.progress == 0


def test_job_progress_cannot_move_backwards(queue_db):
    db, project_id = queue_db
    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    assert update_job_progress(
        db, job.id, "worker-A", 60
    ) is True

    assert update_job_progress(
        db, job.id, "worker-A", 40
    ) is False

    db.refresh(job)
    assert job.progress == 60


def test_job_progress_rejects_invalid_values(queue_db):
    db, project_id = queue_db
    job = create_job(db, project_id)
    claim_next_job(db, "worker-A")

    for value in (-1, 100, 101, 1.5, True):
        with pytest.raises(ValueError):
            update_job_progress(
                db, job.id, "worker-A", value
            )
