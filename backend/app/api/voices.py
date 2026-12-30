import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from pathlib import Path

from starlette.responses import FileResponse

from backend.app.core.config import PROJECT_ROOT, PIPER_MODELS
from backend.app.providers.tts.piper import PiperTTSProvider
from backend.app.providers.tts.supertonic import SupertonicTTSProvider
from backend.app.database import get_db
from backend.app.models import (
    Project,
    Preview,
    ProcessingJob,
    JobStatus,
    JobType,
    TranscriptSegment,
    TranslationSegment,
    SpeakerVoice,
    SpeakerVoice,
    VoiceSegment,
)
from backend.app.api.projects import get_owner_id
from backend.app.schemas.job import JobResponse
from backend.app.schemas import (
    VoiceAssignmentCreate,
    VoiceAssignmentResponse,
)

router = APIRouter(
    prefix="/api/projects",
    tags=["Voices"],
)

AUDIO_DIR = Path(PROJECT_ROOT) / "storage" / "generated_audio"


def get_available_voice_catalog():
    catalog = []

    piper_names = {
        "hi-IN-rohan": ("Rohan", "male"),
        "hi-IN-pratham": ("Pratham", "male"),
        "hi-IN-priyamvada": ("Priyamvada", "female"),
    }

    for voice_id, paths in PIPER_MODELS.items():
        model_path = Path(paths["model"])
        config_path = Path(paths["config"])
        if not model_path.is_file() or not config_path.is_file():
            continue

        name, voice_type = piper_names.get(
            voice_id, (voice_id, "unknown")
        )
        catalog.append({
            "id": voice_id,
            "name": name,
            "provider": "piper",
            "language": "hi-IN",
            "voice_type": voice_type,
            "available": True,
        })

    supertonic_files = (
        "duration_predictor.int8.onnx",
        "text_encoder.int8.onnx",
        "vector_estimator.int8.onnx",
        "vocoder.int8.onnx",
        "tts.json",
        "unicode_indexer.bin",
        "voice.bin",
    )
    supertonic_dir = (
        PROJECT_ROOT / "models" / "tts" / "supertonic3"
        / "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
    )

    if all((supertonic_dir / name).is_file() for name in supertonic_files):
        for speaker_id in range(10):
            if speaker_id <= 4:
                voice_type = "female"
                name = f"Supertonic Female {speaker_id + 1}"
            else:
                voice_type = "male"
                name = f"Supertonic Male {speaker_id - 4}"

            catalog.append({
                "id": f"supertonic-{speaker_id}",
                "name": name,
                "provider": "supertonic",
                "language": "hi-IN",
                "voice_type": voice_type,
                "available": True,
            })

    return catalog


def get_voice_audio_path(project_id: str, audio_path: str):
    project_audio_dir = (AUDIO_DIR / project_id).resolve()
    path = Path(audio_path).resolve()

    try:
        path.relative_to(project_audio_dir)
    except ValueError:
        raise HTTPException(
            status_code=404,
            detail="Voice audio not found",
        )

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Voice audio file not found",
        )

    return path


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
        raise HTTPException(status_code=404, detail="Project not found")

    return project


def voice_response(voice: SpeakerVoice):
    settings = json.loads(voice.settings or "{}")

    return {
        "id": voice.id,
        "project_id": voice.project_id,
        "speaker_id": voice.speaker_id,
        "speaker_name": voice.speaker_name,
        "provider": voice.provider,
        "voice_id": voice.voice_id,
        "voice_name": voice.voice_name,
        "language": voice.language,
        "is_active": voice.is_active,
        "speed": settings.get("speed", 0.90),
        "created_at": voice.created_at,
    }


def validate_voice(data: VoiceAssignmentCreate):
    if data.language not in ("hi", "hi-IN"):
        raise HTTPException(
            status_code=400,
            detail="Currently only Hindi voice assignments are supported",
        )

    if data.provider == "piper":
        allowed = ("hi-IN-rohan", "hi-IN-pratham", "hi-IN-priyamvada")
    else:
        allowed = tuple(f"supertonic-{i}" for i in range(10))

    if data.voice_id not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Voice ID is not available for provider {data.provider}",
        )


@router.get(
    "/{project_id}/voices",
    response_model=list[VoiceAssignmentResponse],
)
def list_voices(
    project_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    voices = (
        db.query(SpeakerVoice)
        .filter(SpeakerVoice.project_id == project_id)
        .order_by(SpeakerVoice.created_at.asc())
        .all()
    )

    return [voice_response(voice) for voice in voices]


@router.post(
    "/{project_id}/voices",
    response_model=VoiceAssignmentResponse,
)
def assign_voice(
    project_id: str,
    data: VoiceAssignmentCreate,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)
    validate_voice(data)

    voice = (
        db.query(SpeakerVoice)
        .filter(
            SpeakerVoice.project_id == project_id,
            SpeakerVoice.speaker_id == data.speaker_id,
        )
        .first()
    )

    if voice is None:
        voice = SpeakerVoice(
            project_id=project_id,
            speaker_id=data.speaker_id,
            speaker_name=data.speaker_name,
            provider=data.provider,
            voice_id=data.voice_id,
            voice_name=data.voice_name,
            language=data.language,
            is_active=True,
            settings=json.dumps({"speed": data.speed, "assignment_mode": "manual"}),
        )
        db.add(voice)
    else:
        voice.speaker_name = data.speaker_name
        voice.provider = data.provider
        voice.voice_id = data.voice_id
        voice.voice_name = data.voice_name
        voice.language = data.language
        voice.is_active = True
        voice.settings = json.dumps({"speed": data.speed, "assignment_mode": "manual"})

    try:
        db.commit()
        db.refresh(voice)
    except Exception:
        db.rollback()
        raise

    return voice_response(voice)


@router.post(
    "/{project_id}/generate-voice",
    response_model=JobResponse,
    status_code=202,
)
def create_voice_generation_job(
    project_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    try:
        # Serialize requests so simultaneous calls cannot create duplicate jobs.
        db.connection().exec_driver_sql("BEGIN IMMEDIATE")

        get_owned_project(project_id, owner_id, db)

        existing_job = (
            db.query(ProcessingJob)
            .filter(
                ProcessingJob.project_id == project_id,
                ProcessingJob.owner_id == owner_id,
                ProcessingJob.job_type == JobType.GENERATE_VOICE,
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

        transcripts = (
            db.query(TranscriptSegment)
            .filter(TranscriptSegment.project_id == project_id)
            .order_by(TranscriptSegment.segment_index.asc())
            .all()
        )

        if not transcripts:
            raise HTTPException(
                status_code=400,
                detail="No transcript segments found. Transcribe the video first.",
            )

        translations = (
            db.query(TranslationSegment)
            .filter(
                TranslationSegment.project_id == project_id,
                TranslationSegment.target_language == "hi",
            )
            .all()
        )

        translations_by_transcript = {
            item.transcript_segment_id: item
            for item in translations
            if item.transcript_segment_id
        }

        if len(translations) != len(transcripts):
            raise HTTPException(
                status_code=400,
                detail="Hindi translations are incomplete. Translate every transcript segment first.",
            )

        speaker_ids = set()

        for transcript in transcripts:
            if not transcript.speaker_id:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Speaker ID missing for transcript segment "
                        f"{transcript.segment_index}. Assign speakers first."
                    ),
                )

            translation = translations_by_transcript.get(transcript.id)

            if (
                translation is None
                or translation.segment_index != transcript.segment_index
                or not (translation.translated_text or "").strip()
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Hindi translation is missing, empty, or incorrectly "
                        f"linked for segment {transcript.segment_index}."
                    ),
                )

            speaker_ids.add(transcript.speaker_id)

        assignments = (
            db.query(SpeakerVoice)
            .filter(
                SpeakerVoice.project_id == project_id,
                SpeakerVoice.speaker_id.in_(speaker_ids),
                SpeakerVoice.is_active.is_(True),
            )
            .order_by(SpeakerVoice.created_at.desc())
            .all()
        )

        assignments_by_speaker = {}
        for assignment in assignments:
            assignments_by_speaker.setdefault(
                assignment.speaker_id,
                assignment,
            )

        for speaker_id in speaker_ids:
            assignment = assignments_by_speaker.get(speaker_id)

            if assignment is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"No active voice assignment for speaker {speaker_id}.",
                )

            provider = (assignment.provider or "").lower().strip()
            voice_id = (assignment.voice_id or "").strip()

            if provider == "piper":
                allowed_ids = ("hi-IN-rohan", "hi-IN-pratham", "hi-IN-priyamvada")
            elif provider == "supertonic":
                allowed_ids = tuple(f"supertonic-{i}" for i in range(10))
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported voice provider for speaker {speaker_id}: {provider}",
                )

            if voice_id not in allowed_ids:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid Hindi voice assignment for speaker {speaker_id}.",
                )

            try:
                settings = json.loads(assignment.settings or "{}")
                speed = float(settings.get("speed", 0.90))
            except (ValueError, TypeError, AttributeError):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid voice settings for speaker {speaker_id}.",
                )

            if not 0.5 <= speed <= 2.0 or not __import__("math").isfinite(speed):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid voice speed for speaker {speaker_id}.",
                )

        job = ProcessingJob(
            owner_id=owner_id,
            project_id=project_id,
            job_type=JobType.GENERATE_VOICE,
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

@router.post(
    "/{project_id}/voice-segments/{segment_id}/regenerate",
    response_model=JobResponse,
    status_code=202,
)
def regenerate_voice_segment(
    project_id: str,
    segment_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    try:
        db.connection().exec_driver_sql("BEGIN IMMEDIATE")
        get_owned_project(project_id, owner_id, db)

        translation = (
            db.query(TranslationSegment)
            .filter(
                TranslationSegment.id == segment_id,
                TranslationSegment.project_id == project_id,
                TranslationSegment.target_language == "hi",
            )
            .first()
        )

        if translation is None:
            raise HTTPException(
                status_code=404,
                detail="Hindi translation segment not found.",
            )

        if not (translation.translated_text or "").strip():
            raise HTTPException(
                status_code=400,
                detail="Hindi translation is empty.",
            )

        transcript = (
            db.query(TranscriptSegment)
            .filter(
                TranscriptSegment.id == translation.transcript_segment_id,
                TranscriptSegment.project_id == project_id,
            )
            .first()
        )

        if transcript is None or not transcript.speaker_id:
            raise HTTPException(
                status_code=400,
                detail="Speaker assignment is missing for this segment.",
            )

        assignment = (
            db.query(SpeakerVoice)
            .filter(
                SpeakerVoice.project_id == project_id,
                SpeakerVoice.speaker_id == transcript.speaker_id,
                SpeakerVoice.is_active.is_(True),
            )
            .order_by(SpeakerVoice.created_at.desc())
            .first()
        )

        if assignment is None:
            raise HTTPException(
                status_code=400,
                detail="No active voice assignment for this speaker.",
            )

        provider = (assignment.provider or "").lower().strip()
        voice_id = (assignment.voice_id or "").strip()

        if provider == "piper":
            allowed_ids = (
                "hi-IN-rohan",
                "hi-IN-pratham",
                "hi-IN-priyamvada",
            )
        elif provider == "supertonic":
            allowed_ids = tuple(f"supertonic-{i}" for i in range(10))
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported voice provider: {provider}",
            )

        if voice_id not in allowed_ids:
            raise HTTPException(
                status_code=400,
                detail="Invalid Hindi voice assignment.",
            )

        try:
            settings = json.loads(assignment.settings or "{}")
            speed = float(settings.get("speed", 0.90))
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(
                status_code=400,
                detail="Invalid voice settings.",
            )

        if not 0.5 <= speed <= 2.0 or not __import__("math").isfinite(speed):
            raise HTTPException(
                status_code=400,
                detail="Voice speed must be between 0.5 and 2.0.",
            )

        existing_job = (
            db.query(ProcessingJob)
            .filter(
                ProcessingJob.project_id == project_id,
                ProcessingJob.owner_id == owner_id,
                ProcessingJob.job_type == JobType.GENERATE_VOICE,
                ProcessingJob.status.in_([
                    JobStatus.QUEUED,
                    JobStatus.RUNNING,
                ]),
            )
            .first()
        )

        if existing_job is not None:
            db.commit()
            db.refresh(existing_job)
            return existing_job

        job = ProcessingJob(
            owner_id=owner_id,
            project_id=project_id,
            job_type=JobType.GENERATE_VOICE,
            target_segment_id=segment_id,
            status=JobStatus.QUEUED,
            progress=0,
            attempts=0,
            max_attempts=3,
        )

        db.add(job)

        # Invalidate previews in the same transaction as voice regeneration.
        db.query(Preview).filter(
            Preview.project_id == project_id,
            Preview.status.in_(("ready", "approved")),
        ).update(
            {"status": "stale"},
            synchronize_session=False,
        )

        db.commit()
        db.refresh(job)
        return job

    except Exception:
        db.rollback()
        raise


@router.get("/{project_id}/voice-segments")
def list_voice_segments(
    project_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    segments = (
        db.query(VoiceSegment)
        .filter(VoiceSegment.project_id == project_id)
        .order_by(VoiceSegment.segment_index.asc())
        .all()
    )

    result = []

    for segment in segments:
        try:
            get_voice_audio_path(
                project_id,
                segment.audio_path,
            )
            audio_available = True
        except HTTPException:
            audio_available = False

        result.append({
            "id": segment.id,
            "project_id": segment.project_id,
            "translation_segment_id": segment.translation_segment_id,
            "segment_index": segment.segment_index,
            "speaker_id": segment.speaker_id,
            "start_time": segment.start_time,
            "end_time": segment.end_time,
            "duration": segment.duration,
            "provider": segment.provider,
            "voice_id": segment.voice_id,
            "sample_rate": segment.sample_rate,
            "audio_available": audio_available,
            "audio_url": (
                f"/api/projects/{project_id}/voice-segments/"
                f"{segment.id}/audio"
            ),
            "created_at": segment.created_at,
        })

    return result


@router.get("/{project_id}/voice-segments/{segment_id}/audio")
def stream_voice_segment(
    project_id: str,
    segment_id: str,
    db: Session = Depends(get_db),
    owner_id: str = Depends(get_owner_id),
):
    get_owned_project(project_id, owner_id, db)

    segment = (
        db.query(VoiceSegment)
        .filter(
            VoiceSegment.id == segment_id,
            VoiceSegment.project_id == project_id,
        )
        .first()
    )

    if segment is None:
        raise HTTPException(
            status_code=404,
            detail="Voice segment not found",
        )

    audio_path = get_voice_audio_path(
        project_id,
        segment.audio_path,
    )

    return FileResponse(
        path=audio_path,
        media_type="audio/wav",
        filename=f"segment_{segment.segment_index}.wav",
        content_disposition_type="inline",
    )


catalog_router = APIRouter(
    prefix="/api/voices",
    tags=["Voice Catalogue"],
)


@catalog_router.get("/catalog")
def list_available_voices():
    return get_available_voice_catalog()

@catalog_router.get("/{voice_id}/preview")
def preview_catalog_voice(voice_id: str):
    available = {
        voice["id"]: voice
        for voice in get_available_voice_catalog()
    }

    voice = available.get(voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail="Voice not available")

    preview_dir = Path(PROJECT_ROOT) / "storage" / "tmp" / "voice-previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    from uuid import uuid4
    output_path = preview_dir / f"{voice_id}_{uuid4().hex}.wav"
    sample_text = "नमस्ते! यह आपकी हिंदी आवाज़ का नमूना है।"

    try:
        if voice["provider"] == "piper":
            provider = PiperTTSProvider(
                voice_id=voice_id,
                speed=0.90,
            )
        else:
            provider = SupertonicTTSProvider(
                voice_id=voice_id,
                speed=0.90,
            )

        provider.synthesize(
            text=sample_text,
            output_path=output_path,
            language="hi-IN",
            voice_id=voice_id,
        )

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("TTS provider produced no audio")

    except Exception as exc:
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=503,
            detail=f"Voice preview generation failed: {exc}",
        ) from exc

    return FileResponse(
        path=output_path,
        media_type="audio/wav",
        filename=f"{voice_id}_preview.wav",
        content_disposition_type="inline",
    )
