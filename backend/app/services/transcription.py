import logging
import math
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from backend.app.models import (
    Project,
    TranscriptSegment,
    TranslationSegment,
    VoiceSegment,
    SpeakerVoice,
)
from backend.app.core.config import PROJECT_ROOT
from backend.app.providers.asr.base import ASRProvider
from backend.app.providers.diarization.pyannote import PyannoteDiarizationProvider
from backend.app.providers.diarization.alignment import align_speaker
from backend.app.media.audio import extract_audio
from backend.app.services.speaker_voice_assignment import profile_speakers, get_piper_voice
import json


PROJECT_ROOT = Path(__file__).resolve().parents[3]
AUDIO_DIR = PROJECT_ROOT / "storage" / "extracted_audio"
logger = logging.getLogger(__name__)


def transcribe_project(
    db: Session,
    project_id: str,
    video_path: str,
    provider: ASRProvider,
    cancel_event=None,
    diarization_provider: PyannoteDiarizationProvider | None = None,
    progress_callback=None,
):
    project = db.get(Project, project_id)

    if project is None:
        raise ValueError("Project not found")

    source_language = project.source_language or "auto"

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    audio_path = AUDIO_DIR / f"{project_id}_{uuid.uuid4().hex}.wav"

    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Transcription cancelled because worker lease was lost")

    try:
        check_cancelled()

        if progress_callback is not None:
            progress_callback(5)

        # Existing transcript data remains untouched if extraction
        # or speech recognition fails.
        extract_audio(video_path, str(audio_path))

        check_cancelled()

        if progress_callback is not None:
            progress_callback(15)

        if progress_callback is not None:
            progress_callback(20)

        result = provider.transcribe(
            str(audio_path),
            language=source_language,
        )

        check_cancelled()

        if progress_callback is not None:
            progress_callback(75)

        if not result.language:
            raise ValueError("ASR provider returned no language")

        diarization_intervals = None

        if diarization_provider is not None:
            try:
                check_cancelled()

                diarization_intervals = diarization_provider.diarize(
                    str(audio_path)
                )

                check_cancelled()

                if not diarization_intervals:
                    logger.warning(
                        "Diarization returned no speaker intervals; "
                        "preserving ASR speaker IDs: project=%s",
                        project_id,
                    )
                    diarization_intervals = None
                else:
                    logger.info(
                        "Diarization completed: project=%s intervals=%s",
                        project_id,
                        len(diarization_intervals),
                    )

            except Exception:
                check_cancelled()

                logger.exception(
                    "Diarization failed; preserving ASR speaker IDs: "
                    "project=%s",
                    project_id,
                )

                diarization_intervals = None

        if progress_callback is not None:
            progress_callback(85)

        new_segments = []

        for index, segment in enumerate(result.segments):
            text = segment.text.strip()

            if not text:
                continue

            start = float(segment.start_time)
            end = float(segment.end_time)

            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end < start
            ):
                raise ValueError(
                    f"Invalid timestamps in segment {index}"
                )

            new_segments.append(
                TranscriptSegment(
                    project_id=project_id,
                    segment_index=len(new_segments),
                    start_time=start,
                    end_time=end,
                    text=text,
                    speaker_id=(
                        align_speaker(start, end, diarization_intervals).speaker_id
                        if diarization_intervals is not None and end > start
                        else segment.speaker_id
                    ),
                    language=result.language,
                )
            )

        # Automatically assign Piper voices from original speaker audio.
        # Existing active assignments are preserved as manual/user choices.
        if diarization_intervals is not None:
            try:
                profiles = profile_speakers(
                    str(audio_path),
                    diarization_intervals,
                )

                for speaker_id, profile in profiles.items():
                    if profile.get("voice") == "uncertain":
                        logger.info(
                            "Piper auto-assignment skipped: project=%s speaker=%s profile=%s",
                            project_id, speaker_id, profile,
                        )
                        continue

                    existing = (
                        db.query(SpeakerVoice)
                        .filter(
                            SpeakerVoice.project_id == project_id,
                            SpeakerVoice.speaker_id == speaker_id,
                            SpeakerVoice.is_active.is_(True),
                        )
                        .first()
                    )

                    if existing is not None:
                        continue

                    selected = get_piper_voice(profile)
                    if selected is None:
                        continue

                    voice_id, voice_name = selected
                    db.add(
                        SpeakerVoice(
                            project_id=project_id,
                            speaker_id=speaker_id,
                            speaker_name=speaker_id.replace("-", " ").title(),
                            voice_id=voice_id,
                            voice_name=voice_name,
                            provider="piper",
                            language="hi-IN",
                            is_active=True,
                            settings=json.dumps({
                                "speed": 0.90,
                                "assignment_mode": "auto",
                                "perceived_voice": profile["voice"],
                                "confidence": profile["confidence"],
                                "median_pitch_hz": profile["median_pitch_hz"],
                            }),
                        )
                    )

                db.flush()
            except Exception:
                logger.exception(
                    "Piper automatic speaker assignment failed: project=%s",
                    project_id,
                )
                db.rollback()
                raise

        old_audio_paths = []

        try:
            old_voice_segments = (
                db.query(VoiceSegment)
                .filter(VoiceSegment.project_id == project_id)
                .all()
            )

            project_audio_dir = (
                PROJECT_ROOT / "storage" / "generated_audio" / project_id
            ).resolve()

            for voice_segment in old_voice_segments:
                if not voice_segment.audio_path:
                    continue

                audio_path = Path(voice_segment.audio_path).resolve()

                if audio_path.is_relative_to(project_audio_dir):
                    old_audio_paths.append(audio_path)

            # Explicitly remove dependent data. Do not rely on SQLite
            # foreign-key cascade behavior.
            db.query(VoiceSegment).filter(
                VoiceSegment.project_id == project_id
            ).delete(synchronize_session=False)

            db.query(TranslationSegment).filter(
                TranslationSegment.project_id == project_id
            ).delete(synchronize_session=False)

            db.query(TranscriptSegment).filter(
                TranscriptSegment.project_id == project_id
            ).delete(synchronize_session=False)

            check_cancelled()

            db.add_all(new_segments)

            if source_language == "auto":
                project.source_language = result.language

            db.commit()

        except Exception:
            db.rollback()
            raise

        # The main transaction is committed; release its SQLite write lock
        # before reporting progress through the separate worker session.
        if progress_callback is not None:
            progress_callback(95)

        # Delete old audio only after the database transaction succeeds.
        for audio_path in old_audio_paths:
            try:
                audio_path.unlink(missing_ok=True)
            except OSError:
                pass

        return {
            "project_id": project_id,
            "language": result.language,
            "segment_count": len(new_segments),
            "segments": new_segments,
        }

    finally:
        audio_path.unlink(missing_ok=True)
