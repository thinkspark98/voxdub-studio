from pathlib import Path

from sqlalchemy.orm import Session

from backend.app.models import (
    Project,
    TranscriptSegment,
    TranslationSegment,
    VoiceSegment,
)
from backend.app.core.config import PROJECT_ROOT
from backend.app.providers.translation.base import TranslationProvider


MAX_DIALOGUE_GAP = 0.8
MAX_DIALOGUE_DURATION = 12.0
MAX_DIALOGUE_CHARACTERS = 500


def _group_dialogue_segments(segments):
    groups = []
    current = []

    def flush():
        if current:
            groups.append(current.copy())
            current.clear()

    for segment in segments:
        text = (segment.text or "").strip()
        if not text:
            raise ValueError(
                f"Transcript segment {segment.segment_index} is empty"
            )

        if not current:
            current.append(segment)
            continue

        first = current[0]
        previous = current[-1]
        gap = segment.start_time - previous.end_time
        duration = segment.end_time - first.start_time
        characters = sum(
            len((item.text or "").strip()) for item in current
        ) + len(text)

        can_join = (
            segment.speaker_id == first.speaker_id
            and (segment.language or "auto") == (first.language or "auto")
            and -0.05 <= gap <= MAX_DIALOGUE_GAP
            and duration <= MAX_DIALOGUE_DURATION
            and characters <= MAX_DIALOGUE_CHARACTERS
        )

        if can_join:
            current.append(segment)
        else:
            flush()
            current.append(segment)

    flush()
    return groups



def translate_project(
    db: Session,
    project_id: str,
    provider: TranslationProvider,
    target_language: str = "hi",
    cancel_event=None,
    progress_callback=None,
):
    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError(
                "Translation cancelled because worker lease was lost"
            )

    check_cancelled()

    if target_language != "hi":
        raise ValueError("Only Hindi translation is currently supported")

    project = db.get(Project, project_id)

    if project is None:
        raise ValueError("Project not found")

    segments = (
        db.query(TranscriptSegment)
        .filter(TranscriptSegment.project_id == project_id)
        .order_by(TranscriptSegment.segment_index.asc())
        .all()
    )

    if not segments:
        raise ValueError("No transcript segments found")

    translated_segments = []

    # Preserve every transcript segment and its original timing.
    for segment in segments:
        check_cancelled()

        source_text = (segment.text or "").strip()
        source_language = (
            segment.language
            if segment.language and segment.language != "auto"
            else (project.source_language or "auto")
        )

        result = provider.translate(
            text=source_text,
            source_language=source_language,
            target_language=target_language,
        )

        check_cancelled()
        translated_text = result.translated_text.strip()

        if not translated_text:
            raise ValueError(
                f"Translation failed for segment {segment.segment_index}"
            )

        translated_segments.append(
            TranslationSegment(
                project_id=project_id,
                transcript_segment_id=segment.id,
                segment_index=segment.segment_index,
                start_time=segment.start_time,
                end_time=segment.end_time,
                source_text=source_text,
                translated_text=translated_text,
                source_language=source_language,
                target_language=target_language,
            )
        )

        if progress_callback is not None:
            progress_callback(
                len(translated_segments),
                len(segments),
            )

    check_cancelled()

    old_audio_paths = []

    project_audio_dir = (
        Path(PROJECT_ROOT) / "storage" / "generated_audio" / project_id
    ).resolve()

    try:
        old_translations = (
            db.query(TranslationSegment)
            .filter(
                TranslationSegment.project_id == project_id,
                TranslationSegment.target_language == target_language,
            )
            .all()
        )

        old_translation_ids = [
            row.id for row in old_translations
        ]

        if old_translation_ids:
            old_voice_segments = (
                db.query(VoiceSegment)
                .filter(
                    VoiceSegment.project_id == project_id,
                    VoiceSegment.translation_segment_id.in_(
                        old_translation_ids
                    ),
                )
                .all()
            )

            for voice in old_voice_segments:
                if not voice.audio_path:
                    continue

                audio_path = Path(voice.audio_path).resolve()

                if audio_path.is_relative_to(project_audio_dir):
                    old_audio_paths.append(audio_path)

            # Remove dependent voice records before translations.
            db.query(VoiceSegment).filter(
                VoiceSegment.project_id == project_id,
                VoiceSegment.translation_segment_id.in_(
                    old_translation_ids
                ),
            ).delete(synchronize_session=False)

        db.query(TranslationSegment).filter(
            TranslationSegment.project_id == project_id,
            TranslationSegment.target_language == target_language,
        ).delete(synchronize_session=False)

        check_cancelled()
        db.add_all(translated_segments)
        check_cancelled()
        db.commit()

    except Exception:
        db.rollback()
        raise

    # Only remove old audio after the database commit succeeds.
    for audio_path in old_audio_paths:
        try:
            audio_path.unlink(missing_ok=True)
        except OSError:
            pass

    return {
        "project_id": project_id,
        "source_language": project.source_language,
        "target_language": target_language,
        "segment_count": len(translated_segments),
        "dialogue_group_count": len(translated_segments),
        "segments": translated_segments,
    }
