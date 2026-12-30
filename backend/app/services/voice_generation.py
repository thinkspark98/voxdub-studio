import json
import math
import uuid
import wave
from pathlib import Path

from sqlalchemy.orm import Session

from backend.app.core.config import PROJECT_ROOT
from backend.app.models import (
    Project,
    TranscriptSegment,
    TranslationSegment,
    SpeakerVoice,
    VoiceSegment,
)


AUDIO_DIR = PROJECT_ROOT / "storage" / "generated_audio"

DEFAULT_SPEED = 0.90


def _get_speed(settings: str | None, speaker_id: str) -> float:
    if not settings:
        return DEFAULT_SPEED

    try:
        data = json.loads(settings)
        speed = float(data.get("speed", DEFAULT_SPEED))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(
            f"Invalid voice settings for speaker {speaker_id}"
        ) from exc

    if not math.isfinite(speed) or not 0.5 <= speed <= 2.0:
        raise ValueError(
            f"Invalid speed for speaker {speaker_id}: {speed}"
        )

    return speed


def _create_provider(provider: str, voice_id: str, speed: float):
    if provider == "piper":
        from backend.app.providers.tts.piper import PiperTTSProvider

        return PiperTTSProvider(
            voice_id=voice_id,
            speed=speed,
        )

    if provider == "supertonic":
        from backend.app.providers.tts.supertonic import SupertonicTTSProvider

        return SupertonicTTSProvider(
            voice_id=voice_id,
            speed=speed,
        )

    raise ValueError(
        f"Unsupported TTS provider: {provider}"
    )


def _inspect_audio(audio_path: str) -> tuple[float, int]:
    path = Path(audio_path)

    if not path.is_file():
        raise RuntimeError(
            f"TTS provider did not create audio: {path}"
        )

    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()

            if frames <= 0 or sample_rate <= 0:
                raise ValueError("Generated WAV is empty")

            if channels <= 0 or sample_width <= 0:
                raise ValueError("Generated WAV format is invalid")

            duration = frames / sample_rate

    except (wave.Error, EOFError) as exc:
        raise RuntimeError(
            f"Invalid generated WAV file: {path}"
        ) from exc

    return duration, sample_rate


def generate_voice_project(
    db: Session,
    project_id: str,
    target_language: str = "hi",
    cancel_event=None,
    progress_callback=None,
    segment_id: str | None = None,
):
    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError(
                "Voice generation cancelled because worker lease was lost"
            )

    check_cancelled()

    project = db.get(Project, project_id)

    if project is None:
        raise ValueError("Project not found")

    if target_language not in ("hi", "hi-IN"):
        raise ValueError("Only Hindi voice generation is supported")

    translations = (
        db.query(TranslationSegment)
        .filter(
            TranslationSegment.project_id == project_id,
            TranslationSegment.target_language == target_language,
        )
        .order_by(TranslationSegment.segment_index.asc())
        .all()
    )

    if segment_id is not None:
        translations = [
            item for item in translations
            if item.id == segment_id
        ]
        if not translations:
            raise ValueError(
                "Hindi translation segment not found in this project"
            )

    if not translations:
        raise ValueError(
            "No Hindi translations found. Translate the project first."
        )

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    project_audio_dir = AUDIO_DIR / project_id
    project_audio_dir.mkdir(parents=True, exist_ok=True)

    # Reuse providers with identical settings during this job.
    providers = {}

    # Keep track of new files so failed jobs can clean them up.
    generated_files = []

    # Old files are removed only after the database commit succeeds.
    old_files = []

    generated_segments = []

    try:
        for translation in translations:
            check_cancelled()

            translated_text = (
                translation.translated_text or ""
            ).strip()

            if not translated_text:
                raise ValueError(
                    f"Translation segment "
                    f"{translation.segment_index} is empty"
                )

            if not translation.transcript_segment_id:
                raise ValueError(
                    f"Translation segment "
                    f"{translation.segment_index} has no transcript link"
                )

            transcript = db.get(
                TranscriptSegment,
                translation.transcript_segment_id,
            )

            if (
                transcript is None
                or transcript.project_id != project_id
            ):
                raise ValueError(
                    f"Transcript link is invalid for segment "
                    f"{translation.segment_index}"
                )

            speaker_id = transcript.speaker_id

            if not speaker_id:
                raise ValueError(
                    f"Speaker ID missing for segment "
                    f"{translation.segment_index}. "
                    "Assign speakers before voice generation."
                )

            assignment = (
                db.query(SpeakerVoice)
                .filter(
                    SpeakerVoice.project_id == project_id,
                    SpeakerVoice.speaker_id == speaker_id,
                    SpeakerVoice.is_active.is_(True),
                )
                .order_by(SpeakerVoice.created_at.desc())
                .first()
            )

            if assignment is None:
                raise ValueError(
                    f"No active voice assignment for speaker "
                    f"{speaker_id}"
                )

            provider_name = (assignment.provider or "").lower().strip()
            voice_id = assignment.voice_id
            speed = _get_speed(
                assignment.settings,
                speaker_id,
            )

            if not voice_id:
                raise ValueError(
                    f"Voice ID missing for speaker {speaker_id}"
                )

            provider_key = (
                provider_name,
                voice_id,
                speed,
            )

            if provider_key not in providers:
                providers[provider_key] = _create_provider(
                    provider_name,
                    voice_id,
                    speed,
                )

            provider = providers[provider_key]

            filename = (
                f"segment_{translation.segment_index}_"
                f"{uuid.uuid4().hex}.wav"
            )

            output_path = project_audio_dir / filename

            result = provider.synthesize(
                text=translated_text,
                output_path=str(output_path),
                language="hi-IN",
                voice_id=voice_id,
            )

            actual_audio_path = Path(result.audio_path)

            if not actual_audio_path.is_file():
                raise RuntimeError(
                    f"Audio generation failed for segment "
                    f"{translation.segment_index}"
                )

            generated_files.append(actual_audio_path)

            check_cancelled()

            duration, sample_rate = _inspect_audio(
                str(actual_audio_path)
            )

            if result.duration is not None:
                result_duration = float(result.duration)

                if (
                    not math.isfinite(result_duration)
                    or result_duration <= 0
                ):
                    raise ValueError(
                        "TTS provider returned an invalid duration"
                    )

            existing = (
                db.query(VoiceSegment)
                .filter(
                    VoiceSegment.project_id == project_id,
                    VoiceSegment.translation_segment_id == translation.id,
                )
                .first()
            )

            if existing is not None:
                old_files.append(existing.audio_path)

                existing.segment_index = translation.segment_index
                existing.speaker_id = speaker_id
                existing.start_time = translation.start_time
                existing.end_time = translation.end_time
                existing.audio_path = str(actual_audio_path)
                existing.duration = duration
                existing.provider = provider_name
                existing.voice_id = voice_id
                existing.sample_rate = sample_rate

                voice_segment = existing

            else:
                voice_segment = VoiceSegment(
                    project_id=project_id,
                    translation_segment_id=translation.id,
                    segment_index=translation.segment_index,
                    speaker_id=speaker_id,
                    start_time=translation.start_time,
                    end_time=translation.end_time,
                    audio_path=str(actual_audio_path),
                    duration=duration,
                    provider=provider_name,
                    voice_id=voice_id,
                    sample_rate=sample_rate,
                )

                db.add(voice_segment)

            generated_segments.append(voice_segment)

            if progress_callback is not None:
                progress_callback(
                    len(generated_segments),
                    len(translations),
                )

        check_cancelled()
        db.commit()

    except Exception:
        db.rollback()

        for path in generated_files:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

        raise

    # Remove replaced files only after successful database commit.
    current_paths = {
        str(segment.audio_path)
        for segment in generated_segments
    }

    for old_path in old_files:
        if old_path and old_path not in current_paths:
            try:
                Path(old_path).unlink(missing_ok=True)
            except OSError:
                pass

    return {
        "project_id": project_id,
        "target_language": target_language,
        "segment_count": len(generated_segments),
        "segments": generated_segments,
    }
