import math
import shutil
import subprocess
import uuid
from pathlib import Path

import numpy as np
import torch

from sqlalchemy.orm import Session

from backend.app.core.config import PROJECT_ROOT
from backend.app.models import Export, MediaFile, Preview, Project, VoiceSegment
from backend.app.providers.separation.tiger import TIGERDNRProvider


SAMPLE_RATE = 44100
CHANNELS = 2
RENDER_DIR = PROJECT_ROOT / "storage" / "exports"
PREVIEW_DIR = PROJECT_ROOT / "storage" / "previews"
TEMP_DIR = PROJECT_ROOT / "storage" / "tmp"


def _run(command, *, input_data=None):
    result = subprocess.run(
        command,
        input=input_data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode:
        error = result.stderr.decode("utf-8", errors="replace")[-5000:]
        raise RuntimeError(f"FFmpeg command failed: {error}")
    return result.stdout


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Rendering cancelled because the worker lease was lost")


def _audio_to_tensor(video_path: Path, cancel_event=None):
    _check_cancel(cancel_event)

    raw = _run([
        "ffmpeg", "-v", "error",
        "-i", str(video_path),
        "-map", "0:a:0",
        "-vn",
        "-ac", str(CHANNELS),
        "-ar", str(SAMPLE_RATE),
        "-f", "f32le",
        "pipe:1",
    ])

    samples = np.frombuffer(raw, dtype="<f4").copy()

    if samples.size == 0 or samples.size % CHANNELS:
        raise RuntimeError("Could not extract valid stereo audio from the video")

    audio = samples.reshape(-1, CHANNELS)
    tensor = torch.from_numpy(audio.T.copy()).unsqueeze(0)

    return tensor, len(samples) // CHANNELS / SAMPLE_RATE



def _video_duration(video_path: Path) -> float:
    raw = _run([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]).decode("utf-8", errors="replace").strip()

    for value in raw.splitlines():
        try:
            duration = float(value)
            if duration > 0 and duration == duration and duration != float("inf"):
                return duration
        except ValueError:
            pass

    raw = _run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]).decode("utf-8", errors="replace").strip()

    try:
        duration = float(raw)
    except ValueError as exc:
        raise RuntimeError("Could not determine video duration") from exc

    if duration <= 0 or duration != duration or duration == float("inf"):
        raise RuntimeError("Invalid video duration reported by FFprobe")

    return duration



def _stream_start_time(video_path: Path, selector: str) -> float:
    raw = _run([
        "ffprobe", "-v", "error",
        "-select_streams", selector,
        "-show_entries", "stream=start_time",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]).decode("utf-8", errors="replace").strip()

    try:
        value = float(raw.splitlines()[0])
    except (ValueError, IndexError) as exc:
        raise RuntimeError(
            f"Could not determine {selector} stream start timestamp"
        ) from exc

    if not np.isfinite(value):
        raise RuntimeError(f"Invalid {selector} stream start timestamp")

    return value


def _align_audio_to_video(
    audio: torch.Tensor,
    audio_start: float,
    video_start: float,
    video_duration: float,
) -> torch.Tensor:
    if audio.ndim != 3 or audio.shape[0] != 1 or audio.shape[1] != CHANNELS:
        raise RuntimeError("Invalid audio tensor for synchronization")

    target_samples = round(video_duration * SAMPLE_RATE)
    offset_samples = round((audio_start - video_start) * SAMPLE_RATE)

    aligned = torch.zeros(
        (1, CHANNELS, target_samples),
        dtype=audio.dtype,
        device=audio.device,
    )

    source_start = max(0, -offset_samples)
    destination_start = max(0, offset_samples)

    count = min(
        audio.shape[-1] - source_start,
        target_samples - destination_start,
    )

    if count > 0:
        aligned[
            :, :, destination_start:destination_start + count
        ] = audio[:, :, source_start:source_start + count]

    return aligned


def _write_float_wav(path: Path, audio: torch.Tensor):
    values = (
        audio.detach()
        .to(device="cpu", dtype=torch.float32)
        .squeeze(0)
        .transpose(0, 1)
        .contiguous()
        .numpy()
    )

    if values.ndim != 2 or values.shape[1] != CHANNELS:
        raise RuntimeError("TIGER returned an invalid audio stem")

    _run([
        "ffmpeg", "-v", "error", "-y",
        "-f", "f32le",
        "-ar", str(SAMPLE_RATE),
        "-ac", str(CHANNELS),
        "-i", "pipe:0",
        "-c:a", "pcm_f32le",
        str(path),
    ], input_data=values.astype("<f4", copy=False).tobytes())


def _resolve_audio_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Generated voice audio not found: {path}")

    return path



def _atempo_filter(actual_duration: float, target_duration: float) -> str:
    if (
        not math.isfinite(actual_duration)
        or not math.isfinite(target_duration)
        or actual_duration <= 0
        or target_duration <= 0
    ):
        raise RuntimeError("Invalid voice segment duration")

    # Preserve natural speech pace; limit correction to 10 percent.
    speed = actual_duration / target_duration
    speed = min(1.10, max(0.90, speed))
    return f"atempo={speed:.8f}"



def _build_audio_filter_graph(
    voice_paths,
    video_duration: float,
    video_start: float,
    background_input_index: int,
) -> list[str]:
    """Build a timeline-aligned mix with background and independently delayed voices."""
    if not math.isfinite(video_duration) or video_duration <= 0:
        raise RuntimeError("Invalid video duration")
    if not math.isfinite(video_start):
        raise RuntimeError("Invalid video start time")

    filters = [
        f"[{background_input_index}:a]"
        f"atrim=duration={video_duration:.6f},"
        "asetpts=PTS-STARTPTS[bg]"
    ]
    mix_inputs = ["[bg]"]

    for index, voice, _ in voice_paths:
        input_index = index + 1
        delay_ms = max(0, round(voice.start_time * 1000))
        label = f"voice{index}"
        target_duration = voice.end_time - voice.start_time
        tempo_filter = _atempo_filter(voice.duration, target_duration)

        filters.append(
            f"[{input_index}:a]"
            f"aresample={SAMPLE_RATE},"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"{tempo_filter},"
            f"adelay={delay_ms}|{delay_ms},"
            f"atrim=duration={video_duration:.6f},"
            f"asetpts=PTS-STARTPTS[{label}]"
        )
        mix_inputs.append(f"[{label}]")

    filters.append(
        "".join(mix_inputs)
        + f"amix=inputs={len(mix_inputs)}:"
          "duration=first:normalize=0:dropout_transition=0,"
          "alimiter=limit=0.95,"
          f"asetpts=PTS-STARTPTS+{video_start:.9f}/TB[aout]"
    )
    return filters


def render_project(
    db: Session,
    project: Project,
    media: MediaFile,
    cancel_event=None,
    preview_only: bool = False,
    progress_callback=None,
) -> dict:
    video_path = Path(media.storage_path).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"Uploaded video not found: {video_path}")

    voices = (
        db.query(VoiceSegment)
        .filter(VoiceSegment.project_id == project.id)
        .order_by(VoiceSegment.start_time, VoiceSegment.segment_index)
        .all()
    )

    if not voices:
        raise RuntimeError(
            "No generated Hindi voice segments found. Generate voice audio first."
        )

    for voice in voices:
        if (
            voice.start_time < 0
            or voice.end_time <= voice.start_time
            or voice.duration <= 0
        ):
            raise RuntimeError(
                f"Invalid timing for voice segment {voice.segment_index}"
            )

    output_dir = PREVIEW_DIR if preview_only else RENDER_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    render_id = str(uuid.uuid4())
    work_dir = TEMP_DIR / f"render-{render_id}"
    work_dir.mkdir(parents=True)

    output_path = output_dir / f"{project.id}-{render_id}.mp4"

    def report_progress(value):
        if progress_callback is not None:
            progress_callback(value)

    try:
        _check_cancel(cancel_event)
        report_progress(76)

        video_duration = _video_duration(video_path)
        video_start = _stream_start_time(video_path, "v:0")
        audio_start = _stream_start_time(video_path, "a:0")

        mixture, _audio_duration = _audio_to_tensor(
            video_path,
            cancel_event,
        )

        mixture = _align_audio_to_video(
            mixture,
            audio_start,
            video_start,
            video_duration,
        )

        _check_cancel(cancel_event)

        stems = TIGERDNRProvider().separate_tensor(mixture)

        _check_cancel(cancel_event)

        required_stems = {"dialogue", "effects", "music"}
        if not required_stems.issubset(stems):
            raise RuntimeError("TIGER did not return all required audio stems")

        background_path = work_dir / "background.wav"

        dialogue = stems["dialogue"]
        effects = stems["effects"]
        music = stems["music"]

        for name, stem in (
            ("dialogue", dialogue),
            ("effects", effects),
            ("music", music),
        ):
            if stem.shape != mixture.shape:
                raise RuntimeError(
                    f"TIGER {name} shape does not match original audio"
                )
            if not torch.isfinite(stem).all():
                raise RuntimeError(
                    f"TIGER {name} contains invalid audio values"
                )

        # Rebuild the background from separated effects and music.
        # Do not subtract dialogue from the original mixture.
        background = effects + music

        if not torch.isfinite(background).all():
            raise RuntimeError("Background mixing produced invalid audio values")

        peak = float(background.abs().max().item())
        if peak > 1.0:
            background = background / peak * 0.98

        _write_float_wav(background_path, background)
        report_progress(80)

        del mixture, stems, dialogue, background

        _check_cancel(cancel_event)

        command = ["ffmpeg", "-v", "error", "-y", "-i", str(video_path)]
        voice_paths = []

        for index, voice in enumerate(voices):
            _check_cancel(cancel_event)
            audio_path = _resolve_audio_path(voice.audio_path)
            voice_paths.append((index, voice, audio_path))
            command.extend(["-i", str(audio_path)])

        command.extend(["-i", str(background_path)])

        # The background stem is the first audio input after the video.
        background_input_index = len(voice_paths) + 1

        filters = _build_audio_filter_graph(
            voice_paths,
            video_duration,
            video_start,
            background_input_index,
        )

        report_progress(85)

        command.extend([
            "-filter_complex", ";".join(filters),
            "-map", "0:v:0",
            "-map", "[aout]",
            "-map_metadata", "0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            str(output_path),
        ])

        _check_cancel(cancel_event)
        _run(command)
        _check_cancel(cancel_event)
        report_progress(95)

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg did not produce a valid MP4 export")

        probe = _run([
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,duration",
            "-of", "default=noprint_wrappers=1",
            str(output_path),
        ]).decode("utf-8", errors="replace")

        stream_durations = {}
        current_type = None

        for line in probe.splitlines():
            key, separator, value = line.partition("=")
            if not separator:
                continue
            if key == "codec_type":
                current_type = value.strip()
            elif key == "duration" and current_type:
                try:
                    stream_durations[current_type] = float(value)
                except ValueError:
                    pass

        if "video" not in stream_durations or "audio" not in stream_durations:
            raise RuntimeError(
                "Export is missing a valid video or audio duration"
            )

        for stream_type, duration in stream_durations.items():
            if not np.isfinite(duration) or duration <= 0:
                raise RuntimeError(
                    f"Export has invalid {stream_type} duration"
                )
            if abs(duration - video_duration) > 0.25:
                raise RuntimeError(
                    f"Export {stream_type} duration mismatch: "
                    f"{duration:.3f}s vs video {video_duration:.3f}s"
                )

        if preview_only:
            preview = Preview(
                project_id=project.id,
                storage_path=str(output_path),
                file_size=output_path.stat().st_size,
                duration=video_duration,
                voice_segment_count=len(voices),
                status="ready",
            )
            db.add(preview)
            db.commit()
            db.refresh(preview)

            return {
                "preview_id": preview.id,
                "project_id": project.id,
                "storage_path": preview.storage_path,
                "file_size": preview.file_size,
                "voice_segment_count": len(voices),
                "duration": video_duration,
            }

        export = Export(
            project_id=project.id,
            file_type="mp4",
            storage_path=str(output_path),
            file_size=output_path.stat().st_size,
            status="completed",
        )
        db.add(export)
        db.commit()
        db.refresh(export)

        return {
            "export_id": export.id,
            "project_id": project.id,
            "storage_path": export.storage_path,
            "file_size": export.file_size,
            "voice_segment_count": len(voices),
            "duration": video_duration,
        }

    except Exception:
        db.rollback()
        if output_path.exists():
            output_path.unlink()
        raise

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
