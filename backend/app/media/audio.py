import subprocess
from pathlib import Path


def extract_audio(
    video_path: str,
    output_path: str,
    sample_rate: int = 16000,
) -> str:
    source = Path(video_path).resolve()
    destination = Path(output_path).resolve()

    if not source.is_file():
        raise FileNotFoundError(
            f"Video file not found: {source}"
        )

    if sample_rate < 8000 or sample_rate > 48000:
        raise ValueError("Invalid audio sample rate")

    if source == destination:
        raise ValueError("Input and output paths must differ")

    if destination.suffix.lower() != ".wav":
        raise ValueError("Output audio must use WAV format")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        "ffmpeg",
        "-y",
        "-i", str(source),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(destination),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"Audio extraction failed: {exc.stderr[-2000:]}"
        ) from exc

    if not destination.is_file() or destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError("FFmpeg produced an empty audio file")

    return str(destination)
