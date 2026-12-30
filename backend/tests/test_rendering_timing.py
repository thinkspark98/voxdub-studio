import math
import pytest
from types import SimpleNamespace
from backend.app.services.rendering import _atempo_filter, _build_audio_filter_graph

def test_normal_speed():
    assert _atempo_filter(4, 4) == "atempo=1.00000000"

def test_speed_up_is_limited():
    assert _atempo_filter(8, 4) == "atempo=1.10000000"

def test_slow_down_is_limited():
    assert _atempo_filter(2, 4) == "atempo=0.90000000"

@pytest.mark.parametrize("actual,target", [
    (0, 2), (-1, 2), (2, 0), (2, -1), (math.inf, 2), (2, math.nan)
])
def test_invalid_durations(actual, target):
    with pytest.raises(RuntimeError, match="Invalid voice segment duration"):
        _atempo_filter(actual, target)


def test_ffmpeg_overlapping_voices_preserve_background(tmp_path):
    import shutil
    import subprocess
    import wave

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is not installed")

    output = tmp_path / "overlap_mix.wav"
    command = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=110:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=660:duration=1",
        "-filter_complex",
        "[0:a]aformat=sample_fmts=fltp:channel_layouts=stereo[bg];"
        "[1:a]adelay=0|0[v1];"
        "[2:a]adelay=500|500[v2];"
        "[bg][v1][v2]amix=inputs=3:duration=first:"
        "normalize=0:dropout_transition=0,"
        "alimiter=limit=0.95[aout]",
        "-map", "[aout]", "-t", "2",
        "-c:a", "pcm_s16le", str(output),
    ]
    subprocess.run(command, check=True, capture_output=True)

    with wave.open(str(output), "rb") as audio:
        rate = audio.getframerate()
        assert audio.getnframes() / rate == pytest.approx(2, abs=0.03)

        def rms(start, end):
            import array
            audio.setpos(int(start * rate))
            frames = audio.readframes(int((end - start) * rate))
            samples = array.array("h", frames)
            return (sum(x * x for x in samples) / len(samples)) ** 0.5

        background_only = rms(1.65, 1.90)
        overlapping = rms(0.65, 0.90)

    assert background_only > 100
    assert overlapping > background_only * 1.15


def test_audio_graph_preserves_background_and_video_timeline():
    graph = _build_audio_filter_graph([], 12.0, 1.25, 1)
    joined = ";".join(graph)
    assert "[1:a]" in joined
    assert "amix=inputs=1" in joined
    assert "atrim=duration=12.000000" in joined
    assert "PTS-STARTPTS+1.250000000/TB[aout]" in joined


def test_audio_graph_keeps_overlapping_voices_synchronized():
    voices = [
        (0, SimpleNamespace(start_time=2.0, end_time=4.0, duration=2.0), "a.wav"),
        (1, SimpleNamespace(start_time=2.5, end_time=4.5, duration=2.0), "b.wav"),
    ]
    graph = _build_audio_filter_graph(voices, 10.0, 0.0, 3)
    joined = ";".join(graph)
    assert "adelay=2000|2000" in joined
    assert "adelay=2500|2500" in joined
    assert "amix=inputs=3" in joined


def test_audio_graph_rejects_invalid_video_duration():
    with pytest.raises(RuntimeError, match="Invalid video duration"):
        _build_audio_filter_graph([], 0, 0, 1)


def test_real_ffmpeg_mp4_preview_synchronization(tmp_path):
    import json
    import shutil
    import subprocess
    from types import SimpleNamespace

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("FFmpeg and FFprobe are required")

    video = tmp_path / "source.mp4"
    voice_a = tmp_path / "voice_a.wav"
    voice_b = tmp_path / "voice_b.wav"
    background = tmp_path / "background.wav"
    output = tmp_path / "preview.mp4"

    def run(*args):
        subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", *map(str, args)],
            check=True,
            capture_output=True,
        )

    run(
        "-f", "lavfi", "-i",
        "color=c=black:s=320x240:r=24:d=6",
        "-t", "6", "-an", "-c:v", "mpeg4", "-q:v", "5", video,
    )

    for path, frequency, duration in (
        (voice_a, 440, 2),
        (voice_b, 660, 2),
        (background, 110, 6),
    ):
        run(
            "-f", "lavfi", "-i",
            f"sine=frequency={frequency}:duration={duration}",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", path,
        )

    voices = [
        (0, SimpleNamespace(start_time=2.0, end_time=4.0, duration=2.0), str(voice_a)),
        (1, SimpleNamespace(start_time=2.5, end_time=4.5, duration=2.0), str(voice_b)),
    ]
    graph = _build_audio_filter_graph(voices, 6.0, 0.0, 3)

    run(
        "-i", video,
        "-i", voice_a,
        "-i", voice_b,
        "-i", background,
        "-filter_complex", ";".join(graph),
        "-map", "0:v:0",
        "-map", "[aout]",
        "-t", "6",
        "-c:v", "copy",
        "-c:a", "aac",
        "-movflags", "+faststart",
        output,
    )

    probe = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,duration",
            "-of", "json", str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    info = json.loads(probe.stdout)
    assert output.exists() and output.stat().st_size > 0
    assert abs(float(info["format"]["duration"]) - 6.0) < 0.35

    streams = {item["codec_type"]: float(item["duration"])
               for item in info["streams"] if "duration" in item}
    assert "video" in streams
    assert "audio" in streams
    assert abs(streams["video"] - streams["audio"]) < 0.35
