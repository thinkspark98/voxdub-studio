import wave

import numpy as np

from backend.app.providers.diarization.pyannote import DiarizationInterval
from backend.app.services.speaker_voice_assignment import (
    profile_speakers,
    get_piper_voice,
)


def make_test_wav(path, frequency):
    sample_rate = 16000
    duration = 1.5
    t = np.arange(int(sample_rate * duration)) / sample_rate
    audio = 0.35 * np.sin(2 * np.pi * frequency * t)
    pcm = (audio * 32767).astype(np.int16)

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def test_masculine_voice_gets_rohan(tmp_path):
    audio = tmp_path / "male.wav"
    make_test_wav(audio, 120)

    profiles = profile_speakers(
        str(audio),
        [DiarizationInterval(0, 0.0, 1.5, 0.95)],
    )

    assert profiles["speaker-0"]["voice"] == "masculine"
    assert get_piper_voice(profiles["speaker-0"])[0] == "hi-IN-rohan"


def test_feminine_voice_gets_priyamvada(tmp_path):
    audio = tmp_path / "female.wav"
    make_test_wav(audio, 230)

    profiles = profile_speakers(
        str(audio),
        [DiarizationInterval(1, 0.0, 1.5, 0.95)],
    )

    assert profiles["speaker-1"]["voice"] == "feminine"
    assert get_piper_voice(profiles["speaker-1"])[0] == "hi-IN-priyamvada"


def test_uncertain_voice_is_not_auto_assigned(tmp_path):
    audio = tmp_path / "uncertain.wav"
    make_test_wav(audio, 170)

    profiles = profile_speakers(
        str(audio),
        [DiarizationInterval(0, 0.0, 1.5, 0.95)],
    )

    assert profiles["speaker-0"]["voice"] == "uncertain"
    assert get_piper_voice(profiles["speaker-0"]) is None
