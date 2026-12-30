"""Conservative acoustic profiling for automatic Hindi Piper voice assignment."""

import logging
import wave
from collections import defaultdict

import numpy as np

MALE_VOICE = ("hi-IN-rohan", "Rohan")
FEMALE_VOICE = ("hi-IN-priyamvada", "Priyamvada")

MIN_CONFIDENCE = 0.70


def _read_audio(path: str):
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("Speaker profiling requires mono PCM16 WAV")

        sample_rate = wav.getframerate()
        audio = np.frombuffer(
            wav.readframes(wav.getnframes()),
            dtype=np.int16,
        ).astype(np.float32)

    if sample_rate != 16000:
        raise ValueError("Speaker profiling requires 16 kHz audio")

    return audio / 32768.0, sample_rate


def _estimate_pitch_frames(audio: np.ndarray, sample_rate: int):
    """Estimate voiced-frame pitch using normalized autocorrelation."""
    frame_size = int(sample_rate * 0.040)
    hop_size = int(sample_rate * 0.020)
    min_lag = sample_rate // 350
    max_lag = sample_rate // 75
    pitches = []

    for start in range(0, len(audio) - frame_size + 1, hop_size):
        frame = audio[start:start + frame_size]
        frame = frame - np.mean(frame)

        if np.sqrt(np.mean(frame * frame)) < 0.008:
            continue

        frame = frame * np.hanning(len(frame))
        correlation = np.correlate(frame, frame, mode="full")
        correlation = correlation[len(frame) - 1:]
        zero = correlation[0]

        if zero <= 0:
            continue

        correlation /= zero
        region = correlation[min_lag:max_lag + 1]

        if len(region) == 0:
            continue

        lag = int(np.argmax(region)) + min_lag
        strength = float(correlation[lag])

        if strength < 0.35:
            continue

        pitches.append(sample_rate / lag)

    return pitches



def _estimate_spectral_features(audio: np.ndarray, sample_rate: int):
    """Measure spectral characteristics for diagnostics only."""
    frame_size = int(sample_rate * 0.040)
    hop_size = int(sample_rate * 0.020)
    centroids, rolloffs, low_ratios = [], [], []

    for start in range(0, len(audio) - frame_size + 1, hop_size):
        frame = audio[start:start + frame_size]
        frame = frame - np.mean(frame)
        if np.sqrt(np.mean(frame * frame)) < 0.008:
            continue

        spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame)))) ** 2
        total = float(np.sum(spectrum))
        if total <= 1e-12:
            continue

        frequencies = np.fft.rfftfreq(len(frame), 1.0 / sample_rate)
        centroids.append(float(np.sum(frequencies * spectrum) / total))
        cumulative = np.cumsum(spectrum)
        index = int(np.searchsorted(cumulative, total * 0.85))
        rolloffs.append(float(frequencies[min(index, len(frequencies) - 1)]))
        low_ratios.append(float(np.sum(spectrum[frequencies < 1000]) / total))

    if not centroids:
        return {}

    return {
        "spectral_centroid_hz": round(float(np.median(centroids)), 1),
        "spectral_rolloff85_hz": round(float(np.median(rolloffs)), 1),
        "low_band_energy_ratio": round(float(np.median(low_ratios)), 3),
    }


def _classify_pitch_distribution(pitches):
    """Classify only clearly separated pitch distributions."""
    values = np.asarray(pitches, dtype=np.float32)
    median_pitch = float(np.median(values))

    masculine_ratio = float(np.mean(values <= 155.0))
    feminine_ratio = float(np.mean(values >= 190.0))

    if median_pitch <= 155.0 and masculine_ratio >= 0.75:
        separation = min(1.0, (155.0 - median_pitch) / 45.0)
        confidence = min(0.95, 0.72 + separation * 0.23)
        return "masculine", confidence, median_pitch

    if median_pitch >= 190.0 and feminine_ratio >= 0.75:
        separation = min(1.0, (median_pitch - 190.0) / 45.0)
        confidence = min(0.95, 0.72 + separation * 0.23)
        return "feminine", confidence, median_pitch

    return "uncertain", 0.0, median_pitch


def profile_speakers(audio_path: str, intervals):
    """Return conservative perceived-voice estimates keyed by speaker ID."""
    try:
        audio, sample_rate = _read_audio(audio_path)
    except (wave.Error, OSError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Speaker voice profiling skipped: %s", exc
        )
        return {}

    speaker_audio = defaultdict(list)

    for interval in intervals or []:
        start = max(0, int(float(interval.start) * sample_rate))
        end = min(len(audio), int(float(interval.end) * sample_rate))

        if end - start < int(sample_rate * 0.25):
            continue

        speaker_audio[int(interval.speaker)].append(audio[start:end])

    profiles = {}

    for speaker, chunks in speaker_audio.items():
        pitches = []
        spectral_chunks = []

        for chunk in chunks:
            pitches.extend(_estimate_pitch_frames(chunk, sample_rate))
            features = _estimate_spectral_features(chunk, sample_rate)
            if features:
                spectral_chunks.append(features)

        spectral_profile = {}
        if spectral_chunks:
            for key in (
                "spectral_centroid_hz",
                "spectral_rolloff85_hz",
                "low_band_energy_ratio",
            ):
                spectral_profile[key] = round(
                    float(np.median([item[key] for item in spectral_chunks])),
                    3 if key == "low_band_energy_ratio" else 1,
                )

        if len(pitches) < 8:
            profiles[f"speaker-{speaker}"] = {
                "voice": "uncertain",
                "confidence": 0.0,
                "median_pitch_hz": None,
                "voiced_frames": len(pitches),
                **spectral_profile,
            }
            continue

        voice, confidence, median_pitch = (
            _classify_pitch_distribution(pitches)
        )

        profiles[f"speaker-{speaker}"] = {
            "voice": voice,
            "confidence": round(confidence, 3),
            "median_pitch_hz": round(median_pitch, 1),
            "voiced_frames": len(pitches),
            **spectral_profile,
        }

    return profiles


def get_piper_voice(profile: dict):
    """Map only confident perceived-voice profiles to Piper voices."""
    if profile.get("confidence", 0) < MIN_CONFIDENCE:
        return None

    if profile.get("voice") == "masculine":
        return MALE_VOICE

    if profile.get("voice") == "feminine":
        return FEMALE_VOICE

    return None
