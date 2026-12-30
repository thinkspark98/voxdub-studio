import wave
import numpy as np
from pathlib import Path

from backend.app.providers.tts.supertonic import _load_sherpa

AUDIO = Path("storage/diarization_test/test-16k.wav")
MODEL = Path("models/vad/silero/silero_vad.onnx")

with wave.open(str(AUDIO), "rb") as wav:
    assert wav.getframerate() == 16000
    assert wav.getnchannels() == 1
    assert wav.getsampwidth() == 2

    samples = np.frombuffer(
        wav.readframes(wav.getnframes()),
        dtype="<i2",
    ).astype(np.float32) / 32768.0

sherpa = _load_sherpa()

config = sherpa.VadModelConfig()
config.silero_vad.model = str(MODEL.resolve())
config.sample_rate = 16000
config.num_threads = 1
config.provider = "cpu"

vad = sherpa.VoiceActivityDetector(
    config,
    buffer_size_in_seconds=30,
)

segments = []
window = config.silero_vad.window_size

def collect():
    while not vad.empty():
        segment = vad.front
        start = segment.start / 16000
        end = start + len(segment.samples) / 16000
        segments.append((start, end))
        vad.pop()

print("Audio samples:", len(samples))
print("VAD window:", window)

for pos in range(0, len(samples), window):
    chunk = samples[pos:pos + window]
    if len(chunk) < window:
        break

    vad.accept_waveform(chunk)
    collect()

vad.flush()
collect()

print("\n===== STREAMING SILERO RESULT =====")
print("Detected segments:", len(segments))

for i, (start, end) in enumerate(segments):
    print(
        f"{i+1:02d}. {start:.2f}-{end:.2f}s "
        f"duration={end-start:.2f}s"
    )

print(
    "Total speech:",
    f"{sum(e-s for s, e in segments):.2f}s"
)
