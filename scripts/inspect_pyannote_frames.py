import wave
import numpy as np
import onnxruntime as ort

AUDIO = "storage/diarization_test/test-16k.wav"
MODEL = (
    "models/diarization/"
    "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
)

with wave.open(AUDIO, "rb") as wav:
    assert wav.getframerate() == 16000
    assert wav.getnchannels() == 1
    samples = np.frombuffer(
        wav.readframes(wav.getnframes()),
        dtype="<i2",
    ).astype(np.float32) / 32768.0

# Inspect the first 10-second model window.
window_size = 160000
audio = samples[:window_size]

if len(audio) < window_size:
    audio = np.pad(audio, (0, window_size - len(audio)))

session = ort.InferenceSession(
    MODEL,
    providers=["CPUExecutionProvider"],
)

output = session.run(
    ["y"],
    {"x": audio.reshape(1, 1, -1)},
)[0][0]

# Model outputs log probabilities.
scores = np.exp(output - np.max(output, axis=1, keepdims=True))
scores /= scores.sum(axis=1, keepdims=True)

frame_shift = 270 / 16000

print("Output shape:", output.shape)
print("Frame shift:", frame_shift)
print("\n===== CLASS PROBABILITIES BY REGION =====")

regions = [
    (0.20, 1.90),
    (5.41, 8.01),
]

for start, end in regions:
    first = max(0, int(start / frame_shift))
    last = min(len(scores), int(end / frame_shift))

    region_scores = scores[first:last]
    print(f"\nRegion {start:.2f}-{end:.2f}s")

    for class_id, probability in enumerate(
        region_scores.mean(axis=0)
    ):
        print(f"class_{class_id}: {probability:.4f}")

print("\n===== DOMINANT CLASS EVERY 0.25 SECONDS =====")

for start in np.arange(0, 10, 0.25):
    first = int(start / frame_shift)
    last = min(len(scores), int((start + 0.25) / frame_shift))

    if first >= len(scores) or last <= first:
        continue

    mean_scores = scores[first:last].mean(axis=0)
    top = int(np.argmax(mean_scores))

    print(
        f"{start:5.2f}-{start+0.25:5.2f}s "
        f"class={top} "
        f"probability={mean_scores[top]:.3f}"
    )
