import wave
import numpy as np
import onnxruntime as ort

AUDIO = "storage/diarization_test/test-16k.wav"
MODEL = (
    "models/diarization/"
    "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
)

with wave.open(AUDIO, "rb") as wav:
    samples = np.frombuffer(
        wav.readframes(wav.getnframes()),
        dtype="<i2",
    ).astype(np.float32) / 32768.0

samples = samples[:160000]

if len(samples) < 160000:
    samples = np.pad(samples, (0, 160000 - len(samples)))

session = ort.InferenceSession(
    MODEL,
    providers=["CPUExecutionProvider"],
)

output = session.run(
    ["y"],
    {"x": samples.reshape(1, 1, -1)},
)[0][0]

prob = np.exp(output - np.max(output, axis=1, keepdims=True))
prob /= prob.sum(axis=1, keepdims=True)

mapping = [
    (),
    (0,),
    (1,),
    (2,),
    (0, 1),
    (0, 2),
    (1, 2),
]

shift = 270 / 16000

print("===== DECODED SPEAKER ACTIVITY =====")

for start in np.arange(0, 10, 0.25):
    first = int(start / shift)
    last = min(len(prob), int((start + 0.25) / shift))

    if first >= len(prob) or last <= first:
        continue

    scores = prob[first:last].mean(axis=0)
    cls = int(np.argmax(scores))
    active = mapping[cls]

    label = (
        "+".join(f"speaker_slot_{s}" for s in active)
        if active else "NO_ACTIVE_SPEAKER"
    )

    print(
        f"{start:5.2f}-{start+0.25:5.2f}s "
        f"{label:35s} "
        f"confidence={scores[cls]:.3f}"
    )
