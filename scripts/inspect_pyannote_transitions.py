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

shift = 270 / 16000
classes = np.argmax(prob, axis=1)

regions = [(0.20, 1.90), (5.41, 8.01)]

for start, end in regions:
    first = int(start / shift)
    last = min(len(classes), int(end / shift))

    print(f"\n===== {start:.2f}-{end:.2f}s =====")

    previous = None
    run_start = first

    for i in range(first + 1, last + 1):
        current = int(classes[i]) if i < last else None

        if current != previous and previous is not None:
            avg = prob[run_start:i].mean(axis=0)
            print(
                f"{run_start*shift:.3f}-"
                f"{i*shift:.3f}s "
                f"class={previous} "
                f"confidence={avg[previous]:.3f}"
            )

        if current != previous:
            run_start = i

        previous = current
