import ctypes
import os
import time
import wave
from pathlib import Path
from array import array

# Load Android native libraries
ctypes.CDLL(
    ".venv/lib/python3.14/site-packages/sherpa_onnx/lib/libonnxruntime.so",
    mode=ctypes.RTLD_GLOBAL,
)
ctypes.CDLL(
    os.path.join(os.environ["PREFIX"], "lib/libc++_shared.so"),
    mode=ctypes.RTLD_GLOBAL,
)

import sherpa_onnx

MODEL = Path(
    "models/tts/supertonic3/"
    "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
)

config = sherpa_onnx.OfflineTtsConfig(
    model=sherpa_onnx.OfflineTtsModelConfig(
        supertonic=sherpa_onnx.OfflineTtsSupertonicModelConfig(
            duration_predictor=str(MODEL / "duration_predictor.int8.onnx"),
            text_encoder=str(MODEL / "text_encoder.int8.onnx"),
            vector_estimator=str(MODEL / "vector_estimator.int8.onnx"),
            vocoder=str(MODEL / "vocoder.int8.onnx"),
            tts_json=str(MODEL / "tts.json"),
            unicode_indexer=str(MODEL / "unicode_indexer.bin"),
            voice_style=str(MODEL / "voice.bin"),
        ),
        num_threads=2,
        debug=False,
    ),
)

if not config.validate():
    raise RuntimeError("Supertonic configuration validation failed")

print("Loading Supertonic 3 INT8...")
start = time.time()
tts = sherpa_onnx.OfflineTts(config)
print(f"Model loaded in {time.time() - start:.2f} seconds")
print("Available speakers:", tts.num_speakers)

text = (
    "नमस्ते दोस्तों! आज हम एक ऐसी तकनीक के बारे में जानेंगे "
    "जो वीडियो को हिंदी में डब कर सकती है। "
    "तो चलिए, शुरू करते हैं!"
)

for sid in range(10):
    generation = sherpa_onnx.GenerationConfig()
    generation.sid = sid
    generation.num_steps = 8
    generation.speed = 0.90
    generation.extra["lang"] = "hi"

    print(f"\nGenerating speaker {sid}...")
    start = time.time()
    audio = tts.generate(text, generation)
    elapsed = time.time() - start

    if not len(audio.samples):
        raise RuntimeError(f"No audio generated for speaker {sid}")

    samples = array(
        "h",
        (
            max(-32768, min(32767, int(float(x) * 32767)))
            for x in audio.samples
        ),
    )

    if samples.itemsize != 2:
        raise RuntimeError("Unexpected PCM sample size")

    output = f"storage/temporary/supertonic-hi-speaker-{sid}.wav"
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(audio.sample_rate)
        wav.writeframes(samples.tobytes())

    duration = len(audio.samples) / audio.sample_rate
    print(f"Saved: {output}")
    print(f"Sample rate: {audio.sample_rate}")
    print(f"Audio duration: {duration:.2f}s")
    print(f"Generation time: {elapsed:.2f}s")

print("\nHindi voice tests completed.")
