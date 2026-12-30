import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
TEXT = "नमस्ते दोस्तों, आज हम एक नई तकनीक के बारे में जानेंगे।"

MODELS = [
    (
        "rohan",
        ROOT / "models/tts/vits-piper-hi_IN-rohan-medium/hi_IN-rohan-medium.onnx",
        ROOT / "models/tts/vits-piper-hi_IN-rohan-medium/hi_IN-rohan-medium.onnx.json",
    ),
    (
        "pratham",
        ROOT / "models/tts/vits-piper-hi_IN-pratham-medium/hi_IN-pratham-medium.onnx",
        ROOT / "models/tts/vits-piper-hi_IN-pratham-medium/hi_IN-pratham-medium.onnx.json",
    ),
]

def main():
    result = subprocess.run(
        ["espeak-ng", "-q", "--ipa=3", "-v", "hi", TEXT],
        capture_output=True,
        text=True,
        check=True,
    )

    phonemes = " ".join(result.stdout.split())

    for name, model_path, config_path in MODELS:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        mapping = config["phoneme_id_map"]

        ids = list(mapping["^"])

        for symbol in phonemes:
            if symbol not in mapping:
                raise ValueError(f"Unsupported phoneme: {symbol!r}")
            ids.extend(mapping[symbol])
            ids.extend(mapping["_"])

        ids.extend(mapping["$"])

        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        input_ids = np.array([ids], dtype=np.int64)
        lengths = np.array([len(ids)], dtype=np.int64)

        scales = np.array(
            [
                config["inference"]["noise_scale"],
                config["inference"]["length_scale"],
                config["inference"]["noise_w"],
            ],
            dtype=np.float32,
        )

        audio = session.run(
            None,
            {
                "input": input_ids,
                "input_lengths": lengths,
                "scales": scales,
            },
        )[0].squeeze()

        output = ROOT / f"storage/temporary/hindi-{name}-spacing-test.wav"
        audio = np.clip(audio, -1.0, 1.0)
        pcm = (audio * 32767).astype(np.int16)

        with wave.open(str(output), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(config["audio"]["sample_rate"])
            wav.writeframes(pcm.tobytes())

        print(f"\n{name.upper()}: {output}")
        print(f"Duration: {len(audio) / config['audio']['sample_rate']:.2f}s")

if __name__ == "__main__":
    main()
