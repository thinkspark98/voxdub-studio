import os
from pathlib import Path

WHISPER_EXECUTABLE = os.getenv(
    "VOXDUB_WHISPER_EXECUTABLE",
    str(Path.home() / "whisper.cpp" / "build" / "bin" / "whisper-cli"),
)

WHISPER_MODEL_PATH = os.getenv(
    "VOXDUB_WHISPER_MODEL",
    str(Path.home() / "whisper.cpp" / "models" / "ggml-tiny.bin"),
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

PIPER_MODELS = {
    "hi-IN-rohan": {
        "model": PROJECT_ROOT / "models/tts/vits-piper-hi_IN-rohan-medium/hi_IN-rohan-medium.onnx",
        "config": PROJECT_ROOT / "models/tts/vits-piper-hi_IN-rohan-medium/hi_IN-rohan-medium.onnx.json",
    },
    "hi-IN-pratham": {
        "model": PROJECT_ROOT / "models/tts/vits-piper-hi_IN-pratham-medium/hi_IN-pratham-medium.onnx",
        "config": PROJECT_ROOT / "models/tts/vits-piper-hi_IN-pratham-medium/hi_IN-pratham-medium.onnx.json",
    },
    "hi-IN-priyamvada": {
        "model": PROJECT_ROOT / "models/tts/vits-piper-hi_IN-priyamvada-medium/hi_IN-priyamvada-medium.onnx",
        "config": PROJECT_ROOT / "models/tts/vits-piper-hi_IN-priyamvada-medium/hi_IN-priyamvada-medium.onnx.json",
    },
}

PIPER_ESPEAK_EXECUTABLE = os.getenv(
    "VOXDUB_ESPEAK_EXECUTABLE",
    "espeak-ng",
)
