from pathlib import Path

from backend.app.providers.tts.piper import PiperTTSProvider


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "storage/temporary/piper-pratham-provider-test.wav"

TEXT = (
    "नमस्ते दोस्तों, आज हम एक नई तकनीक के बारे में जानेंगे। "
    "यह तकनीक वीडियो को हिंदी में डब करने में मदद करती है।"
)


def main():
    provider = PiperTTSProvider(voice_id="hi-IN-pratham")

    result = provider.synthesize(
        text=TEXT,
        output_path=str(OUTPUT),
        language="hi-IN",
    )

    print("Voice:", result.voice_id)
    print("Audio:", result.audio_path)
    print("Duration:", result.duration)
    print("File exists:", OUTPUT.is_file())


if __name__ == "__main__":
    main()
