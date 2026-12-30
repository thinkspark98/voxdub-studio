import gc
import argparse
import json
import urllib.request
import wave
from array import array
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.providers.tts.supertonic import _load_sherpa

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "storage/diarization_test/test-16k.wav"
SEGMENTATION = (
    ROOT / "models/diarization/"
    "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
)
EMBEDDING = ROOT / "models/diarization/3dspeaker.onnx"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shift", type=float, default=0.1)
    args = parser.parse_args()

    if not 0 < args.shift <= 1:
        raise ValueError("--shift must be greater than 0 and at most 1")

    print(f"Window shift ratio: {args.shift}")
    for path in (AUDIO, SEGMENTATION, EMBEDDING):
        if not path.is_file():
            raise FileNotFoundError(path)

    sherpa = _load_sherpa()

    print("Loading 16 kHz mono audio...")
    with wave.open(str(AUDIO), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sample_rate != 16000 or channels != 1 or sample_width != 2:
        raise ValueError(
            f"Expected 16 kHz mono 16-bit PCM; got "
            f"{sample_rate} Hz, {channels} channels, {sample_width * 8}-bit"
        )

    pcm = array("h")
    pcm.frombytes(frames)
    samples = [sample / 32768.0 for sample in pcm]
    del pcm, frames
    gc.collect()

    print(f"Audio duration: {len(samples) / sample_rate:.2f}s")
    print("Building diarization configuration...")

    segmentation = sherpa.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(
            model=str(SEGMENTATION),
            window_shift_ratio=args.shift,
        ),
        num_threads=1,
        provider="cpu",
    )

    embedding = sherpa.SpeakerEmbeddingExtractorConfig(
        model=str(EMBEDDING),
        num_threads=1,
        provider="cpu",
    )

    clustering = sherpa.FastClusteringConfig(
        num_clusters=-1,
        threshold=0.5,
        compute_confidence=True,
    )

    config = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=segmentation,
        embedding=embedding,
        clustering=clustering,
        min_duration_on=0.3,
        min_duration_off=0.5,
    )

    print("Creating diarization engine...")
    diarizer = sherpa.OfflineSpeakerDiarization(config)
    print("Engine sample rate:", diarizer.sample_rate)

    print("Running diarization on test audio...")
    result = diarizer.process(samples)
    del samples
    gc.collect()

    print("\n===== DIARIZATION RESULT =====")
    print("Detected speakers:", result.num_speakers)
    print("Detected segments:", result.num_segments)

    ordered = result.sort_by_start_time()

    print("\n===== SPEAKER INTERVALS =====")
    for segment in ordered:
        print(
            f"speaker={segment.speaker} "
            f"start={segment.start:.2f}s "
            f"end={segment.end:.2f}s "
            f"duration={segment.duration:.2f}s "
            f"confidence={segment.confidence:.3f}"
        )


    print("\n===== TRANSCRIPT ALIGNMENT PREVIEW =====")

    project_id = "77f1a2a0-0b01-47f9-8ecd-cf5ba01ce9c0"
    url = f"http://127.0.0.1:8000/api/projects/{project_id}/transcript"
    request = urllib.request.Request(
        url,
        headers={"X-Voxdub-User": "voxdub-local-user"},
    )

    with urllib.request.urlopen(request, timeout=10) as response:
        transcript = json.loads(response.read().decode("utf-8"))

    for item in transcript:
        start = float(item["start_time"])
        end = float(item["end_time"])
        duration = end - start

        overlap_by_speaker = {}

        for diarized in ordered:
            overlap = max(
                0.0,
                min(end, diarized.end) - max(start, diarized.start),
            )
            if overlap <= 0:
                continue

            speaker = int(diarized.speaker)
            data = overlap_by_speaker.setdefault(
                speaker, {"overlap": 0.0, "confidence_sum": 0.0}
            )
            data["overlap"] += overlap
            data["confidence_sum"] += overlap * float(diarized.confidence)

        ranked = sorted(
            overlap_by_speaker.items(),
            key=lambda item: item[1]["overlap"],
            reverse=True,
        )

        if not ranked:
            print(
                f'index={item["segment_index"]} '
                f'{start:.2f}-{end:.2f}s '
                f'NO_SPEAKER_MATCH text={item["text"]}'
            )
            continue

        speaker, best = ranked[0]
        coverage = best["overlap"] / duration if duration > 0 else 0.0
        avg_confidence = (
            best["confidence_sum"] / best["overlap"]
            if best["overlap"] > 0 else 0.0
        )

        second_coverage = (
            ranked[1][1]["overlap"] / duration
            if len(ranked) > 1 and duration > 0 else 0.0
        )

        if coverage < 0.35:
            decision = "LOW_COVERAGE"
        elif coverage - second_coverage < 0.15:
            decision = "AMBIGUOUS"
        else:
            decision = "PROVISIONAL"

        all_coverage = ", ".join(
            f"speaker_{spk}={data['overlap'] / duration:.1%}"
            for spk, data in ranked
        ) if duration > 0 else "unavailable"

        print(
            f'index={item["segment_index"]} '
            f'{start:.2f}-{end:.2f}s '
            f'best=speaker_{speaker} '
            f'coverage={coverage:.1%} '
            f'confidence={avg_confidence:.3f} '
            f'all_speakers=[{all_coverage}] '
            f'status={decision} '
            f'text={item["text"]}'
        )


    print("\n===== SPEAKER GROUP SUMMARY =====")

    for speaker_id in sorted({int(item.speaker) for item in ordered}):
        segments = [item for item in ordered if int(item.speaker) == speaker_id]
        total_duration = sum(float(item.duration) for item in segments)

        print(
            f"speaker_{speaker_id}: "
            f"{len(segments)} intervals, "
            f"{total_duration:.2f}s total speech"
        )

        for item in segments:
            print(
                f"  {item.start:.2f}-{item.end:.2f}s "
                f"confidence={item.confidence:.3f}"
            )
    print("\nDiarization test completed.")


if __name__ == "__main__":
    main()
