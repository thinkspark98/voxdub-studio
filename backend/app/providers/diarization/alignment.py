"""Align diarization intervals with ASR transcript segments."""

from dataclasses import dataclass
import math
from typing import Sequence

from backend.app.providers.diarization.pyannote import (
    DiarizationInterval,
)


MIN_COVERAGE = 0.35
MIN_SEPARATION = 0.15


@dataclass(frozen=True)
class SpeakerAlignment:
    speaker_id: str | None
    status: str
    coverage: float
    second_coverage: float
    confidence: float


def align_speaker(
    start: float,
    end: float,
    intervals: Sequence[DiarizationInterval],
) -> SpeakerAlignment:
    """Find the best speaker overlapping one transcript segment."""

    if (
        not math.isfinite(start)
        or not math.isfinite(end)
        or start < 0
        or end <= start
    ):
        raise ValueError("Invalid transcript segment timestamps")

    duration = end - start
    overlap_by_speaker = {}

    for interval in intervals:
        overlap = max(
            0.0,
            min(end, interval.end) - max(start, interval.start),
        )

        if overlap <= 0:
            continue

        data = overlap_by_speaker.setdefault(
            interval.speaker,
            {
                "overlap": 0.0,
                "confidence_sum": 0.0,
            },
        )

        data["overlap"] += overlap
        data["confidence_sum"] += overlap * interval.confidence

    ranked = sorted(
        overlap_by_speaker.items(),
        key=lambda item: item[1]["overlap"],
        reverse=True,
    )

    if not ranked:
        return SpeakerAlignment(
            speaker_id=None,
            status="NO_MATCH",
            coverage=0.0,
            second_coverage=0.0,
            confidence=0.0,
        )

    speaker, best = ranked[0]

    coverage = best["overlap"] / duration

    confidence = (
        best["confidence_sum"] / best["overlap"]
    )

    second_coverage = (
        ranked[1][1]["overlap"] / duration
        if len(ranked) > 1
        else 0.0
    )

    if coverage < MIN_COVERAGE:
        status = "LOW_COVERAGE"
    elif coverage - second_coverage < MIN_SEPARATION:
        status = "AMBIGUOUS"
    else:
        status = "PROVISIONAL"

    return SpeakerAlignment(
        speaker_id=(
            f"speaker-{speaker}"
            if status == "PROVISIONAL"
            else None
        ),
        status=status,
        coverage=coverage,
        second_coverage=second_coverage,
        confidence=confidence,
    )
