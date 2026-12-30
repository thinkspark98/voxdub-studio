import pytest

from backend.app.providers.diarization.pyannote import (
    DiarizationInterval,
)
from backend.app.providers.diarization.alignment import (
    align_speaker,
)


def test_selects_speaker_with_best_overlap():
    intervals = [
        DiarizationInterval(0, 0.0, 0.6, 0.8),
        DiarizationInterval(1, 0.7, 0.9, 0.9),
    ]

    result = align_speaker(0.0, 1.0, intervals)

    assert result.speaker_id == "speaker-0"
    assert result.status == "PROVISIONAL"
    assert result.coverage == pytest.approx(0.6)
    assert result.second_coverage == pytest.approx(0.2)
    assert result.confidence == pytest.approx(0.8)


def test_returns_no_match_without_overlap():
    intervals = [
        DiarizationInterval(0, 2.0, 3.0, 0.8),
    ]

    result = align_speaker(0.0, 1.0, intervals)

    assert result.speaker_id is None
    assert result.status == "NO_MATCH"
    assert result.coverage == 0.0


def test_rejects_low_coverage():
    intervals = [
        DiarizationInterval(0, 0.1, 0.3, 0.8),
    ]

    result = align_speaker(0.0, 1.0, intervals)

    assert result.speaker_id is None
    assert result.status == "LOW_COVERAGE"


def test_rejects_ambiguous_speaker_overlap():
    intervals = [
        DiarizationInterval(0, 0.0, 0.6, 0.8),
        DiarizationInterval(1, 0.4, 1.0, 0.9),
    ]

    result = align_speaker(0.0, 1.0, intervals)

    assert result.speaker_id is None
    assert result.status == "AMBIGUOUS"
    assert result.coverage == pytest.approx(0.6)
    assert result.second_coverage == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (-1.0, 1.0),
        (1.0, 1.0),
        (2.0, 1.0),
        (float("nan"), 1.0),
        (0.0, float("inf")),
    ],
)
def test_rejects_invalid_timestamps(start, end):
    with pytest.raises(ValueError):
        align_speaker(start, end, [])
