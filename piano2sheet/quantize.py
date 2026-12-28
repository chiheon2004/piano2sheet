"""Tempo estimation and 16th-note quantization."""

from __future__ import annotations

import numpy as np

from .models import NoteEvent, QNote

SIXTEENTHS_PER_BEAT = 4
_FIT_THRESHOLD = 0.9  # share of onsets that must land on the grid
_FIT_TOLERANCE = 0.2  # in sixteenths
_TYPICAL_BPM = 100.0


def _sixteenth_seconds(bpm: float) -> float:
    return 60.0 / bpm / SIXTEENTHS_PER_BEAT


def estimate_bpm(onsets: list[float], lo: float = 60.0, hi: float = 180.0, step: float = 0.5) -> float:
    """Heuristic tempo guess from note onsets.

    For each candidate tempo, measure how many onsets fall on its 16th-note grid.
    Among tempos that fit (>= 90% of onsets) the one closest to ~100 BPM is chosen,
    because on-beat-only material fits several multiples equally well. If nothing
    fits, the best-scoring tempo is returned. Pass --bpm when this is wrong.
    """
    if len(onsets) < 2:
        raise ValueError("need at least two notes to estimate tempo; pass --bpm instead")

    t = np.asarray(onsets, dtype=float) - min(onsets)
    candidates = np.arange(lo, hi + step, step)
    scores = np.empty(len(candidates))
    for i, bpm in enumerate(candidates):
        pos = t / _sixteenth_seconds(bpm)
        scores[i] = np.mean(np.abs(pos - np.round(pos)) < _FIT_TOLERANCE)

    fitting = candidates[scores >= _FIT_THRESHOLD]
    if fitting.size:
        return float(fitting[np.argmin(np.abs(fitting - _TYPICAL_BPM))])
    return float(candidates[np.argmax(scores)])


def quantize(notes: list[NoteEvent], bpm: float, origin: float) -> list[QNote]:
    """Snap note times to a 16th-note grid anchored at ``origin`` seconds."""
    unit = _sixteenth_seconds(bpm)
    quantized: list[QNote] = []
    for note in notes:
        start = round((note.start - origin) / unit)
        end = round((note.end - origin) / unit)
        quantized.append(QNote(note.midi, start, max(1, end - start), note.hand))
    return quantized
