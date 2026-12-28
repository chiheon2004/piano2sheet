"""Turns per-frame lit/unlit flags into note onsets and offsets.

Chatter removal works in three passes per key:
  1. drop lit blips shorter than ``min_on_ms`` (sensor/compression noise),
  2. bridge unlit gaps shorter than ``min_gap_ms`` (a flickering glow is one press),
  3. drop resulting notes shorter than ``min_note_ms``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detection import HAND_LEFT, HAND_RIGHT
from .keyboard import Key
from .models import NoteEvent


@dataclass(frozen=True)
class SegmentParams:
    min_on_ms: float = 30.0
    min_gap_ms: float = 60.0
    min_note_ms: float = 60.0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``[start, end)`` index pairs of consecutive True values."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _ms_to_frames(ms: float, fps: float) -> int:
    return max(1, round(ms * fps / 1000.0))


def segment_column(column: np.ndarray, min_on: int, min_gap: int, min_note: int) -> list[tuple[int, int]]:
    """Return cleaned ``[start, end)`` frame ranges for one key."""
    runs = [r for r in _runs(column) if r[1] - r[0] >= min_on]

    merged: list[tuple[int, int]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    return [r for r in merged if r[1] - r[0] >= min_note]


def _majority_hand(hands: np.ndarray) -> str | None:
    """Most frequent hand over a note's frames; None if the colour was never clear."""
    left = int(np.count_nonzero(hands == HAND_LEFT))
    right = int(np.count_nonzero(hands == HAND_RIGHT))
    if left == right == 0:
        return None
    return "L" if left >= right else "R"


def detect_notes(
    mask: np.ndarray,
    keys: list[Key],
    fps: float,
    params: SegmentParams,
    hands: np.ndarray | None = None,
) -> list[NoteEvent]:
    """Convert ``(frames, keys)`` lit and hand matrices into time-stamped note events."""
    if mask.ndim != 2 or mask.shape[1] != len(keys):
        raise ValueError("mask must have shape (frames, len(keys))")

    min_on = _ms_to_frames(params.min_on_ms, fps)
    min_gap = _ms_to_frames(params.min_gap_ms, fps)
    min_note = _ms_to_frames(params.min_note_ms, fps)

    notes: list[NoteEvent] = []
    for j, key in enumerate(keys):
        for start, end in segment_column(mask[:, j], min_on, min_gap, min_note):
            hand = _majority_hand(hands[start:end, j]) if hands is not None else None
            notes.append(NoteEvent(key.midi, start / fps, end / fps, hand))
    notes.sort(key=lambda n: (n.start, n.midi))
    return notes
