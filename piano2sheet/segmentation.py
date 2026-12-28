"""Turns per-frame lit/unlit flags into note onsets and offsets.

Each key's lit/unlit timeline is cut exactly at its colour changes: a note starts
on the first lit frame and ends on the first unlit frame. The optional filters
default to off, so repeated notes separated by even one unlit frame stay separate.
  1. drop lit blips shorter than ``min_on_ms`` (at least one frame),
  2. bridge unlit gaps shorter than ``min_gap_ms`` (off by default),
  3. drop resulting notes shorter than ``min_note_ms`` (off by default).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detection import HAND_LEFT, HAND_RIGHT
from .keyboard import Key
from .models import NoteEvent


@dataclass(frozen=True)
class SegmentParams:
    min_on_ms: float = 0.0
    min_gap_ms: float = 0.0
    min_note_ms: float = 0.0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``[start, end)`` index pairs of consecutive True values."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _ms_to_frames(ms: float, fps: float) -> int:
    return max(0, round(ms * fps / 1000.0))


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
    panel: np.ndarray | None = None,
    panel_hands: np.ndarray | None = None,
    panel_lead: int = 0,
) -> list[NoteEvent]:
    """Convert ``(frames, keys)`` matrices into time-stamped note events.

    ``mask``/``hands`` come from the keyboard band and are cut exactly at colour
    changes. ``panel`` (optional) comes from the falling-bar strip: its runs are
    shifted by ``panel_lead`` frames and added only where the keyboard band has
    no activity for that key. This recovers notes the keyboard band misses without
    merging separate strikes.
    """
    if mask.ndim != 2 or mask.shape[1] != len(keys):
        raise ValueError("mask must have shape (frames, len(keys))")

    min_on = max(1, _ms_to_frames(params.min_on_ms, fps))  # at least one frame
    min_gap = _ms_to_frames(params.min_gap_ms, fps)
    min_note = _ms_to_frames(params.min_note_ms, fps)

    notes: list[NoteEvent] = []
    for j, key in enumerate(keys):
        key_segments = segment_column(mask[:, j], min_on, min_gap, min_note)
        for start, end in key_segments:
            hand = _majority_hand(hands[start:end, j]) if hands is not None else None
            notes.append(NoteEvent(key.midi, start / fps, end / fps, hand))

        if panel is None:
            continue
        for ps, pe in _runs(panel[:, j]):
            start, end = ps + panel_lead, pe + panel_lead
            if pe - ps < min_on or end - start < min_note:
                continue
            if any(ks < end + 3 and ke > start - 3 for ks, ke in key_segments):
                continue  # already reported by the keyboard band
            hand = _majority_hand(panel_hands[ps:pe, j]) if panel_hands is not None else None
            notes.append(NoteEvent(key.midi, start / fps, end / fps, hand))

    notes.sort(key=lambda n: (n.start, n.midi))
    return notes

