"""Plain data types shared between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NoteEvent:
    """A detected key press. Times are in seconds from the start of the video."""

    midi: int
    start: float
    end: float


@dataclass(frozen=True)
class QNote:
    """A quantized note. ``start`` and ``duration`` are in sixteenth notes."""

    midi: int
    start: int
    duration: int
