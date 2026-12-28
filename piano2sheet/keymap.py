"""Pitch naming and calibration constants.

Key geometry is read from the video itself (see ``keyboard.py``); this module
only holds the pitch-name helpers and the C1..C8 calibration sizes.
"""

from __future__ import annotations

FIRST_MIDI = 24  # C1 in scientific pitch notation (C4 = 60)
OCTAVE_COUNT = 7  # spans between C1..C8

_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi: int) -> str:
    return f"{_NAMES[midi % 12]}{midi // 12 - 1}"
