"""Maps MIDI pitches C1..C8 onto x positions along the piano strip.

Only the eight C-key centres are marked by the user during calibration. The
remaining keys are placed by a standard piano layout inside each octave: white
keys sit at fixed fractions of the octave width and black keys sit on the
boundaries between their neighbouring white keys.
"""

from __future__ import annotations

from dataclasses import dataclass

FIRST_MIDI = 24  # C1 in scientific pitch notation (C4 = 60)
OCTAVE_COUNT = 7  # spans between C1..C8
WHITE_KEYS_PER_OCTAVE = 7

# Centre of each pitch class, in white-key widths, measured from the octave start.
_CENTER_UNITS = {
    0: 0.5, 1: 1.0, 2: 1.5, 3: 2.0, 4: 2.5, 5: 3.5,
    6: 4.0, 7: 4.5, 8: 5.0, 9: 5.5, 10: 6.0, 11: 6.5,
}
_BLACK_PITCH_CLASSES = {1, 3, 6, 8, 10}
_WHITE_HALF_WIDTH = 0.3  # sample box half-width, in white-key widths
_BLACK_HALF_WIDTH = 0.15

_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass(frozen=True)
class Slot:
    """Where to sample one key on the piano strip (frame pixel coordinates)."""

    midi: int
    x: float
    half_width: float


def note_name(midi: int) -> str:
    return f"{_NAMES[midi % 12]}{midi // 12 - 1}"


def build_slots(c_key_x: tuple[float, ...] | list[float]) -> list[Slot]:
    """Return one slot per key from C1 to C8 inclusive (85 slots, MIDI 24..108)."""
    if len(c_key_x) != OCTAVE_COUNT + 1:
        raise ValueError("c_key_x must contain exactly 8 values (C1..C8)")

    slots: list[Slot] = []
    for octave in range(OCTAVE_COUNT):
        c0, c1 = c_key_x[octave], c_key_x[octave + 1]
        white = (c1 - c0) / WHITE_KEYS_PER_OCTAVE
        for pc in range(12):
            x = c0 + (_CENTER_UNITS[pc] - _CENTER_UNITS[0]) * white
            half = (_BLACK_HALF_WIDTH if pc in _BLACK_PITCH_CLASSES else _WHITE_HALF_WIDTH) * white
            slots.append(Slot(FIRST_MIDI + 12 * octave + pc, x, half))

    last_white = (c_key_x[-1] - c_key_x[-2]) / WHITE_KEYS_PER_OCTAVE
    slots.append(Slot(FIRST_MIDI + 12 * OCTAVE_COUNT, c_key_x[-1], _WHITE_HALF_WIDTH * last_white))
    return slots
