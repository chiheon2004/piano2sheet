"""Reads the exact key layout (white and black key boundaries) from a video frame.

Instead of assuming evenly spaced keys between the calibrated C positions, the
boundaries are measured from an empty keyboard frame:

* white-key separators are thin dark lines in the lower part of the keyboard,
* black keys are dark blocks in the upper part.

The keys are then numbered as a standard 88-key piano (A0 = MIDI 21 .. C8 = 108)
and checked for consistency: the counts must be 52 white and 36 black keys, and
every black key must sit exactly on the boundary between its two white neighbours.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Roi

FIRST_MIDI = 21  # A0
LAST_MIDI = 108  # C8
WHITE_PCS = frozenset({0, 2, 4, 5, 7, 9, 11})
BLACK_PCS = frozenset({1, 3, 6, 8, 10})
WHITE_KEY_COUNT = 52
BLACK_KEY_COUNT = 36
_BLACK_NEIGHBOUR_TOLERANCE = 8.0  # px; drawn black keys sit 0-5px off the exact boundary


class LayoutError(ValueError):
    """The keyboard in the ROI could not be read as an 88-key piano."""


@dataclass(frozen=True)
class Key:
    midi: int
    x0: float  # frame pixel coordinates
    x1: float

    @property
    def is_black(self) -> bool:
        return self.midi % 12 in BLACK_PCS

    @property
    def center(self) -> float:
        return (self.x0 + self.x1) / 2.0


def _separators(profile: np.ndarray) -> list[int]:
    """Indices of the dark separator lines in a brightness profile (merged per line)."""
    threshold = (float(profile.min()) + float(profile.max())) / 2.0
    candidates = [
        i
        for i in range(1, len(profile) - 1)
        if profile[i] < threshold and profile[i] <= profile[i - 1] and profile[i] <= profile[i + 1]
    ]
    lines: list[list[int]] = []
    for i in candidates:
        if lines and i - lines[-1][-1] <= 3:
            lines[-1].append(i)
        else:
            lines.append([i])
    return [round(sum(group) / len(group)) for group in lines]


def _dark_runs(profile: np.ndarray, min_width: int = 5) -> list[tuple[int, int]]:
    """``[start, end)`` index runs where the profile is dark (black keys)."""
    threshold = (float(profile.min()) + float(profile.max())) / 2.0
    dark = profile < threshold
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, is_dark in enumerate(dark):
        if is_dark and start is None:
            start = i
        elif not is_dark and start is not None:
            if i - start >= min_width:
                runs.append((start, i))
            start = None
    if start is not None and len(dark) - start >= min_width:
        runs.append((start, len(dark)))
    return runs


def _midi_lists() -> tuple[list[int], list[int]]:
    all_midi = range(FIRST_MIDI, LAST_MIDI + 1)
    whites = [m for m in all_midi if m % 12 in WHITE_PCS]
    blacks = [m for m in all_midi if m % 12 in BLACK_PCS]
    return whites, blacks


def detect_keys(frame: np.ndarray, roi: Roi) -> list[Key]:
    """Return all 88 keys with their x extents, measured from ``frame`` inside ``roi``.

    ``frame`` should be a frame where no key is lit (e.g. the first frame).
    """
    crop = frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape

    white_profile = gray[int(h * 0.70) : int(h * 0.95)].mean(axis=0)
    black_profile = gray[int(h * 0.10) : int(h * 0.45)].mean(axis=0)

    bounds = [0, *_separators(white_profile), w]
    white_spans = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    black_spans = _dark_runs(black_profile)

    white_midi, black_midi = _midi_lists()
    if len(white_spans) != WHITE_KEY_COUNT or len(black_spans) != BLACK_KEY_COUNT:
        raise LayoutError(
            f"expected {WHITE_KEY_COUNT} white and {BLACK_KEY_COUNT} black keys (88-key piano), "
            f"found {len(white_spans)} white and {len(black_spans)} black. "
            "Make sure the ROI covers the whole keyboard without the panel above it."
        )

    keys = [Key(m, roi.x + a, roi.x + b) for m, (a, b) in zip(white_midi, white_spans)]
    by_midi = {k.midi: k for k in keys}
    for m, (a, b) in zip(black_midi, black_spans):
        key = Key(m, roi.x + a, roi.x + b)
        left = by_midi.get(m - 1)
        right = by_midi.get(m + 1)
        if left is None or right is None:
            raise LayoutError(f"black key MIDI {m} has no white neighbours")
        if abs(left.x1 - key.center) > _BLACK_NEIGHBOUR_TOLERANCE:
            raise LayoutError("black keys do not line up with the white key boundaries")
        keys.append(key)
    return sorted(keys, key=lambda k: k.midi)


def c_anchor_error(keys: list[Key], c_key_x: tuple[float, ...]) -> float:
    """Largest distance (px) between a calibrated C click and the detected C key centre."""
    centres = {k.midi: k.center for k in keys}
    errors = []
    for i, x in enumerate(c_key_x):
        midi = 24 + 12 * i  # C1..C8
        if midi in centres:
            errors.append(abs(centres[midi] - x))
    return max(errors) if errors else 0.0
