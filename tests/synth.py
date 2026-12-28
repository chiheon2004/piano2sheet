"""Synthetic 88-key keyboard renderer used by the tests.

Geometry matches what ``piano2sheet.keyboard`` expects: 52 white keys of equal
width separated by thin dark lines, and black keys drawn over the upper part.
Lit keys are drawn as coloured bars over the lower part of the keyboard.
"""

from __future__ import annotations

import numpy as np

from piano2sheet.config import Roi
from piano2sheet.keyboard import BLACK_PCS, FIRST_MIDI, LAST_MIDI, WHITE_PCS

WHITE_W = 24
BLACK_W = 14
KEYBOARD_H = 160
PANEL_H = 80  # falling-bar panel above the keyboard
ROI = Roi(0, PANEL_H, 52 * WHITE_W, KEYBOARD_H)
FRAME_W = ROI.w
FRAME_H = PANEL_H + KEYBOARD_H

_WHITE = (250, 250, 245)
_SEPARATOR = (60, 60, 60)
_BLACK = (20, 20, 20)
_BG = (40, 40, 40)
_BAR_RIGHT = (0, 0, 255)  # BGR red -> green-ish in tests is not needed; hue ~0 counts as right hand
_BAR_LEFT = (255, 120, 40)  # BGR blue: hue ~110 on OpenCV scale, like the real left-hand bars


def white_midi() -> list[int]:
    return [m for m in range(FIRST_MIDI, LAST_MIDI + 1) if m % 12 in WHITE_PCS]


def black_midi() -> list[int]:
    return [m for m in range(FIRST_MIDI, LAST_MIDI + 1) if m % 12 in BLACK_PCS]


def key_spans() -> list[tuple[int, int, int, bool]]:
    """(midi, x0, x1, is_black) for every key, in the synthetic frame."""
    whites = white_midi()
    spans: list[tuple[int, int, int, bool]] = []
    for i, m in enumerate(whites):
        spans.append((m, i * WHITE_W, (i + 1) * WHITE_W, False))
    for i, m in enumerate(whites[:-1]):
        nxt = whites[i + 1]
        if nxt - m == 2:  # a black key sits between these two whites
            b = (i + 1) * WHITE_W
            spans.append((m + 1, b - BLACK_W // 2, b + BLACK_W // 2, True))
    return sorted(spans)


def draw_frame(lit_midis: set[int], left: frozenset[int] = frozenset()) -> np.ndarray:
    frame = np.full((FRAME_H, FRAME_W, 3), _BG, np.uint8)
    kb = frame[PANEL_H:]  # keyboard band
    for i in range(52):
        x0 = i * WHITE_W
        kb[:, x0 : x0 + WHITE_W] = _WHITE
        kb[:, x0] = _SEPARATOR
    for midi, x0, x1, is_black in key_spans():
        if is_black:
            kb[: int(KEYBOARD_H * 0.6), x0:x1] = _BLACK
    y0, y1 = int(KEYBOARD_H * 0.62), int(KEYBOARD_H * 0.92)
    # falling bars in the panel (no keys in front of them); same colour as on the keys
    p0, p1 = PANEL_H - 70, PANEL_H - 30
    for midi, x0, x1, _ in key_spans():
        if midi in lit_midis:
            colour = _BAR_LEFT if midi in left else _BAR_RIGHT
            kb[y0:y1, x0:x1] = colour
            frame[p0:p1, x0:x1] = colour
    return frame


def c_key_centres() -> tuple[float, ...]:
    """Centres of C1..C8, matching the calibration clicks."""
    centres = {m: (x0 + x1) / 2 for m, x0, x1, _ in key_spans()}
    return tuple(centres[24 + 12 * i] for i in range(8))
