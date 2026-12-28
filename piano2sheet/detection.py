"""Per-frame detection of lit keys and the hand that is playing each key.

Each lit key is drawn as a coloured bar that covers the key. Bars are often a
few pixels off the exact key boundary, so a key is not decided by how much of
its width is covered (a neighbouring bar can cover most of a black key). Instead
the lit columns are split into runs, and each run is tiled by keys whose edges
match the run's edges within a tolerance.

Bar colour gives the hand: the left hand is drawn blue, the right hand green.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import DetectionParams, Roi
from .keyboard import Key

EDGE_TOLERANCE = 4.0  # px: how far a bar edge may sit from a key edge
MIN_RUN = 4  # px: ignore lit runs narrower than this (noise)
_COLUMN_LIT_FRACTION = 0.5  # a column counts as lit if half of its rows are coloured
# Rows below the black keys: there only bars are visible, never hidden by black keys.
_BAND_TOP, _BAND_BOTTOM = 0.62, 0.92
# Hue (OpenCV scale, 0-179) separating blue (left hand) from green (right hand).
HUE_LEFT_MIN = 75

HAND_NONE, HAND_LEFT, HAND_RIGHT = 0, 1, 2

# Panel strip: falling bars just above the keyboard. The glow that bursts where
# a bar lands sits in the 30 px right above the keys, so the strip stops above it.
PANEL_STRIP_TOP_OFFSET = 70  # px above the keyboard ROI top
PANEL_STRIP_BOTTOM_OFFSET = 30


def _lit_runs(lit_columns: np.ndarray) -> list[tuple[int, int]]:
    """``[start, end)`` runs of consecutive lit columns, ignoring tiny ones."""
    padded = np.concatenate(([False], lit_columns, [False])).astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= MIN_RUN]


def _tile(start: float, end: float, keys: list[Key]) -> list[Key] | None:
    """Keys that exactly tile ``[start, end)`` within the edge tolerance, or None."""
    if abs(start - end) <= EDGE_TOLERANCE:
        return []
    for key in sorted(keys, key=lambda k: abs(k.x0 - start)):
        if abs(key.x0 - start) > EDGE_TOLERANCE or key.x1 <= start + 1:
            continue
        if key.x1 > end + EDGE_TOLERANCE:
            continue
        rest = _tile(key.x1, end, keys)
        if rest is not None:
            return [key, *rest]
    return None


def _nearest_fallback(start: float, end: float, keys: list[Key]) -> list[Key]:
    """Used when a run does not tile cleanly: take the white keys it mostly covers."""
    chosen = []
    for key in keys:
        overlap = min(end, key.x1) - max(start, key.x0)
        if not key.is_black and overlap >= 0.8 * (key.x1 - key.x0):
            chosen.append(key)
    return chosen


def detect_lit(frame: np.ndarray, roi: Roi, keys: list[Key], params: DetectionParams) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lit, hands)`` arrays with one entry per key.

    ``lit`` is a boolean array. ``hands`` is an int array with HAND_LEFT,
    HAND_RIGHT or HAND_NONE, taken from the bar colour.
    """
    crop = frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array(params.hsv_low, dtype=np.uint8),
        np.array(params.hsv_high, dtype=np.uint8),
    )
    band = mask[int(roi.h * _BAND_TOP) : int(roi.h * _BAND_BOTTOM)]
    lit_columns = (band.mean(axis=0) / 255.0) >= _COLUMN_LIT_FRACTION

    lit = np.zeros(len(keys), dtype=bool)
    hands = np.full(len(keys), HAND_NONE, dtype=np.int8)
    index_of = {id(k): i for i, k in enumerate(keys)}
    hue_band = hsv[int(roi.h * _BAND_TOP) : int(roi.h * _BAND_BOTTOM), :, 0]
    colour_band = band > 0

    for run_start, run_end in _lit_runs(lit_columns):
        start = run_start + roi.x
        end = run_end + roi.x
        chosen = _tile(start, end, keys) or _nearest_fallback(start, end, keys)
        for key in chosen:
            i = index_of[id(key)]
            lit[i] = True
            a = int(np.ceil(key.x0)) - roi.x + 1
            b = int(np.floor(key.x1)) - roi.x - 1
            if b > a:
                hues = hue_band[:, a:b][colour_band[:, a:b]]
                if hues.size:
                    hands[i] = HAND_LEFT if np.median(hues) >= HUE_LEFT_MIN else HAND_RIGHT
    return lit, hands


def _key_columns(key: Key, roi_x: int, width: int) -> tuple[int, int] | None:
    a = int(np.ceil(key.x0)) - roi_x + 1
    b = int(np.floor(key.x1)) - roi_x - 1
    return (a, b) if b > a and a >= 0 and b <= width else None


def detect_panel(frame: np.ndarray, roi: Roi, keys: list[Key], params: DetectionParams) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(present, hands)`` from the falling-bar strip above the keyboard.

    Bars in the strip are not covered by keys, so a bar shows its full width.
    """
    y0 = roi.y - PANEL_STRIP_TOP_OFFSET
    y1 = roi.y - PANEL_STRIP_BOTTOM_OFFSET
    if y0 < 0:
        raise ValueError("keyboard ROI is too close to the top of the frame for the panel strip")
    strip = frame[y0:y1, roi.x : roi.x + roi.w]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array(params.hsv_low, dtype=np.uint8),
        np.array(params.hsv_high, dtype=np.uint8),
    )
    lit_columns = (mask.mean(axis=0) / 255.0) >= _COLUMN_LIT_FRACTION

    present = np.zeros(len(keys), dtype=bool)
    hands = np.full(len(keys), HAND_NONE, dtype=np.int8)
    for i, key in enumerate(keys):
        cols = _key_columns(key, roi.x, roi.w)
        if cols is None:
            continue
        a, b = cols
        present[i] = lit_columns[a:b].mean() >= 0.85
        if present[i]:
            hues = hsv[:, a:b, 0][mask[:, a:b] > 0]
            if hues.size:
                hands[i] = HAND_LEFT if np.median(hues) >= HUE_LEFT_MIN else HAND_RIGHT
    return present, hands


def estimate_panel_lead(key_lit: np.ndarray, panel: np.ndarray, default: int = 0) -> int:
    """Frames by which the panel strip leads the key band, measured on this video.

    For notes both detectors see, the key-band onset comes a fixed number of
    frames after the panel onset (the bar must fall from the strip to the keys).
    The median of those lags is used; ``default`` (no shift) if there are too few matches.
    """
    lags: list[int] = []
    for j in range(key_lit.shape[1]):
        key_runs = _runs_of(key_lit[:, j])
        for ps, pe in _runs_of(panel[:, j]):
            for ks, ke in key_runs:
                if ks < pe + 3 and ke > ps - 3:
                    lags.append(ks - ps)
                    break
    if len(lags) < 10:
        return default
    return max(0, int(np.median(lags)))


def _runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    diff = np.diff(padded)
    return [(int(s), int(e)) for s, e in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1))]
