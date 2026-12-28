"""Per-frame colour-mask detection of lit keys inside the piano strip."""

from __future__ import annotations

import cv2
import numpy as np

from .config import DetectionParams, Roi
from .keymap import Slot


def lit_levels(frame: np.ndarray, roi: Roi, slots: list[Slot], params: DetectionParams) -> np.ndarray:
    """Return, for every slot, the fraction of its sample box matching the lit colour range.

    Only the piano ROI is inspected; anything outside it (including the lower
    keyboard) is ignored. Only the vertical middle half of the ROI is sampled so
    that the key edges and the top/bottom borders do not contribute.
    """
    crop = frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array(params.hsv_low, dtype=np.uint8),
        np.array(params.hsv_high, dtype=np.uint8),
    )
    band = mask[roi.h // 4 : max(roi.h // 4 + 1, (3 * roi.h) // 4)]

    levels = np.zeros(len(slots), dtype=np.float32)
    for i, slot in enumerate(slots):
        x0 = max(int(np.floor(slot.x - slot.half_width)) - roi.x, 0)
        x1 = min(int(np.ceil(slot.x + slot.half_width)) - roi.x, roi.w)
        if x1 > x0:
            levels[i] = band[:, x0:x1].mean() / 255.0
    return levels
