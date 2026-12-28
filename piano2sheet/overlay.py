"""Debug video: draws the piano ROI, sample boxes and per-key lit state."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import Roi
from .keymap import Slot, note_name
from .video import VideoError

_COLOR_ROI = (0, 255, 255)
_COLOR_LIT = (0, 255, 0)
_COLOR_UNLIT = (110, 110, 110)


class DebugVideoWriter:
    def __init__(self, path: Path, fps: float, width: int, height: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if not self._writer.isOpened():
            raise VideoError(f"cannot create debug video: {path}")

    def write(
        self,
        frame: np.ndarray,
        roi: Roi,
        slots: list[Slot],
        levels: np.ndarray,
        lit_ratio: float,
        frame_index: int,
        time_s: float,
    ) -> None:
        img = frame.copy()
        cv2.rectangle(img, (roi.x, roi.y), (roi.x + roi.w, roi.y + roi.h), _COLOR_ROI, 2)

        lit_names: list[str] = []
        y0 = roi.y + roi.h // 4
        y1 = roi.y + (3 * roi.h) // 4
        for slot, level in zip(slots, levels):
            lit = level >= lit_ratio
            color = _COLOR_LIT if lit else _COLOR_UNLIT
            x0 = int(round(slot.x - slot.half_width))
            x1 = int(round(slot.x + slot.half_width))
            cv2.rectangle(img, (x0, y0), (x1, y1), color, 2 if lit else 1)
            if lit:
                lit_names.append(note_name(slot.midi))

        label = f"t={time_s:7.3f}s  frame={frame_index}  lit: {' '.join(lit_names) or '-'}"
        cv2.putText(img, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        self._writer.write(img)

    def close(self) -> None:
        self._writer.release()
