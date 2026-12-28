"""Semi-automatic calibration: the user selects the piano strip and clicks C1..C8."""

from __future__ import annotations

from pathlib import Path

import cv2

from .config import Roi, RoiConfig
from .keymap import OCTAVE_COUNT
from .video import read_frame

_WINDOW = "piano2sheet calibrate"
_DISPLAY_MAX_WIDTH = 1600
_ESC, _ENTER, _R = 27, 13, ord("r")
_NUM_C_KEYS = OCTAVE_COUNT + 1


class CalibrationError(RuntimeError):
    pass


def calibrate(video: Path, out_path: Path, frame_index: int = 0) -> RoiConfig:
    """Interactively build a RoiConfig and save it to ``out_path``.

    1. Drag a rectangle around the top piano strip and press Enter.
    2. Click the centre of C1, C2, ... C8 in order on the zoomed strip.
    3. Press Enter to confirm (Esc cancels, r resets the clicks).
    """
    frame = read_frame(video, frame_index)

    cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL)
    x, y, w, h = cv2.selectROI(_WINDOW, frame, showCrosshair=True, fromCenter=False)
    if w == 0 or h < 4:
        cv2.destroyWindow(_WINDOW)
        raise CalibrationError("no piano strip selected")

    crop = frame[y : y + h, x : x + w]
    scale = min(1.0, _DISPLAY_MAX_WIDTH / w)
    view = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else crop.copy()

    clicks: list[int] = []  # x positions in view coordinates

    def on_mouse(event: int, mx: int, _my: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < _NUM_C_KEYS:
            clicks.append(mx)

    cv2.setMouseCallback(_WINDOW, on_mouse)
    print(f"Click the centre of C1..C{OCTAVE_COUNT + 1} (left to right), then press Enter.")
    while True:
        canvas = view.copy()
        for i, cx in enumerate(clicks):
            cv2.line(canvas, (cx, 0), (cx, canvas.shape[0]), (0, 255, 0), 1)
            cv2.putText(canvas, f"C{i + 1}", (cx + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        status = f"clicked {len(clicks)}/{_NUM_C_KEYS}  Enter: confirm  r: reset  Esc: cancel"
        cv2.putText(canvas, status, (10, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(_WINDOW, canvas)

        key = cv2.waitKey(30) & 0xFF
        if key == _ESC:
            cv2.destroyWindow(_WINDOW)
            raise CalibrationError("calibration cancelled")
        if key == _R:
            clicks.clear()
        if key in (_ENTER, 10) and len(clicks) == _NUM_C_KEYS:
            break

    cv2.destroyWindow(_WINDOW)
    c_key_x = tuple(round(x + cx / scale, 2) for cx in clicks)
    config = RoiConfig(piano_roi=Roi(int(x), int(y), int(w), int(h)), c_key_x=c_key_x)
    config.save(out_path)
    print(f"Saved calibration to {out_path}")
    return config
