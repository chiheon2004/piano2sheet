"""End-to-end transcription: video -> detected notes -> quantized score."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from music21 import stream
from music21 import key as m21key

from .config import RoiConfig
from .detection import detect_lit, detect_panel, estimate_panel_lead
from .keyboard import c_anchor_error, detect_keys
from .models import NoteEvent, QNote
from .notation import build_score, parse_key
from .overlay import DebugVideoWriter
from .quantize import estimate_bpm, quantize
from .segmentation import SegmentParams, detect_notes
from .config import Roi
from .video import iter_frames, video_info

_GEOMETRY_SEARCH_SECONDS = 20.0
_GEOMETRY_SAMPLE_STEP = 5


class TranscriptionError(RuntimeError):
    pass


@dataclass(frozen=True)
class TranscribeOptions:
    bpm: float | None = None
    key: str = "C major"
    segment: SegmentParams = field(default_factory=SegmentParams)
    debug_video: Path | None = None


@dataclass
class Transcription:
    notes: list[NoteEvent]
    bpm: float
    bpm_estimated: bool
    key: m21key.Key
    qnotes: list[QNote]
    score: stream.Score
    warnings: list[str] = field(default_factory=list)


def _quietest_frame(video: Path, roi: Roi, fps: float) -> np.ndarray:
    """Return the sampled frame with the fewest coloured pixels in the keyboard.

    Key geometry is read from brightness, so bars that are lit in a frame would
    distort it. Empty frames are usually found at the start, but the search is
    not assumed to succeed on the first frame.
    """
    limit = int(_GEOMETRY_SEARCH_SECONDS * fps)
    best_frame, best_score = None, float("inf")
    for index, frame in enumerate(iter_frames(video)):
        if index >= limit:
            break
        if index % _GEOMETRY_SAMPLE_STEP:
            continue
        crop = frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        score = float(((hsv[..., 1] > 50) & (hsv[..., 2] > 100)).mean())
        if score < best_score:
            best_frame, best_score = frame, score
            if score == 0.0:
                break
    if best_frame is None:
        raise TranscriptionError("video contains no frames")
    return best_frame


def transcribe(video: Path, config: RoiConfig, options: TranscribeOptions) -> Transcription:
    if options.bpm is not None and options.bpm <= 0:
        raise ValueError("bpm must be positive")

    info = video_info(video)
    keys = detect_keys(_quietest_frame(video, config.piano_roi, info.fps), config.piano_roi)
    warnings: list[str] = []
    anchor_err = c_anchor_error(keys, config.c_key_x)
    if anchor_err > 8.0:
        warnings.append(
            f"calibrated C clicks are {anchor_err:.0f}px away from the detected keys; "
            "re-run calibration if the ROI or C clicks were off"
        )
    key_obj = parse_key(options.key)

    writer = None
    if options.debug_video is not None:
        writer = DebugVideoWriter(options.debug_video, info.fps, info.width, info.height)

    lit_rows: list[np.ndarray] = []
    hand_rows: list[np.ndarray] = []
    panel_rows: list[np.ndarray] = []
    panel_hand_rows: list[np.ndarray] = []
    try:
        for index, frame in enumerate(iter_frames(video)):
            lit, hands = detect_lit(frame, config.piano_roi, keys, config.detection)
            lit_rows.append(lit)
            hand_rows.append(hands)
            present, panel_hands = detect_panel(frame, config.piano_roi, keys, config.detection)
            panel_rows.append(present)
            panel_hand_rows.append(panel_hands)
            if writer is not None:
                writer.write(frame, config.piano_roi, keys, lit, hands, index, index / info.fps)
    finally:
        if writer is not None:
            writer.close()

    if not lit_rows:
        raise TranscriptionError("video contains no frames")

    key_lit = np.vstack(lit_rows)
    key_hands = np.vstack(hand_rows)
    panel = np.vstack(panel_rows)
    panel_hands = np.vstack(panel_hand_rows)
    lead = estimate_panel_lead(key_lit, panel)
    notes = detect_notes(
        key_lit, keys, info.fps, options.segment, key_hands,
        panel=panel, panel_hands=panel_hands, panel_lead=lead,
    )
    if not notes:
        raise TranscriptionError(
            "no notes detected; check the ROI covers the keyboard and adjust hsv_low/hsv_high in the ROI config"
        )

    onsets = [n.start for n in notes]
    bpm_estimated = options.bpm is None
    bpm = options.bpm if options.bpm is not None else estimate_bpm(onsets)
    qnotes = quantize(notes, bpm, origin=min(onsets))
    score = build_score(qnotes, bpm, key_obj)
    return Transcription(notes, bpm, bpm_estimated, key_obj, qnotes, score, warnings)
