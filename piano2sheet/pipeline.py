"""End-to-end transcription: video -> detected notes -> quantized score."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from music21 import stream
from music21 import key as m21key

from .config import RoiConfig
from .detection import lit_levels
from .keymap import build_slots
from .models import NoteEvent, QNote
from .notation import build_score, parse_key
from .overlay import DebugVideoWriter
from .quantize import estimate_bpm, quantize
from .segmentation import SegmentParams, detect_notes
from .video import iter_frames, video_info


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


def transcribe(video: Path, config: RoiConfig, options: TranscribeOptions) -> Transcription:
    if options.bpm is not None and options.bpm <= 0:
        raise ValueError("bpm must be positive")

    info = video_info(video)
    slots = build_slots(config.c_key_x)
    key_obj = parse_key(options.key)

    writer = None
    if options.debug_video is not None:
        writer = DebugVideoWriter(options.debug_video, info.fps, info.width, info.height)

    lit_rows: list[np.ndarray] = []
    try:
        for index, frame in enumerate(iter_frames(video)):
            levels = lit_levels(frame, config.piano_roi, slots, config.detection)
            lit_rows.append(levels >= config.detection.lit_ratio)
            if writer is not None:
                writer.write(
                    frame, config.piano_roi, slots, levels, config.detection.lit_ratio,
                    index, index / info.fps,
                )
    finally:
        if writer is not None:
            writer.close()

    if not lit_rows:
        raise TranscriptionError("video contains no frames")

    mask = np.vstack(lit_rows)
    notes = detect_notes(mask, slots, info.fps, options.segment)
    if not notes:
        raise TranscriptionError(
            "no notes detected; re-run calibration or adjust hsv_low/hsv_high/lit_ratio in the ROI config"
        )

    onsets = [n.start for n in notes]
    bpm_estimated = options.bpm is None
    bpm = options.bpm if options.bpm is not None else estimate_bpm(onsets)
    qnotes = quantize(notes, bpm, origin=min(onsets))
    score = build_score(qnotes, bpm, key_obj)
    return Transcription(notes, bpm, bpm_estimated, key_obj, qnotes, score)
