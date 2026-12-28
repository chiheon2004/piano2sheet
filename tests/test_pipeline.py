from pathlib import Path

import cv2
import mido
import numpy as np

from piano2sheet.config import DetectionParams, Roi, RoiConfig
from piano2sheet.exporters import write_midi
from piano2sheet.keymap import build_slots
from piano2sheet.pipeline import TranscribeOptions, transcribe

W, H, FPS = 1280, 400, 30
TOP_H = 200  # piano strip is the top 200 rows; the rest is the lower keyboard
C_X = tuple(40.0 + i * 1200.0 / 7 for i in range(8))

# (midi, start_s, end_s) -- C4 E4 G4 quarter notes, then a C4-E4-G4 chord, then C5
EVENTS = [
    (60, 0.0, 0.5),
    (64, 0.5, 1.0),
    (67, 1.0, 1.5),
    (60, 1.5, 2.0),
    (64, 1.5, 2.0),
    (67, 1.5, 2.0),
    (72, 2.0, 2.5),
]


def _write_video(path: Path, events) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    slots = build_slots(C_X)
    rng = np.random.default_rng(0)
    for i in range(int(3.0 * FPS)):
        t = i / FPS
        frame = np.full((H, W, 3), 40, np.uint8)
        # Saturated noise in the lower keyboard area must not be detected.
        frame[TOP_H:] = rng.integers(0, 255, (H - TOP_H, W, 3), dtype=np.uint8)
        lit = {m for m, s, e in events if s <= t < e}
        for slot in slots:
            if slot.midi in lit:
                x0, x1 = int(slot.x - slot.half_width), int(slot.x + slot.half_width)
                frame[30:170, x0:x1] = (0, 0, 255)  # BGR red glow
        writer.write(frame)
    writer.release()


def test_pipeline_recovers_notes_and_ignores_lower_keyboard(tmp_path):
    video = tmp_path / "synthetic.mp4"
    _write_video(video, EVENTS)
    config = RoiConfig(
        piano_roi=Roi(0, 0, W, TOP_H),
        c_key_x=C_X,
        detection=DetectionParams(lit_ratio=0.25),
    )
    debug = tmp_path / "debug.mp4"

    result = transcribe(video, config, TranscribeOptions(bpm=120, key="C major", debug_video=debug))

    got = sorted((n.midi, n.start, n.duration) for n in result.qnotes)
    # G4 is held continuously from 1.0 s to 2.0 s in the input, so it is one note.
    expected = sorted([
        (60, 0, 4), (64, 4, 4), (67, 8, 8),
        (60, 12, 4), (64, 12, 4),
        (72, 16, 4),
    ])
    assert got == expected
    assert debug.exists() and debug.stat().st_size > 0

    midi_path = tmp_path / "out.mid"
    write_midi(midi_path, result.qnotes, result.bpm, "C")
    mid = mido.MidiFile(midi_path)
    note_ons = [m for m in mid.tracks[0] if m.type == "note_on"]
    assert len(note_ons) == len(expected)
