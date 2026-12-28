from pathlib import Path

import cv2
import mido
import numpy as np

import synth
from piano2sheet.config import DetectionParams, RoiConfig
from piano2sheet.exporters import write_midi
from piano2sheet.pipeline import TranscribeOptions, transcribe

FPS = 30

# (midi, start_s, end_s): C4 E4 G4 quarters, C4+E4 chord with G4 held, then C5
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
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (synth.FRAME_W, synth.FRAME_H))
    for i in range(int(3.0 * FPS)):
        t = i / FPS
        lit = {m for m, s, e in events if s <= t < e}
        writer.write(synth.draw_frame(lit))
    writer.release()


def test_pipeline_recovers_notes_from_keyboard(tmp_path):
    video = tmp_path / "synthetic.mp4"
    _write_video(video, EVENTS)
    config = RoiConfig(
        piano_roi=synth.ROI,
        c_key_x=synth.c_key_centres(),
        detection=DetectionParams(),
    )
    debug = tmp_path / "debug.mp4"

    result = transcribe(video, config, TranscribeOptions(bpm=120, key="C major", debug_video=debug))

    assert result.warnings == []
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
    assert len([m for m in mid.tracks[0] if m.type == "note_on"]) == len(expected)


def test_pipeline_warns_when_c_clicks_disagree(tmp_path):
    video = tmp_path / "synthetic.mp4"
    _write_video(video, EVENTS)
    shifted = tuple(x + 30 for x in synth.c_key_centres())
    config = RoiConfig(piano_roi=synth.ROI, c_key_x=shifted)

    result = transcribe(video, config, TranscribeOptions(bpm=120))
    assert result.warnings and "away from the detected keys" in result.warnings[0]
