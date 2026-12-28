"""Writes MIDI, MusicXML and PDF files."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import mido
from .models import QNote

TICKS_PER_BEAT = 480
TICKS_PER_SIXTEENTH = TICKS_PER_BEAT // 4
VELOCITY = 80


class ExportError(RuntimeError):
    pass


def write_midi(path: Path, qnotes: list[QNote], bpm: float, key_name: str | None = None) -> None:
    """Write a single-track MIDI file. ``key_name`` is e.g. 'Bb' or 'Am' (optional)."""
    mid = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    if key_name:
        try:
            track.append(mido.MetaMessage("key_signature", key=key_name, time=0))
        except ValueError:
            pass  # not a standard MIDI key signature; the MusicXML still carries the key

    events: list[tuple[int, int, int]] = []  # (tick, 0=off/1=on, midi)
    for qn in qnotes:
        events.append((qn.start * TICKS_PER_SIXTEENTH, 1, qn.midi))
        events.append(((qn.start + qn.duration) * TICKS_PER_SIXTEENTH, 0, qn.midi))
    events.sort()  # at equal ticks, note-offs come before note-ons

    last = 0
    for tick, kind, midi in events:
        if kind:
            msg = mido.Message("note_on", note=midi, velocity=VELOCITY, time=tick - last)
        else:
            msg = mido.Message("note_off", note=midi, velocity=0, time=tick - last)
        track.append(msg)
        last = tick

    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))


def write_musicxml(path: Path, score: stream.Score) -> None:
    """Write MusicXML. music21 numbers voices from 0, but MuseScore expects 1-based
    voice numbers; with 0-based numbers it silently drops the first voice's notes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(path))
    xml = path.read_text(encoding="utf-8")
    xml = re.sub(r"<voice>(\d+)</voice>", lambda m: f"<voice>{int(m.group(1)) + 1}</voice>", xml)
    path.write_text(xml, encoding="utf-8")


_MUSESCORE_CANDIDATES = [
    "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
    "/Applications/MuseScore 3.app/Contents/MacOS/mscore",
    "mscore",
    "musescore",
]


def find_musescore() -> str | None:
    """Locate a MuseScore command-line binary (MuseScore 4 preferred)."""
    for candidate in _MUSESCORE_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
        found = shutil.which(candidate)
        if found:
            return found
    return None


def write_pdf(musicxml_path: Path, pdf_path: Path) -> None:
    """Render a MusicXML file to PDF with the MuseScore command-line tool."""
    binary = find_musescore()
    if binary is None:
        raise ExportError("PDF export needs MuseScore 3 or 4 installed (mscore binary not found)")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [binary, "-o", str(pdf_path.resolve()), str(musicxml_path.resolve())],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not pdf_path.exists():
        raise ExportError(f"MuseScore failed to render PDF (exit code {result.returncode})")
