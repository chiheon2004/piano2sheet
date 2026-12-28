"""Builds a music21 score (two staves, key signature, 4/4) from quantized notes."""

from __future__ import annotations

import re
from fractions import Fraction

from music21 import chord, clef, key as m21key, layout, meter, metadata, note, pitch, stream, tempo

from .models import QNote
from .quantize import SIXTEENTHS_PER_BEAT

MIDDLE_C = 60  # notes at or above go to the right-hand staff
_KEY_RE = re.compile(r"^\s*([A-Ga-g])([#b-]?)\s*(?i:(major|minor|maj|min|m))?\s*$")


def parse_key(text: str) -> m21key.Key:
    """Parse strings such as ``C major``, ``Bb minor``, ``F#``, ``Am``."""
    match = _KEY_RE.match(text)
    if not match:
        raise ValueError(f"unrecognized key {text!r}; examples: 'C major', 'Bb minor'")
    letter, accidental, mode = match.groups()
    tonic = letter.upper() + {"#": "#", "b": "-", "-": "-"}.get(accidental, "")
    minor = mode is not None and mode.lower() in ("minor", "min", "m")
    return m21key.Key(tonic, "minor" if minor else "major")


def _spell(midi: int, key_obj: m21key.Key) -> pitch.Pitch:
    """Spell a MIDI pitch using the key's accidentals where an enharmonic exists."""
    p = pitch.Pitch(midi)
    scale_names = {q.pitchClass: q.name for q in key_obj.getPitches()}
    wanted = scale_names.get(p.pitchClass)
    if wanted is not None and p.name != wanted:
        for alt in p.getAllCommonEnharmonics():
            if alt.name == wanted:
                return alt
    return p


def _chords_by_start(notes: list[QNote]) -> list[tuple[int, list[QNote]]]:
    """Group notes sharing a start time into chords, ordered by start."""
    groups: dict[int, list[QNote]] = {}
    for qn in notes:
        groups.setdefault(qn.start, []).append(qn)
    return sorted(groups.items())


def _split_into_voices(notes: list[QNote]) -> list[list[tuple[int, list[QNote]]]]:
    """Assign chords to voices so that sounding chords never share a voice.

    A chord goes into the first voice that is free at its start time. Overlapping
    material (e.g. a held half note under newly struck quarter notes) therefore
    lands in a second voice, which is how a printed score must represent it.
    """
    voice_ends: list[int] = []
    voices: list[list[tuple[int, list[QNote]]]] = []
    for start, members in _chords_by_start(notes):
        end = max(m.start + m.duration for m in members)
        for i, free_at in enumerate(voice_ends):
            if free_at <= start:
                voice_ends[i] = end
                voices[i].append((start, members))
                break
        else:
            voice_ends.append(end)
            voices.append([(start, members)])
    return voices


def _fill_part(part: stream.Part, notes: list[QNote], key_obj: m21key.Key) -> None:
    for number, chords in enumerate(_split_into_voices(notes), start=1):
        voice = stream.Voice(id=str(number))
        for start, members in chords:
            # Chords share one duration; the longest member is used for notation.
            # MIDI output keeps each note's exact duration.
            ql = Fraction(max(m.duration for m in members), SIXTEENTHS_PER_BEAT)
            pitches = [_spell(m.midi, key_obj) for m in members]
            if len(pitches) == 1:
                el = note.Note(pitches[0], quarterLength=ql)
            else:
                el = chord.Chord(pitches, quarterLength=ql)
            voice.insert(Fraction(start, SIXTEENTHS_PER_BEAT), el)
        part.insert(0, voice)


def _pad_to_bars(upper: stream.Part, lower: stream.Part, qnotes: list[QNote]) -> None:
    """Make both staves span the same whole number of bars.

    MuseScore rejects a score whose staves have different measure counts, which
    happens when one hand stops early (e.g. a lone note in bar 2 with an empty
    lower staff). Each staff is padded with a rest from its own last element to
    the end of the final bar, so the rest never overlaps any voice.
    """
    end_sixteenths = max((q.start + q.duration for q in qnotes), default=0)
    beats = Fraction(end_sixteenths, SIXTEENTHS_PER_BEAT)
    bars = max(1, -(-beats // 4))  # ceil division on Fractions
    end_beat = Fraction(bars * 4)
    for part in (upper, lower):
        used = part.highestTime
        if end_beat > used:
            part.insert(used, note.Rest(quarterLength=end_beat - used))


def build_score(qnotes: list[QNote], bpm: float, key_obj: m21key.Key, title: str = "piano2sheet") -> stream.Score:
    upper = stream.Part()
    lower = stream.Part()
    upper.insert(0, clef.TrebleClef())
    lower.insert(0, clef.BassClef())
    for part in (upper, lower):
        part.insert(0, key_obj)
        part.insert(0, meter.TimeSignature("4/4"))
    upper.insert(0, tempo.MetronomeMark(number=round(bpm, 2)))

    # Right-hand notes go to the treble staff and left-hand notes to the bass.
    # Notes without a clear hand colour fall back to the middle-C split.
    upper_notes = [q for q in qnotes if (q.hand == "R") or (q.hand is None and q.midi >= MIDDLE_C)]
    lower_notes = [q for q in qnotes if (q.hand == "L") or (q.hand is None and q.midi < MIDDLE_C)]
    _fill_part(upper, upper_notes, key_obj)
    _fill_part(lower, lower_notes, key_obj)
    _pad_to_bars(upper, lower, qnotes)

    score = stream.Score()
    score.metadata = metadata.Metadata(title=title, composer=" ")
    score.insert(0, layout.StaffGroup([upper, lower], name="Piano", symbol="brace", barTogether=True))
    score.insert(0, upper)
    score.insert(0, lower)
    score.makeNotation(inPlace=True)
    _drop_redundant_naturals(score, key_obj)
    return score


def _drop_redundant_naturals(score: stream.Score, key_obj: m21key.Key) -> None:
    """Remove explicit natural signs on notes whose letter is unaltered in the key."""
    in_key = {p.name for p in key_obj.getPitches()}
    for n in score.recurse().notes:
        for p in n.pitches:
            if p.accidental is not None and p.accidental.name == "natural" and p.name in in_key:
                p.accidental = None
