import numpy as np
import pytest

from piano2sheet.keymap import FIRST_MIDI, build_slots, note_name
from piano2sheet.models import NoteEvent
from piano2sheet.notation import parse_key
from piano2sheet.quantize import estimate_bpm, quantize
from piano2sheet.segmentation import SegmentParams, detect_notes, segment_column

C_X = tuple(40.0 + i * 1200.0 / 7 for i in range(8))


def test_slots_cover_c1_to_c8():
    slots = build_slots(C_X)
    assert len(slots) == 85
    assert slots[0].midi == 24 and note_name(24) == "C1"
    assert slots[-1].midi == 108 and note_name(108) == "C8"
    # C centres land exactly on the calibrated x positions
    by_midi = {s.midi: s.x for s in slots}
    for octave, cx in enumerate(C_X):
        assert by_midi[24 + 12 * octave] == pytest.approx(cx)


def test_black_keys_sit_between_white_keys():
    by_midi = {s.midi: s.x for s in build_slots(C_X)}
    # C# is between C and D, centred on the C/D boundary
    assert by_midi[25] == pytest.approx((by_midi[24] + by_midi[26]) / 2)
    # D# is between D and E; F# between F and G
    assert by_midi[27] == pytest.approx((by_midi[26] + by_midi[28]) / 2)
    assert by_midi[66] == pytest.approx((by_midi[65] + by_midi[67]) / 2)
    assert FIRST_MIDI == 24


def test_build_slots_rejects_wrong_count():
    with pytest.raises(ValueError):
        build_slots(C_X[:7])


def test_segment_column_removes_blips_and_chatter():
    col = np.zeros(100, dtype=bool)
    col[10:12] = True        # 2-frame blip: removed
    col[20:40] = True        # note with a 2-frame flicker gap ...
    col[42:60] = True        # ... bridged into one note
    col[80:83] = True        # 3-frame note: dropped by min_note
    segs = segment_column(col, min_on=3, min_gap=3, min_note=5)
    assert segs == [(20, 60)]


def test_detect_notes_converts_to_seconds():
    slots = build_slots(C_X)
    mask = np.zeros((60, len(slots)), dtype=bool)
    mask[0:30, 0] = True  # C1 for 1 second at 30 fps
    notes = detect_notes(mask, slots, fps=30.0, params=SegmentParams(30, 60, 60))
    assert notes == [NoteEvent(24, 0.0, 1.0)]


def test_quantize_snaps_to_sixteenths():
    notes = [NoteEvent(60, 0.0, 0.5), NoteEvent(64, 0.51, 1.0), NoteEvent(67, 1.0, 1.3)]
    q = quantize(notes, bpm=120, origin=0.0)  # 16th = 0.125 s
    assert [(n.midi, n.start, n.duration) for n in q] == [(60, 0, 4), (64, 4, 4), (67, 8, 2)]


def test_estimate_bpm_finds_grid_tempo():
    unit = 60 / 100 / 4  # 100 BPM sixteenths
    onsets = [i * 4 * unit for i in range(16)]  # quarter notes at 100 BPM
    bpm = estimate_bpm(onsets)
    # 100 is the most typical tempo in range, and quarter notes fit its grid
    assert bpm == pytest.approx(100.0)


@pytest.mark.parametrize(
    "text,tonic,mode",
    [("C major", "C", "major"), ("Bb minor", "B-", "minor"), ("F#", "F#", "major"), ("Am", "A", "minor")],
)
def test_parse_key(text, tonic, mode):
    k = parse_key(text)
    assert k.tonic.name == tonic and k.mode == mode


def test_parse_key_rejects_garbage():
    with pytest.raises(ValueError):
        parse_key("H dorian-ish")
