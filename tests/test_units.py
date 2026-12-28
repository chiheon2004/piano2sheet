import numpy as np
import pytest

from piano2sheet.config import DetectionParams
from piano2sheet.detection import HAND_LEFT, HAND_RIGHT, detect_lit
from piano2sheet.keyboard import c_anchor_error, detect_keys
from piano2sheet.keymap import note_name
from piano2sheet.models import NoteEvent
from piano2sheet.notation import parse_key
from piano2sheet.quantize import estimate_bpm, quantize
from piano2sheet.segmentation import SegmentParams, detect_notes, segment_column

import synth


def test_note_names():
    assert note_name(24) == "C1"
    assert note_name(60) == "C4"
    assert note_name(108) == "C8"


def test_detect_keys_reads_88_keys_from_frame():
    keys = detect_keys(synth.draw_frame(set()), synth.ROI)
    assert len(keys) == 88
    assert keys[0].midi == 21 and keys[-1].midi == 108
    by_midi = {k.midi: k for k in keys}
    # black keys are centred on the boundary between their white neighbours
    assert by_midi[61].center == pytest.approx(by_midi[60].x1, abs=1.0)
    assert by_midi[61].is_black and not by_midi[60].is_black


def test_c_anchor_error_is_zero_for_exact_clicks():
    keys = detect_keys(synth.draw_frame(set()), synth.ROI)
    assert c_anchor_error(keys, synth.c_key_centres()) == pytest.approx(0.0, abs=1e-6)


def _lit_midis(lit, keys):
    return {keys[i].midi for i in np.flatnonzero(lit)}


def test_detect_lit_ignores_black_key_partly_covered_by_neighbour():
    keys = detect_keys(synth.draw_frame(set()), synth.ROI)
    # E4 (64) lit: its bar overlaps the black key D#4 (63) partly, which must NOT light up
    lit, _ = detect_lit(synth.draw_frame({64}), synth.ROI, keys, DetectionParams())
    assert _lit_midis(lit, keys) == {64}


def test_detect_lit_finds_black_key_alone():
    keys = detect_keys(synth.draw_frame(set()), synth.ROI)
    lit, _ = detect_lit(synth.draw_frame({66}), synth.ROI, keys, DetectionParams())  # F#4
    assert _lit_midis(lit, keys) == {66}


def test_detect_lit_handles_adjacent_white_keys():
    keys = detect_keys(synth.draw_frame(set()), synth.ROI)
    lit, _ = detect_lit(synth.draw_frame({60, 62}), synth.ROI, keys, DetectionParams())  # C4 + D4 merged run
    assert _lit_midis(lit, keys) == {60, 62}


def test_detect_lit_reads_hand_from_bar_colour():
    keys = detect_keys(synth.draw_frame(set()), synth.ROI)
    lit, hands = detect_lit(synth.draw_frame({45, 60}, left=frozenset({45})), synth.ROI, keys, DetectionParams())
    by_midi = {keys[i].midi: hands[i] for i in np.flatnonzero(lit)}
    assert by_midi[45] == HAND_LEFT
    assert by_midi[60] == HAND_RIGHT


def test_segment_column_removes_blips_and_chatter():
    col = np.zeros(100, dtype=bool)
    col[10:12] = True        # 2-frame blip: removed
    col[20:40] = True        # note with a 2-frame flicker gap ...
    col[42:60] = True        # ... bridged into one note
    col[80:83] = True        # 3-frame note: dropped by min_note
    assert segment_column(col, min_on=3, min_gap=3, min_note=5) == [(20, 60)]


def test_detect_notes_converts_to_seconds():
    keys = detect_keys(synth.draw_frame(set()), synth.ROI)
    mask = np.zeros((60, len(keys)), dtype=bool)
    mask[0:30, 0] = True  # A0 for 1 second at 30 fps
    notes = detect_notes(mask, keys, fps=30.0, params=SegmentParams(30, 60, 60))
    assert notes == [NoteEvent(21, 0.0, 1.0)]


def test_quantize_snaps_to_sixteenths():
    notes = [NoteEvent(60, 0.0, 0.5), NoteEvent(64, 0.51, 1.0), NoteEvent(67, 1.0, 1.3)]
    q = quantize(notes, bpm=120, origin=0.0)  # 16th = 0.125 s
    assert [(n.midi, n.start, n.duration) for n in q] == [(60, 0, 4), (64, 4, 4), (67, 8, 2)]


def test_estimate_bpm_finds_grid_tempo():
    unit = 60 / 100 / 4  # 100 BPM sixteenths
    onsets = [i * 4 * unit for i in range(16)]  # quarter notes at 100 BPM
    assert estimate_bpm(onsets) == pytest.approx(100.0)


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


def test_one_frame_gap_is_two_notes_by_default():
    keys = detect_keys(synth.draw_frame(set()), synth.ROI)
    mask = np.zeros((20, len(keys)), dtype=bool)
    mask[0:5, 0] = True
    mask[6:10, 0] = True  # re-struck after one unlit frame
    notes = detect_notes(mask, keys, fps=30.0, params=SegmentParams())
    assert [(n.start, n.end) for n in notes] == [(0.0, 5 / 30), (6 / 30, 10 / 30)]
