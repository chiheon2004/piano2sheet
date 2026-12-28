"""Command-line interface: ``piano2sheet calibrate`` and ``piano2sheet transcribe``."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .calibration import CalibrationError, calibrate
from .config import ConfigError, RoiConfig
from .exporters import ExportError, write_midi, write_musicxml, write_pdf
from .notation import parse_key
from .pipeline import TranscribeOptions, Transcription, TranscriptionError, transcribe
from .segmentation import SegmentParams
from .video import VideoError


def _mido_key_name(key_obj) -> str:
    """e.g. 'C', 'Bb', 'Am' for MIDI key-signature metadata."""
    name = key_obj.tonic.name.replace("-", "b")
    return name + ("m" if key_obj.mode == "minor" else "")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="piano2sheet", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cal = sub.add_parser("calibrate", help="select the piano strip and C1..C8 positions")
    cal.add_argument("video", type=Path)
    cal.add_argument("-o", "--output", type=Path, default=Path("roi.json"), help="calibration JSON to write")
    cal.add_argument("--frame", type=int, default=0, help="frame index to calibrate on (default: 0)")

    tr = sub.add_parser("transcribe", help="video -> MIDI / MusicXML / PDF")
    tr.add_argument("video", type=Path)
    tr.add_argument("--roi-config", type=Path, help="calibration JSON (created interactively if omitted)")
    tr.add_argument("--bpm", type=float, help="tempo; estimated from onsets if omitted")
    tr.add_argument("--key", default="C major", help='key signature, e.g. "C major", "Bb minor" (default: C major)')
    tr.add_argument("-o", "--out-dir", type=Path, default=Path("output"))
    tr.add_argument("--frame", type=int, default=0, help="calibration frame when --roi-config is omitted")
    tr.add_argument("--debug-video", action="store_true", help="also write <name>_debug.mp4")
    tr.add_argument("--lit-ratio", type=float, help="override the lit threshold from the ROI config")
    tr.add_argument("--min-on-ms", type=float, default=30.0, help="ignore lit blips shorter than this")
    tr.add_argument("--min-gap-ms", type=float, default=60.0, help="bridge unlit gaps shorter than this")
    tr.add_argument("--min-note-ms", type=float, default=60.0, help="drop notes shorter than this")
    tr.add_argument("--no-pdf", action="store_true", help="skip PDF rendering")
    return parser


def _run_calibrate(args: argparse.Namespace) -> int:
    calibrate(args.video, args.output, args.frame)
    return 0


def _run_transcribe(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.roi_config is not None:
        config = RoiConfig.load(args.roi_config)
    else:
        config = calibrate(args.video, out_dir / "roi.json", args.frame)
    if args.lit_ratio is not None:
        config = replace(config, detection=replace(config.detection, lit_ratio=args.lit_ratio))

    parse_key(args.key)  # fail fast on bad key strings
    stem = args.video.stem
    options = TranscribeOptions(
        bpm=args.bpm,
        key=args.key,
        segment=SegmentParams(args.min_on_ms, args.min_gap_ms, args.min_note_ms),
        debug_video=out_dir / f"{stem}_debug.mp4" if args.debug_video else None,
    )

    result: Transcription = transcribe(args.video, config, options)

    midi_path = out_dir / f"{stem}.mid"
    xml_path = out_dir / f"{stem}.musicxml"
    write_midi(midi_path, result.qnotes, result.bpm, _mido_key_name(result.key))
    write_musicxml(xml_path, result.score)

    written = [midi_path, xml_path]
    if not args.no_pdf:
        pdf_path = out_dir / f"{stem}.pdf"
        try:
            write_pdf(xml_path, pdf_path)
            written.append(pdf_path)
        except ExportError as exc:
            print(f"warning: {exc}", file=sys.stderr)
    if options.debug_video is not None:
        written.append(options.debug_video)

    bpm_note = " (estimated; pass --bpm to override)" if result.bpm_estimated else ""
    print(f"notes detected: {len(result.notes)}")
    print(f"tempo: {result.bpm:g} BPM{bpm_note}, key: {args.key}")
    for path in written:
        print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "calibrate":
            return _run_calibrate(args)
        return _run_transcribe(args)
    except (VideoError, ConfigError, CalibrationError, TranscriptionError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
