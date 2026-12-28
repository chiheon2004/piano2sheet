"""Generate a self-contained demo: a synthetic key-lighting video, its ROI config,
and the transcription outputs. Needs no real recording.

Usage:
    python scripts/make_demo.py [OUT_DIR]   (default: demo/)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_pipeline import C_X, EVENTS, TOP_H, W, _write_video  # noqa: E402

from piano2sheet.cli import main as cli_main  # noqa: E402
from piano2sheet.config import Roi, RoiConfig  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo"
    out.mkdir(parents=True, exist_ok=True)

    video = out / "demo.mp4"
    _write_video(video, EVENTS)
    roi_path = out / "roi.json"
    RoiConfig(piano_roi=Roi(0, 0, W, TOP_H), c_key_x=C_X).save(roi_path)
    print(f"demo video: {video}")

    return cli_main([
        "transcribe", str(video),
        "--roi-config", str(roi_path),
        "--bpm", "120",
        "--key", "C major",
        "-o", str(out / "result"),
        "--debug-video",
    ])


if __name__ == "__main__":
    raise SystemExit(main())
