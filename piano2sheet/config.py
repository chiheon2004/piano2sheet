"""ROI / calibration configuration: loading, saving and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .keymap import OCTAVE_COUNT

CONFIG_VERSION = 1
NUM_C_KEYS = OCTAVE_COUNT + 1  # C1..C8


class ConfigError(ValueError):
    """Raised when a calibration file is malformed."""


@dataclass(frozen=True)
class Roi:
    """Rectangle in frame pixel coordinates."""

    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class DetectionParams:
    """HSV colour range that counts as a lit key, and the pixel ratio needed."""

    hsv_low: tuple[int, int, int] = (0, 90, 120)
    hsv_high: tuple[int, int, int] = (179, 255, 255)
    lit_ratio: float = 0.25


@dataclass(frozen=True)
class RoiConfig:
    """Piano-strip geometry produced by calibration.

    ``c_key_x`` holds the x pixel centre of C1..C8 (8 values, increasing).
    """

    piano_roi: Roi
    c_key_x: tuple[float, ...]
    detection: DetectionParams = field(default_factory=DetectionParams)

    def __post_init__(self) -> None:
        if len(self.c_key_x) != NUM_C_KEYS:
            raise ConfigError(f"c_key_x needs {NUM_C_KEYS} values (C1..C8), got {len(self.c_key_x)}")
        if any(b <= a for a, b in zip(self.c_key_x, self.c_key_x[1:])):
            raise ConfigError("c_key_x must be strictly increasing")
        if self.piano_roi.w <= 0 or self.piano_roi.h < 4:
            raise ConfigError("piano ROI is too small")
        if not 0.0 < self.detection.lit_ratio <= 1.0:
            raise ConfigError("lit_ratio must be in (0, 1]")

    def save(self, path: Path) -> None:
        data = {
            "version": CONFIG_VERSION,
            "piano_roi": asdict(self.piano_roi),
            "c_key_x": list(self.c_key_x),
            "detection": {
                "hsv_low": list(self.detection.hsv_low),
                "hsv_high": list(self.detection.hsv_high),
                "lit_ratio": self.detection.lit_ratio,
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RoiConfig":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            det = data.get("detection", {})
            return cls(
                piano_roi=Roi(**data["piano_roi"]),
                c_key_x=tuple(float(v) for v in data["c_key_x"]),
                detection=DetectionParams(
                    hsv_low=tuple(det.get("hsv_low", DetectionParams.hsv_low)),
                    hsv_high=tuple(det.get("hsv_high", DetectionParams.hsv_high)),
                    lit_ratio=float(det.get("lit_ratio", DetectionParams.lit_ratio)),
                ),
            )
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ConfigError(f"invalid calibration file {path}: {exc}") from exc
