"""
Shared configuration for calibration and data recording.

This is intentionally small and focused on "what the robot can do" so the
calibration recorder can generate a complete sweep automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Union
import json


@dataclass
class ShooterLimits:
    """Mechanical limits for the shooter."""

    min_rpm: float = 2000.0
    max_rpm: float = 6000.0
    min_hood_deg: float = 25.0
    max_hood_deg: float = 65.0


@dataclass
class CalibrationSweep:
    """Default sweep plan for guided data recording."""

    distance_min_m: float = 2.0
    distance_max_m: float = 8.0
    distance_step_m: float = 0.5
    angles_deg: list[float] = field(default_factory=lambda: [30.0, 45.0, 60.0])
    shots_per_setting: int = 3


@dataclass
class RobotCalibrationConfig:
    """
    Robot-specific configuration for calibration.

    Store this in `robot_config.json` (ignored by git), optionally starting from
    `robot_config.example.json`.
    """

    # Hardware constants (match your robot)
    shooter_height_m: float = 0.5
    wheel_radius_m: float = 0.051
    ball_radius_m: float = 0.075
    ball_mass_kg: float = 0.235

    # Used when recording "hit_target=True" shots
    hit_tolerance_m: float = 0.15

    limits: ShooterLimits = field(default_factory=ShooterLimits)
    sweep: CalibrationSweep = field(default_factory=CalibrationSweep)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "RobotCalibrationConfig":
        limits = ShooterLimits(**d.get("limits", {}))
        sweep = CalibrationSweep(**d.get("sweep", {}))
        return RobotCalibrationConfig(
            shooter_height_m=float(d.get("shooter_height_m", 0.5)),
            wheel_radius_m=float(d.get("wheel_radius_m", 0.051)),
            ball_radius_m=float(d.get("ball_radius_m", 0.075)),
            ball_mass_kg=float(d.get("ball_mass_kg", 0.235)),
            hit_tolerance_m=float(d.get("hit_tolerance_m", 0.15)),
            limits=limits,
            sweep=sweep,
        )

    @staticmethod
    def load(path: Union[str, Path] = "robot_config.json") -> "RobotCalibrationConfig":
        p = Path(path)
        with p.open("r") as f:
            data = json.load(f)
        return RobotCalibrationConfig.from_dict(data)

    def save(self, path: Union[str, Path] = "robot_config.json") -> None:
        p = Path(path)
        with p.open("w") as f:
            json.dump(self.to_dict(), f, indent=2)


def load_robot_config_optional(
    path: Union[str, Path] = "robot_config.json",
) -> tuple[RobotCalibrationConfig, Optional[Path]]:
    """
    Load `robot_config.json` if it exists; otherwise return defaults.

    Returns:
        (config, loaded_path_or_None)
    """
    p = Path(path)
    if p.exists():
        return RobotCalibrationConfig.load(p), p
    return RobotCalibrationConfig(), None

