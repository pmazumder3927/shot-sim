"""shot_sim - trajectory solver for FRC dual-turret robots.

Public API:

* :class:`AnalyticalSolver`, :class:`ShotSolver`, :class:`ShotParams`,
  :class:`RobotConfig`, :class:`TurretPosition`, :class:`CorrectionTable`,
  :class:`CorrectionEntry`, :func:`generate_correction_table` from
  :mod:`shot_sim.solver`.
* :class:`PhysicsSimulator` from :mod:`shot_sim.physics`.

Visualization (:mod:`shot_sim.visualizer`, :mod:`shot_sim.interactive`)
and calibration (:mod:`shot_sim.calibration`, :mod:`shot_sim.cli`) are
opt-in - import them directly.
"""

from .physics import PhysicsSimulator
from .solver import (
    INCHES_TO_METERS,
    AnalyticalSolver,
    CorrectionEntry,
    CorrectionTable,
    RobotConfig,
    ShotParams,
    ShotSolver,
    TurretPosition,
    generate_correction_table,
)

__all__ = [
    "AnalyticalSolver",
    "CorrectionEntry",
    "CorrectionTable",
    "INCHES_TO_METERS",
    "PhysicsSimulator",
    "RobotConfig",
    "ShotParams",
    "ShotSolver",
    "TurretPosition",
    "generate_correction_table",
]
