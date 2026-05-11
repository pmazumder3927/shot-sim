"""Closed-form shot solver with a correction-table refinement step.

The pieces in this module are intentionally simple enough to port to Java
for runtime use on the robot:

* :class:`AnalyticalSolver` - pure projectile motion, no drag or Magnus.
* :class:`CorrectionTable`  - distance-indexed lookup of pitch / velocity
  fudge factors produced by :func:`generate_correction_table`.
* :class:`ShotSolver`       - glues the two together and adds velocity
  compensation for shoot-on-the-move.

The full physics simulation that *generates* the correction table lives in
:mod:`shot_sim.physics` and is Python-only.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

GRAVITY = 9.81  # m/s^2
INCHES_TO_METERS = 0.0254


# ---------------------------------------------------------------------------
# Data classes (mirror these in Java)
# ---------------------------------------------------------------------------


@dataclass
class TurretPosition:
    """Position of a turret relative to robot center, in meters."""

    x: float  # forward
    y: float  # left
    z: float  # up


@dataclass
class RobotConfig:
    """Robot physical configuration."""

    left_turret: TurretPosition
    right_turret: TurretPosition

    # Flywheel characteristics
    min_rpm: float = 2000.0
    max_rpm: float = 6000.0
    rpm_to_velocity: float = 0.003  # m/s per RPM (calibrate this)

    # Hood limits
    min_pitch_deg: float = 25.0
    max_pitch_deg: float = 65.0


@dataclass
class ShotParams:
    """Output shot parameters for one turret."""

    yaw_deg: float  # field-relative turret angle
    pitch_deg: float  # hood angle
    velocity_mps: float  # exit velocity
    rpm: float  # flywheel speed
    flight_time_s: float  # estimated time to target

    def is_valid(self, config: RobotConfig) -> bool:
        return (
            config.min_pitch_deg <= self.pitch_deg <= config.max_pitch_deg
            and config.min_rpm <= self.rpm <= config.max_rpm
        )


@dataclass
class CorrectionEntry:
    """Correction factors at a specific distance."""

    distance_m: float
    pitch_offset_deg: float  # add to analytical pitch
    velocity_scale: float  # multiply analytical velocity


# ---------------------------------------------------------------------------
# Analytical solver
# ---------------------------------------------------------------------------


class AnalyticalSolver:
    """Closed-form projectile-motion solver.

    No drag, no Magnus - just gravity. This is what runs in real time on
    the robot; corrections are applied afterward from the lookup table.
    """

    # Initial pitch guess buckets - good enough to converge in 3 iterations.
    _INITIAL_PITCH_BY_DISTANCE = (
        (3.0, 55.0),
        (5.0, 50.0),
        (7.0, 45.0),
        (float("inf"), 40.0),
    )

    @staticmethod
    def _initial_pitch_guess_deg(horizontal_distance: float) -> float:
        for limit, pitch in AnalyticalSolver._INITIAL_PITCH_BY_DISTANCE:
            if horizontal_distance < limit:
                return pitch
        return 40.0

    @staticmethod
    def solve(
        horizontal_distance: float,
        height_difference: float,
        desired_apex_clearance: float = 0.3,
    ) -> tuple[float, float, float]:
        """Solve for pitch and velocity to hit a target.

        Args:
            horizontal_distance: Distance to target (m).
            height_difference: ``target_z - shooter_z`` (m).
            desired_apex_clearance: How high above the target the apex
                should be (m).

        Returns:
            ``(pitch_deg, velocity_mps, flight_time_s)``.
        """
        if horizontal_distance < 0.5:
            return 50.0, 8.0, 0.5

        target_apex = height_difference + desired_apex_clearance
        pitch_deg = AnalyticalSolver._initial_pitch_guess_deg(horizontal_distance)

        # Newton-style iteration; 2-3 iterations is enough in practice.
        for _ in range(3):
            pitch_rad = np.radians(pitch_deg)
            cos_p = np.cos(pitch_rad)
            sin_p = np.sin(pitch_rad)
            tan_p = np.tan(pitch_rad)

            # From trajectory: h = d*tan(theta) - g*d^2 / (2 v^2 cos^2(theta))
            denom = horizontal_distance * tan_p - height_difference
            if denom < 0.1:
                pitch_deg += 5  # Need steeper angle
                continue

            v_squared = (GRAVITY * horizontal_distance**2) / (2 * cos_p**2 * denom)
            velocity = np.sqrt(max(v_squared, 1.0))

            apex = (velocity**2 * sin_p**2) / (2 * GRAVITY)
            apex_error = apex - target_apex

            if apex_error < -0.2:
                pitch_deg += 3
            elif apex_error > 0.5:
                pitch_deg -= 2
            else:
                break

        # Final calculation at the converged pitch.
        pitch_rad = np.radians(pitch_deg)
        cos_p = np.cos(pitch_rad)
        tan_p = np.tan(pitch_rad)
        denom = horizontal_distance * tan_p - height_difference
        if denom > 0.1:
            v_squared = (GRAVITY * horizontal_distance**2) / (2 * cos_p**2 * denom)
            velocity = float(np.sqrt(v_squared))
        else:
            velocity = 15.0  # Fallback

        flight_time = horizontal_distance / (velocity * cos_p)
        return float(pitch_deg), float(velocity), float(flight_time)

    @staticmethod
    def compute_yaw(
        shooter_x: float,
        shooter_y: float,
        target_x: float,
        target_y: float,
        robot_vx: float,
        robot_vy: float,
        flight_time: float,
    ) -> float:
        """Yaw (deg, field-relative) including shoot-on-the-move lead."""
        aim_x = target_x - robot_vx * flight_time
        aim_y = target_y - robot_vy * flight_time
        return float(np.degrees(np.arctan2(aim_y - shooter_y, aim_x - shooter_x)))


# ---------------------------------------------------------------------------
# Correction table
# ---------------------------------------------------------------------------


class CorrectionTable:
    """Distance-indexed lookup for corrections to the analytical solution.

    Generated offline by comparing the analytical solver against the full
    physics simulation. Stays small (~30 entries) and is linearly
    interpolated at lookup time.
    """

    def __init__(self) -> None:
        self.entries: list[CorrectionEntry] = []

    def add_entry(
        self,
        distance: float,
        pitch_offset: float,
        velocity_scale: float,
    ) -> None:
        self.entries.append(CorrectionEntry(distance, pitch_offset, velocity_scale))
        self.entries.sort(key=lambda e: e.distance_m)

    def get_corrections(self, distance: float) -> tuple[float, float]:
        """Interpolate ``(pitch_offset_deg, velocity_scale)`` at ``distance``."""
        if not self.entries:
            return 0.0, 1.0

        if distance <= self.entries[0].distance_m:
            e = self.entries[0]
            return e.pitch_offset_deg, e.velocity_scale
        if distance >= self.entries[-1].distance_m:
            e = self.entries[-1]
            return e.pitch_offset_deg, e.velocity_scale

        for i in range(len(self.entries) - 1):
            e1, e2 = self.entries[i], self.entries[i + 1]
            if e1.distance_m <= distance <= e2.distance_m:
                t = (distance - e1.distance_m) / (e2.distance_m - e1.distance_m)
                pitch = e1.pitch_offset_deg + t * (e2.pitch_offset_deg - e1.pitch_offset_deg)
                vel = e1.velocity_scale + t * (e2.velocity_scale - e1.velocity_scale)
                return pitch, vel

        return 0.0, 1.0

    def save(self, filename: str) -> None:
        data = [
            {
                "distance_m": e.distance_m,
                "pitch_offset_deg": e.pitch_offset_deg,
                "velocity_scale": e.velocity_scale,
            }
            for e in self.entries
        ]
        with open(filename, "w") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load(filename: str) -> CorrectionTable:
        table = CorrectionTable()
        with open(filename) as f:
            data = json.load(f)
        for entry in data:
            table.add_entry(
                entry["distance_m"],
                entry["pitch_offset_deg"],
                entry["velocity_scale"],
            )
        return table

    def to_java(self) -> str:
        """Render the table as a Java ``double[][]`` literal for the robot code."""
        lines = [
            "// Auto-generated correction table",
            "// {distance_m, pitch_offset_deg, velocity_scale}",
            "private static final double[][] CORRECTIONS = {",
        ]
        for e in self.entries:
            lines.append(
                f"    {{{e.distance_m}, {e.pitch_offset_deg:.4f}, {e.velocity_scale:.4f}}},"
            )
        lines.append("};")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Full shot solver
# ---------------------------------------------------------------------------


class ShotSolver:
    """Combines the analytical solver with a correction table.

    The output of :meth:`solve_dual` is what gets handed to the robot's
    turret controllers. The same algorithm should be mirrored in Java.
    """

    # Minimum yaw spread (deg) between the two trajectories so they don't
    # collide mid-flight.
    MIN_DUAL_YAW_SPREAD_DEG = 2.0

    def __init__(
        self,
        config: RobotConfig,
        corrections: CorrectionTable | None = None,
    ) -> None:
        self.config = config
        self.corrections = corrections or CorrectionTable()

    def solve_single(
        self,
        shooter_pos: np.ndarray,
        target_pos: np.ndarray,
        robot_vel: np.ndarray | None = None,
    ) -> ShotParams:
        """Solve for a single turret.

        Args:
            shooter_pos: ``[x, y, z]`` of the shooter in the field frame.
            target_pos:  ``[x, y, z]`` of the target in the field frame.
            robot_vel:   Optional ``[vx, vy]`` for shoot-on-the-move.
        """
        if robot_vel is None:
            robot_vel = np.array([0.0, 0.0])

        dx = target_pos[0] - shooter_pos[0]
        dy = target_pos[1] - shooter_pos[1]
        horizontal_dist = float(np.sqrt(dx**2 + dy**2))
        height_diff = float(target_pos[2] - shooter_pos[2])

        pitch_analytical, vel_analytical, flight_time = AnalyticalSolver.solve(
            horizontal_dist, height_diff
        )

        pitch_offset, vel_scale = self.corrections.get_corrections(horizontal_dist)
        pitch = pitch_analytical + pitch_offset
        velocity = vel_analytical * vel_scale

        yaw = AnalyticalSolver.compute_yaw(
            shooter_pos[0],
            shooter_pos[1],
            target_pos[0],
            target_pos[1],
            robot_vel[0],
            robot_vel[1],
            flight_time,
        )

        rpm = velocity / self.config.rpm_to_velocity

        return ShotParams(
            yaw_deg=yaw,
            pitch_deg=pitch,
            velocity_mps=velocity,
            rpm=rpm,
            flight_time_s=flight_time,
        )

    def solve_dual(
        self,
        robot_pos: np.ndarray,
        robot_heading: float,
        target_pos: np.ndarray,
        robot_vel: np.ndarray | None = None,
    ) -> tuple[ShotParams, ShotParams]:
        """Solve for both turrets simultaneously.

        Yaws are nudged outward when the natural shot lines are too close
        together so the two balls don't collide in flight.
        """
        cos_h = float(np.cos(robot_heading))
        sin_h = float(np.sin(robot_heading))

        def to_field(t: TurretPosition) -> np.ndarray:
            field_x = robot_pos[0] + t.x * cos_h - t.y * sin_h
            field_y = robot_pos[1] + t.x * sin_h + t.y * cos_h
            return np.array([field_x, field_y, t.z])

        left_pos = to_field(self.config.left_turret)
        right_pos = to_field(self.config.right_turret)

        left_shot = self.solve_single(left_pos, target_pos, robot_vel)
        right_shot = self.solve_single(right_pos, target_pos, robot_vel)

        # Push yaws apart if needed to keep trajectories from crossing.
        yaw_spread = right_shot.yaw_deg - left_shot.yaw_deg
        min_spread = self.MIN_DUAL_YAW_SPREAD_DEG
        if abs(yaw_spread) < min_spread:
            offset = (min_spread - abs(yaw_spread)) / 2
            left_shot = _replace_yaw(left_shot, left_shot.yaw_deg - offset)
            right_shot = _replace_yaw(right_shot, right_shot.yaw_deg + offset)

        return left_shot, right_shot


def _replace_yaw(shot: ShotParams, new_yaw_deg: float) -> ShotParams:
    return ShotParams(
        yaw_deg=new_yaw_deg,
        pitch_deg=shot.pitch_deg,
        velocity_mps=shot.velocity_mps,
        rpm=shot.rpm,
        flight_time_s=shot.flight_time_s,
    )


# ---------------------------------------------------------------------------
# Correction table generator
# ---------------------------------------------------------------------------


def generate_correction_table(
    target_height: float = 72 * INCHES_TO_METERS,
    shooter_height: float = 0.5,
    flywheel_rpm: float = 4000.0,
    distances: Sequence[float] | None = None,
    verbose: bool = True,
) -> CorrectionTable:
    """Build a correction table by simulating each distance with full physics.

    The table is dense by default - 31 entries every 0.25 m from 1.5 m
    to 9.0 m - which is plenty for linear interpolation on the robot.
    """
    # Avoid an import cycle - physics.py imports nothing from solver.py
    # but solver.py is the package's "public" entry point.
    from .physics import PhysicsSimulator

    if distances is None:
        distances = [1.5 + 0.25 * i for i in range(31)]

    sim = PhysicsSimulator()
    table = CorrectionTable()
    height_diff = target_height - shooter_height

    if verbose:
        print("Generating correction table...")
        print(f"{'Distance':<10} {'Analytical':<20} {'Result':<40}")
        print("-" * 70)

    for dist in distances:
        pitch_a, vel_a, _flight_time = AnalyticalSolver.solve(dist, height_diff)

        pitch_rad = np.radians(pitch_a)
        launch_vel = np.array(
            [
                vel_a * np.cos(pitch_rad),
                0.0,
                vel_a * np.sin(pitch_rad),
            ]
        )
        launch_pos = np.array([0.0, 0.0, shooter_height])

        # Rough flywheel-to-ball spin transfer.
        spin_rps = flywheel_rpm / 60 * 0.3

        times, positions = sim.simulate(launch_pos, launch_vel, spin_rps)
        landing = sim.find_landing(times, positions, target_height)

        if landing is None:
            if verbose:
                print(f"{dist:<10.1f} shot didn't reach target - skipping")
            continue

        _, pos_sim = landing
        actual_dist = float(pos_sim[0])

        velocity_scale = dist / actual_dist if actual_dist > 0.1 else 1.0
        # Empirical pitch tweak - Magnus tends to add lift at higher speeds,
        # so we ask for a touch less pitch as exit velocity climbs.
        pitch_offset = -0.5 * (vel_a - 10) / 5

        table.add_entry(dist, pitch_offset, velocity_scale)

        if verbose:
            print(
                f"{dist:<10.1f} p={pitch_a:5.1f}deg v={vel_a:4.1f}  "
                f"landed={actual_dist:5.2f}m  "
                f"Δp={pitch_offset:+.2f}deg ×v={velocity_scale:.3f}"
            )

    if verbose:
        print(f"\nGenerated {len(table.entries)} correction entries")

    return table


if __name__ == "__main__":
    table = generate_correction_table()
    print("\n" + "=" * 50)
    print("Generated Java code:")
    print("=" * 50)
    print(table.to_java())
    table.save("corrections.json")
    print("\nSaved to corrections.json")
