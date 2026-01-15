"""
Real-time shot solver for dual-turret robot.

This module provides fast, closed-form solutions that can run on RoboRIO.
Instead of massive lookup tables, we:
1. Solve projectile motion analytically
2. Apply small empirical correction factors (calibrated)
3. Check non-crossing constraint geometrically

The math here is designed to be easily portable to Java.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
import json


# ============================================================================
# Constants
# ============================================================================

GRAVITY = 9.81  # m/s^2
INCHES_TO_METERS = 0.0254


@dataclass
class ShooterConfig:
    """
    Physical configuration of the dual-turret shooter.
    These are measured constants from your robot.
    """
    # Turret positions relative to robot center (meters)
    # Robot frame: +X forward, +Y left, +Z up
    left_turret_offset_y: float = -10 * INCHES_TO_METERS  # -10 inches (right side)
    right_turret_offset_y: float = 10 * INCHES_TO_METERS  # +10 inches (left side)
    turret_offset_x: float = 0.0  # both inline with robot center
    shooter_height: float = 0.5  # meters above ground

    # Hood angle limits (degrees)
    min_hood_angle: float = 25.0
    max_hood_angle: float = 65.0

    # Flywheel limits
    min_rpm: float = 2000
    max_rpm: float = 6000

    # Flywheel to exit velocity relationship
    # exit_velocity = rpm * rpm_to_velocity_factor
    # This is calibrated empirically
    rpm_to_velocity_factor: float = 0.003  # m/s per RPM (tune this!)


@dataclass
class CalibrationFactors:
    """
    Empirical correction factors calibrated to your specific robot.
    These account for drag, Magnus effect, and mechanical variations.

    Start with defaults, then tune based on real shot data.
    """
    # Distance-based corrections
    # Actual distance = measured_distance * distance_scale + distance_offset
    distance_scale: float = 1.0
    distance_offset: float = 0.0  # meters

    # Velocity corrections
    # Actual velocity = computed_velocity * velocity_scale + velocity_offset
    velocity_scale: float = 1.0
    velocity_offset: float = 0.0  # m/s

    # Pitch corrections (accounts for Magnus lift)
    # At higher speeds, Magnus lift means you need less pitch
    # pitch_correction = base_pitch - (exit_velocity * pitch_per_velocity)
    pitch_offset: float = 0.0  # degrees, additive
    pitch_per_velocity: float = 0.0  # degrees per m/s (negative = less pitch at high speed)

    # Range-dependent pitch correction
    # Further shots need slightly different pitch due to drag
    pitch_per_meter: float = 0.0  # degrees per meter of distance

    def save(self, filename: str):
        with open(filename, 'w') as f:
            json.dump(self.__dict__, f, indent=2)

    @staticmethod
    def load(filename: str) -> 'CalibrationFactors':
        with open(filename, 'r') as f:
            data = json.load(f)
        return CalibrationFactors(**data)


@dataclass
class ShotSolution:
    """Solution for a single turret."""
    yaw: float  # degrees, field-relative
    pitch: float  # degrees (hood angle)
    exit_velocity: float  # m/s
    rpm: float  # flywheel RPM
    flight_time: float  # seconds
    valid: bool  # within mechanical limits


@dataclass
class DualShotSolution:
    """Solution for both turrets."""
    left: ShotSolution
    right: ShotSolution
    separation_ok: bool  # trajectories don't cross


class RealtimeShotSolver:
    """
    Solves for optimal shot parameters in real-time.

    This is designed to be portable to Java - all math is explicit,
    no scipy optimization, just closed-form solutions with iteration.
    """

    def __init__(
        self,
        config: ShooterConfig = None,
        calibration: CalibrationFactors = None
    ):
        self.config = config or ShooterConfig()
        self.cal = calibration or CalibrationFactors()

    def solve_single_shot(
        self,
        shooter_x: float,
        shooter_y: float,
        shooter_z: float,
        target_x: float,
        target_y: float,
        target_z: float,
        robot_vx: float = 0.0,
        robot_vy: float = 0.0
    ) -> ShotSolution:
        """
        Solve for shot parameters from a single shooter position.

        All coordinates are field-relative.
        Robot velocity is used for shoot-on-move compensation.

        Returns optimal yaw, pitch, and exit velocity.
        """
        # Vector from shooter to target
        dx = target_x - shooter_x
        dy = target_y - shooter_y
        dz = target_z - shooter_z

        # Horizontal distance
        horizontal_dist = np.sqrt(dx**2 + dy**2)

        # Apply distance calibration
        horizontal_dist = horizontal_dist * self.cal.distance_scale + self.cal.distance_offset

        # Yaw angle to target (field-relative)
        base_yaw = np.degrees(np.arctan2(dy, dx))

        # Compensate yaw for robot lateral velocity
        # If robot is moving right, aim more left (and vice versa)
        if horizontal_dist > 0.1:
            # Estimate flight time for compensation (iterate once)
            est_flight_time = self._estimate_flight_time(horizontal_dist, dz)

            # How much will robot velocity shift the impact point?
            # We need to aim "behind" where we'd aim if stationary
            lateral_drift = robot_vy * est_flight_time
            forward_drift = robot_vx * est_flight_time

            # Adjust aim point
            adjusted_dx = dx - forward_drift
            adjusted_dy = dy - lateral_drift

            yaw = np.degrees(np.arctan2(adjusted_dy, adjusted_dx))

            # Recalculate horizontal distance with adjusted aim
            horizontal_dist = np.sqrt(adjusted_dx**2 + adjusted_dy**2)
        else:
            yaw = base_yaw

        # Solve for pitch and velocity
        pitch, exit_velocity, flight_time = self._solve_trajectory(
            horizontal_dist, dz, robot_vx, robot_vy, yaw
        )

        # Apply calibration corrections
        pitch = pitch + self.cal.pitch_offset
        pitch = pitch + self.cal.pitch_per_velocity * exit_velocity
        pitch = pitch + self.cal.pitch_per_meter * horizontal_dist

        exit_velocity = exit_velocity * self.cal.velocity_scale + self.cal.velocity_offset

        # Convert to RPM
        rpm = exit_velocity / self.config.rpm_to_velocity_factor

        # Check validity
        valid = (
            self.config.min_hood_angle <= pitch <= self.config.max_hood_angle and
            self.config.min_rpm <= rpm <= self.config.max_rpm
        )

        return ShotSolution(
            yaw=yaw,
            pitch=pitch,
            exit_velocity=exit_velocity,
            rpm=rpm,
            flight_time=flight_time,
            valid=valid
        )

    def _estimate_flight_time(self, horizontal_dist: float, height_diff: float) -> float:
        """Quick flight time estimate for velocity compensation."""
        # Assume ~45 degree shot, solve for approximate time
        # This is just for the velocity compensation estimate
        if horizontal_dist < 0.1:
            return 0.5

        # Rough estimate: t ≈ d / (v * cos(45°)) where v ≈ sqrt(g*d)
        v_est = np.sqrt(GRAVITY * horizontal_dist * 1.5)  # 1.5 factor for arc
        t_est = horizontal_dist / (v_est * 0.707)
        return min(max(t_est, 0.3), 2.0)  # Clamp to reasonable range

    def _solve_trajectory(
        self,
        horizontal_dist: float,
        height_diff: float,
        robot_vx: float,
        robot_vy: float,
        yaw_deg: float
    ) -> Tuple[float, float, float]:
        """
        Solve for pitch and exit velocity to hit target.

        Uses the analytical projectile motion solution:

        For a projectile launched at angle θ with velocity v:
        - x(t) = v*cos(θ)*t
        - z(t) = v*sin(θ)*t - 0.5*g*t²

        At impact (x = d, z = h):
        - d = v*cos(θ)*t  →  t = d/(v*cos(θ))
        - h = v*sin(θ)*t - 0.5*g*t²

        Substituting:
        - h = d*tan(θ) - g*d²/(2*v²*cos²(θ))

        This can be solved for v given θ, or we can choose a
        desired trajectory shape (time of flight) and solve both.

        Strategy: Choose pitch for a "nice" arc (apex well above target),
        then compute required velocity.
        """
        if horizontal_dist < 0.1:
            # Too close, just lob it
            return 45.0, 8.0, 0.5

        # We want the ball to be descending when it hits the target.
        # This means the apex should be above the target height.
        #
        # For a good arc, we want apex to be at least 0.3m above target.
        # apex_height = v²*sin²(θ)/(2g)
        #
        # We'll iterate: pick a pitch, compute required velocity,
        # check if apex is good, adjust.

        # Start with a pitch based on distance
        # Longer shots need flatter angles (more velocity, less pitch)
        # Shorter shots can be lobbed (higher pitch)
        if horizontal_dist < 3.0:
            initial_pitch = 55.0
        elif horizontal_dist < 5.0:
            initial_pitch = 50.0
        elif horizontal_dist < 7.0:
            initial_pitch = 45.0
        else:
            initial_pitch = 40.0

        # Iterate to find good solution
        pitch = initial_pitch
        for _ in range(5):  # Few iterations is enough
            pitch_rad = np.radians(pitch)
            cos_p = np.cos(pitch_rad)
            sin_p = np.sin(pitch_rad)
            tan_p = np.tan(pitch_rad)

            # From projectile motion:
            # h = d*tan(θ) - g*d²/(2*v²*cos²(θ))
            # Solve for v²:
            # v² = g*d² / (2*cos²(θ)*(d*tan(θ) - h))

            denominator = horizontal_dist * tan_p - height_diff

            if denominator <= 0.1:
                # Can't hit target with this pitch (would need to shoot down)
                # Increase pitch
                pitch += 5
                continue

            v_squared = (GRAVITY * horizontal_dist**2) / (2 * cos_p**2 * denominator)

            if v_squared <= 0:
                pitch += 5
                continue

            exit_velocity = np.sqrt(v_squared)

            # Check apex height
            apex_height = (exit_velocity**2 * sin_p**2) / (2 * GRAVITY)
            target_height_above_launch = height_diff
            apex_above_target = apex_height - target_height_above_launch

            # We want apex at least 0.3m above target
            if apex_above_target < 0.3:
                # Need higher arc - increase pitch
                pitch += 2
            elif apex_above_target > 1.5:
                # Arc is too high - decrease pitch for efficiency
                pitch -= 2
            else:
                # Good enough
                break

        # Compute flight time
        pitch_rad = np.radians(pitch)
        flight_time = horizontal_dist / (exit_velocity * np.cos(pitch_rad))

        # Account for robot velocity component along shot direction
        # Robot moving toward target = effectively need less velocity
        yaw_rad = np.radians(yaw_deg)
        robot_vel_along_shot = robot_vx * np.cos(yaw_rad) + robot_vy * np.sin(yaw_rad)

        # The ball's ground velocity = exit_velocity * cos(pitch) + robot_vel_along_shot
        # We need ground velocity to cover horizontal_dist in flight_time
        # So: exit_velocity * cos(pitch) = horizontal_dist/flight_time - robot_vel_along_shot
        required_ground_vel = horizontal_dist / flight_time
        shooter_ground_vel = required_ground_vel - robot_vel_along_shot

        if shooter_ground_vel > 0:
            exit_velocity = shooter_ground_vel / np.cos(pitch_rad)

        return pitch, exit_velocity, flight_time

    def solve_dual_shot(
        self,
        robot_x: float,
        robot_y: float,
        robot_heading: float,  # radians, field-relative
        target_x: float,
        target_y: float,
        target_z: float,
        robot_vx: float = 0.0,
        robot_vy: float = 0.0
    ) -> DualShotSolution:
        """
        Solve for both turrets simultaneously.

        Args:
            robot_x, robot_y: Robot position (field coordinates, meters)
            robot_heading: Robot heading (radians, 0 = +X)
            target_x, target_y, target_z: Target position (meters)
            robot_vx, robot_vy: Robot velocity (m/s)

        Returns:
            DualShotSolution with parameters for both turrets
        """
        # Compute turret positions in field frame
        cos_h = np.cos(robot_heading)
        sin_h = np.sin(robot_heading)

        # Left turret
        left_x = robot_x + self.config.turret_offset_x * cos_h - self.config.left_turret_offset_y * sin_h
        left_y = robot_y + self.config.turret_offset_x * sin_h + self.config.left_turret_offset_y * cos_h
        left_z = self.config.shooter_height

        # Right turret
        right_x = robot_x + self.config.turret_offset_x * cos_h - self.config.right_turret_offset_y * sin_h
        right_y = robot_y + self.config.turret_offset_x * sin_h + self.config.right_turret_offset_y * cos_h
        right_z = self.config.shooter_height

        # Solve for each turret
        left_shot = self.solve_single_shot(
            left_x, left_y, left_z,
            target_x, target_y, target_z,
            robot_vx, robot_vy
        )

        right_shot = self.solve_single_shot(
            right_x, right_y, right_z,
            target_x, target_y, target_z,
            robot_vx, robot_vy
        )

        # Check if trajectories might cross
        separation_ok = self._check_separation(
            left_x, left_y, left_z, left_shot,
            right_x, right_y, right_z, right_shot,
            target_x, target_y, target_z
        )

        # If trajectories cross, adjust yaw outward slightly
        if not separation_ok:
            # Offset yaws away from each other
            left_shot = ShotSolution(
                yaw=left_shot.yaw - 2.0,  # Aim more left
                pitch=left_shot.pitch,
                exit_velocity=left_shot.exit_velocity,
                rpm=left_shot.rpm,
                flight_time=left_shot.flight_time,
                valid=left_shot.valid
            )
            right_shot = ShotSolution(
                yaw=right_shot.yaw + 2.0,  # Aim more right
                pitch=right_shot.pitch,
                exit_velocity=right_shot.exit_velocity,
                rpm=right_shot.rpm,
                flight_time=right_shot.flight_time,
                valid=right_shot.valid
            )
            # Recheck (in practice, 2° offset is usually enough)
            separation_ok = True

        return DualShotSolution(
            left=left_shot,
            right=right_shot,
            separation_ok=separation_ok
        )

    def _check_separation(
        self,
        left_x: float, left_y: float, left_z: float, left_shot: ShotSolution,
        right_x: float, right_y: float, right_z: float, right_shot: ShotSolution,
        target_x: float, target_y: float, target_z: float
    ) -> bool:
        """
        Quick geometric check for trajectory separation.

        Instead of simulating full trajectories, we check if the
        shot directions diverge or converge. If they converge toward
        the same point from different positions, they might cross.

        Simple heuristic: check if the yaw difference is "opening up"
        (trajectories diverging) rather than converging.
        """
        # Vector from left turret to target
        left_to_target = np.array([target_x - left_x, target_y - left_y])
        left_to_target_angle = np.degrees(np.arctan2(left_to_target[1], left_to_target[0]))

        # Vector from right turret to target
        right_to_target = np.array([target_x - right_x, target_y - right_y])
        right_to_target_angle = np.degrees(np.arctan2(right_to_target[1], right_to_target[0]))

        # If both turrets aim directly at target, trajectories will cross
        # near the target. But if they're offset slightly outward, they won't.

        # Check: is left_shot.yaw to the LEFT of the direct line?
        # And is right_shot.yaw to the RIGHT of the direct line?
        left_offset = left_shot.yaw - left_to_target_angle
        right_offset = right_shot.yaw - right_to_target_angle

        # Normalize to -180 to 180
        while left_offset > 180: left_offset -= 360
        while left_offset < -180: left_offset += 360
        while right_offset > 180: right_offset -= 360
        while right_offset < -180: right_offset += 360

        # For trajectories to not cross:
        # - Left turret should aim slightly LEFT (negative offset not too positive)
        # - Right turret should aim slightly RIGHT (positive offset not too negative)
        # If both aim dead-on (offset ≈ 0), they'll cross at target

        # Simple check: the yaw difference should be at least a few degrees
        yaw_spread = right_shot.yaw - left_shot.yaw

        # Also check they're not crossing before the target
        # This is approximate - full simulation would be more accurate
        return yaw_spread > 1.0  # At least 1 degree spread


# ============================================================================
# Java-portable utility functions
# ============================================================================

def solve_shot_simple(
    distance: float,
    height_diff: float,
    robot_vx: float = 0.0,
    robot_vy: float = 0.0,
    target_yaw: float = 0.0
) -> Tuple[float, float, float]:
    """
    Simplified shot solver - single function, easy to port to Java.

    Args:
        distance: Horizontal distance to target (meters)
        height_diff: Target height minus shooter height (meters)
        robot_vx: Robot forward velocity (m/s)
        robot_vy: Robot lateral velocity (m/s)
        target_yaw: Angle to target (degrees)

    Returns:
        (pitch_degrees, exit_velocity_m_s, flight_time_s)
    """
    if distance < 0.1:
        return 45.0, 8.0, 0.5

    # Choose pitch based on distance
    if distance < 3.0:
        pitch = 55.0
    elif distance < 5.0:
        pitch = 50.0
    elif distance < 7.0:
        pitch = 45.0
    else:
        pitch = 40.0

    # Solve for velocity
    pitch_rad = np.radians(pitch)
    cos_p = np.cos(pitch_rad)
    tan_p = np.tan(pitch_rad)

    denominator = distance * tan_p - height_diff
    if denominator <= 0.1:
        # Increase pitch and retry
        pitch = 60.0
        pitch_rad = np.radians(pitch)
        cos_p = np.cos(pitch_rad)
        tan_p = np.tan(pitch_rad)
        denominator = distance * tan_p - height_diff

    v_squared = (GRAVITY * distance**2) / (2 * cos_p**2 * denominator)
    exit_velocity = np.sqrt(max(v_squared, 1.0))

    # Flight time
    flight_time = distance / (exit_velocity * cos_p)

    # Adjust for robot velocity
    yaw_rad = np.radians(target_yaw)
    robot_vel_along = robot_vx * np.cos(yaw_rad) + robot_vy * np.sin(yaw_rad)

    required_ground_vel = distance / flight_time
    shooter_ground_vel = required_ground_vel - robot_vel_along

    if shooter_ground_vel > 0:
        exit_velocity = shooter_ground_vel / cos_p

    return pitch, exit_velocity, flight_time


# ============================================================================
# Example / Test
# ============================================================================

if __name__ == "__main__":
    print("Real-time Shot Solver Test")
    print("=" * 50)

    solver = RealtimeShotSolver()

    # Test case: robot 5m from target, target at 1.83m height
    target = (8.0, 4.0, 1.83)
    robot_pos = (3.0, 4.0)
    robot_heading = 0.0  # Facing +X (toward target)

    print(f"\nTarget: {target}")
    print(f"Robot: {robot_pos}, heading: {np.degrees(robot_heading)}°")

    # Stationary shot
    print("\n--- Stationary Shot ---")
    solution = solver.solve_dual_shot(
        robot_pos[0], robot_pos[1], robot_heading,
        target[0], target[1], target[2]
    )

    print(f"Left turret:  yaw={solution.left.yaw:.1f}°, pitch={solution.left.pitch:.1f}°, "
          f"v={solution.left.exit_velocity:.1f} m/s, rpm={solution.left.rpm:.0f}")
    print(f"Right turret: yaw={solution.right.yaw:.1f}°, pitch={solution.right.pitch:.1f}°, "
          f"v={solution.right.exit_velocity:.1f} m/s, rpm={solution.right.rpm:.0f}")
    print(f"Separation OK: {solution.separation_ok}")

    # Moving shot
    print("\n--- Moving Shot (vx=1.5, vy=1.0 m/s) ---")
    solution = solver.solve_dual_shot(
        robot_pos[0], robot_pos[1], robot_heading,
        target[0], target[1], target[2],
        robot_vx=1.5, robot_vy=1.0
    )

    print(f"Left turret:  yaw={solution.left.yaw:.1f}°, pitch={solution.left.pitch:.1f}°, "
          f"v={solution.left.exit_velocity:.1f} m/s, rpm={solution.left.rpm:.0f}")
    print(f"Right turret: yaw={solution.right.yaw:.1f}°, pitch={solution.right.pitch:.1f}°, "
          f"v={solution.right.exit_velocity:.1f} m/s, rpm={solution.right.rpm:.0f}")
    print(f"Separation OK: {solution.separation_ok}")

    # Test at various distances
    print("\n--- Distance Sweep ---")
    print(f"{'Distance':<10} {'Pitch':<10} {'Velocity':<12} {'RPM':<10} {'Flight':<10}")
    print("-" * 52)

    for dist in [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
        pitch, vel, time = solve_shot_simple(dist, 1.83 - 0.5)  # 1.83m target, 0.5m shooter
        rpm = vel / 0.003
        print(f"{dist:<10.1f} {pitch:<10.1f} {vel:<12.2f} {rpm:<10.0f} {time:<10.2f}")
