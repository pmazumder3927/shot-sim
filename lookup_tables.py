"""
Lookup table generator for robot code.

Generates precomputed shot parameters that can be loaded into
WPILib Java code using InterpolatingTreeMap or similar structures.

Output formats:
- JSON for easy parsing
- Java code generation for direct copy-paste
- CSV for analysis
"""

import numpy as np
import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional
from pathlib import Path

from physics_advanced import (
    AdvancedProjectileParams, FlywheelConfig, compute_trajectory_with_flywheel
)
from calibration import CalibrationParams
from turret import DualTurretRobot, INCHES_TO_METERS
from optimizer import ShotOptimizer, OptimizationConfig, DualShotSolution


def _convert_numpy_types(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    # Check for numpy scalar types
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: _convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_numpy_types(item) for item in obj]
    else:
        return obj


@dataclass
class ShotTableEntry:
    """
    A single entry in the shot lookup table.
    """
    # Input: distance and angle to target
    distance: float  # meters
    angle_offset: float  # degrees, 0 = straight on

    # Output: shot parameters for each turret
    left_yaw: float  # degrees
    left_pitch: float  # degrees (hood angle)
    left_rpm: float  # flywheel RPM
    left_exit_velocity: float  # m/s

    right_yaw: float  # degrees
    right_pitch: float  # degrees
    right_rpm: float  # flywheel RPM
    right_exit_velocity: float  # m/s

    # Metadata
    flight_time: float  # seconds (average of both)
    min_separation: float  # meters
    is_valid: bool

    def to_dict(self) -> dict:
        """Convert to dictionary with native Python types for JSON serialization."""
        data = asdict(self)
        # Convert numpy types to native Python types
        return _convert_numpy_types(data)


@dataclass
class VelocityCompensationEntry:
    """
    Velocity compensation factors for shoot-on-move.
    """
    # Input conditions
    distance: float  # meters
    robot_speed: float  # m/s

    # Compensation outputs (additive to base shot)
    yaw_compensation_per_vy: float  # degrees per m/s of lateral velocity
    pitch_compensation_per_vx: float  # degrees per m/s of forward velocity
    rpm_compensation_per_vx: float  # RPM per m/s of forward velocity

    def to_dict(self) -> dict:
        """Convert to dictionary with native Python types for JSON serialization."""
        data = asdict(self)
        # Convert numpy types to native Python types
        return _convert_numpy_types(data)


class LookupTableGenerator:
    """
    Generates lookup tables for robot code.
    """

    def __init__(
        self,
        target_position: np.ndarray,
        turret_separation_inches: float = 20.0,
        shooter_height: float = 0.5,
        calibration_params: CalibrationParams = None
    ):
        self.target_position = np.array(target_position)
        self.turret_separation = turret_separation_inches * INCHES_TO_METERS
        self.shooter_height = shooter_height
        self.calibration = calibration_params or CalibrationParams()

        # Create robot model
        self.robot = DualTurretRobot(
            turret_separation=self.turret_separation,
            shooter_height=self.shooter_height
        )

    def _velocity_to_rpm(self, exit_velocity: float) -> float:
        """Convert exit velocity to flywheel RPM."""
        # Inverse of rpm_to_velocity calculation
        wheel_radius = 0.051  # m
        surface_speed = exit_velocity / self.calibration.velocity_scale
        surface_speed -= self.calibration.velocity_offset
        surface_speed /= self.calibration.rpm_to_velocity_ratio

        rpm = (surface_speed / wheel_radius) * 60 / (2 * np.pi)
        return rpm

    def generate_shot_entry(
        self,
        distance: float,
        angle_offset: float
    ) -> ShotTableEntry:
        """
        Generate a single shot table entry.

        Args:
            distance: Distance to target (meters)
            angle_offset: Angle offset from straight-on (degrees)

        Returns:
            ShotTableEntry with optimized parameters
        """
        # Position robot
        angle_rad = np.radians(angle_offset)
        target = self.target_position

        robot_x = target[0] - distance * np.cos(angle_rad)
        robot_y = target[1] - distance * np.sin(angle_rad)

        # Robot heading toward target
        heading = np.arctan2(target[1] - robot_y, target[0] - robot_x)

        self.robot.set_state(
            position=np.array([robot_x, robot_y, 0.0]),
            heading=heading
        )

        # Optimize shot
        config = OptimizationConfig(target_position=target)
        optimizer = ShotOptimizer(self.robot, config)
        solution = optimizer.optimize(method='local')

        # Convert to table entry
        return ShotTableEntry(
            distance=distance,
            angle_offset=angle_offset,
            left_yaw=np.degrees(solution.left_shot.yaw),
            left_pitch=np.degrees(solution.left_shot.pitch),
            left_rpm=self._velocity_to_rpm(solution.left_shot.exit_speed),
            left_exit_velocity=solution.left_shot.exit_speed,
            right_yaw=np.degrees(solution.right_shot.yaw),
            right_pitch=np.degrees(solution.right_shot.pitch),
            right_rpm=self._velocity_to_rpm(solution.right_shot.exit_speed),
            right_exit_velocity=solution.right_shot.exit_speed,
            flight_time=(solution.left_shot.flight_time + solution.right_shot.flight_time) / 2,
            min_separation=solution.min_separation,
            is_valid=solution.is_valid
        )

    def generate_table(
        self,
        distances: List[float] = None,
        angles: List[float] = None,
        verbose: bool = True
    ) -> List[ShotTableEntry]:
        """
        Generate full lookup table.

        Args:
            distances: List of distances to compute (meters)
            angles: List of angle offsets to compute (degrees)
            verbose: Print progress

        Returns:
            List of ShotTableEntry
        """
        if distances is None:
            distances = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]

        if angles is None:
            angles = [-45, -30, -15, 0, 15, 30, 45]

        entries = []
        total = len(distances) * len(angles)
        count = 0

        for dist in distances:
            for angle in angles:
                count += 1
                if verbose:
                    print(f"\rGenerating {count}/{total}: d={dist}m, a={angle}°", end="")

                try:
                    entry = self.generate_shot_entry(dist, angle)
                    entries.append(entry)
                except Exception as e:
                    if verbose:
                        print(f"\nWarning: Failed for d={dist}, a={angle}: {e}")

        if verbose:
            print(f"\nGenerated {len(entries)} entries")

        return entries

    def generate_velocity_compensation_table(
        self,
        distances: List[float] = None,
        speeds: List[float] = None
    ) -> List[VelocityCompensationEntry]:
        """
        Generate velocity compensation factors for shoot-on-move.
        """
        if distances is None:
            distances = [3.0, 4.0, 5.0, 6.0, 7.0]

        if speeds is None:
            speeds = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

        entries = []

        for dist in distances:
            for speed in speeds:
                # Compute shots with different velocities to find compensation
                # Baseline: stationary
                self.robot.set_state(
                    position=np.array([self.target_position[0] - dist, self.target_position[1], 0]),
                    heading=0.0
                )
                config = OptimizationConfig(target_position=self.target_position)
                optimizer = ShotOptimizer(self.robot, config)
                base_solution = optimizer.optimize()

                # With forward velocity
                self.robot.velocity = np.array([speed, 0, 0])
                fwd_solution = optimizer.optimize()

                # With lateral velocity
                self.robot.velocity = np.array([0, speed, 0])
                lat_solution = optimizer.optimize()

                # Compute compensation factors
                yaw_comp = (np.degrees(lat_solution.left_shot.yaw) -
                           np.degrees(base_solution.left_shot.yaw)) / speed

                pitch_comp = (np.degrees(fwd_solution.left_shot.pitch) -
                             np.degrees(base_solution.left_shot.pitch)) / speed

                rpm_base = self._velocity_to_rpm(base_solution.left_shot.exit_speed)
                rpm_fwd = self._velocity_to_rpm(fwd_solution.left_shot.exit_speed)
                rpm_comp = (rpm_fwd - rpm_base) / speed

                entries.append(VelocityCompensationEntry(
                    distance=dist,
                    robot_speed=speed,
                    yaw_compensation_per_vy=yaw_comp,
                    pitch_compensation_per_vx=pitch_comp,
                    rpm_compensation_per_vx=rpm_comp
                ))

                # Reset robot velocity
                self.robot.velocity = np.array([0, 0, 0])

        return entries


class TableExporter:
    """
    Exports lookup tables in various formats.
    """

    @staticmethod
    def to_json(entries: List[ShotTableEntry], filename: str):
        """Export to JSON file."""
        data = [e.to_dict() for e in entries]
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Exported {len(entries)} entries to {filename}")

    @staticmethod
    def to_csv(entries: List[ShotTableEntry], filename: str):
        """Export to CSV file."""
        if not entries:
            return

        headers = list(entries[0].to_dict().keys())

        with open(filename, 'w') as f:
            f.write(','.join(headers) + '\n')
            for entry in entries:
                values = [str(v) for v in entry.to_dict().values()]
                f.write(','.join(values) + '\n')

        print(f"Exported {len(entries)} entries to {filename}")

    @staticmethod
    def to_java_interpolating_map(
        entries: List[ShotTableEntry],
        filename: str,
        class_name: str = "ShotLookupTables"
    ):
        """
        Generate Java code for WPILib InterpolatingTreeMap.

        This generates code that can be directly used in your robot project.
        """
        # Group entries by angle for separate maps
        angles = sorted(set(e.angle_offset for e in entries))

        java_code = f'''package frc.robot.subsystems.shooter;

import edu.wpi.first.math.interpolation.InterpolatingDoubleTreeMap;

/**
 * Auto-generated shot lookup tables.
 * Generated by shot-sim Python optimizer.
 *
 * Usage:
 *   double distance = getDistanceToTarget();
 *   double rpm = rpmTable.get(distance);
 *   double pitch = pitchTable.get(distance);
 */
public class {class_name} {{

'''

        # Generate maps for each angle
        for angle in angles:
            angle_entries = [e for e in entries if e.angle_offset == angle]
            angle_suffix = f"Angle{int(angle)}".replace("-", "Neg")

            java_code += f'''
    // ========================================
    // Tables for angle offset: {angle}°
    // ========================================

    public static final InterpolatingDoubleTreeMap leftRpmTable{angle_suffix} = new InterpolatingDoubleTreeMap();
    public static final InterpolatingDoubleTreeMap leftPitchTable{angle_suffix} = new InterpolatingDoubleTreeMap();
    public static final InterpolatingDoubleTreeMap leftYawTable{angle_suffix} = new InterpolatingDoubleTreeMap();

    public static final InterpolatingDoubleTreeMap rightRpmTable{angle_suffix} = new InterpolatingDoubleTreeMap();
    public static final InterpolatingDoubleTreeMap rightPitchTable{angle_suffix} = new InterpolatingDoubleTreeMap();
    public static final InterpolatingDoubleTreeMap rightYawTable{angle_suffix} = new InterpolatingDoubleTreeMap();

    public static final InterpolatingDoubleTreeMap flightTimeTable{angle_suffix} = new InterpolatingDoubleTreeMap();

'''

        java_code += '''
    static {
'''

        for angle in angles:
            angle_entries = [e for e in entries if e.angle_offset == angle]
            angle_entries.sort(key=lambda x: x.distance)
            angle_suffix = f"Angle{int(angle)}".replace("-", "Neg")

            java_code += f'''
        // Angle offset: {angle}°
'''
            for entry in angle_entries:
                java_code += f'''        leftRpmTable{angle_suffix}.put({entry.distance}, {entry.left_rpm:.1f});
        leftPitchTable{angle_suffix}.put({entry.distance}, {entry.left_pitch:.2f});
        leftYawTable{angle_suffix}.put({entry.distance}, {entry.left_yaw:.2f});
        rightRpmTable{angle_suffix}.put({entry.distance}, {entry.right_rpm:.1f});
        rightPitchTable{angle_suffix}.put({entry.distance}, {entry.right_pitch:.2f});
        rightYawTable{angle_suffix}.put({entry.distance}, {entry.right_yaw:.2f});
        flightTimeTable{angle_suffix}.put({entry.distance}, {entry.flight_time:.4f});

'''

        java_code += '''    }

    /**
     * Get shot parameters for given distance and angle.
     * Interpolates between nearest table entries.
     *
     * @param distance Distance to target in meters
     * @param angleOffset Angle offset from straight-on in degrees
     * @return ShotParameters with interpolated values
     */
    public static ShotParameters getShotParams(double distance, double angleOffset) {
        // Find nearest angle tables and interpolate
        // For simplicity, this example uses the closest angle
        // A more sophisticated version would interpolate between angles

'''

        # Add angle selection logic
        for i, angle in enumerate(angles):
            angle_suffix = f"Angle{int(angle)}".replace("-", "Neg")
            if i == 0:
                java_code += f'''        if (angleOffset <= {(angle + angles[min(i+1, len(angles)-1)]) / 2}) {{
            return new ShotParameters(
                leftRpmTable{angle_suffix}.get(distance),
                leftPitchTable{angle_suffix}.get(distance),
                leftYawTable{angle_suffix}.get(distance),
                rightRpmTable{angle_suffix}.get(distance),
                rightPitchTable{angle_suffix}.get(distance),
                rightYawTable{angle_suffix}.get(distance),
                flightTimeTable{angle_suffix}.get(distance)
            );
        }}
'''
            elif i == len(angles) - 1:
                java_code += f'''        else {{
            return new ShotParameters(
                leftRpmTable{angle_suffix}.get(distance),
                leftPitchTable{angle_suffix}.get(distance),
                leftYawTable{angle_suffix}.get(distance),
                rightRpmTable{angle_suffix}.get(distance),
                rightPitchTable{angle_suffix}.get(distance),
                rightYawTable{angle_suffix}.get(distance),
                flightTimeTable{angle_suffix}.get(distance)
            );
        }}
'''
            else:
                next_angle = angles[i+1]
                java_code += f'''        else if (angleOffset <= {(angle + next_angle) / 2}) {{
            return new ShotParameters(
                leftRpmTable{angle_suffix}.get(distance),
                leftPitchTable{angle_suffix}.get(distance),
                leftYawTable{angle_suffix}.get(distance),
                rightRpmTable{angle_suffix}.get(distance),
                rightPitchTable{angle_suffix}.get(distance),
                rightYawTable{angle_suffix}.get(distance),
                flightTimeTable{angle_suffix}.get(distance)
            );
        }}
'''

        java_code += '''    }

    /**
     * Container for shot parameters.
     */
    public static class ShotParameters {
        public final double leftRpm;
        public final double leftPitch;
        public final double leftYaw;
        public final double rightRpm;
        public final double rightPitch;
        public final double rightYaw;
        public final double flightTime;

        public ShotParameters(
            double leftRpm, double leftPitch, double leftYaw,
            double rightRpm, double rightPitch, double rightYaw,
            double flightTime
        ) {
            this.leftRpm = leftRpm;
            this.leftPitch = leftPitch;
            this.leftYaw = leftYaw;
            this.rightRpm = rightRpm;
            this.rightPitch = rightPitch;
            this.rightYaw = rightYaw;
            this.flightTime = flightTime;
        }
    }
}
'''

        with open(filename, 'w') as f:
            f.write(java_code)

        print(f"Generated Java code: {filename}")

    @staticmethod
    def to_java_velocity_compensation(
        entries: List[VelocityCompensationEntry],
        filename: str,
        class_name: str = "VelocityCompensation"
    ):
        """Generate Java code for velocity compensation tables."""

        java_code = f'''package frc.robot.subsystems.shooter;

import edu.wpi.first.math.interpolation.InterpolatingDoubleTreeMap;

/**
 * Velocity compensation tables for shoot-on-move.
 * Apply these adjustments to base shot parameters when robot is moving.
 *
 * Usage:
 *   double vx = robotVelocityX;  // forward velocity
 *   double vy = robotVelocityY;  // lateral velocity
 *   double distance = getDistanceToTarget();
 *
 *   double yawAdjust = yawCompPerVy.get(distance) * vy;
 *   double pitchAdjust = pitchCompPerVx.get(distance) * vx;
 *   double rpmAdjust = rpmCompPerVx.get(distance) * vx;
 */
public class {class_name} {{

    // Yaw compensation per m/s of lateral velocity
    public static final InterpolatingDoubleTreeMap yawCompPerVy = new InterpolatingDoubleTreeMap();

    // Pitch compensation per m/s of forward velocity
    public static final InterpolatingDoubleTreeMap pitchCompPerVx = new InterpolatingDoubleTreeMap();

    // RPM compensation per m/s of forward velocity
    public static final InterpolatingDoubleTreeMap rpmCompPerVx = new InterpolatingDoubleTreeMap();

    static {{
'''

        # Average compensation across speeds for each distance
        distances = sorted(set(e.distance for e in entries))

        for dist in distances:
            dist_entries = [e for e in entries if e.distance == dist]
            avg_yaw = np.mean([e.yaw_compensation_per_vy for e in dist_entries])
            avg_pitch = np.mean([e.pitch_compensation_per_vx for e in dist_entries])
            avg_rpm = np.mean([e.rpm_compensation_per_vx for e in dist_entries])

            java_code += f'''        yawCompPerVy.put({dist}, {avg_yaw:.4f});
        pitchCompPerVx.put({dist}, {avg_pitch:.4f});
        rpmCompPerVx.put({dist}, {avg_rpm:.2f});

'''

        java_code += '''    }

    /**
     * Apply velocity compensation to base shot parameters.
     *
     * @param basePitch Base pitch from lookup table (degrees)
     * @param baseYaw Base yaw from lookup table (degrees)
     * @param baseRpm Base RPM from lookup table
     * @param distance Distance to target (meters)
     * @param robotVx Robot forward velocity (m/s, positive = toward target)
     * @param robotVy Robot lateral velocity (m/s, positive = left)
     * @return Compensated parameters [pitch, yaw, rpm]
     */
    public static double[] compensate(
        double basePitch, double baseYaw, double baseRpm,
        double distance, double robotVx, double robotVy
    ) {
        double pitchAdjust = pitchCompPerVx.get(distance) * robotVx;
        double yawAdjust = yawCompPerVy.get(distance) * robotVy;
        double rpmAdjust = rpmCompPerVx.get(distance) * robotVx;

        return new double[] {
            basePitch + pitchAdjust,
            baseYaw + yawAdjust,
            baseRpm + rpmAdjust
        };
    }
}
'''

        with open(filename, 'w') as f:
            f.write(java_code)

        print(f"Generated Java code: {filename}")


# ============================================================================
# Main generation workflow
# ============================================================================

def generate_all_tables(
    target_position: np.ndarray,
    output_dir: str = ".",
    turret_separation_inches: float = 20.0,
    shooter_height: float = 0.5,
    calibration_params: CalibrationParams = None
):
    """
    Generate all lookup tables and export in multiple formats.

    Args:
        target_position: [x, y, z] target position in meters
        output_dir: Directory for output files
        turret_separation_inches: Distance between turrets
        shooter_height: Height of shooters above ground
        calibration_params: Calibrated physics parameters
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("GENERATING SHOT LOOKUP TABLES")
    print("="*60)

    # Create generator
    generator = LookupTableGenerator(
        target_position=target_position,
        turret_separation_inches=turret_separation_inches,
        shooter_height=shooter_height,
        calibration_params=calibration_params
    )

    # Generate main shot table
    print("\n[1/3] Generating shot parameters table...")
    shot_entries = generator.generate_table(
        distances=[2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0],
        angles=[-45, -30, -15, 0, 15, 30, 45]
    )

    # Generate velocity compensation table
    print("\n[2/3] Generating velocity compensation table...")
    vel_entries = generator.generate_velocity_compensation_table()

    # Export
    print("\n[3/3] Exporting tables...")
    TableExporter.to_json(shot_entries, str(output_path / "shot_table.json"))
    TableExporter.to_csv(shot_entries, str(output_path / "shot_table.csv"))
    TableExporter.to_java_interpolating_map(
        shot_entries,
        str(output_path / "ShotLookupTables.java")
    )
    TableExporter.to_java_velocity_compensation(
        vel_entries,
        str(output_path / "VelocityCompensation.java")
    )

    # Summary
    valid_count = sum(1 for e in shot_entries if e.is_valid)
    print("\n" + "="*60)
    print("GENERATION COMPLETE")
    print("="*60)
    print(f"Total entries: {len(shot_entries)}")
    print(f"Valid entries: {valid_count} ({100*valid_count/len(shot_entries):.1f}%)")
    print(f"\nOutput files:")
    print(f"  - {output_path / 'shot_table.json'}")
    print(f"  - {output_path / 'shot_table.csv'}")
    print(f"  - {output_path / 'ShotLookupTables.java'}")
    print(f"  - {output_path / 'VelocityCompensation.java'}")

    return shot_entries, vel_entries


if __name__ == "__main__":
    # Example: Generate tables for a target at (8.23, 4.115, 2.0)
    target = np.array([8.23, 4.115, 2.0])

    generate_all_tables(
        target_position=target,
        output_dir="./output",
        turret_separation_inches=20.0,
        shooter_height=0.5
    )
