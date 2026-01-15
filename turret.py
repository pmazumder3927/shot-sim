"""
Turret model for dual-shooter robot configuration.
Each turret has yaw control, hood angle, and variable flywheel speed.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple
from physics import (
    Trajectory, ProjectileParams, compute_launch_velocity, TrajectoryPoint
)


# Convert inches to meters
INCHES_TO_METERS = 0.0254


@dataclass
class TurretConfig:
    """Physical configuration of a turret."""
    # Position relative to robot center (robot frame)
    position_robot_frame: np.ndarray  # [x, y, z] in meters

    # Yaw limits (radians, relative to robot forward)
    min_yaw: float = -np.pi
    max_yaw: float = np.pi

    # Hood/pitch limits (radians)
    min_pitch: float = np.radians(20)  # 20 degrees minimum
    max_pitch: float = np.radians(70)  # 70 degrees maximum

    # Flywheel speed limits (m/s exit velocity)
    min_exit_speed: float = 5.0
    max_exit_speed: float = 25.0

    # Shooter height offset from turret base
    shooter_height_offset: float = 0.15  # meters

    def __post_init__(self):
        self.position_robot_frame = np.array(self.position_robot_frame, dtype=float)


@dataclass
class TurretState:
    """Current state of a turret."""
    yaw: float = 0.0  # radians, field-relative
    pitch: float = np.radians(45)  # radians
    exit_speed: float = 15.0  # m/s


@dataclass
class ShotSolution:
    """Complete solution for a single turret shot."""
    turret_id: int
    yaw: float  # field-relative yaw angle (radians)
    pitch: float  # hood angle (radians)
    exit_speed: float  # flywheel exit velocity (m/s)
    launch_position: np.ndarray  # field position of launch point
    launch_velocity: np.ndarray  # 3D launch velocity
    trajectory: Optional[Trajectory] = None
    impact_point: Optional[TrajectoryPoint] = None
    flight_time: float = 0.0
    miss_distance: float = float('inf')  # distance from target at impact height

    @property
    def is_valid(self) -> bool:
        return self.miss_distance < 0.15  # within 15cm of target


class Turret:
    """
    Model of a single turret with yaw, hood angle, and flywheel control.
    """

    def __init__(
        self,
        turret_id: int,
        config: TurretConfig,
        projectile: ProjectileParams = None
    ):
        self.turret_id = turret_id
        self.config = config
        self.projectile = projectile or ProjectileParams()
        self.state = TurretState()

    def get_field_position(
        self,
        robot_position: np.ndarray,
        robot_heading: float
    ) -> np.ndarray:
        """
        Get turret launch position in field coordinates.

        Args:
            robot_position: [x, y, z] robot position in field frame
            robot_heading: Robot heading angle (radians, 0 = +X)

        Returns:
            [x, y, z] turret position in field frame
        """
        # Rotate turret position from robot frame to field frame
        cos_h = np.cos(robot_heading)
        sin_h = np.sin(robot_heading)

        turret_robot = self.config.position_robot_frame

        turret_field = np.array([
            turret_robot[0] * cos_h - turret_robot[1] * sin_h,
            turret_robot[0] * sin_h + turret_robot[1] * cos_h,
            turret_robot[2] + self.config.shooter_height_offset
        ])

        return robot_position + turret_field

    def compute_shot(
        self,
        yaw: float,
        pitch: float,
        exit_speed: float,
        robot_position: np.ndarray,
        robot_heading: float,
        robot_velocity: np.ndarray = None,
        target_position: np.ndarray = None,
        use_drag: bool = True
    ) -> ShotSolution:
        """
        Compute trajectory for given shot parameters.

        Args:
            yaw: Field-relative yaw angle (radians)
            pitch: Hood/elevation angle (radians)
            exit_speed: Flywheel exit speed (m/s)
            robot_position: Robot position in field frame
            robot_heading: Robot heading angle
            robot_velocity: [vx, vy, 0] robot velocity for shoot-on-move
            target_position: [x, y, z] target position for miss calculation
            use_drag: Whether to include air resistance

        Returns:
            ShotSolution with trajectory and impact data
        """
        # Get launch position
        launch_pos = self.get_field_position(robot_position, robot_heading)

        # Compute launch velocity (includes robot velocity if moving)
        launch_vel = compute_launch_velocity(
            exit_speed, yaw, pitch, robot_velocity
        )

        # Compute trajectory
        trajectory = Trajectory(
            launch_pos, launch_vel,
            projectile=self.projectile,
            use_drag=use_drag
        )

        # Find impact at target height
        impact_point = None
        miss_distance = float('inf')
        flight_time = 0.0

        if target_position is not None:
            target_z = target_position[2]
            crossings = trajectory.find_height_crossing(target_z, descending_only=True)

            if crossings:
                impact_point = crossings[0]
                flight_time = impact_point.time

                # Compute miss distance (horizontal distance from target)
                impact_xy = impact_point.position[:2]
                target_xy = target_position[:2]
                miss_distance = np.linalg.norm(impact_xy - target_xy)

        return ShotSolution(
            turret_id=self.turret_id,
            yaw=yaw,
            pitch=pitch,
            exit_speed=exit_speed,
            launch_position=launch_pos,
            launch_velocity=launch_vel,
            trajectory=trajectory,
            impact_point=impact_point,
            flight_time=flight_time,
            miss_distance=miss_distance
        )

    def clamp_parameters(
        self,
        yaw: float,
        pitch: float,
        exit_speed: float
    ) -> Tuple[float, float, float]:
        """Clamp shot parameters to valid ranges."""
        yaw = np.clip(yaw, self.config.min_yaw, self.config.max_yaw)
        pitch = np.clip(pitch, self.config.min_pitch, self.config.max_pitch)
        exit_speed = np.clip(
            exit_speed, self.config.min_exit_speed, self.config.max_exit_speed
        )
        return yaw, pitch, exit_speed


class DualTurretRobot:
    """
    Robot with two turrets for synchronized shooting.
    """

    def __init__(
        self,
        turret_separation: float = 20 * INCHES_TO_METERS,  # 20 inches
        shooter_height: float = 0.5,  # meters from ground
        projectile: ProjectileParams = None
    ):
        """
        Initialize dual turret robot.

        Args:
            turret_separation: Distance between turrets (meters)
            shooter_height: Height of shooters above ground
            projectile: Projectile parameters
        """
        self.turret_separation = turret_separation
        self.projectile = projectile or ProjectileParams()

        # Left turret (negative Y in robot frame)
        left_config = TurretConfig(
            position_robot_frame=np.array([0, -turret_separation/2, shooter_height])
        )

        # Right turret (positive Y in robot frame)
        right_config = TurretConfig(
            position_robot_frame=np.array([0, turret_separation/2, shooter_height])
        )

        self.left_turret = Turret(0, left_config, projectile)
        self.right_turret = Turret(1, right_config, projectile)
        self.turrets = [self.left_turret, self.right_turret]

        # Robot state
        self.position = np.array([0.0, 0.0, 0.0])
        self.heading = 0.0
        self.velocity = np.array([0.0, 0.0, 0.0])

    def set_state(
        self,
        position: np.ndarray,
        heading: float,
        velocity: np.ndarray = None
    ):
        """Set robot position, heading, and velocity."""
        self.position = np.array(position, dtype=float)
        self.heading = heading
        self.velocity = np.array(velocity if velocity is not None else [0, 0, 0], dtype=float)

    def get_turret_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get field positions of both turrets."""
        left_pos = self.left_turret.get_field_position(self.position, self.heading)
        right_pos = self.right_turret.get_field_position(self.position, self.heading)
        return left_pos, right_pos
