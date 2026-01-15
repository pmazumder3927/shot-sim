"""
Core physics module for projectile trajectory computation.
Handles 3D ballistic trajectories with optional air resistance.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# Physical constants
GRAVITY = 9.81  # m/s^2 (can adjust for carpet friction effects)
AIR_DENSITY = 1.225  # kg/m^3 at sea level


@dataclass
class ProjectileParams:
    """Parameters describing the projectile (game piece)."""
    mass: float = 0.235  # kg (adjust when actual mass is known)
    radius: float = 0.075  # m (5.9" diameter / 2 = 2.95" = 0.075m)
    drag_coefficient: float = 0.47  # sphere approximation

    @property
    def cross_sectional_area(self) -> float:
        return np.pi * self.radius ** 2

    @property
    def drag_factor(self) -> float:
        """Precomputed drag factor: 0.5 * rho * Cd * A / m"""
        return (0.5 * AIR_DENSITY * self.drag_coefficient *
                self.cross_sectional_area / self.mass)


@dataclass
class TrajectoryPoint:
    """A single point along a trajectory."""
    time: float
    position: np.ndarray  # [x, y, z]
    velocity: np.ndarray  # [vx, vy, vz]

    @property
    def x(self) -> float:
        return self.position[0]

    @property
    def y(self) -> float:
        return self.position[1]

    @property
    def z(self) -> float:
        return self.position[2]

    @property
    def speed(self) -> float:
        return np.linalg.norm(self.velocity)

    @property
    def is_descending(self) -> bool:
        """True if projectile is on descending arc (z-velocity negative)."""
        return self.velocity[2] < 0


class Trajectory:
    """
    Represents a complete projectile trajectory.
    Uses field-relative coordinates:
      - X: field length direction (positive toward target)
      - Y: field width direction (lateral)
      - Z: vertical (up)
    """

    def __init__(
        self,
        launch_position: np.ndarray,
        launch_velocity: np.ndarray,
        projectile: ProjectileParams = None,
        use_drag: bool = True,
        dt: float = 0.001,
        max_time: float = 5.0
    ):
        self.launch_position = np.array(launch_position, dtype=float)
        self.launch_velocity = np.array(launch_velocity, dtype=float)
        self.projectile = projectile or ProjectileParams()
        self.use_drag = use_drag
        self.dt = dt
        self.max_time = max_time

        # Compute trajectory
        self._times: List[float] = []
        self._positions: List[np.ndarray] = []
        self._velocities: List[np.ndarray] = []
        self._compute_trajectory()

    def _derivatives(self, t: float, state: np.ndarray) -> np.ndarray:
        """Compute derivatives for ODE solver."""
        pos = state[:3]
        vel = state[3:]

        # Gravity
        accel = np.array([0.0, 0.0, -GRAVITY])

        # Air drag (opposes velocity)
        if self.use_drag:
            speed = np.linalg.norm(vel)
            if speed > 0:
                drag_accel = -self.projectile.drag_factor * speed * vel
                accel += drag_accel

        return np.concatenate([vel, accel])

    def _hit_ground(self, t: float, state: np.ndarray) -> float:
        """Event function: returns 0 when z = 0 (ground hit)."""
        return state[2]  # z position

    _hit_ground.terminal = True
    _hit_ground.direction = -1  # Only trigger when going down

    def _compute_trajectory(self):
        """Integrate equations of motion to compute full trajectory."""
        initial_state = np.concatenate([self.launch_position, self.launch_velocity])

        # Time points for evaluation
        t_eval = np.arange(0, self.max_time, self.dt)

        # Solve ODE
        solution = solve_ivp(
            self._derivatives,
            (0, self.max_time),
            initial_state,
            method='RK45',
            t_eval=t_eval,
            events=self._hit_ground,
            dense_output=True
        )

        self._times = solution.t.tolist()
        for i in range(len(solution.t)):
            self._positions.append(solution.y[:3, i].copy())
            self._velocities.append(solution.y[3:, i].copy())

        # Store dense output for interpolation
        self._solution = solution

    @property
    def points(self) -> List[TrajectoryPoint]:
        """Get all trajectory points."""
        return [
            TrajectoryPoint(t, pos.copy(), vel.copy())
            for t, pos, vel in zip(self._times, self._positions, self._velocities)
        ]

    @property
    def duration(self) -> float:
        """Total flight time."""
        return self._times[-1] if self._times else 0.0

    @property
    def apex(self) -> TrajectoryPoint:
        """Highest point in trajectory."""
        max_z_idx = np.argmax([p[2] for p in self._positions])
        return TrajectoryPoint(
            self._times[max_z_idx],
            self._positions[max_z_idx].copy(),
            self._velocities[max_z_idx].copy()
        )

    def position_at_time(self, t: float) -> Optional[np.ndarray]:
        """Get interpolated position at specific time."""
        if t < 0 or t > self.duration:
            return None
        return self._solution.sol(t)[:3]

    def velocity_at_time(self, t: float) -> Optional[np.ndarray]:
        """Get interpolated velocity at specific time."""
        if t < 0 or t > self.duration:
            return None
        return self._solution.sol(t)[3:]

    def state_at_time(self, t: float) -> Optional[TrajectoryPoint]:
        """Get full state at specific time."""
        if t < 0 or t > self.duration:
            return None
        state = self._solution.sol(t)
        return TrajectoryPoint(t, state[:3], state[3:])

    def find_height_crossing(
        self,
        target_z: float,
        descending_only: bool = True
    ) -> List[TrajectoryPoint]:
        """
        Find times when trajectory crosses a specific height.

        Args:
            target_z: Target height to find crossings for
            descending_only: If True, only return crossings on descending arc

        Returns:
            List of trajectory points at crossing times
        """
        crossings = []

        for i in range(1, len(self._times)):
            z_prev = self._positions[i-1][2]
            z_curr = self._positions[i][2]

            # Check if we crossed target height
            if (z_prev - target_z) * (z_curr - target_z) < 0:
                # Interpolate to find exact crossing time
                t_prev = self._times[i-1]
                t_curr = self._times[i]

                def height_diff(t):
                    return self._solution.sol(t)[2] - target_z

                try:
                    t_cross = brentq(height_diff, t_prev, t_curr)
                    state = self._solution.sol(t_cross)
                    point = TrajectoryPoint(t_cross, state[:3], state[3:])

                    if descending_only and not point.is_descending:
                        continue

                    crossings.append(point)
                except ValueError:
                    pass

        return crossings

    def find_xy_position_crossing(
        self,
        target_x: float,
        target_y: float,
        tolerance: float = 0.1
    ) -> List[TrajectoryPoint]:
        """
        Find times when trajectory passes near a specific (x, y) position.
        """
        crossings = []

        for i in range(1, len(self._times)):
            pos_prev = self._positions[i-1]
            pos_curr = self._positions[i]

            # Check horizontal distance to target
            dist_prev = np.sqrt((pos_prev[0] - target_x)**2 + (pos_prev[1] - target_y)**2)
            dist_curr = np.sqrt((pos_curr[0] - target_x)**2 + (pos_curr[1] - target_y)**2)

            # If we're getting closer then farther, we found a minimum
            if i >= 2:
                pos_prev2 = self._positions[i-2]
                dist_prev2 = np.sqrt((pos_prev2[0] - target_x)**2 + (pos_prev2[1] - target_y)**2)

                if dist_prev < dist_prev2 and dist_prev < dist_curr and dist_prev < tolerance:
                    point = TrajectoryPoint(
                        self._times[i-1],
                        pos_prev.copy(),
                        self._velocities[i-1].copy()
                    )
                    crossings.append(point)

        return crossings


def compute_launch_velocity(
    exit_speed: float,
    yaw_angle: float,
    pitch_angle: float,
    robot_velocity: np.ndarray = None
) -> np.ndarray:
    """
    Compute 3D launch velocity from shooter parameters.

    Args:
        exit_speed: Projectile exit speed from shooter (m/s)
        yaw_angle: Turret yaw angle, 0 = +X direction (radians)
        pitch_angle: Hood/elevation angle, 0 = horizontal (radians)
        robot_velocity: [vx, vy, vz] robot velocity to add (m/s)

    Returns:
        3D launch velocity vector [vx, vy, vz]
    """
    # Compute velocity components from spherical coordinates
    vx = exit_speed * np.cos(pitch_angle) * np.cos(yaw_angle)
    vy = exit_speed * np.cos(pitch_angle) * np.sin(yaw_angle)
    vz = exit_speed * np.sin(pitch_angle)

    launch_vel = np.array([vx, vy, vz])

    # Add robot velocity for shoot-on-the-move
    if robot_velocity is not None:
        launch_vel += np.array(robot_velocity)

    return launch_vel


def simple_trajectory_no_drag(
    launch_pos: np.ndarray,
    launch_vel: np.ndarray,
    target_z: float
) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """
    Quick analytical solution for trajectory without drag.
    Returns time and position of descending crossing at target_z.
    """
    z0 = launch_pos[2]
    vz0 = launch_vel[2]

    # z = z0 + vz0*t - 0.5*g*t^2
    # Solve for t when z = target_z
    # 0.5*g*t^2 - vz0*t + (target_z - z0) = 0

    a = 0.5 * GRAVITY
    b = -vz0
    c = target_z - z0

    discriminant = b**2 - 4*a*c

    if discriminant < 0:
        return None, None

    t1 = (-b - np.sqrt(discriminant)) / (2*a)
    t2 = (-b + np.sqrt(discriminant)) / (2*a)

    # Take the later time (descending)
    t = max(t1, t2)

    if t < 0:
        return None, None

    # Compute position
    x = launch_pos[0] + launch_vel[0] * t
    y = launch_pos[1] + launch_vel[1] * t
    z = target_z

    return t, np.array([x, y, z])
