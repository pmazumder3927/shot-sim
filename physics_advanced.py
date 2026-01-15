"""
Advanced physics module with Magnus effect and spin dynamics.
Models realistic flywheel shooter behavior including:
- Air drag
- Magnus effect (lift from backspin)
- Spin decay during flight
- Flywheel-to-ball spin transfer
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Callable
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from enum import Enum


# Physical constants
GRAVITY = 9.81  # m/s^2
AIR_DENSITY = 1.225  # kg/m^3 at sea level, 20°C
AIR_VISCOSITY = 1.81e-5  # Pa·s (dynamic viscosity)


class SpinAxis(Enum):
    """Spin axis orientation."""
    BACKSPIN = "backspin"  # Typical flywheel - spin axis horizontal, perpendicular to velocity
    TOPSPIN = "topspin"
    SIDESPIN_LEFT = "sidespin_left"
    SIDESPIN_RIGHT = "sidespin_right"


@dataclass
class FlywheelConfig:
    """
    Configuration for flywheel shooter mechanics.
    Used to compute ball spin from flywheel state.
    """
    # Flywheel geometry
    wheel_radius: float = 0.051  # m (2 inch radius wheel)
    wheel_count: int = 2  # number of flywheels contacting ball

    # Spin transfer efficiency
    # Ratio of ball surface speed to flywheel surface speed
    # Typically 0.3-0.6 depending on compression and grip
    spin_transfer_ratio: float = 0.4

    # Compression affects spin transfer
    # Higher compression = more grip = higher transfer
    compression_factor: float = 1.0

    def compute_ball_spin(
        self,
        flywheel_rpm: float,
        ball_radius: float,
        exit_velocity: float
    ) -> float:
        """
        Compute ball angular velocity (rad/s) from flywheel RPM.

        The ball spin depends on:
        - Flywheel surface speed
        - Ball-flywheel contact mechanics
        - Exit velocity (affects contact time)

        Args:
            flywheel_rpm: Flywheel speed in RPM
            ball_radius: Ball radius in meters
            exit_velocity: Ball exit speed in m/s

        Returns:
            Ball angular velocity in rad/s (positive = backspin)
        """
        # Flywheel surface speed
        flywheel_omega = flywheel_rpm * 2 * np.pi / 60  # rad/s
        flywheel_surface_speed = flywheel_omega * self.wheel_radius

        # Ball surface speed from spin
        # Surface speed difference drives the spin
        effective_transfer = self.spin_transfer_ratio * self.compression_factor
        ball_surface_speed = flywheel_surface_speed * effective_transfer

        # Ball angular velocity
        ball_omega = ball_surface_speed / ball_radius

        return ball_omega

    def rpm_to_exit_velocity(self, flywheel_rpm: float) -> float:
        """
        Estimate exit velocity from flywheel RPM.
        This is approximate - real relationship depends on shooter geometry.
        """
        # Surface speed gives rough upper bound
        flywheel_omega = flywheel_rpm * 2 * np.pi / 60
        surface_speed = flywheel_omega * self.wheel_radius

        # Exit velocity is typically 60-80% of surface speed
        return surface_speed * 0.7


@dataclass
class AdvancedProjectileParams:
    """
    Extended projectile parameters including spin physics.
    """
    # Basic properties - 2026 game piece: 5.9" diameter ball
    mass: float = 0.235  # kg (adjust when actual mass is known)
    radius: float = 0.075  # m (5.9" diameter / 2 = 2.95" = 0.075m)

    # Drag properties
    drag_coefficient: float = 0.47  # Cd for sphere

    # Magnus effect properties
    # Lift coefficient scaling - empirically tuned
    # C_L = magnus_coefficient * spin_parameter
    # where spin_parameter = (omega * r) / v
    magnus_coefficient: float = 1.0  # Tunable parameter

    # Spin decay - ball spin decreases due to air friction
    # omega(t) = omega_0 * exp(-spin_decay_rate * t)
    spin_decay_rate: float = 0.5  # 1/s, tunable

    # Advanced drag model toggle
    use_reynolds_drag: bool = False  # Use Re-dependent Cd

    @property
    def cross_sectional_area(self) -> float:
        return np.pi * self.radius ** 2

    @property
    def moment_of_inertia(self) -> float:
        """Moment of inertia for solid sphere."""
        return (2/5) * self.mass * self.radius ** 2

    def get_drag_coefficient(self, velocity: float) -> float:
        """
        Get drag coefficient, optionally Reynolds-dependent.
        """
        if not self.use_reynolds_drag:
            return self.drag_coefficient

        # Reynolds number
        Re = (AIR_DENSITY * velocity * 2 * self.radius) / AIR_VISCOSITY

        # Empirical Cd vs Re for sphere (simplified)
        if Re < 1:
            return 24 / max(Re, 0.1)
        elif Re < 1000:
            return 24/Re + 6/(1 + np.sqrt(Re)) + 0.4
        elif Re < 200000:
            return 0.44
        else:
            # Drag crisis
            return 0.1

    def get_lift_coefficient(self, spin_parameter: float) -> float:
        """
        Compute lift coefficient from spin parameter.

        Spin parameter S = (omega * r) / v

        Empirical relationship (Bearman & Harvey, others):
        C_L ≈ 1.0 * S for S < 0.5
        C_L saturates around 0.4-0.6 for high spin
        """
        # Linear region with saturation
        C_L = self.magnus_coefficient * spin_parameter
        return min(C_L, 0.6)  # Saturation limit


@dataclass
class SpinState:
    """Tracks spin state during flight."""
    omega: float  # Angular velocity magnitude (rad/s)
    axis: np.ndarray  # Spin axis unit vector

    def decayed(self, dt: float, decay_rate: float) -> 'SpinState':
        """Return new spin state after decay."""
        new_omega = self.omega * np.exp(-decay_rate * dt)
        return SpinState(new_omega, self.axis.copy())


class AdvancedTrajectory:
    """
    Trajectory computation with full physics:
    - Gravity
    - Air drag (optionally Re-dependent)
    - Magnus effect (lift from spin)
    - Spin decay
    """

    def __init__(
        self,
        launch_position: np.ndarray,
        launch_velocity: np.ndarray,
        initial_spin: float,  # rad/s, positive = backspin
        spin_axis: np.ndarray = None,  # defaults to horizontal backspin
        projectile: AdvancedProjectileParams = None,
        dt: float = 0.001,
        max_time: float = 5.0
    ):
        self.launch_position = np.array(launch_position, dtype=float)
        self.launch_velocity = np.array(launch_velocity, dtype=float)
        self.initial_spin = initial_spin

        # Default spin axis for backspin (perpendicular to initial velocity, horizontal)
        if spin_axis is None:
            vel_horiz = np.array([launch_velocity[0], launch_velocity[1], 0])
            vel_horiz_norm = vel_horiz / (np.linalg.norm(vel_horiz) + 1e-10)
            # Backspin axis is horizontal, perpendicular to velocity direction
            # Cross product of velocity with up vector, then normalize
            self.spin_axis = np.cross(vel_horiz_norm, np.array([0, 0, 1]))
            if np.linalg.norm(self.spin_axis) < 0.01:
                self.spin_axis = np.array([0, 1, 0])  # Default if shooting straight up
            else:
                self.spin_axis = self.spin_axis / np.linalg.norm(self.spin_axis)
        else:
            self.spin_axis = np.array(spin_axis, dtype=float)
            self.spin_axis = self.spin_axis / np.linalg.norm(self.spin_axis)

        self.projectile = projectile or AdvancedProjectileParams()
        self.dt = dt
        self.max_time = max_time

        # Results storage
        self._times: List[float] = []
        self._positions: List[np.ndarray] = []
        self._velocities: List[np.ndarray] = []
        self._spins: List[float] = []
        self._ground_impact: Optional[Tuple[float, np.ndarray, np.ndarray, float]] = None

        self._compute_trajectory()

    def _derivatives(self, t: float, state: np.ndarray) -> np.ndarray:
        """
        Compute derivatives for ODE solver.
        State: [x, y, z, vx, vy, vz, omega]
        """
        pos = state[:3]
        vel = state[3:6]
        omega = state[6]  # Current spin rate

        speed = np.linalg.norm(vel)

        # Start with gravity
        accel = np.array([0.0, 0.0, -GRAVITY])

        if speed > 0.1:  # Avoid division by zero
            vel_unit = vel / speed

            # === DRAG FORCE ===
            Cd = self.projectile.get_drag_coefficient(speed)
            drag_magnitude = (0.5 * AIR_DENSITY * Cd *
                            self.projectile.cross_sectional_area * speed**2)
            drag_accel = -drag_magnitude / self.projectile.mass * vel_unit
            accel += drag_accel

            # === MAGNUS FORCE ===
            if omega > 1:  # Only compute if significant spin
                # Spin parameter
                S = (omega * self.projectile.radius) / speed

                # Lift coefficient
                C_L = self.projectile.get_lift_coefficient(S)

                # Magnus force direction: perpendicular to both velocity and spin axis
                # F_magnus = 0.5 * rho * A * C_L * v^2 * (spin_axis × vel_unit)
                magnus_direction = np.cross(self.spin_axis, vel_unit)
                magnus_dir_norm = np.linalg.norm(magnus_direction)

                if magnus_dir_norm > 0.01:
                    magnus_direction = magnus_direction / magnus_dir_norm

                    magnus_magnitude = (0.5 * AIR_DENSITY * C_L *
                                       self.projectile.cross_sectional_area * speed**2)
                    magnus_accel = magnus_magnitude / self.projectile.mass * magnus_direction
                    accel += magnus_accel

        # Spin decay
        omega_dot = -self.projectile.spin_decay_rate * omega

        return np.concatenate([vel, accel, [omega_dot]])

    def _hit_ground(self, t: float, state: np.ndarray) -> float:
        """Event: ground contact."""
        return state[2]

    _hit_ground.terminal = True
    _hit_ground.direction = -1

    def _compute_trajectory(self):
        """Integrate equations of motion."""
        initial_state = np.concatenate([
            self.launch_position,
            self.launch_velocity,
            [self.initial_spin]
        ])

        t_eval = np.arange(0, self.max_time, self.dt)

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
            self._velocities.append(solution.y[3:6, i].copy())
            self._spins.append(solution.y[6, i])

        # If we hit the ground, append the exact impact state (t may not be in t_eval)
        try:
            if solution.t_events and len(solution.t_events[0]) > 0:
                t_impact = float(solution.t_events[0][0])
                impact_state = solution.sol(t_impact)
                impact_pos = impact_state[:3].copy()
                impact_vel = impact_state[3:6].copy()
                impact_spin = float(impact_state[6])

                self._ground_impact = (t_impact, impact_pos, impact_vel, impact_spin)

                if not self._times or abs(self._times[-1] - t_impact) > 1e-9:
                    self._times.append(t_impact)
                    self._positions.append(impact_pos.copy())
                    self._velocities.append(impact_vel.copy())
                    self._spins.append(impact_spin)
        except Exception:
            self._ground_impact = None

        self._solution = solution

    @property
    def duration(self) -> float:
        if self._ground_impact is not None:
            return self._ground_impact[0]
        return self._times[-1] if self._times else 0.0

    @property
    def ground_impact(self) -> Optional[Tuple[float, np.ndarray, np.ndarray, float]]:
        """
        Returns exact first ground impact as (time, position, velocity, spin),
        or None if the trajectory did not hit the ground within max_time.
        """
        if self._ground_impact is None:
            return None
        t, pos, vel, spin = self._ground_impact
        return float(t), pos.copy(), vel.copy(), float(spin)

    @property
    def apex(self) -> Tuple[float, np.ndarray]:
        """Returns (time, position) of highest point."""
        max_z_idx = np.argmax([p[2] for p in self._positions])
        return self._times[max_z_idx], self._positions[max_z_idx].copy()

    @property
    def points(self) -> List[Tuple[float, np.ndarray, np.ndarray, float]]:
        """Returns list of (time, position, velocity, spin) tuples."""
        return list(zip(self._times, self._positions, self._velocities, self._spins))

    def position_at_time(self, t: float) -> Optional[np.ndarray]:
        if t < 0 or t > self.duration:
            return None
        return self._solution.sol(t)[:3]

    def state_at_time(self, t: float) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """Returns (position, velocity, spin) at time t."""
        if t < 0 or t > self.duration:
            return None
        state = self._solution.sol(t)
        return state[:3], state[3:6], state[6]

    def find_height_crossing(
        self,
        target_z: float,
        descending_only: bool = True
    ) -> List[Tuple[float, np.ndarray, np.ndarray]]:
        """
        Find crossings at target height.
        Returns list of (time, position, velocity) tuples.
        """
        crossings = []

        for i in range(1, len(self._times)):
            z_prev = self._positions[i-1][2]
            z_curr = self._positions[i][2]

            if (z_prev - target_z) * (z_curr - target_z) < 0:
                t_prev = self._times[i-1]
                t_curr = self._times[i]

                def height_diff(t):
                    return self._solution.sol(t)[2] - target_z

                try:
                    t_cross = brentq(height_diff, t_prev, t_curr)
                    state = self._solution.sol(t_cross)
                    pos, vel = state[:3], state[3:6]

                    is_descending = vel[2] < 0

                    if descending_only and not is_descending:
                        continue

                    crossings.append((t_cross, pos, vel))
                except ValueError:
                    pass

        return crossings


def compare_trajectories_drag_vs_magnus(
    launch_pos: np.ndarray,
    launch_vel: np.ndarray,
    spin_rpm: float,
    ball_radius: float = 0.075  # 5.9" diameter / 2
) -> Tuple[AdvancedTrajectory, AdvancedTrajectory]:
    """
    Compare trajectory with drag only vs drag + Magnus.
    Useful for understanding Magnus contribution.
    """
    spin_rad_s = spin_rpm * 2 * np.pi / 60

    # Drag only (zero spin)
    traj_drag = AdvancedTrajectory(
        launch_pos, launch_vel,
        initial_spin=0,
        projectile=AdvancedProjectileParams()
    )

    # Drag + Magnus
    traj_magnus = AdvancedTrajectory(
        launch_pos, launch_vel,
        initial_spin=spin_rad_s,
        projectile=AdvancedProjectileParams()
    )

    return traj_drag, traj_magnus


# ============================================================================
# Utility functions for common FRC scenarios
# ============================================================================

def estimate_flywheel_spin(
    flywheel_rpm: float,
    ball_radius: float = 0.075,  # 5.9" diameter / 2
    wheel_radius: float = 0.051,
    transfer_efficiency: float = 0.4
) -> float:
    """
    Quick estimate of ball spin from flywheel RPM.

    Returns:
        Ball spin in rad/s
    """
    flywheel_omega = flywheel_rpm * 2 * np.pi / 60
    flywheel_surface_speed = flywheel_omega * wheel_radius
    ball_surface_speed = flywheel_surface_speed * transfer_efficiency
    ball_omega = ball_surface_speed / ball_radius
    return ball_omega


def compute_trajectory_with_flywheel(
    launch_position: np.ndarray,
    yaw: float,  # radians
    pitch: float,  # radians
    flywheel_rpm: float,
    exit_velocity: float,  # m/s
    robot_velocity: np.ndarray = None,
    projectile: AdvancedProjectileParams = None,
    flywheel_config: FlywheelConfig = None
) -> AdvancedTrajectory:
    """
    Compute trajectory given shooter parameters.

    This is the main function for computing realistic trajectories
    from actual robot shooter settings.
    """
    projectile = projectile or AdvancedProjectileParams()
    flywheel_config = flywheel_config or FlywheelConfig()

    # Compute launch velocity
    vx = exit_velocity * np.cos(pitch) * np.cos(yaw)
    vy = exit_velocity * np.cos(pitch) * np.sin(yaw)
    vz = exit_velocity * np.sin(pitch)
    launch_vel = np.array([vx, vy, vz])

    # Add robot velocity
    if robot_velocity is not None:
        launch_vel += np.array(robot_velocity)

    # Compute ball spin from flywheel
    ball_spin = flywheel_config.compute_ball_spin(
        flywheel_rpm, projectile.radius, exit_velocity
    )

    return AdvancedTrajectory(
        launch_position,
        launch_vel,
        initial_spin=ball_spin,
        projectile=projectile
    )
