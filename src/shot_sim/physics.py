"""Lightweight projectile simulator with drag and Magnus.

This is the "ground truth" used to build :class:`shot_sim.solver.CorrectionTable`
and to visualize trajectories. It uses a fixed-step Euler integrator because
the trajectories are short (< 3 s) and the speed matters more than the
precision - we just need something noticeably better than ``v^2/g`` for
table generation.

For a more careful integrator with Reynolds-dependent drag, see
:mod:`shot_sim.physics_advanced`.
"""

from __future__ import annotations

import numpy as np

GRAVITY = 9.81  # m/s^2
AIR_DENSITY = 1.225  # kg/m^3


class PhysicsSimulator:
    """Forward simulator for a single trajectory.

    All forces are computed in the field frame. Backspin generates lift via
    the Magnus effect, the magnitude of which scales with the spin
    parameter :math:`S = \\omega r / v` (clamped to a saturation limit).
    """

    def __init__(
        self,
        ball_mass: float = 0.235,
        ball_radius: float = 0.075,
        drag_coeff: float = 0.47,
        magnus_coeff: float = 0.5,
        spin_decay: float = 0.3,
    ) -> None:
        self.mass = ball_mass
        self.radius = ball_radius
        self.drag_coeff = drag_coeff
        self.magnus_coeff = magnus_coeff
        self.spin_decay = spin_decay

        self.area = float(np.pi * ball_radius**2)
        self.rho = AIR_DENSITY

    def simulate(
        self,
        launch_pos: np.ndarray,
        launch_vel: np.ndarray,
        spin_rps: float = 0.0,
        dt: float = 0.001,
        max_time: float = 3.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate the trajectory until ``z < 0`` or ``t > max_time``.

        Args:
            launch_pos: ``[x, y, z]`` launch position (m).
            launch_vel: ``[vx, vy, vz]`` launch velocity (m/s).
            spin_rps:   Initial backspin in revolutions per second.
            dt:         Integration step (s).
            max_time:   Hard cap on flight time (s).

        Returns:
            ``(times, positions)`` where ``positions`` is ``(N, 3)``.
        """
        times = [0.0]
        positions = [launch_pos.copy()]

        pos = launch_pos.copy()
        vel = launch_vel.copy()
        spin = spin_rps * 2 * np.pi  # rad/s

        t = 0.0
        while t < max_time and pos[2] > 0:
            accel = self._acceleration(vel, spin)
            vel = vel + accel * dt
            pos = pos + vel * dt
            spin = spin * np.exp(-self.spin_decay * dt)
            t += dt

            times.append(t)
            positions.append(pos.copy())

        return np.array(times), np.array(positions)

    def _acceleration(self, vel: np.ndarray, spin: float) -> np.ndarray:
        """Gravity + drag + Magnus, evaluated at the current state."""
        accel = np.array([0.0, 0.0, -GRAVITY])
        speed = float(np.linalg.norm(vel))

        if speed <= 0.1:
            return accel

        vel_hat = vel / speed

        # Quadratic drag.
        drag_mag = 0.5 * self.rho * self.drag_coeff * self.area * speed**2
        accel = accel - (drag_mag / self.mass) * vel_hat

        # Magnus (backspin -> lift).
        if spin > 1:
            vel_horiz = np.array([vel[0], vel[1], 0.0])
            horiz_speed = float(np.linalg.norm(vel_horiz))
            if horiz_speed > 0.1:
                spin_axis = np.cross(vel_horiz, np.array([0.0, 0.0, 1.0]))
                spin_axis = spin_axis / (np.linalg.norm(spin_axis) + 1e-10)

                magnus_dir = np.cross(spin_axis, vel_hat)

                spin_param = (spin * self.radius) / speed
                lift_coeff = min(self.magnus_coeff * spin_param, 0.5)

                magnus_mag = 0.5 * self.rho * lift_coeff * self.area * speed**2
                accel = accel + (magnus_mag / self.mass) * magnus_dir

        return accel

    @staticmethod
    def find_landing(
        times: np.ndarray,
        positions: np.ndarray,
        target_z: float,
    ) -> tuple[float, np.ndarray] | None:
        """First descending crossing of ``z = target_z``, linearly interpolated."""
        for i in range(1, len(positions)):
            z_prev = positions[i - 1, 2]
            z_curr = positions[i, 2]
            if z_prev >= target_z > z_curr:
                t_frac = (target_z - z_prev) / (z_curr - z_prev)
                t = times[i - 1] + t_frac * (times[i] - times[i - 1])
                pos = positions[i - 1] + t_frac * (positions[i] - positions[i - 1])
                return float(t), pos

        return None
