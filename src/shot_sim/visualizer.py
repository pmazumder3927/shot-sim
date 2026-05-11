"""Static plots that compare the analytical solver against the full sim.

Three figures get produced when this module is run as a script:

* ``shot_comparison_5m.png`` - 3D / side / top views at one distance,
  both turrets, with miss distances called out.
* ``distance_sweep.png``     - trajectories and landing errors across a
  range of distances.
* ``velocity_compensation.png`` - landing scatter for several robot
  velocities, showing the shoot-on-the-move lead working.

Useful as a sanity check after tweaking physics constants or
regenerating the correction table.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .physics import GRAVITY, PhysicsSimulator
from .solver import (
    INCHES_TO_METERS,
    CorrectionTable,
    RobotConfig,
    ShotSolver,
    TurretPosition,
    generate_correction_table,
)

DEFAULT_TARGET_HEIGHT = 72 * INCHES_TO_METERS
DEFAULT_SHOOTER_HEIGHT = 0.5
DEFAULT_FLYWHEEL_RPM = 4000.0
# Empirical flywheel->ball spin transfer used elsewhere in the project.
SPIN_TRANSFER_RATIO = 0.3


def create_default_robot() -> RobotConfig:
    """Default robot: two turrets 20 inches apart, 0.5 m off the ground."""
    return RobotConfig(
        left_turret=TurretPosition(x=0, y=-10 * INCHES_TO_METERS, z=DEFAULT_SHOOTER_HEIGHT),
        right_turret=TurretPosition(x=0, y=10 * INCHES_TO_METERS, z=DEFAULT_SHOOTER_HEIGHT),
        rpm_to_velocity=0.003,
    )


def _analytical_trajectory(
    pitch_deg: float,
    velocity: float,
    shooter_pos: np.ndarray,
    yaw_deg: float = 0.0,
    num_points: int = 100,
) -> np.ndarray:
    """Closed-form (no drag) trajectory, sampled at ``num_points`` points."""
    pitch_rad = np.radians(pitch_deg)
    yaw_rad = np.radians(yaw_deg)

    vx = velocity * np.cos(pitch_rad) * np.cos(yaw_rad)
    vy = velocity * np.cos(pitch_rad) * np.sin(yaw_rad)
    vz = velocity * np.sin(pitch_rad)

    # Time of flight (impact at z=0): -0.5 g t^2 + vz t + z0 = 0
    a = -0.5 * GRAVITY
    b = vz
    c = shooter_pos[2]
    discriminant = b**2 - 4 * a * c
    if discriminant < 0:
        t_total = 2.0
    else:
        t_total = (-b - np.sqrt(discriminant)) / (2 * a)

    times = np.linspace(0, t_total, num_points)
    positions = np.zeros((num_points, 3))
    positions[:, 0] = shooter_pos[0] + vx * times
    positions[:, 1] = shooter_pos[1] + vy * times
    positions[:, 2] = shooter_pos[2] + vz * times - 0.5 * GRAVITY * times**2
    return positions


def _build_launch_velocity(shot, robot_vx: float, robot_vy: float) -> np.ndarray:
    """Field-frame launch velocity from a :class:`ShotParams`."""
    pitch_rad = np.radians(shot.pitch_deg)
    yaw_rad = np.radians(shot.yaw_deg)
    return np.array(
        [
            shot.velocity_mps * np.cos(pitch_rad) * np.cos(yaw_rad) + robot_vx,
            shot.velocity_mps * np.cos(pitch_rad) * np.sin(yaw_rad) + robot_vy,
            shot.velocity_mps * np.sin(pitch_rad),
        ]
    )


class ShotVisualizer:
    """Static-figure visualizer for the shot solver."""

    def __init__(
        self,
        config: RobotConfig | None = None,
        corrections: CorrectionTable | None = None,
        target_height: float = DEFAULT_TARGET_HEIGHT,
    ) -> None:
        self.config = config or create_default_robot()
        self.corrections = corrections or CorrectionTable()
        self.target_height = target_height
        self.solver = ShotSolver(self.config, self.corrections)
        self.simulator = PhysicsSimulator()

    # ------------------------------------------------------------------
    # Single-distance comparison
    # ------------------------------------------------------------------

    def plot_comparison(
        self,
        distance: float,
        robot_vx: float = 0.0,
        robot_vy: float = 0.0,
        flywheel_rpm: float = DEFAULT_FLYWHEEL_RPM,
        show_both_turrets: bool = True,
        outfile: str | None = None,
    ) -> None:
        """Plot analytical vs. simulated trajectories at one distance."""
        fig = plt.figure(figsize=(15, 10))
        ax3d = fig.add_subplot(2, 2, 1, projection="3d")
        ax_side = fig.add_subplot(2, 2, 2)
        ax_top = fig.add_subplot(2, 2, 3)
        ax_info = fig.add_subplot(2, 2, 4)
        ax_info.axis("off")

        target_pos = np.array([distance, 0, self.target_height])
        robot_pos = np.array([0, 0])
        robot_vel = np.array([robot_vx, robot_vy])

        left_shot, right_shot = self.solver.solve_dual(robot_pos, 0.0, target_pos, robot_vel)

        if show_both_turrets:
            turrets = [
                ("Left", self.config.left_turret, left_shot, "red"),
                ("Right", self.config.right_turret, right_shot, "blue"),
            ]
        else:
            turrets = [("Center", self.config.left_turret, left_shot, "blue")]

        spin_rps = flywheel_rpm / 60 * SPIN_TRANSFER_RATIO
        info_text = (
            f"Target: ({distance:.1f}, 0, {self.target_height:.2f}) m\n"
            f"Robot vel: ({robot_vx:.1f}, {robot_vy:.1f}) m/s\n\n"
        )

        for name, turret, shot, color in turrets:
            shooter_pos = np.array([turret.x, turret.y, turret.z])

            analytical = _analytical_trajectory(
                shot.pitch_deg, shot.velocity_mps, shooter_pos, shot.yaw_deg
            )

            launch_vel = _build_launch_velocity(shot, robot_vx, robot_vy)
            times, sim_traj = self.simulator.simulate(shooter_pos, launch_vel, spin_rps)

            ax3d.plot(
                analytical[:, 0],
                analytical[:, 1],
                analytical[:, 2],
                "--",
                color=color,
                alpha=0.5,
                label=f"{name} analytical",
            )
            ax3d.plot(
                sim_traj[:, 0],
                sim_traj[:, 1],
                sim_traj[:, 2],
                "-",
                color=color,
                linewidth=2,
                label=f"{name} simulated",
            )

            ax_side.plot(analytical[:, 0], analytical[:, 2], "--", color=color, alpha=0.5)
            ax_side.plot(sim_traj[:, 0], sim_traj[:, 2], "-", color=color, linewidth=2, label=name)

            ax_top.plot(analytical[:, 0], analytical[:, 1], "--", color=color, alpha=0.5)
            ax_top.plot(sim_traj[:, 0], sim_traj[:, 1], "-", color=color, linewidth=2, label=name)

            ax3d.scatter(
                [shooter_pos[0]], [shooter_pos[1]], [shooter_pos[2]], c=color, s=100, marker="^"
            )
            ax_top.scatter([shooter_pos[0]], [shooter_pos[1]], c=color, s=100, marker="^")

            landing = self.simulator.find_landing(times, sim_traj, self.target_height)
            if landing is not None:
                t_land, pos_land = landing
                ax3d.scatter(
                    [pos_land[0]], [pos_land[1]], [pos_land[2]], c=color, s=100, marker="o"
                )
                ax_side.scatter([pos_land[0]], [pos_land[2]], c=color, s=100, marker="o")
                ax_top.scatter([pos_land[0]], [pos_land[1]], c=color, s=100, marker="o")

                miss_dist = float(
                    np.sqrt((pos_land[0] - target_pos[0]) ** 2 + (pos_land[1] - target_pos[1]) ** 2)
                )
                info_text += (
                    f"{name} Turret:\n"
                    f"  Yaw: {shot.yaw_deg:.1f} deg\n"
                    f"  Pitch: {shot.pitch_deg:.1f} deg\n"
                    f"  Velocity: {shot.velocity_mps:.1f} m/s\n"
                    f"  RPM: {shot.rpm:.0f}\n"
                    f"  Flight time: {t_land:.2f} s\n"
                    f"  Miss distance: {miss_dist:.3f} m\n\n"
                )

        # Target markers
        ax3d.scatter(
            [target_pos[0]],
            [target_pos[1]],
            [target_pos[2]],
            c="gold",
            s=200,
            marker="*",
            label="Target",
        )
        ax_side.axhline(y=self.target_height, color="gold", linestyle="--", alpha=0.7)
        ax_side.scatter([target_pos[0]], [target_pos[2]], c="gold", s=200, marker="*")
        ax_top.scatter([target_pos[0]], [target_pos[1]], c="gold", s=200, marker="*")
        theta = np.linspace(0, 2 * np.pi, 50)
        ax_top.plot(
            target_pos[0] + 0.3 * np.cos(theta),
            target_pos[1] + 0.3 * np.sin(theta),
            "gold",
            linewidth=2,
        )

        ax3d.set_xlabel("X (m)")
        ax3d.set_ylabel("Y (m)")
        ax3d.set_zlabel("Z (m)")
        ax3d.set_title("3D Trajectory View")
        ax3d.legend(loc="upper left", fontsize=8)

        ax_side.set_xlabel("X - Distance (m)")
        ax_side.set_ylabel("Z - Height (m)")
        ax_side.set_title("Side View")
        ax_side.legend()
        ax_side.grid(True, alpha=0.3)
        ax_side.set_ylim(0, max(3, self.target_height + 1))

        ax_top.set_xlabel("X - Distance (m)")
        ax_top.set_ylabel("Y - Lateral (m)")
        ax_top.set_title("Top View")
        ax_top.legend()
        ax_top.grid(True, alpha=0.3)
        ax_top.axis("equal")

        ax_info.text(
            0.05,
            0.95,
            info_text,
            transform=ax_info.transAxes,
            fontsize=10,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.8),
        )

        plt.tight_layout()
        plt.savefig(outfile or f"shot_comparison_{distance:.0f}m.png", dpi=150)

    # ------------------------------------------------------------------
    # Distance sweep
    # ------------------------------------------------------------------

    def plot_distance_sweep(
        self,
        distances: list[float] | None = None,
        flywheel_rpm: float = DEFAULT_FLYWHEEL_RPM,
        outfile: str = "distance_sweep.png",
    ) -> None:
        """Plot side-view trajectories and landing errors at multiple distances."""
        if distances is None:
            distances = [3.0, 5.0, 7.0]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax_side, ax_error = axes

        colors = plt.cm.viridis(np.linspace(0, 1, len(distances)))
        errors: list[tuple[float, float]] = []
        spin_rps = flywheel_rpm / 60 * SPIN_TRANSFER_RATIO

        for dist, color in zip(distances, colors):
            target_pos = np.array([dist, 0, self.target_height])
            robot_pos = np.array([0, 0])

            shot, _ = self.solver.solve_dual(robot_pos, 0.0, target_pos)
            turret = self.config.left_turret
            shooter_pos = np.array([turret.x, turret.y, turret.z])

            analytical = _analytical_trajectory(shot.pitch_deg, shot.velocity_mps, shooter_pos)

            pitch_rad = np.radians(shot.pitch_deg)
            launch_vel = np.array(
                [
                    shot.velocity_mps * np.cos(pitch_rad),
                    0.0,
                    shot.velocity_mps * np.sin(pitch_rad),
                ]
            )
            times, sim_traj = self.simulator.simulate(shooter_pos, launch_vel, spin_rps)

            ax_side.plot(analytical[:, 0], analytical[:, 2], "--", color=color, alpha=0.5)
            ax_side.plot(
                sim_traj[:, 0], sim_traj[:, 2], "-", color=color, linewidth=2, label=f"{dist} m"
            )

            landing = self.simulator.find_landing(times, sim_traj, self.target_height)
            if landing is not None:
                _, pos_land = landing
                errors.append((dist, float(pos_land[0]) - dist))

        ax_side.axhline(
            y=self.target_height,
            color="gold",
            linestyle="--",
            linewidth=2,
            label="Target height",
        )
        ax_side.set_xlabel("Distance (m)")
        ax_side.set_ylabel("Height (m)")
        ax_side.set_title(
            "Trajectories at Different Distances\n(dashed=analytical, solid=simulated)"
        )
        ax_side.legend()
        ax_side.grid(True, alpha=0.3)
        ax_side.set_ylim(0, 4)

        if errors:
            dists, errs = zip(*errors)
            ax_error.bar(dists, errs, color="steelblue", alpha=0.7)
            ax_error.axhline(y=0, color="red", linestyle="--")
            ax_error.set_xlabel("Distance (m)")
            ax_error.set_ylabel("Landing error (m)")
            ax_error.set_title("Simulated vs Target Distance\n(+ = overshot, - = undershot)")
            ax_error.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(outfile, dpi=150)

    # ------------------------------------------------------------------
    # Velocity compensation
    # ------------------------------------------------------------------

    def plot_velocity_effect(
        self,
        distance: float = 5.0,
        velocities: list[tuple[float, float]] | None = None,
        outfile: str = "velocity_compensation.png",
    ) -> None:
        """Show shoot-on-the-move compensation: landings vs robot velocity."""
        if velocities is None:
            velocities = [(0, 0), (1.5, 0), (0, 1.0), (1.5, 1.0)]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax_top, ax_side = axes

        colors = ["blue", "green", "orange", "red"]
        target_pos = np.array([distance, 0, self.target_height])

        for (vx, vy), color in zip(velocities, colors):
            robot_pos = np.array([0, 0])
            robot_vel = np.array([vx, vy])

            shot, _ = self.solver.solve_dual(robot_pos, 0.0, target_pos, robot_vel)
            turret = self.config.left_turret
            shooter_pos = np.array([turret.x, turret.y, turret.z])

            launch_vel = _build_launch_velocity(shot, vx, vy)
            times, sim_traj = self.simulator.simulate(shooter_pos, launch_vel, 20)

            label = f"v=({vx}, {vy}) m/s"
            ax_top.plot(sim_traj[:, 0], sim_traj[:, 1], "-", color=color, linewidth=2, label=label)
            ax_side.plot(sim_traj[:, 0], sim_traj[:, 2], "-", color=color, linewidth=2, label=label)

            landing = self.simulator.find_landing(times, sim_traj, self.target_height)
            if landing is not None:
                _, pos_land = landing
                ax_top.scatter([pos_land[0]], [pos_land[1]], c=color, s=100, marker="o")

        # Target
        ax_top.scatter([target_pos[0]], [target_pos[1]], c="gold", s=200, marker="*", zorder=10)
        theta = np.linspace(0, 2 * np.pi, 50)
        ax_top.plot(
            target_pos[0] + 0.3 * np.cos(theta),
            target_pos[1] + 0.3 * np.sin(theta),
            "gold",
            linewidth=2,
        )
        ax_side.axhline(y=self.target_height, color="gold", linestyle="--", linewidth=2)

        ax_top.set_xlabel("X (m)")
        ax_top.set_ylabel("Y (m)")
        ax_top.set_title(f"Top View - Velocity Compensation (target at {distance} m)")
        ax_top.legend()
        ax_top.grid(True, alpha=0.3)
        ax_top.axis("equal")

        ax_side.set_xlabel("X (m)")
        ax_side.set_ylabel("Z (m)")
        ax_side.set_title("Side View")
        ax_side.legend()
        ax_side.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(outfile, dpi=150)


def main() -> None:
    print("Shot Solver Visualizer")
    print("=" * 50)

    print("\n1. Generating correction table (0.25 m resolution)...")
    corrections = generate_correction_table(verbose=False)
    corrections.save("corrections.json")
    print(f"   Generated {len(corrections.entries)} entries")

    viz = ShotVisualizer(corrections=corrections)

    print("\n2. Plotting shot comparison at 5 m...")
    viz.plot_comparison(distance=5.0, show_both_turrets=True)

    print("\n3. Plotting distance sweep...")
    viz.plot_distance_sweep(distances=[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

    print("\n4. Plotting velocity compensation...")
    viz.plot_velocity_effect(distance=5.0)

    print("\nDone! Check the generated PNG files.")


if __name__ == "__main__":
    main()
