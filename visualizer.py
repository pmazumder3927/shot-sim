"""
Visualizer for shot solver validation.

Shows:
1. Analytical solution (what runs on robot)
2. Full physics simulation (ground truth)
3. Corrected analytical solution (what should match physics)

This lets you verify the correction table is working.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Optional, Tuple, List

from shot_solver import (
    AnalyticalSolver, PhysicsSimulator, CorrectionTable, ShotSolver,
    RobotConfig, TurretPosition, ShotParams, generate_correction_table
)

INCHES_TO_METERS = 0.0254


def create_default_robot() -> RobotConfig:
    """Create default robot configuration."""
    return RobotConfig(
        left_turret=TurretPosition(x=0, y=-10*INCHES_TO_METERS, z=0.5),
        right_turret=TurretPosition(x=0, y=10*INCHES_TO_METERS, z=0.5),
        rpm_to_velocity=0.003
    )


class ShotVisualizer:
    """Visualizes shot trajectories for validation."""

    def __init__(
        self,
        config: RobotConfig = None,
        corrections: CorrectionTable = None,
        target_height: float = 72 * INCHES_TO_METERS
    ):
        self.config = config or create_default_robot()
        self.corrections = corrections or CorrectionTable()
        self.target_height = target_height
        self.solver = ShotSolver(self.config, self.corrections)
        self.simulator = PhysicsSimulator()

    def compute_analytical_trajectory(
        self,
        pitch_deg: float,
        velocity: float,
        shooter_pos: np.ndarray,
        yaw_deg: float = 0,
        num_points: int = 100
    ) -> np.ndarray:
        """Compute trajectory using analytical (no drag) equations."""

        pitch_rad = np.radians(pitch_deg)
        yaw_rad = np.radians(yaw_deg)

        # Initial velocity components
        vx = velocity * np.cos(pitch_rad) * np.cos(yaw_rad)
        vy = velocity * np.cos(pitch_rad) * np.sin(yaw_rad)
        vz = velocity * np.sin(pitch_rad)

        # Time of flight (until ground)
        # z = z0 + vz*t - 0.5*g*t²
        # Solve for t when z = 0
        a = -0.5 * 9.81
        b = vz
        c = shooter_pos[2]
        discriminant = b**2 - 4*a*c
        if discriminant < 0:
            t_total = 2.0
        else:
            t_total = (-b - np.sqrt(discriminant)) / (2*a)

        times = np.linspace(0, t_total, num_points)
        positions = np.zeros((num_points, 3))

        for i, t in enumerate(times):
            positions[i, 0] = shooter_pos[0] + vx * t
            positions[i, 1] = shooter_pos[1] + vy * t
            positions[i, 2] = shooter_pos[2] + vz * t - 0.5 * 9.81 * t**2

        return positions

    def plot_comparison(
        self,
        distance: float,
        robot_vx: float = 0,
        robot_vy: float = 0,
        flywheel_rpm: float = 4000,
        show_both_turrets: bool = True
    ):
        """
        Plot analytical vs simulated trajectories.

        Args:
            distance: Distance to target (meters)
            robot_vx, robot_vy: Robot velocity (m/s)
            flywheel_rpm: For computing spin
            show_both_turrets: Show both turrets or just one
        """
        fig = plt.figure(figsize=(15, 10))

        # 3D view
        ax3d = fig.add_subplot(2, 2, 1, projection='3d')

        # Side view
        ax_side = fig.add_subplot(2, 2, 2)

        # Top view
        ax_top = fig.add_subplot(2, 2, 3)

        # Info panel
        ax_info = fig.add_subplot(2, 2, 4)
        ax_info.axis('off')

        # Setup positions
        target_pos = np.array([distance, 0, self.target_height])
        robot_pos = np.array([0, 0])
        robot_heading = 0
        robot_vel = np.array([robot_vx, robot_vy])

        # Get shot solutions
        left_shot, right_shot = self.solver.solve_dual(
            robot_pos, robot_heading, target_pos, robot_vel
        )

        turrets = []
        if show_both_turrets:
            turrets = [
                ('Left', self.config.left_turret, left_shot, 'red'),
                ('Right', self.config.right_turret, right_shot, 'blue')
            ]
        else:
            turrets = [('Center', self.config.left_turret, left_shot, 'blue')]

        info_text = f"Target: ({distance:.1f}, 0, {self.target_height:.2f}) m\n"
        info_text += f"Robot vel: ({robot_vx:.1f}, {robot_vy:.1f}) m/s\n\n"

        for name, turret, shot, color in turrets:
            # Shooter position
            shooter_pos = np.array([turret.x, turret.y, turret.z])

            # Analytical trajectory (no drag)
            analytical_traj = self.compute_analytical_trajectory(
                shot.pitch_deg, shot.velocity_mps, shooter_pos, shot.yaw_deg
            )

            # Physics simulation
            pitch_rad = np.radians(shot.yaw_deg)  # yaw for direction
            pitch_v = np.radians(shot.pitch_deg)   # pitch for elevation
            launch_vel = np.array([
                shot.velocity_mps * np.cos(pitch_v) * np.cos(np.radians(shot.yaw_deg)),
                shot.velocity_mps * np.cos(pitch_v) * np.sin(np.radians(shot.yaw_deg)),
                shot.velocity_mps * np.sin(pitch_v)
            ])
            # Add robot velocity
            launch_vel[0] += robot_vx
            launch_vel[1] += robot_vy

            spin_rps = flywheel_rpm / 60 * 0.3
            times, sim_traj = self.simulator.simulate(shooter_pos, launch_vel, spin_rps)

            # Plot 3D
            ax3d.plot(analytical_traj[:, 0], analytical_traj[:, 1], analytical_traj[:, 2],
                     '--', color=color, alpha=0.5, label=f'{name} analytical')
            ax3d.plot(sim_traj[:, 0], sim_traj[:, 1], sim_traj[:, 2],
                     '-', color=color, linewidth=2, label=f'{name} simulated')

            # Plot side view (X-Z)
            ax_side.plot(analytical_traj[:, 0], analytical_traj[:, 2],
                        '--', color=color, alpha=0.5)
            ax_side.plot(sim_traj[:, 0], sim_traj[:, 2],
                        '-', color=color, linewidth=2, label=name)

            # Plot top view (X-Y)
            ax_top.plot(analytical_traj[:, 0], analytical_traj[:, 1],
                       '--', color=color, alpha=0.5)
            ax_top.plot(sim_traj[:, 0], sim_traj[:, 1],
                       '-', color=color, linewidth=2, label=name)

            # Shooter position marker
            ax3d.scatter([shooter_pos[0]], [shooter_pos[1]], [shooter_pos[2]],
                        c=color, s=100, marker='^')
            ax_top.scatter([shooter_pos[0]], [shooter_pos[1]],
                          c=color, s=100, marker='^')

            # Find where simulated trajectory hits target height
            result = self.simulator.find_landing(times, sim_traj, self.target_height)
            if result:
                t_land, pos_land = result
                ax3d.scatter([pos_land[0]], [pos_land[1]], [pos_land[2]],
                            c=color, s=100, marker='o')
                ax_side.scatter([pos_land[0]], [pos_land[2]], c=color, s=100, marker='o')
                ax_top.scatter([pos_land[0]], [pos_land[1]], c=color, s=100, marker='o')

                miss_dist = np.sqrt((pos_land[0] - target_pos[0])**2 +
                                   (pos_land[1] - target_pos[1])**2)
                info_text += f"{name} Turret:\n"
                info_text += f"  Yaw: {shot.yaw_deg:.1f}°\n"
                info_text += f"  Pitch: {shot.pitch_deg:.1f}°\n"
                info_text += f"  Velocity: {shot.velocity_mps:.1f} m/s\n"
                info_text += f"  RPM: {shot.rpm:.0f}\n"
                info_text += f"  Flight time: {t_land:.2f} s\n"
                info_text += f"  Miss distance: {miss_dist:.3f} m\n\n"

        # Target
        ax3d.scatter([target_pos[0]], [target_pos[1]], [target_pos[2]],
                    c='gold', s=200, marker='*', label='Target')
        ax_side.axhline(y=self.target_height, color='gold', linestyle='--', alpha=0.7)
        ax_side.scatter([target_pos[0]], [target_pos[2]], c='gold', s=200, marker='*')
        ax_top.scatter([target_pos[0]], [target_pos[1]], c='gold', s=200, marker='*')

        # Target circle (top view)
        theta = np.linspace(0, 2*np.pi, 50)
        ax_top.plot(target_pos[0] + 0.3*np.cos(theta),
                   target_pos[1] + 0.3*np.sin(theta),
                   'gold', linewidth=2)

        # Labels and formatting
        ax3d.set_xlabel('X (m)')
        ax3d.set_ylabel('Y (m)')
        ax3d.set_zlabel('Z (m)')
        ax3d.set_title('3D Trajectory View')
        ax3d.legend(loc='upper left', fontsize=8)

        ax_side.set_xlabel('X - Distance (m)')
        ax_side.set_ylabel('Z - Height (m)')
        ax_side.set_title('Side View')
        ax_side.legend()
        ax_side.grid(True, alpha=0.3)
        ax_side.set_ylim(0, max(3, self.target_height + 1))

        ax_top.set_xlabel('X - Distance (m)')
        ax_top.set_ylabel('Y - Lateral (m)')
        ax_top.set_title('Top View')
        ax_top.legend()
        ax_top.grid(True, alpha=0.3)
        ax_top.axis('equal')

        ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                    fontsize=10, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

        plt.tight_layout()
        plt.savefig(f'shot_comparison_{distance:.0f}m.png', dpi=150)
        plt.show()

    def plot_distance_sweep(
        self,
        distances: List[float] = None,
        flywheel_rpm: float = 4000
    ):
        """Plot trajectories at multiple distances."""

        if distances is None:
            distances = [3.0, 5.0, 7.0]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax_side, ax_error = axes

        colors = plt.cm.viridis(np.linspace(0, 1, len(distances)))

        errors = []

        for dist, color in zip(distances, colors):
            target_pos = np.array([dist, 0, self.target_height])
            robot_pos = np.array([0, 0])

            shot, _ = self.solver.solve_dual(robot_pos, 0, target_pos)
            turret = self.config.left_turret
            shooter_pos = np.array([turret.x, turret.y, turret.z])

            # Analytical
            analytical_traj = self.compute_analytical_trajectory(
                shot.pitch_deg, shot.velocity_mps, shooter_pos
            )

            # Simulated
            pitch_rad = np.radians(shot.pitch_deg)
            launch_vel = np.array([
                shot.velocity_mps * np.cos(pitch_rad),
                0,
                shot.velocity_mps * np.sin(pitch_rad)
            ])
            spin_rps = flywheel_rpm / 60 * 0.3
            times, sim_traj = self.simulator.simulate(shooter_pos, launch_vel, spin_rps)

            # Plot
            ax_side.plot(analytical_traj[:, 0], analytical_traj[:, 2],
                        '--', color=color, alpha=0.5)
            ax_side.plot(sim_traj[:, 0], sim_traj[:, 2],
                        '-', color=color, linewidth=2, label=f'{dist}m')

            # Compute error
            result = self.simulator.find_landing(times, sim_traj, self.target_height)
            if result:
                _, pos_land = result
                error = pos_land[0] - dist
                errors.append((dist, error))

        # Target line
        ax_side.axhline(y=self.target_height, color='gold', linestyle='--',
                       linewidth=2, label='Target height')

        ax_side.set_xlabel('Distance (m)')
        ax_side.set_ylabel('Height (m)')
        ax_side.set_title('Trajectories at Different Distances\n(dashed=analytical, solid=simulated)')
        ax_side.legend()
        ax_side.grid(True, alpha=0.3)
        ax_side.set_ylim(0, 4)

        # Error plot
        if errors:
            dists, errs = zip(*errors)
            ax_error.bar(dists, errs, color='steelblue', alpha=0.7)
            ax_error.axhline(y=0, color='red', linestyle='--')
            ax_error.set_xlabel('Distance (m)')
            ax_error.set_ylabel('Landing error (m)')
            ax_error.set_title('Simulated vs Target Distance\n(+ = overshot, - = undershot)')
            ax_error.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('distance_sweep.png', dpi=150)
        plt.show()

    def plot_velocity_effect(
        self,
        distance: float = 5.0,
        velocities: List[Tuple[float, float]] = None
    ):
        """Show effect of robot velocity on trajectories."""

        if velocities is None:
            velocities = [(0, 0), (1.5, 0), (0, 1.0), (1.5, 1.0)]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax_top, ax_side = axes

        colors = ['blue', 'green', 'orange', 'red']
        target_pos = np.array([distance, 0, self.target_height])

        for (vx, vy), color in zip(velocities, colors):
            robot_pos = np.array([0, 0])
            robot_vel = np.array([vx, vy])

            shot, _ = self.solver.solve_dual(robot_pos, 0, target_pos, robot_vel)
            turret = self.config.left_turret
            shooter_pos = np.array([turret.x, turret.y, turret.z])

            # Simulated with robot velocity added
            pitch_rad = np.radians(shot.pitch_deg)
            yaw_rad = np.radians(shot.yaw_deg)
            launch_vel = np.array([
                shot.velocity_mps * np.cos(pitch_rad) * np.cos(yaw_rad) + vx,
                shot.velocity_mps * np.cos(pitch_rad) * np.sin(yaw_rad) + vy,
                shot.velocity_mps * np.sin(pitch_rad)
            ])

            times, sim_traj = self.simulator.simulate(shooter_pos, launch_vel, 20)

            label = f'v=({vx}, {vy}) m/s'
            ax_top.plot(sim_traj[:, 0], sim_traj[:, 1], '-', color=color, linewidth=2, label=label)
            ax_side.plot(sim_traj[:, 0], sim_traj[:, 2], '-', color=color, linewidth=2, label=label)

            # Mark where we aimed vs where it landed
            result = self.simulator.find_landing(times, sim_traj, self.target_height)
            if result:
                _, pos_land = result
                ax_top.scatter([pos_land[0]], [pos_land[1]], c=color, s=100, marker='o')

        # Target
        ax_top.scatter([target_pos[0]], [target_pos[1]], c='gold', s=200, marker='*', zorder=10)
        theta = np.linspace(0, 2*np.pi, 50)
        ax_top.plot(target_pos[0] + 0.3*np.cos(theta),
                   target_pos[1] + 0.3*np.sin(theta), 'gold', linewidth=2)

        ax_side.axhline(y=self.target_height, color='gold', linestyle='--', linewidth=2)

        ax_top.set_xlabel('X (m)')
        ax_top.set_ylabel('Y (m)')
        ax_top.set_title(f'Top View - Velocity Compensation (target at {distance}m)')
        ax_top.legend()
        ax_top.grid(True, alpha=0.3)
        ax_top.axis('equal')

        ax_side.set_xlabel('X (m)')
        ax_side.set_ylabel('Z (m)')
        ax_side.set_title('Side View')
        ax_side.legend()
        ax_side.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('velocity_compensation.png', dpi=150)
        plt.show()


# ============================================================================
# Main
# ============================================================================

def main():
    print("Shot Solver Visualizer")
    print("=" * 50)

    # Generate corrections first (dense table: 0.25m resolution)
    print("\n1. Generating correction table (0.25m resolution)...")
    corrections = generate_correction_table(
        target_height=72 * INCHES_TO_METERS,
        shooter_height=0.5,
        verbose=False  # Suppress per-entry output for dense table
    )
    corrections.save('corrections.json')
    print(f"   Generated {len(corrections.entries)} entries")

    # Create visualizer with corrections
    viz = ShotVisualizer(corrections=corrections)

    # Plot comparison at 5m
    print("\n2. Plotting shot comparison at 5m...")
    viz.plot_comparison(distance=5.0, show_both_turrets=True)

    # Distance sweep
    print("\n3. Plotting distance sweep...")
    viz.plot_distance_sweep(distances=[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

    # Velocity compensation
    print("\n4. Plotting velocity compensation...")
    viz.plot_velocity_effect(distance=5.0)

    print("\nDone! Check the generated PNG files.")


if __name__ == "__main__":
    main()
