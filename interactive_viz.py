"""
Interactive Shot Visualizer

Drive the robot around the field with WASD and see trajectories update in real-time.

Controls:
    W/S     - Move forward/backward
    A/D     - Strafe left/right
    Q/E     - Rotate heading left/right
    Arrow   - Adjust robot velocity (for shoot-on-move preview)
    R       - Reset position
    T       - Toggle trajectory trails
    1/2     - Decrease/increase distance (move target)
    Space   - Toggle pause
    Escape  - Quit
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Circle, Rectangle, FancyBboxPatch
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider
from typing import Optional, Tuple, List
import time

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


class InteractiveVisualizer:
    """Interactive shot trajectory visualizer with WASD controls."""

    def __init__(
        self,
        config: RobotConfig = None,
        corrections: CorrectionTable = None,
        target_height: float = 72 * INCHES_TO_METERS,
        field_length: float = 16.46,  # FRC field length in meters
        field_width: float = 8.23     # FRC field width in meters
    ):
        self.config = config or create_default_robot()
        self.corrections = corrections or CorrectionTable()
        self.target_height = target_height
        self.field_length = field_length
        self.field_width = field_width

        self.solver = ShotSolver(self.config, self.corrections)
        self.simulator = PhysicsSimulator()

        # Robot state
        self.robot_x = 3.0  # Start 3m from origin
        self.robot_y = 0.0
        self.robot_heading = 0.0  # Radians, 0 = facing +X
        self.robot_vx = 0.0
        self.robot_vy = 0.0

        # Target position (can be moved)
        self.target_x = 8.0
        self.target_y = 0.0

        # Control settings
        self.move_speed = 0.15  # meters per frame
        self.rotate_speed = 0.05  # radians per frame
        self.velocity_increment = 0.5  # m/s per key press

        # State
        self.paused = False
        self.show_trails = True
        self.trail_points_left = []
        self.trail_points_right = []
        self.max_trail_points = 50

        # Key states (for smooth movement)
        self.keys_pressed = set()

        # Setup figure
        self._setup_figure()

    def _setup_figure(self):
        """Create the matplotlib figure and axes."""
        self.fig = plt.figure(figsize=(16, 9))
        self.fig.patch.set_facecolor('#1a1a2e')

        # Grid layout: main field view + side panel
        gs = self.fig.add_gridspec(2, 3, width_ratios=[2, 1, 1], height_ratios=[1, 1],
                                   hspace=0.15, wspace=0.15)

        # Main top-down field view (left, spans both rows)
        self.ax_field = self.fig.add_subplot(gs[:, 0])
        self.ax_field.set_facecolor('#16213e')

        # Side view (top right)
        self.ax_side = self.fig.add_subplot(gs[0, 1:])
        self.ax_side.set_facecolor('#16213e')

        # Info panel (bottom right)
        self.ax_info = self.fig.add_subplot(gs[1, 1:])
        self.ax_info.set_facecolor('#1a1a2e')
        self.ax_info.axis('off')

        # Connect events
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
        self.fig.canvas.mpl_connect('key_release_event', self._on_key_release)

        # Setup field
        self._setup_field()

    def _setup_field(self):
        """Initialize field elements."""
        ax = self.ax_field

        # Field boundaries
        ax.set_xlim(-1, self.field_length + 1)
        ax.set_ylim(-self.field_width/2 - 1, self.field_width/2 + 1)
        ax.set_aspect('equal')

        # Field carpet (dark green rectangle)
        field_rect = Rectangle((0, -self.field_width/2), self.field_length, self.field_width,
                               facecolor='#0d4d0d', edgecolor='white', linewidth=2, alpha=0.5)
        ax.add_patch(field_rect)

        # Grid lines
        for x in range(0, int(self.field_length) + 1, 2):
            ax.axvline(x, color='white', alpha=0.1, linewidth=0.5)
        for y in range(-4, 5, 2):
            ax.axhline(y, color='white', alpha=0.1, linewidth=0.5)

        ax.set_xlabel('X (m)', color='white')
        ax.set_ylabel('Y (m)', color='white')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('white')

        # Side view setup
        ax2 = self.ax_side
        ax2.set_xlim(0, 12)
        ax2.set_ylim(0, 4)
        ax2.set_xlabel('Distance (m)', color='white')
        ax2.set_ylabel('Height (m)', color='white')
        ax2.tick_params(colors='white')
        for spine in ax2.spines.values():
            spine.set_color('white')
        ax2.axhline(y=self.target_height, color='gold', linestyle='--', alpha=0.7, linewidth=2)
        ax2.grid(True, alpha=0.2, color='white')

    def _on_key_press(self, event):
        """Handle key press."""
        if event.key == 'escape':
            plt.close(self.fig)
            return
        self.keys_pressed.add(event.key)

        # Single-press actions
        if event.key == 'r':
            self._reset_position()
        elif event.key == 't':
            self.show_trails = not self.show_trails
            self.trail_points_left.clear()
            self.trail_points_right.clear()
        elif event.key == ' ':
            self.paused = not self.paused
        elif event.key == '1':
            self.target_x = max(2.0, self.target_x - 0.5)
        elif event.key == '2':
            self.target_x = min(12.0, self.target_x + 0.5)
        elif event.key == 'up':
            self.robot_vx = min(3.0, self.robot_vx + self.velocity_increment)
        elif event.key == 'down':
            self.robot_vx = max(-3.0, self.robot_vx - self.velocity_increment)
        elif event.key == 'left':
            self.robot_vy = min(3.0, self.robot_vy + self.velocity_increment)
        elif event.key == 'right':
            self.robot_vy = max(-3.0, self.robot_vy - self.velocity_increment)
        elif event.key == '0':
            self.robot_vx = 0
            self.robot_vy = 0

    def _on_key_release(self, event):
        """Handle key release."""
        self.keys_pressed.discard(event.key)

    def _reset_position(self):
        """Reset robot to starting position."""
        self.robot_x = 3.0
        self.robot_y = 0.0
        self.robot_heading = 0.0
        self.robot_vx = 0.0
        self.robot_vy = 0.0
        self.trail_points_left.clear()
        self.trail_points_right.clear()

    def _update_robot_state(self):
        """Update robot position based on pressed keys."""
        if self.paused:
            return

        # Movement in robot frame
        dx, dy, dtheta = 0, 0, 0

        if 'w' in self.keys_pressed:
            dx += self.move_speed
        if 's' in self.keys_pressed:
            dx -= self.move_speed
        if 'a' in self.keys_pressed:
            dy += self.move_speed
        if 'd' in self.keys_pressed:
            dy -= self.move_speed
        if 'q' in self.keys_pressed:
            dtheta += self.rotate_speed
        if 'e' in self.keys_pressed:
            dtheta -= self.rotate_speed

        # Transform to field frame
        cos_h = np.cos(self.robot_heading)
        sin_h = np.sin(self.robot_heading)

        self.robot_x += dx * cos_h - dy * sin_h
        self.robot_y += dx * sin_h + dy * cos_h
        self.robot_heading += dtheta

        # Clamp to field
        self.robot_x = np.clip(self.robot_x, 0.5, self.field_length - 0.5)
        self.robot_y = np.clip(self.robot_y, -self.field_width/2 + 0.5, self.field_width/2 - 0.5)

    def _compute_trajectories(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray],
                                              Optional[ShotParams], Optional[ShotParams]]:
        """Compute trajectories for both turrets."""
        target_pos = np.array([self.target_x, self.target_y, self.target_height])
        robot_pos = np.array([self.robot_x, self.robot_y])
        robot_vel = np.array([self.robot_vx, self.robot_vy])

        try:
            left_shot, right_shot = self.solver.solve_dual(
                robot_pos, self.robot_heading, target_pos, robot_vel
            )
        except Exception:
            return None, None, None, None

        # Compute turret positions in field frame
        cos_h = np.cos(self.robot_heading)
        sin_h = np.sin(self.robot_heading)

        def turret_field_pos(turret: TurretPosition) -> np.ndarray:
            # Rotate turret offset to field frame
            tx = turret.x * cos_h - turret.y * sin_h + self.robot_x
            ty = turret.x * sin_h + turret.y * cos_h + self.robot_y
            return np.array([tx, ty, turret.z])

        left_pos = turret_field_pos(self.config.left_turret)
        right_pos = turret_field_pos(self.config.right_turret)

        # Simulate trajectories
        def simulate_shot(turret_pos: np.ndarray, shot: ShotParams) -> np.ndarray:
            pitch_rad = np.radians(shot.pitch_deg)
            yaw_rad = np.radians(shot.yaw_deg) + self.robot_heading

            launch_vel = np.array([
                shot.velocity_mps * np.cos(pitch_rad) * np.cos(yaw_rad) + self.robot_vx,
                shot.velocity_mps * np.cos(pitch_rad) * np.sin(yaw_rad) + self.robot_vy,
                shot.velocity_mps * np.sin(pitch_rad)
            ])

            spin_rps = shot.rpm / 60 * 0.3
            times, traj = self.simulator.simulate(turret_pos, launch_vel, spin_rps)
            return traj

        left_traj = simulate_shot(left_pos, left_shot)
        right_traj = simulate_shot(right_pos, right_shot)

        return left_traj, right_traj, left_shot, right_shot

    def _draw_robot(self, ax):
        """Draw the robot on the field."""
        cos_h = np.cos(self.robot_heading)
        sin_h = np.sin(self.robot_heading)

        # Robot body (rectangle)
        robot_size = 0.5  # half-width
        corners = np.array([
            [-robot_size, -robot_size],
            [robot_size, -robot_size],
            [robot_size, robot_size],
            [-robot_size, robot_size],
            [-robot_size, -robot_size]
        ])

        # Rotate and translate
        rot_corners = np.zeros_like(corners)
        for i, (cx, cy) in enumerate(corners):
            rot_corners[i, 0] = cx * cos_h - cy * sin_h + self.robot_x
            rot_corners[i, 1] = cx * sin_h + cy * cos_h + self.robot_y

        ax.plot(rot_corners[:, 0], rot_corners[:, 1], 'cyan', linewidth=2)
        ax.fill(rot_corners[:, 0], rot_corners[:, 1], 'cyan', alpha=0.3)

        # Heading arrow
        arrow_len = 0.6
        ax.arrow(self.robot_x, self.robot_y,
                arrow_len * cos_h, arrow_len * sin_h,
                head_width=0.15, head_length=0.1, fc='white', ec='white')

        # Turret positions
        def draw_turret(turret: TurretPosition, color: str):
            tx = turret.x * cos_h - turret.y * sin_h + self.robot_x
            ty = turret.x * sin_h + turret.y * cos_h + self.robot_y
            ax.scatter([tx], [ty], c=color, s=80, marker='o', zorder=10, edgecolors='white')
            return tx, ty

        draw_turret(self.config.left_turret, '#ff6b6b')
        draw_turret(self.config.right_turret, '#4ecdc4')

        # Velocity vector
        if abs(self.robot_vx) > 0.1 or abs(self.robot_vy) > 0.1:
            vel_scale = 0.3
            ax.arrow(self.robot_x, self.robot_y,
                    self.robot_vx * vel_scale, self.robot_vy * vel_scale,
                    head_width=0.1, head_length=0.08, fc='yellow', ec='yellow', alpha=0.8)

    def _draw_target(self, ax):
        """Draw the target."""
        ax.scatter([self.target_x], [self.target_y], c='gold', s=300, marker='*', zorder=10)

        # Target circle
        theta = np.linspace(0, 2*np.pi, 50)
        ax.plot(self.target_x + 0.3*np.cos(theta),
               self.target_y + 0.3*np.sin(theta),
               'gold', linewidth=2, alpha=0.7)

    def _draw_trajectories(self, ax_field, ax_side, left_traj, right_traj, left_shot, right_shot):
        """Draw trajectories on both views."""
        if left_traj is None:
            return

        # Top-down view
        ax_field.plot(left_traj[:, 0], left_traj[:, 1], '#ff6b6b', linewidth=2, alpha=0.8)
        ax_field.plot(right_traj[:, 0], right_traj[:, 1], '#4ecdc4', linewidth=2, alpha=0.8)

        # Landing points
        def find_landing_2d(traj):
            for i in range(1, len(traj)):
                if traj[i, 2] <= self.target_height and traj[i-1, 2] > self.target_height:
                    # Interpolate
                    t = (self.target_height - traj[i-1, 2]) / (traj[i, 2] - traj[i-1, 2])
                    return traj[i-1] + t * (traj[i] - traj[i-1])
            return None

        land_left = find_landing_2d(left_traj)
        land_right = find_landing_2d(right_traj)

        if land_left is not None:
            ax_field.scatter([land_left[0]], [land_left[1]], c='#ff6b6b', s=100, marker='o',
                           edgecolors='white', zorder=9)
            if self.show_trails:
                self.trail_points_left.append((land_left[0], land_left[1]))
                if len(self.trail_points_left) > self.max_trail_points:
                    self.trail_points_left.pop(0)

        if land_right is not None:
            ax_field.scatter([land_right[0]], [land_right[1]], c='#4ecdc4', s=100, marker='o',
                           edgecolors='white', zorder=9)
            if self.show_trails:
                self.trail_points_right.append((land_right[0], land_right[1]))
                if len(self.trail_points_right) > self.max_trail_points:
                    self.trail_points_right.pop(0)

        # Draw trails
        if self.show_trails and self.trail_points_left:
            trail_x, trail_y = zip(*self.trail_points_left)
            alphas = np.linspace(0.1, 0.5, len(trail_x))
            for i in range(len(trail_x)):
                ax_field.scatter([trail_x[i]], [trail_y[i]], c='#ff6b6b', s=20, alpha=alphas[i])

        if self.show_trails and self.trail_points_right:
            trail_x, trail_y = zip(*self.trail_points_right)
            alphas = np.linspace(0.1, 0.5, len(trail_x))
            for i in range(len(trail_x)):
                ax_field.scatter([trail_x[i]], [trail_y[i]], c='#4ecdc4', s=20, alpha=alphas[i])

        # Side view - project onto X-Z plane relative to robot
        dist_to_target = np.sqrt((self.target_x - self.robot_x)**2 +
                                 (self.target_y - self.robot_y)**2)

        # Compute distances along trajectory from robot
        def project_xz(traj):
            x_proj = np.sqrt((traj[:, 0] - self.robot_x)**2 + (traj[:, 1] - self.robot_y)**2)
            return x_proj, traj[:, 2]

        x_left, z_left = project_xz(left_traj)
        x_right, z_right = project_xz(right_traj)

        ax_side.plot(x_left, z_left, '#ff6b6b', linewidth=2, alpha=0.8, label='Left')
        ax_side.plot(x_right, z_right, '#4ecdc4', linewidth=2, alpha=0.8, label='Right')

        # Target distance marker
        ax_side.axvline(x=dist_to_target, color='gold', linestyle='--', alpha=0.7)
        ax_side.scatter([dist_to_target], [self.target_height], c='gold', s=200, marker='*', zorder=10)

    def _draw_info(self, ax, left_shot, right_shot):
        """Draw info panel."""
        ax.clear()
        ax.set_facecolor('#1a1a2e')
        ax.axis('off')

        dist = np.sqrt((self.target_x - self.robot_x)**2 + (self.target_y - self.robot_y)**2)

        info_lines = [
            "CONTROLS",
            "--------",
            "W/S: Forward/Back    A/D: Strafe",
            "Q/E: Rotate          R: Reset",
            "Arrows: Set velocity 0: Zero vel",
            "1/2: Target distance T: Trails",
            "Space: Pause         Esc: Quit",
            "",
            "ROBOT STATE",
            "-----------",
            f"Position: ({self.robot_x:.2f}, {self.robot_y:.2f}) m",
            f"Heading:  {np.degrees(self.robot_heading):.1f} deg",
            f"Velocity: ({self.robot_vx:.1f}, {self.robot_vy:.1f}) m/s",
            f"Target:   {dist:.2f} m away",
            "",
        ]

        if left_shot and right_shot:
            info_lines += [
                "LEFT TURRET (Red)",
                f"  Yaw: {left_shot.yaw_deg:.1f} deg  Pitch: {left_shot.pitch_deg:.1f} deg",
                f"  Velocity: {left_shot.velocity_mps:.1f} m/s  RPM: {left_shot.rpm:.0f}",
                "",
                "RIGHT TURRET (Cyan)",
                f"  Yaw: {right_shot.yaw_deg:.1f} deg  Pitch: {right_shot.pitch_deg:.1f} deg",
                f"  Velocity: {right_shot.velocity_mps:.1f} m/s  RPM: {right_shot.rpm:.0f}",
            ]
        else:
            info_lines += ["", "NO VALID SHOT SOLUTION"]

        if self.paused:
            info_lines.insert(0, "** PAUSED **")
            info_lines.insert(1, "")

        text = '\n'.join(info_lines)
        ax.text(0.05, 0.95, text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', fontfamily='monospace',
               color='white', bbox=dict(boxstyle='round', facecolor='#0f3460', alpha=0.8))

    def _update(self, frame):
        """Animation update function."""
        # Update state
        self._update_robot_state()

        # Clear dynamic elements
        self.ax_field.clear()
        self.ax_side.clear()

        # Redraw static elements
        self._setup_field()

        # Compute trajectories
        left_traj, right_traj, left_shot, right_shot = self._compute_trajectories()

        # Draw everything
        self._draw_target(self.ax_field)
        self._draw_trajectories(self.ax_field, self.ax_side, left_traj, right_traj, left_shot, right_shot)
        self._draw_robot(self.ax_field)
        self._draw_info(self.ax_info, left_shot, right_shot)

        # Title
        self.ax_field.set_title('Shot Trajectory Visualizer - Drive with WASD',
                               color='white', fontsize=12, fontweight='bold')
        self.ax_side.set_title('Side View (Distance vs Height)', color='white', fontsize=10)

        return []

    def run(self):
        """Start the interactive visualization."""
        print("\nStarting Interactive Visualizer...")
        print("Use WASD to move, Q/E to rotate, Arrow keys for velocity")
        print("Press Escape to quit\n")

        self.anim = FuncAnimation(
            self.fig, self._update, frames=None,
            interval=33,  # ~30 FPS
            blit=False,
            cache_frame_data=False
        )

        plt.show()


def main():
    print("Interactive Shot Visualizer")
    print("=" * 50)

    # Generate or load corrections
    print("\nGenerating correction table...")
    corrections = generate_correction_table(
        target_height=72 * INCHES_TO_METERS,
        shooter_height=0.5,
        verbose=False
    )
    corrections.save('corrections.json')
    print(f"Generated {len(corrections.entries)} correction entries")

    # Create and run visualizer
    viz = InteractiveVisualizer(corrections=corrections)
    viz.run()


if __name__ == "__main__":
    main()
