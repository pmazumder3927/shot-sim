"""Interactive shot trajectory visualizer with WASD controls.

Drive the robot around the field with WASD and watch the two turrets
update in real time::

    W/S     Move forward/backward (robot frame)
    A/D     Strafe left/right
    Q/E     Rotate heading
    I/K     Increase/decrease forward velocity (for shoot-on-the-move)
    J/L     Increase/decrease strafe velocity
    0       Zero out velocity
    -/=     Move target closer / farther
    R       Reset position
    T       Toggle trajectory trails
    Space   Pause
    Escape  Quit
"""

from __future__ import annotations

import sys
import time

import matplotlib

# Pick a suitable interactive backend before importing pyplot.
if sys.platform == "darwin":
    matplotlib.use("macosx")
else:
    try:
        matplotlib.use("TkAgg")
    except ImportError:
        pass  # Fall back to whatever matplotlib picks.

# Default matplotlib key bindings conflict with our control scheme.
for _key in (
    "keymap.quit",
    "keymap.quit_all",
    "keymap.save",
    "keymap.fullscreen",
    "keymap.grid",
    "keymap.grid_minor",
    "keymap.home",
    "keymap.back",
    "keymap.forward",
    "keymap.pan",
    "keymap.zoom",
    "keymap.xscale",
    "keymap.yscale",
):
    matplotlib.rcParams[_key] = []

import matplotlib.pyplot as plt  # noqa: E402  - must come after backend selection
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

from .physics import PhysicsSimulator  # noqa: E402
from .solver import (  # noqa: E402
    INCHES_TO_METERS,
    CorrectionTable,
    RobotConfig,
    ShotSolver,
    TurretPosition,
    generate_correction_table,
)

# Empirical flywheel-to-ball spin transfer ratio.
SPIN_TRANSFER_RATIO = 0.3


def create_default_robot() -> RobotConfig:
    """Default robot: two turrets 20 inches apart, 0.5 m off the ground."""
    return RobotConfig(
        left_turret=TurretPosition(x=0, y=-10 * INCHES_TO_METERS, z=0.5),
        right_turret=TurretPosition(x=0, y=10 * INCHES_TO_METERS, z=0.5),
        rpm_to_velocity=0.003,
    )


class InteractiveVisualizer:
    """Interactive shot trajectory visualizer with WASD controls."""

    def __init__(
        self,
        config: RobotConfig | None = None,
        corrections: CorrectionTable | None = None,
        target_height: float = 72 * INCHES_TO_METERS,
        field_length: float = 16.46,
        field_width: float = 8.23,
    ) -> None:
        self.config = config or create_default_robot()
        self.corrections = corrections or CorrectionTable()
        self.target_height = target_height
        self.field_length = field_length
        self.field_width = field_width

        self.solver = ShotSolver(self.config, self.corrections)
        self.simulator = PhysicsSimulator()

        # Robot state
        self.robot_x = 3.0
        self.robot_y = 0.0
        self.robot_heading = 0.0
        self.robot_vx = 0.0
        self.robot_vy = 0.0

        # Target position
        self.target_x = 8.0
        self.target_y = 0.0

        # Control settings
        self.move_speed = 0.12
        self.rotate_speed = 0.04
        self.velocity_increment = 0.5

        # State
        self.paused = False
        self.show_trails = True
        self.trail_left = []
        self.trail_right = []
        self.max_trail = 30

        # Keys currently held
        self.keys_pressed = set()

        # Cached trajectory data
        self.left_traj = None
        self.right_traj = None
        self.left_shot = None
        self.right_shot = None

        # Setup
        self._setup_figure()

    def _setup_figure(self):
        """Create figure with pre-allocated artists for efficiency."""
        self.fig = plt.figure(figsize=(14, 8))
        self.fig.patch.set_facecolor("#1e1e2e")

        # Create axes
        self.ax_field = self.fig.add_axes([0.05, 0.1, 0.55, 0.85])
        self.ax_side = self.fig.add_axes([0.65, 0.55, 0.32, 0.4])
        self.ax_info = self.fig.add_axes([0.65, 0.05, 0.32, 0.45])

        # Style axes
        for ax in [self.ax_field, self.ax_side]:
            ax.set_facecolor("#181825")
            ax.tick_params(colors="#cdd6f4", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#45475a")

        self.ax_info.set_facecolor("#1e1e2e")
        self.ax_info.axis("off")

        # Field setup (static elements)
        self.ax_field.set_xlim(-0.5, self.field_length + 0.5)
        self.ax_field.set_ylim(-self.field_width / 2 - 0.5, self.field_width / 2 + 0.5)
        self.ax_field.set_aspect("equal")
        self.ax_field.set_xlabel("X (m)", color="#cdd6f4", fontsize=9)
        self.ax_field.set_ylabel("Y (m)", color="#cdd6f4", fontsize=9)

        # Field carpet
        field = Rectangle(
            (0, -self.field_width / 2),
            self.field_length,
            self.field_width,
            facecolor="#1e3a1e",
            edgecolor="#45475a",
            linewidth=2,
        )
        self.ax_field.add_patch(field)

        # Grid
        for x in range(0, int(self.field_length) + 1, 2):
            self.ax_field.axvline(x, color="#313244", alpha=0.5, linewidth=0.5)
        for y in range(-4, 5, 2):
            self.ax_field.axhline(y, color="#313244", alpha=0.5, linewidth=0.5)

        # Side view setup
        self.ax_side.set_xlim(0, 12)
        self.ax_side.set_ylim(0, 4)
        self.ax_side.set_xlabel("Distance (m)", color="#cdd6f4", fontsize=9)
        self.ax_side.set_ylabel("Height (m)", color="#cdd6f4", fontsize=9)
        self.ax_side.axhline(
            y=self.target_height, color="#f9e2af", linestyle="--", alpha=0.7, linewidth=1.5
        )
        self.ax_side.grid(True, alpha=0.2, color="#45475a")

        # Pre-allocate dynamic artists (these get updated, not recreated)
        # Trajectories
        (self.line_left_field,) = self.ax_field.plot([], [], "#f38ba8", linewidth=2, alpha=0.9)
        (self.line_right_field,) = self.ax_field.plot([], [], "#94e2d5", linewidth=2, alpha=0.9)
        (self.line_left_side,) = self.ax_side.plot([], [], "#f38ba8", linewidth=2, alpha=0.9)
        (self.line_right_side,) = self.ax_side.plot([], [], "#94e2d5", linewidth=2, alpha=0.9)

        # Landing points
        self.land_left = self.ax_field.scatter(
            [], [], c="#f38ba8", s=80, marker="o", edgecolors="white", zorder=8
        )
        self.land_right = self.ax_field.scatter(
            [], [], c="#94e2d5", s=80, marker="o", edgecolors="white", zorder=8
        )

        # Trail points
        self.trail_left_scatter = self.ax_field.scatter([], [], c="#f38ba8", s=15, alpha=0.4)
        self.trail_right_scatter = self.ax_field.scatter([], [], c="#94e2d5", s=15, alpha=0.4)

        # Target
        self.target_marker = self.ax_field.scatter(
            [self.target_x], [self.target_y], c="#f9e2af", s=250, marker="*", zorder=10
        )
        (self.target_circle,) = self.ax_field.plot([], [], "#f9e2af", linewidth=2, alpha=0.6)
        self.target_side = self.ax_side.scatter(
            [8], [self.target_height], c="#f9e2af", s=150, marker="*", zorder=10
        )
        self.target_vline = self.ax_side.axvline(x=8, color="#f9e2af", linestyle=":", alpha=0.5)

        # Robot body
        (self.robot_body,) = self.ax_field.plot([], [], "#89b4fa", linewidth=2)
        self.robot_fill = None  # Will be a Polygon, recreated as needed
        self.robot_arrow = None  # Will be an arrow annotation

        # Turret markers
        self.turret_left = self.ax_field.scatter(
            [], [], c="#f38ba8", s=60, marker="o", edgecolors="white", linewidths=1.5, zorder=9
        )
        self.turret_right = self.ax_field.scatter(
            [], [], c="#94e2d5", s=60, marker="o", edgecolors="white", linewidths=1.5, zorder=9
        )

        # Velocity arrow
        self.vel_arrow = None

        # Info text
        self.info_text = self.ax_info.text(
            0.02,
            0.98,
            "",
            transform=self.ax_info.transAxes,
            fontsize=9,
            verticalalignment="top",
            fontfamily="monospace",
            color="#cdd6f4",
        )

        # Title
        self.ax_field.set_title(
            "Shot Trajectory Visualizer", color="#cdd6f4", fontsize=11, fontweight="bold", pad=10
        )

        # Connect events
        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press)
        self.fig.canvas.mpl_connect("key_release_event", self._on_key_release)
        self.fig.canvas.mpl_connect("close_event", self._on_close)

        self.running = True

    def _on_close(self, event):
        """Handle window close."""
        self.running = False

    def _on_key_press(self, event):
        """Handle key press."""
        if event.key is None:
            return

        key = event.key.lower() if isinstance(event.key, str) else event.key

        if key == "escape":
            self.running = False
            plt.close(self.fig)
            return

        self.keys_pressed.add(key)

        # Single-press actions
        if key == "r":
            self._reset()
        elif key == "t":
            self.show_trails = not self.show_trails
            self.trail_left.clear()
            self.trail_right.clear()
        elif key == " ":
            self.paused = not self.paused
        elif key in ["-", "_"]:
            self.target_x = max(2.0, self.target_x - 0.5)
        elif key in ["=", "+"]:
            self.target_x = min(12.0, self.target_x + 0.5)
        elif key == "i":
            self.robot_vx = min(3.0, self.robot_vx + self.velocity_increment)
        elif key == "k":
            self.robot_vx = max(-3.0, self.robot_vx - self.velocity_increment)
        elif key == "j":
            self.robot_vy = min(3.0, self.robot_vy + self.velocity_increment)
        elif key == "l":
            self.robot_vy = max(-3.0, self.robot_vy - self.velocity_increment)
        elif key == "0":
            self.robot_vx = 0
            self.robot_vy = 0

    def _on_key_release(self, event):
        """Handle key release."""
        if event.key is None:
            return
        key = event.key.lower() if isinstance(event.key, str) else event.key
        self.keys_pressed.discard(key)

    def _reset(self):
        """Reset robot state."""
        self.robot_x = 3.0
        self.robot_y = 0.0
        self.robot_heading = 0.0
        self.robot_vx = 0.0
        self.robot_vy = 0.0
        self.trail_left.clear()
        self.trail_right.clear()

    def _update_state(self):
        """Update robot position from held keys."""
        if self.paused:
            return

        dx, dy, dtheta = 0, 0, 0

        if "w" in self.keys_pressed:
            dx += self.move_speed
        if "s" in self.keys_pressed:
            dx -= self.move_speed
        if "a" in self.keys_pressed:
            dy += self.move_speed
        if "d" in self.keys_pressed:
            dy -= self.move_speed
        if "q" in self.keys_pressed:
            dtheta += self.rotate_speed
        if "e" in self.keys_pressed:
            dtheta -= self.rotate_speed

        # Transform to field frame
        c, s = np.cos(self.robot_heading), np.sin(self.robot_heading)
        self.robot_x += dx * c - dy * s
        self.robot_y += dx * s + dy * c
        self.robot_heading += dtheta

        # Clamp
        self.robot_x = np.clip(self.robot_x, 0.5, self.field_length - 0.5)
        self.robot_y = np.clip(
            self.robot_y, -self.field_width / 2 + 0.5, self.field_width / 2 - 0.5
        )

    def _compute_trajectories(self):
        """Compute shot solutions and trajectories."""
        target_pos = np.array([self.target_x, self.target_y, self.target_height])
        robot_pos = np.array([self.robot_x, self.robot_y])
        robot_vel = np.array([self.robot_vx, self.robot_vy])

        try:
            self.left_shot, self.right_shot = self.solver.solve_dual(
                robot_pos, self.robot_heading, target_pos, robot_vel
            )
        except Exception:
            self.left_shot = self.right_shot = None
            self.left_traj = self.right_traj = None
            return

        c, s = np.cos(self.robot_heading), np.sin(self.robot_heading)

        def get_turret_pos(turret):
            tx = turret.x * c - turret.y * s + self.robot_x
            ty = turret.x * s + turret.y * c + self.robot_y
            return np.array([tx, ty, turret.z])

        def simulate(turret_pos, shot):
            pitch_rad = np.radians(shot.pitch_deg)
            # yaw_deg is already field-relative from the solver
            yaw_rad = np.radians(shot.yaw_deg)

            vel = np.array(
                [
                    shot.velocity_mps * np.cos(pitch_rad) * np.cos(yaw_rad) + self.robot_vx,
                    shot.velocity_mps * np.cos(pitch_rad) * np.sin(yaw_rad) + self.robot_vy,
                    shot.velocity_mps * np.sin(pitch_rad),
                ]
            )

            spin = shot.rpm / 60 * SPIN_TRANSFER_RATIO
            _, traj = self.simulator.simulate(turret_pos, vel, spin)
            return traj

        left_pos = get_turret_pos(self.config.left_turret)
        right_pos = get_turret_pos(self.config.right_turret)

        self.left_traj = simulate(left_pos, self.left_shot)
        self.right_traj = simulate(right_pos, self.right_shot)

    def _find_landing(self, traj):
        """Find where trajectory crosses target height (descending)."""
        if traj is None:
            return None
        for i in range(1, len(traj)):
            if traj[i, 2] <= self.target_height < traj[i - 1, 2]:
                t = (self.target_height - traj[i - 1, 2]) / (traj[i, 2] - traj[i - 1, 2])
                return traj[i - 1] + t * (traj[i] - traj[i - 1])
        return None

    def _update_graphics(self):
        """Update all visual elements."""
        # Update target position
        self.target_marker.set_offsets([[self.target_x, self.target_y]])
        theta = np.linspace(0, 2 * np.pi, 30)
        self.target_circle.set_data(
            self.target_x + 0.25 * np.cos(theta), self.target_y + 0.25 * np.sin(theta)
        )

        dist = np.sqrt((self.target_x - self.robot_x) ** 2 + (self.target_y - self.robot_y) ** 2)
        self.target_side.set_offsets([[dist, self.target_height]])
        self.target_vline.set_xdata([dist])

        # Update robot
        c, s = np.cos(self.robot_heading), np.sin(self.robot_heading)
        size = 0.4
        corners = np.array(
            [[-size, -size], [size, -size], [size, size], [-size, size], [-size, -size]]
        )
        rot = np.array([[c, -s], [s, c]])
        rc = (rot @ corners.T).T + np.array([self.robot_x, self.robot_y])
        self.robot_body.set_data(rc[:, 0], rc[:, 1])

        # Robot fill
        if self.robot_fill:
            self.robot_fill.remove()
        self.robot_fill = Polygon(rc[:-1], facecolor="#89b4fa", alpha=0.3, edgecolor="none")
        self.ax_field.add_patch(self.robot_fill)

        # Heading arrow
        if self.robot_arrow:
            self.robot_arrow.remove()
        arrow_len = 0.5
        self.robot_arrow = self.ax_field.annotate(
            "",
            xy=(self.robot_x + arrow_len * c, self.robot_y + arrow_len * s),
            xytext=(self.robot_x, self.robot_y),
            arrowprops=dict(arrowstyle="->", color="white", lw=2),
        )

        # Velocity arrow
        if self.vel_arrow:
            self.vel_arrow.remove()
            self.vel_arrow = None
        if abs(self.robot_vx) > 0.1 or abs(self.robot_vy) > 0.1:
            self.vel_arrow = self.ax_field.annotate(
                "",
                xy=(self.robot_x + self.robot_vx * 0.3, self.robot_y + self.robot_vy * 0.3),
                xytext=(self.robot_x, self.robot_y),
                arrowprops=dict(arrowstyle="->", color="#f9e2af", lw=2),
            )

        # Turrets
        left_tx = self.config.left_turret.x * c - self.config.left_turret.y * s + self.robot_x
        left_ty = self.config.left_turret.x * s + self.config.left_turret.y * c + self.robot_y
        right_tx = self.config.right_turret.x * c - self.config.right_turret.y * s + self.robot_x
        right_ty = self.config.right_turret.x * s + self.config.right_turret.y * c + self.robot_y

        self.turret_left.set_offsets([[left_tx, left_ty]])
        self.turret_right.set_offsets([[right_tx, right_ty]])

        # Trajectories
        if self.left_traj is not None:
            self.line_left_field.set_data(self.left_traj[:, 0], self.left_traj[:, 1])
            self.line_right_field.set_data(self.right_traj[:, 0], self.right_traj[:, 1])

            # Side view - project distance from robot
            def proj(traj):
                d = np.sqrt((traj[:, 0] - self.robot_x) ** 2 + (traj[:, 1] - self.robot_y) ** 2)
                return d, traj[:, 2]

            dl, zl = proj(self.left_traj)
            dr, zr = proj(self.right_traj)
            self.line_left_side.set_data(dl, zl)
            self.line_right_side.set_data(dr, zr)

            # Landing points
            land_l = self._find_landing(self.left_traj)
            land_r = self._find_landing(self.right_traj)

            if land_l is not None:
                self.land_left.set_offsets([[land_l[0], land_l[1]]])
                if self.show_trails:
                    self.trail_left.append((land_l[0], land_l[1]))
                    if len(self.trail_left) > self.max_trail:
                        self.trail_left.pop(0)
            else:
                self.land_left.set_offsets(np.empty((0, 2)))

            if land_r is not None:
                self.land_right.set_offsets([[land_r[0], land_r[1]]])
                if self.show_trails:
                    self.trail_right.append((land_r[0], land_r[1]))
                    if len(self.trail_right) > self.max_trail:
                        self.trail_right.pop(0)
            else:
                self.land_right.set_offsets(np.empty((0, 2)))
        else:
            self.line_left_field.set_data([], [])
            self.line_right_field.set_data([], [])
            self.line_left_side.set_data([], [])
            self.line_right_side.set_data([], [])
            self.land_left.set_offsets(np.empty((0, 2)))
            self.land_right.set_offsets(np.empty((0, 2)))

        # Trail scatter
        if self.trail_left:
            self.trail_left_scatter.set_offsets(self.trail_left)
        else:
            self.trail_left_scatter.set_offsets(np.empty((0, 2)))

        if self.trail_right:
            self.trail_right_scatter.set_offsets(self.trail_right)
        else:
            self.trail_right_scatter.set_offsets(np.empty((0, 2)))

        # Info text
        dist = np.sqrt((self.target_x - self.robot_x) ** 2 + (self.target_y - self.robot_y) ** 2)
        lines = [
            "CONTROLS",
            "W/S: Fwd/Back   A/D: Strafe   Q/E: Rotate",
            "I/K: Fwd vel    J/L: Strafe vel   0: Zero",
            "-/=: Target dist   R: Reset   T: Trails",
            "",
            f"Position: ({self.robot_x:.1f}, {self.robot_y:.1f}) m",
            f"Heading:  {np.degrees(self.robot_heading):.0f} deg",
            f"Velocity: ({self.robot_vx:.1f}, {self.robot_vy:.1f}) m/s",
            f"Target:   {dist:.1f} m",
            "",
        ]

        if self.left_shot:
            lines += [
                f"LEFT  | Yaw:{self.left_shot.yaw_deg:5.1f}  Pitch:{self.left_shot.pitch_deg:5.1f}  V:{self.left_shot.velocity_mps:4.1f}",
                f"RIGHT | Yaw:{self.right_shot.yaw_deg:5.1f}  Pitch:{self.right_shot.pitch_deg:5.1f}  V:{self.right_shot.velocity_mps:4.1f}",
            ]
        else:
            lines.append("NO VALID SOLUTION")

        if self.paused:
            lines.insert(0, "** PAUSED **\n")

        self.info_text.set_text("\n".join(lines))

    def run(self):
        """Main loop."""
        print("\nInteractive Visualizer")
        print("=" * 40)
        print("WASD: Move    Q/E: Rotate    Esc: Quit")
        print("I/K: Forward velocity   J/L: Strafe velocity")
        print("-/=: Target distance    R: Reset")
        print()

        plt.ion()
        plt.show(block=False)

        last_time = time.time()
        target_dt = 1 / 30  # 30 FPS target

        while self.running:
            current = time.time()
            elapsed = current - last_time

            if elapsed >= target_dt:
                last_time = current

                self._update_state()
                self._compute_trajectories()
                self._update_graphics()

                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()

            # Small sleep to prevent CPU spinning
            plt.pause(0.001)

        plt.ioff()
        plt.close(self.fig)


def main():
    print("Loading correction table...")
    corrections = generate_correction_table(
        target_height=72 * INCHES_TO_METERS, shooter_height=0.5, verbose=False
    )
    corrections.save("corrections.json")
    print(f"Generated {len(corrections.entries)} corrections\n")

    viz = InteractiveVisualizer(corrections=corrections)
    viz.run()


if __name__ == "__main__":
    main()
