"""
Visualization module for shot trajectories.
Provides 3D plotting, animation, and analysis views.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d import art3d
import mpl_toolkits.mplot3d.art3d as art3d_module
from typing import Optional, List, Tuple
from turret import DualTurretRobot, ShotSolution
from optimizer import DualShotSolution, compute_trajectory_separation
from physics import Trajectory


# FRC Field dimensions (2024 approximate, adjust for 2026)
FIELD_LENGTH = 16.46  # meters
FIELD_WIDTH = 8.23    # meters


class Arrow3D(FancyArrowPatch):
    """3D arrow for velocity visualization."""

    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = art3d_module.proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


class TrajectoryVisualizer:
    """
    Visualizer for dual-turret shot trajectories.
    """

    def __init__(
        self,
        figsize: Tuple[int, int] = (14, 10),
        field_bounds: bool = True
    ):
        self.figsize = figsize
        self.field_bounds = field_bounds
        self.fig = None
        self.ax = None

    def setup_figure(self, title: str = "Dual Turret Shot Trajectories"):
        """Create and setup the 3D figure."""
        self.fig = plt.figure(figsize=self.figsize)
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_xlabel('X (m) - Field Length')
        self.ax.set_ylabel('Y (m) - Field Width')
        self.ax.set_zlabel('Z (m) - Height')
        self.ax.set_title(title)

        if self.field_bounds:
            self._draw_field_bounds()

    def _draw_field_bounds(self):
        """Draw field boundary lines."""
        # Field floor outline
        x = [0, FIELD_LENGTH, FIELD_LENGTH, 0, 0]
        y = [0, 0, FIELD_WIDTH, FIELD_WIDTH, 0]
        z = [0, 0, 0, 0, 0]
        self.ax.plot(x, y, z, 'k--', alpha=0.3, linewidth=1)

    def draw_robot(
        self,
        robot: DualTurretRobot,
        color: str = 'blue',
        show_velocity: bool = True
    ):
        """Draw the robot with turret positions."""
        # Robot center
        pos = robot.position
        self.ax.scatter(
            [pos[0]], [pos[1]], [pos[2]],
            c=color, s=100, marker='s', label='Robot'
        )

        # Turret positions
        left_pos, right_pos = robot.get_turret_positions()

        self.ax.scatter(
            [left_pos[0]], [left_pos[1]], [left_pos[2]],
            c='red', s=60, marker='^', label='Left Turret'
        )
        self.ax.scatter(
            [right_pos[0]], [right_pos[1]], [right_pos[2]],
            c='green', s=60, marker='^', label='Right Turret'
        )

        # Line connecting turrets
        self.ax.plot(
            [left_pos[0], right_pos[0]],
            [left_pos[1], right_pos[1]],
            [left_pos[2], right_pos[2]],
            'b-', linewidth=2, alpha=0.5
        )

        # Velocity arrow
        if show_velocity and np.linalg.norm(robot.velocity[:2]) > 0.1:
            vel_scale = 0.5  # Scale factor for visibility
            arrow = Arrow3D(
                [pos[0], pos[0] + robot.velocity[0] * vel_scale],
                [pos[1], pos[1] + robot.velocity[1] * vel_scale],
                [pos[2], pos[2]],
                mutation_scale=15,
                arrowstyle='-|>',
                color='purple',
                linewidth=2
            )
            self.ax.add_artist(arrow)

    def draw_target(
        self,
        target_position: np.ndarray,
        target_radius: float = 0.3,
        color: str = 'gold'
    ):
        """Draw the target."""
        # Target point
        self.ax.scatter(
            [target_position[0]],
            [target_position[1]],
            [target_position[2]],
            c=color, s=200, marker='*', label='Target'
        )

        # Target circle at height
        theta = np.linspace(0, 2*np.pi, 50)
        x = target_position[0] + target_radius * np.cos(theta)
        y = target_position[1] + target_radius * np.sin(theta)
        z = np.full_like(theta, target_position[2])
        self.ax.plot(x, y, z, color=color, linewidth=2, alpha=0.7)

    def draw_trajectory(
        self,
        trajectory: Trajectory,
        color: str = 'blue',
        label: str = None,
        show_apex: bool = True,
        show_impact: bool = True,
        alpha: float = 0.8
    ):
        """Draw a single trajectory."""
        points = trajectory.points

        # Extract coordinates
        xs = [p.x for p in points]
        ys = [p.y for p in points]
        zs = [p.z for p in points]

        # Main trajectory line
        self.ax.plot(xs, ys, zs, color=color, linewidth=2, label=label, alpha=alpha)

        # Apex marker
        if show_apex:
            apex = trajectory.apex
            self.ax.scatter(
                [apex.x], [apex.y], [apex.z],
                c=color, s=50, marker='o', edgecolors='black'
            )

        # Ground shadow
        self.ax.plot(
            xs, ys, np.zeros_like(zs),
            color=color, linewidth=1, linestyle=':', alpha=0.3
        )

    def draw_shot_solution(
        self,
        solution: ShotSolution,
        color: str = 'blue',
        label: str = None
    ):
        """Draw a complete shot solution with trajectory."""
        if solution.trajectory:
            self.draw_trajectory(
                solution.trajectory,
                color=color,
                label=label
            )

        # Impact point
        if solution.impact_point:
            imp = solution.impact_point
            marker = 'o' if imp.is_descending else 'x'
            self.ax.scatter(
                [imp.x], [imp.y], [imp.z],
                c=color, s=100, marker=marker, edgecolors='black', linewidth=2
            )

    def draw_dual_solution(
        self,
        dual_solution: DualShotSolution,
        robot: DualTurretRobot = None,
        target_position: np.ndarray = None
    ):
        """Draw complete dual-turret solution."""
        # Left trajectory (red)
        self.draw_shot_solution(
            dual_solution.left_shot,
            color='red',
            label=f'Left Turret (miss: {dual_solution.left_shot.miss_distance:.3f}m)'
        )

        # Right trajectory (green)
        self.draw_shot_solution(
            dual_solution.right_shot,
            color='green',
            label=f'Right Turret (miss: {dual_solution.right_shot.miss_distance:.3f}m)'
        )

        # Draw robot if provided
        if robot:
            self.draw_robot(robot)

        # Draw target if provided
        if target_position is not None:
            self.draw_target(target_position)

        # Highlight minimum separation point
        if (dual_solution.left_shot.trajectory and
            dual_solution.right_shot.trajectory):
            min_sep, t_min, pos1, pos2 = compute_trajectory_separation(
                dual_solution.left_shot.trajectory,
                dual_solution.right_shot.trajectory
            )

            if pos1 is not None and pos2 is not None:
                # Draw line connecting closest points
                self.ax.plot(
                    [pos1[0], pos2[0]],
                    [pos1[1], pos2[1]],
                    [pos1[2], pos2[2]],
                    'k--', linewidth=2, alpha=0.7,
                    label=f'Min separation: {min_sep:.3f}m'
                )

    def add_info_text(self, dual_solution: DualShotSolution):
        """Add information text to the plot."""
        info_lines = [
            f"Left: yaw={np.degrees(dual_solution.left_shot.yaw):.1f}°, "
            f"pitch={np.degrees(dual_solution.left_shot.pitch):.1f}°, "
            f"speed={dual_solution.left_shot.exit_speed:.1f}m/s",
            f"Right: yaw={np.degrees(dual_solution.right_shot.yaw):.1f}°, "
            f"pitch={np.degrees(dual_solution.right_shot.pitch):.1f}°, "
            f"speed={dual_solution.right_shot.exit_speed:.1f}m/s",
            f"Min separation: {dual_solution.min_separation:.3f}m",
            f"Valid: {dual_solution.is_valid}"
        ]

        info_text = '\n'.join(info_lines)
        self.ax.text2D(
            0.02, 0.98, info_text,
            transform=self.ax.transAxes,
            fontsize=9,
            verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        )

    def set_view(self, elev: float = 20, azim: float = -60):
        """Set the viewing angle."""
        self.ax.view_init(elev=elev, azim=azim)

    def set_limits(
        self,
        xlim: Tuple[float, float] = None,
        ylim: Tuple[float, float] = None,
        zlim: Tuple[float, float] = None
    ):
        """Set axis limits."""
        if xlim:
            self.ax.set_xlim(xlim)
        if ylim:
            self.ax.set_ylim(ylim)
        if zlim:
            self.ax.set_zlim(zlim)

    def auto_limits(self, dual_solution: DualShotSolution, padding: float = 1.0):
        """Automatically set limits based on trajectories."""
        all_x, all_y, all_z = [], [], []

        for shot in [dual_solution.left_shot, dual_solution.right_shot]:
            if shot.trajectory:
                for p in shot.trajectory.points:
                    all_x.append(p.x)
                    all_y.append(p.y)
                    all_z.append(p.z)

        if all_x:
            self.ax.set_xlim(min(all_x) - padding, max(all_x) + padding)
            self.ax.set_ylim(min(all_y) - padding, max(all_y) + padding)
            self.ax.set_zlim(0, max(all_z) + padding)

    def show(self):
        """Display the plot."""
        self.ax.legend(loc='upper right')
        plt.tight_layout()
        plt.show()

    def save(self, filename: str, dpi: int = 150):
        """Save the plot to file."""
        self.ax.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig(filename, dpi=dpi, bbox_inches='tight')
        print(f"Saved plot to {filename}")


class TopDownVisualizer:
    """
    2D top-down view of trajectories.
    """

    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        self.fig = None
        self.ax = None

    def setup_figure(self, title: str = "Top-Down Trajectory View"):
        """Create the 2D figure."""
        self.fig, self.ax = plt.subplots(figsize=self.figsize)
        self.ax.set_xlabel('X (m) - Field Length')
        self.ax.set_ylabel('Y (m) - Field Width')
        self.ax.set_title(title)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)

        # Draw field boundary
        field_rect = plt.Rectangle(
            (0, 0), FIELD_LENGTH, FIELD_WIDTH,
            fill=False, edgecolor='black', linewidth=2
        )
        self.ax.add_patch(field_rect)

    def draw_robot(self, robot: DualTurretRobot):
        """Draw robot from top-down view."""
        pos = robot.position
        left_pos, right_pos = robot.get_turret_positions()

        # Robot body
        robot_size = 0.4
        robot_rect = plt.Rectangle(
            (pos[0] - robot_size/2, pos[1] - robot_size/2),
            robot_size, robot_size,
            fill=True, facecolor='lightblue', edgecolor='blue', linewidth=2
        )
        self.ax.add_patch(robot_rect)

        # Turrets
        self.ax.scatter([left_pos[0]], [left_pos[1]], c='red', s=80, marker='^', zorder=5)
        self.ax.scatter([right_pos[0]], [right_pos[1]], c='green', s=80, marker='^', zorder=5)

        # Velocity arrow
        if np.linalg.norm(robot.velocity[:2]) > 0.1:
            self.ax.arrow(
                pos[0], pos[1],
                robot.velocity[0] * 0.5, robot.velocity[1] * 0.5,
                head_width=0.1, head_length=0.05, fc='purple', ec='purple'
            )

    def draw_target(self, target_position: np.ndarray):
        """Draw target from top."""
        circle = plt.Circle(
            (target_position[0], target_position[1]),
            0.3, fill=False, edgecolor='gold', linewidth=3
        )
        self.ax.add_patch(circle)
        self.ax.scatter([target_position[0]], [target_position[1]], c='gold', s=100, marker='*')

    def draw_trajectory_shadow(
        self,
        trajectory: Trajectory,
        color: str = 'blue',
        label: str = None
    ):
        """Draw trajectory projected onto XY plane."""
        points = trajectory.points
        xs = [p.x for p in points]
        ys = [p.y for p in points]

        self.ax.plot(xs, ys, color=color, linewidth=2, label=label, alpha=0.8)

        # Launch point
        self.ax.scatter([xs[0]], [ys[0]], c=color, s=50, marker='o')

        # Impact point
        self.ax.scatter([xs[-1]], [ys[-1]], c=color, s=50, marker='x')

    def draw_dual_solution(
        self,
        dual_solution: DualShotSolution,
        robot: DualTurretRobot,
        target_position: np.ndarray
    ):
        """Draw complete dual solution top-down."""
        self.draw_robot(robot)
        self.draw_target(target_position)

        if dual_solution.left_shot.trajectory:
            self.draw_trajectory_shadow(
                dual_solution.left_shot.trajectory,
                color='red', label='Left'
            )

        if dual_solution.right_shot.trajectory:
            self.draw_trajectory_shadow(
                dual_solution.right_shot.trajectory,
                color='green', label='Right'
            )

    def show(self):
        """Display the plot."""
        self.ax.legend()
        plt.tight_layout()
        plt.show()


class SideViewVisualizer:
    """
    2D side view (XZ plane) of trajectories.
    """

    def __init__(self, figsize: Tuple[int, int] = (12, 6)):
        self.figsize = figsize
        self.fig = None
        self.ax = None

    def setup_figure(self, title: str = "Side View (Height vs Distance)"):
        """Create the 2D figure."""
        self.fig, self.ax = plt.subplots(figsize=self.figsize)
        self.ax.set_xlabel('Horizontal Distance (m)')
        self.ax.set_ylabel('Height (m)')
        self.ax.set_title(title)
        self.ax.grid(True, alpha=0.3)

        # Ground line
        self.ax.axhline(y=0, color='brown', linewidth=2, alpha=0.5)

    def draw_trajectory_profile(
        self,
        trajectory: Trajectory,
        color: str = 'blue',
        label: str = None
    ):
        """Draw height vs horizontal distance."""
        points = trajectory.points
        launch_pos = trajectory.launch_position

        # Horizontal distances from launch
        distances = [
            np.sqrt((p.x - launch_pos[0])**2 + (p.y - launch_pos[1])**2)
            for p in points
        ]
        heights = [p.z for p in points]

        self.ax.plot(distances, heights, color=color, linewidth=2, label=label)

        # Mark apex
        apex = trajectory.apex
        apex_dist = np.sqrt(
            (apex.x - launch_pos[0])**2 + (apex.y - launch_pos[1])**2
        )
        self.ax.scatter([apex_dist], [apex.z], c=color, s=80, marker='o', edgecolors='black')

    def draw_target_height(self, height: float, distance: float):
        """Draw target height line."""
        self.ax.axhline(y=height, color='gold', linewidth=2, linestyle='--', alpha=0.7)
        self.ax.scatter([distance], [height], c='gold', s=150, marker='*')

    def draw_dual_solution(
        self,
        dual_solution: DualShotSolution,
        target_position: np.ndarray
    ):
        """Draw both trajectories in side view."""
        if dual_solution.left_shot.trajectory:
            self.draw_trajectory_profile(
                dual_solution.left_shot.trajectory,
                color='red', label='Left Turret'
            )

        if dual_solution.right_shot.trajectory:
            self.draw_trajectory_profile(
                dual_solution.right_shot.trajectory,
                color='green', label='Right Turret'
            )

        # Target (approximate distance)
        if dual_solution.left_shot.trajectory:
            launch_pos = dual_solution.left_shot.trajectory.launch_position
            target_dist = np.sqrt(
                (target_position[0] - launch_pos[0])**2 +
                (target_position[1] - launch_pos[1])**2
            )
            self.draw_target_height(target_position[2], target_dist)

    def show(self):
        """Display the plot."""
        self.ax.legend()
        plt.tight_layout()
        plt.show()


def visualize_solution(
    dual_solution: DualShotSolution,
    robot: DualTurretRobot,
    target_position: np.ndarray,
    show_all_views: bool = True
):
    """
    Comprehensive visualization of a dual shot solution.

    Args:
        dual_solution: The optimized solution
        robot: The robot configuration
        target_position: Target position
        show_all_views: If True, show 3D, top-down, and side views
    """
    if show_all_views:
        # Create figure with multiple subplots
        fig = plt.figure(figsize=(18, 12))

        # 3D view
        ax3d = fig.add_subplot(2, 2, 1, projection='3d')
        viz3d = TrajectoryVisualizer()
        viz3d.fig = fig
        viz3d.ax = ax3d
        viz3d.ax.set_xlabel('X (m)')
        viz3d.ax.set_ylabel('Y (m)')
        viz3d.ax.set_zlabel('Z (m)')
        viz3d.ax.set_title('3D Trajectory View')
        viz3d.draw_dual_solution(dual_solution, robot, target_position)
        viz3d.auto_limits(dual_solution)

        # Top-down view
        ax_top = fig.add_subplot(2, 2, 2)
        ax_top.set_xlabel('X (m)')
        ax_top.set_ylabel('Y (m)')
        ax_top.set_title('Top-Down View')
        ax_top.set_aspect('equal')
        ax_top.grid(True, alpha=0.3)

        # Draw robot
        pos = robot.position
        left_pos, right_pos = robot.get_turret_positions()
        ax_top.scatter([left_pos[0]], [left_pos[1]], c='red', s=80, marker='^', label='Left')
        ax_top.scatter([right_pos[0]], [right_pos[1]], c='green', s=80, marker='^', label='Right')

        # Draw target
        circle = plt.Circle((target_position[0], target_position[1]), 0.3,
                           fill=False, edgecolor='gold', linewidth=3)
        ax_top.add_patch(circle)

        # Draw trajectories
        for shot, color in [(dual_solution.left_shot, 'red'),
                           (dual_solution.right_shot, 'green')]:
            if shot.trajectory:
                points = shot.trajectory.points
                ax_top.plot([p.x for p in points], [p.y for p in points],
                           color=color, linewidth=2)

        ax_top.legend()

        # Side view
        ax_side = fig.add_subplot(2, 2, 3)
        ax_side.set_xlabel('Horizontal Distance (m)')
        ax_side.set_ylabel('Height (m)')
        ax_side.set_title('Side View (Height Profile)')
        ax_side.grid(True, alpha=0.3)
        ax_side.axhline(y=0, color='brown', linewidth=2, alpha=0.5)

        for shot, color, label in [(dual_solution.left_shot, 'red', 'Left'),
                                   (dual_solution.right_shot, 'green', 'Right')]:
            if shot.trajectory:
                points = shot.trajectory.points
                launch = shot.trajectory.launch_position
                distances = [np.sqrt((p.x-launch[0])**2 + (p.y-launch[1])**2) for p in points]
                heights = [p.z for p in points]
                ax_side.plot(distances, heights, color=color, linewidth=2, label=label)

        ax_side.axhline(y=target_position[2], color='gold', linewidth=2, linestyle='--')
        ax_side.legend()

        # Info panel
        ax_info = fig.add_subplot(2, 2, 4)
        ax_info.axis('off')

        info_text = f"""
SHOT SOLUTION SUMMARY
=====================

Left Turret:
  Yaw:    {np.degrees(dual_solution.left_shot.yaw):>7.2f}°
  Pitch:  {np.degrees(dual_solution.left_shot.pitch):>7.2f}°
  Speed:  {dual_solution.left_shot.exit_speed:>7.2f} m/s
  Miss:   {dual_solution.left_shot.miss_distance:>7.4f} m
  Flight: {dual_solution.left_shot.flight_time:>7.3f} s

Right Turret:
  Yaw:    {np.degrees(dual_solution.right_shot.yaw):>7.2f}°
  Pitch:  {np.degrees(dual_solution.right_shot.pitch):>7.2f}°
  Speed:  {dual_solution.right_shot.exit_speed:>7.2f} m/s
  Miss:   {dual_solution.right_shot.miss_distance:>7.4f} m
  Flight: {dual_solution.right_shot.flight_time:>7.3f} s

Constraints:
  Min Separation: {dual_solution.min_separation:.4f} m
  Both Hit:       {dual_solution.both_hit}
  Valid Solution: {dual_solution.is_valid}

Robot State:
  Position: ({robot.position[0]:.2f}, {robot.position[1]:.2f}, {robot.position[2]:.2f})
  Velocity: ({robot.velocity[0]:.2f}, {robot.velocity[1]:.2f}) m/s
  Heading:  {np.degrees(robot.heading):.1f}°

Target:
  Position: ({target_position[0]:.2f}, {target_position[1]:.2f}, {target_position[2]:.2f})
"""
        ax_info.text(0.1, 0.95, info_text, transform=ax_info.transAxes,
                    fontsize=10, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

        plt.tight_layout()
        plt.show()

    else:
        # Just 3D view
        viz = TrajectoryVisualizer()
        viz.setup_figure("Dual Turret Shot Optimization")
        viz.draw_dual_solution(dual_solution, robot, target_position)
        viz.add_info_text(dual_solution)
        viz.auto_limits(dual_solution)
        viz.show()
