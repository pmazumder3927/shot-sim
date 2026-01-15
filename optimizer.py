"""
Shot optimizer for dual-turret robot.
Finds optimal shot parameters ensuring:
1. Both shots hit target on descending arc
2. Trajectories don't cross (collision avoidance)
3. Proper compensation for robot velocity
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
from scipy.optimize import minimize, differential_evolution
from turret import DualTurretRobot, ShotSolution, Turret
from physics import Trajectory, TrajectoryPoint


@dataclass
class OptimizationConfig:
    """Configuration for shot optimization."""
    # Target
    target_position: np.ndarray  # [x, y, z] field coordinates

    # Optimization settings
    max_iterations: int = 200
    tolerance: float = 1e-4

    # Constraints
    min_trajectory_separation: float = 0.15  # meters (minimum distance between trajectories)
    require_descending_impact: bool = True
    min_apex_clearance: float = 0.3  # minimum height above target at apex

    # Weights for cost function
    weight_accuracy: float = 10.0  # weight for hitting target
    weight_consistency: float = 2.0  # weight for similar flight times
    weight_separation: float = 5.0  # weight for trajectory separation
    weight_energy: float = 0.1  # weight for minimizing exit speed

    def __post_init__(self):
        self.target_position = np.array(self.target_position, dtype=float)


@dataclass
class DualShotSolution:
    """Solution for both turrets."""
    left_shot: ShotSolution
    right_shot: ShotSolution
    min_separation: float  # minimum distance between trajectories
    cost: float
    is_valid: bool

    @property
    def both_hit(self) -> bool:
        return self.left_shot.is_valid and self.right_shot.is_valid

    @property
    def trajectories_clear(self) -> bool:
        return self.min_separation > 0.1  # 10cm minimum


def compute_trajectory_separation(
    traj1: Trajectory,
    traj2: Trajectory,
    num_samples: int = 100
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Compute minimum separation between two trajectories.

    Returns:
        (min_distance, time_of_min, pos1_at_min, pos2_at_min)
    """
    # Sample both trajectories at same time points
    max_time = min(traj1.duration, traj2.duration)
    times = np.linspace(0, max_time, num_samples)

    min_dist = float('inf')
    min_time = 0
    min_pos1 = None
    min_pos2 = None

    for t in times:
        pos1 = traj1.position_at_time(t)
        pos2 = traj2.position_at_time(t)

        if pos1 is None or pos2 is None:
            continue

        dist = np.linalg.norm(pos1 - pos2)

        if dist < min_dist:
            min_dist = dist
            min_time = t
            min_pos1 = pos1
            min_pos2 = pos2

    return min_dist, min_time, min_pos1, min_pos2


def check_trajectories_cross(
    traj1: Trajectory,
    traj2: Trajectory,
    tolerance: float = 0.1,
    num_samples: int = 100
) -> bool:
    """
    Check if two trajectories cross (come within tolerance of each other).
    """
    min_dist, _, _, _ = compute_trajectory_separation(traj1, traj2, num_samples)
    return min_dist < tolerance


class ShotOptimizer:
    """
    Optimizer for dual-turret shooting.
    """

    def __init__(self, robot: DualTurretRobot, config: OptimizationConfig):
        self.robot = robot
        self.config = config

    def _compute_initial_guess(self) -> np.ndarray:
        """
        Compute initial guess for optimization based on geometry.

        Returns:
            [yaw_left, pitch_left, speed_left, yaw_right, pitch_right, speed_right]
        """
        target = self.config.target_position
        left_pos, right_pos = self.robot.get_turret_positions()

        # Compute angles to target for each turret
        def angle_to_target(turret_pos: np.ndarray) -> Tuple[float, float, float]:
            delta = target - turret_pos
            horizontal_dist = np.sqrt(delta[0]**2 + delta[1]**2)
            height_diff = delta[2]

            # Yaw angle
            yaw = np.arctan2(delta[1], delta[0])

            # Initial pitch guess (45 degrees is optimal for max range without drag)
            pitch = np.radians(50)

            # Initial speed guess based on distance
            # Using v = sqrt(g*d/sin(2*theta)) for flat ground
            distance = np.linalg.norm(delta)
            speed = np.sqrt(9.81 * distance / np.sin(2 * pitch)) * 1.1  # 10% margin

            # Clamp speed
            speed = np.clip(speed, 8, 22)

            return yaw, pitch, speed

        left_yaw, left_pitch, left_speed = angle_to_target(left_pos)
        right_yaw, right_pitch, right_speed = angle_to_target(right_pos)

        # Offset yaws slightly outward to prevent crossing
        # Left turret aims slightly left, right slightly right
        yaw_offset = np.radians(3)
        left_yaw -= yaw_offset
        right_yaw += yaw_offset

        return np.array([
            left_yaw, left_pitch, left_speed,
            right_yaw, right_pitch, right_speed
        ])

    def _params_to_shots(
        self,
        params: np.ndarray,
        use_drag: bool = True
    ) -> Tuple[ShotSolution, ShotSolution]:
        """Convert optimization parameters to shot solutions."""
        left_yaw, left_pitch, left_speed = params[0], params[1], params[2]
        right_yaw, right_pitch, right_speed = params[3], params[4], params[5]

        left_shot = self.robot.left_turret.compute_shot(
            yaw=left_yaw,
            pitch=left_pitch,
            exit_speed=left_speed,
            robot_position=self.robot.position,
            robot_heading=self.robot.heading,
            robot_velocity=self.robot.velocity,
            target_position=self.config.target_position,
            use_drag=use_drag
        )

        right_shot = self.robot.right_turret.compute_shot(
            yaw=right_yaw,
            pitch=right_pitch,
            exit_speed=right_speed,
            robot_position=self.robot.position,
            robot_heading=self.robot.heading,
            robot_velocity=self.robot.velocity,
            target_position=self.config.target_position,
            use_drag=use_drag
        )

        return left_shot, right_shot

    def _cost_function(self, params: np.ndarray) -> float:
        """
        Compute cost for given shot parameters.
        Lower cost = better solution.
        """
        left_shot, right_shot = self._params_to_shots(params)

        cost = 0.0

        # Accuracy cost: penalize missing target
        accuracy_cost = (
            self.config.weight_accuracy * left_shot.miss_distance +
            self.config.weight_accuracy * right_shot.miss_distance
        )
        cost += accuracy_cost

        # Descending impact constraint
        if self.config.require_descending_impact:
            if left_shot.impact_point and not left_shot.impact_point.is_descending:
                cost += 100  # Large penalty
            if right_shot.impact_point and not right_shot.impact_point.is_descending:
                cost += 100

        # Check apex is above target (proper arc)
        target_z = self.config.target_position[2]
        min_apex = target_z + self.config.min_apex_clearance

        if left_shot.trajectory:
            left_apex = left_shot.trajectory.apex
            if left_apex.z < min_apex:
                cost += 50 * (min_apex - left_apex.z)

        if right_shot.trajectory:
            right_apex = right_shot.trajectory.apex
            if right_apex.z < min_apex:
                cost += 50 * (min_apex - right_apex.z)

        # Trajectory separation cost
        if left_shot.trajectory and right_shot.trajectory:
            min_sep, _, _, _ = compute_trajectory_separation(
                left_shot.trajectory, right_shot.trajectory
            )

            # Penalize if too close
            if min_sep < self.config.min_trajectory_separation:
                separation_penalty = (
                    self.config.weight_separation *
                    (self.config.min_trajectory_separation - min_sep) ** 2
                )
                cost += separation_penalty * 100

        # Flight time consistency (both shots arrive similarly)
        if left_shot.flight_time > 0 and right_shot.flight_time > 0:
            time_diff = abs(left_shot.flight_time - right_shot.flight_time)
            cost += self.config.weight_consistency * time_diff

        # Energy cost (prefer lower speeds)
        energy_cost = (
            self.config.weight_energy * (left_shot.exit_speed ** 2) +
            self.config.weight_energy * (right_shot.exit_speed ** 2)
        )
        cost += energy_cost

        return cost

    def _get_bounds(self) -> List[Tuple[float, float]]:
        """Get parameter bounds for optimization."""
        left_cfg = self.robot.left_turret.config
        right_cfg = self.robot.right_turret.config

        return [
            # Left turret
            (left_cfg.min_yaw, left_cfg.max_yaw),  # yaw
            (left_cfg.min_pitch, left_cfg.max_pitch),  # pitch
            (left_cfg.min_exit_speed, left_cfg.max_exit_speed),  # speed
            # Right turret
            (right_cfg.min_yaw, right_cfg.max_yaw),  # yaw
            (right_cfg.min_pitch, right_cfg.max_pitch),  # pitch
            (right_cfg.min_exit_speed, right_cfg.max_exit_speed),  # speed
        ]

    def optimize(
        self,
        method: str = 'local',
        use_drag: bool = True
    ) -> DualShotSolution:
        """
        Find optimal shot parameters.

        Args:
            method: 'local' for gradient-based, 'global' for differential evolution
            use_drag: Whether to include air resistance

        Returns:
            DualShotSolution with optimized parameters
        """
        initial_guess = self._compute_initial_guess()
        bounds = self._get_bounds()

        if method == 'global':
            # Global optimization (slower but more robust)
            result = differential_evolution(
                self._cost_function,
                bounds,
                maxiter=self.config.max_iterations,
                tol=self.config.tolerance,
                seed=42,
                workers=1,
                polish=True
            )
            optimal_params = result.x
            final_cost = result.fun
        else:
            # Local optimization (faster)
            result = minimize(
                self._cost_function,
                initial_guess,
                method='L-BFGS-B',
                bounds=bounds,
                options={
                    'maxiter': self.config.max_iterations,
                    'ftol': self.config.tolerance
                }
            )
            optimal_params = result.x
            final_cost = result.fun

        # Compute final shots with optimal parameters
        left_shot, right_shot = self._params_to_shots(optimal_params, use_drag)

        # Compute final trajectory separation
        min_separation = float('inf')
        if left_shot.trajectory and right_shot.trajectory:
            min_separation, _, _, _ = compute_trajectory_separation(
                left_shot.trajectory, right_shot.trajectory
            )

        # Determine validity
        is_valid = (
            left_shot.is_valid and
            right_shot.is_valid and
            min_separation >= self.config.min_trajectory_separation
        )

        return DualShotSolution(
            left_shot=left_shot,
            right_shot=right_shot,
            min_separation=min_separation,
            cost=final_cost,
            is_valid=is_valid
        )


class MovingShotOptimizer(ShotOptimizer):
    """
    Specialized optimizer for shoot-on-the-move scenarios.
    Handles velocity compensation and predicts target interception.
    """

    def __init__(
        self,
        robot: DualTurretRobot,
        config: OptimizationConfig,
        lead_time_compensation: bool = True
    ):
        super().__init__(robot, config)
        self.lead_time_compensation = lead_time_compensation

    def optimize_with_velocity(
        self,
        robot_vx: float,
        robot_vy: float,
        method: str = 'local'
    ) -> DualShotSolution:
        """
        Optimize shots accounting for robot velocity.

        Args:
            robot_vx: Robot velocity in field X direction (m/s)
            robot_vy: Robot velocity in field Y direction (m/s)
            method: Optimization method

        Returns:
            DualShotSolution compensated for motion
        """
        # Set robot velocity
        self.robot.velocity = np.array([robot_vx, robot_vy, 0.0])

        # Run optimization
        return self.optimize(method=method, use_drag=True)

    def compute_velocity_compensation(
        self,
        base_solution: DualShotSolution,
        robot_vx: float,
        robot_vy: float
    ) -> Tuple[float, float, float, float]:
        """
        Compute yaw adjustments needed to compensate for robot velocity.

        This is a simplified compensation that adjusts aim point based on
        how much the projectile will drift due to robot motion.

        Returns:
            (left_yaw_adjustment, right_yaw_adjustment,
             left_speed_adjustment, right_speed_adjustment)
        """
        robot_vel = np.array([robot_vx, robot_vy, 0.0])

        # Estimate flight time from base solution
        avg_flight_time = (
            base_solution.left_shot.flight_time +
            base_solution.right_shot.flight_time
        ) / 2

        # Robot moves this much during flight
        drift = robot_vel * avg_flight_time

        # Need to aim "behind" current target position by drift amount
        # This means adjusting yaw in opposite direction of robot motion

        # For left turret
        left_yaw = base_solution.left_shot.yaw
        left_to_target = self.config.target_position[:2] - base_solution.left_shot.launch_position[:2]
        compensated_target_left = left_to_target - drift[:2]
        compensated_yaw_left = np.arctan2(compensated_target_left[1], compensated_target_left[0])
        left_yaw_adj = compensated_yaw_left - left_yaw

        # For right turret
        right_yaw = base_solution.right_shot.yaw
        right_to_target = self.config.target_position[:2] - base_solution.right_shot.launch_position[:2]
        compensated_target_right = right_to_target - drift[:2]
        compensated_yaw_right = np.arctan2(compensated_target_right[1], compensated_target_right[0])
        right_yaw_adj = compensated_yaw_right - right_yaw

        # Speed adjustments (increase if moving away, decrease if moving toward)
        target_dir_left = left_to_target / np.linalg.norm(left_to_target)
        velocity_component_left = np.dot(robot_vel[:2], target_dir_left)
        left_speed_adj = -velocity_component_left * 0.5  # Partial compensation

        target_dir_right = right_to_target / np.linalg.norm(right_to_target)
        velocity_component_right = np.dot(robot_vel[:2], target_dir_right)
        right_speed_adj = -velocity_component_right * 0.5

        return left_yaw_adj, right_yaw_adj, left_speed_adj, right_speed_adj


def quick_shot_solution(
    robot: DualTurretRobot,
    target_position: np.ndarray,
    robot_vx: float = 0.0,
    robot_vy: float = 0.0,
    use_drag: bool = True
) -> DualShotSolution:
    """
    Convenience function for quick shot optimization.

    Args:
        robot: DualTurretRobot instance
        target_position: [x, y, z] target in field coordinates
        robot_vx: Robot X velocity (m/s)
        robot_vy: Robot Y velocity (m/s)
        use_drag: Include air resistance

    Returns:
        Optimized dual shot solution
    """
    config = OptimizationConfig(target_position=target_position)

    if abs(robot_vx) > 0.1 or abs(robot_vy) > 0.1:
        optimizer = MovingShotOptimizer(robot, config)
        return optimizer.optimize_with_velocity(robot_vx, robot_vy)
    else:
        optimizer = ShotOptimizer(robot, config)
        return optimizer.optimize(use_drag=use_drag)
