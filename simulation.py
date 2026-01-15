"""
Main simulation module for dual-turret shot optimization.
Provides interactive scenarios and testing capabilities.
"""

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass

from physics import ProjectileParams, GRAVITY
from turret import DualTurretRobot, INCHES_TO_METERS
from optimizer import (
    ShotOptimizer, MovingShotOptimizer, OptimizationConfig,
    DualShotSolution, quick_shot_solution
)
from visualization import visualize_solution, TrajectoryVisualizer


# ============================================================================
# FRC 2026 Game Configuration (adjust based on actual game specs)
# ============================================================================

@dataclass
class GameConfig:
    """Configuration for the 2026 FRC game."""
    # Target (reef/goal) position - adjust for actual game
    # Assuming target is at center of field, elevated
    target_x: float = 8.23  # meters (mid-field)
    target_y: float = 4.115  # meters (centered)
    target_z: float = 72 * INCHES_TO_METERS  # 72 inches = 1.83 m

    # Target geometry
    target_opening_diameter: float = 0.5  # meters

    # Game piece parameters - 2026: 5.9 inch diameter ball
    game_piece_mass: float = 0.235  # kg (adjust when known)
    game_piece_diameter: float = 5.9 * INCHES_TO_METERS  # 5.9 inches = 0.15 m

    @property
    def target_position(self) -> np.ndarray:
        return np.array([self.target_x, self.target_y, self.target_z])

    @property
    def projectile(self) -> ProjectileParams:
        return ProjectileParams(
            mass=self.game_piece_mass,
            radius=self.game_piece_diameter / 2,
            drag_coefficient=0.47
        )


# Default game configuration
DEFAULT_GAME = GameConfig()


# ============================================================================
# Simulation Scenarios
# ============================================================================

class Scenario:
    """Base class for simulation scenarios."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def setup(self) -> tuple[DualTurretRobot, np.ndarray]:
        """Setup and return robot and target position."""
        raise NotImplementedError

    def get_robot_velocity(self) -> np.ndarray:
        """Get robot velocity for this scenario."""
        return np.array([0.0, 0.0, 0.0])


class StationaryCloseShot(Scenario):
    """Robot stationary, close to target."""

    def __init__(self):
        super().__init__(
            "Stationary Close Shot",
            "Robot at 3m from target, stationary"
        )

    def setup(self):
        robot = DualTurretRobot(
            turret_separation=20 * INCHES_TO_METERS,
            shooter_height=0.5,
            projectile=DEFAULT_GAME.projectile
        )

        target = DEFAULT_GAME.target_position
        # Position robot 3m from target
        robot_pos = np.array([target[0] - 3.0, target[1], 0.0])
        robot.set_state(robot_pos, heading=0.0)

        return robot, target


class StationaryMediumShot(Scenario):
    """Robot stationary, medium distance."""

    def __init__(self):
        super().__init__(
            "Stationary Medium Shot",
            "Robot at 5m from target, stationary"
        )

    def setup(self):
        robot = DualTurretRobot(
            turret_separation=20 * INCHES_TO_METERS,
            shooter_height=0.5,
            projectile=DEFAULT_GAME.projectile
        )

        target = DEFAULT_GAME.target_position
        robot_pos = np.array([target[0] - 5.0, target[1], 0.0])
        robot.set_state(robot_pos, heading=0.0)

        return robot, target


class StationaryLongShot(Scenario):
    """Robot stationary, far from target."""

    def __init__(self):
        super().__init__(
            "Stationary Long Shot",
            "Robot at 7m from target, stationary"
        )

    def setup(self):
        robot = DualTurretRobot(
            turret_separation=20 * INCHES_TO_METERS,
            shooter_height=0.5,
            projectile=DEFAULT_GAME.projectile
        )

        target = DEFAULT_GAME.target_position
        robot_pos = np.array([target[0] - 7.0, target[1], 0.0])
        robot.set_state(robot_pos, heading=0.0)

        return robot, target


class StationaryAngleShot(Scenario):
    """Robot stationary, shooting at an angle."""

    def __init__(self, angle_degrees: float = 30):
        self.angle_degrees = angle_degrees
        super().__init__(
            f"Stationary Angle Shot ({angle_degrees}°)",
            f"Robot at 5m, offset {angle_degrees}° from target centerline"
        )

    def setup(self):
        robot = DualTurretRobot(
            turret_separation=20 * INCHES_TO_METERS,
            shooter_height=0.5,
            projectile=DEFAULT_GAME.projectile
        )

        target = DEFAULT_GAME.target_position
        distance = 5.0
        angle_rad = np.radians(self.angle_degrees)

        # Position robot at angle from target
        robot_pos = np.array([
            target[0] - distance * np.cos(angle_rad),
            target[1] - distance * np.sin(angle_rad),
            0.0
        ])
        # Robot facing target
        heading = np.arctan2(target[1] - robot_pos[1], target[0] - robot_pos[0])
        robot.set_state(robot_pos, heading=heading)

        return robot, target


class MovingForwardShot(Scenario):
    """Robot moving toward target."""

    def __init__(self, speed: float = 2.0):
        self.speed = speed
        super().__init__(
            f"Moving Forward ({speed} m/s)",
            f"Robot at 5m, moving toward target at {speed} m/s"
        )

    def setup(self):
        robot = DualTurretRobot(
            turret_separation=20 * INCHES_TO_METERS,
            shooter_height=0.5,
            projectile=DEFAULT_GAME.projectile
        )

        target = DEFAULT_GAME.target_position
        robot_pos = np.array([target[0] - 5.0, target[1], 0.0])
        robot.set_state(robot_pos, heading=0.0, velocity=np.array([self.speed, 0.0, 0.0]))

        return robot, target

    def get_robot_velocity(self):
        return np.array([self.speed, 0.0, 0.0])


class MovingLateralShot(Scenario):
    """Robot strafing sideways while shooting."""

    def __init__(self, speed: float = 1.5):
        self.speed = speed
        super().__init__(
            f"Moving Lateral ({speed} m/s)",
            f"Robot at 5m, strafing at {speed} m/s"
        )

    def setup(self):
        robot = DualTurretRobot(
            turret_separation=20 * INCHES_TO_METERS,
            shooter_height=0.5,
            projectile=DEFAULT_GAME.projectile
        )

        target = DEFAULT_GAME.target_position
        robot_pos = np.array([target[0] - 5.0, target[1] - 1.0, 0.0])
        robot.set_state(robot_pos, heading=0.0, velocity=np.array([0.0, self.speed, 0.0]))

        return robot, target

    def get_robot_velocity(self):
        return np.array([0.0, self.speed, 0.0])


class MovingDiagonalShot(Scenario):
    """Robot moving diagonally while shooting."""

    def __init__(self, vx: float = 1.5, vy: float = 1.0):
        self.vx = vx
        self.vy = vy
        super().__init__(
            f"Moving Diagonal ({vx}, {vy} m/s)",
            f"Robot moving diagonally at ({vx}, {vy}) m/s"
        )

    def setup(self):
        robot = DualTurretRobot(
            turret_separation=20 * INCHES_TO_METERS,
            shooter_height=0.5,
            projectile=DEFAULT_GAME.projectile
        )

        target = DEFAULT_GAME.target_position
        robot_pos = np.array([target[0] - 5.0, target[1] - 1.0, 0.0])
        robot.set_state(robot_pos, heading=0.0, velocity=np.array([self.vx, self.vy, 0.0]))

        return robot, target

    def get_robot_velocity(self):
        return np.array([self.vx, self.vy, 0.0])


# ============================================================================
# Simulation Runner
# ============================================================================

class SimulationRunner:
    """
    Runs shot optimization simulations for various scenarios.
    """

    def __init__(self, game_config: GameConfig = None):
        self.game_config = game_config or DEFAULT_GAME
        self.results: Dict[str, DualShotSolution] = {}

    def run_scenario(
        self,
        scenario: Scenario,
        method: str = 'local',
        visualize: bool = True,
        verbose: bool = True
    ) -> DualShotSolution:
        """
        Run a single scenario.

        Args:
            scenario: The scenario to run
            method: Optimization method ('local' or 'global')
            visualize: Whether to show visualization
            verbose: Whether to print results

        Returns:
            The optimized dual shot solution
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"Running: {scenario.name}")
            print(f"Description: {scenario.description}")
            print('='*60)

        # Setup scenario
        robot, target = scenario.setup()
        robot_vel = scenario.get_robot_velocity()

        # Create optimizer config
        config = OptimizationConfig(
            target_position=target,
            min_trajectory_separation=0.15,
            require_descending_impact=True
        )

        # Run optimization
        if np.linalg.norm(robot_vel[:2]) > 0.1:
            optimizer = MovingShotOptimizer(robot, config)
            solution = optimizer.optimize_with_velocity(robot_vel[0], robot_vel[1], method)
        else:
            optimizer = ShotOptimizer(robot, config)
            solution = optimizer.optimize(method)

        # Store result
        self.results[scenario.name] = solution

        # Print results
        if verbose:
            self._print_solution(solution, robot)

        # Visualize
        if visualize:
            visualize_solution(solution, robot, target, show_all_views=True)

        return solution

    def _print_solution(self, solution: DualShotSolution, robot: DualTurretRobot):
        """Print solution details."""
        print("\nOPTIMIZATION RESULTS:")
        print("-" * 40)

        print("\nLeft Turret:")
        print(f"  Yaw:        {np.degrees(solution.left_shot.yaw):>8.2f}°")
        print(f"  Pitch:      {np.degrees(solution.left_shot.pitch):>8.2f}°")
        print(f"  Exit Speed: {solution.left_shot.exit_speed:>8.2f} m/s")
        print(f"  Miss Dist:  {solution.left_shot.miss_distance:>8.4f} m")
        print(f"  Flight Time:{solution.left_shot.flight_time:>8.3f} s")

        print("\nRight Turret:")
        print(f"  Yaw:        {np.degrees(solution.right_shot.yaw):>8.2f}°")
        print(f"  Pitch:      {np.degrees(solution.right_shot.pitch):>8.2f}°")
        print(f"  Exit Speed: {solution.right_shot.exit_speed:>8.2f} m/s")
        print(f"  Miss Dist:  {solution.right_shot.miss_distance:>8.4f} m")
        print(f"  Flight Time:{solution.right_shot.flight_time:>8.3f} s")

        print("\nConstraints:")
        print(f"  Min Separation: {solution.min_separation:.4f} m")
        print(f"  Both Hit Target: {solution.both_hit}")
        print(f"  Trajectories Clear: {solution.trajectories_clear}")
        print(f"  VALID SOLUTION: {solution.is_valid}")

        if not solution.is_valid:
            print("\n⚠️  WARNING: Solution did not meet all constraints!")
            if not solution.both_hit:
                print("    - One or both shots missed target")
            if not solution.trajectories_clear:
                print("    - Trajectories are too close together")

    def run_all_scenarios(
        self,
        scenarios: List[Scenario] = None,
        visualize: bool = False
    ) -> Dict[str, DualShotSolution]:
        """
        Run multiple scenarios and compare results.

        Args:
            scenarios: List of scenarios to run (default: all standard scenarios)
            visualize: Whether to show visualization for each

        Returns:
            Dictionary of results by scenario name
        """
        if scenarios is None:
            scenarios = [
                StationaryCloseShot(),
                StationaryMediumShot(),
                StationaryLongShot(),
                StationaryAngleShot(30),
                StationaryAngleShot(45),
                MovingForwardShot(2.0),
                MovingLateralShot(1.5),
                MovingDiagonalShot(1.5, 1.0),
            ]

        for scenario in scenarios:
            self.run_scenario(scenario, visualize=visualize)

        # Print summary
        self._print_summary()

        return self.results

    def _print_summary(self):
        """Print summary of all results."""
        print("\n" + "="*70)
        print("SIMULATION SUMMARY")
        print("="*70)

        print(f"\n{'Scenario':<35} {'Valid':<8} {'L Miss':<10} {'R Miss':<10} {'Sep':<8}")
        print("-"*70)

        for name, sol in self.results.items():
            valid = "✓" if sol.is_valid else "✗"
            l_miss = f"{sol.left_shot.miss_distance:.4f}"
            r_miss = f"{sol.right_shot.miss_distance:.4f}"
            sep = f"{sol.min_separation:.4f}"
            print(f"{name:<35} {valid:<8} {l_miss:<10} {r_miss:<10} {sep:<8}")


# ============================================================================
# Interactive Functions
# ============================================================================

def optimize_shot(
    robot_x: float,
    robot_y: float,
    robot_heading: float,
    target_x: float,
    target_y: float,
    target_z: float,
    robot_vx: float = 0.0,
    robot_vy: float = 0.0,
    turret_separation_inches: float = 20.0,
    shooter_height: float = 0.5,
    visualize: bool = True
) -> DualShotSolution:
    """
    Main function to optimize a dual-turret shot.

    Args:
        robot_x, robot_y: Robot position (meters)
        robot_heading: Robot heading (degrees, 0 = +X direction)
        target_x, target_y, target_z: Target position (meters)
        robot_vx, robot_vy: Robot velocity (m/s)
        turret_separation_inches: Distance between turrets (inches)
        shooter_height: Height of shooters above ground (meters)
        visualize: Whether to show visualization

    Returns:
        Optimized DualShotSolution
    """
    # Create robot
    robot = DualTurretRobot(
        turret_separation=turret_separation_inches * INCHES_TO_METERS,
        shooter_height=shooter_height
    )

    # Set state
    robot.set_state(
        position=np.array([robot_x, robot_y, 0.0]),
        heading=np.radians(robot_heading),
        velocity=np.array([robot_vx, robot_vy, 0.0])
    )

    # Target
    target = np.array([target_x, target_y, target_z])

    # Optimize
    solution = quick_shot_solution(robot, target, robot_vx, robot_vy)

    # Visualize
    if visualize:
        visualize_solution(solution, robot, target, show_all_views=True)

    return solution


def demo():
    """Run a demonstration of the shot optimizer."""
    print("\n" + "="*70)
    print("DUAL TURRET SHOT OPTIMIZER - DEMONSTRATION")
    print("="*70)

    # Run a few key scenarios
    runner = SimulationRunner()

    # Stationary shot
    print("\n[1/3] Testing stationary shot at medium range...")
    runner.run_scenario(StationaryMediumShot(), visualize=True)

    # Angle shot
    print("\n[2/3] Testing angled shot...")
    runner.run_scenario(StationaryAngleShot(30), visualize=True)

    # Moving shot
    print("\n[3/3] Testing shoot-while-moving...")
    runner.run_scenario(MovingDiagonalShot(1.5, 1.0), visualize=True)

    print("\n" + "="*70)
    print("DEMONSTRATION COMPLETE")
    print("="*70)


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    # Run demo
    demo()
