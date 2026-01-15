#!/usr/bin/env python3
"""
Dual Turret Shot Optimizer for FRC 2026

A physics-based shot optimization system for robots with two turrets.
Ensures trajectories don't cross and both hit the target on the descending arc.

WORKFLOW:
=========

1. SIMULATION & DEVELOPMENT (this Python code)
   - Model your robot's dual turret geometry
   - Tune physics parameters (drag, Magnus effect) using calibration
   - Visualize trajectories and validate non-crossing constraint
   - Generate lookup tables for robot code

2. CALIBRATION (match simulation to real robot)
   - Collect real shot data from your robot
   - Run calibration to fit physics parameters
   - Validate model accuracy

3. EXPORT (for robot code)
   - Generate lookup tables (JSON, CSV)
   - Generate Java code for WPILib InterpolatingTreeMap
   - Copy generated code to your robot project

4. ROBOT CODE (you write in Java)
   - Use generated lookup tables for shot parameters
   - Apply velocity compensation for shoot-on-move
   - Port key math functions if needed for real-time adjustment


USAGE:
======

# Quick demo
python main.py --demo

# Generate lookup tables
python main.py --generate-tables

# Run calibration (requires data file)
python main.py --calibrate shot_data.json

# Interactive mode
python main.py --interactive
"""

import argparse
import numpy as np
from pathlib import Path

# Import all modules
from physics import ProjectileParams, Trajectory, compute_launch_velocity
from physics_advanced import (
    AdvancedProjectileParams, FlywheelConfig, AdvancedTrajectory,
    compute_trajectory_with_flywheel, estimate_flywheel_spin
)
from turret import DualTurretRobot, INCHES_TO_METERS
from optimizer import (
    ShotOptimizer, MovingShotOptimizer, OptimizationConfig,
    DualShotSolution, quick_shot_solution
)
from visualization import visualize_solution, TrajectoryVisualizer
from calibration import (
    Calibrator, CalibrationParams, ShotDataPoint,
    load_calibration_data, save_calibration_params, load_calibration_params
)
from lookup_tables import (
    LookupTableGenerator, TableExporter, generate_all_tables
)
from simulation import (
    SimulationRunner, StationaryMediumShot, MovingDiagonalShot,
    optimize_shot, demo
)


# ============================================================================
# Configuration - EDIT THESE FOR YOUR ROBOT
# ============================================================================

# Target position (adjust for 2026 game)
# Target height: 72 inches = 1.83 m
TARGET_HEIGHT = 72 * INCHES_TO_METERS  # 1.83 m
TARGET_POSITION = np.array([8.23, 4.115, TARGET_HEIGHT])  # x, y, z in meters

# Robot configuration
TURRET_SEPARATION_INCHES = 20.0  # Distance between turrets
SHOOTER_HEIGHT = 0.5  # Height of shooters above ground (meters)

# Projectile (game piece) properties - 2026 game piece
# Ball diameter: 5.9 inches
GAME_PIECE_DIAMETER_INCHES = 5.9
GAME_PIECE_DIAMETER = GAME_PIECE_DIAMETER_INCHES * INCHES_TO_METERS  # 0.15 m
GAME_PIECE_RADIUS = GAME_PIECE_DIAMETER / 2  # 0.075 m
GAME_PIECE_MASS = 0.235  # kg (adjust when actual mass is known)

# Flywheel configuration
FLYWHEEL_WHEEL_RADIUS = 0.051  # meters (2 inch radius)
SPIN_TRANSFER_RATIO = 0.4  # Ball spin / flywheel surface speed


# ============================================================================
# Main Functions
# ============================================================================

def run_demo():
    """Run a quick demonstration of the optimizer."""
    print("\n" + "="*70)
    print("DUAL TURRET SHOT OPTIMIZER - DEMO")
    print("="*70)

    # Create robot
    robot = DualTurretRobot(
        turret_separation=TURRET_SEPARATION_INCHES * INCHES_TO_METERS,
        shooter_height=SHOOTER_HEIGHT
    )

    # Scenario 1: Stationary shot at 5m
    print("\n[1/3] Stationary shot at 5m...")
    robot.set_state(
        position=np.array([TARGET_POSITION[0] - 5.0, TARGET_POSITION[1], 0.0]),
        heading=0.0
    )
    solution1 = quick_shot_solution(robot, TARGET_POSITION)
    print(f"  Valid: {solution1.is_valid}")
    print(f"  Left:  pitch={np.degrees(solution1.left_shot.pitch):.1f}°, "
          f"speed={solution1.left_shot.exit_speed:.1f} m/s")
    print(f"  Right: pitch={np.degrees(solution1.right_shot.pitch):.1f}°, "
          f"speed={solution1.right_shot.exit_speed:.1f} m/s")
    print(f"  Min separation: {solution1.min_separation:.3f}m")

    # Scenario 2: Angled shot
    print("\n[2/3] Angled shot (30° offset)...")
    angle = np.radians(30)
    robot.set_state(
        position=np.array([
            TARGET_POSITION[0] - 5.0 * np.cos(angle),
            TARGET_POSITION[1] - 5.0 * np.sin(angle),
            0.0
        ]),
        heading=angle
    )
    solution2 = quick_shot_solution(robot, TARGET_POSITION)
    print(f"  Valid: {solution2.is_valid}")
    print(f"  Min separation: {solution2.min_separation:.3f}m")

    # Scenario 3: Moving shot
    print("\n[3/3] Moving shot (1.5 m/s forward, 1.0 m/s lateral)...")
    robot.set_state(
        position=np.array([TARGET_POSITION[0] - 5.0, TARGET_POSITION[1], 0.0]),
        heading=0.0,
        velocity=np.array([1.5, 1.0, 0.0])
    )
    solution3 = quick_shot_solution(robot, TARGET_POSITION, robot_vx=1.5, robot_vy=1.0)
    print(f"  Valid: {solution3.is_valid}")
    print(f"  Min separation: {solution3.min_separation:.3f}m")

    # Visualize the moving shot
    print("\n\nShowing visualization of moving shot...")
    visualize_solution(solution3, robot, TARGET_POSITION)

    print("\n" + "="*70)
    print("DEMO COMPLETE")
    print("="*70)


def run_table_generation(output_dir: str = "./output"):
    """Generate lookup tables for robot code."""
    print("\n" + "="*70)
    print("GENERATING LOOKUP TABLES")
    print("="*70)

    # Check for calibration file
    cal_file = Path("calibrated_params.json")
    if cal_file.exists():
        print(f"Loading calibration from {cal_file}")
        cal_params = load_calibration_params(str(cal_file))
    else:
        print("No calibration file found, using default parameters")
        cal_params = CalibrationParams()

    # Generate tables
    generate_all_tables(
        target_position=TARGET_POSITION,
        output_dir=output_dir,
        turret_separation_inches=TURRET_SEPARATION_INCHES,
        shooter_height=SHOOTER_HEIGHT,
        calibration_params=cal_params
    )


def run_calibration(data_file: str):
    """Run calibration on shot data."""
    print("\n" + "="*70)
    print("RUNNING CALIBRATION")
    print("="*70)

    # Load data
    print(f"Loading data from {data_file}...")
    data = load_calibration_data(data_file)
    print(f"Loaded {len(data)} shots")

    # Run calibration
    calibrator = Calibrator(data)
    best_params = calibrator.calibrate(method='global', verbose=True)

    # Validate
    print("\nValidation Results:")
    validation = calibrator.validate()
    print(f"  Horizontal RMSE: {validation['rmse_horizontal']:.4f} m")
    print(f"  Mean Error: {validation['mean_h_error']:.4f} m")
    print(f"  Max Error: {validation['max_h_error']:.4f} m")

    # Save
    save_calibration_params(best_params, "calibrated_params.json")

    # Plot
    print("\nShowing validation plot...")
    calibrator.plot_validation()


def run_interactive():
    """Interactive mode for exploring shots."""
    print("\n" + "="*70)
    print("INTERACTIVE MODE")
    print("="*70)

    robot = DualTurretRobot(
        turret_separation=TURRET_SEPARATION_INCHES * INCHES_TO_METERS,
        shooter_height=SHOOTER_HEIGHT
    )

    while True:
        print("\nEnter shot parameters (or 'q' to quit):")

        try:
            dist = input("  Distance to target (m) [5.0]: ").strip()
            dist = float(dist) if dist else 5.0

            angle = input("  Angle offset (degrees) [0]: ").strip()
            angle = float(angle) if angle else 0.0

            vx = input("  Robot vx (m/s) [0]: ").strip()
            vx = float(vx) if vx else 0.0

            vy = input("  Robot vy (m/s) [0]: ").strip()
            vy = float(vy) if vy else 0.0

        except ValueError:
            print("Invalid input, try again")
            continue

        if dist == 'q':
            break

        # Setup robot
        angle_rad = np.radians(angle)
        robot.set_state(
            position=np.array([
                TARGET_POSITION[0] - dist * np.cos(angle_rad),
                TARGET_POSITION[1] - dist * np.sin(angle_rad),
                0.0
            ]),
            heading=angle_rad,
            velocity=np.array([vx, vy, 0.0])
        )

        # Optimize
        print("\nOptimizing...")
        solution = quick_shot_solution(robot, TARGET_POSITION, vx, vy)

        # Results
        print("\n" + "-"*50)
        print("RESULTS:")
        print("-"*50)
        print(f"Valid solution: {solution.is_valid}")
        print(f"\nLeft Turret:")
        print(f"  Yaw:   {np.degrees(solution.left_shot.yaw):.2f}°")
        print(f"  Pitch: {np.degrees(solution.left_shot.pitch):.2f}°")
        print(f"  Speed: {solution.left_shot.exit_speed:.2f} m/s")
        print(f"  Miss:  {solution.left_shot.miss_distance:.4f} m")
        print(f"\nRight Turret:")
        print(f"  Yaw:   {np.degrees(solution.right_shot.yaw):.2f}°")
        print(f"  Pitch: {np.degrees(solution.right_shot.pitch):.2f}°")
        print(f"  Speed: {solution.right_shot.exit_speed:.2f} m/s")
        print(f"  Miss:  {solution.right_shot.miss_distance:.4f} m")
        print(f"\nMin trajectory separation: {solution.min_separation:.4f} m")

        show = input("\nShow visualization? (y/n) [y]: ").strip().lower()
        if show != 'n':
            visualize_solution(solution, robot, TARGET_POSITION)


def compare_physics_models():
    """Compare drag-only vs drag+Magnus trajectories."""
    print("\n" + "="*70)
    print("PHYSICS MODEL COMPARISON")
    print("="*70)

    from physics_advanced import compare_trajectories_drag_vs_magnus
    import matplotlib.pyplot as plt

    # Launch conditions
    launch_pos = np.array([0, 0, 0.5])
    exit_speed = 15.0
    pitch = np.radians(50)
    launch_vel = np.array([
        exit_speed * np.cos(pitch),
        0,
        exit_speed * np.sin(pitch)
    ])

    # Different spin rates
    spin_rpms = [0, 1000, 2000, 3000, 4000]

    plt.figure(figsize=(12, 6))

    for rpm in spin_rpms:
        spin_rad_s = rpm * 2 * np.pi / 60 * 0.4  # Approximate ball spin

        traj = AdvancedTrajectory(
            launch_pos, launch_vel,
            initial_spin=spin_rad_s
        )

        points = traj.points
        distances = [np.sqrt(p[1][0]**2 + p[1][1]**2) for p in points]
        heights = [p[1][2] for p in points]

        label = f"{rpm} RPM" if rpm > 0 else "No spin"
        plt.plot(distances, heights, label=label, linewidth=2)

    plt.xlabel('Horizontal Distance (m)')
    plt.ylabel('Height (m)')
    plt.title('Effect of Spin (Magnus Effect) on Trajectory')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(y=TARGET_HEIGHT, color='gold', linestyle='--', label='Target height')
    plt.show()


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Dual Turret Shot Optimizer for FRC 2026",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        '--demo', action='store_true',
        help='Run a quick demonstration'
    )
    parser.add_argument(
        '--generate-tables', action='store_true',
        help='Generate lookup tables for robot code'
    )
    parser.add_argument(
        '--output-dir', type=str, default='./output',
        help='Output directory for generated files'
    )
    parser.add_argument(
        '--calibrate', type=str, metavar='DATA_FILE',
        help='Run calibration on shot data file'
    )
    parser.add_argument(
        '--interactive', action='store_true',
        help='Run in interactive mode'
    )
    parser.add_argument(
        '--compare-physics', action='store_true',
        help='Compare physics models (drag vs Magnus)'
    )

    args = parser.parse_args()

    if args.demo:
        run_demo()
    elif args.generate_tables:
        run_table_generation(args.output_dir)
    elif args.calibrate:
        run_calibration(args.calibrate)
    elif args.interactive:
        run_interactive()
    elif args.compare_physics:
        compare_physics_models()
    else:
        # Default: show help and run demo
        parser.print_help()
        print("\n")
        run_demo()


if __name__ == "__main__":
    main()
