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

# Record calibration data interactively
python main.py --record-data shot_data.json

# Interactive mode
python main.py --interactive
"""

import argparse
import numpy as np
import re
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
    load_calibration_data, save_calibration_data,
    save_calibration_params, load_calibration_params,
    MEASUREMENT_GROUND_IMPACT, MEASUREMENT_TARGET_POINT, MEASUREMENT_TARGET_PLANE
)
from robot_config import load_robot_config_optional, RobotCalibrationConfig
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
    cal_params, cal_file = _load_calibration_params_optional()
    if cal_file is not None:
        print(f"Loading calibration from {cal_file}")
    else:
        print("No calibration file found, using default parameters")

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

    # Load robot calibration config (optional) for wheel/ball constants and hit tolerance
    robot_cfg, robot_cfg_path = load_robot_config_optional()
    if robot_cfg_path is not None:
        print(f"Loaded robot config from {robot_cfg_path}")

    # Run calibration
    calibrator = Calibrator(
        data,
        wheel_radius=robot_cfg.wheel_radius_m,
        ball_radius=robot_cfg.ball_radius_m,
        ball_mass=robot_cfg.ball_mass_kg,
        hit_tolerance_m=robot_cfg.hit_tolerance_m,
    )
    best_params = calibrator.calibrate(method='global', verbose=True)

    # Validate
    print("\nValidation Results:")
    validation = calibrator.validate()
    print(f"  Horizontal RMSE: {validation['rmse_horizontal']:.4f} m")
    print(f"  Mean Error: {validation['mean_h_error']:.4f} m")
    print(f"  Max Error: {validation['max_h_error']:.4f} m")
    if 'hit_within_tolerance_rate' in validation and not np.isnan(validation['hit_within_tolerance_rate']):
        print(f"  Hit-within-tolerance rate: {100.0 * validation['hit_within_tolerance_rate']:.1f}%")

    # Save
    save_calibration_params(best_params, "calibrated_params.json")

    # Plot
    print("\nShowing validation plot...")
    calibrator.plot_validation()


def _load_calibration_params_optional() -> tuple[CalibrationParams, Path | None]:
    cal_file = Path("calibrated_params.json")
    if cal_file.exists():
        return load_calibration_params(str(cal_file)), cal_file
    return CalibrationParams(), None


def _parse_length_to_meters(value: str) -> float:
    """
    Parse a length like '0.25', '-6in', '15 cm', '2ft' into meters.
    If no unit is provided, assumes meters.
    """
    s = value.strip().lower()
    match = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*(mm|cm|m|in|ft|\"|')?$", s)
    if not match:
        raise ValueError(f"Could not parse length: {value!r}")

    magnitude = float(match.group(1))
    unit = match.group(2) or "m"

    unit_to_m = {
        "mm": 0.001,
        "cm": 0.01,
        "m": 1.0,
        "in": INCHES_TO_METERS,
        "\"": INCHES_TO_METERS,
        "ft": 0.3048,
        "'": 0.3048,
    }
    if unit not in unit_to_m:
        raise ValueError(f"Unknown unit: {unit!r}")
    return magnitude * unit_to_m[unit]


def _required_exit_velocity_for_ground_range(
    distance_m: float,
    hood_angle_deg: float,
    shooter_height_m: float,
    gravity: float = 9.81,
) -> float:
    """
    No-drag inverse range solution: required exit velocity to land at `distance_m`
    (first ground impact), given launch angle and launch height.
    """
    theta = np.radians(hood_angle_deg)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    if cos_t <= 1e-8:
        raise ValueError("Hood angle too close to vertical")

    D = distance_m * gravity / cos_t
    denom = 2.0 * (D * sin_t + gravity * shooter_height_m)
    if denom <= 1e-9:
        raise ValueError("No-drag solution invalid (check distance/angle/height)")

    return float(D / np.sqrt(denom))


def _exit_velocity_to_rpm(
    exit_velocity_mps: float,
    cal_params: CalibrationParams,
    wheel_radius_m: float,
) -> float:
    """Invert ShotPredictor's RPM→exit velocity model (approximately linear)."""
    mps_per_rpm = (
        (2.0 * np.pi / 60.0)
        * wheel_radius_m
        * cal_params.rpm_to_velocity_ratio
        * cal_params.velocity_scale
    )
    if mps_per_rpm <= 1e-9:
        raise ValueError("Invalid RPM→velocity conversion (check calibration params)")

    return float((exit_velocity_mps - cal_params.velocity_offset) / mps_per_rpm)


def _build_guided_ground_sweep_plan(
    robot_cfg: RobotCalibrationConfig,
    cal_params: CalibrationParams,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """
    Returns:
        (plan, skipped)

    plan entries are (distance_m, hood_angle_deg, suggested_rpm).
    skipped entries are (distance_m, hood_angle_deg, suggested_rpm_out_of_range).
    """
    limits = robot_cfg.limits
    sweep = robot_cfg.sweep

    distances = np.arange(sweep.distance_min_m, sweep.distance_max_m + 1e-9, sweep.distance_step_m)
    distances = [round(float(d), 3) for d in distances]

    angles = [float(a) for a in sweep.angles_deg] if sweep.angles_deg else []
    if not angles:
        angles = [limits.min_hood_deg, 0.5 * (limits.min_hood_deg + limits.max_hood_deg), limits.max_hood_deg]
    angles = [float(np.clip(a, limits.min_hood_deg, limits.max_hood_deg)) for a in angles]
    angles = sorted({round(a, 3) for a in angles})

    plan: list[tuple[float, float, float]] = []
    skipped: list[tuple[float, float, float]] = []

    for distance_m in distances:
        for hood_deg in angles:
            try:
                v = _required_exit_velocity_for_ground_range(
                    distance_m=distance_m,
                    hood_angle_deg=hood_deg,
                    shooter_height_m=robot_cfg.shooter_height_m,
                )
                rpm = _exit_velocity_to_rpm(v, cal_params=cal_params, wheel_radius_m=robot_cfg.wheel_radius_m)
            except Exception:
                continue

            rpm_rounded = float(np.round(rpm / 10.0) * 10.0)
            if rpm_rounded < limits.min_rpm or rpm_rounded > limits.max_rpm:
                skipped.append((distance_m, hood_deg, rpm_rounded))
            else:
                plan.append((distance_m, hood_deg, rpm_rounded))

    return plan, skipped


def run_record_data(data_file: str):
    """Interactive recorder for calibration data (saves JSON compatible with --calibrate)."""
    print("\n" + "=" * 70)
    print("RECORD CALIBRATION DATA")
    print("=" * 70)

    robot_cfg, robot_cfg_path = load_robot_config_optional()
    if robot_cfg_path is not None:
        print(f"Loaded robot config from {robot_cfg_path}")
    else:
        print("No robot_config.json found; using defaults (copy robot_config.example.json to robot_config.json to customize)")

    path = Path(data_file)
    shots = []

    if path.exists():
        choice = input(f"{data_file} exists. Append/overwrite/quit? [a/o/q] (a): ").strip().lower()
        if choice in ("", "a", "append"):
            shots = load_calibration_data(str(path))
            print(f"Loaded {len(shots)} existing shots")
        elif choice in ("o", "overwrite"):
            shots = []
        else:
            return

    style = (input("\nRecording style: guided sweep or manual? [g/m] (g): ").strip() or "g").lower()

    if style in ("m", "manual"):
        _run_record_data_manual(path, shots, robot_cfg)
        return

    _run_record_data_guided_sweep(path, shots, robot_cfg)


def _run_record_data_guided_sweep(
    path: Path,
    shots: list[ShotDataPoint],
    robot_cfg: RobotCalibrationConfig,
):
    # Guided sweep is optimized for ground-mark calibration.
    cal_params, cal_file = _load_calibration_params_optional()
    if cal_file is not None:
        print(f"Using {cal_file} to estimate starting RPMs")
    else:
        print("No calibrated params file found; using defaults to estimate starting RPMs")

    plan, skipped = _build_guided_ground_sweep_plan(robot_cfg, cal_params)
    if not plan:
        print("No valid sweep points generated. Check `robot_config.json` limits/sweep settings.")
        return

    total_settings = len(plan)
    total_shots = total_settings * max(1, int(robot_cfg.sweep.shots_per_setting))

    angles_used = sorted({a for _d, a, _r in plan})
    print("\nGuided sweep (ground mark):")
    print(f"  Distances: {robot_cfg.sweep.distance_min_m:.2f}m → {robot_cfg.sweep.distance_max_m:.2f}m "
          f"(step {robot_cfg.sweep.distance_step_m:.2f}m)")
    print(f"  Angles: {', '.join(str(a) for a in angles_used)} (deg)")
    print(f"  Shots per setting: {robot_cfg.sweep.shots_per_setting}")
    print(f"  Total settings: {total_settings} | Total shots: {total_shots}")

    if skipped:
        print(f"  Skipped combos (out of RPM range): {len(skipped)}")

    start = input("\nPress Enter to start, or 'q' to quit: ").strip().lower()
    if start in ("q", "quit", "exit"):
        return

    last_distance = None

    def save():
        save_calibration_data(shots, str(path))

    def summary():
        if not shots:
            print("No shots recorded yet.")
            return
        hit_count = sum(1 for s in shots if s.hit_target)
        print(f"Shots: {len(shots)} | Hits: {hit_count} ({100.0 * hit_count / len(shots):.1f}%)")

    shots_per = max(1, int(robot_cfg.sweep.shots_per_setting))

    print("\nCommands while entering misses: q=quit, u=undo last, p=summary, s=skip setting")

    for idx, (distance_m, hood_deg, suggested_rpm) in enumerate(plan, start=1):
        if last_distance is None or abs(distance_m - last_distance) > 1e-9:
            print(f"\n--- Move robot to {distance_m:.2f}m and place a tape mark at that distance ---")
            last_distance = distance_m

        print(f"\n[{idx}/{total_settings}] Hood {hood_deg:.1f}°, suggested {suggested_rpm:.0f} RPM")
        raw_rpm = input("RPM override (Enter to accept): ").strip().lower()
        if raw_rpm in ("q", "quit", "exit"):
            break
        if raw_rpm in ("s", "skip"):
            continue

        rpm = suggested_rpm
        if raw_rpm:
            try:
                rpm = float(raw_rpm)
            except ValueError:
                print("Invalid RPM; using suggested.")
                rpm = suggested_rpm

        shot_i = 1
        while shot_i <= shots_per:
            raw_miss = input(f"  Shot {shot_i}/{shots_per} miss (+long, -short) (e.g. -6in, +0.25m): ").strip()
            cmd = raw_miss.lower()
            if cmd in ("q", "quit", "exit"):
                return
            if cmd in ("s", "skip"):
                break
            if cmd in ("u", "undo"):
                if shots:
                    shots.pop()
                    save()
                    print("Removed last shot.")
                    if shot_i > 1:
                        shot_i -= 1
                else:
                    print("Nothing to undo.")
                continue
            if cmd in ("p", "print", "summary"):
                summary()
                continue

            try:
                horizontal_miss = _parse_length_to_meters(raw_miss) if raw_miss else 0.0
            except ValueError as e:
                print(e)
                continue

            shots.append(ShotDataPoint(
                distance_to_target=float(distance_m),
                hood_angle_degrees=float(hood_deg),
                flywheel_rpm=float(rpm),
                shooter_height=float(robot_cfg.shooter_height_m),
                target_height=0.0,
                hit_target=False,
                horizontal_miss=float(horizontal_miss),
                vertical_miss=0.0,
                measurement_type=MEASUREMENT_GROUND_IMPACT,
            ))
            save()
            print(f"  Saved shot #{len(shots)}")
            shot_i += 1

    print("\nDone.")
    summary()


def _run_record_data_manual(
    path: Path,
    shots: list[ShotDataPoint],
    robot_cfg: RobotCalibrationConfig,
):
    print("\nMeasurement modes:")
    print("  1) Ground mark (recommended): measure first ground impact vs a tape mark distance")
    print("  2) Target plane: shoot into a net/board at distance, record high/low at that plane")
    print("  3) Target point: record both long/short (at height) and high/low (at distance plane)")
    mode = (input("Mode [1]: ").strip() or "1").lower()

    shooter_height = robot_cfg.shooter_height_m
    target_height = TARGET_HEIGHT

    try:
        s = input(f"\nShooter height (m) [{shooter_height:.3f}]: ").strip()
        if s:
            shooter_height = float(s)

        if mode == "1":
            target_height = 0.0
        else:
            s = input(f"Target height (m) [{target_height:.3f}]: ").strip()
            if s:
                target_height = float(s)
    except ValueError:
        print("Invalid numeric input; using defaults.")

    hit_tolerance_m = robot_cfg.hit_tolerance_m
    try:
        s = input(f"Hit tolerance radius (e.g. goal opening) in meters [{hit_tolerance_m:.2f}]: ").strip()
        if s:
            hit_tolerance_m = float(s)
    except ValueError:
        print("Invalid tolerance; using default.")

    last_distance = 5.0
    last_angle = 45.0
    last_rpm = 4000.0

    def save():
        save_calibration_data(shots, str(path))

    def summary():
        if not shots:
            print("No shots recorded yet.")
            return
        hit_count = sum(1 for s in shots if s.hit_target)
        print(f"Shots: {len(shots)} | Hits: {hit_count} ({100.0 * hit_count / len(shots):.1f}%)")

    print("\nCommands: q=quit, u=undo last, p=print summary")
    while True:
        raw = input(f"\nDistance to mark/target (m) [{last_distance:.2f}]: ").strip()
        cmd = raw.lower()
        if cmd in ("q", "quit", "exit"):
            break
        if cmd in ("u", "undo"):
            if shots:
                shots.pop()
                save()
                print("Removed last shot.")
            else:
                print("Nothing to undo.")
            continue
        if cmd in ("p", "print", "summary"):
            summary()
            continue

        try:
            distance = float(raw) if raw else last_distance
        except ValueError:
            print("Invalid distance.")
            continue

        try:
            raw_angle = input(f"Hood angle (deg) [{last_angle:.1f}]: ").strip()
            angle = float(raw_angle) if raw_angle else last_angle

            raw_rpm = input(f"Flywheel RPM [{last_rpm:.0f}]: ").strip()
            rpm = float(raw_rpm) if raw_rpm else last_rpm
        except ValueError:
            print("Invalid angle/RPM.")
            continue

        measurement_type = MEASUREMENT_GROUND_IMPACT
        hit_target = False
        horizontal_miss = 0.0
        vertical_miss = 0.0

        if mode == "1":
            measurement_type = MEASUREMENT_GROUND_IMPACT
            raw_miss = input("Miss from mark (+long, -short). Examples: -6in, +0.25m [0]: ").strip()
            try:
                horizontal_miss = _parse_length_to_meters(raw_miss) if raw_miss else 0.0
            except ValueError as e:
                print(e)
                continue
        elif mode == "2":
            measurement_type = MEASUREMENT_TARGET_PLANE
            raw_v = input("Vertical miss at target plane (+high, -low). Examples: +8in, -0.10m [0]: ").strip()
            try:
                vertical_miss = _parse_length_to_meters(raw_v) if raw_v else 0.0
            except ValueError as e:
                print(e)
                continue
        else:
            measurement_type = MEASUREMENT_TARGET_POINT
            raw_hit = input("Went in? [y/N]: ").strip().lower()
            hit_target = raw_hit in ("y", "yes", "1", "true", "t")
            if not hit_target:
                raw_h = input("Long/short at target height (+long, -short) [0]: ").strip()
                raw_v = input("High/low at target plane (+high, -low) [0]: ").strip()
                try:
                    horizontal_miss = _parse_length_to_meters(raw_h) if raw_h else 0.0
                    vertical_miss = _parse_length_to_meters(raw_v) if raw_v else 0.0
                except ValueError as e:
                    print(e)
                    continue

        shots.append(ShotDataPoint(
            distance_to_target=float(distance),
            hood_angle_degrees=float(angle),
            flywheel_rpm=float(rpm),
            shooter_height=float(shooter_height),
            target_height=float(target_height),
            hit_target=bool(hit_target),
            horizontal_miss=float(horizontal_miss),
            vertical_miss=float(vertical_miss),
            measurement_type=measurement_type,
            target_tolerance_m=hit_tolerance_m if hit_target else None,
        ))
        save()
        print(f"Saved shot #{len(shots)}")

        last_distance, last_angle, last_rpm = float(distance), float(angle), float(rpm)

    print("\nDone.")
    summary()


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
        '--record-data', type=str, metavar='DATA_FILE',
        help='Record calibration data interactively (writes JSON)'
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
    elif args.record_data:
        run_record_data(args.record_data)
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
