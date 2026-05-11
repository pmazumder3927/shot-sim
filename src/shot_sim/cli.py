"""Calibration CLI for shot-sim.

Two main commands:

* ``--record-data <file.json>`` - interactive recorder, defaults to a
  guided sweep over the configured distance / angle grid.
* ``--calibrate <file.json>`` - fit physics parameters to a recorded
  data file and write ``calibrated_params.json``.

Files:
  - ``robot_config.json``    (optional, gitignored): robot limits + sweep ranges
  - ``robot_config.example.json``: starter template to copy
  - ``shot_data.json``       (gitignored): recorded shots for calibration
  - ``calibrated_params.json``: output of the calibration fit
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibration import (
    MEASUREMENT_GROUND_IMPACT,
    MEASUREMENT_TARGET_PLANE,
    MEASUREMENT_TARGET_POINT,
    CalibrationParams,
    Calibrator,
    ShotDataPoint,
    load_calibration_data,
    load_calibration_params,
    save_calibration_data,
    save_calibration_params,
)
from .robot_config import RobotCalibrationConfig, load_robot_config_optional

INCHES_TO_METERS = 0.0254
DEFAULT_TARGET_HEIGHT_M = 72 * INCHES_TO_METERS


@dataclass(frozen=True)
class SweepSetting:
    distance_m: float
    hood_deg: float
    rpm: float
    rpm_unclamped: float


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
        '"': INCHES_TO_METERS,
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
    """
    Invert ShotPredictor's RPM→exit velocity model.

    ShotPredictor uses:
      exit_velocity = rpm * (2π/60 * wheel_radius * rpm_to_velocity_ratio * velocity_scale) + velocity_offset
    """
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
) -> tuple[list[SweepSetting], int]:
    """
    Returns:
        (plan, num_failed)

    `rpm` is always clamped to robot limits so you still get a full sweep even if
    some distances can't be hit exactly at min/max RPM.
    """
    limits = robot_cfg.limits
    sweep = robot_cfg.sweep

    distances = np.arange(sweep.distance_min_m, sweep.distance_max_m + 1e-9, sweep.distance_step_m)
    distances = [round(float(d), 3) for d in distances]

    angles = [float(a) for a in sweep.angles_deg] if sweep.angles_deg else []
    if not angles:
        angles = [
            limits.min_hood_deg,
            0.5 * (limits.min_hood_deg + limits.max_hood_deg),
            limits.max_hood_deg,
        ]
    angles = [float(np.clip(a, limits.min_hood_deg, limits.max_hood_deg)) for a in angles]
    angles = sorted({round(a, 3) for a in angles})

    plan: list[SweepSetting] = []
    failed = 0

    for distance_m in distances:
        for hood_deg in angles:
            try:
                v = _required_exit_velocity_for_ground_range(
                    distance_m=distance_m,
                    hood_angle_deg=hood_deg,
                    shooter_height_m=robot_cfg.shooter_height_m,
                )
                rpm_unclamped = _exit_velocity_to_rpm(
                    v, cal_params=cal_params, wheel_radius_m=robot_cfg.wheel_radius_m
                )
            except Exception:
                failed += 1
                continue

            rpm_clamped = float(np.clip(rpm_unclamped, limits.min_rpm, limits.max_rpm))
            rpm_clamped = float(np.round(rpm_clamped / 10.0) * 10.0)
            plan.append(
                SweepSetting(
                    distance_m=distance_m,
                    hood_deg=hood_deg,
                    rpm=rpm_clamped,
                    rpm_unclamped=float(rpm_unclamped),
                )
            )

    return plan, failed


def init_robot_config(force: bool = False) -> None:
    """
    Create `robot_config.json` from `robot_config.example.json` (or defaults).
    """
    out_path = Path("robot_config.json")
    example_path = Path("robot_config.example.json")

    if out_path.exists() and not force:
        raise SystemExit("robot_config.json already exists (use --force to overwrite)")

    if example_path.exists():
        out_path.write_text(example_path.read_text())
        print(f"Wrote {out_path} from {example_path}")
        return

    RobotCalibrationConfig().save(out_path)
    print(f"Wrote {out_path} with defaults")


def run_calibration(data_file: str, method: str) -> None:
    """
    Fit calibration parameters to `shot_data.json` (or any provided data file).
    Writes `calibrated_params.json`.
    """
    data = load_calibration_data(data_file)
    print(f"Loaded {len(data)} shots from {data_file}")

    robot_cfg, robot_cfg_path = load_robot_config_optional()
    if robot_cfg_path is not None:
        print(f"Loaded robot config from {robot_cfg_path}")

    calibrator = Calibrator(
        data,
        wheel_radius=robot_cfg.wheel_radius_m,
        ball_radius=robot_cfg.ball_radius_m,
        ball_mass=robot_cfg.ball_mass_kg,
        hit_tolerance_m=robot_cfg.hit_tolerance_m,
    )

    best_params = calibrator.calibrate(method=method, verbose=True)
    save_calibration_params(best_params, "calibrated_params.json")
    print("Saved calibrated params to calibrated_params.json")

    validation = calibrator.validate(best_params)
    print("\nValidation:")
    if not np.isnan(validation.get("rmse_horizontal", float("nan"))):
        print(f"  Horizontal RMSE: {validation['rmse_horizontal']:.4f} m")
    if not np.isnan(validation.get("rmse_vertical", float("nan"))):
        print(f"  Vertical RMSE:   {validation['rmse_vertical']:.4f} m")
    if not np.isnan(validation.get("hit_within_tolerance_rate", float("nan"))):
        print(
            f"  Hit-within-tolerance rate: {100.0 * validation['hit_within_tolerance_rate']:.1f}%"
        )


def run_record_data(data_file: str) -> None:
    """
    Interactive recorder for calibration data (writes JSON compatible with `--calibrate`).
    Default: guided sweep (ground mark).
    """
    robot_cfg, robot_cfg_path = load_robot_config_optional()
    if robot_cfg_path is not None:
        print(f"Loaded robot config from {robot_cfg_path}")
    else:
        print("No robot_config.json found; using defaults (run --init-robot-config to create one)")

    path = Path(data_file)
    shots: list[ShotDataPoint] = []

    if path.exists():
        choice = input(f"{data_file} exists. Append/overwrite/quit? [a/o/q] (a): ").strip().lower()
        if choice in ("", "a", "append"):
            shots = load_calibration_data(str(path))
            print(f"Loaded {len(shots)} existing shots")
        elif choice in ("o", "overwrite"):
            shots = []
        else:
            return

    style = (input("Recording style: guided sweep or manual? [g/m] (g): ").strip() or "g").lower()
    if style in ("m", "manual"):
        _run_record_data_manual(path, shots, robot_cfg)
        return

    _run_record_data_guided_sweep(path, shots, robot_cfg)


def _run_record_data_guided_sweep(
    path: Path,
    shots: list[ShotDataPoint],
    robot_cfg: RobotCalibrationConfig,
) -> None:
    cal_params, cal_file = _load_calibration_params_optional()
    if cal_file is not None:
        print(f"Using {cal_file} to estimate starting RPMs")
    else:
        print("No calibrated_params.json found; using defaults to estimate starting RPMs")

    plan, failed = _build_guided_ground_sweep_plan(robot_cfg, cal_params)
    if not plan:
        print("No valid sweep points generated. Check `robot_config.json` limits/sweep settings.")
        return

    shots_per_setting = max(1, int(robot_cfg.sweep.shots_per_setting))

    existing_counts: dict[tuple[float, float], int] = {}
    for s in shots:
        if getattr(s, "measurement_type", "") != MEASUREMENT_GROUND_IMPACT:
            continue
        key = (round(float(s.distance_to_target), 3), round(float(s.hood_angle_degrees), 3))
        existing_counts[key] = existing_counts.get(key, 0) + 1

    total_settings = len(plan)
    total_shots_needed = total_settings * shots_per_setting
    already = sum(
        min(existing_counts.get((s.distance_m, s.hood_deg), 0), shots_per_setting) for s in plan
    )

    angles_used = sorted({s.hood_deg for s in plan})
    print("\nGuided sweep (ground mark):")
    print(
        f"  Distances: {robot_cfg.sweep.distance_min_m:.2f}m → {robot_cfg.sweep.distance_max_m:.2f}m "
        f"(step {robot_cfg.sweep.distance_step_m:.2f}m)"
    )
    print(f"  Angles: {', '.join(str(a) for a in angles_used)} (deg)")
    print(f"  Shots per setting: {shots_per_setting}")
    print(f"  Progress: {already}/{total_shots_needed} shots recorded toward this sweep")
    if failed:
        print(f"  Failed to compute starting RPM for {failed} combos (skipped)")

    start = input("\nPress Enter to start/resume, or 'q' to quit: ").strip().lower()
    if start in ("q", "quit", "exit"):
        return

    auto_adjust = (
        input("Auto-adjust RPM within each setting based on miss? [Y/n] (Y): ").strip() or "y"
    ).lower()
    auto_adjust = auto_adjust not in ("n", "no", "0", "false", "f")

    def save() -> None:
        save_calibration_data(shots, str(path))

    def summary() -> None:
        if not shots:
            print("No shots recorded yet.")
            return
        hit_count = sum(1 for s in shots if s.hit_target)
        print(f"Shots: {len(shots)} | Hits: {hit_count} ({100.0 * hit_count / len(shots):.1f}%)")

    last_distance: float | None = None

    print("\nCommands while entering misses: q=quit, u=undo last, p=summary, s=skip setting")

    for idx, setting in enumerate(plan, start=1):
        distance_m = setting.distance_m
        hood_deg = setting.hood_deg
        suggested_rpm = setting.rpm
        key = (distance_m, hood_deg)
        already_here = existing_counts.get(key, 0)
        remaining = shots_per_setting - already_here
        if remaining <= 0:
            continue

        if last_distance is None or abs(distance_m - last_distance) > 1e-9:
            print(
                f"\n--- Move robot to {distance_m:.2f}m and place a tape mark at that distance ---"
            )
            last_distance = distance_m

        print(
            f"\n[{idx}/{total_settings}] Hood {hood_deg:.1f}° | need {remaining}/{shots_per_setting} shots"
        )
        if setting.rpm_unclamped < robot_cfg.limits.min_rpm - 1e-6:
            print(
                f"Suggested RPM: {suggested_rpm:.0f} (clamped up from {setting.rpm_unclamped:.0f})"
            )
        elif setting.rpm_unclamped > robot_cfg.limits.max_rpm + 1e-6:
            print(
                f"Suggested RPM: {suggested_rpm:.0f} (clamped down from {setting.rpm_unclamped:.0f})"
            )
        else:
            print(f"Suggested RPM: {suggested_rpm:.0f}")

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
        while shot_i <= remaining:
            raw_miss = input(
                f"  Shot {shot_i}/{remaining} miss (+long, -short) (e.g. -6in, +0.25m): "
            ).strip()
            cmd = raw_miss.lower()
            if cmd in ("q", "quit", "exit"):
                return
            if cmd in ("s", "skip"):
                break
            if cmd in ("u", "undo"):
                if shots:
                    removed = shots.pop()
                    save()
                    print("Removed last shot.")
                    if getattr(removed, "measurement_type", "") == MEASUREMENT_GROUND_IMPACT:
                        removed_key = (
                            round(float(removed.distance_to_target), 3),
                            round(float(removed.hood_angle_degrees), 3),
                        )
                        existing_counts[removed_key] = max(
                            0, existing_counts.get(removed_key, 1) - 1
                        )
                        if removed_key == key and shot_i > 1:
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

            shots.append(
                ShotDataPoint(
                    distance_to_target=float(distance_m),
                    hood_angle_degrees=float(hood_deg),
                    flywheel_rpm=float(rpm),
                    shooter_height=float(robot_cfg.shooter_height_m),
                    target_height=0.0,
                    hit_target=False,
                    horizontal_miss=float(horizontal_miss),
                    vertical_miss=0.0,
                    measurement_type=MEASUREMENT_GROUND_IMPACT,
                )
            )
            save()
            existing_counts[key] = existing_counts.get(key, 0) + 1
            print(f"  Saved shot #{len(shots)}")

            if auto_adjust:
                actual = float(distance_m + horizontal_miss)
                if actual > 0.25:
                    rpm_next = float(rpm * np.sqrt(max(distance_m / actual, 0.05)))
                    rpm_next = float(
                        np.clip(rpm_next, robot_cfg.limits.min_rpm, robot_cfg.limits.max_rpm)
                    )
                    rpm_next = float(np.round(rpm_next / 10.0) * 10.0)
                    if abs(rpm_next - rpm) >= 10.0:
                        print(f"  Next RPM suggestion: {rpm_next:.0f}")
                    rpm = rpm_next

            shot_i += 1

    print("\nDone.")
    summary()


def _run_record_data_manual(
    path: Path,
    shots: list[ShotDataPoint],
    robot_cfg: RobotCalibrationConfig,
) -> None:
    print("\nMeasurement modes:")
    print("  1) Ground mark: measure first ground impact vs a tape mark distance")
    print("  2) Target plane: shoot into a net/board at distance, record high/low at that plane")
    print("  3) Target point: record both long/short (at height) and high/low (at distance plane)")
    mode = (input("Mode [1]: ").strip() or "1").lower()

    shooter_height = robot_cfg.shooter_height_m
    target_height = DEFAULT_TARGET_HEIGHT_M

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
        s = input(f"Hit tolerance radius in meters [{hit_tolerance_m:.2f}]: ").strip()
        if s:
            hit_tolerance_m = float(s)
    except ValueError:
        print("Invalid tolerance; using default.")

    last_distance = 5.0
    last_angle = 45.0
    last_rpm = 4000.0

    def save() -> None:
        save_calibration_data(shots, str(path))

    def summary() -> None:
        if not shots:
            print("No shots recorded yet.")
            return
        hit_count = sum(1 for s in shots if s.hit_target)
        print(f"Shots: {len(shots)} | Hits: {hit_count} ({100.0 * hit_count / len(shots):.1f}%)")

    print("\nCommands: q=quit, u=undo last, p=summary")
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
            raw_v = input(
                "Vertical miss at target plane (+high, -low). Examples: +8in, -0.10m [0]: "
            ).strip()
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

        shots.append(
            ShotDataPoint(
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
            )
        )
        save()
        print(f"Saved shot #{len(shots)}")

        last_distance, last_angle, last_rpm = float(distance), float(angle), float(rpm)

    print("\nDone.")
    summary()


def main() -> None:
    parser = argparse.ArgumentParser(description="shot-sim calibration CLI")
    parser.add_argument(
        "--init-robot-config", action="store_true", help="Create robot_config.json from example"
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite when used with --init-robot-config"
    )
    parser.add_argument(
        "--record-data", type=str, metavar="DATA_FILE", help="Record calibration shots to JSON"
    )
    parser.add_argument(
        "--calibrate",
        type=str,
        metavar="DATA_FILE",
        help="Fit parameters from a shot data JSON file",
    )
    parser.add_argument(
        "--method",
        choices=["local", "global"],
        default="global",
        help="Calibration optimizer method (default: global)",
    )

    args = parser.parse_args()

    if args.init_robot_config:
        init_robot_config(force=args.force)
        return

    if args.record_data:
        run_record_data(args.record_data)
        return

    if args.calibrate:
        run_calibration(args.calibrate, method=args.method)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
