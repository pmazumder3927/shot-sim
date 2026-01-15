"""
Calibration module for tuning physics model to real robot data.

Workflow:
1. Collect real shot data on the robot (distance, angle, RPM, impact point)
2. Load data into this module
3. Run optimization to fit physics parameters
4. Validate against held-out test data
5. Export tuned parameters for use in robot code
"""

import numpy as np
import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional
from scipy.optimize import minimize, differential_evolution
import matplotlib.pyplot as plt

from physics_advanced import (
    AdvancedTrajectory, AdvancedProjectileParams, FlywheelConfig,
    compute_trajectory_with_flywheel
)


@dataclass
class ShotDataPoint:
    """
    A single recorded shot from real robot testing.

    Collect this data by:
    1. Position robot at known distance from target
    2. Set shooter to known hood angle and flywheel RPM
    3. Fire shot and record where it lands (or if it hits target)
    """
    # Shooter settings
    distance_to_target: float  # meters (horizontal distance)
    hood_angle_degrees: float  # degrees
    flywheel_rpm: float  # RPM

    # Launch conditions
    shooter_height: float  # meters above ground
    target_height: float  # meters (height of target/goal)

    # Observed result
    hit_target: bool  # True if ball went in
    # If didn't hit, where did it land relative to target?
    horizontal_miss: float = 0.0  # meters, positive = overshot
    vertical_miss: float = 0.0  # meters, positive = too high

    # Optional: measured exit velocity if you have a way to measure it
    measured_exit_velocity: Optional[float] = None

    # Robot velocity during shot (for shoot-on-move calibration)
    robot_vx: float = 0.0
    robot_vy: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> 'ShotDataPoint':
        return ShotDataPoint(**d)


@dataclass
class CalibrationParams:
    """
    Tunable parameters for the physics model.
    These are what we're trying to find values for.
    """
    # Drag
    drag_coefficient: float = 0.47

    # Magnus effect
    magnus_coefficient: float = 1.0
    spin_decay_rate: float = 0.5

    # Flywheel mechanics
    spin_transfer_ratio: float = 0.4
    rpm_to_velocity_ratio: float = 0.7  # exit_vel = surface_speed * this

    # Exit velocity offset (accounts for systematic errors)
    velocity_scale: float = 1.0
    velocity_offset: float = 0.0  # m/s

    def to_array(self) -> np.ndarray:
        """Convert to array for optimization."""
        return np.array([
            self.drag_coefficient,
            self.magnus_coefficient,
            self.spin_decay_rate,
            self.spin_transfer_ratio,
            self.rpm_to_velocity_ratio,
            self.velocity_scale,
            self.velocity_offset
        ])

    @staticmethod
    def from_array(arr: np.ndarray) -> 'CalibrationParams':
        return CalibrationParams(
            drag_coefficient=arr[0],
            magnus_coefficient=arr[1],
            spin_decay_rate=arr[2],
            spin_transfer_ratio=arr[3],
            rpm_to_velocity_ratio=arr[4],
            velocity_scale=arr[5],
            velocity_offset=arr[6]
        )

    @staticmethod
    def get_bounds() -> List[Tuple[float, float]]:
        """Parameter bounds for optimization."""
        return [
            (0.2, 0.8),    # drag_coefficient
            (0.3, 2.0),    # magnus_coefficient
            (0.1, 2.0),    # spin_decay_rate
            (0.2, 0.8),    # spin_transfer_ratio
            (0.5, 0.9),    # rpm_to_velocity_ratio
            (0.8, 1.2),    # velocity_scale
            (-2.0, 2.0),   # velocity_offset
        ]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> 'CalibrationParams':
        return CalibrationParams(**d)


class ShotPredictor:
    """
    Predicts shot outcome given physics parameters.
    """

    def __init__(
        self,
        params: CalibrationParams,
        wheel_radius: float = 0.051,
        ball_radius: float = 0.075,  # 5.9" diameter / 2
        ball_mass: float = 0.235
    ):
        self.params = params
        self.wheel_radius = wheel_radius
        self.ball_radius = ball_radius
        self.ball_mass = ball_mass

    def predict_shot(self, data: ShotDataPoint) -> Tuple[float, float]:
        """
        Predict where a shot will land.

        Returns:
            (horizontal_error, vertical_error) relative to target
            Positive horizontal = overshot, positive vertical = too high
        """
        # Build projectile params
        projectile = AdvancedProjectileParams(
            mass=self.ball_mass,
            radius=self.ball_radius,
            drag_coefficient=self.params.drag_coefficient,
            magnus_coefficient=self.params.magnus_coefficient,
            spin_decay_rate=self.params.spin_decay_rate
        )

        # Build flywheel config
        flywheel = FlywheelConfig(
            wheel_radius=self.wheel_radius,
            spin_transfer_ratio=self.params.spin_transfer_ratio
        )

        # Compute exit velocity from RPM
        flywheel_omega = data.flywheel_rpm * 2 * np.pi / 60
        surface_speed = flywheel_omega * self.wheel_radius
        base_exit_velocity = surface_speed * self.params.rpm_to_velocity_ratio

        # Apply calibration adjustments
        exit_velocity = (base_exit_velocity * self.params.velocity_scale +
                        self.params.velocity_offset)

        # If we have measured velocity, use it (overrides RPM calculation)
        if data.measured_exit_velocity is not None:
            exit_velocity = data.measured_exit_velocity

        # Launch position (shooting toward +X)
        launch_pos = np.array([0.0, 0.0, data.shooter_height])

        # Target position
        target_pos = np.array([data.distance_to_target, 0.0, data.target_height])

        # Robot velocity
        robot_vel = np.array([data.robot_vx, data.robot_vy, 0.0])

        # Compute trajectory
        pitch = np.radians(data.hood_angle_degrees)
        yaw = 0.0  # Shooting straight at target

        trajectory = compute_trajectory_with_flywheel(
            launch_pos,
            yaw=yaw,
            pitch=pitch,
            flywheel_rpm=data.flywheel_rpm,
            exit_velocity=exit_velocity,
            robot_velocity=robot_vel if np.linalg.norm(robot_vel) > 0.01 else None,
            projectile=projectile,
            flywheel_config=flywheel
        )

        # Find where trajectory crosses target height
        crossings = trajectory.find_height_crossing(
            data.target_height, descending_only=True
        )

        if not crossings:
            # Ball never reached target height on descent
            # Find max height and compute undershoot
            apex_time, apex_pos = trajectory.apex
            if apex_pos[2] < data.target_height:
                # Never got high enough
                return -10.0, apex_pos[2] - data.target_height
            else:
                # Got high enough but no descending crossing found
                # This shouldn't happen, return large error
                return -5.0, 0.0

        t_impact, impact_pos, impact_vel = crossings[0]

        # Compute errors
        horizontal_error = impact_pos[0] - data.distance_to_target
        vertical_error = 0.0  # By definition, we found crossing at target height

        return horizontal_error, vertical_error


class Calibrator:
    """
    Calibrates physics model to match real shot data.
    """

    def __init__(
        self,
        shot_data: List[ShotDataPoint],
        wheel_radius: float = 0.051,
        ball_radius: float = 0.075,  # 5.9" diameter / 2
        ball_mass: float = 0.235
    ):
        self.shot_data = shot_data
        self.wheel_radius = wheel_radius
        self.ball_radius = ball_radius
        self.ball_mass = ball_mass

        # Split into train/test
        np.random.seed(42)
        indices = np.random.permutation(len(shot_data))
        split = int(0.8 * len(shot_data))
        self.train_indices = indices[:split]
        self.test_indices = indices[split:]

        self.best_params: Optional[CalibrationParams] = None
        self.calibration_history: List[Tuple[float, CalibrationParams]] = []

    def _compute_loss(
        self,
        param_array: np.ndarray,
        data_indices: np.ndarray = None
    ) -> float:
        """
        Compute loss (error) for given parameters.
        """
        params = CalibrationParams.from_array(param_array)
        predictor = ShotPredictor(
            params, self.wheel_radius, self.ball_radius, self.ball_mass
        )

        if data_indices is None:
            data_indices = self.train_indices

        total_loss = 0.0
        valid_shots = 0

        for idx in data_indices:
            data = self.shot_data[idx]

            try:
                h_error, v_error = predictor.predict_shot(data)

                # Compare to actual observed result
                if data.hit_target:
                    # Should have ~0 error
                    target_h_error = 0.0
                    target_v_error = 0.0
                else:
                    target_h_error = data.horizontal_miss
                    target_v_error = data.vertical_miss

                # Loss is squared difference between predicted and observed
                loss = (h_error - target_h_error)**2 + (v_error - target_v_error)**2
                total_loss += loss
                valid_shots += 1

            except Exception as e:
                # Trajectory computation failed - large penalty
                total_loss += 100.0
                valid_shots += 1

        if valid_shots == 0:
            return 1000.0

        return total_loss / valid_shots

    def calibrate(
        self,
        method: str = 'local',
        initial_params: CalibrationParams = None,
        verbose: bool = True
    ) -> CalibrationParams:
        """
        Run calibration to find best physics parameters.

        Args:
            method: 'local' for gradient-based, 'global' for differential evolution
            initial_params: Starting parameters (for local method)
            verbose: Print progress

        Returns:
            Best CalibrationParams found
        """
        if initial_params is None:
            initial_params = CalibrationParams()

        bounds = CalibrationParams.get_bounds()

        if verbose:
            print("Starting calibration...")
            print(f"Training on {len(self.train_indices)} shots")
            print(f"Testing on {len(self.test_indices)} shots")

        if method == 'global':
            result = differential_evolution(
                self._compute_loss,
                bounds,
                maxiter=100,
                tol=1e-4,
                seed=42,
                disp=verbose,
                polish=True
            )
        else:
            result = minimize(
                self._compute_loss,
                initial_params.to_array(),
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': 200, 'disp': verbose}
            )

        self.best_params = CalibrationParams.from_array(result.x)

        # Compute test loss
        train_loss = self._compute_loss(result.x, self.train_indices)
        test_loss = self._compute_loss(result.x, self.test_indices)

        if verbose:
            print("\n" + "="*50)
            print("CALIBRATION COMPLETE")
            print("="*50)
            print(f"Train RMSE: {np.sqrt(train_loss):.4f} m")
            print(f"Test RMSE:  {np.sqrt(test_loss):.4f} m")
            print("\nCalibrated Parameters:")
            print(f"  drag_coefficient:    {self.best_params.drag_coefficient:.4f}")
            print(f"  magnus_coefficient:  {self.best_params.magnus_coefficient:.4f}")
            print(f"  spin_decay_rate:     {self.best_params.spin_decay_rate:.4f}")
            print(f"  spin_transfer_ratio: {self.best_params.spin_transfer_ratio:.4f}")
            print(f"  rpm_to_velocity:     {self.best_params.rpm_to_velocity_ratio:.4f}")
            print(f"  velocity_scale:      {self.best_params.velocity_scale:.4f}")
            print(f"  velocity_offset:     {self.best_params.velocity_offset:.4f} m/s")

        return self.best_params

    def validate(self, params: CalibrationParams = None) -> Dict:
        """
        Validate parameters against test data.
        Returns detailed error statistics.
        """
        if params is None:
            params = self.best_params

        predictor = ShotPredictor(
            params, self.wheel_radius, self.ball_radius, self.ball_mass
        )

        errors = []
        predictions = []

        for idx in self.test_indices:
            data = self.shot_data[idx]
            h_error, v_error = predictor.predict_shot(data)

            actual_h = 0.0 if data.hit_target else data.horizontal_miss
            actual_v = 0.0 if data.hit_target else data.vertical_miss

            errors.append({
                'predicted_h': h_error,
                'actual_h': actual_h,
                'error_h': h_error - actual_h,
                'predicted_v': v_error,
                'actual_v': actual_v,
                'error_v': v_error - actual_v,
                'distance': data.distance_to_target,
                'rpm': data.flywheel_rpm,
                'angle': data.hood_angle_degrees
            })

        h_errors = [e['error_h'] for e in errors]
        v_errors = [e['error_v'] for e in errors]

        return {
            'rmse_horizontal': np.sqrt(np.mean(np.array(h_errors)**2)),
            'rmse_vertical': np.sqrt(np.mean(np.array(v_errors)**2)),
            'mean_h_error': np.mean(h_errors),
            'mean_v_error': np.mean(v_errors),
            'std_h_error': np.std(h_errors),
            'std_v_error': np.std(v_errors),
            'max_h_error': np.max(np.abs(h_errors)),
            'max_v_error': np.max(np.abs(v_errors)),
            'detailed_errors': errors
        }

    def plot_validation(self, params: CalibrationParams = None):
        """
        Plot predicted vs actual errors.
        """
        validation = self.validate(params)
        errors = validation['detailed_errors']

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Predicted vs Actual horizontal
        ax = axes[0, 0]
        pred = [e['predicted_h'] for e in errors]
        actual = [e['actual_h'] for e in errors]
        ax.scatter(actual, pred, alpha=0.7)
        lims = [min(min(actual), min(pred)), max(max(actual), max(pred))]
        ax.plot(lims, lims, 'r--', label='Perfect prediction')
        ax.set_xlabel('Actual Horizontal Miss (m)')
        ax.set_ylabel('Predicted Horizontal Miss (m)')
        ax.set_title('Horizontal: Predicted vs Actual')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Error vs Distance
        ax = axes[0, 1]
        distances = [e['distance'] for e in errors]
        h_err = [e['error_h'] for e in errors]
        ax.scatter(distances, h_err, alpha=0.7)
        ax.axhline(y=0, color='r', linestyle='--')
        ax.set_xlabel('Distance to Target (m)')
        ax.set_ylabel('Horizontal Error (m)')
        ax.set_title('Error vs Distance')
        ax.grid(True, alpha=0.3)

        # Error vs RPM
        ax = axes[1, 0]
        rpms = [e['rpm'] for e in errors]
        ax.scatter(rpms, h_err, alpha=0.7)
        ax.axhline(y=0, color='r', linestyle='--')
        ax.set_xlabel('Flywheel RPM')
        ax.set_ylabel('Horizontal Error (m)')
        ax.set_title('Error vs RPM')
        ax.grid(True, alpha=0.3)

        # Error distribution
        ax = axes[1, 1]
        ax.hist(h_err, bins=20, alpha=0.7, edgecolor='black')
        ax.axvline(x=0, color='r', linestyle='--')
        ax.set_xlabel('Horizontal Error (m)')
        ax.set_ylabel('Count')
        ax.set_title(f'Error Distribution (RMSE: {validation["rmse_horizontal"]:.4f}m)')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# ============================================================================
# Data Collection Helpers
# ============================================================================

def create_sample_calibration_data() -> List[ShotDataPoint]:
    """
    Generate sample calibration data for testing.
    In practice, you'd collect this from real robot testing.
    """
    data = []

    # Simulate shots at various distances and RPMs
    for distance in [3.0, 4.0, 5.0, 6.0, 7.0]:
        for rpm in [3000, 3500, 4000, 4500, 5000]:
            for angle in [35, 45, 55]:
                # Simulate whether it hit (with some realistic noise)
                # This is placeholder - real data comes from testing
                hit = np.random.random() > 0.3

                data.append(ShotDataPoint(
                    distance_to_target=distance,
                    hood_angle_degrees=angle,
                    flywheel_rpm=rpm,
                    shooter_height=0.5,
                    target_height=2.0,
                    hit_target=hit,
                    horizontal_miss=0.0 if hit else np.random.normal(0, 0.3),
                    vertical_miss=0.0
                ))

    return data


def save_calibration_data(data: List[ShotDataPoint], filename: str):
    """Save shot data to JSON file."""
    with open(filename, 'w') as f:
        json.dump([d.to_dict() for d in data], f, indent=2)
    print(f"Saved {len(data)} shots to {filename}")


def load_calibration_data(filename: str) -> List[ShotDataPoint]:
    """Load shot data from JSON file."""
    with open(filename, 'r') as f:
        data = json.load(f)
    return [ShotDataPoint.from_dict(d) for d in data]


def save_calibration_params(params: CalibrationParams, filename: str):
    """Save calibrated parameters to JSON."""
    with open(filename, 'w') as f:
        json.dump(params.to_dict(), f, indent=2)
    print(f"Saved calibration parameters to {filename}")


def load_calibration_params(filename: str) -> CalibrationParams:
    """Load calibrated parameters from JSON."""
    with open(filename, 'r') as f:
        data = json.load(f)
    return CalibrationParams.from_dict(data)


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    print("Calibration Module Demo")
    print("="*50)

    # Generate sample data (replace with real data)
    print("\nGenerating sample calibration data...")
    sample_data = create_sample_calibration_data()
    print(f"Created {len(sample_data)} sample shots")

    # Run calibration
    print("\nRunning calibration...")
    calibrator = Calibrator(sample_data)
    best_params = calibrator.calibrate(method='local', verbose=True)

    # Validate
    print("\nValidation Results:")
    validation = calibrator.validate()
    print(f"  Horizontal RMSE: {validation['rmse_horizontal']:.4f} m")
    print(f"  Mean H Error:    {validation['mean_h_error']:.4f} m")
    print(f"  Std H Error:     {validation['std_h_error']:.4f} m")

    # Save results
    save_calibration_params(best_params, "calibrated_params.json")
