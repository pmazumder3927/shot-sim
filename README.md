# Dual Turret Shot Optimizer

A physics-based trajectory solver for FRC robots with two shooters. Optimizes shots so both turrets hit the target on the descending arc without trajectories crossing.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        PYTHON (Development)                      │
├─────────────────────────────────────────────────────────────────┤
│  PhysicsSimulator    →  Full drag + Magnus simulation           │
│         ↓                                                        │
│  generate_correction_table()  →  Compare analytical vs sim      │
│         ↓                                                        │
│  corrections.json    →  Small lookup table (~31 entries)        │
│         ↓                                                        │
│  Visualizer          →  Validate corrections work               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                        JAVA (Robot)                              │
├─────────────────────────────────────────────────────────────────┤
│  AnalyticalSolver    →  Closed-form projectile motion           │
│         +                                                        │
│  CorrectionTable     →  Interpolated from corrections.json      │
│         =                                                        │
│  ShotSolver          →  Real-time shot parameters               │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Interactive visualizer - drive around with WASD!
python interactive_viz.py

# Static visualizations
python visualizer.py

# This creates:
#   - corrections.json (load this on robot)
#   - shot_comparison_5m.png
#   - distance_sweep.png
#   - velocity_compensation.png
```

## Interactive Visualizer

The interactive visualizer lets you drive a robot around the field and see trajectories update in real-time.

```bash
python interactive_viz.py
```

**Controls:**
| Key | Action |
|-----|--------|
| W/S | Move forward/backward |
| A/D | Strafe left/right |
| Q/E | Rotate heading |
| I/K | Increase/decrease forward velocity |
| J/L | Increase/decrease strafe velocity |
| 0 | Zero velocity |
| -/= | Move target closer/farther |
| R | Reset position |
| T | Toggle trajectory trails |
| Space | Pause |
| Escape | Quit |

The visualizer shows:
- **Top-down view**: Robot (cyan), left turret trajectory (red), right turret trajectory (cyan), target (gold star)
- **Side view**: Height vs distance with target line
- **Info panel**: Shot parameters for both turrets

---

# Complete Tuning Guide

## Phase 1: Initial Setup (Before Robot Exists)

### 1.1 Configure Robot Geometry

Edit `shot_solver.py` to match your CAD:

```python
# In create_default_robot() or your config
RobotConfig(
    left_turret=TurretPosition(
        x=0,                           # Forward offset from robot center (m)
        y=-10 * INCHES_TO_METERS,      # Left/right offset (negative = right side)
        z=0.5                          # Height above ground (m)
    ),
    right_turret=TurretPosition(
        x=0,
        y=10 * INCHES_TO_METERS,       # 20" total separation
        z=0.5
    ),
    min_rpm=2000,
    max_rpm=6000,
    rpm_to_velocity=0.003,             # Will calibrate this later
    min_pitch_deg=25,
    max_pitch_deg=65
)
```

### 1.2 Set Game Parameters

In `shot_solver.py` and `visualizer.py`:

```python
INCHES_TO_METERS = 0.0254

# 2026 Game piece: 5.9" diameter ball
ball_radius = 0.075  # meters (already set)
ball_mass = 0.235    # kg - UPDATE when known

# Target: 72" high
target_height = 72 * INCHES_TO_METERS  # 1.83m
```

### 1.3 Set Physics Estimates

In `PhysicsSimulator.__init__()`:

```python
# Start with these defaults, tune later
drag_coeff = 0.47      # Sphere is ~0.47, foam ball might be 0.4-0.5
magnus_coeff = 0.5     # How much lift from backspin (0.3-0.8 typical)
spin_decay = 0.3       # How fast spin decays in flight
```

### 1.4 Generate Initial Correction Table

```bash
python shot_solver.py
```

This creates `corrections.json` with 31 entries (1.5m to 9m in 0.25m steps).

---

## Phase 2: Flywheel Characterization (Robot On Blocks)

**Goal:** Find the relationship between flywheel RPM and ball exit velocity.

### 2.1 Setup

1. Put robot on blocks (wheels off ground)
2. Set up a radar gun or high-speed camera
3. Or: measure where balls land at known angles

### 2.2 Data Collection

Run flywheel at various RPMs, measure exit velocity:

| RPM  | Exit Velocity (m/s) |
|------|---------------------|
| 2000 | ?                   |
| 2500 | ?                   |
| 3000 | ?                   |
| 3500 | ?                   |
| 4000 | ?                   |
| 4500 | ?                   |
| 5000 | ?                   |
| 5500 | ?                   |
| 6000 | ?                   |

### 2.3 Calculate rpm_to_velocity

```python
# If relationship is linear: velocity = rpm * factor
# Example: if 4000 RPM → 12 m/s
rpm_to_velocity = 12 / 4000  # = 0.003

# If non-linear, you'll need a polynomial fit or lookup table
# But linear is usually close enough for FRC shooters
```

### 2.4 Update Config

```python
RobotConfig(
    ...
    rpm_to_velocity=0.003,  # Your measured value
)
```

---

## Phase 3: Static Shot Tuning (Robot on Field)

**Goal:** Tune the correction table to match real trajectories.

### 3.1 Setup

1. Robot at known distances from target (use tape measure)
2. Limelight/PhotonVision providing distance (verify accuracy!)
3. Note: field carpet affects bounce, not trajectory

### 3.2 Data Collection Protocol

For each distance (2m, 3m, 4m, 5m, 6m, 7m, 8m):

1. **Position robot** at exact distance, facing target straight on
2. **Record theoretical shot** from your solver:
   ```python
   solver = ShotSolver(config, corrections)
   shot, _ = solver.solve_dual(robot_pos, heading, target_pos)
   print(f"Pitch: {shot.pitch_deg}, Velocity: {shot.velocity_mps}, RPM: {shot.rpm}")
   ```
3. **Fire 5 shots** with those parameters
4. **Record results:**
   - How many hit?
   - If missed: high/low? Left/right? Long/short?
   - Estimate miss distance in each direction

### 3.2.1 Easier Calibration: Use a Ground Mark (Recommended)

Instead of using binary "went in / didn't go in" data (which doesn't tell you *how close* you were), you can calibrate using a tape mark on the ground:

1. Put a tape mark on the floor at a known distance from the shooter (e.g. 5.0m)
2. Shoot with a fixed hood angle + RPM
3. Measure where the ball **first hits the ground** relative to the mark (long/short)

This gives continuous error values and is much faster to record.

Record data interactively:

```bash
python main.py --init-robot-config   # optional (creates robot_config.json)
python main.py --record-data shot_data.json
```

Choose **guided sweep** (default) to be walked through a full distance/angle sweep based on `robot_config.json`.

For each shot enter the miss like `-6in` (short) or `+0.25m` (long).
Optionally enable RPM auto-adjust so the tool suggests the next RPM to converge on the mark faster.

Then fit parameters:

```bash
python main.py --calibrate shot_data.json
```

This writes `calibrated_params.json`, which `main.py` will use later to give better starting RPM suggestions during recording.

### 3.3 Data Recording Template

Create `tuning_data.csv`:

```csv
distance_m,pitch_deg,rpm,shots_fired,hits,miss_high,miss_low,miss_long,miss_short,notes
2.0,52.3,3200,5,5,0,0,0,0,Perfect
3.0,49.1,3600,5,3,0,2,0,0,Two went under
4.0,46.8,4000,5,4,1,0,0,0,One barely high
5.0,44.2,4400,5,2,0,0,2,1,Undershooting
...
```

### 3.4 Interpreting Results

| Symptom | Cause | Fix |
|---------|-------|-----|
| Consistently **short** | Drag higher than modeled | Increase `velocity_scale` in corrections |
| Consistently **long** | Drag lower than modeled | Decrease `velocity_scale` |
| Consistently **high** | Magnus lift higher than modeled | Increase negative `pitch_offset` |
| Consistently **low** | Magnus lift lower than modeled | Decrease negative `pitch_offset` |
| **Variable** results | Mechanical inconsistency | Check flywheel speed stability, hood mechanism |

### 3.5 Manual Correction Override

If simulation doesn't match reality, override corrections:

```python
# In shot_solver.py, after generate_correction_table()
# Add manual overrides based on real data:

def apply_real_world_corrections(table: CorrectionTable) -> CorrectionTable:
    """Apply corrections from real robot testing."""

    # Example: At 5m, simulation says we overshoot, but we actually undershoot
    # Find the 5m entry and adjust
    for entry in table.entries:
        if abs(entry.distance_m - 5.0) < 0.1:
            # Increase velocity by 5% at this distance
            entry.velocity_scale *= 1.05
            # Need 1 degree more pitch
            entry.pitch_offset_deg += 1.0

    return table
```

### 3.6 Iterate

1. Update corrections based on data
2. Regenerate: `python shot_solver.py`
3. Re-test on field
4. Repeat until <15cm miss at all distances

---

## Phase 4: Dynamic Shot Tuning (Moving Robot)

**Goal:** Verify velocity compensation works.

### 4.1 Test Protocol

1. **Drive at constant velocity** toward/away from target
2. Fire while moving
3. Record hit/miss and direction

Test matrix:

| Direction | Speed | Distance | Result |
|-----------|-------|----------|--------|
| Toward | 1.0 m/s | 5m | ? |
| Toward | 2.0 m/s | 5m | ? |
| Away | 1.0 m/s | 5m | ? |
| Away | 2.0 m/s | 5m | ? |
| Strafe left | 1.0 m/s | 5m | ? |
| Strafe right | 1.0 m/s | 5m | ? |
| Diagonal | 1.5, 1.0 m/s | 5m | ? |

### 4.2 Compensation Issues

| Symptom | Cause | Fix |
|---------|-------|-----|
| Miss in direction of travel | Under-compensating | Increase `flight_time` estimate |
| Miss opposite to travel | Over-compensating | Decrease `flight_time` estimate |
| Strafe always misses same way | Yaw compensation wrong | Check coordinate frame signs |

### 4.3 Debug Velocity Compensation

```python
# In solve_single(), add debug output:
print(f"Robot vel: ({robot_vel[0]:.2f}, {robot_vel[1]:.2f})")
print(f"Flight time: {flight_time:.3f}s")
print(f"Aim adjustment: ({robot_vel[0]*flight_time:.3f}, {robot_vel[1]*flight_time:.3f})m")
print(f"Final yaw: {yaw:.1f}° (vs direct: {direct_yaw:.1f}°)")
```

---

## Phase 5: Dual Turret Validation

**Goal:** Ensure both turrets work together without collision.

### 5.1 Visual Check

```bash
python visualizer.py
```

Look at top-down view - trajectories should diverge slightly, not cross.

### 5.2 On-Robot Test

1. Fire both turrets simultaneously
2. Watch for:
   - Balls colliding in air
   - Both hitting target (or both missing same way)
   - One hitting, one missing

### 5.3 Separation Tuning

If trajectories cross:

```python
# In ShotSolver.solve_dual(), increase minimum yaw spread:
if abs(yaw_spread) < 3.0:  # Increase from 2.0 to 3.0
    offset = (3.0 - abs(yaw_spread)) / 2
    ...
```

---

## Phase 6: Competition Prep

### 6.1 Final Checklist

- [ ] Correction table generated with tuned physics
- [ ] `rpm_to_velocity` calibrated to your flywheel
- [ ] Static shots hitting at 2m, 4m, 6m, 8m
- [ ] Moving shots hitting at 1.5 m/s forward
- [ ] Moving shots hitting at 1.0 m/s strafe
- [ ] Dual turrets not colliding
- [ ] Hood mechanism consistent (no slop)
- [ ] Flywheel spin-up time acceptable

### 6.2 Export for Robot

```bash
python shot_solver.py
# Creates corrections.json

# Copy to robot project:
cp corrections.json /path/to/robot/src/main/deploy/
```

### 6.3 Java Implementation

The following need to be ported to Java:

1. **AnalyticalSolver.solve()** - ~40 lines of trig
2. **AnalyticalSolver.compute_yaw()** - ~10 lines
3. **CorrectionTable.get_corrections()** - linear interpolation
4. **ShotSolver.solve_dual()** - coordinate transforms

See `shot_solver.py` for reference implementation.

---

## Troubleshooting

### "Shots are inconsistent"

1. Check flywheel speed (should be ±50 RPM of target)
2. Check hood angle (mechanical slop?)
3. Check ball feeding (consistent entry into shooter?)
4. Check vision distance accuracy

### "Simulation doesn't match reality"

1. Verify `rpm_to_velocity` calibration
2. Verify target height is correct
3. Try adjusting `drag_coeff` (0.4-0.5 range)
4. Try adjusting `magnus_coeff` (0.3-0.8 range)

### "Moving shots always miss"

1. Verify velocity from odometry is accurate
2. Check coordinate frame (is +Y left or right?)
3. Try simpler compensation first (just forward velocity)

### "Turret can't reach angle"

1. Check yaw limits in config
2. Robot may need to rotate to bring target into range
3. Consider "impossible shot" detection in robot code

---

## File Reference

| File | Purpose |
|------|---------|
| `shot_solver.py` | Core math - port to Java |
| `interactive_viz.py` | Interactive WASD visualizer |
| `visualizer.py` | Static validation plots |
| `corrections.json` | Deploy to robot |
| `tuning_data.csv` | Your test results |
| `physics.py` | Basic trajectory (reference) |
| `physics_advanced.py` | Full physics with Magnus |

---

## Theory Reference

### Projectile Motion (No Drag)

```
x(t) = x₀ + v·cos(θ)·t
z(t) = z₀ + v·sin(θ)·t - ½gt²

Solve for v given distance d and height h:
v² = g·d² / (2·cos²(θ)·(d·tan(θ) - h))
```

### Drag Force

```
F_drag = ½ρCdAv²

Where:
  ρ = 1.225 kg/m³ (air density)
  Cd = 0.47 (sphere)
  A = πr² (cross-sectional area)
  v = velocity
```

### Magnus Force (Backspin Lift)

```
F_magnus = ½ρClAv²

Where:
  Cl = lift coefficient ≈ Cm · (ωr/v)
  ω = angular velocity (rad/s)
  r = ball radius
```

### Velocity Compensation

```
aim_point = target - robot_velocity × flight_time
```

---

## Contact

For issues with this codebase, check:
1. Units (meters vs inches, radians vs degrees)
2. Coordinate frames (field vs robot)
3. Sign conventions (+Y = left or right?)
