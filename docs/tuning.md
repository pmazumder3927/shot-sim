# Tuning guide

Notes for actually putting this on a robot. The README covers what
the project _is_; this file covers how to _use_ it.

## 1. Robot geometry and game piece

Edit `RobotConfig` (see `src/shot_sim/solver.py`) to match your CAD:

```python
from shot_sim import RobotConfig, TurretPosition, INCHES_TO_METERS

config = RobotConfig(
    left_turret=TurretPosition(
        x=0.0,                     # forward offset from robot center (m)
        y=-10 * INCHES_TO_METERS,  # left/right (negative = right side)
        z=0.5,                     # height above ground (m)
    ),
    right_turret=TurretPosition(x=0, y=10 * INCHES_TO_METERS, z=0.5),
    min_rpm=2000, max_rpm=6000,
    rpm_to_velocity=0.003,         # calibrate this (see step 2)
    min_pitch_deg=25, max_pitch_deg=65,
)
```

Game-piece constants live in `PhysicsSimulator`:

| Field           | Default | What it is                                        |
|-----------------|---------|---------------------------------------------------|
| `ball_mass`     | 0.235   | kg — update when known                            |
| `ball_radius`   | 0.075   | m (5.9" diameter)                                 |
| `drag_coeff`    | 0.47    | sphere Cd                                         |
| `magnus_coeff`  | 0.5     | lift coefficient scaling                          |
| `spin_decay`    | 0.3     | 1/s — how fast spin bleeds off                    |

The 72" target height is hard-coded as the default in
`generate_correction_table` and `ShotVisualizer`.

## 2. Flywheel characterization (robot on blocks)

Find the relationship between flywheel RPM and ball exit velocity.

1. Lift the robot off the ground.
2. Sweep RPM across the operating range; at each setting measure exit
   velocity with a radar gun, high-speed camera, or by measuring landing
   distance at a known angle.
3. If linear (the usual case), set `rpm_to_velocity = velocity / rpm`
   in your `RobotConfig`. A typical FRC flywheel lands somewhere around
   `0.003 m/s per RPM`.

A non-linear fit can be plugged into `RobotConfig.rpm_to_velocity` if
needed, but the rest of the pipeline assumes the relationship is
roughly proportional.

## 3. Calibrate against real shots

The recommended workflow uses a tape mark on the floor: shoot, measure
where the ball first hits the ground, and feed the (signed) miss back
to the optimizer.

```bash
# Generate a robot_config.json from the example template.
python scripts/calibrate.py --init-robot-config

# Walk the guided sweep and record shots.
python scripts/calibrate.py --record-data shot_data.json

# Fit drag, Magnus, spin transfer, and velocity model.
python scripts/calibrate.py --calibrate shot_data.json
```

The fit writes `calibrated_params.json`. Subsequent `--record-data`
runs use that file to suggest better starting RPMs.

### Reading the fit

| Symptom                | Likely cause                | Fix                                           |
|------------------------|-----------------------------|-----------------------------------------------|
| Consistently short     | Drag higher than modeled    | Increase `velocity_scale` in corrections      |
| Consistently long      | Drag lower than modeled     | Decrease `velocity_scale`                     |
| Consistently high      | Magnus lift over-modeled    | Increase negative `pitch_offset`              |
| Consistently low       | Magnus lift under-modeled   | Decrease negative `pitch_offset`              |
| Variable               | Mechanical inconsistency    | Check flywheel stability, hood mechanism      |

If the simulation just won't match reality at a given distance, hand-
edit the entry in `corrections.json` — the table is meant to be
overridable.

## 4. Moving shots

After static shots hit:

1. Drive at a constant velocity toward and away from the target.
2. Fire while moving; record hit/miss and direction.

| Direction    | Speed     | Distance | Hit? |
|--------------|-----------|----------|------|
| Toward       | 1.0 m/s   | 5 m      |      |
| Toward       | 2.0 m/s   | 5 m      |      |
| Away         | 1.0 m/s   | 5 m      |      |
| Strafe left  | 1.0 m/s   | 5 m      |      |
| Strafe right | 1.0 m/s   | 5 m      |      |
| Diagonal     | (1.5,1.0) | 5 m      |      |

| Symptom                       | Cause              | Fix                              |
|-------------------------------|--------------------|----------------------------------|
| Miss in direction of travel   | Under-compensating | Increase `flight_time` estimate  |
| Miss opposite to travel       | Over-compensating  | Decrease `flight_time` estimate  |
| Strafe always misses same way | Yaw frame wrong    | Check coordinate-frame signs     |

## 5. Dual-turret separation

Visualize with `python scripts/visualize.py`. In the top view the two
trajectories should diverge, never cross. If they cross at typical
distances, raise the minimum yaw spread in
`ShotSolver.MIN_DUAL_YAW_SPREAD_DEG` from the default 2° until they
don't.

## 6. Competition checklist

- [ ] Correction table generated with tuned physics
- [ ] `rpm_to_velocity` calibrated
- [ ] Static shots hitting at 2 m, 4 m, 6 m, 8 m
- [ ] Moving shots hitting at 1.5 m/s forward
- [ ] Moving shots hitting at 1.0 m/s strafe
- [ ] Both turrets fire without collision in the visualizer
- [ ] Hood mechanism consistent (no slop)
- [ ] Flywheel spin-up time acceptable

## 7. Deploying to the robot

```bash
python scripts/visualize.py
cp corrections.json /path/to/robot/src/main/deploy/
```

The following pieces need a Java port (all ~50 lines or less):

* `AnalyticalSolver.solve` — the closed-form projectile solve.
* `AnalyticalSolver.compute_yaw` — yaw with shoot-on-the-move lead.
* `CorrectionTable.get_corrections` — linear interpolation.
* `ShotSolver.solve_dual` — coordinate transform + dual-turret spread.

The reference Python implementation is the spec. Mirror the data
classes (`TurretPosition`, `RobotConfig`, `ShotParams`,
`CorrectionEntry`) one-to-one and the rest is straightforward.

## Math reference

### Projectile motion (no drag)

```
x(t) = x0 + v cos(theta) t
z(t) = z0 + v sin(theta) t - (1/2) g t^2

Solve for v given distance d and height h:
    v^2 = g d^2 / (2 cos^2(theta) (d tan(theta) - h))
```

### Drag

```
F_drag = (1/2) rho Cd A v^2
    rho = 1.225 kg/m^3, Cd = 0.47 (sphere), A = pi r^2
```

### Magnus (backspin lift)

```
F_magnus = (1/2) rho CL A v^2
    CL ~ Cm * (omega r / v)
```

### Shoot-on-the-move

```
aim_point = target - robot_velocity * flight_time
```

## Troubleshooting

- "Shots are inconsistent" — flywheel speed should hold within
  ±50 RPM; check hood slop and ball feeding.
- "Sim doesn't match reality" — verify `rpm_to_velocity` and target
  height first; then sweep `drag_coeff` ∈ [0.4, 0.5] and `magnus_coeff`
  ∈ [0.3, 0.8].
- "Moving shots always miss" — verify odometry velocity is accurate
  and the coordinate-frame sign matches `ShotSolver.compute_yaw`.
- "Turret can't reach angle" — check yaw limits and consider
  surfacing an "impossible shot" indication in the robot code.
