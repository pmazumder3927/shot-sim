# shot-sim

![Interactive visualizer](docs/img/interactive_visualizer.png)

shot solver for an frc robot with two flywheel turrets.

the idea is to keep the thing that runs on the robot dumb. it solves the shot closed-form (projectile motion, no drag), then looks up a correction by distance. the corrections come from running a drag + Magnus simulation offline and comparing where the shots actually land. the result is `corrections.json`, a 31-entry table from 1.5 m to 9 m in 0.25 m steps that the robot interpolates linearly. `CorrectionTable.to_java()` returns it as a Java `double[][]` literal.

```bash
pip install -e .
python scripts/visualize.py     # writes corrections.json and the plots below
python scripts/interactive.py   # drive a robot around with WASD
```

[`docs/tuning.md`](docs/tuning.md) has the robot side: config, flywheel characterization, calibrating against real shots, and which functions need a Java port.

## plots

dashed is the no-drag trajectory, solid is the simulated one, both turrets at 5 m:

![Shot comparison at 5 m](docs/img/shot_comparison_5m.png)

the same across the whole range. the bars are how far off each shot lands if you trust the closed-form solve alone, which is what the table corrects:

![Distance sweep](docs/img/distance_sweep.png)

shooting while moving at four robot velocities, up to 1.5 m/s forward + 1.0 m/s strafe. the lead goes into the turret yaw:

![Velocity compensation](docs/img/velocity_compensation.png)

## how it works

`AnalyticalSolver` (`solver.py`) picks a pitch that puts the apex a margin above the target, gets the velocity from `h = d tan θ - g d² / (2 v² cos² θ)`, and iterates three times. `PhysicsSimulator` (`physics.py`) is a fixed-step Euler integrator with quadratic drag, Magnus lift (saturating at C_L = 0.5) and spin decay. `physics_advanced.py` is an RK45 version with Reynolds-dependent Cd, used for calibration.

drag and Magnus coefficients are guesses until you've shot real balls. `scripts/calibrate.py` walks you through a sweep, records where each ball landed, and fits drag, Magnus, spin transfer and a velocity scale with differential evolution:

```bash
python scripts/calibrate.py --init-robot-config
python scripts/calibrate.py --record-data shot_data.json
python scripts/calibrate.py --calibrate shot_data.json
```

## interactive controls

| key | |
|---|---|
| `W` `A` `S` `D` | move / strafe |
| `Q` `E` | rotate |
| `I` `K` / `J` `L` | forward / strafe velocity up and down |
| `0` | zero velocity |
| `-` `=` | target closer / farther |
| `R` | reset |
| `T` | landing-point trails |
| `Space` | pause |
| `Esc` | quit |

MIT, see [LICENSE](LICENSE).
