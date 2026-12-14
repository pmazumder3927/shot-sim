# shot-sim

![Interactive visualizer](docs/img/interactive_visualizer.png)

a shot solver for frc robots with two flywheel turrets: simple trig on the robot, the real physics done ahead of time on a laptop.

- **closed-form solver, small enough to port to the robot**, nudged by a 31-entry lookup table instead of an on-board physics sim
- **the table comes from a full drag + Magnus simulation** run offline and saved to `corrections.json`, or rendered as a Java array with `to_java()` for the robot code
- **drive it around**: a WASD visualizer shows both turrets tracking the target while you move, and a calibration CLI fits the physics to shots you have actually measured

## Quick start

```bash
pip install -e .
python scripts/visualize.py     # generate corrections.json + static plots
python scripts/interactive.py   # drive a robot around with WASD
```

The first script writes `corrections.json` (the deploy artifact) and
three diagnostic PNGs (see [below](#what-you-get)). Putting it on a real
robot: [`docs/tuning.md`](docs/tuning.md).

## Why this exists

Real shots aren't parabolas. Drag costs a few percent of range, Magnus
lift from backspin pushes the apex up, and at 8 m those errors are
the difference between a swish and a brick. You _can_ run a full
ODE-integrated physics model on the robot, but it costs latency and
makes the controller harder to reason about.

This project does both, and uses one to fix the other:

1. **Solve closed-form on the robot** (~50 lines of trig, no drag).
2. **Compare against a full Magnus + drag simulation** offline.
3. **Spit out a 31-entry correction table** keyed on distance.
4. **Linearly interpolate the table** to nudge the analytical answer
   at runtime.

The robot keeps the simple, debuggable closed-form solver. The
corrections live in a `corrections.json` blob it just reads at startup.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         PYTHON (offline)                         │
├─────────────────────────────────────────────────────────────────┤
│  PhysicsSimulator    →  Full drag + Magnus simulation           │
│         ↓                                                        │
│  generate_correction_table()  →  Compare analytical vs sim      │
│         ↓                                                        │
│  corrections.json    →  31-entry lookup table                   │
│         ↓                                                        │
│  Visualizer          →  Validate corrections work               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                          JAVA (on robot)                         │
├─────────────────────────────────────────────────────────────────┤
│  AnalyticalSolver    →  Closed-form projectile motion           │
│         +                                                        │
│  CorrectionTable     →  Linear interpolation of the JSON        │
│         =                                                        │
│  ShotSolver          →  Real-time shot parameters               │
└─────────────────────────────────────────────────────────────────┘
```

## What you get

### Closed-form vs simulated, single shot

The dashed line is the analytical (no-drag) trajectory the robot
would actually fire if it didn't use corrections; the solid line is
the simulated reality. Left and right turret shown together, with
miss distance at the target plane.

![Shot comparison at 5 m](docs/img/shot_comparison_5m.png)

### Distance sweep

Same comparison across the operating range. The bars on the right
are how far past the target each shot would land if you trusted the
analytical solver alone — that's the gap the correction table closes.

![Distance sweep](docs/img/distance_sweep.png)

### Shoot-on-the-move

Four robot velocities at the same target. Each colored dot is the
predicted landing point. With velocity compensation enabled, the
lead is baked into the yaw the turret aims at, so the ball still
lands on target even at 1.5 m/s forward + 1.0 m/s strafe.

![Velocity compensation](docs/img/velocity_compensation.png)

## How it works

**Analytical solver** (`shot_sim.solver.AnalyticalSolver`). Given a
horizontal distance and a height difference, find a pitch and exit
velocity that hit the target. The trajectory equation
`h = d tan θ - g d² / (2 v² cos² θ)` gives `v` once you pick `θ`;
we pick `θ` to put the apex a configurable margin above the target,
and run three Newton-style iterations to converge. Total cost: a
few dozen FLOPs. The same code, with the same control flow, lives in
Java on the robot.

**Physics simulator** (`shot_sim.physics.PhysicsSimulator`). Fixed-step
Euler integrator with gravity, quadratic drag, Magnus lift, and
spin decay. The Magnus force scales with the spin parameter
`S = ω r / v` and saturates at `C_L = 0.5`, matching the standard
sphere-spin empirical fits. There's a separate, more careful
`physics_advanced` variant (RK45 + Reynolds-dependent Cd) used by the
calibration fitter.

**Correction table** (`generate_correction_table`). For each
distance in the sweep, ask the analytical solver for a shot, simulate
it, and compare where it actually lands. The ratio
`requested_distance / simulated_distance` becomes the velocity scale.
Pitch gets a small offset that empirically tracks Magnus lift. The
result is a 31-entry table from 1.5 m to 9 m in 0.25 m steps,
which the robot interpolates linearly at lookup time.

**Calibration** (`shot_sim.calibration`). Drag and Magnus
coefficients aren't really known until you've shot some balls. The
calibration CLI walks you through a guided distance/angle sweep,
records where each ball actually landed, and runs differential
evolution to fit drag, Magnus, spin transfer, and a velocity scale
that minimize prediction error on the recorded shots. See
[`docs/tuning.md`](docs/tuning.md).

## Repo layout

```
shot-sim/
├── src/shot_sim/
│   ├── solver.py            # AnalyticalSolver, CorrectionTable, ShotSolver
│   ├── physics.py           # PhysicsSimulator (Euler, drag+Magnus)
│   ├── physics_advanced.py  # RK45 + Reynolds-dependent Cd
│   ├── visualizer.py        # static matplotlib plots
│   ├── interactive.py       # WASD live visualizer
│   ├── calibration.py       # fit physics to recorded shots
│   ├── robot_config.py      # robot-specific limits and sweep ranges
│   └── cli.py               # `--record-data` / `--calibrate`
├── scripts/                 # entry points: visualize, interactive, calibrate
├── docs/
│   ├── tuning.md            # tuning guide and field deployment notes
│   └── img/                 # screenshots used in this README
├── corrections.json         # deploy artifact, regenerated by visualize.py
├── robot_config.example.json
└── pyproject.toml
```

## Controls (interactive visualizer)

| Key      | Action                                |
|----------|---------------------------------------|
| `W`/`S`  | Move forward / backward               |
| `A`/`D`  | Strafe left / right                   |
| `Q`/`E`  | Rotate heading                        |
| `I`/`K`  | Increase / decrease forward velocity  |
| `J`/`L`  | Increase / decrease strafe velocity   |
| `0`      | Zero velocity                         |
| `-`/`=`  | Move target closer / farther          |
| `R`      | Reset position                        |
| `T`      | Toggle landing-point trails           |
| `Space`  | Pause                                 |
| `Esc`    | Quit                                  |

## License

MIT — see [LICENSE](LICENSE).
