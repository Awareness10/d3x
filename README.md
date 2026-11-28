# D3X

Data-oriented orbital mechanics simulation framework: a C++ core (SoA layout, vectorised
gravity) with zero-copy numpy views, Python scripting, and a real-time 3D viewer.

- **Accurate**: adaptive Dormand-Prince 5(4) with an error norm that does not depend on your
  choice of origin or frame; RK4; symplectic leapfrog; consistent Plummer softening.
- **Fast**: ~1.4 G body pairs/s per core for gravity; whole integrations run in C++
  (`integrate`, `steps=`) without per-step Python overhead.
- **Friendly**: helpers for circular orbits and the barycentric frame, clear errors for bad
  input, and a viewer with live speed control.

## Dependencies

<!-- DEPENDENCIES -->
* `numpy>=2.0`
* `moderngl>=5.12.0`
* `glfw>=2.10.0`
* `PyGLM>=2.7`
<!-- /DEPENDENCIES -->

## Installation

<!-- INSTALL -->
```bash
# Install with uv (recommended): builds the C++ core and installs dev tools
uv sync --extra dev

# Alternative (pip)
pip install -e ".[dev]"

# Run the visualization examples
uv run python examples/solar_system.py
uv run python examples/earth_moon.py --integrator leapfrog
```
<!-- /INSTALL -->

## Quick Start

```python
import d3x
from d3x.orbits import add_circular_orbit

world = d3x.World()
sun = world.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=d3x.constants.M_SUN)
earth = add_circular_orbit(world, sun, radius=d3x.constants.AU, mass=d3x.constants.M_EARTH)
add_circular_orbit(world, earth, radius=384_400e3, mass=d3x.constants.M_MOON)
world.move_to_center_of_mass()  # barycentre at rest at the origin: no drift

e0 = world.total_energy()
stats = d3x.integrate(world, d3x.constants.YEAR, tol=1e-10)
print(stats)  # IntegrationStats(accepted=..., rejected=..., gravity_evaluations=..., dt_next=...)
print(f"relative energy error after a year: {abs(world.total_energy() / e0 - 1):.1e}")
```

Watch it live:

```python
from d3x.viz import Viewer

with Viewer(world, title="Sun, Earth, Moon", show_fps=True) as viewer:
    viewer.print_controls()
    dt = None
    while viewer.running:
        if not viewer.paused:
            # [ and ] in the window halve/double viewer.time_scale
            dt = d3x.integrate(world, d3x.constants.DAY / 4 * viewer.time_scale, dt=dt).dt_next
        viewer.update()
```

## Choosing an integrator

<!-- INTEGRATORS -->
| Integrator | Type | Gravity evals / step | Best for |
|------------|------|----------------------|----------|
| `integrate(world, duration, tol)` | Adaptive DOPRI 5(4), FSAL | 6 | Default choice: accuracy to `tol`, close encounters |
| `step_dopri54(world, dt, tol)` | One adaptive step attempt | 7 | Custom stepping loops |
| `step_rk4(world, dt, steps)` | Fixed-step 4th order | 4 | Smooth orbits, fixed output cadence |
| `step_leapfrog(world, dt, steps)` | Symplectic, 2nd order | 1 | Long runs where bounded energy error matters |
<!-- /INTEGRATORS -->

- `integrate` is the default: say how long and how accurate (`tol`, a relative error per
  step), and it picks the steps. Pass the returned `dt_next` back in when calling it
  repeatedly (e.g. once per frame) so it does not have to rediscover the step size.
- `tol` is relative to each body's distance from, and speed relative to, the centre of mass.
  Moons in a planetary system are measured against their distance from the system barycentre,
  so tighten `tol` (e.g. `1e-11`) when moon orbits matter.
- `step_rk4` / `step_leapfrog` take `steps=` to run many fixed steps in one C++ call.
- Close encounters: set `world.softening` (a length in metres). Forces *and*
  `potential_energy()` use it, so energy stays conserved. Two bodies at the same point with no
  softening make `integrate` raise instead of producing NaNs.

## Performance

`make bench` (`scripts/bench.py`) measures speed, and accuracy against the exact solution of a
circular orbit. On an AMD Ryzen 7 7700X (`-march=native`, one core):

| | |
|---|---|
| Gravity, 1000 bodies | 0.35 ms per evaluation (1.4 G pairs/s; 2.2x faster than v0.1) |
| Sun-Earth, 1 year, `integrate(tol=1e-9)` | 108 steps, 649 gravity evaluations, error 4e-9, 0.04 ms |
| Sun-Earth, 1 year, `step_rk4`, dt = 6 h | error 5e-11 |
| RK4 step, 2 bodies, `steps=1000` | 0.16 us per step |

Builds use `-march=native` by default. For a wheel that runs on other machines:
`D3X_PORTABLE=1 uv build` (CI does this).

<!-- API -->
## API Reference

### Quick Start
```python
from d3x import (
    IntegrationStats,
    StepResult,
    Vec3,
    Vec3Like,
    World,
    compute_gravity,
    constants,
    integrate,
    step_dopri54,
    step_leapfrog,
    step_rk4,
)
```

## Class `IntegrationStats`
| Member | Type | Description |
|:-------|:-----|:------------|
| `accepted` | Property | Accepted steps |
| `dt_next` | Property | Step size to pass as dt to the next integrate() call [s] |
| `gravity_evaluations` | Property | O(n²) gravity evaluations performed |
| `rejected` | Property | Rejected (retried) steps |

## Class `StepResult`
| Member | Type | Description |
|:-------|:-----|:------------|
| `accepted` | Property | Whether the step was accepted |
| `dt_next` | Property | Suggested next step [s] |
| `dt_used` | Property | Step taken [s]; 0 when the step was rejected |
| `error_estimate` | Property | Scaled error estimate; the step is accepted when it is <= tol |

## Class `Vec3`
| Member | Type | Description |
|:-------|:-----|:------------|
| `magnitude()` | Method | - |
| `x` | Property | - |
| `y` | Property | - |
| `z` | Property | - |

## Class `World`
| Member | Type | Description |
|:-------|:-----|:------------|
| `add_body(pos, vel, mass)` | Method | Add a body with position [m], velocity [m/s], and mass [kg]. Returns body index. Raises ValueError for a negative mass or non-finite values. |
| `angular_momentum()` | Method | Total angular momentum vector about the origin [kg·m²/s] |
| `center_of_mass()` | Method | Centre of mass [m] |
| `center_of_mass_velocity()` | Method | Velocity of the centre of mass [m/s] |
| `clear()` | Method | Remove all bodies and reset time |
| `kinetic_energy()` | Method | Total kinetic energy [J] |
| `momentum()` | Method | Total linear momentum vector [kg·m/s] |
| `move_to_center_of_mass()` | Method | Shift positions and velocities so the centre of mass is at the origin and at rest |
| `potential_energy()` | Method | Total gravitational potential energy [J] (softened like the forces) |
| `reserve(n)` | Method | Pre-allocate memory for n bodies |
| `total_energy()` | Method | Total mechanical energy [J] |
| `total_mass()` | Method | Total mass [kg] |
| `accelerations_valid` | Property | Whether ax/ay/az hold the gravity of the current positions |
| `ax` | Property | Acceleration x-components [m/s²] (read-only numpy view; see accelerations_valid) |
| `ay` | Property | Acceleration y-components [m/s²] (read-only numpy view; see accelerations_valid) |
| `az` | Property | Acceleration z-components [m/s²] (read-only numpy view; see accelerations_valid) |
| `count` | Property | Number of bodies in the simulation |
| `mass` | Property | Masses [kg] (numpy view) |
| `px` | Property | Position x-components [m] (numpy view) |
| `py_` | Property | Position y-components [m] (numpy view, named py_ to avoid collision) |
| `pz` | Property | Position z-components [m] (numpy view) |
| `softening` | Property | Plummer softening length [m] used by all integrators and potential_energy() (0 = exact Newtonian gravity) |
| `time` | Property | Current simulation time [s] |
| `vx` | Property | Velocity x-components [m/s] (numpy view) |
| `vy` | Property | Velocity y-components [m/s] (numpy view) |
| `vz` | Property | Velocity z-components [m/s] (numpy view) |

### `fn compute_gravity(world)`
Compute gravitational accelerations for all bodies (using world.softening)

### `fn compute_gravity(world, softening)`
Compute gravitational accelerations with an explicit softening length [m]

### `fn integrate(world, duration, tol, dt)`
Advance by `duration` seconds with adaptive Dormand-Prince 5(4), landing exactly on world.time + duration. dt is the first step to try (default: chosen from the dynamics); pass the returned dt_next to continue efficiently.

### `fn step_dopri54(world, dt, tol)`
Attempt one adaptive Dormand-Prince 5(4) step; a rejected step returns dt_used=0. For whole integrations prefer integrate(), which is faster.

### `fn step_leapfrog(world, dt, steps)`
Advance by `steps` fixed steps of dt with symplectic kick-drift-kick leapfrog (computes accelerations first when world.accelerations_valid is False)

### `fn step_rk4(world, dt, steps)`
Advance by `steps` fixed steps of dt seconds with 4th-order Runge-Kutta

<!-- /API -->

<!-- CONSTANTS -->
## Constants

| Name | Value | Unit |
|------|-------|------|
| `AU` | 149597870700.0 | m |
| `DAY` | 86400.0 | s |
| `G` | 6.6743e-11 | m³/(kg·s²) |
| `MU_EARTH` | 398600441800000.0 | m³/s² |
| `MU_MARS` | 42828370000000.0 | m³/s² |
| `MU_MOON` | 4902800100000.0 | m³/s² |
| `MU_SUN` | 1.32712440041e+20 | m³/s² |
| `M_EARTH` | 5.972168494074286e+24 | kg |
| `M_MARS` | 6.416908140179495e+23 | kg |
| `M_MOON` | 7.3457892213415645e+22 | kg |
| `M_SUN` | 1.9884098713123476e+30 | kg |
| `YEAR` | 31557600.0 | s |
<!-- /CONSTANTS -->

## Test Coverage

Behavior-driven tests using Gherkin + pytest-bdd:

<!-- FEATURES -->
| Feature | Scenarios | Description |
|---------|-----------|-------------|
| World Container | 6 | Body management, SoA arrays, zero-copy numpy |
| Gravity | 5 | Inverse-square law, Newton's 3rd, superposition |
| Integrators | 7 | RK4, DOPRI54 adaptive, leapfrog symplectic |
| Conservation | 7 | Energy, angular momentum, integrator comparison |
<!-- /FEATURES -->

```bash
make test
# or
uv run pytest
```

## Architecture

```
core/include/d3x/   types.hpp (constants, Vec3, StepResult), world.hpp, gravity.hpp, integrators.hpp
core/src/           world.cpp, gravity.cpp (vectorised O(n²) kernel), integrators.cpp
core/bindings/      module.cpp (pybind11; zero-copy numpy views)
src/d3x/            Python package: _core stubs (.pyi), orbits.py helpers, viz/ (ModernGL viewer)
tests/              python/ (unit), features/ + step_defs/ (pytest-bdd), cpp/ (doctest)
scripts/            bench.py, sync_readme.py, api_gen.py
```

- **SoA layout**: `px[], py[], pz[]`, ... as separate arrays for cache efficiency and SIMD.
- **Zero-copy**: numpy arrays view C++ memory directly. Writing to `px/py_/pz/mass` through a
  view is allowed; `world.accelerations_valid` tracks whether cached accelerations still match.
- **Precision**: `double` throughout, one typedef (`d3x::real`) to change.
- **Constants**: gravitational parameters (GM, from JPL DE440 / IERS) are primary; masses are
  derived as GM / G, so orbital periods are right to the precision GM is known.

## Development

```bash
make install    # (re)build the C++ core after changing core/
make test       # Python + BDD tests
make test-cpp   # C++ doctest suite (no Python needed)
make check      # ruff lint + format check (what CI runs)
make bench      # speed/accuracy benchmark
python scripts/sync_readme.py   # regenerate the marked README sections
```

AI agents: read [AGENTS.md](AGENTS.md) first.

## Syncing This README

Sections between `<!-- BINDING -->` markers are auto-generated:

```bash
python scripts/sync_readme.py         # Update README
python scripts/sync_readme.py --check # Verify in sync (CI)
```
