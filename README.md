<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" alt="D3X" width="400">
  </picture>
</p>

<p align="center">
  <strong>Orbital mechanics you can trust, at C++ speed, from Python.</strong><br>
  Simulate the Solar System from a script, or fly through it in a sandbox where you can add
  moons, fatten planets and watch every orbit respond.
</p>

<p align="center">
  <a href="https://github.com/Awareness10/d3x/actions/workflows/ci.yml"><img src="https://github.com/Awareness10/d3x/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white" alt="C++17">
  <img src="https://img.shields.io/badge/license-MIT-8A4CF0" alt="MIT license">
</p>

<p align="center">
  <img src="docs/images/solar-system.png" alt="The inner Solar System after 400 simulated days, Earth selected, with the energy budget and orbit panels" width="49%">
  <img src="docs/images/jupiter-sandbox.png" alt="Jupiter's moons after adding a moon and making Io 20 times heavier" width="49%">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#the-sandbox">Sandbox</a> ·
  <a href="#physics-and-accuracy">Physics</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#reference">Reference</a> ·
  <a href="#development">Development</a>
</p>

---

## Why D3X

| | |
|---|---|
| **Accurate** | Adaptive Dormand-Prince 5(4) with an error norm that does not care where your origin is or how your frame moves; RK4; symplectic leapfrog. Validated against exact orbits and conservation laws. |
| **Fast** | Vectorised C++ gravity at ~1.4 billion body pairs per second per core, data-oriented (SoA) layout, whole integrations in C++ with zero-copy numpy views. |
| **Real** | The Solar System at J2000 from JPL elements and GM values, calendar dates, Keplerian elements, Hill spheres, collisions that conserve momentum. |
| **Playful** | A real-time 3D sandbox: 1x real time up to a year per second, add moons, scale masses, push bodies, and read the energy budget as it happens. |

## Quick start

<!-- INSTALL -->
```bash
# Install with uv (recommended): builds the C++ core and installs the dev tools
uv sync

# Alternative (pip >= 25.1)
pip install -e . --group dev

# Open the Solar System sandbox (also: python -m d3x, or examples/solar_system.py)
uv run d3x
uv run python examples/earth_moon.py --integrator leapfrog
```
<!-- /INSTALL -->

Needs Python 3.11+, a C++17 compiler and CMake (the C++ core is built on install). Runtime
dependencies:

<!-- DEPENDENCIES -->
* `numpy>=2.0`
* `moderngl>=5.12.0`
* `glfw>=2.10.0`
* `PyGLM>=2.7`
* `Pillow>=10.1`
<!-- /DEPENDENCIES -->

### A year in 60 seconds of code

```python
import d3x
from d3x.systems import solar_system

system = solar_system()                     # Sun, 8 planets, 6 major moons at J2000
world = system.world

e0 = world.total_energy()
stats = d3x.integrate(world, d3x.constants.YEAR, tol=1e-10)

print(stats)                                # IntegrationStats(accepted=..., gravity_evaluations=...)
print(f"energy error after a year: {abs(world.total_energy() / e0 - 1):.1e}")
```

Build your own systems with the helpers:

```python
from d3x.orbits import add_circular_orbit, add_keplerian_orbit

world = d3x.World()
sun = world.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=d3x.constants.M_SUN)
earth = add_circular_orbit(world, sun, radius=d3x.constants.AU, mass=d3x.constants.M_EARTH)
add_keplerian_orbit(world, sun, mass=1e15, semi_major_axis=2.7 * d3x.constants.AU,
                    eccentricity=0.6)       # a comet-like orbit
world.move_to_center_of_mass()              # barycentre at rest: no drift
```

## The sandbox

```bash
uv run d3x                                          # 1 week per second
uv run d3x --speed 1x                               # real time
uv run d3x --inner                                  # the Sun to Mars only
uv run python examples/earth_moon.py                # just the Earth and Moon
```

| Panel | What you get |
|-------|--------------|
| **Simulation** | Pause, single step, reset. Speed in simulated time per *real* second: 1x, 1 h/s, 1 d/s, 1 wk/s, 1 mo/s, 1 yr/s (warns when the CPU can't keep up). Integrator and tolerance. Grid, axes, trails, gizmo. |
| **Bodies** | Every body as a button; "Add moon" to the selection, or a new planet when nothing is selected. |
| **System** | Calendar date; kinetic, potential and total energy (`-1.983·10³⁵ J`), virial ratio, angular momentum; integration energy drift; interactions per second. |
| **Selected** | Mass, radius, surface gravity; orbit around what it is bound to (a, e, period, inclination), escape speed, Hill radius. Sandbox tools: add moon, mass /10 to x10, speed ±1 % and ±10 %, delete, zoom to. |

Bodies that touch merge, conserving mass and momentum; the heat of the impact, like your own
edits, is booked separately so the drift readout keeps measuring integration error only.

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| `Space` | Pause / resume | `N` | Single step |
| `[` `]` | Slower / faster | `F5` | Reset simulation |
| `M` | Add a moon | `Del` | Delete selected |
| `Z` | Zoom to selected | `R` | Reset view |
| `T` `G` `A` | Trails, grid, axes | `F1` / `Tab` | Hide panels |
| `1`-`9` | Select body | `H` | Print all controls |

Mouse: left drag orbits, right drag pans, scroll zooms from a moon's orbit to the whole system.

In your own code, `Viewer` is the window and `OffscreenViewer` renders the same scene and panels
headlessly, for images, videos or CI:

```python
from d3x.viz import OffscreenViewer

viewer = OffscreenViewer(system.world, names=system.names, radii=system.radii,
                         colors=system.colors, epoch=system.epoch)
for _ in range(365):
    viewer.advance(d3x.constants.DAY)
    viewer.render()
viewer.save("one-year.png")
```

## Physics and accuracy

<!-- INTEGRATORS -->
| Integrator | Type | Gravity evals / step | Best for |
|------------|------|----------------------|----------|
| `integrate(world, duration, tol)` | Adaptive DOPRI 5(4), FSAL | 6 | Default choice: accuracy to `tol`, close encounters |
| `step_dopri54(world, dt, tol)` | One adaptive step attempt | 7 | Custom stepping loops |
| `step_rk4(world, dt, steps)` | Fixed-step 4th order | 4 | Smooth orbits, fixed output cadence |
| `step_leapfrog(world, dt, steps)` | Symplectic, 2nd order | 1 | Long runs where bounded energy error matters |
<!-- /INTEGRATORS -->

- **`integrate` is the default.** Give it a duration and a tolerance; it picks the steps,
  lands exactly on the end time and reuses the last stage of each step (FSAL). Pass the
  returned `dt_next` back in when calling it repeatedly, e.g. once per frame.
- **The tolerance is relative**: each body's position and velocity error is measured against
  its distance from, and speed relative to, the centre of mass. Shifting or boosting the
  whole system gives identical steps (tested to 1e-6).
- **Constants are GM-primary.** Gravitational parameters (JPL DE430, IERS) are known to ~1e-10,
  far better than G; masses are derived as GM / G, so periods come out right.
- **Softening** (`world.softening`, a length in metres) is applied consistently to forces
  *and* `potential_energy()`, so energy stays conserved through close encounters.
- **Verified against physics, not snapshots**: exact circular orbits, Kepler element round
  trips, dt⁵ error scaling, energy, momentum and angular momentum conservation, frame
  invariance, and J2000 positions (Earth at perihelion, 0.9833 AU).

**What is approximate**, so you know where the edges are:

- Bodies are point masses with Newtonian gravity: no relativity (Mercury's perihelion
  precession), tides, oblateness, or radiation pressure.
- Planets start from mean J2000 elements (good to a few thousand km); the giant planets' moons
  have real orbit sizes and shapes but illustrative starting phases.
- `tol` is relative to distance from the system barycentre, so moons inside a planetary
  system get a looser effective tolerance; tighten it (`1e-11`) when moon orbits matter.
- Collisions are perfectly inelastic merges; there is no fragmentation.

## Performance

Measured with `make bench` (`scripts/bench.py`, accuracy against exact solutions) on an AMD
Ryzen 7 7700X, one core, `-march=native`:

| Benchmark | Result |
|-----------|--------|
| Gravity, 1,000 bodies | 0.35 ms per evaluation (1.4 G pairs/s, 2.2x faster than v0.1) |
| Sun-Earth, 1 year, `integrate(tol=1e-9)` | 108 steps, 649 gravity evaluations, error 4·10⁻⁹, 0.04 ms |
| Solar System with moons, 10 years, `tol=1e-10` | 0.76 s, energy error 9·10⁻¹¹ |
| Sun-Earth, 1 year, `step_rk4`, dt = 6 h | error 5·10⁻¹¹ |
| RK4, 2 bodies, `steps=1000` | 0.16 µs per step |

Local builds use `-march=native`. For wheels that run on other machines:
`D3X_PORTABLE=1 uv build` (CI does this).

## Reference

<details>
<summary><strong>Core API</strong> (<code>d3x</code>)</summary>

<!-- API -->
### Core (`d3x`, C++ via pybind11)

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

#### Class `IntegrationStats`
| Member | Type | Description |
|:-------|:-----|:------------|
| `accepted` | Property | Accepted steps |
| `dt_next` | Property | Step size to pass as dt to the next integrate() call [s] |
| `gravity_evaluations` | Property | O(n²) gravity evaluations performed |
| `rejected` | Property | Rejected (retried) steps |

#### Class `StepResult`
| Member | Type | Description |
|:-------|:-----|:------------|
| `accepted` | Property | Whether the step was accepted |
| `dt_next` | Property | Suggested next step [s] |
| `dt_used` | Property | Step taken [s]; 0 when the step was rejected |
| `error_estimate` | Property | Scaled error estimate; the step is accepted when it is <= tol |

#### Class `Vec3`
| Member | Type | Description |
|:-------|:-----|:------------|
| `magnitude()` | Method | - |
| `x` | Property | - |
| `y` | Property | - |
| `z` | Property | - |

#### Class `World`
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
| `remove_body(index)` | Method | Remove one body; later bodies shift down one index. Raises IndexError. |
| `reserve(n)` | Method | Pre-allocate memory for n bodies |
| `total_energy()` | Method | Total mechanical energy [J] |
| `total_mass()` | Method | Total mass [kg] |
| `accelerations_valid` | Property | Whether ax/ay/az hold the gravity of the current positions |
| `ax` | Property | Acceleration x-components [m/s²] (read-only numpy view; see accelerations_valid) |
| `ay` | Property | Acceleration y-components [m/s²] (read-only numpy view; see accelerations_valid) |
| `az` | Property | Acceleration z-components [m/s²] (read-only numpy view; see accelerations_valid) |
| `count` | Property | Number of bodies in the simulation |
| `mass` | Property | Masses [kg] (numpy view; fetch again after add_body/clear) |
| `px` | Property | Position x-components [m] (numpy view; fetch again after add_body/clear) |
| `py_` | Property | Position y-components [m] (numpy view; fetch again after add_body/clear) |
| `pz` | Property | Position z-components [m] (numpy view; fetch again after add_body/clear) |
| `softening` | Property | Plummer softening length [m] used by all integrators and potential_energy() (0 = exact Newtonian gravity) |
| `time` | Property | Current simulation time [s] |
| `vx` | Property | Velocity x-components [m/s] (numpy view; fetch again after add_body/clear) |
| `vy` | Property | Velocity y-components [m/s] (numpy view; fetch again after add_body/clear) |
| `vz` | Property | Velocity z-components [m/s] (numpy view; fetch again after add_body/clear) |

#### `compute_gravity(world)`
Compute gravitational accelerations for all bodies (using world.softening)

#### `compute_gravity(world, softening)`
Compute gravitational accelerations with an explicit softening length [m]

#### `integrate(world, duration, tol, dt)`
Advance by `duration` seconds with adaptive Dormand-Prince 5(4), landing exactly on world.time + duration. dt is the first step to try (default: chosen from the dynamics); pass the returned dt_next to continue efficiently.

#### `step_dopri54(world, dt, tol)`
Attempt one adaptive Dormand-Prince 5(4) step; a rejected step returns dt_used=0. For whole integrations prefer integrate(), which is faster.

#### `step_leapfrog(world, dt, steps)`
Advance by `steps` fixed steps of dt with symplectic kick-drift-kick leapfrog (computes accelerations once up front)

#### `step_rk4(world, dt, steps)`
Advance by `steps` fixed steps of dt seconds with 4th-order Runge-Kutta

<!-- /API -->

</details>

<details>
<summary><strong>Python helpers</strong> (<code>d3x.orbits</code>, <code>d3x.systems</code>, <code>d3x.viz</code>)</summary>

<!-- HELPERS -->
| Module | Name | Description |
|--------|------|-------------|
| `d3x.orbits` | fn `circular_velocity` | Speed of a circular orbit [m/s] with gravitational parameter mu [m³/s²] at radius [m]. |
| `d3x.orbits` | fn `orbital_period` | Kepler's third law: period [s] of an orbit with semi-major axis [m]. |
| `d3x.orbits` | fn `add_circular_orbit` | Add a body on a circular orbit around body `around`; returns the new body's index. |
| `d3x.orbits` | class `OrbitalElements` | Osculating Keplerian elements (angles in radians). |
| `d3x.orbits` | fn `elements_to_state` | Relative position [m] and velocity [m/s] of an elliptical orbit from its elements. |
| `d3x.orbits` | fn `orbital_elements` | Osculating elements from relative position [m] and velocity [m/s]. |
| `d3x.orbits` | fn `hill_radius` | Radius [m] of the region where a body's gravity dominates its primary's tides. |
| `d3x.orbits` | fn `add_keplerian_orbit` | Add a body on the Keplerian orbit given by its elements around body `around`. |
| `d3x.systems` | class `System` | A World plus per-body metadata (kept in index order). |
| `d3x.systems` | fn `solar_system` | The Sun, eight planets and (optionally) the major moons at J2000, barycentric frame. |
| `d3x.viz` | class `Viewer` | Real-time 3D viewer and sandbox for orbital simulations. |
| `d3x.viz` | class `OffscreenViewer` | The viewer's scene and panels rendered without a window (headless OpenGL via EGL). |
| `d3x.viz.controller` | fn `radius_from_mass` | Radius [m] of a uniform sphere of this mass and density. |
| `d3x.viz.controller` | fn `format_rate` | Simulated time per real second: '1x', '60x', '1 h/s', '2.5 d/s', '1 yr/s'. |
| `d3x.viz.controller` | class `SimController` | Steps a World once per frame and keeps the bookkeeping a UI wants to show. |
<!-- /HELPERS -->

</details>

<details>
<summary><strong>Constants</strong> (<code>d3x.constants</code>, SI units)</summary>

<!-- CONSTANTS -->
| Name | Value | Unit |
|------|-------|------|
| `AU` | 149597870700.0 | m |
| `DAY` | 86400.0 | s |
| `G` | 6.6743e-11 | m³/(kg·s²) |
| `KM` | 1000.0 | m |
| `MU_EARTH` | 398600441800000.0 | m³/s² |
| `MU_MARS` | 42828375214000.0 | m³/s² |
| `MU_MOON` | 4902800066000.0 | m³/s² |
| `MU_SUN` | 1.32712440041939e+20 | m³/s² |
| `M_EARTH` | 5.972168494074286e+24 | kg |
| `M_MARS` | 6.416908921385015e+23 | kg |
| `M_MOON` | 7.345789170399893e+22 | kg |
| `M_SUN` | 1.9884098713264163e+30 | kg |
| `YEAR` | 31557600.0 | s |
<!-- /CONSTANTS -->

</details>

## Project layout

```
core/include/d3x/   types.hpp (constants, Vec3), world.hpp, gravity.hpp, integrators.hpp
core/src/           world.cpp, gravity.cpp (vectorised O(n²) kernel), integrators.cpp
core/bindings/      module.cpp: pybind11, zero-copy numpy views, GIL released in long calls
src/d3x/            orbits.py, systems.py, cli.py (`d3x` command), _core/*.pyi (type stubs)
src/d3x/viz/        viewer, camera, renderer, overlay (GUI), panels, controller (sandbox logic)
examples/           solar_system.py, earth_moon.py
scripts/            bench.py, screenshot.py, sync_readme.py
tests/              python/ (unit), features/ + step_defs/ (pytest-bdd), cpp/ (doctest)
```

Data-oriented by design: bodies live in structure-of-arrays (`px[]`, `py[]`, ...), which numpy
views directly; `double` throughout via one typedef (`d3x::real`).

## Development

```bash
make install    # build the C++ core and dev tools (uv run also rebuilds after core/ changes)
make test       # Python unit + BDD tests        make test-cpp   # C++ doctest suite
make check      # ruff lint + format (CI)        make bench      # speed and accuracy
uv run python scripts/screenshot.py              # regenerate the README screenshots
scripts/gui/session.sh start                     # drive the real window headlessly (see AGENTS.md)
uv run python scripts/sync_readme.py             # regenerate the marked README sections
```

<!-- TESTS -->
| Suite | Tests | What it covers |
|-------|------:|----------------|
| `tests/python/test_basic.py` | 8 | Basic functionality tests for d3x. |
| `tests/python/test_cli.py` | 5 | The `d3x` command (d3x.cli): arguments and the systems it builds, without a window. |
| `tests/python/test_dopri_error_scaling.py` | 1 | Regression test: DOPRI54 error estimate must scale like dt^5, not dt. |
| `tests/python/test_hohmann.py` | 3 | Hohmann transfer validation tests. |
| `tests/python/test_integrate.py` | 16 | Adaptive integration: integrate(), the DOPRI54 error norm, and step bookkeeping. |
| `tests/python/test_orbits_helpers.py` | 5 | d3x.orbits setup helpers. |
| `tests/python/test_readme.py` | 6 | README drift: generated sections, code snippets, links, documented keys and commands. |
| `tests/python/test_sandbox.py` | 24 | Sandbox behaviour (SimController edits, collisions, pacing) and the Solar System data. |
| `tests/python/test_viz.py` | 15 | Visualization pieces that run without a window (headless EGL context; skipped without GL). |
| `tests/python/test_world_state.py` | 18 | World bookkeeping: cached accelerations, multi-step calls, frames, softening, validation. |
| `tests/features/*.feature` (pytest-bdd) | 25 | Behaviour specs in Gherkin |
| `tests/cpp/` (doctest) | 13 | The C++ core without Python |

Counts are test functions; parametrized cases run several times each.
<!-- /TESTS -->

CI runs lint, format, the README sync check (`sync_readme.py --check`), both test suites and a
portable wheel build on Python 3.11 and 3.12.

**Working on D3X with an AI agent?** [AGENTS.md](AGENTS.md) has the project rules: the
verification loop, physics invariants, performance rules and the API-change checklist.

<sub>The README sections between `<!-- NAME -->` markers are generated from the code by
`scripts/sync_readme.py`; edit the generators, not the output.</sub>
