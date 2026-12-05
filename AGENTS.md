# AGENTS.md: working on D3X as an AI agent

Rules and context for AI coding agents (Claude Code, opencode, Codex, Cursor, ...) working in
this repository. Humans are welcome too. Read this before changing anything.

D3X is an orbital-mechanics simulator: a C++17 core (`core/`) exposed to Python through
pybind11 (`d3x._core`), a small pure-Python layer (`src/d3x/`), and a ModernGL viewer
(`src/d3x/viz/`). Priorities, in order: **physical correctness, performance, maintainability,
friendliness of the API and viewer.**

## Setup and the verification loop

```bash
make install    # build the C++ core into the venv and install dev tools (uv sync)
make test       # pytest: tests/python + tests/step_defs (BDD), ~1 s
make test-cpp   # C++ doctest suite, no Python involved
make check      # ruff lint + format check, exactly what CI runs
make bench      # speed + accuracy vs. exact solutions (scripts/bench.py)
python scripts/sync_readme.py --check   # README generated sections up to date (CI checks)
```

- `uv run` rebuilds the C++ extension automatically when files under `core/` change
  (`[tool.uv] cache-keys` in pyproject.toml); `make install` forces a rebuild. Check that a
  new binding exists (`hasattr(d3x.World, "...")`) if in doubt. If an outer virtualenv is
  active, `unset VIRTUAL_ENV` first so `uv` uses the project's `.venv`.
- A change is done when `make test`, `make test-cpp` and `make check` pass, the README is in
  sync, and the build has no new compiler warnings (`-Wall -Wextra` are on).
- Run the smallest relevant test first (`uv run pytest tests/python/test_integrate.py -q`), then
  the full suite. Everything runs in seconds; never launch long jobs to "see what happens".
- Never open the viewer window in automated runs: it needs a display and blocks. Viewer logic
  is tested headlessly (`tests/python/test_viz.py` uses an EGL context and skips without GL);
  for examples, import them and call `build_world()` plus a few `integrate()` calls instead.
- To *see* a UI change, render it headlessly with the real code and look at the image:
  `d3x.viz.OffscreenViewer(world, ...)`, `advance()`, `render()`, `save("x.png")` (see
  `scripts/screenshot.py`, which also regenerates the README screenshots).
- To test the *real window* (GLFW, real mouse/keyboard events): `scripts/gui/session.sh
  start` runs the sandbox in a headless sway with persistent virtual input (no effect on the
  user's desktop); `source scripts/gui/drive.sh` gives `click X Y`, `drag`, `scroll`,
  `key NAME`, `shot NAME` (grim screenshot to view), `alive`; `session.sh stop` cleans up.
  Do not use wtype with GLFW apps: its private keymap makes GLFW see wrong keys (e.g. Esc).
  Live testing found bugs offscreen tests cannot (lost first click, drag deselecting,
  glyph bleeding at fractional positions): use it after changing input or text rendering.
- Never `pkill -f` a pattern that also appears in your own command line: it kills your shell.
- The README is tested: `tests/python/test_readme.py` runs its Python snippets, checks local
  links, anchors, documented keys and example commands. After changing behaviour, an example
  flag, a key or the test files, run `uv run python scripts/sync_readme.py` and the tests.
- Camera matrices are row-major numpy (`clip = M @ p`); upload them to shaders with
  `renderer.gl_matrix()`, never `.tobytes()` (GLSL is column-major: that silently transposes
  the view). The camera is Z-up: orbits lie in the XY plane.
- Sandbox edits go through `SimController._edit()`, which moves the energy reference, so the
  drift readout keeps measuring integration error only.
- Keep simulation logic out of the GUI: buttons call `SimController` methods, which are
  testable without OpenGL. New controls go in `panels.py`, plus a keyboard shortcut in
  `Viewer._on_key` and a line in `CONTROLS`.

## Repository map

```
core/include/d3x/types.hpp        real typedef, constants (GM-primary), Vec3, StepResult, IntegrationStats
core/include/d3x/world.hpp        World: SoA arrays, softening, accel_valid, energy/momentum/barycentre
core/src/gravity.cpp              O(n²) pairwise kernel, Newton's 3rd law, `#pragma omp simd`; explicit
                                  AVX-512 path for 8-1024 bodies (test: every tail length)
core/src/integrators.cpp          RK4, DOPRI54 (+ integrate driver, FSAL), leapfrog
core/bindings/module.cpp          pybind11 bindings, zero-copy numpy views, GIL release
src/d3x/__init__.py               public re-exports (keep __all__ in sync)
src/d3x/_core/*.pyi               HAND-MAINTAINED type stubs; feed IDEs and README's API section
src/d3x/orbits.py                 circular/Keplerian orbits, elements <-> state, Hill radius
src/d3x/systems.py                ready-made systems (Solar System at J2000: names, radii, epoch)
src/d3x/cli.py                    `d3x` command / python -m d3x: the sandbox launcher (main.py and
                                  examples/solar_system.py call it)
src/d3x/viz/                      Viewer: window, camera, renderer, trail ring buffer,
                                  controller.py (SimController: pause/step/speed/integrator,
                                  no GL), overlay.py (immediate-mode GUI), panels.py (layout)
tests/python/                     unit tests;  tests/features + tests/step_defs: pytest-bdd
tests/cpp/                        doctest suite (built with -DBUILD_TESTS=ON)
scripts/                          bench.py, sync_readme.py (+ api_gen.py)
examples/                         solar_system.py, earth_moon.py (interactive)
tasks.md                          local task list (gitignored); may be stale or wrong
```

## Physics rules (correctness first)

1. **Validate against physics, not against the previous output.** New behaviour needs a test
   against an exact solution (circular/Kepler orbits, see `circular_pair` in
   `tests/python/test_integrate.py`), a conservation law (energy, momentum, angular momentum),
   or an invariance (translation, Galilean boost, rotation).
2. **Never loosen a tolerance or edit an expected value just to make a test pass.** If a test
   fails after a physics change, work out which side is wrong and say so in your report.
3. **Check numerical claims independently before applying them**, including claims in
   `tasks.md`, issues, or a previous agent's notes. Example from this repo's history: a task
   claimed the DOPRI54 error coefficient `e1 = 71/57600` was wrong and should be 77/57600. It
   was correct; the "fix" broke step-size control and the tests did not notice. A two-line
   check (the error weights must sum to exactly 0) would have caught it. Coefficient sets have
   such identities: use them (`fractions.Fraction` is your friend).
4. Integrator invariants to preserve:
   - `w.accel_valid` means `ax/ay/az` are the gravity of the current positions with
     `w.softening`, as far as the library can tell. It is informational: **no integrator may
     trust it**, because writes through a numpy view fetched earlier are invisible (an
     independent review caught leapfrog doing exactly that). Every public stepping call
     computes its first gravity evaluation itself.
   - numpy views point into `std::vector` storage; `add_body`/`clear` can invalidate them.
     Never keep a view across those calls (in tests, examples or the viewer).
   - `integrate()` may reuse the last DOPRI stage (FSAL) because the state cannot change
     inside one C++ call. Do not add that reuse to `step_dopri54`.
   - The DOPRI error norm is per body, relative to distance/speed from the centre of mass,
     with floors. It must stay independent of origin and frame velocity
     (`TestErrorNorm.test_independent_of_origin_and_frame_velocity`).
   - A NaN/inf error must reject the step (`std::max` drops NaN; compare explicitly).
5. Units are SI everywhere. Constants: GM values (JPL DE440 / IERS) are primary and masses are
   derived (`M = MU / G`). Cite a source when changing a constant.
6. Softening is Plummer: forces use `r² + eps²`, and `potential_energy()` must use the matching
   potential so energy stays conserved. Change both or neither.

## Performance rules

- The hot path is `compute_gravity` (O(n²)); everything else is O(n). Measure with
  `make bench` before and after any performance change, and report both numbers.
- No allocations in the hot path: integrators use per-thread scratch (`Scratch` in
  `integrators.cpp`), looked up once per public call and passed down. `thread_local` access in
  a shared library can cost a function call per use; don't scatter it through helpers.
- Keep SoA. Keep the gravity inner loop vectorisable: `__restrict__` pointers, no branches,
  each iteration writing a different `j`, `#pragma omp simd` reductions for the `i` terms.
- Loops over many steps belong in C++ (`steps=` arguments, `integrate`), not in Python.
  Long-running bindings release the GIL (`py::call_guard<py::gil_scoped_release>`).
- `-march=native` is on for local builds; `D3X_PORTABLE=1` turns it off for distributable
  wheels (CI sets it). Don't hard-code machine-specific flags elsewhere.

## Changing the public API (checklist)

1. Header in `core/include/d3x/`, implementation in `core/src/`.
2. Binding in `core/bindings/module.cpp`, with a docstring that states units.
3. Re-export in `src/d3x/__init__.py` (`import` list and `__all__`).
4. Update the stub `src/d3x/_core/__init__.pyi` by hand, with the same docstrings. A quick
   coverage check: every public name in `dir(d3x._core)` should appear in the stub.
5. Tests: Python unit tests, plus C++ doctest cases for core behaviour.
6. `python scripts/sync_readme.py` (the API, constants and integrator tables are generated;
   never edit text between `<!-- NAME -->` markers by hand) and update the hand-written README
   sections if behaviour changed.
7. Validate inputs at the boundary (`std::invalid_argument` becomes a Python `ValueError`).
   Error messages say what was wrong and what to do.

## Style

- Python: ruff (`make fix`, `make fmt`), line length 100, target 3.11, type hints on public
  functions. C++17, 4-space indent, `real` instead of `double`, comments explain *why*.
- Prefer small, behaviour-preserving changes with a test over broad refactors. Don't reformat
  files you are not otherwise changing.
- Keep examples runnable and short; they double as documentation.

## Git and reporting

- Don't commit build output (`build/`, `dist/`, `.venv/`). Don't commit unless asked.
- In your final report, say what changed (file and why), what you ran and its results (test
  counts, benchmark numbers), and anything you could not verify. If a step failed, paste the
  failure. If instructions contradict the code or the physics, stop and report instead of
  guessing your way past it.
