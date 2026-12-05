"""Command line: the Solar System at J2000 as an interactive physics sandbox.

    d3x                          # 1 week per second, planets and major moons
    d3x --inner --speed "1 d/s"  # the Sun and the inner planets
    python -m d3x --help

Pick a body under Bodies, press "Zoom to", then try "Add moon", scale its mass or give it a
push, and watch the system respond.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import d3x
from d3x.systems import System, solar_system

INNER = ("Sun", "Mercury", "Venus", "Earth", "Moon", "Mars")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line (``sys.argv[1:]`` when argv is None)."""
    from d3x.viz.controller import RATE_PRESETS  # no window or GL context is created

    parser = argparse.ArgumentParser(
        prog="d3x", description="D3X Solar System sandbox (real J2000 orbits)"
    )
    parser.add_argument("--version", action="version", version=f"d3x {d3x.__version__}")
    parser.add_argument(
        "--speed",
        "-s",
        choices=[name for name, _ in RATE_PRESETS],
        default="1 wk/s",
        help="Simulated time per real second (default: 1 wk/s; '1x' is real time)",
    )
    parser.add_argument("--no-moons", action="store_true", help="Planets only")
    parser.add_argument(
        "--inner", action="store_true", help="Only the Sun, Mercury, Venus, Earth (Moon) and Mars"
    )
    parser.add_argument(
        "--integrator",
        choices=["dopri", "rk4", "leapfrog"],
        default="dopri",
        help="dopri: adaptive, accurate to --tol (default); rk4/leapfrog: fixed steps",
    )
    parser.add_argument("--tol", type=float, default=1e-9, help="Tolerance for dopri")
    parser.add_argument(
        "--dt", type=float, default=3600.0, help="Largest step for rk4/leapfrog [s]"
    )
    parser.add_argument("--no-collisions", action="store_true", help="Let bodies pass through")
    return parser.parse_args(argv)


def build_system(moons: bool = True, inner: bool = False) -> System:
    """The Solar System at J2000, optionally only its inner part (barycentric either way)."""
    system = solar_system(moons=moons)
    if inner:
        # Highest index first, so the indices still to visit stay valid
        for i in reversed(range(system.world.count)):
            if system.names[i] not in INNER:
                system.world.remove_body(i)
                del system.names[i], system.radii[i], system.colors[i]
        system.world.move_to_center_of_mass()  # the outer planets carried momentum too
    return system


def main(argv: Sequence[str] | None = None) -> int:
    """Open the sandbox window; returns the exit status."""
    args = parse_args(argv)
    system = build_system(moons=not args.no_moons, inner=args.inner)

    from d3x.viz import RATE_PRESETS, Viewer  # opens GLFW/OpenGL only when a window is wanted

    print(f"D3X {d3x.__version__} Solar System sandbox")
    print(f"{system.world.count} bodies: {', '.join(system.names)}")
    print(f"Start: {system.epoch} UTC (J2000), speed {args.speed}, integrator {args.integrator}")
    print()

    viewer = Viewer(
        system.world,
        title="D3X Solar System",
        names=system.names,
        radii=system.radii,
        colors=system.colors,
        epoch=system.epoch,
        rate=dict(RATE_PRESETS)[args.speed],
        integrator=args.integrator,
        tol=args.tol,
        fixed_dt=args.dt,
        collisions=not args.no_collisions,
        trail_length=800,
    )
    with viewer:
        viewer.print_controls()
        while viewer.running:
            viewer.advance()  # real time x the Speed setting; honours pause and single step
            viewer.update()
    return 0
