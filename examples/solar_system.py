#!/usr/bin/env python3
"""The Solar System at J2000 as an interactive physics sandbox.

Sun, eight planets (real J2000 orbital elements) and the major moons (Moon, Io, Europa,
Ganymede, Callisto, Titan). Pick a body under Bodies, press "Zoom to", then try "Add moon",
scale its mass or give it a push, and watch the system respond.

    uv run python examples/solar_system.py              # 1 week per second
    uv run python examples/solar_system.py --speed 1x   # real time
    uv run python examples/solar_system.py --no-moons --speed "1 yr/s"
"""

import argparse

import d3x
from d3x.systems import solar_system
from d3x.viz import RATE_PRESETS, Viewer

RATES = dict(RATE_PRESETS)


def parse_args():
    parser = argparse.ArgumentParser(description="Solar System sandbox")
    parser.add_argument(
        "--speed",
        "-s",
        choices=list(RATES),
        default="1 wk/s",
        help="Simulated time per real second (default: 1 wk/s; '1x' is real time)",
    )
    parser.add_argument("--no-moons", action="store_true", help="Planets only")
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
    return parser.parse_args()


def build_world() -> d3x.World:
    """The world without a window (used by tests)."""
    return solar_system().world


def main():
    args = parse_args()
    system = solar_system(moons=not args.no_moons)

    print("D3X Solar System sandbox")
    print(f"{system.world.count} bodies: {', '.join(system.names)}")
    print(f"Start: {system.epoch} UTC (J2000), speed {args.speed}, integrator {args.integrator}")
    print()

    viewer = Viewer(
        system.world,
        title="D3X Solar System",
        names=system.names,
        radii=system.radii,
        epoch=system.epoch,
        rate=RATES[args.speed],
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


if __name__ == "__main__":
    main()
