#!/usr/bin/env python3
"""Earth-Moon system visualization example."""

import argparse

import d3x
from d3x.orbits import add_circular_orbit, orbital_period
from d3x.viz import Viewer

MOON_DISTANCE = 384_400e3  # mean Earth-Moon distance [m]

# Simulated seconds per real second (the Speed buttons change it live)
SPEED_PRESETS = {
    "realtime": (1.0, "Real time - 1 orbit in 27 days"),
    "slow": (7200.0, "2 h/s - 1 orbit in ~5 min"),
    "normal": (43200.0, "12 h/s - 1 orbit in ~55 s"),
    "fast": (180000.0, "~2 d/s - 1 orbit in ~13 s"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Earth-Moon orbital simulation")
    parser.add_argument(
        "--speed",
        "-s",
        choices=list(SPEED_PRESETS),
        default="normal",
        help="Simulation speed preset (default: normal)",
    )
    parser.add_argument(
        "--integrator",
        choices=["dopri", "rk4", "leapfrog"],
        default="dopri",
        help="dopri: adaptive, accurate to --tol (default); rk4/leapfrog: fixed --dt",
    )
    parser.add_argument("--tol", type=float, default=1e-9, help="Tolerance for dopri")
    parser.add_argument("--dt", type=float, default=60.0, help="Largest step for rk4/leapfrog [s]")
    return parser.parse_args()


def build_world() -> d3x.World:
    world = d3x.World()
    earth = world.add_body(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=d3x.constants.M_EARTH)
    add_circular_orbit(world, earth, radius=MOON_DISTANCE, mass=d3x.constants.M_MOON)
    # Earth and Moon both circle their common barycentre (~4,700 km from Earth's centre).
    # Without this the pair would drift away at ~12 m/s with the Moon's momentum.
    world.move_to_center_of_mass()
    return world


def main():
    args = parse_args()
    rate, desc = SPEED_PRESETS[args.speed]
    world = build_world()
    period = orbital_period(
        d3x.constants.G * (d3x.constants.M_EARTH + d3x.constants.M_MOON), MOON_DISTANCE
    )

    print("D3X Earth-Moon Simulation")
    print(f"Speed: {args.speed} - {desc}")
    print(f"Integrator: {args.integrator}  (orbital period {period / d3x.constants.DAY:.2f} days)")
    print()

    viewer = Viewer(
        world,
        title="Earth-Moon System",
        names=["Earth", "Moon"],
        radii=[6371e3, 1737.4e3],
        rate=rate,
        integrator=args.integrator,
        tol=args.tol,
        fixed_dt=args.dt,
    )
    with viewer:
        viewer.print_controls()
        while viewer.running:
            viewer.advance()  # real time x the Speed setting; honours pause and single step
            viewer.update()


if __name__ == "__main__":
    main()
