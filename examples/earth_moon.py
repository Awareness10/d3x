#!/usr/bin/env python3
"""Earth-Moon system visualization example."""

import argparse

import d3x
from d3x.orbits import add_circular_orbit, orbital_period
from d3x.viz import Viewer

MOON_DISTANCE = 384_400e3  # mean Earth-Moon distance [m]

# Simulated seconds per rendered frame
SPEED_PRESETS = {
    "slow": (120.0, "Educational pace - 1 orbit in ~5 min at 60 fps"),
    "normal": (720.0, "Default - 1 orbit in ~1 min at 60 fps"),
    "fast": (3000.0, "Fast forward - 1 orbit in ~13 s at 60 fps"),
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
    parser.add_argument("--dt", type=float, default=60.0, help="Fixed step for rk4/leapfrog [s]")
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
    seconds_per_frame, desc = SPEED_PRESETS[args.speed]
    world = build_world()
    period = orbital_period(
        d3x.constants.G * (d3x.constants.M_EARTH + d3x.constants.M_MOON), MOON_DISTANCE
    )

    print("D3X Earth-Moon Simulation")
    print(f"Speed: {args.speed} - {desc} ({seconds_per_frame:g} s per frame)")
    print(f"Integrator: {args.integrator}  (orbital period {period / d3x.constants.DAY:.2f} days)")
    print()

    dt_next = None
    with Viewer(world, title="Earth-Moon System", show_fps=True) as viewer:
        viewer.print_controls()
        while viewer.running:
            if not viewer.paused:
                frame_time = seconds_per_frame * viewer.time_scale  # [ and ] change time_scale
                if args.integrator == "dopri":
                    dt_next = d3x.integrate(world, frame_time, args.tol, dt_next).dt_next
                else:
                    step = d3x.step_rk4 if args.integrator == "rk4" else d3x.step_leapfrog
                    step(world, args.dt, steps=max(1, round(frame_time / args.dt)))

            viewer.update()


if __name__ == "__main__":
    main()
