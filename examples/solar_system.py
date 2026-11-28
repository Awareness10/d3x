#!/usr/bin/env python3
"""Inner solar system visualization example."""

import argparse
import math

import d3x
from d3x.orbits import add_circular_orbit
from d3x.viz import Viewer

DAY = d3x.constants.DAY

# Simulated time per rendered frame
SPEED_PRESETS = {
    "slow": (DAY / 24, "1 hour per frame"),
    "normal": (DAY, "1 day per frame - Earth orbits in ~6 s at 60 fps"),
    "fast": (2 * DAY, "2 days per frame"),
}

# (name, semi-major axis [AU], mass [kg], starting phase [deg]). Circular, coplanar orbits:
# a simplification, but each starts at the right speed for its distance.
PLANETS = [
    ("Mercury", 0.387, 3.301e23, 0.0),
    ("Venus", 0.723, 4.867e24, 120.0),
    ("Earth", 1.000, d3x.constants.M_EARTH, 220.0),
    ("Mars", 1.524, d3x.constants.M_MARS, 300.0),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Inner solar system simulation")
    parser.add_argument(
        "--speed",
        "-s",
        choices=list(SPEED_PRESETS),
        default="normal",
        help="Simulation speed preset",
    )
    parser.add_argument(
        "--integrator",
        choices=["dopri", "rk4", "leapfrog"],
        default="dopri",
        help="dopri: adaptive, accurate to --tol (default); rk4/leapfrog: fixed --dt",
    )
    parser.add_argument("--tol", type=float, default=1e-9, help="Tolerance for dopri")
    parser.add_argument("--dt", type=float, default=3600.0, help="Fixed step for rk4/leapfrog [s]")
    return parser.parse_args()


def build_world() -> d3x.World:
    world = d3x.World()
    sun = world.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=d3x.constants.M_SUN)
    for _name, au, mass, phase_deg in PLANETS:
        add_circular_orbit(
            world, sun, radius=au * d3x.constants.AU, mass=mass, phase=math.radians(phase_deg)
        )
    # Put the barycentre at rest at the origin so the system does not drift off screen.
    world.move_to_center_of_mass()
    return world


def main():
    args = parse_args()
    seconds_per_frame, desc = SPEED_PRESETS[args.speed]
    world = build_world()

    print("D3X Inner Solar System")
    print(f"Bodies: Sun + {', '.join(p[0] for p in PLANETS)}")
    print(f"Speed: {args.speed} - {desc}")
    print(f"Integrator: {args.integrator}")
    print()

    dt_next = None
    with Viewer(world, title="Inner Solar System", trail_length=800, show_fps=True) as viewer:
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
