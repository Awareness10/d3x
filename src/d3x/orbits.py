"""Helpers for setting up orbits.

Example::

    import d3x
    from d3x.orbits import add_circular_orbit

    world = d3x.World()
    sun = world.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=d3x.constants.M_SUN)
    earth = add_circular_orbit(world, sun, radius=d3x.constants.AU, mass=d3x.constants.M_EARTH)
    add_circular_orbit(world, earth, radius=384_400e3, mass=d3x.constants.M_MOON)
    world.move_to_center_of_mass()
"""

import math

from d3x._core import World, constants

__all__ = ["circular_velocity", "orbital_period", "add_circular_orbit"]


def circular_velocity(mu: float, radius: float) -> float:
    """Speed of a circular orbit [m/s] with gravitational parameter mu [m³/s²] at radius [m]."""
    return math.sqrt(mu / radius)


def orbital_period(mu: float, semi_major_axis: float) -> float:
    """Kepler's third law: period [s] of an orbit with semi-major axis [m]."""
    return 2.0 * math.pi * math.sqrt(semi_major_axis**3 / mu)


def add_circular_orbit(
    world: World,
    around: int,
    radius: float,
    mass: float,
    phase: float = 0.0,
    inclination: float = 0.0,
) -> int:
    """Add a body on a circular orbit around body `around`; returns the new body's index.

    The orbit is exact for an isolated pair (it uses mu = G (M + m), so it also accounts for
    the primary's reflex motion once you call World.move_to_center_of_mass()). Other bodies
    perturb it, as they would in reality.

    Args:
        world: World to add the body to.
        around: Index of the body to orbit.
        radius: Orbital radius [m].
        mass: Mass of the new body [kg].
        phase: Starting angle in the orbital plane [rad], measured from +x.
        inclination: Tilt of the orbital plane about the x axis [rad]; 0 is the xy plane,
            orbiting counter-clockwise seen from +z.
    """
    if not 0 <= around < world.count:
        raise IndexError(f"no body {around} (world has {world.count})")
    if radius <= 0:
        raise ValueError("radius must be > 0")

    mu = constants.G * (world.mass[around] + mass)
    v = circular_velocity(mu, radius)
    c, s = math.cos(phase), math.sin(phase)
    ci, si = math.cos(inclination), math.sin(inclination)

    # In-plane position (r cos, r sin, 0) and velocity (-v sin, v cos, 0), tilted about x.
    rel_pos = (radius * c, radius * s * ci, radius * s * si)
    rel_vel = (-v * s, v * c * ci, v * c * si)

    p0 = (world.px[around], world.py_[around], world.pz[around])
    v0 = (world.vx[around], world.vy[around], world.vz[around])
    return world.add_body(
        pos=tuple(a + b for a, b in zip(p0, rel_pos, strict=True)),
        vel=tuple(a + b for a, b in zip(v0, rel_vel, strict=True)),
        mass=mass,
    )
