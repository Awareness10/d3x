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
from typing import NamedTuple

import numpy as np

from d3x._core import World, constants

__all__ = [
    "circular_velocity",
    "orbital_period",
    "add_circular_orbit",
    "add_keplerian_orbit",
    "elements_to_state",
    "orbital_elements",
    "OrbitalElements",
    "hill_radius",
]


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


class OrbitalElements(NamedTuple):
    """Osculating Keplerian elements (angles in radians)."""

    semi_major_axis: float  # [m]; negative for hyperbolic orbits
    eccentricity: float
    inclination: float
    period: float  # [s]; inf when unbound
    periapsis: float  # [m]
    apoapsis: float  # [m]; inf when unbound
    specific_energy: float  # [J/kg]

    @property
    def bound(self) -> bool:
        return self.eccentricity < 1.0


def _rotation(inclination: float, raan: float, arg_periapsis: float) -> np.ndarray:
    """Perifocal -> reference frame: Rz(raan) @ Rx(inclination) @ Rz(arg_periapsis)."""
    co, so = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inclination), math.sin(inclination)
    cw, sw = math.cos(arg_periapsis), math.sin(arg_periapsis)
    rz_o = np.array([[co, -so, 0], [so, co, 0], [0, 0, 1]])
    rx_i = np.array([[1, 0, 0], [0, ci, -si], [0, si, ci]])
    rz_w = np.array([[cw, -sw, 0], [sw, cw, 0], [0, 0, 1]])
    return rz_o @ rx_i @ rz_w


def elements_to_state(
    mu: float,
    semi_major_axis: float,
    eccentricity: float = 0.0,
    inclination: float = 0.0,
    raan: float = 0.0,
    arg_periapsis: float = 0.0,
    mean_anomaly: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Relative position [m] and velocity [m/s] of an elliptical orbit from its elements.

    Angles in radians; raan is the longitude of the ascending node. Solves Kepler's equation
    M = E - e sin E with Newton's method.
    """
    a, e = semi_major_axis, eccentricity
    if not (a > 0 and 0 <= e < 1):
        raise ValueError("elements_to_state needs a bound orbit: a > 0 and 0 <= e < 1")
    m = math.remainder(mean_anomaly, 2 * math.pi)
    ecc_anom = m if e < 0.8 else math.pi * math.copysign(1.0, m)
    for _ in range(50):
        step = (ecc_anom - e * math.sin(ecc_anom) - m) / (1 - e * math.cos(ecc_anom))
        ecc_anom -= step
        if abs(step) < 1e-15:
            break
    cos_e, sin_e = math.cos(ecc_anom), math.sin(ecc_anom)
    b = a * math.sqrt(1 - e * e)
    r_pf = np.array([a * (cos_e - e), b * sin_e, 0.0])
    n = math.sqrt(mu / a**3)  # mean motion
    edot = n / (1 - e * cos_e)
    v_pf = np.array([-a * sin_e * edot, b * cos_e * edot, 0.0])
    rot = _rotation(inclination, raan, arg_periapsis)
    return rot @ r_pf, rot @ v_pf


def orbital_elements(r, v, mu: float) -> OrbitalElements:
    """Osculating elements from relative position [m] and velocity [m/s]."""
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    rn = float(np.linalg.norm(r))
    if rn == 0.0:
        raise ValueError("orbital_elements: zero separation")
    energy = 0.5 * float(v @ v) - mu / rn
    h = np.cross(r, v)
    hn = float(np.linalg.norm(h))
    e_vec = np.cross(v, h) / mu - r / rn
    e = float(np.linalg.norm(e_vec))
    inclination = math.acos(max(-1.0, min(1.0, h[2] / hn))) if hn > 0 else 0.0
    if abs(energy) < 1e-12 * mu / rn:  # parabolic (relative to the potential energy)
        a, period, apo = math.inf, math.inf, math.inf
    else:
        a = -mu / (2 * energy)
        bound = energy < 0
        period = 2 * math.pi * math.sqrt(a**3 / mu) if bound else math.inf
        apo = a * (1 + e) if bound else math.inf
    peri = hn * hn / (mu * (1 + e))
    return OrbitalElements(a, e, inclination, period, peri, apo, energy)


def hill_radius(distance: float, mass: float, primary_mass: float) -> float:
    """Radius [m] of the region where a body's gravity dominates its primary's tides."""
    return distance * (mass / (3.0 * primary_mass)) ** (1.0 / 3.0)


def add_keplerian_orbit(
    world: World,
    around: int,
    mass: float,
    semi_major_axis: float,
    eccentricity: float = 0.0,
    inclination: float = 0.0,
    raan: float = 0.0,
    arg_periapsis: float = 0.0,
    mean_anomaly: float = 0.0,
) -> int:
    """Add a body on the Keplerian orbit given by its elements around body `around`.

    Angles in radians, in the world's reference frame (e.g. the J2000 ecliptic).
    Returns the new body's index.
    """
    if not 0 <= around < world.count:
        raise IndexError(f"no body {around} (world has {world.count})")
    mu = constants.G * (world.mass[around] + mass)
    r, v = elements_to_state(
        mu, semi_major_axis, eccentricity, inclination, raan, arg_periapsis, mean_anomaly
    )
    p0 = np.array([world.px[around], world.py_[around], world.pz[around]])
    v0 = np.array([world.vx[around], world.vy[around], world.vz[around]])
    return world.add_body(pos=tuple(p0 + r), vel=tuple(v0 + v), mass=mass)
