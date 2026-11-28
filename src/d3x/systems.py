"""Ready-made systems with names and physical radii, e.g. the Solar System at J2000.

from d3x.systems import solar_system
system = solar_system()
d3x.integrate(system.world, d3x.constants.YEAR)
print(system.names)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from d3x._core import World, constants
from d3x.orbits import elements_to_state

__all__ = ["System", "solar_system", "J2000_UTC"]

# Epoch of the planetary elements below: J2000.0 = 2000-01-01 12:00 TT (11:58:56 UTC)
J2000_UTC = "2000-01-01T11:58:56"

_G = constants.G
_KM = 1e3
_DEG = math.pi / 180.0


@dataclass
class System:
    """A World plus per-body metadata (kept in index order)."""

    world: World
    names: list[str] = field(default_factory=list)
    radii: list[float] = field(default_factory=list)  # physical radius [m]
    colors: list[tuple[float, float, float]] = field(default_factory=list)  # display RGB, 0-1
    epoch: str | None = None  # calendar date of world.time == 0 (UTC, ISO 8601)


# GM [km³/s²] (JPL DE430 / satellite ephemerides) and mean radius [km]
# Display colours (approximate true colour, brightened for a dark background)
_COLORS = {
    "Sun": (1.00, 0.80, 0.35),
    "Mercury": (0.62, 0.60, 0.58),
    "Venus": (0.93, 0.84, 0.62),
    "Earth": (0.35, 0.58, 0.95),
    "Moon": (0.72, 0.72, 0.74),
    "Mars": (0.90, 0.45, 0.30),
    "Jupiter": (0.85, 0.70, 0.52),
    "Saturn": (0.92, 0.82, 0.55),
    "Uranus": (0.55, 0.85, 0.88),
    "Neptune": (0.35, 0.50, 0.95),
    "Io": (0.95, 0.88, 0.45),
    "Europa": (0.85, 0.80, 0.70),
    "Ganymede": (0.65, 0.62, 0.58),
    "Callisto": (0.55, 0.50, 0.45),
    "Titan": (0.90, 0.70, 0.40),
}

_BODIES = {
    "Sun": (132712440041.9394, 695700.0),
    "Mercury": (22031.86855, 2439.4),
    "Venus": (324858.592, 6051.8),
    "Earth": (398600.435436, 6371.0),
    "Moon": (4902.800066, 1737.4),
    "Mars": (42828.375214, 3389.5),
    "Jupiter": (126712764.1, 69911.0),
    "Saturn": (37940585.2, 58232.0),
    "Uranus": (5794556.4, 25362.0),
    "Neptune": (6836527.1, 24622.0),
    "Io": (5959.916, 1821.6),
    "Europa": (3202.739, 1560.8),
    "Ganymede": (9887.834, 2634.1),
    "Callisto": (7179.289, 2410.3),
    "Titan": (8978.14, 2574.7),
}

# J2000 mean ecliptic elements (E. M. Standish, JPL "Keplerian Elements for Approximate
# Positions of the Major Planets", 1800-2050 table): a [AU], e, I, L, long. perihelion, node [deg]
_PLANETS = {
    "Mercury": (0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593),
    "Venus": (0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255),
    "EMB": (1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0),
    "Mars": (1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891),
    "Jupiter": (5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909),
    "Saturn": (9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448),
    "Uranus": (19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503),
    "Neptune": (30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574),
}

# Moons: a [km], e, inclination and node [deg] relative to the ecliptic (approximately the
# parent's equatorial plane), mean anomaly [deg]. Sizes and shapes are real; the starting
# phases of the giant planets' moons are illustrative, not an ephemeris.
_MOONS = {
    "Moon": ("Earth", 384400.0, 0.0549, 5.145, 125.08, 318.15, 135.27),
    "Io": ("Jupiter", 421700.0, 0.0041, 2.2, 337.0, 0.0, 0.0),
    "Europa": ("Jupiter", 671034.0, 0.0094, 2.7, 337.0, 0.0, 90.0),
    "Ganymede": ("Jupiter", 1070412.0, 0.0013, 2.4, 337.0, 0.0, 200.0),
    "Callisto": ("Jupiter", 1882709.0, 0.0074, 2.0, 337.0, 0.0, 300.0),
    "Titan": ("Saturn", 1221870.0, 0.0288, 27.5, 169.5, 0.0, 45.0),
}


def _mass(name: str) -> float:
    return _BODIES[name][0] * _KM**3 / _G


def _planet_state(mu: float, elements) -> tuple[np.ndarray, np.ndarray]:
    a, e, inc, mean_long, long_peri, node = elements
    return elements_to_state(
        mu,
        a * constants.AU,
        e,
        inc * _DEG,
        node * _DEG,
        (long_peri - node) * _DEG,  # argument of periapsis = varpi - Omega
        (mean_long - long_peri) * _DEG,  # mean anomaly = L - varpi
    )


def solar_system(moons: bool = True) -> System:
    """The Sun, eight planets and (optionally) the major moons at J2000, barycentric frame.

    Positions in the J2000 ecliptic frame (x towards the vernal equinox, z towards the
    ecliptic north pole). Planet orbits are osculating two-body orbits around the Sun from
    the mean J2000 elements, good to a few thousand km to start with; the simulation then
    adds the planets' mutual perturbations. With ``moons=False`` Earth sits on the Earth-Moon
    barycentre orbit (about 4,700 km from where Earth really is).
    """
    world = World()
    names: list[str] = []
    radii: list[float] = []
    colors: list[tuple[float, float, float]] = []

    def add(name: str, pos, vel) -> int:
        names.append(name)
        radii.append(_BODIES[name][1] * _KM)
        colors.append(_COLORS[name])
        return world.add_body(pos=tuple(pos), vel=tuple(vel), mass=_mass(name))

    zero = np.zeros(3)
    add("Sun", zero, zero)
    m_sun = _mass("Sun")
    index = {}
    for name, elements in _PLANETS.items():
        if name == "EMB":
            # Earth-Moon barycentre on the EMB orbit, then Earth and Moon around it
            m_e, m_m = _mass("Earth"), _mass("Moon")
            r_b, v_b = _planet_state(_G * (m_sun + m_e + m_m), elements)
            if moons:
                _, a, e, inc, node, argp, mean = _MOONS["Moon"]
                r_rel, v_rel = elements_to_state(
                    _G * (m_e + m_m), a * _KM, e, inc * _DEG, node * _DEG, argp * _DEG,
                    mean * _DEG,
                )  # fmt: skip
                f_e, f_m = m_m / (m_e + m_m), m_e / (m_e + m_m)
                index["Earth"] = add("Earth", r_b - f_e * r_rel, v_b - f_e * v_rel)
                add("Moon", r_b + f_m * r_rel, v_b + f_m * v_rel)
            else:
                index["Earth"] = add("Earth", r_b, v_b)
            continue
        r, v = _planet_state(_G * (m_sun + _mass(name)), elements)
        index[name] = add(name, r, v)

    if moons:
        for name, (parent, a, e, inc, node, argp, mean) in _MOONS.items():
            if name == "Moon":
                continue
            p = index[parent]
            mu = _G * (world.mass[p] + _mass(name))
            r, v = elements_to_state(
                mu, a * _KM, e, inc * _DEG, node * _DEG, argp * _DEG, mean * _DEG
            )
            p0 = np.array([world.px[p], world.py_[p], world.pz[p]])
            v0 = np.array([world.vx[p], world.vy[p], world.vz[p]])
            add(name, p0 + r, v0 + v)

    world.move_to_center_of_mass()
    return System(world=world, names=names, radii=radii, colors=colors, epoch=J2000_UTC)
