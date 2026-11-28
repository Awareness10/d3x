"""d3x.orbits setup helpers."""

import math

import pytest

import d3x
from d3x.orbits import add_circular_orbit, circular_velocity, orbital_period

G = d3x.constants.G
AU = d3x.constants.AU


def test_circular_velocity_and_period():
    mu = d3x.constants.MU_SUN
    assert circular_velocity(mu, AU) == pytest.approx(29_785, rel=1e-3)
    assert orbital_period(mu, AU) / d3x.constants.DAY == pytest.approx(365.25, rel=1e-3)


def test_orbit_stays_circular_and_closes_after_one_period():
    world = d3x.World()
    sun = world.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=d3x.constants.M_SUN)
    add_circular_orbit(world, sun, radius=AU, mass=d3x.constants.M_EARTH, phase=0.7)
    world.move_to_center_of_mass()
    start = (world.px[1] - world.px[0], world.py_[1] - world.py_[0])

    period = orbital_period(G * (d3x.constants.M_SUN + d3x.constants.M_EARTH), AU)
    d3x.integrate(world, period, tol=1e-10)

    end = (world.px[1] - world.px[0], world.py_[1] - world.py_[0])
    assert math.hypot(*end) == pytest.approx(AU, rel=1e-8)
    assert math.dist(start, end) / AU < 1e-7


def test_inclination_tilts_the_orbit_plane():
    world = d3x.World()
    sun = world.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=d3x.constants.M_SUN)
    add_circular_orbit(world, sun, radius=AU, mass=0.0, phase=math.pi / 2, inclination=math.pi / 2)
    assert world.pz[1] == pytest.approx(AU)
    assert world.vx[1] == pytest.approx(-circular_velocity(d3x.constants.MU_SUN, AU))


def test_moon_orbits_its_planet_not_the_origin():
    world = d3x.World()
    sun = world.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=d3x.constants.M_SUN)
    earth = add_circular_orbit(world, sun, radius=AU, mass=d3x.constants.M_EARTH)
    moon = add_circular_orbit(world, earth, radius=384_400e3, mass=d3x.constants.M_MOON)
    assert world.px[moon] == pytest.approx(AU + 384_400e3)
    assert world.vy[moon] > world.vy[earth]


@pytest.mark.parametrize("kwargs", [{"around": 5, "radius": AU}, {"around": 0, "radius": 0.0}])
def test_bad_arguments(kwargs):
    world = d3x.World()
    world.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=1.0)
    with pytest.raises((IndexError, ValueError)):
        add_circular_orbit(world, mass=1.0, **kwargs)
