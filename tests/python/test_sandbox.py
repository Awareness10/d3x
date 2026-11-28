"""Sandbox behaviour (SimController edits, collisions, pacing) and the Solar System data."""

import math

import numpy as np
import pytest

import d3x
from d3x.orbits import elements_to_state, orbital_elements
from d3x.systems import solar_system
from d3x.viz import SimController
from d3x.viz.controller import format_rate
from d3x.viz.overlay import split_superscripts
from d3x.viz.panels import format_date, format_sci

AU = d3x.constants.AU
DAY = d3x.constants.DAY


@pytest.fixture
def sim():
    system = solar_system()
    return SimController(system.world, names=system.names, radii=system.radii)


def idx(sim, name):
    return sim.names.index(name)


def orbit_of(sim, i):
    w = sim.world
    j = sim.primary(i)
    r = np.array([w.px[i] - w.px[j], w.py_[i] - w.py_[j], w.pz[i] - w.pz[j]])
    v = np.array([w.vx[i] - w.vx[j], w.vy[i] - w.vy[j], w.vz[i] - w.vz[j]])
    return j, orbital_elements(r, v, d3x.constants.G * (w.mass[i] + w.mass[j]))


class TestSolarSystem:
    def test_bodies_and_j2000_distances(self, sim):
        w = sim.world
        assert w.count == 15

        def sun_distance(name):
            i, s = idx(sim, name), idx(sim, "Sun")
            return math.dist((w.px[i], w.py_[i], w.pz[i]), (w.px[s], w.py_[s], w.pz[s])) / AU

        assert sun_distance("Earth") == pytest.approx(0.9833, abs=2e-4)  # perihelion in January
        assert sun_distance("Jupiter") == pytest.approx(4.965, abs=0.01)
        assert sun_distance("Neptune") == pytest.approx(30.1, abs=0.1)
        assert abs(w.center_of_mass_velocity().y) < 1e-9  # barycentric frame

    def test_primaries(self, sim):
        assert sim.names[sim.primary(idx(sim, "Moon"))] == "Earth"
        assert sim.names[sim.primary(idx(sim, "Io"))] == "Jupiter"
        assert sim.names[sim.primary(idx(sim, "Titan"))] == "Saturn"
        assert sim.names[sim.primary(idx(sim, "Mars"))] == "Sun"
        assert sim.primary(idx(sim, "Sun")) is None

    def test_one_year_conserves_energy_and_keeps_earths_orbit(self, sim):
        """Measured for the Earth-Moon barycentre: Earth itself wobbles around it monthly."""
        w = sim.world
        e, mo, s = idx(sim, "Earth"), idx(sim, "Moon"), idx(sim, "Sun")

        def emb_orbit():
            m = np.array([w.mass[e], w.mass[mo]])
            r = np.array([[w.px[k], w.py_[k], w.pz[k]] for k in (e, mo)]).T @ m / m.sum()
            v = np.array([[w.vx[k], w.vy[k], w.vz[k]] for k in (e, mo)]).T @ m / m.sum()
            rs = np.array([w.px[s], w.py_[s], w.pz[s]])
            vs = np.array([w.vx[s], w.vy[s], w.vz[s]])
            mu = d3x.constants.G * (w.mass[s] + m.sum())
            return orbital_elements(r - rs, v - vs, mu)

        el0 = emb_orbit()
        e0 = w.total_energy()
        d3x.integrate(w, 365.25 * DAY, tol=1e-10)
        el1 = emb_orbit()
        assert abs(w.total_energy() / e0 - 1) < 1e-9
        assert el0.semi_major_axis / AU == pytest.approx(1.0, abs=2e-4)  # J2000 EMB: 1.0000026
        assert el1.semi_major_axis == pytest.approx(el0.semi_major_axis, rel=1e-4)
        assert el0.period / DAY == pytest.approx(365.26, abs=0.5)


class TestSandbox:
    def test_add_moon_is_bound_to_its_host(self, sim):
        jupiter = idx(sim, "Jupiter")
        new = sim.add_moon(jupiter)
        assert sim.selected == new and sim.names[new] == "Jupiter moon 1"
        j, el = orbit_of(sim, new)
        assert j == jupiter and el.bound and el.eccentricity < 0.01
        assert sim.energy_drift() < 1e-12  # the edit moved the energy reference
        sim.advance(30 * DAY)
        j, el = orbit_of(sim, new)
        assert j == jupiter and el.bound

    def test_add_planet_around_the_sun_without_selection(self, sim):
        n = sim.world.count
        new = sim.add_moon()
        assert sim.world.count == n + 1 and sim.names[new] == "Planet 1"
        assert sim.names[orbit_of(sim, new)[0]] == "Sun"

    def test_scaling_a_planets_mass_moves_its_moons(self, sim):
        earth, moon = idx(sim, "Earth"), idx(sim, "Moon")
        _, before = orbit_of(sim, moon)
        sim.scale_mass(earth, 0.5)  # Moon now too fast for a circular-ish orbit
        _, after = orbit_of(sim, moon)
        assert after.semi_major_axis > 1.5 * before.semi_major_axis
        assert sim.energy_drift() < 1e-12

    def test_boost_raises_the_orbit(self, sim):
        mars = idx(sim, "Mars")
        _, before = orbit_of(sim, mars)
        sim.boost(mars, 1.1)
        _, after = orbit_of(sim, mars)
        assert after.semi_major_axis > before.semi_major_axis * 1.2

    def test_remove_keeps_selection_on_the_same_body(self, sim):
        sim.selected = idx(sim, "Titan")
        sim.remove(idx(sim, "Mercury"))
        assert sim.names[sim.selected] == "Titan"
        assert len(sim.names) == len(sim.radii) == sim.world.count == 14
        sim.remove(sim.selected)
        assert sim.selected is None

    def test_collision_merges_conserving_mass_and_momentum(self):
        w = d3x.World()
        w.add_body(pos=(-5e6, 0, 0), vel=(1e3, 0, 0), mass=6e24)
        w.add_body(pos=(5e6, 0, 0), vel=(-3e3, 0, 0), mass=2e24)
        p0, m0 = tuple(w.momentum()), w.total_mass()
        sim = SimController(w, names=["A", "B"], radii=[3e6, 3e6])
        sim.selected = 1
        sim.advance(3600.0)  # they meet within the hour
        assert w.count == 1 and sim.names == ["A"] and sim.collisions_merged == 1
        assert sim.selected == 0  # selection follows the merged body
        assert w.total_mass() == pytest.approx(m0)
        # Total momentum is exactly 0 here; allow rounding relative to each body's momentum
        assert tuple(w.momentum()) == pytest.approx(p0, abs=1e-12 * 6e24 * 3e3)
        assert sim.radii[0] == pytest.approx(2 ** (1 / 3) * 3e6)
        assert "collided" in sim.message

    def test_merging_heat_is_not_counted_as_integration_error(self):
        w = d3x.World()
        w.add_body(pos=(-5e6, 0, 0), vel=(1e3, 0, 0), mass=6e24)
        w.add_body(pos=(5e6, 0, 0), vel=(-3e3, 0, 0), mass=2e24)
        sim = SimController(w, radii=[3e6, 3e6])
        sim.advance(3600.0)
        assert sim.energy_drift() < 1e-9


class TestPacing:
    def test_realtime_uses_wall_clock_times_rate(self, sim, monkeypatch):
        clock = [100.0]
        monkeypatch.setattr("d3x.viz.controller.time.perf_counter", lambda: clock[0])
        sim.rate = DAY
        sim.advance()  # first call: no elapsed time yet, covers 1/60 s
        t0 = sim.world.time
        clock[0] += 0.05
        sim.advance()
        assert sim.world.time - t0 == pytest.approx(0.05 * DAY)
        clock[0] += 5.0  # a long hitch is not caught up
        sim.advance()
        assert sim.world.time - t0 == pytest.approx(0.15 * DAY)

    def test_real_time_is_real_time(self, sim, monkeypatch):
        clock = [0.0]
        monkeypatch.setattr("d3x.viz.controller.time.perf_counter", lambda: clock[0])
        sim.rate = 1.0
        sim.advance()
        t0 = sim.world.time
        for _ in range(60):
            clock[0] += 1 / 60
            sim.advance()
        assert sim.world.time - t0 == pytest.approx(1.0)

    def test_faster_slower_and_labels(self, sim):
        sim.rate = 1.0
        sim.faster()
        assert sim.rate == 2.0 and sim.speed_label() == "2x"
        assert format_rate(DAY) == "1 d/s"
        assert format_rate(365.25 * DAY) == "1 yr/s"
        assert format_rate(3600.0) == "1 h/s"


class TestFormatting:
    def test_format_sci(self):
        assert format_sci(-1.982e35, "J") == "-1.982·10^35 J"
        assert format_sci(9.99999e9, "J") == "1.000·10^10 J"
        assert format_sci(12.5, "J") == "12.5 J"
        assert format_sci(3.2e-10) == "3.200·10^-10"

    def test_superscript_markup(self):
        assert split_superscripts("1.98·10^35 J") == [
            ("1.98·10", False),
            ("35", True),
            (" J", False),
        ]
        assert split_superscripts("10^-3") == [("10", False), ("-3", True)]
        assert split_superscripts("a^b") == [("a^b", False)]

    def test_format_date(self):
        assert format_date("2000-01-01T11:58:56", 365 * DAY) == "2000-12-31 11:58 UTC"
        assert format_date(None, 0.0) is None


class TestOrbitalElements:
    @pytest.mark.parametrize("e", [0.0, 0.2, 0.7, 0.95])
    def test_round_trip(self, e):
        mu = d3x.constants.MU_SUN
        r, v = elements_to_state(mu, 1.5 * AU, e, 0.3, 1.1, 2.2, 0.7)
        el = orbital_elements(r, v, mu)
        assert el.semi_major_axis == pytest.approx(1.5 * AU, rel=1e-12)
        assert el.eccentricity == pytest.approx(e, abs=1e-12)
        assert el.inclination == pytest.approx(0.3, abs=1e-12)

    def test_unbound(self):
        mu = d3x.constants.MU_SUN
        el = orbital_elements([AU, 0, 0], [0, 60e3, 0], mu)
        assert not el.bound and el.period == math.inf


def test_remove_body_binding():
    w = d3x.World()
    for k in range(3):
        w.add_body(pos=(k, 0, 0), vel=(0, 0, 0), mass=float(k + 1))
    w.remove_body(0)
    assert list(w.mass) == [2.0, 3.0]
    with pytest.raises(IndexError):
        w.remove_body(5)


class TestReviewFindings:
    @pytest.mark.parametrize("integrator", ["dopri", "rk4", "leapfrog"])
    def test_head_on_collision_merges_with_every_integrator(self, integrator):
        """Review: a minimum chunk let fixed-step integrators tunnel through each other."""
        w = d3x.World()
        w.add_body(pos=(-5e7, 0, 0), vel=(1.5e4, 0, 0), mass=5.97e24)
        w.add_body(pos=(5e7, 0, 0), vel=(-1.5e4, 0, 0), mass=5.97e24)
        w.add_body(pos=(0, 3e9, 0), vel=(0, 0, 0), mass=1e20)  # a bystander
        # Default fixed step (16 per chunk): contact-limited chunks refine it near impact,
        # where the dynamical time is ~70 s.
        sim = SimController(w, integrator=integrator, radii=[1e6, 1e6, 1e5])
        for _ in range(40):
            sim.advance(1e5)
        assert sim.collisions_merged == 1 and w.count == 2
        # Integration error through the infall, by method order (leapfrog is 2nd order)
        assert sim.energy_drift() < {"dopri": 1e-8, "rk4": 1e-6, "leapfrog": 1e-3}[integrator]
        assert abs(w.vx[0]) < 1.0  # equal and opposite: the merged body is at rest

    def test_added_moon_with_lunar_mass_orbits_its_host(self, sim):
        """Review: an added moon of exactly M_MOON was assigned the real Moon as primary."""
        earth = idx(sim, "Earth")
        new = sim.add_moon(earth, mass=d3x.constants.M_MOON)
        assert sim.primary(new) == earth

    def test_truncated_frame_reports_time_actually_advanced(self):
        w = d3x.World()
        w.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=1e20)
        w.add_body(pos=(1.0, 0, 0), vel=(0, 0, 0), mass=1e20)
        sim = SimController(w, collisions=False)
        sim.advance(1e6)
        assert sim.paused
        assert sim.last_frame_time < 1e6  # not the full frame that was requested

    def test_parabolic_orbit(self):
        el = orbital_elements([1.0, 0, 0], [0, math.sqrt(2.0), 0], 1.0)
        assert el.semi_major_axis == math.inf and not el.bound

    def test_format_sci_rounding_for_any_digit_count(self):
        assert format_sci(9.9999e9, "/s", 3) == "1.00·10^10 /s"
        assert format_sci(9.94e9, "/s", 3) == "9.94·10^9 /s"
