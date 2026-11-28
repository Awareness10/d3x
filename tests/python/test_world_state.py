"""World bookkeeping: cached accelerations, multi-step calls, frames, softening, validation."""

import math

import numpy as np
import pytest

import d3x

AU = d3x.constants.AU
M_SUN = d3x.constants.M_SUN
M_EARTH = d3x.constants.M_EARTH


def sun_earth():
    world = d3x.World()
    world.add_body(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=M_SUN)
    world.add_body(pos=(AU, 0.0, 0.0), vel=(0.0, 29780.0, 0.0), mass=M_EARTH)
    return world


def state(world):
    return np.array(
        [world.px, world.py_, world.pz, world.vx, world.vy, world.vz], dtype=float
    ).copy()


def accelerations(world):
    return np.array([world.ax, world.ay, world.az]).copy()


class TestAccelerationCache:
    def test_flag_follows_what_happened_to_the_world(self):
        world = sun_earth()
        assert not world.accelerations_valid  # add_body
        d3x.compute_gravity(world)
        assert world.accelerations_valid
        _ = world.px  # writable position view: might be written to
        assert not world.accelerations_valid
        d3x.step_dopri54(world, 3600.0)
        assert world.accelerations_valid
        _ = world.vx  # velocity views do not affect gravity
        assert world.accelerations_valid
        d3x.step_rk4(world, 3600.0)
        assert not world.accelerations_valid  # RK4 leaves its last trial-stage accelerations
        d3x.step_leapfrog(world, 3600.0)
        assert world.accelerations_valid
        world.softening = 1e3
        assert not world.accelerations_valid

    def test_acceleration_views_are_read_only(self):
        world = sun_earth()
        d3x.compute_gravity(world)
        with pytest.raises(ValueError):
            world.ax[0] = 1.0

    def test_accelerations_point_at_the_sun(self):
        world = sun_earth()
        d3x.compute_gravity(world)
        expected = d3x.constants.G * M_SUN / AU**2
        assert world.ax[1] == pytest.approx(-expected, rel=1e-12)

    def test_leapfrog_without_compute_gravity_first(self):
        """It used to kick with zero accelerations after add_body; now it computes them."""
        a = sun_earth()
        b = sun_earth()
        d3x.compute_gravity(b)
        d3x.step_leapfrog(a, 3600.0)
        d3x.step_leapfrog(b, 3600.0)
        np.testing.assert_array_equal(state(a), state(b))

    def test_leapfrog_after_rk4_uses_fresh_accelerations(self):
        a = sun_earth()
        b = sun_earth()
        d3x.step_rk4(a, 3600.0)
        d3x.step_rk4(b, 3600.0)
        d3x.compute_gravity(b)
        d3x.step_leapfrog(a, 3600.0)
        d3x.step_leapfrog(b, 3600.0)
        np.testing.assert_array_equal(state(a), state(b))

    def test_writes_through_a_view_kept_from_before_are_seen_by_leapfrog(self):
        """Review finding: the flag cannot see writes through a view fetched earlier."""
        a = sun_earth()
        b = sun_earth()
        kept = a.px  # fetched before the steps
        d3x.step_leapfrog(a, 3600.0)
        d3x.step_leapfrog(b, 3600.0)
        assert a.accelerations_valid  # the library believes they are current...
        kept[1] = 1.1 * AU  # ...but this write is invisible to it
        b.px[1] = 1.1 * AU
        d3x.step_leapfrog(a, 3600.0)
        d3x.compute_gravity(b)
        d3x.step_leapfrog(b, 3600.0)
        np.testing.assert_array_equal(state(a), state(b))

    def test_writes_through_position_views_are_seen_by_leapfrog(self):
        a = sun_earth()
        b = sun_earth()
        d3x.compute_gravity(a)
        a.px[1] = 1.1 * AU  # moves Earth after accelerations were computed
        b.px[1] = 1.1 * AU
        d3x.step_leapfrog(a, 3600.0)
        d3x.compute_gravity(b)
        d3x.step_leapfrog(b, 3600.0)
        np.testing.assert_array_equal(state(a), state(b))


class TestMultiStep:
    @pytest.mark.parametrize("step", [d3x.step_rk4, d3x.step_leapfrog])
    def test_steps_argument_equals_repeated_calls(self, step):
        a = sun_earth()
        b = sun_earth()
        step(a, 3600.0, steps=50)
        for _ in range(50):
            step(b, 3600.0)
        np.testing.assert_array_equal(state(a), state(b))
        assert a.time == pytest.approx(50 * 3600.0)
        assert a.time == pytest.approx(b.time)


class TestBarycentre:
    def test_move_to_center_of_mass(self):
        world = sun_earth()
        world.move_to_center_of_mass()
        com = world.center_of_mass()
        p = world.momentum()
        assert abs(com.x) < 1e-3 and abs(com.y) < 1e-3
        assert math.hypot(p.x, p.y, p.z) < 1e-6 * M_EARTH * 29780.0

    def test_system_without_it_drifts(self):
        world = sun_earth()
        v = world.center_of_mass_velocity()
        assert v.y == pytest.approx(29780.0 * M_EARTH / (M_SUN + M_EARTH))

    def test_massless_bodies_use_plain_average(self):
        world = d3x.World()
        world.add_body(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.0)
        world.add_body(pos=(2.0, 0.0, 0.0), vel=(0.0, 4.0, 0.0), mass=0.0)
        assert tuple(world.center_of_mass()) == (1.0, 0.0, 0.0)
        assert tuple(world.center_of_mass_velocity()) == (0.0, 2.0, 0.0)
        assert world.total_mass() == 0.0


class TestSoftening:
    def test_integrators_and_energy_use_world_softening(self):
        """A head-on close pass: with softening the energy (softened potential) is conserved."""
        world = d3x.World()
        world.softening = 1e5
        world.add_body(pos=(-1e6, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1e22)
        world.add_body(pos=(1e6, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1e22)
        e0 = world.total_energy()
        d3x.integrate(world, 2000.0, tol=1e-10)  # falls through the centre and out again
        assert world.total_energy() == pytest.approx(e0, rel=1e-6)

    def test_softened_potential_formula(self):
        world = d3x.World()
        world.softening = 3.0
        world.add_body(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1e10)
        world.add_body(pos=(4.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1e10)
        assert world.potential_energy() == pytest.approx(-d3x.constants.G * 1e20 / 5.0)

    def test_explicit_softening_does_not_mark_accelerations_valid(self):
        world = sun_earth()
        d3x.compute_gravity(world, 1e3)
        assert not world.accelerations_valid

    @pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
    def test_rejects_bad_values(self, bad):
        with pytest.raises(ValueError):
            d3x.World().softening = bad


class TestValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"pos": (0, 0, 0), "vel": (0, 0, 0), "mass": -1.0},
            {"pos": (0, 0, 0), "vel": (0, 0, 0), "mass": math.nan},
            {"pos": (math.nan, 0, 0), "vel": (0, 0, 0), "mass": 1.0},
            {"pos": (0, 0, 0), "vel": (0, math.inf, 0), "mass": 1.0},
        ],
    )
    def test_add_body_rejects_bad_values(self, kwargs):
        world = d3x.World()
        with pytest.raises(ValueError):
            world.add_body(**kwargs)
        assert world.count == 0

    def test_step_dopri54_rejects_bad_tolerance(self):
        with pytest.raises(ValueError):
            d3x.step_dopri54(sun_earth(), 1.0, tol=0.0)


class TestRepr:
    def test_reprs_show_small_numbers(self):
        r = d3x.step_dopri54(sun_earth(), 3600.0)
        assert "e-" in repr(r)  # error estimates are tiny; %f used to print 0.000000
        assert repr(d3x.Vec3(1.5, 0, 2e-9)) == "Vec3(1.5, 0, 2e-09)"
        assert repr(sun_earth()) == "World(count=2, time=0)"
