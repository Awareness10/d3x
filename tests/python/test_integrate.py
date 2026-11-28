"""Adaptive integration: integrate(), the DOPRI54 error norm, and step bookkeeping."""

import math

import numpy as np
import pytest

import d3x

G = d3x.constants.G
AU = d3x.constants.AU
YEAR = 365.25 * d3x.constants.DAY
M_SUN = d3x.constants.M_SUN
M_EARTH = d3x.constants.M_EARTH


def circular_pair(m1=M_SUN, m2=M_EARTH, a=AU, offset=(0.0, 0.0, 0.0), drift=(0.0, 0.0, 0.0)):
    """Exact circular two-body orbit; barycentre at `offset`, moving with velocity `drift`."""
    world = d3x.World()
    v = math.sqrt(G * (m1 + m2) / a)
    f1, f2 = m2 / (m1 + m2), m1 / (m1 + m2)
    ox, oy, oz = offset
    dx, dy, dz = drift
    world.add_body(pos=(ox - f1 * a, oy, oz), vel=(dx, dy - f1 * v, dz), mass=m1)
    world.add_body(pos=(ox + f2 * a, oy, oz), vel=(dx, dy + f2 * v, dz), mass=m2)
    omega = math.sqrt(G * (m1 + m2) / a**3)
    return world, omega


def separation_error(world, a, omega, t):
    """|r_rel - r_rel(exact)| / a for a circular_pair world."""
    r = np.array(
        [world.px[1] - world.px[0], world.py_[1] - world.py_[0], world.pz[1] - world.pz[0]]
    )
    exact = np.array([a * math.cos(omega * t), a * math.sin(omega * t), 0.0])
    return float(np.linalg.norm(r - exact) / a)


def state(world):
    return np.array(
        [world.px, world.py_, world.pz, world.vx, world.vy, world.vz], dtype=float
    ).copy()


class TestIntegrate:
    def test_lands_exactly_on_the_requested_time(self):
        world, _ = circular_pair()
        world.time = 123.0
        d3x.integrate(world, 1000.0 * d3x.constants.DAY)
        assert world.time == 123.0 + 1000.0 * d3x.constants.DAY

    def test_matches_the_exact_orbit(self):
        world, omega = circular_pair()
        stats = d3x.integrate(world, YEAR, tol=1e-9)
        assert separation_error(world, AU, omega, YEAR) < 1e-7
        # Guards the step-size controller: about 110 steps today; a broken error norm
        # (e.g. a wrong coefficient) needs thousands.
        assert stats.accepted < 200

    def test_tighter_tolerance_is_more_accurate(self):
        errors = []
        for tol in (1e-6, 1e-9, 1e-12):
            world, omega = circular_pair()
            d3x.integrate(world, YEAR, tol=tol)
            errors.append(separation_error(world, AU, omega, YEAR))
        assert errors[0] > errors[1] > errors[2]

    def test_reuses_the_last_stage_fsal(self):
        """One evaluation up front, then 6 per attempt instead of 7."""
        world, _ = circular_pair()
        stats = d3x.integrate(world, YEAR, tol=1e-9)
        assert stats.gravity_evaluations == 1 + 6 * (stats.accepted + stats.rejected)

    def test_same_result_as_a_step_dopri54_loop(self):
        world_a, _ = circular_pair()
        world_b, _ = circular_pair()
        dt = 3600.0
        stats = d3x.integrate(world_a, 30 * d3x.constants.DAY, dt=dt)
        t, end, accepted = 0.0, 30 * d3x.constants.DAY, 0
        while t < end:
            last = dt >= end - t
            h = end - t if last else dt
            r = d3x.step_dopri54(world_b, h)
            if r.accepted:
                accepted += 1
                t = end if last else t + h
                dt = max(dt, r.dt_next) if last else r.dt_next
            else:
                dt = r.dt_next
        assert stats.accepted == accepted
        np.testing.assert_allclose(state(world_a), state(world_b), rtol=1e-12, atol=1e-6)

    def test_fsal_survives_rejected_steps(self):
        """A far too large first step forces rejections; FSAL must still match a plain loop."""
        world_a, omega = circular_pair()
        world_b, _ = circular_pair()
        dt, end = 10 * d3x.constants.DAY, 200 * d3x.constants.DAY
        stats = d3x.integrate(world_a, end, tol=1e-10, dt=dt)
        assert stats.rejected > 0
        t = 0.0
        while t < end:
            last = dt >= end - t
            h = end - t if last else dt
            r = d3x.step_dopri54(world_b, h, tol=1e-10)
            if r.accepted:
                t = end if last else t + h
                dt = max(dt, r.dt_next) if last else r.dt_next
            else:
                dt = r.dt_next
        np.testing.assert_array_equal(state(world_a), state(world_b))
        assert separation_error(world_a, AU, omega, end) < 1e-8

    def test_backward_step_counts_as_accepted(self):
        world, _ = circular_pair()
        r = d3x.step_dopri54(world, -3600.0)
        assert r.accepted and r.dt_used == -3600.0 and world.time == -3600.0

    def test_dt_next_continues_where_the_last_call_left_off(self):
        world, omega = circular_pair()
        stats = d3x.integrate(world, YEAR / 2)
        assert stats.dt_next > 0
        stats2 = d3x.integrate(world, YEAR / 2, dt=stats.dt_next)
        assert stats2.rejected == 0
        assert separation_error(world, AU, omega, YEAR) < 1e-7

    def test_zero_duration_is_a_no_op(self):
        world, _ = circular_pair()
        before = state(world)
        stats = d3x.integrate(world, 0.0)
        assert stats.accepted == 0 and stats.gravity_evaluations == 0
        np.testing.assert_array_equal(state(world), before)

    def test_empty_world_just_advances_time(self):
        world = d3x.World()
        d3x.integrate(world, 10.0)
        assert world.time == 10.0

    @pytest.mark.parametrize(
        "kwargs",
        [{"duration": -1.0}, {"duration": math.inf}, {"duration": 1.0, "tol": 0.0}],
    )
    def test_rejects_bad_arguments(self, kwargs):
        world, _ = circular_pair()
        with pytest.raises(ValueError):
            d3x.integrate(world, **kwargs)

    def test_collision_raises_instead_of_hanging(self):
        world = d3x.World()
        world.add_body(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1e20)
        world.add_body(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1e20)
        with pytest.raises(RuntimeError, match="underflow"):
            d3x.integrate(world, 10.0)


class TestErrorNorm:
    def test_independent_of_origin_and_frame_velocity(self):
        """Moving the whole system or giving it a common velocity is the same physics."""
        here, _ = circular_pair()
        there, _ = circular_pair(offset=(10 * AU, -3 * AU, 2 * AU), drift=(1e3, 5e4, -2e3))
        for dt in (3600.0, 36000.0):
            a = d3x.step_dopri54(here, dt, 1.0).error_estimate
            b = d3x.step_dopri54(there, dt, 1.0).error_estimate
            assert b == pytest.approx(a, rel=1e-6)

    def test_nan_error_is_rejected(self):
        world = d3x.World()
        world.add_body(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1e20)
        world.add_body(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1e20)
        before = state(world)
        r = d3x.step_dopri54(world, 1.0)
        assert not r.accepted
        assert r.dt_next < 1.0
        np.testing.assert_array_equal(state(world), before)

    def test_single_body_moves_without_error(self):
        world = d3x.World()
        world.add_body(pos=(1e12, 0.0, 0.0), vel=(3e4, 1e3, 0.0), mass=M_SUN)
        r = d3x.step_dopri54(world, 1e6)
        assert r.accepted
        assert world.px[0] == pytest.approx(1e12 + 3e10)


class TestRejectedStep:
    def test_restores_state_and_matching_accelerations(self):
        world, _ = circular_pair()
        before = state(world)
        r = d3x.step_dopri54(world, 1e7, tol=1e-15)
        assert not r.accepted
        assert world.accelerations_valid  # check before state() reads the position views
        stored = np.array([world.ax, world.ay, world.az]).copy()
        np.testing.assert_array_equal(state(world), before)
        d3x.compute_gravity(world)
        np.testing.assert_allclose(stored, np.array([world.ax, world.ay, world.az]), rtol=1e-14)
