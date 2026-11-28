"""Regression test: DOPRI54 error estimate must scale like dt^5, not dt.

The 4th-order weight set bhat1..bhat7 must sum to 1, so the difference
coefficients e1..e7 = b1..b7 - bhat1..bhat7 must sum to exactly 0.
With e1 = 71/57600 they do; with 77/57600 they sum to 1/9600, leaving a
residual term that scales linearly with dt.
"""

import d3x


def _error_estimate(dt: float) -> float:
    world = d3x.World()
    world.add_body(
        pos=(0.0, 0.0, 0.0),
        vel=(0.0, 0.0, 0.0),
        mass=d3x.constants.M_SUN,
    )
    world.add_body(
        pos=(d3x.constants.AU, 0.0, 0.0),
        vel=(0.0, 29780.0, 0.0),
        mass=5.97e24,
    )
    result = d3x.step_dopri54(world, dt, 1.0)
    assert result.dt_used > 0.0, "step was rejected; tolerance is too tight"
    return result.error_estimate


def test_error_estimate_scales_like_dt_5():
    # dt = 1 h sits in the clean dt^5 regime for this system (measured ratio
    # 31.99). Above ~4 h the Sun's term dominates: it sits at the origin, where
    # the max(1, |r|) error scale makes its error absolute, and the slope drops
    # to ~3. With e1 = 77/57600 the ratio is ~2 at every dt.
    dt = 3600.0
    err_full = _error_estimate(dt)
    err_half = _error_estimate(dt / 2.0)
    assert err_full / err_half > 16.0, (
        f"error estimate ratio {err_full / err_half:.3f} not consistent "
        f"with dt^5 scaling (err_full={err_full!r}, err_half={err_half!r})"
    )
