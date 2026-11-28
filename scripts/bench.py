#!/usr/bin/env python3
"""Speed and accuracy benchmark for the d3x integrators.

Accuracy is measured against the exact solution of a circular two-body orbit, so the
numbers are real errors, not differences between two integrators.

    uv run python scripts/bench.py
"""

import math
import time

import numpy as np

import d3x

G = d3x.constants.G
AU = d3x.constants.AU
YEAR = 365.25 * d3x.constants.DAY


def circular_pair(m1: float, m2: float, a: float, offset=(0.0, 0.0, 0.0), drift=(0.0, 0.0, 0.0)):
    """Two bodies on an exact circular orbit, barycentre at `offset` moving at `drift`."""
    w = d3x.World()
    mu = G * (m1 + m2)
    v = math.sqrt(mu / a)
    f1, f2 = m2 / (m1 + m2), m1 / (m1 + m2)
    ox, oy, oz = offset
    dx, dy, dz = drift
    w.add_body(pos=(ox - f1 * a, oy, oz), vel=(dx, dy - f1 * v, dz), mass=m1)
    w.add_body(pos=(ox + f2 * a, oy, oz), vel=(dx, dy + f2 * v, dz), mass=m2)
    return w, math.sqrt(mu / a**3)


def relative_error(w, a: float, omega: float, t: float) -> float:
    """|r_rel(sim) - r_rel(exact)| / a."""
    rx = w.px[1] - w.px[0]
    ry = w.py_[1] - w.py_[0]
    rz = w.pz[1] - w.pz[0]
    ex, ey = a * math.cos(omega * t), a * math.sin(omega * t)
    return math.sqrt((rx - ex) ** 2 + (ry - ey) ** 2 + rz**2) / a


def dopri_year(tol: float, offset=(0.0, 0.0, 0.0), drift=(0.0, 0.0, 0.0)):
    """Sun-Earth for one year with step_dopri54. Returns (accepted, rejected, error, seconds)."""
    w, omega = circular_pair(d3x.constants.M_SUN, d3x.constants.M_EARTH, AU, offset, drift)
    t, dt, acc, rej = 0.0, 3600.0, 0, 0
    t0 = time.perf_counter()
    while t < YEAR:
        dt = min(dt, YEAR - t)
        r = d3x.step_dopri54(w, dt, tol)
        if r.dt_used > 0:
            t += r.dt_used
            acc += 1
        else:
            rej += 1
        dt = r.dt_next
    return acc, rej, relative_error(w, AU, omega, t), time.perf_counter() - t0


def random_cluster(n: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    w = d3x.World()
    w.reserve(n)
    for p in rng.normal(scale=AU, size=(n, 3)):
        w.add_body(pos=tuple(p), vel=(0.0, 0.0, 0.0), mass=1e24)
    return w


def timeit(fn, min_time: float = 0.5) -> float:
    """Seconds per call."""
    n, t0 = 0, time.perf_counter()
    while (elapsed := time.perf_counter() - t0) < min_time:
        fn()
        n += 1
    return elapsed / n


def main() -> None:
    print("== gravity (one evaluation, O(n^2))")
    for n in (100, 1000, 3000):
        w = random_cluster(n)
        s = timeit(lambda w=w: d3x.compute_gravity(w))
        print(f"  n={n:5d}  {s * 1e3:8.3f} ms   {n * (n - 1) / 2 / s / 1e6:7.1f} M pairs/s")

    print("== RK4, inner solar system (5 bodies), 1 h steps, called from Python")
    w = d3x.World()
    w.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=d3x.constants.M_SUN)
    for au, v, m in (
        (0.387, 47870, 3.3e23),
        (0.723, 35020, 4.9e24),
        (1.0, 29780, 6e24),
        (1.524, 24070, 6.4e23),
    ):
        w.add_body(pos=(au * AU, 0, 0), vel=(0, v, 0), mass=m)
    s = timeit(lambda: d3x.step_rk4(w, 3600.0))
    print(f"  {s * 1e6:.2f} us/step")

    print("== RK4, Sun-Earth circular orbit, 1 year")
    for dt in (3600.0, 6 * 3600.0, 86400.0):
        w, omega = circular_pair(d3x.constants.M_SUN, d3x.constants.M_EARTH, AU)
        steps = round(YEAR / dt)
        for _ in range(steps):
            d3x.step_rk4(w, dt)
        print(
            f"  dt={dt / 3600:5.1f} h  steps={steps:5d}  rel. error {relative_error(w, AU, omega, steps * dt):.2e}"
        )

    print("== DOPRI54, Sun-Earth circular orbit, 1 year (step_dopri54 loop)")
    for tol in (1e-6, 1e-9, 1e-12):
        acc, rej, err, s = dopri_year(tol)
        print(
            f"  tol={tol:.0e}  accepted={acc:6d}  rejected={rej:4d}  rel. error {err:.2e}  {s * 1e3:7.1f} ms"
        )
    print("== DOPRI54, same orbit, barycentre moved 10 AU away and drifting 1 km/s (tol 1e-9)")
    acc, rej, err, s = dopri_year(1e-9, offset=(10 * AU, 0, 0), drift=(0, 1000.0, 0))
    print(f"  accepted={acc:6d}  rejected={rej:4d}  rel. error {err:.2e}  {s * 1e3:7.1f} ms")

    if not hasattr(d3x, "integrate"):  # d3x < 0.2
        return

    s = timeit(lambda: d3x.step_rk4(w, 3600.0, steps=1000)) / 1000
    print(f"== RK4 batched (steps=1000), 2 bodies: {s * 1e6:.2f} us/step")

    print("== integrate(), Sun-Earth circular orbit, 1 year")
    for tol in (1e-6, 1e-9, 1e-12):
        w, omega = circular_pair(d3x.constants.M_SUN, d3x.constants.M_EARTH, AU)
        t0 = time.perf_counter()
        st = d3x.integrate(w, YEAR, tol=tol)
        s = time.perf_counter() - t0
        print(
            f"  tol={tol:.0e}  accepted={st.accepted:6d}  rejected={st.rejected:4d}  "
            f"gravity evals={st.gravity_evaluations:6d}  rel. error "
            f"{relative_error(w, AU, omega, YEAR):.2e}  {s * 1e3:7.2f} ms"
        )

    print("== 300-body cluster, 30 days at tol 1e-9: step_dopri54 loop vs integrate()")
    w = random_cluster(300)
    t, dt, t0 = 0.0, 3600.0, time.perf_counter()
    while t < 30 * d3x.constants.DAY:
        r = d3x.step_dopri54(w, min(dt, 30 * d3x.constants.DAY - t))
        t += r.dt_used
        dt = r.dt_next
    loop = time.perf_counter() - t0
    w = random_cluster(300)
    t0 = time.perf_counter()
    d3x.integrate(w, 30 * d3x.constants.DAY, dt=3600.0)
    fsal = time.perf_counter() - t0
    print(f"  loop {loop * 1e3:.1f} ms   integrate {fsal * 1e3:.1f} ms   ({loop / fsal:.2f}x)")


if __name__ == "__main__":
    main()
