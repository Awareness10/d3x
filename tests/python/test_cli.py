"""The `d3x` command (d3x.cli): arguments and the systems it builds, without a window."""

import math
import subprocess
import sys

import pytest

import d3x
from d3x.cli import INNER, build_system, parse_args


def test_defaults_and_flags():
    args = parse_args([])
    assert (args.speed, args.integrator, args.inner, args.no_moons) == (
        "1 wk/s",
        "dopri",
        False,
        False,
    )
    args = parse_args(["--inner", "--no-moons", "-s", "1x", "--integrator", "leapfrog"])
    assert (args.speed, args.integrator, args.inner, args.no_moons) == (
        "1x",
        "leapfrog",
        True,
        True,
    )


def test_bad_speed_is_rejected():
    with pytest.raises(SystemExit):
        parse_args(["--speed", "warp 9"])


def test_version_runs_as_a_module_without_a_display():
    out = subprocess.run(
        [sys.executable, "-m", "d3x", "--version"], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == f"d3x {d3x.__version__}"


@pytest.mark.parametrize("moons", [True, False])
def test_inner_system_keeps_the_inner_bodies_at_rest(moons):
    system = build_system(moons=moons, inner=True)
    expected = [n for n in INNER if moons or n != "Moon"]
    assert system.names == expected
    assert len(system.radii) == len(system.colors) == system.world.count == len(expected)

    # Barycentric and at rest after dropping the outer planets (their momentum went with them)
    w = system.world
    p = w.momentum()
    scale = math.sqrt(w.total_mass() * 2 * w.kinetic_energy())
    assert math.hypot(p.x, p.y, p.z) < 1e-12 * scale


def test_inner_system_conserves_energy_over_a_year():
    w = build_system(moons=False, inner=True).world
    e0 = w.total_energy()
    d3x.integrate(w, 365.25 * d3x.constants.DAY, 1e-10)
    assert abs((w.total_energy() - e0) / e0) < 1e-8
