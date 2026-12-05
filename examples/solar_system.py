#!/usr/bin/env python3
"""The Solar System at J2000 as an interactive physics sandbox.

Sun, eight planets (real J2000 orbital elements) and the major moons (Moon, Io, Europa,
Ganymede, Callisto, Titan). The installed `d3x` command runs the same thing; the code
lives in d3x/cli.py.

    uv run python examples/solar_system.py              # 1 week per second
    uv run python examples/solar_system.py --speed 1x   # real time
    uv run python examples/solar_system.py --no-moons --speed "1 yr/s"
    uv run python examples/solar_system.py --inner      # Sun to Mars only
"""

import d3x
from d3x.cli import main, parse_args  # noqa: F401  (parse_args: README command test)
from d3x.systems import solar_system


def build_world() -> d3x.World:
    """The world without a window (used by tests)."""
    return solar_system().world


if __name__ == "__main__":
    raise SystemExit(main())
