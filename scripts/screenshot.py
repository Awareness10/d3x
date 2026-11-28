#!/usr/bin/env python3
"""Render the README screenshots headlessly with the real viewer code (OffscreenViewer).

    uv run python scripts/screenshot.py          # writes docs/images/*.png

Needs an OpenGL driver with EGL (any desktop GPU driver or Mesa); no window is opened.
"""

from pathlib import Path

import d3x
from d3x.systems import solar_system
from d3x.viz import OffscreenViewer

OUT = Path(__file__).parents[1] / "docs" / "images"
DAY = d3x.constants.DAY


def viewer(system, **kw) -> OffscreenViewer:
    return OffscreenViewer(
        system.world,
        names=system.names,
        radii=system.radii,
        colors=system.colors,
        epoch=system.epoch,
        **kw,
    )


def finish(v: OffscreenViewer, rate: float, path: Path) -> None:
    """Show the real-time speed the interactive viewer would (advance() here is per frame)."""
    v.sim.realtime = True
    v.sim.rate = rate
    v.save(path)


def inner_system(path: Path) -> None:
    """Inner planets after ~400 days, Earth selected."""
    system = solar_system()
    v = viewer(system, trail_length=900)
    v.sim.selected = system.names.index("Earth")
    v.camera.focus((0.0, 0.0, 0.0), distance=1.1)
    v.camera.distance = 1.1
    for _ in range(400):
        v.advance(DAY)
        v.render()
    finish(v, 7 * DAY, path)


def jupiter_sandbox(path: Path) -> None:
    """Jupiter's moons, perturbed: an added moon and a 20x heavier Io."""
    system = solar_system()
    v = viewer(system, trail_length=1200)
    jupiter = system.names.index("Jupiter")
    v.zoom_to(jupiter, instant=True)
    v.sim.add_moon(jupiter)
    v.sim.scale_mass(system.names.index("Io"), 20.0)
    v.sim.selected = jupiter  # follow Jupiter, not the new moon
    for _ in range(240):
        v.advance(DAY / 8)
        v.render()
    finish(v, DAY, path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("solar-system.png", inner_system), ("jupiter-sandbox.png", jupiter_sandbox)):
        fn(OUT / name)
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
