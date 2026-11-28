"""The viewer's overlay panels.

Left: Simulation (run controls, speed, integrator, graphics) and Bodies (list, add moon).
Right: System (time, energy budget, conservation, performance) and the selected body
(physical data, orbit, sandbox tools).

Immediate mode: draw_panels() runs every frame, reads the current state and applies whatever
the user clicked. Kept apart from Viewer so the layout is easy to change.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import TYPE_CHECKING

import numpy as np

import d3x
from d3x.orbits import hill_radius, orbital_elements

from .controller import INTEGRATORS, RATE_PRESETS, format_rate
from .overlay import GOOD, TEXT, TEXT_DIM, TITLE, WARN

if TYPE_CHECKING:
    from . import Viewer

__all__ = ["draw_panels", "format_sim_time", "format_quantity", "format_sci", "format_date"]

INTEGRATOR_LABELS = {"dopri": "DOPRI 5(4)", "rk4": "RK4", "leapfrog": "Leapfrog"}
LEFT_WIDTH = 290.0
RIGHT_WIDTH = 300.0
MARGIN = 10.0
G = d3x.constants.G
AU = d3x.constants.AU
M_EARTH = d3x.constants.M_EARTH
M_SUN = d3x.constants.M_SUN


# -- formatting --------------------------------------------------------------------------------


def format_sim_time(seconds: float) -> str:
    """Human-readable simulation time: '5.0 h', '12.3 days', '4.20 years'."""
    days = seconds / 86400.0
    if abs(days) < 2:
        return f"{seconds / 3600.0:.1f} h"
    if abs(days) < 2 * 365.25:
        return f"{days:.1f} days"
    return f"{days / 365.25:.2f} years"


def format_sci(value: float, unit: str = "", digits: int = 4) -> str:
    """Scientific notation with a superscript exponent: '-1.982·10^35 J' (see overlay)."""
    if not math.isfinite(value):
        return f"{value} {unit}".strip()
    if value == 0 or 1e-3 <= abs(value) < 1e4:
        return f"{value:.{digits}g} {unit}".strip()
    exp = math.floor(math.log10(abs(value)))
    mant = value / 10.0**exp
    if round(abs(mant), digits - 1) >= 10.0:  # rounding would print 10.0...
        mant, exp = mant / 10.0, exp + 1
    return f"{mant:.{digits - 1}f}·10^{exp} {unit}".strip()


def format_quantity(value: float, unit: str) -> str:
    """Readable magnitudes: 1.496e11 m -> '1.0000 AU', 3.8e8 m -> '384,400 km'."""
    if unit == "m":
        if abs(value) >= 0.01 * AU:
            return f"{value / AU:.4f} AU"
        if abs(value) >= 1e4:
            return f"{value / 1e3:,.0f} km"
        return f"{value:.1f} m"
    if unit == "m/s" and abs(value) >= 1e3:
        return f"{value / 1e3:.3f} km/s"
    if unit == "kg":
        return format_sci(value, "kg")
    return f"{value:.4g} {unit}"


def format_date(epoch_iso: str | None, seconds: float) -> str | None:
    """Calendar date of simulation time `seconds` after the epoch, e.g. '2003-07-14 06:12 UTC'."""
    if not epoch_iso:
        return None
    try:
        when = _dt.datetime.fromisoformat(epoch_iso) + _dt.timedelta(seconds=seconds)
    except (OverflowError, ValueError):
        return None
    return when.strftime("%Y-%m-%d %H:%M UTC")


def _drift_color(drift: float):
    if not math.isfinite(drift) or drift > 1e-3:
        return WARN
    return GOOD if drift < 1e-6 else TEXT


def _fit(text: str, ui, width: float) -> str:
    """Truncate text with '...' so it fits in width pixels."""
    if ui.font.text_width(text) <= width:
        return text
    while text and ui.font.text_width(text + "...") > width:
        text = text[:-1]
    return text + "..."


# -- panels --------------------------------------------------------------------------------------


def draw_panels(viewer: Viewer) -> None:
    _simulation_panel(viewer)
    _bodies_panel(viewer)
    _system_panel(viewer)
    _selected_panel(viewer)


def _plus_minus(p, label: str, on_minus, on_plus, on_label=None) -> None:
    """[-] [label] [+] filling the panel width."""
    with p.row():
        if p.button("-", width=28):
            on_minus()
        if p.button(label, width=p.inner_width - 2 * 28 - 8) and on_label:
            on_label()
        if p.button("+", width=28):
            on_plus()


def _simulation_panel(viewer: Viewer) -> None:
    sim, ui, r = viewer.sim, viewer.ui, viewer.renderer
    with ui.panel(MARGIN, MARGIN, LEFT_WIDTH, "Simulation") as p:
        with p.row():
            if p.button("Resume" if sim.paused else "Pause", active=sim.paused, width=80):
                sim.toggle_pause()
            if p.button("Step", enabled=sim.paused, width=60):
                sim.request_step()
            if p.button("Reset"):
                viewer.reset_simulation()

        if sim.realtime:
            p.label("Speed (simulated time per real second)", TEXT_DIM)
            _plus_minus(p, sim.speed_label(), sim.slower, sim.faster)
            with p.row(wrap=True):
                for label, rate in RATE_PRESETS:
                    if p.button(label, active=math.isclose(sim.rate, rate, rel_tol=1e-9)):
                        sim.rate = rate
            measured = sim.achieved_rate > 0  # 0 until a few real-time frames have run
            if not sim.paused and measured and sim.achieved_rate < 0.85 * sim.rate:
                p.label(f"Running at {format_rate(sim.achieved_rate)}: CPU-bound", WARN)
        else:
            _plus_minus(p, f"Speed {sim.speed_label()}", sim.slower, sim.faster)

        p.label("Integrator", TEXT_DIM)
        with p.row():
            for name in INTEGRATORS:
                if p.button(INTEGRATOR_LABELS[name], active=sim.integrator == name):
                    sim.integrator = name
        if sim.integrator == "dopri":
            # Same sense as Speed: "-" makes the number smaller (tighter, slower)
            _plus_minus(
                p,
                f"tolerance {sim.tol:.0e}",
                lambda: setattr(sim, "tol", max(sim.tol / 10.0, 1e-14)),
                lambda: setattr(sim, "tol", min(sim.tol * 10.0, 1e-3)),
                lambda: setattr(sim, "tol", 1e-9),
            )
        else:
            dt = sim.fixed_dt
            p.label(f"step <= {'frame / 16' if not dt else format_sim_time(dt)}", TEXT_DIM)

        p.label("Graphics", TITLE)
        with p.row():
            r.show_grid = p.toggle("Grid", r.show_grid)
            r.show_axes = p.toggle("Axes", r.show_axes)
            r.show_trails = p.toggle("Trails", r.show_trails)
            r.show_gizmo = p.toggle("Gizmo", r.show_gizmo)
        with p.row():
            if p.button("Clear trails"):
                viewer.trail_buffer.clear()
            if p.button("Reset view"):
                viewer.reset_view()
        # Always one status line, so panels below never jump when a message appears
        if sim.error:
            p.label(_fit(sim.error, ui, p.inner_width), WARN)
        else:
            p.label(_fit(sim.message or "Ready", ui, p.inner_width), TEXT_DIM)


def _bodies_panel(viewer: Viewer) -> None:
    sim, ui, w = viewer.sim, viewer.ui, viewer.world
    with ui.panel(MARGIN, ui.bottom + MARGIN, LEFT_WIDTH, "Bodies") as p:
        with p.row(wrap=True):
            for i in range(w.count):
                if p.button(sim.name(i), active=sim.selected == i):
                    sim.selected = None if sim.selected == i else i
        with p.row():
            host = sim.name(sim.selected) if sim.selected is not None else None
            if p.button(f"Add moon to {host}" if host else "Add planet"):
                sim.add_moon()
            if p.button("Deselect", enabled=sim.selected is not None):
                sim.selected = None
        p.label("F1/Tab hides panels, H prints keys", TEXT_DIM)


def _system_panel(viewer: Viewer) -> None:
    sim, ui, w = viewer.sim, viewer.ui, viewer.world
    s = viewer.stats
    with ui.panel(-MARGIN, MARGIN, RIGHT_WIDTH, "System") as p:
        date = format_date(viewer.epoch, w.time)
        if date:
            p.value("Date", date)
        p.value("Elapsed", format_sim_time(w.time) + ("  (paused)" if sim.paused else ""))
        p.value("Bodies", f"{w.count}  ({format_sci(s.get('mass', 0.0) / M_SUN, 'M_sun')})")
        p.label("Energy budget", TITLE)
        p.value("Kinetic", format_sci(s.get("kinetic", 0.0), "J"))
        p.value("Potential", format_sci(s.get("potential", 0.0), "J"))
        p.value("Total", format_sci(s.get("total", 0.0), "J"))
        p.value("Virial 2K/|U|", f"{s.get('virial', 0.0):.4f}")
        p.value("|L|", format_sci(s.get("angular_momentum", 0.0), "kg m^2/s"))
        drift = viewer.energy_drift
        p.value("Energy drift", format_sci(drift), _drift_color(drift))
        p.value("Collisions", str(sim.collisions_merged))
        p.label("Performance", TITLE)
        p.value("FPS", f"{viewer.fps:.0f}")
        p.value("Per frame", f"{sim.last_steps} steps, {sim.last_gravity_evaluations} evals")
        p.value("Interactions", format_sci(sim.interactions_per_second(), "/s", 3))
        p.value("Step cost", f"{sim.last_wall_ms:.3f} ms")


def _selected_panel(viewer: Viewer) -> None:
    sim, ui, w = viewer.sim, viewer.ui, viewer.world
    i = sim.selected
    with ui.panel(-MARGIN, -MARGIN, RIGHT_WIDTH, "Selected") as p:
        if i is None or i >= w.count:
            p.label("Click a body, or pick one under Bodies", TEXT_DIM)
            return
        m = float(w.mass[i])
        radius = sim.radii[i]
        pos = np.array([w.px[i], w.py_[i], w.pz[i]])
        vel = np.array([w.vx[i], w.vy[i], w.vz[i]])
        p.label(sim.name(i), TITLE)
        p.value("Mass", f"{format_sci(m, 'kg')}  ({format_sci(m / M_EARTH, 'M_E', 3)})")
        p.value("Radius", format_quantity(radius, "m"))
        if radius > 0 and m > 0:
            p.value("Surface g", f"{G * m / radius**2:.3g} m/s^2")

        j = sim.primary(i)
        dist = 0.0
        if j is not None:
            dist = math.dist((w.px[i], w.py_[i], w.pz[i]), (w.px[j], w.py_[j], w.pz[j]))
        if j is not None and dist > 0:  # coincident bodies (collisions off) have no orbit
            mj = float(w.mass[j])
            pj = np.array([w.px[j], w.py_[j], w.pz[j]])
            vj = np.array([w.vx[j], w.vy[j], w.vz[j]])
            r_rel, v_rel = pos - pj, vel - vj
            el = orbital_elements(r_rel, v_rel, G * (m + mj))
            p.label(f"Orbit around {sim.name(j)}", TITLE)
            p.value("Distance", format_quantity(dist, "m"))
            p.value("Speed", format_quantity(float(np.linalg.norm(v_rel)), "m/s"))
            if el.bound:
                p.value(
                    "a / e", f"{format_quantity(el.semi_major_axis, 'm')} / {el.eccentricity:.4f}"
                )
                p.value("Period", format_sim_time(el.period))
            else:
                p.value("Orbit", f"escaping (e = {el.eccentricity:.3f})", WARN)
            p.value("Inclination", f"{math.degrees(el.inclination):.2f}°")
            p.value("Escape speed", format_quantity(math.sqrt(2 * G * (m + mj) / dist), "m/s"))
            p.value("Hill radius", format_quantity(hill_radius(dist, m, mj), "m"))
        else:
            p.label("Dominant body (orbits the barycentre)", TEXT_DIM)

        p.label("Sandbox", TITLE)
        with p.row():
            if p.button("Add moon"):
                sim.add_moon(i)
            if p.button("Zoom to"):
                viewer.zoom_to(i)
            if p.button("Delete"):
                sim.remove(i)
                return
        with p.row():
            p.label("Mass ", TEXT_DIM)
            for label, factor in (("/10", 0.1), ("/2", 0.5), ("x2", 2.0), ("x10", 10.0)):
                if p.button(label):
                    sim.scale_mass(i, factor)
        with p.row():
            p.label("Speed", TEXT_DIM)
            for label, factor in (("-10%", 0.9), ("-1%", 0.99), ("+1%", 1.01), ("+10%", 1.1)):
                if p.button(label):
                    sim.boost(i, factor)
