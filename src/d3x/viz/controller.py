"""Simulation control for interactive viewing and sandbox play.

Pure Python (no OpenGL), so it can be used and tested without a window. The Viewer owns one
as ``viewer.sim``; overlay buttons and keyboard shortcuts call its methods.

It handles:
- pacing: real-time rates (``rate`` simulated seconds per real second, 1.0 = real time), or a
  fixed amount of simulated time per frame;
- integrator choice and tolerance;
- body metadata (names, physical radii) kept in step with the World;
- sandbox edits: add a moon, scale a mass, push a body, delete it; collisions merge bodies;
- energy bookkeeping that tells integration error apart from your edits and collisions;
- reset to the starting state, even after bodies were added or removed.
"""

from __future__ import annotations

import functools
import math
import random
import time
from dataclasses import dataclass

import numpy as np

import d3x
from d3x.orbits import add_circular_orbit, hill_radius

__all__ = [
    "SimController",
    "INTEGRATORS",
    "TIME_SCALE_LIMITS",
    "RATE_PRESETS",
    "RATE_LIMITS",
    "format_rate",
    "radius_from_mass",
]

INTEGRATORS = ("dopri", "rk4", "leapfrog")
TIME_SCALE_LIMITS = (1.0 / 64.0, 1024.0)

_DAY = 86400.0
# (label, simulated seconds per real second)
RATE_PRESETS = (
    ("1x", 1.0),
    ("1 h/s", 3600.0),
    ("1 d/s", _DAY),
    ("1 wk/s", 7 * _DAY),
    ("1 mo/s", 30.4375 * _DAY),
    ("1 yr/s", 365.25 * _DAY),
)
RATE_LIMITS = (1.0 / 16.0, 10 * 365.25 * _DAY)
MAX_FRAME_WALL_TIME = 0.1  # [s] longer gaps (window dragged, debugger) are not caught up
CONTACT_TOLERANCE = 1e-6  # spheres closer than (1 + this) x touching count as touching
MAX_CHUNKS_PER_FRAME = 10_000  # collision sub-steps per frame before giving up on exactness

_DENSITY_ROCK = 3000.0  # [kg/m³] for radii of bodies added without one
_STATE = ("px", "py_", "pz", "vx", "vy", "vz", "mass")


@dataclass
class _Snapshot:
    arrays: dict[str, np.ndarray]
    time: float
    softening: float
    names: list[str]
    radii: list[float]
    colors: list


def radius_from_mass(mass: float, density: float = _DENSITY_ROCK) -> float:
    """Radius [m] of a uniform sphere of this mass and density."""
    return (3.0 * mass / (4.0 * math.pi * density)) ** (1.0 / 3.0) if mass > 0 else 1.0


def format_rate(rate: float) -> str:
    """Simulated time per real second: '1x', '60x', '1 h/s', '2.5 d/s', '1 yr/s'."""
    for unit, seconds in (("yr", 365.25 * _DAY), ("d", _DAY), ("h", 3600.0)):
        if rate >= seconds * 0.999:
            return f"{rate / seconds:.3g} {unit}/s"
    return f"{rate:.3g}x"


class SimController:
    """Steps a World once per frame and keeps the bookkeeping a UI wants to show.

    Args:
        world: The World to advance.
        integrator: "dopri" (adaptive ``integrate``, accurate to ``tol``), "rk4" or
            "leapfrog" (fixed steps no longer than ``fixed_dt``).
        tol: Tolerance for "dopri".
        fixed_dt: Largest step for "rk4"/"leapfrog" [s]; each frame takes the fewest equal
            steps no longer than this that cover it exactly. None uses 16 steps per frame.
        names: Body names in index order (missing ones are shown as "Body N").
        radii: Physical radii [m] for collisions (missing ones are derived from the mass).
        rate: Initial real-time rate, simulated seconds per real second.
        collisions: Merge bodies whose spheres overlap (conserving mass and momentum).
    """

    def __init__(
        self,
        world: d3x.World,
        integrator: str = "dopri",
        tol: float = 1e-9,
        fixed_dt: float | None = None,
        names: list[str] | None = None,
        radii: list[float] | None = None,
        colors: list | None = None,
        rate: float = _DAY,
        collisions: bool = True,
    ):
        self.world = world
        self.tol = tol
        self.fixed_dt = fixed_dt
        self.collisions = collisions
        self.paused = False
        self.error: str | None = None  # last integration failure, shown by the UI
        self.message: str | None = None  # last sandbox event ("Moon merged into Earth")
        self.selected: int | None = None

        self.names = list(names or [])
        self.radii = list(radii or [])
        self.colors: list = list(colors or [])  # display RGB per body; None = palette
        self.version = 0  # bumped whenever bodies are added, removed, merged or reset
        self._sync_metadata()

        # Stats of the last advanced frame
        self.last_steps = 0
        self.last_gravity_evaluations = 0
        self.last_wall_ms = 0.0
        self.last_frame_time = 0.0  # simulated seconds advanced in the last frame
        self.achieved_rate = 0.0  # smoothed simulated seconds per real second
        self.collisions_merged = 0

        self._integrator = "dopri"
        self.integrator = integrator
        self._time_scale = 1.0
        self._rate = 1.0
        self.rate = rate
        self.realtime = True  # set by the last advance() call
        self._step_requested = False
        self._dt_next: float | None = None
        self._last_wall: float | None = None
        self.snapshot()

    # -- settings ------------------------------------------------------------------------------

    @property
    def integrator(self) -> str:
        return self._integrator

    @integrator.setter
    def integrator(self, name: str) -> None:
        if name not in INTEGRATORS:
            raise ValueError(f"integrator must be one of {INTEGRATORS}, got {name!r}")
        self._integrator = name
        self._dt_next = None

    @property
    def time_scale(self) -> float:
        """Multiplier on fixed per-frame simulated time (advance(seconds_per_frame))."""
        return self._time_scale

    @time_scale.setter
    def time_scale(self, value: float) -> None:
        lo, hi = TIME_SCALE_LIMITS
        self._time_scale = min(max(float(value), lo), hi)

    @property
    def rate(self) -> float:
        """Simulated seconds per real second in real-time mode (1.0 = real time)."""
        return self._rate

    @rate.setter
    def rate(self, value: float) -> None:
        lo, hi = RATE_LIMITS
        self._rate = min(max(float(value), lo), hi)

    def faster(self) -> None:
        """Double the speed (real-time rate or time scale, whichever is in use)."""
        if self.realtime:
            self.rate *= 2.0
        else:
            self.time_scale *= 2.0

    def slower(self) -> None:
        if self.realtime:
            self.rate /= 2.0
        else:
            self.time_scale /= 2.0

    def speed_label(self) -> str:
        return format_rate(self._rate) if self.realtime else f"x{self._time_scale:g}"

    # -- bodies --------------------------------------------------------------------------------

    def _sync_metadata(self) -> None:
        n = self.world.count
        while len(self.names) < n:
            self.names.append(f"Body {len(self.names) + 1}")
        while len(self.radii) < n:
            self.radii.append(radius_from_mass(float(self.world.mass[len(self.radii)])))
        while len(self.colors) < n:
            self.colors.append(None)
        del self.names[n:]
        del self.radii[n:]
        del self.colors[n:]

    def name(self, i: int) -> str:
        return self.names[i] if 0 <= i < len(self.names) else f"Body {i + 1}"

    def _state(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        w = self.world
        return (
            np.array([w.px[i], w.py_[i], w.pz[i]]),
            np.array([w.vx[i], w.vy[i], w.vz[i]]),
        )

    def primary(self, i: int) -> int | None:
        """What body i orbits: the nearest heavier body it is gravitationally bound to.

        "Strongest pull" would be wrong: the Sun pulls on the Moon about twice as hard as
        Earth does, yet the Moon orbits Earth. Falls back to the strongest pull when i is not
        bound to anything heavier; None for the most massive body.
        """
        w = self.world
        if not 0 <= i < w.count:
            return None
        m = np.asarray(w.mass, dtype=float)
        pos = np.column_stack([w.px, w.py_, w.pz])
        vel = np.column_stack([w.vx, w.vy, w.vz])
        d2 = np.sum((pos - pos[i]) ** 2, axis=1)
        # Relative margin: a moon added with M_MOON must not "orbit" the real Moon, whose mass
        # equals it up to rounding.
        heavier = (m > m[i] * (1.0 + 1e-9)) & (d2 > 0)
        if not heavier.any():
            return None
        d = np.sqrt(np.where(heavier, d2, 1.0))
        v2 = np.sum((vel - vel[i]) ** 2, axis=1)
        bound = heavier & (0.5 * v2 < d3x.constants.G * (m + m[i]) / d)
        if bound.any():
            return int(np.argmin(np.where(bound, d, np.inf)))
        return int(np.argmax(np.where(heavier, m / d**2, -1.0)))

    def _edit(self, action) -> None:
        """Run a user edit and move the energy reference by the energy it added/removed."""
        w = self.world
        before = w.total_energy()
        self._energy_scale = max(self._energy_scale, w.kinetic_energy() + abs(w.potential_energy()))
        action()
        self._sync_metadata()
        self.energy_reference += w.total_energy() - before
        self._dt_next = None

    def add_moon(self, host: int | None = None, mass: float | None = None) -> int:
        """Add a body on a circular orbit around ``host`` and select it.

        ``host`` defaults to the selected body, else the most massive one. A moon goes at a
        random distance well inside the host's Hill sphere (where it can stay bound); around
        the dominant body (the Sun) it becomes a new planet among the existing orbits. The
        default mass is one lunar mass, capped at 1% of the host. Returns the new index.
        """
        w = self.world
        if w.count == 0:
            raise ValueError("add a central body first")
        if host is None:
            host = self.selected if self.selected is not None else int(np.argmax(w.mass))
        m_host = float(w.mass[host])
        if mass is None:
            mass = min(d3x.constants.M_MOON, 0.01 * m_host) if m_host > 0 else 0.0
        primary = self.primary(host)
        rng = random.Random()
        r_host, _ = self._state(host)
        if primary is None:
            others = [
                np.linalg.norm(self._state(j)[0] - r_host) for j in range(w.count) if j != host
            ]
            outer = max(others) if others else 100.0 * self.radii[host]
            radius = rng.uniform(0.2, 1.0) * outer
            new_name = f"Planet {sum(1 for n in self.names if n.startswith('Planet ')) + 1}"
        else:
            r_p, _ = self._state(primary)
            dist = float(np.linalg.norm(r_host - r_p))
            r_hill = hill_radius(dist, m_host, float(w.mass[primary]))
            radius = max(rng.uniform(0.05, 0.3) * r_hill, 3.0 * self.radii[host])
            prefix = f"{self.name(host)} moon "
            new_name = prefix + str(sum(1 for n in self.names if n.startswith(prefix)) + 1)
        phase = rng.uniform(0.0, 2.0 * math.pi)

        def act():
            add_circular_orbit(w, host, radius=radius, mass=mass, phase=phase)
            self.names.append(new_name)
            self.radii.append(radius_from_mass(mass))
            self.colors.append(None)

        self._edit(act)
        self.version += 1
        self.selected = w.count - 1
        self.message = f"Added {new_name}"
        return self.selected

    def scale_mass(self, i: int, factor: float) -> None:
        """Multiply body i's mass; its radius follows at constant density."""
        if not 0 <= i < self.world.count or factor <= 0:
            return

        def act():
            self.world.mass[i] = self.world.mass[i] * factor
            self.radii[i] *= factor ** (1.0 / 3.0)

        self._edit(act)
        self.message = f"{self.name(i)} mass x{factor:g}"

    def boost(self, i: int, factor: float) -> None:
        """Scale body i's speed relative to what it orbits (>1 prograde push, <1 brake)."""
        if not 0 <= i < self.world.count:
            return
        p = self.primary(i)
        _, v = self._state(i)
        if p is not None:
            v_ref = self._state(p)[1]
        else:
            v_ref = np.array(tuple(self.world.center_of_mass_velocity()))

        def act():
            nv = v_ref + (v - v_ref) * factor
            self.world.vx[i], self.world.vy[i], self.world.vz[i] = nv

        self._edit(act)
        self.message = f"{self.name(i)} speed x{factor:g}"

    def remove(self, i: int) -> None:
        if not 0 <= i < self.world.count:
            return
        name = self.name(i)

        def act():
            self.world.remove_body(i)
            del self.names[i]
            del self.radii[i]
            del self.colors[i]

        self._edit(act)
        self.version += 1
        self._shift_selection(i)
        self.message = f"Removed {name}"

    def _shift_selection(self, removed: int, replacement: int | None = None) -> None:
        """Keep `selected` pointing at the same body after index `removed` disappeared."""
        if self.selected is None:
            return
        if self.selected == removed:
            self.selected = replacement
        elif self.selected > removed:
            self.selected -= 1

    def _merge_collisions(self) -> None:
        """Merge every pair of bodies whose spheres overlap into the heavier one."""
        w = self.world
        while w.count > 1:
            pos = np.column_stack([w.px, w.py_, w.pz])
            r = np.asarray(self.radii)
            d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
            np.fill_diagonal(d, np.inf)
            overlap = d - (r[:, None] + r[None, :]) * (1.0 + CONTACT_TOLERANCE)
            i, j = (int(k) for k in np.unravel_index(np.argmin(overlap), overlap.shape))
            if overlap[i, j] >= 0:
                return
            keep, gone = (i, j) if w.mass[i] >= w.mass[j] else (j, i)
            msg = f"{self.name(gone)} collided with {self.name(keep)}"
            # The heat of the collision is physics, not integration error: _edit moves the
            # energy reference by it.
            self._edit(functools.partial(self._merge_pair, keep, gone))
            self.version += 1
            self._shift_selection(gone, keep if keep < gone else keep - 1)
            self.message = msg
            self.collisions_merged += 1

    def _merge_pair(self, keep: int, gone: int) -> None:
        """Perfectly inelastic merge of `gone` into `keep`: mass and momentum are conserved,
        the centre of mass stays put, the volumes add, and kinetic energy becomes heat."""
        w = self.world
        m1, m2 = float(w.mass[keep]), float(w.mass[gone])
        (p1, v1), (p2, v2) = self._state(keep), self._state(gone)
        total = m1 + m2
        f1, f2 = (m1 / total, m2 / total) if total > 0 else (0.5, 0.5)
        w.px[keep], w.py_[keep], w.pz[keep] = f1 * p1 + f2 * p2
        w.vx[keep], w.vy[keep], w.vz[keep] = f1 * v1 + f2 * v2
        w.mass[keep] = total
        self.radii[keep] = (self.radii[keep] ** 3 + self.radii[gone] ** 3) ** (1.0 / 3.0)
        w.remove_body(gone)
        del self.names[gone]
        del self.radii[gone]
        del self.colors[gone]

    # -- state ---------------------------------------------------------------------------------

    def snapshot(self) -> None:
        """Remember the current state as the one reset() returns to."""
        w = self.world
        self._saved = _Snapshot(
            arrays={k: np.array(getattr(w, k)) for k in _STATE},
            time=w.time,
            softening=w.softening,
            names=list(self.names),
            radii=list(self.radii),
            colors=list(self.colors),
        )
        self.energy_reference = w.total_energy()
        self.initial_energy = self.energy_reference
        self._energy_scale = w.kinetic_energy() + abs(w.potential_energy())

    @property
    def can_reset(self) -> bool:
        return True

    def reset(self) -> bool:
        """Restore the snapshot, including bodies added or removed since."""
        s, w = self._saved, self.world
        w.clear()
        a = s.arrays
        for k in range(len(a["mass"])):
            w.add_body(
                pos=(a["px"][k], a["py_"][k], a["pz"][k]),
                vel=(a["vx"][k], a["vy"][k], a["vz"][k]),
                mass=a["mass"][k],
            )
        w.time = s.time
        w.softening = s.softening
        self.names, self.radii, self.colors = list(s.names), list(s.radii), list(s.colors)
        self.version += 1
        self.energy_reference = self.initial_energy
        self._energy_scale = w.kinetic_energy() + abs(w.potential_energy())
        self.collisions_merged = 0
        self._dt_next = None
        self.error = None
        self.message = "Reset to the start"
        if self.selected is not None and self.selected >= w.count:
            self.selected = None
        return True

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self._last_wall = None  # don't catch up on the paused time

    def request_step(self) -> None:
        """Advance exactly one frame on the next advance() call, even while paused."""
        self._step_requested = True

    # -- stepping ------------------------------------------------------------------------------

    def advance(self, seconds_per_frame: float | None = None) -> bool:
        """Advance one frame unless paused. Returns whether it ran.

        With no argument the frame covers ``rate`` x the real time since the last call (real-
        time mode; a single step while paused covers 1/60 s of real time). With
        ``seconds_per_frame`` it covers ``seconds_per_frame * time_scale`` regardless of the
        frame rate. An integration failure pauses the simulation and is stored in ``error``.
        """
        now = time.perf_counter()
        wall = 0.0 if self._last_wall is None else min(now - self._last_wall, MAX_FRAME_WALL_TIME)
        self._last_wall = now
        self.realtime = seconds_per_frame is None

        if self.paused and not self._step_requested:
            return False
        stepping = self._step_requested
        self._step_requested = False
        if self.realtime:
            frame_time = self._rate * (1.0 / 60.0 if stepping or wall == 0.0 else wall)
        else:
            frame_time = seconds_per_frame * self._time_scale
        if frame_time <= 0 or self.world.count == 0:
            return False

        t0 = time.perf_counter()
        sim_t0 = self.world.time
        try:
            self._advance_with_collisions(frame_time)
        except (RuntimeError, ValueError) as exc:
            # A head-on collision drives the step size to zero at the point-mass singularity.
            # The world is left at the last accepted step, where the bodies overlap: merge them
            # and carry on. Anything else pauses and is shown to the user.
            merged = self.collisions_merged
            if self.collisions:
                self._merge_collisions()
            if self.collisions_merged == merged:
                self.error = str(exc)
                self.paused = True
                return False
        self.last_wall_ms = (time.perf_counter() - t0) * 1e3
        # What was actually advanced (less than frame_time if a collision ended the frame)
        self.last_frame_time = self.world.time - sim_t0
        if self.realtime and wall > 0:
            self.achieved_rate += 0.1 * (self.last_frame_time / wall - self.achieved_rate)
        return True

    def _advance_with_collisions(self, frame_time: float) -> None:
        """Integrate the frame in chunks that end before any two bodies can touch, merging
        bodies at first contact (not deep inside each other near the point-mass singularity).
        Without close pairs the whole frame is one chunk."""
        remaining = frame_time
        steps = evals = chunks = 0
        while remaining > 0:
            chunk = remaining
            if self.collisions:
                self._merge_collisions()
                # Never step past the earliest possible contact: fixed-step integrators would
                # tunnel through each other. Chunks shrink geometrically as a pair closes in;
                # CONTACT_TOLERANCE turns that into a merge, and the cap bounds the frame cost.
                if chunks < MAX_CHUNKS_PER_FRAME:
                    chunk = min(remaining, max(self._time_to_contact(), 1e-12 * frame_time))
                chunks += 1
            self._integrate(chunk)
            steps += self.last_steps
            evals += self.last_gravity_evaluations
            remaining -= chunk
        if self.collisions:
            self._merge_collisions()
        self.last_steps, self.last_gravity_evaluations = steps, evals

    def _time_to_contact(self) -> float:
        """Lower bound on the time until any two bodies touch [s].

        A pair cannot close its gap faster than its current relative speed plus the escape
        speed at contact (what free fall adds), so gap / (v + v_esc) is safe.
        """
        w = self.world
        n = w.count
        if n < 2:
            return math.inf
        pos = np.column_stack([w.px, w.py_, w.pz])
        vel = np.column_stack([w.vx, w.vy, w.vz])
        m = np.asarray(w.mass, dtype=float)
        r = np.asarray(self.radii)
        iu = np.triu_indices(n, 1)
        gap = np.linalg.norm(pos[iu[0]] - pos[iu[1]], axis=1) - (r[iu[0]] + r[iu[1]])
        v_rel = np.linalg.norm(vel[iu[0]] - vel[iu[1]], axis=1)
        v_esc = np.sqrt(2 * d3x.constants.G * (m[iu[0]] + m[iu[1]]) / (r[iu[0]] + r[iu[1]]))
        return float(np.min(np.maximum(gap, 0.0) / (v_rel + v_esc)))

    def _integrate(self, frame_time: float) -> None:
        if self._integrator == "dopri":
            stats = d3x.integrate(self.world, frame_time, self.tol, self._dt_next)
            self._dt_next = stats.dt_next
            self.last_steps = stats.accepted + stats.rejected
            self.last_gravity_evaluations = stats.gravity_evaluations
            return
        # Whole number of steps no longer than fixed_dt, covering the frame exactly
        # (at slow speeds the frame can be shorter than fixed_dt: one shorter step).
        max_dt = self.fixed_dt if self.fixed_dt else frame_time / 16.0
        steps = max(1, math.ceil(frame_time / max_dt - 1e-9))
        dt = frame_time / steps
        if self._integrator == "rk4":
            d3x.step_rk4(self.world, dt, steps=steps)
            self.last_gravity_evaluations = 4 * steps
        else:
            d3x.step_leapfrog(self.world, dt, steps=steps)
            self.last_gravity_evaluations = steps + 1
        self.last_steps = steps

    # -- diagnostics ---------------------------------------------------------------------------

    def energy_drift(self) -> float:
        """Integration error |E - E_ref| / (K + |U|); E_ref follows edits and collisions.

        Normalised by K + |U| rather than |E|: the total energy of a system can be close to
        zero (e.g. after a head-on merge), which would make |dE / E| meaningless. For a bound
        system in virial equilibrium K + |U| = 3|E|, so this reads ~3x lower than |dE / E|.
        """
        w = self.world
        ke, pe = w.kinetic_energy(), w.potential_energy()
        scale = max(ke + abs(pe), self._energy_scale)  # a merge can leave K + |U| ~ 0
        if scale == 0:
            return 0.0
        drift = abs(ke + pe - self.energy_reference) / scale
        return drift if math.isfinite(drift) else math.inf

    def interactions_per_second(self) -> float:
        """Pairwise force evaluations per wall-clock second in the last frame."""
        n = self.world.count
        if self.last_wall_ms <= 0:
            return 0.0
        return self.last_gravity_evaluations * n * (n - 1) / 2 / (self.last_wall_ms / 1e3)
