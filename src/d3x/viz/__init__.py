"""D3X visualization module - real-time 3D orbital viewer and physics sandbox.

Usage:
    import d3x
    from d3x.systems import solar_system
    from d3x.viz import Viewer

    system = solar_system()
    with Viewer(system.world, names=system.names, radii=system.radii,
                epoch=system.epoch) as viewer:
        while viewer.running:
            viewer.advance()  # real time x viewer.sim.rate (Speed buttons); honours pause
            viewer.update()

Overlay panels (F1 or Tab hides them): Simulation (pause, step, reset, real-time speed
presets from 1x to 1 yr/s, integrator, tolerance, graphics toggles), Bodies (select, add a
moon or planet), System (date, energy budget, conservation, performance) and Selected (mass,
orbit, Hill sphere; mass/speed/delete sandbox tools). ``viewer.sim`` is the SimController
behind them. ``viewer.advance(seconds_per_frame)`` instead uses a fixed simulated time per
frame (times ``viewer.time_scale``), independent of the frame rate.

``OffscreenViewer`` draws the same scene and panels without a window (headless EGL), for
images, videos and tests.
"""

import time
import warnings
from typing import TYPE_CHECKING

import glfw
import moderngl
import numpy as np

from .camera import Camera
from .controller import (
    INTEGRATORS,
    RATE_PRESETS,
    TIME_SCALE_LIMITS,
    SimController,
    format_rate,
)
from .overlay import Overlay
from .panels import draw_panels, format_sci, format_sim_time
from .renderer import Renderer
from .trail import TrailBuffer
from .window import Window

if TYPE_CHECKING:
    from PIL.Image import Image

    from d3x import World

__all__ = [
    "Viewer",
    "OffscreenViewer",
    "SimController",
    "format_sim_time",
    "format_sci",
    "format_rate",
    "CONTROLS",
    "INTEGRATORS",
    "RATE_PRESETS",
    "TIME_SCALE_LIMITS",
]

CONTROLS = """Controls:
  Left drag       Orbit camera
  Right/Mid drag  Pan (or Ctrl + left drag)
  Scroll          Zoom (all the way from a moon's orbit to the whole system)
  Click body      Select & track (1-9 also select, 0/Backspace deselect)
  Z               Zoom to the selected body's system
  Space           Pause / resume        N    Single step (while paused)
  [ / ]           Slower / faster       F5   Reset simulation
  M               Add a moon to the selected body (a planet if none is selected)
  Del / X         Delete the selected body
  C               Clear trails          T    Toggle trails
  G / A           Toggle grid / axes    R    Reset view
  F1 or Tab       Show / hide the panels
  H               Print these controls  Esc  Exit"""


class _Scene:
    """Everything a viewer does except owning a window: simulation control, camera, scene
    and overlay drawing. Viewer adds a window and input; OffscreenViewer a framebuffer."""

    def _init_scene(
        self,
        ctx: moderngl.Context,
        world: "World",
        *,
        aspect: float,
        pixel_ratio: float,
        trail_length: int,
        auto_scale: bool,
        names,
        radii,
        colors,
        epoch,
        integrator,
        tol,
        fixed_dt,
        rate,
        collisions,
        show_ui: bool,
    ) -> None:
        self.world = world
        self.epoch = epoch
        self.auto_scale = auto_scale
        self.sim = SimController(
            world,
            integrator=integrator,
            tol=tol,
            fixed_dt=fixed_dt,
            names=names,
            radii=radii,
            colors=colors,
            rate=rate,
            collisions=collisions,
        )
        self._scale = 1.0
        # Camera looking down at the XY orbital plane from above
        self.camera = Camera(distance=12.0, pitch=1.0, yaw=0.3)
        self.camera.aspect = aspect

        # GPU buffers are sized once; leave room for bodies added in the sandbox.
        self._max_bodies = max(256, 2 * world.count)
        self._warned_capacity = False
        self.renderer = Renderer(ctx, max_bodies=self._max_bodies)
        self.trail_buffer = TrailBuffer(max_bodies=self._max_bodies, trail_length=trail_length)
        self._bodies_version = self.sim.version

        self.ui = Overlay(ctx, scale=pixel_ratio)
        self.ui.visible = show_ui

        # Timing and slowly-updated readouts (refreshed every 250 ms)
        self._last_time = time.perf_counter()
        self._frame_count = 0
        self._fps = 0.0
        self._energy_drift = 0.0
        self.stats: dict[str, float] = {}
        self._refresh_stats()
        self._scale_initialized = False

    # -- simulation ----------------------------------------------------------------------------

    def advance(self, seconds_per_frame: float | None = None) -> bool:
        """Advance one frame with the selected integrator; does nothing while paused.

        No argument: real time x ``sim.rate`` (the Speed buttons). With ``seconds_per_frame``:
        that much simulated time x ``time_scale`` per frame. Returns whether it ran.
        """
        return self.sim.advance(seconds_per_frame)

    def reset_simulation(self) -> None:
        """Back to the starting state, including deleted/added bodies."""
        self.sim.reset()
        self.trail_buffer.clear()

    @property
    def paused(self) -> bool:
        """Whether the simulation is paused (Space or the Pause button)."""
        return self.sim.paused

    @paused.setter
    def paused(self, value: bool) -> None:
        self.sim.paused = value

    @property
    def time_scale(self) -> float:
        """Multiplier for advance(seconds_per_frame); [ and ] change it in that mode."""
        return self.sim.time_scale

    @time_scale.setter
    def time_scale(self, value: float) -> None:
        self.sim.time_scale = value

    @property
    def names(self) -> list[str]:
        return self.sim.names

    @property
    def selected_body(self) -> int | None:
        """Index of the selected (tracked) body, or None."""
        return self.sim.selected

    @selected_body.setter
    def selected_body(self, idx: int | None) -> None:
        if idx is None or 0 <= idx < self.world.count:
            self.sim.selected = idx

    def body_name(self, i: int) -> str:
        return self.sim.name(i)

    # -- camera ----------------------------------------------------------------------------------

    def reset_view(self) -> None:
        """Reset the camera and re-fit the scale to the current positions."""
        self.camera.reset()
        self._scale_initialized = False

    def zoom_to(self, i: int, *, instant: bool = False) -> None:
        """Select body i and zoom so its moons (or its neighbourhood) fill the view."""
        w, sim = self.world, self.sim
        if not 0 <= i < w.count:
            return
        if not self._scale_initialized:
            self._update_scale()
            self._scale_initialized = True
        sim.selected = i
        pos = np.column_stack([w.px, w.py_, w.pz])
        moons = [k for k in range(w.count) if k != i and sim.primary(k) == i]
        if moons:
            size = 1.3 * float(np.max(np.linalg.norm(pos[moons] - pos[i], axis=1)))
        else:
            j = sim.primary(i)
            if j is None:
                size = float(np.max(np.linalg.norm(pos - pos[i], axis=1)))
            else:
                size = 0.15 * float(np.linalg.norm(pos[i] - pos[j]))
        size = max(size, 10.0 * sim.radii[i])
        self.camera.focus(pos[i] * self._scale, distance=3.0 * size * self._scale)
        if instant:
            self.camera.distance = self.camera._target_distance

    def _update_scale(self) -> None:
        """Calculate scale factor to fit simulation in view."""
        if not self.auto_scale or self.world.count == 0:
            return
        extent = max(
            float(np.abs(self.world.px).max()),
            float(np.abs(self.world.py_).max()),
            float(np.abs(self.world.pz).max()),
            1.0,
        )
        # Scale to fit in view (normalized to ~4 units radius)
        self._scale = 4.0 / extent

    # -- readouts --------------------------------------------------------------------------------

    @property
    def fps(self) -> float:
        """Current frames per second."""
        return self._fps

    @property
    def energy_drift(self) -> float:
        """Integration energy error since the start (refreshed every 250 ms)."""
        return self._energy_drift

    def _refresh_stats(self) -> None:
        """System-wide numbers for the panels (O(n²), so not every frame)."""
        w = self.world
        ke, pe = w.kinetic_energy(), w.potential_energy()
        lx, ly, lz = tuple(w.angular_momentum())
        self.stats = {
            "kinetic": ke,
            "potential": pe,
            "total": ke + pe,
            "virial": 2 * ke / abs(pe) if pe else 0.0,
            "angular_momentum": float(np.sqrt(lx * lx + ly * ly + lz * lz)),
            "mass": w.total_mass(),
        }
        self._energy_drift = self.sim.energy_drift()

    @staticmethod
    def print_controls() -> None:
        """Print the keyboard and mouse controls."""
        print(CONTROLS)

    # -- drawing ---------------------------------------------------------------------------------

    def _draw(self, ui_width: float, ui_height: float, *, refresh: bool = False) -> None:
        """Draw one frame: scene, then overlay panels (ui_* in overlay/window units)."""
        if not self._scale_initialized:
            self._update_scale()
            self._scale_initialized = True

        # Trails are stored per body index: start over when bodies were added/removed/merged
        if self.sim.version != self._bodies_version:
            self.trail_buffer.clear()
            self._bodies_version = self.sim.version
        self.trail_buffer.push(self.world)

        # Camera tracking
        selected = self.sim.selected
        if selected is not None and selected < self.world.count:
            target_pos = np.array(
                [self.world.px[selected], self.world.py_[selected], self.world.pz[selected]],
                dtype=np.float32,
            )
            self.camera.target += (target_pos * self._scale - self.camera.target) * 0.15
        self.camera.update()

        n = min(self.world.count, self._max_bodies)
        if self.world.count > self._max_bodies and not self._warned_capacity:
            warnings.warn(
                f"Viewer has room for {self._max_bodies} bodies; drawing only the first "
                f"{self._max_bodies} of {self.world.count}.",
                stacklevel=3,
            )
            self._warned_capacity = True
        if n > 0:
            positions = np.column_stack([self.world.px[:n], self.world.py_[:n], self.world.pz[:n]])
            colors = self.sim.colors
            self.renderer.update_bodies(
                positions,
                np.array(self.world.mass[:n]),
                scale=self._scale,
                selected=selected,
                colors=colors,
            )
            self.renderer.update_trails(self.trail_buffer, n, scale=self._scale, colors=colors)
        else:
            self.renderer.body_count = 0
            self.renderer.trail_vertex_count = 0

        self.renderer.render(self.camera)

        # Slow readouts
        self._frame_count += 1
        now = time.perf_counter()
        elapsed = now - self._last_time
        if refresh or elapsed >= 0.25:
            self._fps = self._frame_count / max(elapsed, 1e-9)
            self._frame_count = 0
            self._last_time = now
            self._refresh_stats()
            self._on_readouts()

        # Overlay last, on top of the scene
        self.ui.begin_frame(ui_width, ui_height)
        if self.ui.visible:
            draw_panels(self)
        self.ui.end_frame()

    def _on_readouts(self) -> None:
        """Hook after the slow readouts refresh (the window title in Viewer)."""


class Viewer(_Scene):
    """Real-time 3D viewer and sandbox for orbital simulations.

    Args:
        world: The simulation World to visualize
        width, height: Window size in pixels
        title: Window title
        trail_length: Number of position samples to keep for trails
        auto_scale: Automatically scale view to fit simulation
        show_fps: Also show FPS and simulation time in the window title
        names: Body names in index order (for the panels)
        radii: Physical radii [m] (for collisions; derived from mass if missing)
        colors: Display RGB (0-1) per body, e.g. System.colors (palette if missing)
        epoch: ISO date of world.time == 0, to show a calendar date (e.g. System.epoch)
        integrator: Integrator used by advance(): "dopri", "rk4" or "leapfrog"
        tol: Tolerance for "dopri"
        fixed_dt: Largest step for "rk4"/"leapfrog" [s] (None: 16 steps per frame)
        rate: Initial real-time rate, simulated seconds per real second (1.0 = real time)
        collisions: Merge bodies whose spheres touch (mass and momentum conserved)
        show_ui: Start with the panels visible
    """

    def __init__(
        self,
        world: "World",
        width: int = 1600,
        height: int = 900,
        title: str = "D3X Orbital Viewer",
        trail_length: int = 600,
        auto_scale: bool = True,
        show_fps: bool = False,
        names: list[str] | None = None,
        radii: list[float] | None = None,
        colors: list | None = None,
        epoch: str | None = None,
        integrator: str = "dopri",
        tol: float = 1e-9,
        fixed_dt: float | None = None,
        rate: float = 86400.0,
        collisions: bool = True,
        show_ui: bool = True,
    ):
        self._base_title = title
        self._show_fps = show_fps
        self.window = Window(width, height, title)
        self._init_scene(
            self.window.ctx,
            world,
            aspect=width / height,
            pixel_ratio=self.window.pixel_ratio(),
            trail_length=trail_length,
            auto_scale=auto_scale,
            names=names,
            radii=radii,
            colors=colors,
            epoch=epoch,
            integrator=integrator,
            tol=tol,
            fixed_dt=fixed_dt,
            rate=rate,
            collisions=collisions,
            show_ui=show_ui,
        )
        self.window.camera = self.camera
        self.window.ui = self.ui  # the overlay gets the mouse first over its panels
        self.window.on_resize(self._on_resize)
        self.window.on_key(self._on_key)
        self.window.on_click(self._on_click)

    # -- input ---------------------------------------------------------------------------------

    def _on_resize(self, width: int, height: int) -> None:
        self.renderer.resize(width, height)
        self.camera.aspect = width / max(height, 1)

    def _on_click(self, x: float, y: float, button: int) -> None:
        """Left click selects the body under the cursor (empty space deselects)."""
        if button == 0:
            self.sim.selected = self._pick_body(x, y)

    def _pick_body(self, screen_x: float, screen_y: float) -> int | None:
        """Find which body (if any) is under the cursor (window coordinates)."""
        if self.world.count == 0:
            return None

        # Mouse positions are in window units, which differ from framebuffer pixels on HiDPI
        width, height = self.window.window_size()
        ndc_x = (2.0 * screen_x / width) - 1.0
        ndc_y = 1.0 - (2.0 * screen_y / height)  # Flip Y

        view_proj = self.camera.view_projection_matrix()
        n = min(self.world.count, self._max_bodies)  # only bodies that are drawn
        points = np.column_stack(
            [
                np.asarray(self.world.px)[:n] * self._scale,
                np.asarray(self.world.py_)[:n] * self._scale,
                np.asarray(self.world.pz)[:n] * self._scale,
                np.ones(n),
            ]
        ).astype(np.float32)
        clip = points @ view_proj.T
        in_front = clip[:, 3] > 0
        ndc = clip[:, :2] / np.where(in_front, clip[:, 3], 1.0)[:, None]
        dist = np.hypot(ndc[:, 0] - ndc_x, ndc[:, 1] - ndc_y)
        dist[~in_front] = np.inf

        pick_radius = 0.04  # NDC radius for picking tolerance
        best = int(np.argmin(dist))
        return best if dist[best] < pick_radius else None

    def _on_key(self, key: int) -> None:
        r, sim = self.renderer, self.sim
        if key == glfw.KEY_ESCAPE:
            self.window.should_close = True
        elif key == glfw.KEY_R:
            self.reset_view()
        elif key == glfw.KEY_G:
            r.show_grid = not r.show_grid
        elif key == glfw.KEY_A:
            r.show_axes = not r.show_axes
        elif key == glfw.KEY_T:
            r.show_trails = not r.show_trails
        elif key == glfw.KEY_SPACE:
            sim.toggle_pause()
        elif key == glfw.KEY_N:
            sim.request_step()
        elif key == glfw.KEY_F5:
            self.reset_simulation()
        elif key == glfw.KEY_M:
            sim.add_moon()
        elif key in (glfw.KEY_DELETE, glfw.KEY_X) and sim.selected is not None:
            sim.remove(sim.selected)
        elif key == glfw.KEY_Z and sim.selected is not None:
            self.zoom_to(sim.selected)
        elif key == glfw.KEY_C:
            self.trail_buffer.clear()
        elif key in (glfw.KEY_RIGHT_BRACKET, glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            sim.faster()
        elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            sim.slower()
        elif key in (glfw.KEY_F1, glfw.KEY_TAB):
            self.ui.visible = not self.ui.visible
        elif key == glfw.KEY_H:
            self.print_controls()
        elif glfw.KEY_1 <= key <= glfw.KEY_9:
            body_idx = key - glfw.KEY_1
            if body_idx < self.world.count:
                sim.selected = body_idx
        elif key in (glfw.KEY_0, glfw.KEY_BACKSPACE):
            sim.selected = None

    # -- frame -----------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        """Check if viewer is still running."""
        return not self.window.should_close

    def update(self) -> None:
        """Process input and draw one frame. Call once per frame."""
        self.window.poll_events()
        if not self.running:
            return
        self._draw(*self.window.window_size())
        self.window.swap_buffers()

    def _on_readouts(self) -> None:
        if self._show_fps:
            self.window.set_title(
                f"{self._base_title}  |  {self._fps:.0f} fps  |  "
                f"t = {format_sim_time(self.world.time)}  |  {self.sim.speed_label()}"
                + ("  (paused)" if self.paused else "")
            )

    def close(self) -> None:
        """Close viewer and release resources."""
        self.renderer.release()
        self.window.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class OffscreenViewer(_Scene):
    """The viewer's scene and panels rendered without a window (headless OpenGL via EGL).

    For images, video frames and tests. Same constructor options as Viewer (except the
    window ones); advance with ``advance(seconds)`` (fixed simulated time per frame), draw
    with ``render()``, then ``image()`` or ``save(path)``.

        from d3x.systems import solar_system
        from d3x.viz import OffscreenViewer

        s = solar_system()
        v = OffscreenViewer(s.world, names=s.names, radii=s.radii, epoch=s.epoch)
        for _ in range(365):
            v.advance(86400.0)
            v.render()  # trails need a frame per step
        v.save("year.png")
    """

    def __init__(
        self,
        world: "World",
        width: int = 1600,
        height: int = 900,
        trail_length: int = 600,
        auto_scale: bool = True,
        names: list[str] | None = None,
        radii: list[float] | None = None,
        colors: list | None = None,
        epoch: str | None = None,
        integrator: str = "dopri",
        tol: float = 1e-9,
        fixed_dt: float | None = None,
        collisions: bool = True,
        show_ui: bool = True,
        ctx: moderngl.Context | None = None,
    ):
        self.ctx = ctx or moderngl.create_context(standalone=True, backend="egl")
        self.size = (width, height)
        self.fbo = self.ctx.simple_framebuffer(self.size, samples=0)
        self.fbo.use()
        self._init_scene(
            self.ctx,
            world,
            aspect=width / height,
            pixel_ratio=1.0,
            trail_length=trail_length,
            auto_scale=auto_scale,
            names=names,
            radii=radii,
            colors=colors,
            epoch=epoch,
            integrator=integrator,
            tol=tol,
            fixed_dt=fixed_dt,
            rate=1.0,
            collisions=collisions,
            show_ui=show_ui,
        )
        self.renderer.resize(width, height)

    def render(self) -> None:
        """Draw one frame (scene + panels) into the framebuffer."""
        self.fbo.use()
        self._draw(*self.size, refresh=True)

    def image(self) -> "Image":
        """The last rendered frame as a Pillow image."""
        from PIL import Image

        data = self.fbo.read(components=3)
        return Image.frombytes("RGB", self.size, data).transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    def save(self, path) -> None:
        """Render a frame and save it (format from the file extension)."""
        self.render()
        self.image().save(path)

    def close(self) -> None:
        self.renderer.release()
        self.fbo.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
