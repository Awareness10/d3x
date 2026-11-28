"""Visualization pieces that run without a window (headless EGL context; skipped without GL)."""

import numpy as np
import pytest

import d3x
from d3x.viz import format_sim_time
from d3x.viz.trail import TrailBuffer


@pytest.fixture
def gl():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_context(standalone=True, backend="egl")
    except Exception as exc:  # no GPU/EGL in this environment (e.g. CI)
        pytest.skip(f"no headless OpenGL context: {exc}")
    fbo = ctx.simple_framebuffer((160, 120))
    fbo.use()
    yield ctx, fbo
    ctx.release()


def world_of(n):
    w = d3x.World()
    for i in range(n):
        w.add_body(pos=(i * 1e10, 0.0, 0.0), vel=(0.0, 1e4, 0.0), mass=1e24)
    return w


def test_format_sim_time():
    assert format_sim_time(5 * 3600) == "5.0 h"
    assert format_sim_time(12.3 * 86400) == "12.3 days"
    assert format_sim_time(4.2 * 365.25 * 86400) == "4.20 years"


def test_trail_buffer_orders_oldest_to_newest():
    w = world_of(2)
    tb = TrailBuffer(max_bodies=4, trail_length=3)
    for _ in range(5):  # wraps around the ring
        tb.push(w)
        d3x.step_rk4(w, 3600.0)
    verts, ages = tb.get_all_trails_interleaved(2)
    assert verts.shape == (6, 3)
    assert ages[0] == 1.0 and ages[2] == 0.0
    assert verts[0, 1] < verts[1, 1] < verts[2, 1]  # body 0 moves in +y over time


def test_renderer_draws_more_bodies_than_it_was_sized_for(gl):
    """update_bodies used to overflow its GPU buffers past max_bodies."""
    from d3x.viz.camera import Camera
    from d3x.viz.renderer import Renderer

    ctx, fbo = gl
    renderer = Renderer(ctx, max_bodies=8)
    w = world_of(20)
    positions = np.column_stack([w.px, w.py_, w.pz])
    renderer.update_bodies(positions, np.array(w.mass), scale=1e-10)
    assert renderer.body_count == 8

    tb = TrailBuffer(max_bodies=8, trail_length=10)
    for _ in range(3):
        tb.push(w)
        d3x.step_rk4(w, 3600.0)
    renderer.update_trails(tb, 8, scale=1e-10)
    camera = Camera()
    camera.aspect = 160 / 120
    renderer.render(camera)
    assert len(fbo.read()) == 160 * 120 * 3


# -- SimController (no GL needed) -----------------------------------------------------------


def sun_earth():
    from d3x.orbits import add_circular_orbit

    w = d3x.World()
    sun = w.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=d3x.constants.M_SUN)
    add_circular_orbit(w, sun, radius=d3x.constants.AU, mass=d3x.constants.M_EARTH)
    w.move_to_center_of_mass()
    return w


class TestSimController:
    def test_pause_and_single_step(self):
        from d3x.viz import SimController

        sim = SimController(sun_earth())
        sim.paused = True
        assert not sim.advance(3600.0)
        assert sim.world.time == 0.0
        sim.request_step()
        assert sim.advance(3600.0)
        assert sim.world.time == 3600.0
        assert not sim.advance(3600.0)  # the step request is used up

    def test_time_scale_is_applied_and_clamped(self):
        from d3x.viz import TIME_SCALE_LIMITS, SimController

        sim = SimController(sun_earth())
        sim.time_scale = 4.0
        sim.advance(100.0)
        assert sim.world.time == 400.0
        sim.time_scale = 1e9
        assert sim.time_scale == TIME_SCALE_LIMITS[1]

    @pytest.mark.parametrize("integrator", ["dopri", "rk4", "leapfrog"])
    def test_each_integrator_covers_the_frame_exactly(self, integrator):
        from d3x.viz import SimController

        sim = SimController(sun_earth(), integrator=integrator, fixed_dt=60.0)
        sim.time_scale = 1 / 64  # frame shorter than fixed_dt: must not overshoot
        sim.advance(120.0)
        assert sim.world.time == pytest.approx(120.0 / 64)
        sim.time_scale = 1.0
        sim.advance(86400.0)
        assert sim.world.time == pytest.approx(120.0 / 64 + 86400.0)
        assert sim.energy_drift() < 1e-9

    def test_reset_restores_the_snapshot_even_after_adding_bodies(self):
        from d3x.viz import SimController

        w = sun_earth()
        x0 = float(w.px[1])
        sim = SimController(w, names=["Sun", "Earth"])
        sim.advance(30 * 86400.0)
        assert w.px[1] != x0
        sim.add_moon(1)
        assert w.count == 3
        assert sim.reset()
        assert w.count == 2 and sim.names == ["Sun", "Earth"]
        assert w.px[1] == x0 and w.time == 0.0

    def test_integration_failure_pauses_instead_of_raising(self):
        from d3x.viz import SimController

        w = d3x.World()
        w.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=1e20)
        w.add_body(pos=(0, 0, 0), vel=(0, 0, 0), mass=1e20)
        sim = SimController(w, collisions=False)  # with collisions they would just merge
        assert not sim.advance(10.0)
        assert sim.paused and "underflow" in sim.error

    def test_rejects_unknown_integrator(self):
        from d3x.viz import SimController

        with pytest.raises(ValueError):
            SimController(sun_earth(), integrator="euler")


# -- Overlay ----------------------------------------------------------------------------------


def test_format_quantity():
    from d3x.viz.panels import format_quantity

    assert format_quantity(d3x.constants.AU, "m") == "1.0000 AU"
    assert format_quantity(384_400e3, "m") == "384,400 km"
    assert format_quantity(29786.0, "m/s") == "29.786 km/s"


class TestOverlay:
    def frame(self, ui, build):
        ui.begin_frame(400, 300)
        result = {}
        with ui.panel(10, 10, 200, "Panel") as p:
            build(p, result)
        ui.end_frame()
        return result

    def test_button_click_and_mouse_capture(self, gl):
        from d3x.viz.overlay import Overlay

        ctx, _ = gl
        ui = Overlay(ctx)

        def build(p, out):
            out["clicked"] = p.button("Press me")
            out["rect"] = (p.x, p.y, p.w)

        self.frame(ui, build)  # first frame lays out the panel
        assert ui.wants_mouse(50, 40) and not ui.wants_mouse(390, 290)

        # Press and release inside the button within one frame still counts as a click
        y = 10 + 8 + ui.font.line_height + 4 + 10
        ui.on_mouse_button(True, 50, y)
        ui.on_mouse_button(False, 50, y)
        assert self.frame(ui, build)["clicked"]
        assert not self.frame(ui, build)["clicked"]  # clicks last one frame

        # Pressing on the button and releasing elsewhere is not a click
        ui.on_mouse_button(True, 50, y)
        ui.on_mouse_button(False, 390, 290)
        assert not self.frame(ui, build)["clicked"]

    def test_hidden_overlay_does_not_capture(self, gl):
        from d3x.viz.overlay import Overlay

        ctx, _ = gl
        ui = Overlay(ctx)
        self.frame(ui, lambda p, out: p.label("x"))
        ui.visible = False
        assert not ui.wants_mouse(50, 30)

    def test_full_panels_render(self, gl):
        """The real viewer scene and panels (OffscreenViewer) on a live solar system."""
        from d3x.systems import solar_system
        from d3x.viz import OffscreenViewer

        ctx, _ = gl
        s = solar_system()
        v = OffscreenViewer(
            s.world, 320, 180, names=s.names, radii=s.radii, colors=s.colors, epoch=s.epoch,
            ctx=ctx,
        )  # fmt: skip
        v.zoom_to(s.names.index("Jupiter"), instant=True)
        v.sim.error = "integrate: step size underflow at t = 0 s (bodies too close?)"
        for _ in range(3):  # later frames place the bottom-anchored panel
            v.advance(3600.0)
            v.render()
        img = v.image()
        assert img.size == (320, 180)
        assert max(hi for _, hi in img.getextrema()) > 0  # something was drawn


@pytest.mark.parametrize("distance", [12.0, 0.5, 1e-3, 1e-5])
def test_camera_target_renders_at_screen_centre(gl, distance):
    """Regression: matrices were uploaded row-major, so shaders used the transpose (sheared
    scene, target off-centre, gone entirely when zoomed in)."""
    from d3x.viz.camera import Camera
    from d3x.viz.renderer import Renderer

    ctx, fbo = gl  # 160 x 120
    r = Renderer(ctx, 4)
    r.show_grid = r.show_gizmo = False
    target = (0.53, 0.39, -0.0135)  # e.g. Jupiter, away from the origin
    r.update_bodies(np.array([target]), np.array([1e27]), scale=1.0)
    cam = Camera(distance=distance, pitch=1.0, yaw=0.3)
    cam.target = np.array(target, dtype=np.float32)
    cam.aspect = 160 / 120
    r.render(cam)
    img = np.frombuffer(fbo.read(), dtype=np.uint8).reshape(120, 160, 3)
    ys, xs = np.nonzero(img.max(axis=2) > 60)
    assert len(xs) > 0
    assert abs(xs.mean() - 79.5) < 2 and abs(ys.mean() - 59.5) < 2


def test_font_atlas_cells_have_empty_gutters():
    """Regression: glyph ink touched the cell edges, so linear filtering at fractional quad
    positions bled neighbouring glyphs into text (thin bars, seen in the live window)."""
    from d3x.viz.overlay import FontAtlas

    for scale in (1.0, 2.0):
        f = FontAtlas(14, scale)
        img = np.asarray(f.image)
        for i in range(len(f.CHARS)):
            col, row = i % f.COLUMNS, i // f.COLUMNS
            cell = img[row * f.cell_h : (row + 1) * f.cell_h, col * f.cell_w : (col + 1) * f.cell_w]
            border = np.concatenate([cell[0], cell[-1], cell[:, 0], cell[:, -1]])
            assert border.max() == 0, f"glyph {f.CHARS[i]!r} touches its cell edge at scale {scale}"
