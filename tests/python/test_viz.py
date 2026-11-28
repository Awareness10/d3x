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
