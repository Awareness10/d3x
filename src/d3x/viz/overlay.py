"""Lightweight immediate-mode GUI overlay for the viewer (panels, labels, buttons).

Everything is drawn in screen coordinates (window pixels, origin top-left) and batched into a
single draw call per frame: solid quads and text glyphs share one shader, glyphs come from a
font atlas rasterised once with Pillow.

    ui.begin_frame(width, height)
    with ui.panel(10, 10, 220, "Simulation") as p:
        p.label("Hello")
        with p.row():
            if p.button("Pause"):
                ...
    ui.end_frame()  # renders

Widgets are re-declared every frame (immediate mode): there is no widget state to keep in
sync with the simulation, which keeps the viewer code short.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import moderngl
import numpy as np

__all__ = ["Overlay", "Panel", "FontAtlas"]

# Colours (RGBA, 0-1)
PANEL_BG = (0.06, 0.07, 0.10, 0.82)
PANEL_BORDER = (0.30, 0.34, 0.45, 0.60)
TEXT = (0.86, 0.88, 0.92, 1.0)
TEXT_DIM = (0.55, 0.58, 0.65, 1.0)
TITLE = (0.55, 0.75, 1.00, 1.0)
WARN = (1.00, 0.45, 0.40, 1.0)
GOOD = (0.50, 0.90, 0.55, 1.0)
BUTTON = (0.16, 0.18, 0.24, 1.0)
BUTTON_HOVER = (0.23, 0.26, 0.35, 1.0)
BUTTON_DOWN = (0.12, 0.13, 0.18, 1.0)
BUTTON_ACTIVE = (0.20, 0.38, 0.70, 1.0)
BUTTON_DISABLED = (0.11, 0.12, 0.15, 1.0)

PAD = 8.0  # panel padding [px]
GAP = 4.0  # spacing between widgets [px]

_VERTEX_SHADER = """
#version 330
uniform vec2 screen;          // window size in pixels
in vec2 in_pos;               // pixels, origin top-left
in vec2 in_uv;                // atlas uv; u < 0 means solid colour
in vec4 in_color;
out vec2 uv;
out vec4 color;
void main() {
    vec2 ndc = vec2(in_pos.x / screen.x * 2.0 - 1.0, 1.0 - in_pos.y / screen.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
    uv = in_uv;
    color = in_color;
}
"""

_FRAGMENT_SHADER = """
#version 330
uniform sampler2D atlas;
in vec2 uv;
in vec4 color;
out vec4 frag;
void main() {
    float a = uv.x < 0.0 ? 1.0 : texture(atlas, uv).r;
    frag = vec4(color.rgb, color.a * a);
}
"""


class FontAtlas:
    """ASCII glyphs (32-126) plus a few Latin-1 symbols (· °), rasterised into one texture
    with Pillow's built-in font (which has no other non-ASCII glyphs; see split_superscripts).

    ``scale`` is framebuffer pixels per window pixel (2 on a HiDPI display): glyphs are
    rasterised at that resolution and drawn at window size, so text stays sharp.
    """

    CHARS = "".join(chr(c) for c in range(32, 127)) + "·°"
    COLUMNS = 16

    def __init__(self, size: float = 14.0, scale: float = 1.0):
        from PIL import Image, ImageDraw, ImageFont

        self.scale = scale
        font = ImageFont.load_default(size=size * scale)
        ascent, descent = font.getmetrics()
        chars = list(self.CHARS)
        self._index = {c: i for i, c in enumerate(chars)}

        # Each cell holds the glyph's full ink box (which can extend past its advance, and
        # left of the origin) plus a transparent gutter, so linear filtering at a quad's edge
        # never picks up a neighbouring glyph.
        boxes = [font.getbbox(c) for c in chars]
        left = min(0, min(b[0] for b in boxes))  # ink left of the pen position (e.g. "/")
        right = max(max(b[2] for b in boxes), math.ceil(max(font.getlength(c) for c in chars)))
        bottom = max(ascent + descent, max(b[3] for b in boxes))
        self.pad = 2 * max(1, math.ceil(scale))  # gutter [atlas pixels]
        self.origin = self.pad - left  # pen position inside a cell [atlas pixels]
        self.cell_w = (right - left) + 2 * self.pad
        self.cell_h = bottom + 2 * self.pad
        rows = math.ceil(len(chars) / self.COLUMNS)
        self.image = Image.new("L", (self.COLUMNS * self.cell_w, rows * self.cell_h), 0)
        draw = ImageDraw.Draw(self.image)
        for i, ch in enumerate(chars):
            col, row = i % self.COLUMNS, i // self.COLUMNS
            x, y = col * self.cell_w + self.origin, row * self.cell_h + self.pad
            draw.text((x, y), ch, font=font, fill=255)

        # Metrics in window pixels
        self.advance = {c: font.getlength(c) / scale for c in chars}
        self.line_height = (ascent + descent) / scale
        self.glyph_w = self.cell_w / scale
        self.glyph_h = self.cell_h / scale

    def uv(self, ch: str) -> tuple[float, float, float, float]:
        i = self._index[ch]
        col, row = i % self.COLUMNS, i // self.COLUMNS
        w, h = self.image.size
        u0, v0 = col * self.cell_w / w, row * self.cell_h / h
        return u0, v0, u0 + self.cell_w / w, v0 + self.cell_h / h

    def text_width(self, text: str) -> float:
        return sum(
            self.advance.get(c, self.advance["?"]) * (SUPERSCRIPT_SCALE if sup else 1.0)
            for segment, sup in split_superscripts(text)
            for c in segment
        )


Rect = tuple[float, float, float, float]  # x, y, w, h

SUPERSCRIPT_SCALE = 0.72


def split_superscripts(text: str) -> list[tuple[str, bool]]:
    """'1.98·10^35 J' -> [('1.98·10', False), ('35', True), (' J', False)].

    '^' followed by an optional '-' and digits is drawn as a superscript, so exponents work
    with any font (the built-in one has no superscript glyphs).
    """
    out: list[tuple[str, bool]] = []
    i, start = 0, 0
    while i < len(text):
        if text[i] == "^":
            j = i + 1
            if j < len(text) and text[j] == "-":
                j += 1
            k = j
            while k < len(text) and text[k].isdigit():
                k += 1
            if k > j:
                if i > start:
                    out.append((text[start:i], False))
                out.append((text[i + 1 : k], True))
                i = start = k
                continue
        i += 1
    if start < len(text):
        out.append((text[start:], False))
    return out


def _contains(rect: Rect, x: float, y: float) -> bool:
    rx, ry, rw, rh = rect
    return rx <= x < rx + rw and ry <= y < ry + rh


class Overlay:
    """Batches panels, text and buttons, and handles their mouse input."""

    def __init__(self, ctx: moderngl.Context, font_size: float = 14.0, scale: float = 1.0):
        self.ctx = ctx
        self.font = FontAtlas(font_size, scale)
        self.visible = True

        self.prog = ctx.program(vertex_shader=_VERTEX_SHADER, fragment_shader=_FRAGMENT_SHADER)
        self.texture = ctx.texture(self.font.image.size, 1, self.font.image.tobytes())
        self.texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.vbo = ctx.buffer(reserve=4096 * 32)
        self.vao = ctx.vertex_array(
            self.prog, [(self.vbo, "2f 2f 4f", "in_pos", "in_uv", "in_color")]
        )

        # Mouse state (window pixels)
        self.mouse = (-1.0, -1.0)
        self._press: tuple[float, float] | None = None
        self._clicks: list[tuple[tuple[float, float], tuple[float, float]]] = []

        self._verts: list[np.ndarray] = []
        self._panels: list[Rect] = []  # this frame's panels
        self._last_panels: list[Rect] = []  # last frame's, for hit testing input
        self._heights: dict[str, float] = {}  # panel title -> last height (bottom anchoring)
        self._size = (1.0, 1.0)

    # -- input (called by the window) ----------------------------------------------------------

    def wants_mouse(self, x: float, y: float) -> bool:
        """Whether a press/scroll at (x, y) belongs to the overlay rather than the 3D view."""
        return self.visible and any(_contains(r, x, y) for r in self._last_panels)

    def on_mouse_move(self, x: float, y: float) -> None:
        self.mouse = (x, y)

    def on_mouse_button(self, pressed: bool, x: float, y: float) -> None:
        self.mouse = (x, y)
        if pressed:
            self._press = (x, y)
        elif self._press is not None:
            self._clicks.append((self._press, (x, y)))  # press and release, possibly same frame
            self._press = None

    # -- frame -------------------------------------------------------------------------------

    def begin_frame(self, width: float, height: float) -> None:
        self._size = (max(width, 1.0), max(height, 1.0))
        self._verts = []
        self._panels = []

    def end_frame(self) -> None:
        """Render everything declared since begin_frame()."""
        self._last_panels = self._panels
        self._clicks = []
        if not self.visible or not self._verts:
            return
        data = np.concatenate(self._verts).astype("f4")
        if data.nbytes > self.vbo.size:
            self.vbo.orphan(data.nbytes * 2)
        self.vbo.write(data.tobytes())

        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.texture.use(0)
        self.prog["atlas"].value = 0
        self.prog["screen"].value = self._size
        self.vao.render(moderngl.TRIANGLES, vertices=len(data))
        self.ctx.enable(moderngl.DEPTH_TEST)

    @contextmanager
    def panel(self, x: float, y: float, width: float, title: str = "") -> Iterator[Panel]:
        """A panel at (x, y); negative x/y are measured from the right/bottom edge.

        Bottom-anchored panels use their height from the previous frame (immediate mode lays
        out top-down), so give each panel a distinct title.
        """
        if x < 0:
            x = self._size[0] + x - width
        if y < 0:
            y = self._size[1] + y - self._heights.get(title, 0.0)
        p = Panel(self, x, y, width, title)
        yield p
        p.finish()
        self._heights[title] = p.height

    @property
    def bottom(self) -> float:
        """Bottom edge of the most recent panel, for stacking the next one below it."""
        return self._panels[-1][1] + self._panels[-1][3] if self._panels else 0.0

    # -- primitives (append vertices) --------------------------------------------------------

    @staticmethod
    def quad(out: list[np.ndarray], rect: Rect, color, uv=(-1.0, 0.0, -1.0, 0.0)) -> None:
        x, y, w, h = rect
        u0, v0, u1, v1 = uv
        r, g, b, a = color
        out.append(
            np.array(
                [
                    [x, y, u0, v0, r, g, b, a],
                    [x + w, y, u1, v0, r, g, b, a],
                    [x + w, y + h, u1, v1, r, g, b, a],
                    [x, y, u0, v0, r, g, b, a],
                    [x + w, y + h, u1, v1, r, g, b, a],
                    [x, y + h, u0, v1, r, g, b, a],
                ],
                dtype="f4",
            )
        )

    def text(self, out: list[np.ndarray], text: str, x: float, y: float, color) -> None:
        """Draw text at (x, y) (top-left); '^35' style exponents become superscripts."""
        f = self.font
        s = f.scale
        pen = x
        for segment, sup in split_superscripts(text):
            k = SUPERSCRIPT_SCALE if sup else 1.0
            dy = -0.12 * f.line_height if sup else 0.0
            for ch in segment:
                if ch not in f.advance:
                    ch = "?"
                if ch != " ":
                    # Snap to whole framebuffer pixels: sharper, and no sub-texel sampling
                    gx = round((pen - f.origin * k / s) * s) / s
                    gy = round((y + dy - f.pad * k / s) * s) / s
                    self.quad(out, (gx, gy, f.glyph_w * k, f.glyph_h * k), color, f.uv(ch))
                pen += f.advance[ch] * k

    def clicked(self, rect: Rect) -> bool:
        return any(_contains(rect, *p) and _contains(rect, *r) for p, r in self._clicks)

    def pressing(self, rect: Rect) -> bool:
        return self._press is not None and _contains(rect, *self._press)


class Panel:
    """Vertical layout inside a panel; ``row()`` lays widgets out horizontally."""

    def __init__(self, ui: Overlay, x: float, y: float, width: float, title: str):
        self.ui = ui
        self.x, self.y, self.w = x, y, width
        self.cursor = y + PAD
        self.items: list[np.ndarray] = []
        self._row: list[float] | None = None  # [x, height] while in a row
        self._wrap = False
        self.height = 0.0
        if title:
            self.label(title, TITLE)

    @property
    def inner_width(self) -> float:
        return self.w - 2 * PAD

    def _place(self, w: float | None, h: float) -> Rect:
        if self._row is not None:
            right = self.x + self.w - PAD
            if self._wrap and w is not None and self._row[0] + w > right and self._row[1] > 0:
                self.cursor += self._row[1] + GAP  # wrap to a new line
                self._row = [self.x + PAD, 0.0]
            x = self._row[0]
            w = w if w is not None else self.x + self.w - PAD - x
            self._row[0] = x + w + GAP
            self._row[1] = max(self._row[1], h)
            return (x, self.cursor, w, h)
        rect = (self.x + PAD, self.cursor, w if w is not None else self.inner_width, h)
        self.cursor += h + GAP
        return rect

    @contextmanager
    def row(self, wrap: bool = False) -> Iterator[None]:
        """Lay widgets out left to right; with wrap=True start a new line when one is full."""
        self._row = [self.x + PAD, 0.0]
        self._wrap = wrap
        yield
        self.cursor += self._row[1] + GAP
        self._row = None
        self._wrap = False

    def label(self, text: str, color=TEXT) -> None:
        f = self.ui.font
        x, y, _, _ = self._place(f.text_width(text), f.line_height)
        self.ui.text(self.items, text, x, y, color)

    def value(self, key: str, value: str, color=TEXT, key_width: float = 104.0) -> None:
        """A 'key   value' line with the values aligned in a column."""
        f = self.ui.font
        x, y, _, _ = self._place(None, f.line_height)
        self.ui.text(self.items, key, x, y, TEXT_DIM)
        self.ui.text(self.items, value, x + key_width, y, color)

    def separator(self) -> None:
        x, y, w, _ = self._place(None, 5)
        self.ui.quad(self.items, (x, y + 2, w, 1), PANEL_BORDER)

    def button(
        self,
        text: str,
        active: bool = False,
        enabled: bool = True,
        width: float | None = None,
        tooltip_color=TEXT,
    ) -> bool:
        """A push button. ``active`` draws it highlighted (for toggles and choices).

        Returns True on the frame it is clicked (pressed and released inside it).
        """
        f = self.ui.font
        if width is None and self._row is not None:
            width = f.text_width(text) + 2 * PAD
        rect = self._place(width, f.line_height + 8)
        hovered = enabled and _contains(rect, *self.ui.mouse)
        if not enabled:
            color = BUTTON_DISABLED
        elif self.ui.pressing(rect) and hovered:
            color = BUTTON_DOWN
        elif active:
            color = BUTTON_ACTIVE
        elif hovered:
            color = BUTTON_HOVER
        else:
            color = BUTTON
        self.ui.quad(self.items, rect, color)
        x, y, w, h = rect
        tw = f.text_width(text)
        self.ui.text(
            self.items,
            text,
            x + (w - tw) / 2,
            y + (h - f.line_height) / 2,
            tooltip_color if enabled else TEXT_DIM,
        )
        return enabled and self.ui.clicked(rect)

    def toggle(self, text: str, value: bool, width: float | None = None) -> bool:
        """A button showing on/off state; returns the new value."""
        return (not value) if self.button(text, active=value, width=width) else value

    def finish(self) -> None:
        height = self.cursor - self.y - GAP + PAD
        self.height = height
        rect = (self.x, self.y, self.w, height)
        bg: list[np.ndarray] = []
        self.ui.quad(bg, (self.x - 1, self.y - 1, self.w + 2, height + 2), PANEL_BORDER)
        self.ui.quad(bg, rect, PANEL_BG)
        self.ui._verts.extend(bg + self.items)
        self.ui._panels.append(rect)
