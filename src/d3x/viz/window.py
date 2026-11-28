"""GLFW window management for cross-platform visualization."""

import glfw
import moderngl

from .camera import Camera

CLICK_SLOP = 4.0  # [px] a press and release closer than this is a click, not a drag


class Window:
    """GLFW window with input handling."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        title: str = "D3X Orbital Viewer",
        vsync: bool = True,
    ):
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")

        # OpenGL context hints
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.SAMPLES, 4)  # MSAA

        self.handle = glfw.create_window(width, height, title, None, None)
        if not self.handle:
            glfw.terminate()
            raise RuntimeError("Failed to create GLFW window")

        glfw.make_context_current(self.handle)
        glfw.swap_interval(1 if vsync else 0)

        # Create ModernGL context
        self.ctx = moderngl.create_context()

        # Input state
        self._mouse_pos = (0.0, 0.0)
        self._mouse_pressed = {
            glfw.MOUSE_BUTTON_LEFT: False,
            glfw.MOUSE_BUTTON_MIDDLE: False,
            glfw.MOUSE_BUTTON_RIGHT: False,
        }
        self._keys_pressed: set[int] = set()
        self._ctrl_held = False

        # Optional GUI overlay: gets the mouse first when the cursor is over one of its panels
        # (needs wants_mouse(x, y), on_mouse_move(x, y), on_mouse_button(pressed, x, y)).
        self.ui = None
        self._ui_drag = False
        self._press_pos: dict[int, tuple[float, float]] = {}

        # Callbacks
        self._on_key: list = []
        self._on_resize: list = []
        self._on_click: list = []

        # Register GLFW callbacks
        glfw.set_cursor_pos_callback(self.handle, self._cursor_callback)
        glfw.set_mouse_button_callback(self.handle, self._mouse_button_callback)
        glfw.set_scroll_callback(self.handle, self._scroll_callback)
        glfw.set_key_callback(self.handle, self._key_callback)
        glfw.set_framebuffer_size_callback(self.handle, self._resize_callback)

        # Camera reference (set externally)
        self.camera: Camera | None = None

        self.width = width
        self.height = height

    def _cursor_callback(self, window, x: float, y: float) -> None:
        dx = x - self._mouse_pos[0]
        dy = y - self._mouse_pos[1]
        self._mouse_pos = (x, y)
        if self.ui is not None:
            self.ui.on_mouse_move(x, y)

        if self.camera is None or self._ui_drag:
            return

        left_down = self._mouse_pressed[glfw.MOUSE_BUTTON_LEFT]
        middle_down = self._mouse_pressed[glfw.MOUSE_BUTTON_MIDDLE]
        right_down = self._mouse_pressed[glfw.MOUSE_BUTTON_RIGHT]

        # Middle drag or Right drag = pan
        if middle_down or right_down:
            self.camera.pan(dx, dy)
        # Left = orbit (Ctrl+Left = pan alternative)
        elif left_down:
            if self._ctrl_held:
                self.camera.pan(dx, dy)
            else:
                self.camera.orbit(dx, dy)

    def _mouse_button_callback(self, window, button: int, action: int, mods: int) -> None:
        # Ask for the real position: no motion event may have arrived since the pointer
        # entered the window (e.g. the first click after entering on Wayland), so the
        # position tracked from motion callbacks can be stale.
        x, y = glfw.get_cursor_pos(self.handle)
        self._mouse_pos = (x, y)
        if self.ui is not None:
            self.ui.on_mouse_move(x, y)
        # Presses over the overlay belong to it, and so does the matching release.
        if button == glfw.MOUSE_BUTTON_LEFT and self.ui is not None:
            if action == glfw.PRESS and self.ui.wants_mouse(x, y):
                self._ui_drag = True
                self.ui.on_mouse_button(True, x, y)
                return
            if action == glfw.RELEASE and self._ui_drag:
                self._ui_drag = False
                self.ui.on_mouse_button(False, x, y)
                return

        was_pressed = self._mouse_pressed.get(button, False)
        if button in self._mouse_pressed:
            self._mouse_pressed[button] = action == glfw.PRESS
        if action == glfw.PRESS:
            self._press_pos[button] = (x, y)

        # A release is a click only if the pointer barely moved: the end of a camera drag
        # must not count as a click on empty space (which would deselect the tracked body).
        if action == glfw.RELEASE and was_pressed:
            px, py = self._press_pos.get(button, (x, y))
            if (x - px) ** 2 + (y - py) ** 2 <= CLICK_SLOP**2:
                for callback in self._on_click:
                    callback(x, y, button)

    def _scroll_callback(self, window, xoffset: float, yoffset: float) -> None:
        if self.ui is not None and self.ui.wants_mouse(*self._mouse_pos):
            return
        if self.camera is not None:
            self.camera.zoom(yoffset)

    def _key_callback(self, window, key: int, scancode: int, action: int, mods: int) -> None:
        # Track Ctrl key state
        if key in (glfw.KEY_LEFT_CONTROL, glfw.KEY_RIGHT_CONTROL):
            self._ctrl_held = action != glfw.RELEASE

        if action == glfw.PRESS:
            self._keys_pressed.add(key)
            for callback in self._on_key:
                callback(key)
        elif action == glfw.RELEASE:
            self._keys_pressed.discard(key)

    def _resize_callback(self, window, width: int, height: int) -> None:
        self.width = width
        self.height = height
        if self.camera is not None:
            self.camera.aspect = width / max(height, 1)
        for callback in self._on_resize:
            callback(width, height)

    def on_key(self, callback) -> None:
        """Register key press callback."""
        self._on_key.append(callback)

    def on_resize(self, callback) -> None:
        """Register resize callback."""
        self._on_resize.append(callback)

    def on_click(self, callback) -> None:
        """Register click callback (x, y, button)."""
        self._on_click.append(callback)

    def is_key_pressed(self, key: int) -> bool:
        """Check if key is currently pressed."""
        return key in self._keys_pressed

    @property
    def should_close(self) -> bool:
        """Check if window should close."""
        return glfw.window_should_close(self.handle)

    @should_close.setter
    def should_close(self, value: bool) -> None:
        glfw.set_window_should_close(self.handle, value)

    def window_size(self) -> tuple[int, int]:
        """Size in window coordinates (the units of mouse positions)."""
        return glfw.get_window_size(self.handle)

    def pixel_ratio(self) -> float:
        """Framebuffer pixels per window unit (2 on many HiDPI setups)."""
        w, _ = self.window_size()
        fb_w, _ = glfw.get_framebuffer_size(self.handle)
        return fb_w / w if w else 1.0

    def set_title(self, title: str) -> None:
        glfw.set_window_title(self.handle, title)

    def poll_events(self) -> None:
        """Process pending events."""
        glfw.poll_events()

    def swap_buffers(self) -> None:
        """Swap front and back buffers."""
        glfw.swap_buffers(self.handle)

    def close(self) -> None:
        """Close window and terminate GLFW."""
        glfw.destroy_window(self.handle)
        glfw.terminate()

    @property
    def framebuffer_size(self) -> tuple[int, int]:
        """Get actual framebuffer size (for HiDPI)."""
        return glfw.get_framebuffer_size(self.handle)
