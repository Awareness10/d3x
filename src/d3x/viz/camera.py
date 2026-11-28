"""Arcball orbit camera for 3D visualization."""

import numpy as np

try:  # PyGLM >= 2.8; plain `import glm` is deprecated there
    from pyglm import glm
except ImportError:  # older PyGLM
    import glm


# Lower limit set by float32 GPU precision: positions ~1 view unit from the origin carry
# ~1e-7 rounding, fine down to ~1e-5 (a moon three Earth radii out is ~2e-5 at solar-system scale)
MIN_DISTANCE = 1e-5
MAX_DISTANCE = 1e4
WORLD_UP = np.array([0.0, 0.0, 1.0])  # +Z up: the XY (orbital) plane is the floor


class Camera:
    """Orbit camera with spherical coordinates around a target point."""

    __slots__ = (
        "target",
        "distance",
        "yaw",
        "pitch",
        "fov",
        "near",
        "far",
        "aspect",
        "_smoothing",
        "_target_distance",
        "_target_yaw",
        "_target_pitch",
    )

    def __init__(
        self,
        target: tuple[float, float, float] = (0.0, 0.0, 0.0),
        distance: float = 12.0,
        yaw: float = 0.3,
        pitch: float = 1.0,  # ~57 degrees - looking down at orbital plane
        fov: float = 45.0,
    ):
        self.target = np.array(target, dtype=np.float32)
        self.distance = distance
        self.yaw = yaw
        self.pitch = pitch
        self.fov = fov
        self.near = 1e-3  # near plane as a fraction of the camera distance
        self.far = 1e6  # far plane as a multiple of the camera distance
        self.aspect = 16.0 / 9.0

        # Smoothing targets
        self._smoothing = 0.35  # Responsive feel
        self._target_distance = distance
        self._target_yaw = yaw
        self._target_pitch = pitch

    def orbit(self, dx: float, dy: float) -> None:
        """Rotate camera around target (mouse drag)."""
        sensitivity = 0.005
        self._target_yaw -= dx * sensitivity
        self._target_pitch -= dy * sensitivity  # Natural: drag up = look up
        # Allow full 360° but avoid exact poles (gimbal lock)
        self._target_pitch = np.clip(self._target_pitch, -1.55, 1.55)  # ~±89°

    def zoom(self, delta: float) -> None:
        """Zoom in/out (scroll wheel)."""
        # Multiplicative zoom for consistent feel at all scales
        factor = 1.0 - delta * 0.15
        self._target_distance *= factor
        # Wide range: from a moon's orbit (~1e-4 view units) to beyond the whole system
        self._target_distance = np.clip(self._target_distance, MIN_DISTANCE, MAX_DISTANCE)

    def pan(self, dx: float, dy: float) -> None:
        """Pan target in view plane (middle mouse or ctrl+left drag)."""
        # Scale sensitivity with distance for consistent feel
        sensitivity = self.distance * 0.0015
        forward = -self._direction()
        right = np.cross(forward, WORLD_UP)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        self.target -= (right * dx * sensitivity).astype(np.float32)
        self.target += (up * dy * sensitivity).astype(np.float32)  # drag up = pan up

    def focus(self, position: np.ndarray, distance: float | None = None) -> None:
        """Move camera to focus on a point."""
        self.target = np.array(position, dtype=np.float32)
        if distance is not None:
            self._target_distance = float(np.clip(distance, MIN_DISTANCE, MAX_DISTANCE))

    def reset(self) -> None:
        """Reset to default view."""
        self.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._target_distance = 12.0
        self._target_yaw = 0.3
        self._target_pitch = 1.0

    def update(self) -> None:
        """Smooth interpolation of camera parameters."""
        self.distance += (self._target_distance - self.distance) * self._smoothing
        self.yaw += (self._target_yaw - self.yaw) * self._smoothing
        self.pitch += (self._target_pitch - self.pitch) * self._smoothing

    def _direction(self) -> np.ndarray:
        """Unit vector from the target to the camera. Z is up: the XY plane (where orbits
        lie, e.g. the ecliptic) is the floor, and pitch is the elevation above it."""
        cp = np.cos(self.pitch)
        return np.array(
            [cp * np.sin(self.yaw), -cp * np.cos(self.yaw), np.sin(self.pitch)], dtype=np.float64
        )

    @property
    def position(self) -> np.ndarray:
        """Camera position in world space."""
        return self.target + (self.distance * self._direction()).astype(np.float32)

    def _view(self, eye, target) -> "glm.mat4":
        return glm.lookAt(glm.vec3(*eye), glm.vec3(*target), glm.vec3(*WORLD_UP))

    def view_matrix(self) -> np.ndarray:
        """View matrix (row-major numpy: clip = M @ p)."""
        return np.array(self._view(self.position, self.target), dtype=np.float32)

    def projection_matrix(self) -> np.ndarray:
        """Compute perspective projection matrix."""
        proj = glm.perspective(glm.radians(self.fov), self.aspect, *self.clip_planes())
        return np.array(proj, dtype=np.float32)

    def clip_planes(self) -> tuple[float, float]:
        """Near/far planes that scale with the zoom, so close-ups of moons are not clipped."""
        return max(self.distance * self.near, 1e-12), self.distance * self.far

    def view_projection_matrix(self) -> np.ndarray:
        """Combined view-projection matrix (row-major numpy: clip = M @ p)."""
        proj = glm.perspective(glm.radians(self.fov), self.aspect, *self.clip_planes())
        return np.array(proj * self._view(self.position, self.target), dtype=np.float32)

    def rotation_matrix(self) -> np.ndarray:
        """Rotation-only view matrix (for orientation gizmo)."""
        return np.array(self._view(self._direction(), (0.0, 0.0, 0.0)), dtype=np.float32)
