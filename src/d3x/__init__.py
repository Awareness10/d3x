"""D3X - Data-oriented orbital mechanics simulation framework."""

from importlib.metadata import version as _version

from d3x._core import (
    IntegrationStats,
    StepResult,
    # Types
    Vec3,
    World,
    # Gravity
    compute_gravity,
    # Constants
    constants,
    # Integrators
    integrate,
    step_dopri54,
    step_leapfrog,
    step_rk4,
)

# Anything accepted where a Vec3 is expected (pybind11 converts 3-tuples implicitly)
Vec3Like = Vec3 | tuple[float, float, float]

# The version is set in one place, pyproject.toml; read it from the installed metadata.
__version__ = _version("d3x")

__all__ = [
    "Vec3",
    "Vec3Like",
    "StepResult",
    "IntegrationStats",
    "World",
    "constants",
    "compute_gravity",
    "integrate",
    "step_rk4",
    "step_dopri54",
    "step_leapfrog",
]
