"""D3X - Data-oriented orbital mechanics simulation framework."""

from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from d3x._core import Vec3Like

__version__ = "0.2.0"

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
