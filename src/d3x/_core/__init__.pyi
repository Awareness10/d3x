"""
D3X orbital mechanics simulation core
"""

from __future__ import annotations

import collections.abc
import typing

import numpy
import numpy.typing

from . import constants

__all__ = [
    "IntegrationStats",
    "StepResult",
    "Vec3",
    "Vec3Like",
    "World",
    "compute_gravity",
    "constants",
    "integrate",
    "step_dopri54",
    "step_leapfrog",
    "step_rk4",
]

class IntegrationStats:
    def __repr__(self) -> str: ...
    @property
    def accepted(self) -> int:
        """
        Accepted steps
        """
    @property
    def dt_next(self) -> float:
        """
        Step size to pass as dt to the next integrate() call [s]
        """
    @property
    def gravity_evaluations(self) -> int:
        """
        O(n²) gravity evaluations performed
        """
    @property
    def rejected(self) -> int:
        """
        Rejected (retried) steps
        """

class StepResult:
    def __repr__(self) -> str: ...
    @property
    def accepted(self) -> bool:
        """
        Whether the step was accepted
        """
    @property
    def dt_next(self) -> float:
        """
        Suggested next step [s]
        """
    @property
    def dt_used(self) -> float:
        """
        Step taken [s]; 0 when the step was rejected
        """
    @property
    def error_estimate(self) -> float:
        """
        Scaled error estimate; the step is accepted when it is <= tol
        """

class Vec3:
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(
        self, x: typing.SupportsFloat, y: typing.SupportsFloat, z: typing.SupportsFloat
    ) -> None: ...
    @typing.overload
    def __init__(self, arg0: tuple) -> None: ...
    def __iter__(self) -> collections.abc.Iterator[float]:
        """
        Iterate over (x, y, z), so tuple(v) and numpy.array(tuple(v)) work
        """
    def __repr__(self) -> str: ...
    def magnitude(self) -> float: ...
    @property
    def x(self) -> float: ...
    @x.setter
    def x(self, arg0: typing.SupportsFloat) -> None: ...
    @property
    def y(self) -> float: ...
    @y.setter
    def y(self, arg0: typing.SupportsFloat) -> None: ...
    @property
    def z(self) -> float: ...
    @z.setter
    def z(self, arg0: typing.SupportsFloat) -> None: ...

# Type alias for Vec3-like inputs (Vec3 or tuple of 3 floats)
# Reflects pybind11's implicit conversion from tuple to Vec3
Vec3Like = Vec3 | tuple[float, float, float]

class World:
    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...
    def add_body(self, pos: Vec3Like, vel: Vec3Like, mass: typing.SupportsFloat) -> int:
        """
        Add a body with position [m], velocity [m/s], and mass [kg]. Returns body index. Raises ValueError for a negative mass or non-finite values.
        """
    def angular_momentum(self) -> Vec3:
        """
        Total angular momentum vector about the origin [kg·m²/s]
        """
    def center_of_mass(self) -> Vec3:
        """
        Centre of mass [m]
        """
    def center_of_mass_velocity(self) -> Vec3:
        """
        Velocity of the centre of mass [m/s]
        """
    def clear(self) -> None:
        """
        Remove all bodies and reset time
        """
    def kinetic_energy(self) -> float:
        """
        Total kinetic energy [J]
        """
    def momentum(self) -> Vec3:
        """
        Total linear momentum vector [kg·m/s]
        """
    def move_to_center_of_mass(self) -> None:
        """
        Shift positions and velocities so the centre of mass is at the origin and at rest
        """
    def potential_energy(self) -> float:
        """
        Total gravitational potential energy [J] (softened like the forces)
        """
    def remove_body(self, index: typing.SupportsInt) -> None:
        """
        Remove one body; later bodies shift down one index. Raises IndexError.
        """
    def reserve(self, n: typing.SupportsInt) -> None:
        """
        Pre-allocate memory for n bodies
        """
    def total_energy(self) -> float:
        """
        Total mechanical energy [J]
        """
    def total_mass(self) -> float:
        """
        Total mass [kg]
        """
    @property
    def accelerations_valid(self) -> bool:
        """
        Whether ax/ay/az hold the gravity of the current positions
        """
    @property
    def ax(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Acceleration x-components [m/s²] (read-only numpy view; see accelerations_valid)
        """
    @property
    def ay(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Acceleration y-components [m/s²] (read-only numpy view; see accelerations_valid)
        """
    @property
    def az(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Acceleration z-components [m/s²] (read-only numpy view; see accelerations_valid)
        """
    @property
    def count(self) -> int:
        """
        Number of bodies in the simulation
        """
    @property
    def mass(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Masses [kg] (numpy view; fetch again after add_body/clear)
        """
    @property
    def px(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Position x-components [m] (numpy view; fetch again after add_body/clear)
        """
    @property
    def py_(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Position y-components [m] (numpy view; fetch again after add_body/clear)
        """
    @property
    def pz(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Position z-components [m] (numpy view; fetch again after add_body/clear)
        """
    @property
    def softening(self) -> float:
        """
        Plummer softening length [m] used by all integrators and potential_energy() (0 = exact Newtonian gravity)
        """
    @softening.setter
    def softening(self, arg1: typing.SupportsFloat) -> None: ...
    @property
    def time(self) -> float:
        """
        Current simulation time [s]
        """
    @time.setter
    def time(self, arg0: typing.SupportsFloat) -> None: ...
    @property
    def vx(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Velocity x-components [m/s] (numpy view; fetch again after add_body/clear)
        """
    @property
    def vy(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Velocity y-components [m/s] (numpy view; fetch again after add_body/clear)
        """
    @property
    def vz(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Velocity z-components [m/s] (numpy view; fetch again after add_body/clear)
        """

@typing.overload
def compute_gravity(world: World) -> None:
    """
    Compute gravitational accelerations for all bodies (using world.softening)
    """

@typing.overload
def compute_gravity(world: World, softening: typing.SupportsFloat) -> None:
    """
    Compute gravitational accelerations with an explicit softening length [m]
    """

def integrate(
    world: World,
    duration: typing.SupportsFloat,
    tol: typing.SupportsFloat = 1e-09,
    dt: typing.SupportsFloat | None = None,
) -> IntegrationStats:
    """
    Advance by `duration` seconds with adaptive Dormand-Prince 5(4), landing exactly on world.time + duration. dt is the first step to try (default: chosen from the dynamics); pass the returned dt_next to continue efficiently.
    """

def step_dopri54(
    world: World, dt: typing.SupportsFloat, tol: typing.SupportsFloat = 1e-09
) -> StepResult:
    """
    Attempt one adaptive Dormand-Prince 5(4) step; a rejected step returns dt_used=0. For whole integrations prefer integrate(), which is faster.
    """

def step_leapfrog(world: World, dt: typing.SupportsFloat, steps: typing.SupportsInt = 1) -> None:
    """
    Advance by `steps` fixed steps of dt with symplectic kick-drift-kick leapfrog (computes accelerations once up front)
    """

def step_rk4(world: World, dt: typing.SupportsFloat, steps: typing.SupportsInt = 1) -> None:
    """
    Advance by `steps` fixed steps of dt seconds with 4th-order Runge-Kutta
    """
