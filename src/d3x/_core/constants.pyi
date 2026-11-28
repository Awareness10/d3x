"""
Physical constants (SI units)
"""

from __future__ import annotations

__all__ = [
    "AU",
    "DAY",
    "G",
    "KM",
    "MU_EARTH",
    "MU_MARS",
    "MU_MOON",
    "MU_SUN",
    "M_EARTH",
    "M_MARS",
    "M_MOON",
    "M_SUN",
    "YEAR",
]

AU: float = 149597870700.0
"""@unit m"""

DAY: float = 86400.0
"""@unit s"""

G: float = 6.6743e-11
"""@unit m³/(kg·s²)"""

KM: float = 1000.0
"""@unit m"""

MU_EARTH: float = 398600441800000.0
"""@unit m³/s²"""

MU_MARS: float = 42828375214000.0
"""@unit m³/s²"""

MU_MOON: float = 4902800066000.0
"""@unit m³/s²"""

MU_SUN: float = 1.32712440041939e20
"""@unit m³/s²"""

M_EARTH: float = 5.972168494074286e24
"""@unit kg"""

M_MARS: float = 6.416908921385015e23
"""@unit kg"""

M_MOON: float = 7.345789170399893e22
"""@unit kg"""

M_SUN: float = 1.9884098713264163e30
"""@unit kg"""

YEAR: float = 31557600.0
"""@unit s"""
