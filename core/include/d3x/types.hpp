#pragma once

#include <cstddef>
#include <cmath>

namespace d3x {

// Precision alias - single point to switch float/double
using real = double;

// Physical constants (SI units)
//
// Gravitational parameters GM are measured far more precisely (~1e-10) than G (~2e-5), so
// the GM values are primary and the masses are derived from them: orbits then come out
// right however G is rounded.
namespace constants {
    constexpr real G = 6.67430e-11;        // Gravitational constant [m³/(kg·s²)] (CODATA 2018)
    constexpr real AU = 1.495978707e11;    // Astronomical unit [m] (IAU 2012, exact)
    constexpr real DAY = 86400.0;          // Seconds per day
    constexpr real YEAR = 365.25 * DAY;    // Julian year [s]
    constexpr real KM = 1e3;               // Kilometre [m]

    // Standard gravitational parameters [m³/s²]
    constexpr real MU_SUN = 1.32712440041939e20;  // JPL DE430
    constexpr real MU_EARTH = 3.986004418e14;     // IERS 2010 / WGS84 (includes atmosphere)
    constexpr real MU_MOON = 4.902800066e12;      // JPL DE430
    constexpr real MU_MARS = 4.2828375214e13;     // JPL DE430, Mars system

    // Masses [kg], derived as GM / G
    constexpr real M_SUN = MU_SUN / G;
    constexpr real M_EARTH = MU_EARTH / G;
    constexpr real M_MOON = MU_MOON / G;
    constexpr real M_MARS = MU_MARS / G;
}

// Simple 3D vector for API convenience
struct Vec3 {
    real x = 0.0;
    real y = 0.0;
    real z = 0.0;

    constexpr Vec3() = default;
    constexpr Vec3(real x_, real y_, real z_) : x(x_), y(y_), z(z_) {}

    real magnitude() const {
        return std::sqrt(x*x + y*y + z*z);
    }

    real magnitude_squared() const {
        return x*x + y*y + z*z;
    }
};

// Integrator step result for adaptive methods
struct StepResult {
    real dt_used;         // step taken [s]; 0 when the step was rejected
    real dt_next;         // suggested next step [s]
    real error_estimate;  // scaled error (accept when <= tol)
};

// Summary of an integrate() call
struct IntegrationStats {
    std::size_t accepted = 0;             // accepted steps
    std::size_t rejected = 0;             // rejected (retried) steps
    std::size_t gravity_evaluations = 0;  // O(n²) force evaluations performed
    real dt_next = 0.0;                   // step size to start the next call with [s]
};

}  // namespace d3x
