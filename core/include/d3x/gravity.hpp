#pragma once

#include <d3x/world.hpp>

namespace d3x {

// Compute gravitational accelerations for all bodies, using w.softening.
// O(n²) direct summation with Newton's 3rd law (each pair visited once).
// Sets w.accel_valid.
void compute_gravity(World& w);

// Same with an explicit softening length [m]. w.accel_valid is set only when it equals
// w.softening, because the integrators always use w.softening.
void compute_gravity(World& w, real softening);

}  // namespace d3x
