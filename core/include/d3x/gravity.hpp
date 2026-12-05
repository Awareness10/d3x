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

// Same, but writes the accelerations [m/s²] to ax/ay/az (w.count elements each, not
// overlapping the world's arrays) and leaves w untouched. The integrators use it to put each
// stage's gravity straight into their scratch arrays instead of copying it out of w.
void compute_gravity(const World& w, real softening, real* ax, real* ay, real* az);

}  // namespace d3x
