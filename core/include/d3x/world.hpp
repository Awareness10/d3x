#pragma once

#include <d3x/types.hpp>
#include <vector>
#include <cstddef>

namespace d3x {

// SoA container for celestial bodies
// Flat arrays enable cache-efficient iteration and SIMD
struct World {
    // Position components [m]
    std::vector<real> px;
    std::vector<real> py;
    std::vector<real> pz;

    // Velocity components [m/s]
    std::vector<real> vx;
    std::vector<real> vy;
    std::vector<real> vz;

    // Gravitational accelerations [m/s²]. They describe the current positions only
    // while accel_valid is true; see below.
    std::vector<real> ax;
    std::vector<real> ay;
    std::vector<real> az;

    // Mass [kg]
    std::vector<real> mass;

    // Body count
    std::size_t count = 0;

    // Simulation time [s]
    real time = 0.0;

    // Plummer softening length [m] used by every integrator and by potential_energy().
    // 0 is exact Newtonian gravity; a small positive value keeps close encounters finite.
    real softening = 0.0;

    // True when ax/ay/az hold the gravity of the current positions (with this softening), as
    // far as the library can tell. compute_gravity(), step_dopri54() and step_leapfrog() set
    // it; add_body, clear, softening changes and fetching writable position/mass views in the
    // Python bindings clear it. Informational: no integrator relies on it, because writes
    // through a view fetched earlier are invisible here.
    bool accel_valid = false;

    // Pre-allocate memory for n bodies
    void reserve(std::size_t n);

    // Add a body, returns its index. Throws std::invalid_argument for a negative mass or a
    // non-finite position, velocity or mass.
    std::size_t add_body(Vec3 pos, Vec3 vel, real m);

    // Remove body i (later bodies shift down one index). Throws std::out_of_range.
    void remove_body(std::size_t i);

    // Clear all bodies
    void clear();

    // Compute total kinetic energy [J]
    real kinetic_energy() const;

    // Compute total potential energy [J], with the same softening as the forces
    real potential_energy() const;

    // Compute total mechanical energy [J]
    real total_energy() const;

    // Compute total angular momentum vector about the origin [kg·m²/s]
    Vec3 angular_momentum() const;

    // Total linear momentum [kg·m/s]
    Vec3 momentum() const;

    // Total mass [kg]
    real total_mass() const;

    // Centre of mass [m] and its velocity [m/s]. For a world whose bodies are all massless
    // these are the plain averages.
    Vec3 center_of_mass() const;
    Vec3 center_of_mass_velocity() const;

    // Shift into the barycentric frame: centre of mass at the origin and at rest. Without
    // this, a system built with a resting central body drifts with its net momentum.
    void move_to_center_of_mass();
};

}  // namespace d3x
